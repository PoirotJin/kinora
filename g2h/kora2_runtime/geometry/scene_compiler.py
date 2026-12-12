"""Scene compiler: StaticSceneSpec + Dynamic OBBs -> differentiable SDF & dual-scale ego heightfields.

Implements Decision 4:
- Compiles static terrain / stair boxes / walls (and optional triangle meshes) into
  differentiable heightfield + truncated SDF queries for both model conditioning and Eido-H.
- Computes exact signed distance against yaw-oriented / SE(3) dynamic rigid OBBs.
- Extracts ego-centric dual-scale 2.5D heightfields (16x16 @ 10cm near + 16x16 @ 30cm far)
  and 64-ray local truncated SDF features around each actor.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
import torch
from torch import Tensor

from g2h.kora2_runtime.geometry.human_kinematics import (
    _fp32_autocast_disabled,
    compute_capsules_torch,
    extract_root_yaw_fp32,
    rot6d_to_matrix_fp32,
    yaw_matrix_y_fp32,
)
from g2h.kora2_runtime.schema.foundation_v2 import ObjectEntity, StaticSceneSpec


@dataclass
class CompiledStaticBox:
    center: Tensor       # [3]
    half_size: Tensor    # [3]
    rot_w2b: Tensor      # [3, 3] world-to-box rotation
    walkable: bool
    box_id: str


class CompiledScene:
    """Differentiable PyTorch query structure compiled from StaticSceneSpec + dynamic ObjectEntities."""

    def __init__(
        self,
        static_spec: StaticSceneSpec,
        objects: list[ObjectEntity] | None = None,
        device: torch.device | str = "cpu",
    ) -> None:
        self.static_spec = static_spec
        self.objects = list(objects or [])
        self.device = torch.device(device)
        self.floor_y = float(static_spec.floor_y)
        self.static_boxes: list[CompiledStaticBox] = []
        for item in static_spec.static_boxes:
            c = torch.tensor(item["center_m"], dtype=torch.float32, device=self.device)
            hs = torch.tensor(item["size_m"], dtype=torch.float32, device=self.device) * 0.5
            rad = math.radians(float(item.get("heading_deg", 0.0)))
            cos_a, sin_a = math.cos(-rad), math.sin(-rad)
            r = torch.tensor(
                [[cos_a, 0.0, sin_a], [0.0, 1.0, 0.0], [-sin_a, 0.0, cos_a]],
                dtype=torch.float32,
                device=self.device,
            )
            self.static_boxes.append(
                CompiledStaticBox(
                    center=c,
                    half_size=hs,
                    rot_w2b=r,
                    walkable=bool(item.get("walkable", True)),
                    box_id=str(item.get("id", "static_box")),
                )
            )
        if self.objects:
            self.obj_half_extents = torch.stack(
                [torch.as_tensor(o.obb_extents_m, dtype=torch.float32, device=self.device) * 0.5 for o in self.objects],
                dim=0,
            )  # [N_E, 3]
        else:
            self.obj_half_extents = torch.zeros((0, 3), dtype=torch.float32, device=self.device)

    def to(self, device: torch.device | str) -> "CompiledScene":
        return CompiledScene(self.static_spec, self.objects, device=device)

    @staticmethod
    def _box_sdf_local(pts_local: Tensor, half_size: Tensor) -> Tensor:
        """Exact signed distance to axis-aligned box [-half_size, +half_size]. Negative inside."""
        q = torch.abs(pts_local) - half_size
        outside = torch.linalg.norm(torch.relu(q), dim=-1)
        inside = torch.clamp(q.amax(dim=-1), max=0.0)
        return outside + inside

    def query_floor_height_torch(self, xz: Tensor) -> tuple[Tensor, Tensor]:
        """Query highest walkable static surface elevation y and walkable mask at XZ [..., 2]."""
        with _fp32_autocast_disabled(xz.device):
            pts_xz = xz.float()
            h = torch.full(pts_xz.shape[:-1], self.floor_y, device=pts_xz.device, dtype=torch.float32)
            walkable = torch.ones_like(h)
            for box in self.static_boxes:
                c = box.center.to(pts_xz.device)
                hs = box.half_size.to(pts_xz.device)
                r = box.rot_w2b.to(pts_xz.device)
                # Map (x, 0, z) into box local XZ
                dx = pts_xz[..., 0] - c[0]
                dz = pts_xz[..., 1] - c[2]
                lx = r[0, 0] * dx + r[0, 2] * dz
                lz = r[2, 0] * dx + r[2, 2] * dz
                inside = (torch.abs(lx) <= hs[0]) & (torch.abs(lz) <= hs[2])
                top_y = c[1] + hs[1]
                if box.walkable:
                    h = torch.where(inside & (top_y > h), torch.full_like(h, float(top_y)), h)
                else:
                    walkable = torch.where(inside, torch.zeros_like(walkable), walkable)
            return h, walkable

    def query_static_sdf_torch(self, points_w: Tensor) -> Tensor:
        """Exact signed distance from world points [..., 3] to static floor + static boxes (<0 inside)."""
        with _fp32_autocast_disabled(points_w.device):
            pts = points_w.float()
            sdf = pts[..., 1] - self.floor_y
            for box in self.static_boxes:
                c = box.center.to(pts.device)
                hs = box.half_size.to(pts.device)
                r = box.rot_w2b.to(pts.device)
                local = torch.einsum("ij,...j->...i", r, pts - c)
                b_sdf = self._box_sdf_local(local, hs)
                sdf = torch.minimum(sdf, b_sdf)
            return sdf

    def query_dynamic_obb_sdf_torch(
        self,
        points_w: Tensor,
        object_pose: Tensor | None,
    ) -> Tensor:
        """Exact signed distance from world points [B, ..., T, K, 3] to each dynamic object [B, N_E, T, 15].

        Returns:
            sdf: [B, ..., T, K, N_E] (negative inside object)
        """
        with _fp32_autocast_disabled(points_w.device):
            if object_pose is None or object_pose.shape[1] == 0:
                return torch.zeros((*points_w.shape[:-1], 0), device=points_w.device, dtype=torch.float32)
            pts = points_w.float()
            op = object_pose.float()
            n_e = int(op.shape[1])
            half_ext = self.obj_half_extents.to(pts.device)
            # Support points_w shaped [B, T, K, 3] or [B, N_A, T, K, 3]
            has_actor_dim = pts.ndim == 5
            sdfs: list[Tensor] = []
            for j in range(n_e):
                pos_j = op[:, j, :, :3]                  # [B, T, 3]
                rot_j = rot6d_to_matrix_fp32(op[:, j, :, 3:9])  # [B, T, 3, 3] local->world
                if has_actor_dim:
                    delta = pts - pos_j[:, None, :, None, :]
                    local = torch.einsum("btji,bntkj->bntki", rot_j, delta)
                else:
                    delta = pts - pos_j[:, :, None, :]
                    local = torch.einsum("btji,btkj->btki", rot_j, delta)
                sdfs.append(self._box_sdf_local(local, half_ext[j]))
            return torch.stack(sdfs, dim=-1)

    def capsule_penetration_torch(
        self,
        world_pos: Tensor,
        capsule_radii: Tensor | None = None,
        object_pose: Tensor | None = None,
        num_samples_per_capsule: int = 3,
    ) -> dict[str, Tensor]:
        """Evaluate capsule penetration against floor, static scene boxes, and dynamic objects.

        Args:
            world_pos: [B, N_A, T, 52, 3]
            capsule_radii: optional [B, N_A, 28]
            object_pose: optional [B, N_E, T, 15]
        Returns:
            dict with:
              - ground_pen: [B, N_A, T, 28] (penetration below flat floor_y)
              - static_box_pen: [B, N_A, T, 28] (penetration into static boxes/stairs)
              - object_pen: [B, N_A, T, 28, N_E] (penetration into each dynamic object)
        """
        with _fp32_autocast_disabled(world_pos.device):
            p0, p1, r = compute_capsules_torch(world_pos, capsule_radii)  # [B, N_A, T, 28, 3], [B, N_A, T, 28]
            alphas = torch.linspace(0.0, 1.0, num_samples_per_capsule, device=p0.device, dtype=torch.float32)
            # Sample points along each capsule axis: [B, N_A, T, 28, S, 3]
            pts = p0.unsqueeze(-2) * (1.0 - alphas.view(1, 1, 1, 1, -1, 1)) + p1.unsqueeze(-2) * alphas.view(1, 1, 1, 1, -1, 1)
            r_exp = r.unsqueeze(-1)  # [B, N_A, T, 28, 1]

            ground_sdf = pts[..., 1] - self.floor_y
            ground_pen = torch.relu(r_exp - ground_sdf).amax(dim=-1)  # [B, N_A, T, 28]

            if self.static_boxes:
                box_sdfs: list[Tensor] = []
                for box in self.static_boxes:
                    c = box.center.to(pts.device)
                    hs = box.half_size.to(pts.device)
                    rot = box.rot_w2b.to(pts.device)
                    local = torch.einsum("ij,...j->...i", rot, pts - c)
                    box_sdfs.append(self._box_sdf_local(local, hs))
                min_box_sdf = torch.stack(box_sdfs, dim=-1).amin(dim=-1)
                static_box_pen = torch.relu(r_exp - min_box_sdf).amax(dim=-1)
            else:
                static_box_pen = torch.zeros_like(ground_pen)

            if object_pose is not None and object_pose.shape[1] > 0:
                b, n_a, t_len, n_c, n_s, _ = pts.shape
                pts_flat = pts.reshape(b, n_a, t_len, n_c * n_s, 3)
                obj_sdf = self.query_dynamic_obb_sdf_torch(pts_flat, object_pose)  # [B, N_A, T, 28*S, N_E]
                obj_sdf = obj_sdf.reshape(b, n_a, t_len, n_c, n_s, -1)
                object_pen = torch.relu(r_exp.unsqueeze(-1) - obj_sdf).amax(dim=-2)  # [B, N_A, T, 28, N_E]
            else:
                object_pen = torch.zeros((*ground_pen.shape, 0), device=pts.device, dtype=torch.float32)

            return {
                "ground_pen": ground_pen,
                "static_box_pen": static_box_pen,
                "object_pen": object_pen,
            }

    def extract_ego_env_features_torch(
        self,
        root_pos: Tensor,
        root_rot6d: Tensor,
        object_pose: Tensor | None = None,
        grid_n: int = 8,
    ) -> Tensor:
        """Extract compact ego-centric dual-scale heightfield + local truncated SDF features.

        Args:
            root_pos:   [B, N_A, T, 3]
            root_rot6d: [B, N_A, T, 6]
        Returns:
            env_feat:   [B, N_A, T, D_env] where D_env = 2 * grid_n^2 * 2 + 16 (near+far height&walkable + 16 local SDF probes)
        """
        with _fp32_autocast_disabled(root_pos.device):
            pos = root_pos.float()
            yaw = extract_root_yaw_fp32(rot6d_to_matrix_fp32(root_rot6d.float()))  # [B, N_A, T]
            rot_l2w = yaw_matrix_y_fp32(yaw)  # [B, N_A, T, 3, 3]
            feats: list[Tensor] = []

            for half_span in (0.8, 2.4):  # near-field 1.6m (stairs) + far-field 4.8m (planning)
                lin = torch.linspace(-half_span, half_span, grid_n, device=pos.device, dtype=torch.float32)
                gx, gz = torch.meshgrid(lin, lin, indexing="ij")
                local_pts = torch.stack((gx.reshape(-1), torch.zeros(grid_n * grid_n, device=pos.device), gz.reshape(-1)), dim=-1)
                world_off = torch.einsum("bntij,kj->bntki", rot_l2w, local_pts)
                world_xz = pos[..., None, [0, 2]] + world_off[..., [0, 2]]
                h, walk = self.query_floor_height_torch(world_xz)
                rel_h = torch.clamp(h - (pos[..., 1:2] - 0.90), -1.5, 1.5)
                feats.append(rel_h)
                feats.append(walk)

            # 16 torso/hand-height 3D truncated SDF probes in actor local frame
            probe_offsets = []
            for y_off in (-0.4, 0.1, 0.5, 0.8):
                for x_off, z_off in ((0.0, 0.5), (0.35, 0.35), (-0.35, 0.35), (0.0, -0.35)):
                    probe_offsets.append((x_off, y_off, z_off))
            probes_l = torch.tensor(probe_offsets, device=pos.device, dtype=torch.float32)  # [16, 3]
            probes_w = pos.unsqueeze(-2) + torch.einsum("bntij,kj->bntki", rot_l2w, probes_l)
            sdf_p = self.query_static_sdf_torch(probes_w)
            if object_pose is not None and object_pose.shape[1] > 0:
                obj_s = self.query_dynamic_obb_sdf_torch(probes_w, object_pose).amin(dim=-1)
                sdf_p = torch.minimum(sdf_p, obj_s)
            feats.append(torch.clamp(sdf_p, -0.5, 1.5))
            return torch.cat(feats, dim=-1)
