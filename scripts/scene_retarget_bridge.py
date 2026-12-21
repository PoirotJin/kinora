"""Bridge between Kinora scene_objects (Y-up OBBs) and Eido-Scene (Z-up AnalyticScene + run_eido_scene)."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[1]
EIDO27_ROOT = PROJECT / 'eido_27dof'
for p in (str(PROJECT / 'scripts'), str(EIDO27_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)


def kinora_yup_to_eido_zup_point(p_yup) -> tuple[float, float, float]:
    """Convert Kinora Y-up (x, y_up, z_fwd) to Eido Z-up (x, z_fwd -> y, y_up -> z) matching yup_to_zup."""
    x, y, z = float(p_yup[0]), float(p_yup[1]), float(p_yup[2])
    return (x, z, y)


def build_analytic_scene_from_kinora_objects(scene_objects: list[dict[str, Any]], *, ground_z: float = 0.0):
    """Convert Kinora scene_spec_json / clip_scenes objects into Eido-Scene AnalyticScene."""
    from g2h.scene_geometry import AnalyticBox, AnalyticScene

    boxes = []
    for idx, obj in enumerate(scene_objects or []):
        if not isinstance(obj, dict):
            continue
        center = obj.get('center_m')
        size = obj.get('size_m')
        if not (isinstance(center, (list, tuple)) and len(center) == 3 and isinstance(size, (list, tuple)) and len(size) == 3):
            continue
        cx, cy, cz = kinora_yup_to_eido_zup_point(center)
        # size_m in Kinora Y-up is (sx, sy_height, sz_depth) -> Z-up half_extents (sx/2, sz/2, sy/2)
        hx = max(0.02, abs(float(size[0])) * 0.5)
        hy = max(0.02, abs(float(size[2])) * 0.5)
        hz = max(0.02, abs(float(size[1])) * 0.5)
        yaw = math.radians(float(obj.get('heading_deg', 0.0) or 0.0))
        c, s = math.cos(yaw), math.sin(yaw)
        rot_mat = (
            (c, -s, 0.0),
            (s, c, 0.0),
            (0.0, 0.0, 1.0),
        )
        name = str(obj.get('id') or obj.get('name') or f'obj_{idx}')
        walkable = bool(obj.get('walkable', obj.get('kind') in ('stairs', 'step', 'platform', 'bench', 'chair', 'box')))
        boxes.append(AnalyticBox(
            name=name,
            center=(cx, cy, cz),
            half_extents=(hx, hy, hz),
            rot_mat=rot_mat,
            walkable_top=walkable,
        ))
    return AnalyticScene(name='kinora_scene', boxes=tuple(boxes), ground_z=float(ground_z))


def _pad_22_to_52(kp: np.ndarray) -> np.ndarray:
    if kp.shape[1] >= 52:
        return kp
    out = np.zeros((kp.shape[0], 52, 3), dtype=kp.dtype)
    out[:, :22] = kp
    out[:, 22:37] = kp[:, 20:21]
    out[:, 37:52] = kp[:, 21:22]
    return out


def retarget_scene_interaction(
    kp: np.ndarray,
    tr: np.ndarray,
    src_fps: float,
    scene_objects: list[dict[str, Any]],
    *,
    robot_id: str = 'unitree_g1_23dof',
    device: str = 'cuda',
    pd_steps: int = 8,
) -> dict[str, Any]:
    """Run Eido-Scene multi-terrain / obstacle-aware retargeting for a Kinora motion + scene_objects."""
    import mujoco
    from g2h.scene_eido import run_eido_scene
    from g2h.robot_kinematics_torch import DifferentiableRobotModel, ROBOT_FPS, rot6d_to_rotmat_torch
    from retarget_robots import model_path

    dev = torch.device(device if (device == 'cpu' or torch.cuda.is_available()) else 'cpu')
    scene = build_analytic_scene_from_kinora_objects(scene_objects)

    if robot_id == 'casbot02_27dof':
        from g2h.eido_casbot02_27dof import make_casbot02_27_robot
        robot = make_casbot02_27_robot(dev)
    elif robot_id == 'unitree_g1_23dof':
        robot = DifferentiableRobotModel.from_family('g1', device=dev)
    elif robot_id == 'casbot02_23dof':
        robot = DifferentiableRobotModel.from_family('casbot02', device=dev)
    else:
        raise ValueError(f'Eido-Scene 暂不支持机器人型号: {robot_id}')

    kp52 = _pad_22_to_52(np.asarray(kp, dtype=np.float32))
    tr32 = np.asarray(tr, dtype=np.float32)
    world_yup = kp52 - kp52[:, :1, :] + tr32[:, None, :]

    res = run_eido_scene(world_yup, float(src_fps), scene, robot, mode='contact_anchored', pd_steps=pd_steps)

    rp = res['root_pos'].detach().cpu().numpy().astype(np.float32)
    r6 = res['root_rot6d'].detach().cpu()
    rmat = rot6d_to_rotmat_torch(r6).numpy()
    from scipy.spatial.transform import Rotation
    xyzw = Rotation.from_matrix(rmat).as_quat()
    wxyz = np.concatenate([xyzw[:, 3:4], xyzw[:, :3]], axis=1).astype(np.float32)
    qf = res['q_full'].detach().cpu().numpy().astype(np.float32)

    mp = model_path(robot_id)
    mj_model = mujoco.MjModel.from_xml_path(str(mp))
    xml_sha = hashlib.sha256(mp.read_bytes()).hexdigest()
    target_names = [mj_model.joint(i).name for i in range(1, mj_model.njnt)]
    src_names = list(getattr(robot, 'joint_names', target_names))
    idx_map = {n: i for i, n in enumerate(src_names)}
    dof = np.zeros((len(qf), len(target_names)), dtype=np.float32)
    for j, name in enumerate(target_names):
        if name in idx_map and idx_map[name] < qf.shape[1]:
            dof[:, j] = qf[:, idx_map[name]]

    qpos = np.concatenate([rp, wxyz, dof], axis=1).astype(np.float32)
    metrics = res.get('metrics', {}) if isinstance(res, dict) else {}
    return {
        'qpos': qpos,
        'fps': float(ROBOT_FPS),
        'joint_names': target_names,
        'metadata': {
            'robot': robot_id,
            'robot_sha256': xml_sha,
            'engine': 'eido_scene_v1',
            'scene_objects': scene_objects,
            'status': str(res.get('status', 'PASS')),
            'metrics': {k: float(v) if isinstance(v, (int, float, np.floating)) else v for k, v in metrics.items()},
        },
    }
