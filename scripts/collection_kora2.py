"""Offline Kora 2 Preview worker adapter. Called only inside the farm GPU lock."""
from __future__ import annotations

from copy import deepcopy
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from g2h.generation_backend import KORA2_MODEL, kora2_paths, validate_spec
from inference_metadata import (cache_profile, digest, file_identity, metadata_path,
                                read_metadata, write_json)

WINDOW_FRAMES = 120
OVERLAP_FRAMES = 15
STRIDE_FRAMES = WINDOW_FRAMES - OVERLAP_FRAMES


def _compact_feature_meta(feature_meta, *profiles):
    if not isinstance(feature_meta, dict):
        return {}
    compact = dict(feature_meta)
    cached = compact.get('cache_profile')
    if cached is not None and any(cached == p for p in profiles):
        compact.pop('cache_profile', None)
        compact['cache_profile_sha256'] = digest(cached)
    return compact


def _generate_long_motion(
    model,
    text_tokens,
    text_mask,
    rest_t,
    caps_t,
    morph_t,
    sbf,
    target_frames: int,
    spec: dict,
    seed: int,
    scene: dict | None,
    device,
):
    """Generate 30..3600 frames via native JointFlowDiT + streaming_causal sliding windows."""
    import numpy as np
    import torch
    from g2h.kora2_adapter import (
        kinora_scene_pins_for_window,
        kinora_scene_to_static_boxes,
        transform_static_boxes_to_se2,
    )
    from g2h.kora2_runtime.geometry.human_kinematics import (
        canonicalize_se2_window_torch,
        uncanonicalize_se2_window_torch,
    )
    from g2h.kora2_runtime.geometry.scene_compiler import CompiledScene
    from g2h.kora2_runtime.models.joint_flow import (
        SCENE_STATUS_BOXES,
        SCENE_STATUS_EMPTY,
        pack_static_boxes_tensor,
        safe_rot6d_for_fk,
    )
    from g2h.kora2_runtime.schema.foundation_v2 import (
        BODY_JOINTS,
        ContactGraph,
        NUM_CONTACT_SITES,
        StaticSceneSpec,
    )

    world_boxes = kinora_scene_to_static_boxes(scene, 0, target_frames) if scene is not None else []
    if scene is not None:
        wp0 = scene['waypoints'][0]
        init_origin = np.array([float(wp0['xz_m'][0]), 0.0, float(wp0['xz_m'][1])], dtype=np.float64)
        init_yaw = math.radians(float(wp0['heading_deg']))
    else:
        init_origin = np.zeros(3, dtype=np.float64)
        init_yaw = 0.0

    r6_id = torch.zeros((1, 1, WINDOW_FRAMES, BODY_JOINTS, 6), device=device, dtype=torch.float32)
    r6_id[..., 0] = 1.0
    r6_id[..., 4] = 1.0
    tr_zero = torch.zeros((1, 1, WINDOW_FRAMES, 3), device=device, dtype=torch.float32)
    cp_zero = torch.zeros((1, 1, WINDOW_FRAMES, NUM_CONTACT_SITES), device=device, dtype=torch.float32)
    cg_empty = ContactGraph(
        target_entity_idx=np.full((1, WINDOW_FRAMES, NUM_CONTACT_SITES), -1, dtype=np.int32),
        contact_mode=np.zeros((1, WINDOW_FRAMES, NUM_CONTACT_SITES), dtype=np.int32),
        local_anchor=np.zeros((1, WINDOW_FRAMES, NUM_CONTACT_SITES, 5), dtype=np.float32),
    )

    tr_world_parts: list[torch.Tensor] = []
    r6_world_parts: list[torch.Tensor] = []
    cp_world_parts: list[torch.Tensor] = []
    accumulated = 0
    win_idx = 0

    while accumulated < target_frames:
        win_start = 0 if win_idx == 0 else accumulated - OVERLAP_FRAMES
        if win_idx == 0:
            origin_xz_np = init_origin.copy()
            yaw0_rad = float(init_yaw)
            x_ref = model.norm_cfg.encode(tr_zero, r6_id, cp_zero)
            hard_lock = torch.zeros((1, 1, WINDOW_FRAMES), device=device, dtype=torch.bool)
            attn_mode = 'bidirectional_evidence'
            env_tr, env_r6 = tr_zero, r6_id
        else:
            tail_tr = torch.cat(tr_world_parts, dim=2)[:, :, -OVERLAP_FRAMES:, :]
            tail_r6 = torch.cat(r6_world_parts, dim=2)[:, :, -OVERLAP_FRAMES:, :, :]
            tail_cp = torch.cat(cp_world_parts, dim=2)[:, :, -OVERLAP_FRAMES:, :]
            canon = canonicalize_se2_window_torch(tail_tr, tail_r6)
            origin_xz_np = canon['origin_xz'][0].detach().cpu().numpy().astype(np.float64)
            yaw0_rad = float(canon['yaw0'][0].item())
            tr_buf = tr_zero.clone()
            r6_buf = r6_id.clone()
            cp_buf = cp_zero.clone()
            tr_buf[:, :, :OVERLAP_FRAMES] = canon['transl']
            r6_buf[:, :, :OVERLAP_FRAMES] = canon['body_rot6d']
            cp_buf[:, :, :OVERLAP_FRAMES] = tail_cp
            # Broadcast last locked pose as neutral reference for free frames (ignored where lock=False).
            tr_buf[:, :, OVERLAP_FRAMES:] = canon['transl'][:, :, -1:]
            r6_buf[:, :, OVERLAP_FRAMES:] = canon['body_rot6d'][:, :, -1:]
            x_ref = model.norm_cfg.encode(tr_buf, r6_buf, cp_buf)
            hard_lock = torch.zeros((1, 1, WINDOW_FRAMES), device=device, dtype=torch.bool)
            hard_lock[:, :, :OVERLAP_FRAMES] = True
            attn_mode = 'streaming_causal'
            env_tr, env_r6 = tr_buf, r6_buf

        target_mask = ~hard_lock
        if scene is not None:
            ref_boxes = kinora_scene_to_static_boxes(scene, win_start, target_frames)
            local_boxes = transform_static_boxes_to_se2(ref_boxes, origin_xz_np, yaw0_rad)
            compiled = CompiledScene(
                StaticSceneSpec(scene_id='kinora_scene', floor_y=0.0, static_boxes=local_boxes),
                [],
                device=device,
            )
            sb, sm, ss = pack_static_boxes_tensor(
                [local_boxes],
                [SCENE_STATUS_BOXES if local_boxes else SCENE_STATUS_EMPTY],
                device=device,
            )
            pins = kinora_scene_pins_for_window(
                scene, target_frames, win_start, WINDOW_FRAMES, origin_xz_np, yaw0_rad, device=device
            )
        else:
            compiled = CompiledScene(StaticSceneSpec(scene_id='flat', floor_y=0.0), [], device=device)
            sb, sm, ss = pack_static_boxes_tensor([[]], [SCENE_STATUS_EMPTY], device=device)
            pins = None

        env_feat = compiled.extract_ego_env_features_torch(env_tr, env_r6[..., 0, :], grid_n=8)
        sbf_ctx = {
            'rest_joints': rest_t,
            'capsule_radii': caps_t,
            'scene': compiled,
            'contact_graph': deepcopy(cg_empty),
            'spatial_pins': pins,
            'obs_precision': None,
        }
        gen = torch.Generator(device=device).manual_seed((int(seed) + win_idx * 9973) % (2**32))
        with torch.no_grad():
            x_hat, _, _ = model.sample(
                x_ref,
                hard_lock,
                target_mask,
                morph_t,
                rest_joints=rest_t,
                env_feat=env_feat,
                text_tokens=text_tokens,
                text_mask=text_mask,
                scene_boxes=sb,
                scene_boxes_mask=sm,
                scene_status=ss,
                attention_mode=attn_mode,
                num_steps=int(spec.get('flow_steps', 24)),
                cfg_scale=float(spec.get('cfg_scale', 4.0)),
                cfg_tau_min=float(spec.get('cfg_tau_min', 0.15)),
                cfg_tau_max=float(spec.get('cfg_tau_max', 0.80)),
                cfg_rescale_phi=float(spec.get('cfg_rescale_phi', 0.65)),
                sobolev_noise_scale=0.5,
                sobolev_white_mix=float(spec.get('sobolev_white_mix', 0.0)),
                sobolev_gate_kappa=2.5,
                use_self_cond=True,
                per_branch_self_cond=True,
                sbf_projector=sbf,
                sbf_context=sbf_ctx,
                generator=gen,
            )
            tr_c, r6_c, cp_c = model.norm_cfg.decode(x_hat)
            r6_c = safe_rot6d_for_fk(r6_c, eps=1e-3)

        origin_t = torch.tensor(origin_xz_np, device=device, dtype=torch.float32).view(1, 3)
        yaw_t = torch.tensor([yaw0_rad], device=device, dtype=torch.float32)
        world = uncanonicalize_se2_window_torch(tr_c, r6_c, origin_t, yaw_t)
        tr_w = world['transl']
        r6_w = world['body_rot6d']

        if win_idx == 0:
            tr_world_parts.append(tr_w)
            r6_world_parts.append(r6_w)
            cp_world_parts.append(cp_c)
            accumulated = WINDOW_FRAMES
        else:
            tr_world_parts.append(tr_w[:, :, OVERLAP_FRAMES:])
            r6_world_parts.append(r6_w[:, :, OVERLAP_FRAMES:])
            cp_world_parts.append(cp_c[:, :, OVERLAP_FRAMES:])
            accumulated += STRIDE_FRAMES
        win_idx += 1

    tr_full = torch.cat(tr_world_parts, dim=2)[0, 0, :target_frames].detach().cpu().numpy()
    r6_full = torch.cat(r6_world_parts, dim=2)[0, 0, :target_frames].detach().cpu().numpy()
    return tr_full, r6_full, win_idx


def run_batch(args, state=None):
    state = {} if state is None else state
    started = time.monotonic()
    jobs = json.loads(Path(args.batch).read_text())
    if not jobs or any(validate_spec(j['spec']) != KORA2_MODEL for j in jobs):
        raise ValueError('A Kora 2 batch must contain only pinned Kora 2 jobs')
    if any('edit' in job for job in jobs):
        raise ValueError('Kora 2 Preview 暂不支持局部语义编辑，请使用 Kimodo 执行局部修复')

    paths = kora2_paths(ROOT)
    os.environ.update(
        HF_HUB_OFFLINE='1',
        TRANSFORMERS_OFFLINE='1',
        TOKENIZERS_PARALLELISM='false',
    )
    import numpy as np
    import torch

    if not state.get('threads_set'):
        torch.set_num_threads(2)
        torch.set_num_interop_threads(1)
        state['threads_set'] = True
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable for Kora 2 generation')

    profile = cache_profile(ROOT, KORA2_MODEL)
    identity = digest(profile)
    if state.get('identity') not in (None, identity):
        raise RuntimeError('Kora 2 assets changed; restart the idle worker')
    state['identity'] = identity

    def valid(job):
        return Path(job['features']).is_file() and read_metadata(job['features']).get('cache_profile') == profile

    timings = {'encode_seconds': 0.0, 'generate_seconds': 0.0, 'write_seconds': 0.0}
    missing_jobs = [job for job in jobs if not valid(job)]
    if missing_jobs:
        if args.stage == 'generate':
            raise ValueError('Kora 2 text features are missing or outdated')
        from g2h.kora2_runtime.data.text_cache import OnlineQwen3TextEncoder

        if not (paths['qwen3'] / 'config.json').is_file():
            raise RuntimeError('Missing local Qwen3-Embedding-4B weights: ' + str(paths['qwen3']))
        t_enc = time.monotonic()
        encoder = OnlineQwen3TextEncoder(str(paths['qwen3']), max_tokens=64, device='cuda:0')
        unique_texts: list[str] = []
        seen: set[str] = set()
        for job in missing_jobs:
            t = job['spec']['text']
            if t not in seen:
                seen.add(t)
                unique_texts.append(t)
        tokens_all, masks_all = encoder.encode_batch(unique_texts)
        encoded_map = {
            text: (tokens_all[i : i + 1].to(torch.float16).contiguous(), masks_all[i : i + 1].bool().contiguous())
            for i, text in enumerate(unique_texts)
        }
        # Immediately release Qwen3-Embedding-4B (~8.2 GB) so production VRAM stays lean.
        encoder._model = None
        encoder._tokenizer = None
        del encoder
        gc.collect()
        torch.cuda.empty_cache()
        timings['encode_seconds'] += time.monotonic() - t_enc

        for job in missing_jobs:
            tok, msk = encoded_map[job['spec']['text']]
            path = Path(job['features'])
            temp = path.with_suffix('.tmp')
            torch.save({'tokens': tok, 'masks': msk}, temp)
            os.replace(temp, path)
            write_json(metadata_path(path), {'cache_profile': profile, 'execution_device': 'qwen3_4b_cuda_bfloat16'})

    if args.stage == 'encode':
        return {
            'seconds': round(time.monotonic() - started, 3),
            'model': KORA2_MODEL,
            'timings': {k: round(v, 3) for k, v in timings.items()},
        }

    from g2h.human_rig import load as load_human_rig
    from g2h.kora2_adapter import to_kinora_arrays
    from g2h.kora2_runtime.certifier.sbf_projector import SBFConfig, SBFProjector
    from g2h.kora2_runtime.data.dataset_v2 import extract_morph_feature
    from g2h.kora2_runtime.models.joint_flow import JointFlowConfig, JointFlowDiT, JointNormConfig
    from g2h.kora2_runtime.schema.foundation_v2 import HUMAN28_CAPSULE_SPECS

    device = torch.device('cuda:0')
    if 'model' not in state:
        ckpt = torch.load(paths['checkpoint'], map_location='cpu', weights_only=False)
        cfg_dict = dict(ckpt['config'])
        if isinstance(cfg_dict.get('norm'), dict):
            cfg_dict['norm'] = JointNormConfig(**cfg_dict['norm'])
        cfg = JointFlowConfig(**cfg_dict)
        model = JointFlowDiT(cfg).to(device).eval()
        model.load_state_dict(ckpt['state_dict'])
        state['model'] = model
        state['ckpt_step'] = int(ckpt.get('step', 0))
        del ckpt
        gc.collect()
    model = state['model']

    if 'rest' not in state:
        rest, parents = load_human_rig()
        caps = np.asarray([float(spec[2]) for spec in HUMAN28_CAPSULE_SPECS], dtype=np.float32)
        state['rest'] = rest
        state['parents'] = parents
        state['rest_t'] = torch.as_tensor(rest, device=device, dtype=torch.float32).view(1, 1, 52, 3)
        state['caps_t'] = torch.as_tensor(caps, device=device, dtype=torch.float32).view(1, 1, 28)
        state['morph_t'] = torch.as_tensor(extract_morph_feature(rest), device=device, dtype=torch.float32).view(1, 1, -1)

    rest, parents = state['rest'], state['parents']
    rest_t, caps_t, morph_t = state['rest_t'], state['caps_t'], state['morph_t']

    for job in jobs:
        path = Path(job['motion'])
        spec = job['spec']
        scene = spec.get('scene')
        scene_digest = digest(scene) if scene is not None else None
        if path.exists():
            meta = read_metadata(path)
            if (meta.get('generation_profile_sha256') != identity
                    or meta.get('scene_request_sha256') != scene_digest):
                raise ValueError('Existing output has a different Kora 2 identity')
            continue

        feat = torch.load(job['features'], map_location='cpu', weights_only=True)
        tokens = feat['tokens'].float().to(device)
        masks = feat['masks'].bool().to(device)
        if tokens.ndim != 3 or masks.ndim != 2 or not torch.isfinite(tokens).all():
            raise ValueError('Invalid Kora 2 text feature cache')

        target_frames = round(float(spec['duration_s']) * 30)
        keyframe_preflight = None
        audit_path = None
        if scene is not None:
            from g2h.human_interaction_preflight import preflight

            scene, keyframe_preflight = preflight(scene, target_frames, rest, parents)
            audit_path = path.with_suffix('.preflight.json')
            write_json(audit_path, keyframe_preflight)

        seed = int(spec.get('inference_seed', spec['seed']))
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

        sbf = SBFProjector(SBFConfig(final_polish_steps=int(spec.get('sbf_polish_steps', 8))))
        begin = time.monotonic()
        tr_np, r6_np, n_windows = _generate_long_motion(
            model,
            tokens,
            masks,
            rest_t,
            caps_t,
            morph_t,
            sbf,
            target_frames,
            spec,
            seed,
            scene,
            device,
        )
        torch.cuda.synchronize()
        timings['generate_seconds'] += time.monotonic() - begin

        arrays, conversion = to_kinora_arrays(
            tr_np,
            r6_np,
            rest,
            parents,
            fps=30,
            preserve_root=(scene is not None),
            post_smooth=spec.get('post_smooth', 'savgol-7-3'),
        )
        if len(arrays['native_transl']) != target_frames:
            raise ValueError('Kora 2 returned the wrong frame count')

        scene_report = None
        if scene is not None:
            from g2h import human_interaction

            arrays.update(rest_joints=rest, parents=parents)
            arrays['scene_spec_json'] = human_interaction.encode(scene)
            response_audit = None
            if scene.get('attachments'):
                from g2h.object_response import couple_grasped_objects

                arrays, scene, response_audit = couple_grasped_objects(arrays, scene, rest, parents)
            scene_report = human_interaction.report(arrays, scene, rest, parents)
            if response_audit is not None:
                scene_report['object_response'] = response_audit
            from g2h.human_interaction_repair import personal_wrist_misses, repair

            if ((scene.get('carry_grip') and not scene.get('attachments'))
                    or scene_report['max_skeleton_penetration_m'] > human_interaction.MAX_PENETRATION_M
                    or personal_wrist_misses(scene, scene_report)):
                updated, audit = repair(arrays, scene, rest, parents, quality=scene_report)
                if updated is not arrays:
                    with tempfile.NamedTemporaryFile(dir=path.parent) as handle:
                        np.savez_compressed(handle, **arrays)
                        handle.flush()
                        os.fsync(handle.fileno())
                        handle.seek(0)
                        sha256 = hashlib.sha256(handle.read()).hexdigest()
                        original = path.with_name(f'{path.stem}.unrepaired-{sha256}.npz')
                        try:
                            os.link(handle.name, original)
                        except FileExistsError:
                            with original.open('rb') as existing:
                                if hashlib.sha256(existing.read()).hexdigest() != sha256:
                                    raise ValueError('保存的原始候选校验失败')
                    audit.update(original_sha256=sha256, original_npz=original.name)
                    arrays = updated
                    if scene.get('attachments'):
                        from g2h.object_response import couple_grasped_objects

                        arrays, scene, response_audit = couple_grasped_objects(arrays, scene, rest, parents)
                    scene_report = human_interaction.report(arrays, scene, rest, parents)
                    if response_audit is not None:
                        scene_report['object_response'] = response_audit
                scene_report['repair'] = audit
            scene_report['keyframe_preflight'] = {
                'version': keyframe_preflight['version'],
                'audit_file': audit_path.name,
                'repaired_frames': [
                    key['frame'] for key in keyframe_preflight['keyframes'] if key.get('status') == 'repaired'
                ],
            }
            if not scene_report['passed']:
                rejected = path.with_name(path.stem + '.quarantine.npz')
                if not rejected.exists():
                    with rejected.open('xb') as handle:
                        np.savez_compressed(handle, **arrays)
                    write_json(metadata_path(rejected), scene_report)
                scene_report['warning'] = '；'.join(scene_report['failures'])[:200]

        begin = time.monotonic()
        temp = path.with_suffix('.tmp')
        with temp.open('wb') as handle:
            np.savez_compressed(handle, **arrays)
        write_json(metadata_path(path), {
            'runtime_version': 'kora2-preview-v1',
            'generator_name': KORA2_MODEL,
            'checkpoint_step': state.get('ckpt_step', 0),
            'windows': n_windows,
            'generation_profile_sha256': identity,
            'generation_profile': profile,
            'effective_seed': seed,
            'generator_identity_kind': 'file-stat-v1',
            'feature': _compact_feature_meta(read_metadata(job['features']), profile),
            'generator_checkpoint': file_identity(paths['checkpoint']),
            'generation_device': 'cuda:0',
            'generation_batch_size': 1,
            'torch_version': torch.__version__,
            'conversion': conversion,
            'persistent': bool(getattr(args, 'persistent', False)),
            **({'scene': scene_report, 'scene_request_sha256': scene_digest,
                'scene_conditioning_sha256': digest(scene)} if scene is not None else {}),
        })
        os.replace(temp, path)
        timings['write_seconds'] += time.monotonic() - begin

    state['batches'] = state.get('batches', 0) + 1
    return {
        'seconds': round(time.monotonic() - started, 3),
        'worker_batches': state['batches'],
        'model': KORA2_MODEL,
        'model_resident': True,
        'encoder_resident': False,
        'timings': {k: round(v, 3) for k, v in timings.items()},
    }
