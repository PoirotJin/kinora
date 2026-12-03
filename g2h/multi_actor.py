"""Generalized 1-to-4 actor scene planner and multi-actor quality report."""
import copy
import re
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from . import human_interaction
from .human_rig import load
from .kimodo_adapter import fk

VERSION = 'multi-actor-v1'
MIN_PELVIS_CLEARANCE_M = 0.32
HANDSHAKE_GAP_MAX_M = 0.075
CARRY_AGREEMENT_MAX_M = 0.08
_MAX_ROTVEC = 3.141592


def _round_rotvecs(rows):
    out = []
    for row in rows:
        vec = np.asarray(row, dtype=float)
        if np.linalg.norm(vec) > np.pi:
            vec = Rotation.from_rotvec(vec).as_rotvec()
        out.append([
            max(-_MAX_ROTVEC, min(_MAX_ROTVEC, round(float(v), 6))) if v else 0
            for v in vec
        ])
    return out


def _arms_down_rotvecs():
    rotvecs = np.zeros((21, 3))
    rotvecs[15, 2] = -1.4
    rotvecs[16, 2] = 1.4
    return [[round(float(v), 6) if v else 0 for v in row] for row in rotvecs]


def _wrap_deg(angle):
    return ((float(angle) + 180.0) % 360.0) - 180.0


def _squat_angles(target_y, rest, parents):
    """Return (pelvis_y, body_rotvecs_21) keeping soles at Y=0.005 while lowering shoulders to reach target_y."""
    angles = np.zeros((52, 3))
    angles[16, 2], angles[17, 2] = -1.4, 1.4
    if target_y >= 1.08:
        return 0.915, angles
    need = float(np.clip((1.08 - target_y) / 0.70, 0.0, 1.0))
    hip_bend = 0.25 + 1.15 * need
    spine_lean = 0.12 + 0.45 * need
    angles[1, 0] = angles[2, 0] = -hip_bend
    angles[4, 0] = angles[5, 0] = 2.0 * hip_bend
    angles[7, 0] = angles[8, 0] = -hip_bend
    angles[3, 0] = 0.6 * spine_lean
    angles[6, 0] = 0.4 * spine_lean
    pose, _ = fk(Rotation.from_rotvec(angles).as_matrix()[None], rest, parents)
    sole_y = float(pose[0, [10, 11], 1].min())
    pelvis_y = float(rest[0, 1] - sole_y + 0.005)
    return pelvis_y, angles


def _ensure_english_prompt(text, fallback):
    if not isinstance(text, str) or not text.strip():
        return fallback
    cleaned = ' '.join(text.strip().split())
    if not cleaned.startswith('A person '):
        cleaned = 'A person ' + cleaned[0].lower() + cleaned[1:]
    words = cleaned.split()
    if len(words) < 8:
        cleaned = cleaned.rstrip('.') + ' with balanced posture and clear limb spacing.'
    elif len(words) > 120:
        cleaned = ' '.join(words[:120])
    if len(cleaned) > 2000:
        cleaned = cleaned[:2000].rsplit(' ', 1)[0]
    return cleaned


def _resolve_actor_index(ref, actors, id_map):
    if type(ref) is int and 0 <= ref < len(actors):
        return ref
    if isinstance(ref, str) and ref in id_map:
        return id_map[ref]
    raise ValueError(f'无效交互角色索引：{ref}')


def _finite_number(value, message):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(message)
    val = float(value)
    if not np.isfinite(val):
        raise ValueError(message)
    return val


def _finite_vector(value, length, message):
    if not isinstance(value, (list, tuple, np.ndarray)) or len(value) != length:
        raise ValueError(message)
    if any(isinstance(v, bool) for v in value):
        raise ValueError(message)
    try:
        arr = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(message) from exc
    if arr.shape != (length,) or not np.isfinite(arr).all():
        raise ValueError(message)
    return arr


def _actor_start(actor, index):
    xz = actor.get('start_xz_m')
    if xz is None and ('x' in actor or 'z' in actor):
        xz = [actor.get('x', 0.0), actor.get('z', 0.0)]
    if xz is None:
        xz = [index * 1.2, 0.0]
    arr = _finite_vector(xz, 2, '无效角色起始坐标')
    if np.max(np.abs(arr)) > 100.0:
        raise ValueError('无效角色起始坐标')
    heading = _finite_number(actor.get('heading_deg', 0.0), '无效角色初始朝向')
    if abs(heading) > 360.0:
        raise ValueError('无效角色初始朝向')
    return arr, heading


def _safe_prop_id(raw, default):
    if isinstance(raw, str) and re.fullmatch(r'[a-zA-Z0-9_-]{1,40}', raw):
        return raw
    return default


def _merge_objects(primary, extras, limit=16):
    seen = {obj['id'] for obj in primary}
    merged = [copy.deepcopy(obj) for obj in primary]
    for obj in extras:
        if obj['id'] not in seen and len(merged) < limit:
            merged.append(copy.deepcopy(obj))
            seen.add(obj['id'])
    return merged


def _ensure_frame0_ground_pose(scene, start_xz, heading, frames):
    if not isinstance(scene, dict):
        raise ValueError('角色场景配置必须为对象')
    scene = copy.deepcopy(scene)
    if scene.get('objects') is not None and (
        not isinstance(scene['objects'], list) or not all(isinstance(o, dict) for o in scene['objects'])
    ):
        raise ValueError('场景物体列表无效')
    if not scene.get('objects'):
        scene['objects'] = [{
            'id': 'floor-anchor',
            'center_m': [round(float(start_xz[0]), 6), 0.005, round(float(start_xz[1]), 6)],
            'size_m': [0.32, 0.01, 0.32],
            'heading_deg': 0.0,
        }]
    if not scene.get('waypoints'):
        scene['waypoints'] = [{'frame': 0, 'xz_m': [round(float(start_xz[0]), 6), round(float(start_xz[1]), 6)],
                               'heading_deg': round(float(heading), 4)}]
    elif not isinstance(scene['waypoints'], list) or not isinstance(scene['waypoints'][0], dict):
        raise ValueError('无效的人体场景路径点')
    elif scene['waypoints'][0].get('frame') != 0:
        scene['waypoints'].insert(0, {'frame': 0, 'xz_m': [round(float(start_xz[0]), 6), round(float(start_xz[1]), 6)],
                                      'heading_deg': round(float(heading), 4)})
    wp0 = scene['waypoints'][0]
    if 'xz_m' not in wp0 or 'heading_deg' not in wp0:
        raise ValueError('无效的人体场景路径点')
    wp0_xz = _finite_vector(wp0['xz_m'], 2, '无效的人体场景路径点')
    wp0_heading = _finite_number(wp0['heading_deg'], '无效的人体场景路径点')
    keyframes = scene.get('keyframes', [])
    if not isinstance(keyframes, list) or not all(isinstance(k, dict) and 'frame' in k for k in keyframes):
        raise ValueError('无效的物体相对人体关键帧')
    kf_frames = {k['frame'] for k in keyframes}
    if 0 not in kf_frames and len(keyframes) < 32:
        world_pelvis = np.array([float(wp0_xz[0]), 0.915, float(wp0_xz[1])])
        obj = None
        for cand in scene['objects']:
            if not {'id', 'center_m', 'heading_deg'} <= set(cand) or not isinstance(cand['id'], str):
                raise ValueError('无效的场景物体字段')
            _finite_vector(cand['center_m'], 3, '无效的场景物体字段')
            _finite_number(cand['heading_deg'], '无效的场景物体字段')
            try:
                c0_cand = human_interaction.object_centers(cand, frames)[0]
            except (TypeError, ValueError, KeyError, IndexError) as exc:
                raise ValueError('无效的场景物体字段') from exc
            if abs(0.915 - float(c0_cand[1])) <= 5.0 or 'asset_version' in cand:
                obj = cand
                break
        if obj is None and len(scene['objects']) < 16:
            existing_ids = {o.get('id') for o in scene['objects']}
            anchor_id = 'floor-anchor'
            suffix = 1
            while anchor_id in existing_ids:
                anchor_id = f'floor-anchor-{suffix}'
                suffix += 1
            obj = {
                'id': anchor_id,
                'center_m': [round(float(wp0_xz[0]), 6), 0.005, round(float(wp0_xz[1]), 6)],
                'size_m': [0.32, 0.01, 0.32],
                'heading_deg': 0.0,
            }
            scene['objects'].append(obj)
        if obj is not None:
            c0 = human_interaction.object_centers(obj, frames)[0]
            obj_heading = _finite_number(obj['heading_deg'], '无效的场景物体字段')
            inv = Rotation.from_euler('y', obj_heading, degrees=True).inv()
            offset = inv.apply(world_pelvis - c0)
            key0 = {
                'frame': 0,
                'object_id': obj['id'],
                'pelvis_offset_m': [round(float(v), 6) for v in offset],
                'heading_deg': round(_wrap_deg(wp0_heading - obj_heading), 4),
                'body_rotvecs': _arms_down_rotvecs(),
            }
            scene['keyframes'] = sorted([key0, *keyframes], key=lambda k: k['frame'])
    return scene


def _solve_interaction_pair(kind, frames, start_a, heading_a0, start_b, heading_b0,
                            interaction, payload_objects, rest, parents, index):
    carrying = kind == 'co_carry'
    default_start = max(1, round(0.24 * (frames - 1)))
    default_end = min(frames - 1, round(0.78 * (frames - 1)) + 1)
    s_frame = interaction.get('start_frame')
    e_frame = interaction.get('end_frame')
    if (s_frame is not None and type(s_frame) is not int) or (e_frame is not None and type(e_frame) is not int):
        raise ValueError('无效交互时间窗')
    s_frame = default_start if s_frame is None else s_frame
    e_frame = default_end if e_frame is None else e_frame
    if not 0 <= s_frame < e_frame <= frames:
        raise ValueError('无效交互时间窗')

    t_lo = s_frame
    t_hi = e_frame - 1
    times = sorted({round(t) for t in np.linspace(t_lo, t_hi, 15 if carrying else 7)})
    if t_lo not in times:
        times.insert(0, t_lo)
    if t_hi not in times:
        times.append(t_hi)
    times = sorted(set(times))

    prop_id = _safe_prop_id(
        interaction.get('object_id'),
        ('shared-box' if index == 0 else f'shared-box-{index}') if carrying
        else ('hand-contact' if index == 0 else f'hand-contact-{index}'),
    )
    existing = next((o for o in payload_objects if o.get('id') == prop_id), None)

    if carrying:
        if interaction.get('size_m') is not None:
            size = _finite_vector(interaction['size_m'], 3, '无效合抬箱体尺寸')
        elif existing is not None:
            if 'size_m' not in existing:
                raise ValueError('无效合抬箱体尺寸')
            size = _finite_vector(existing['size_m'], 3, '无效合抬箱体尺寸')
        else:
            size = np.array([0.58, 0.38, 0.42])
        if min(size) < 0.01:
            raise ValueError('无效合抬箱体尺寸')
    else:
        size = np.array([0.01, 0.01, 0.01])

    if interaction.get('xz_m') is not None:
        mid_xz = _finite_vector(interaction['xz_m'], 2, '无效交互中心坐标')
    elif 'x' in interaction or 'z' in interaction:
        mid_xz = np.array([
            _finite_number(interaction.get('x', 0.0), '无效交互中心坐标'),
            _finite_number(interaction.get('z', 0.0), '无效交互中心坐标'),
        ])
    elif existing is not None:
        if 'center_m' not in existing:
            raise ValueError('无效交互中心坐标')
        mid_xz = _finite_vector(existing['center_m'], 3, '无效交互中心坐标')[[0, 2]]
    else:
        mid_xz = 0.5 * (start_a + start_b)

    delta_ab = start_b - start_a
    dist_ab = float(np.linalg.norm(delta_ab))
    dir_ab = delta_ab / dist_ab if dist_ab > 1e-4 else np.array([0.0, 1.0])
    if carrying and existing is not None and 'heading_deg' in existing:
        prop_heading = _finite_number(existing['heading_deg'], '无效合抬箱体朝向')
    else:
        prop_heading = float(np.rad2deg(np.arctan2(dir_ab[0], dir_ab[1])))
    prop_rot = Rotation.from_euler('y', prop_heading, degrees=True)
    prop_fwd = prop_rot.apply([0.0, 0.0, 1.0])[[0, 2]]
    if float(np.dot(start_a - mid_xz, prop_fwd)) <= float(np.dot(start_b - mid_xz, prop_fwd)):
        sides = (-1, 1)
    else:
        sides = (1, -1)

    if carrying:
        if existing is not None:
            if 'center_m' not in existing:
                raise ValueError('无效合抬箱体坐标')
            center_y = float(_finite_vector(existing['center_m'], 3, '无效合抬箱体坐标')[1])
        else:
            default_cy = 1.02 if size[1] <= 0.45 else max(size[1] / 2.0, min(1.02, 1.25 - size[1] / 2.0))
            center_y = _finite_number(interaction.get('center_y_m', default_cy), '无效合抬箱体高度')
        lift_m = _finite_number(
            interaction.get('lift_m') if interaction.get('lift_m') is not None else 0.08,
            '无效箱体抬升高度',
        )
        if not -0.5 <= lift_m <= 1.2:
            raise ValueError('无效箱体抬升高度')
        if interaction.get('to_xz_m') is not None:
            dest_xz = _finite_vector(interaction['to_xz_m'], 2, '无效目标搬运坐标')
        else:
            dest_xz = mid_xz + np.array([1.1, 0.0])
        delta_xz = dest_xz - mid_xz
        center = np.array([float(mid_xz[0]), center_y, float(mid_xz[1])])
        low_start = center_y < 0.70

        def displacement(frame):
            if t_hi <= t_lo:
                return np.zeros(3)
            u = float(np.clip((frame - t_lo) / (t_hi - t_lo), 0.0, 1.0))
            if low_start:
                u_y = float(np.clip(u / 0.30, 0.0, 1.0))
                dy = lift_m * (3.0 * u_y * u_y - 2.0 * u_y * u_y * u_y)
                u_xz = float(np.clip((u - 0.25) / 0.75, 0.0, 1.0))
                s_xz = u_xz * u_xz * (3.0 - 2.0 * u_xz)
                return np.array([delta_xz[0] * s_xz, dy, delta_xz[1] * s_xz])
            s = u * u * (3.0 - 2.0 * u)
            return np.array([delta_xz[0] * s, lift_m * np.sin(np.pi * u), delta_xz[1] * s])
    else:
        center = np.array([float(mid_xz[0]), 1.16, float(mid_xz[1])])

        def displacement(frame):
            if t_hi <= t_lo:
                return np.zeros(3)
            u = float(np.clip((frame - t_lo) / (t_hi - t_lo), 0.0, 1.0))
            return np.array([0.0, 0.045 * np.sin(4.0 * np.pi * u), 0.0])

    track_frames = sorted({0, *times, frames - 1})
    prop = {
        'id': prop_id,
        'center_m': [round(float(v), 6) for v in center],
        'size_m': [round(float(v), 6) for v in size],
        'heading_deg': round(prop_heading, 4),
        'trajectory': [
            {'frame': int(t), 'center_m': [round(float(v), 6) for v in (center + displacement(t))]}
            for t in track_frames
        ],
    }
    prop['trajectory'][0] = {'frame': 0, 'center_m': list(prop['center_m'])}

    arms_down = _arms_down_rotvecs()
    plans = []
    standoff = float(size[2] / 2.0 + 0.37) if carrying else 0.35
    ax = min(0.23, float(size[0] / 2.0), max(0.01, float(size[0] / 2.0) - 0.02))
    has_frame0_contact = 0 in times
    has_last_frame_contact = (frames - 1) in times
    for side, start_xz_i, heading_0 in zip(sides, (start_a, start_b), (heading_a0, heading_b0)):
        actor_heading = _wrap_deg(prop_heading + (0.0 if side == -1 else 180.0))
        yaw = Rotation.from_euler('y', actor_heading, degrees=True)
        local_stance = np.array([0.0, 0.0, side * standoff])
        world_stance_offset = prop_rot.apply(local_stance)
        arms = [(20, 16, 18), (21, 17, 19)] if carrying else [(21, 17, 19)]
        anchors = {
            joint: ([(-side if joint == 20 else side) * ax, float(size[1] / 2.0), float(side * size[2] / 2.0)]
                    if carrying else [0.0, 0.0, float(side * 0.005)])
            for joint, _, _ in arms
        }

        def stance_xz(t):
            delta = displacement(t)
            return np.array([center[0] + world_stance_offset[0] + delta[0],
                             center[2] + world_stance_offset[2] + delta[2]])

        keys = []
        path = []
        if not has_frame0_contact:
            p0 = np.array([float(start_xz_i[0]), 0.915, float(start_xz_i[1])])
            c0 = center + displacement(0)
            keys.append({
                'frame': 0,
                'object_id': prop_id,
                'pelvis_offset_m': [round(float(v), 6) for v in prop_rot.inv().apply(p0 - c0)],
                'heading_deg': round(_wrap_deg(heading_0 - prop_heading), 4),
                'body_rotvecs': arms_down,
            })
            path.append({
                'frame': 0,
                'xz_m': [round(float(start_xz_i[0]), 6), round(float(start_xz_i[1]), 6)],
                'heading_deg': round(_wrap_deg(heading_0), 4),
            })

        for t in times:
            ct = center + displacement(t)
            target_rim_y = float(ct[1] + (size[1] / 2.0 if carrying else 0.0))
            pelvis_y, base_angles = _squat_angles(target_rim_y, rest, parents)
            xz_t = stance_xz(t)
            pelvis = np.array([xz_t[0], pelvis_y, xz_t[1]])
            angles = base_angles.copy()
            angles[0] = yaw.as_rotvec()
            for wrist, shoulder, elbow in arms:
                target = ct + prop_rot.apply(anchors[wrist])
                initial = np.r_[angles[shoulder], [0.0, 0.3 if wrist == 20 else -0.3, 0.0]]

                def residual(v):
                    angles[[shoulder, elbow]] = v.reshape(2, 3)
                    positions, _ = fk(Rotation.from_rotvec(angles).as_matrix()[None], rest, parents)
                    return np.r_[positions[0, wrist] + pelvis - rest[0] - target, 0.003 * (v - initial)]

                solution = least_squares(residual, initial, max_nfev=80)
                error = float(np.linalg.norm(residual(solution.x)[:3]))
                if carrying:
                    _, global_rot = fk(Rotation.from_rotvec(angles).as_matrix()[None], rest, parents)
                    neutral_axis = np.array([1.0 if wrist == 20 else -1.0, 0.0, 0.0])
                    local_axis = global_rot[0, elbow].T @ prop_rot.apply([0.0, 0.08, -side])
                    local_axis /= np.linalg.norm(local_axis)
                    axis = np.cross(neutral_axis, local_axis)
                    axis_norm = float(np.linalg.norm(axis))
                    dot = float(np.dot(neutral_axis, local_axis))
                    if axis_norm > 1e-8:
                        angle = float(np.arctan2(axis_norm, dot))
                        angles[wrist] = axis / axis_norm * angle
                    elif dot < 0.0:
                        angles[wrist] = np.array([0.0, 1.0, 0.0]) * np.pi
                if error > 0.018:
                    raise ValueError('共享接触点超出手臂可达范围')
            keys.append({
                'frame': int(t),
                'object_id': prop_id,
                'pelvis_offset_m': [round(float(v), 6) for v in prop_rot.inv().apply(pelvis - ct)],
                'heading_deg': round(_wrap_deg(actor_heading - prop_heading), 4),
                'body_rotvecs': _round_rotvecs(angles[1:22]),
            })
            path.append({
                'frame': int(t),
                'xz_m': [round(float(xz_t[0]), 6), round(float(xz_t[1]), 6)],
                'heading_deg': round(_wrap_deg(actor_heading), 4),
            })

        if not has_last_frame_contact:
            end_xz = stance_xz(frames - 1)
            p_end = np.array([end_xz[0], 0.915, end_xz[1]])
            c_end = center + displacement(frames - 1)
            keys.append({
                'frame': frames - 1,
                'object_id': prop_id,
                'pelvis_offset_m': [round(float(v), 6) for v in prop_rot.inv().apply(p_end - c_end)],
                'heading_deg': round(_wrap_deg(actor_heading - prop_heading), 4),
                'body_rotvecs': arms_down,
            })
            path.append({
                'frame': frames - 1,
                'xz_m': [round(float(end_xz[0]), 6), round(float(end_xz[1]), 6)],
                'heading_deg': round(_wrap_deg(actor_heading), 4),
            })

        contacts = [
            {
                'start_frame': s_frame,
                'end_frame': e_frame,
                'object_id': prop_id,
                'joint_index': wrist,
                'anchor_m': [round(float(v), 6) for v in anchors[wrist]],
                'tolerance_m': 0.05,
            }
            for wrist, _, _ in arms
        ]
        scene_objects = _merge_objects([prop], [o for o in payload_objects if o.get('id') != prop_id])
        plan_scene = {
            'kind': human_interaction.VERSION,
            'objects': scene_objects,
            'waypoints': path,
            'keyframes': keys,
            'contacts': contacts,
        }
        if carrying:
            plan_scene['attachments'] = [{
                'object_id': prop_id,
                'start_frame': s_frame,
                'end_frame': e_frame,
                'mode': 'co_carry',
                'joints': [20, 21],
                'anchors_m': [[round(float(v), 6) for v in anchors[20]],
                              [round(float(v), 6) for v in anchors[21]]],
            }]
            if len(scene_objects) == 1:
                plan_scene['carry_grip'] = True
        plans.append(plan_scene)
    return plans


def build_multi_plans(payload):
    """Build synchronized human_interaction_v1 plans for 1..4 actors."""
    if not isinstance(payload, dict):
        raise ValueError('多角色规划参数必须为对象')
    duration = payload.get('duration')
    if type(duration) is not int or not 1 <= duration <= 120:
        raise ValueError('多角色场景时长须为 1–120 秒')
    frames = duration * 30
    actors = payload.get('actors')
    if not isinstance(actors, list) or not 1 <= len(actors) <= 4:
        raise ValueError('多角色场景需要 1–4 个角色')
    payload_objects = payload.get('objects', [])
    if not isinstance(payload_objects, list) or len(payload_objects) > 16 or not all(
        isinstance(o, dict) and isinstance(o.get('id'), str) for o in payload_objects
    ):
        raise ValueError('场景物体数量须为 0–16 个')
    if len({o['id'] for o in payload_objects}) != len(payload_objects):
        raise ValueError('重复的场景物体编号')
    interactions = payload.get('interactions', [])
    if not isinstance(interactions, list):
        raise ValueError('无效交互配置列表')

    rest, parents = load()
    id_map = {a['id']: i for i, a in enumerate(actors) if isinstance(a, dict) and isinstance(a.get('id'), str)}
    starts = []
    for i, actor in enumerate(actors):
        if not isinstance(actor, dict):
            raise ValueError('角色配置必须为对象')
        starts.append(_actor_start(actor, i))

    assigned_scenes = {}
    default_texts = {}
    used_prop_ids = set()
    for k, inter in enumerate(interactions):
        if not isinstance(inter, dict) or inter.get('kind') not in ('handshake', 'co_carry'):
            raise ValueError('交互类型仅支持 handshake 或 co_carry')
        pair_refs = inter.get('actors')
        if pair_refs is None:
            if len(actors) < 2:
                raise ValueError('双人交互需要至少 2 个角色')
            pair_refs = [0, 1]
        if not isinstance(pair_refs, (list, tuple)) or len(pair_refs) != 2:
            raise ValueError('每次交互需要恰好 2 个角色')
        ia = _resolve_actor_index(pair_refs[0], actors, id_map)
        ib = _resolve_actor_index(pair_refs[1], actors, id_map)
        if ia == ib:
            raise ValueError('交互角色不能相同')
        if ia in assigned_scenes or ib in assigned_scenes:
            raise ValueError('同一角色不能同时参与多个互斥交互')
        pair_scenes = _solve_interaction_pair(
            inter['kind'], frames,
            starts[ia][0], starts[ia][1],
            starts[ib][0], starts[ib][1],
            inter, payload_objects, rest, parents, k,
        )
        prop_id = pair_scenes[0]['objects'][0]['id']
        if prop_id in used_prop_ids:
            raise ValueError(f'重复的交互物体编号：{prop_id}')
        used_prop_ids.add(prop_id)
        assigned_scenes[ia] = pair_scenes[0]
        assigned_scenes[ib] = pair_scenes[1]
        text = ('A person faces a partner and extends the right arm to shake hands gently with the partner.'
                if inter['kind'] == 'handshake'
                else 'A person grasps a shared box with both hands and carries it smoothly together with a partner.')
        default_texts[ia] = text
        default_texts[ib] = text

    results = []
    for i, actor in enumerate(actors):
        start_xz, heading = starts[i]
        if i in assigned_scenes:
            scene = assigned_scenes[i]
            fallback = default_texts[i]
        elif actor.get('scene') is not None:
            if not isinstance(actor['scene'], dict):
                raise ValueError('角色场景配置必须为对象')
            scene = copy.deepcopy(actor['scene'])
            if payload_objects and not scene.get('carry_grip'):
                if 'objects' in scene and (
                    not isinstance(scene['objects'], list) or not all(isinstance(o, dict) and 'id' in o for o in scene['objects'])
                ):
                    raise ValueError('场景物体列表无效')
                scene['objects'] = _merge_objects(scene.get('objects', []), payload_objects)
            scene = _ensure_frame0_ground_pose(scene, start_xz, heading, frames)
            fallback = 'A person walks smoothly along the planned route with balanced posture and natural arm swing.'
        else:
            scene = _ensure_frame0_ground_pose({
                'kind': human_interaction.VERSION,
                'objects': copy.deepcopy(payload_objects) if payload_objects else [],
                'waypoints': [{
                    'frame': 0,
                    'xz_m': [round(float(start_xz[0]), 6), round(float(start_xz[1]), 6)],
                    'heading_deg': round(float(heading), 4),
                }],
                'keyframes': [],
                'contacts': [],
            }, start_xz, heading, frames)
            fallback = 'A person stands upright with balanced posture and relaxed arms beside the body.'

        human_interaction.check(scene, frames)
        text = _ensure_english_prompt(actor.get('text'), fallback)
        results.append({'text': text, 'duration': duration, 'scene': scene})
    return results


def multi_actor_report(plans, joints_list):
    """Measure per-actor contacts, shared handshake/carry distances, and pelvis clearance."""
    if (not isinstance(plans, (list, tuple)) or not isinstance(joints_list, (list, tuple))
            or not 1 <= len(plans) <= 4 or len(plans) != len(joints_list)):
        raise ValueError('多角色检查需要 1–4 个匹配的规划与关节轨迹')

    scenes = []
    for p in plans:
        sc = p['scene'] if isinstance(p, dict) and 'scene' in p else p
        if not isinstance(sc, dict) or not isinstance(sc.get('objects'), list):
            raise ValueError('无效的多角色场景规划')
        scenes.append(sc)
    try:
        tracks = [np.asarray(j, dtype=float) for j in joints_list]
    except (TypeError, ValueError) as exc:
        raise ValueError('角色骨架轨迹形状无效') from exc
    expected_shape = tracks[0].shape
    if tracks[0].ndim != 3 or expected_shape[1:] != (52, 3) or expected_shape[0] < 1:
        raise ValueError('角色骨架轨迹形状无效')
    for track in tracks:
        if track.shape != expected_shape or not np.isfinite(track).all():
            raise ValueError('所有角色必须使用相同帧数且包含有限三维坐标')

    frames = expected_shape[0]
    contacts = []
    failures = []
    actor_contact_index = {}

    for idx, (sc, track) in enumerate(zip(scenes, tracks)):
        obj_map = {}
        for obj in sc['objects']:
            if not isinstance(obj, dict) or not {'id', 'center_m', 'size_m', 'heading_deg'} <= set(obj) or not isinstance(obj['id'], str):
                raise ValueError('无效的场景物体字段')
            _finite_vector(obj['center_m'], 3, '无效的场景物体字段')
            _finite_vector(obj['size_m'], 3, '无效的场景物体字段')
            _finite_number(obj['heading_deg'], '无效的场景物体字段')
            obj_map[obj['id']] = obj
        raw_contacts = sc.get('contacts', [])
        if not isinstance(raw_contacts, list):
            raise ValueError('无效的接触配置列表')
        for c in raw_contacts:
            if not isinstance(c, dict) or not {'object_id', 'start_frame', 'end_frame', 'joint_index', 'anchor_m', 'tolerance_m'} <= set(c):
                raise ValueError('无效的接触配置项')
            if c['object_id'] not in obj_map:
                raise ValueError(f'接触物体不存在：{c["object_id"]}')
            obj = obj_map[c['object_id']]
            start, end = c['start_frame'], c['end_frame']
            if type(start) is not int or type(end) is not int or not 0 <= start < end <= frames:
                raise ValueError('接触时间窗超出动作帧数范围')
            joint_idx = c['joint_index']
            if type(joint_idx) is not int or not 0 <= joint_idx < 52:
                raise ValueError('无效的接触关节编号')
            anchor_vec = _finite_vector(c['anchor_m'], 3, '无效的接触锚点')
            tol = _finite_number(c['tolerance_m'], '无效的接触容差')
            if tol <= 0:
                raise ValueError('无效的接触容差')
            try:
                centers = human_interaction.object_centers(obj, frames)
            except (TypeError, ValueError, KeyError, IndexError) as exc:
                raise ValueError('无效的物体轨迹') from exc
            anchor_world = Rotation.from_euler('y', float(obj['heading_deg']), degrees=True).apply(anchor_vec)
            distal = track[start:end, joint_idx]
            distances = np.linalg.norm(distal - centers[start:end] - anchor_world, axis=1)
            max_err = float(distances.max())
            passed = bool(np.all(distances <= tol))
            entry = {
                'actor': idx + 1,
                'object_id': c['object_id'],
                'joint_index': joint_idx,
                'start_frame': start,
                'end_frame': end,
                'maximum_m': max_err,
                'tolerance_m': tol,
                'passed': passed,
            }
            contacts.append(entry)
            actor_contact_index.setdefault((c['object_id'], idx), []).append((c, obj, centers))
            if not passed:
                failures.append(f'角色 {idx + 1} 物体 {c["object_id"]} 关节 {joint_idx} 接触超差 {max_err:.3f}m')

    shared_interactions = []
    handshake_gap_max = None
    carry_gap_max = None
    by_obj = {}
    for (obj_id, actor_idx), items in actor_contact_index.items():
        by_obj.setdefault(obj_id, []).append((actor_idx, items))

    for obj_id, entries in by_obj.items():
        if len(entries) < 2:
            continue
        for p in range(len(entries)):
            for q in range(p + 1, len(entries)):
                ia, items_a = entries[p]
                ib, items_b = entries[q]
                cuts = sorted({
                    edge
                    for items in (items_a, items_b)
                    for c, _, _ in items
                    for edge in (c['start_frame'], c['end_frame'])
                })
                active_spans = []
                for seg_s, seg_e in zip(cuts, cuts[1:]):
                    if seg_e <= seg_s:
                        continue
                    act_a = [item for item in items_a if item[0]['start_frame'] <= seg_s and seg_e <= item[0]['end_frame']]
                    act_b = [item for item in items_b if item[0]['start_frame'] <= seg_s and seg_e <= item[0]['end_frame']]
                    if act_a and act_b:
                        if active_spans and active_spans[-1][-1][1] == seg_s:
                            active_spans[-1].append((seg_s, seg_e, act_a, act_b))
                        else:
                            active_spans.append([(seg_s, seg_e, act_a, act_b)])
                for span in active_spans:
                    s = span[0][0]
                    e = span[-1][1]
                    obj_a = span[0][2][0][1]
                    is_handshake = max(obj_a['size_m']) <= 0.05 or obj_id.startswith('hand-contact')
                    if is_handshake:
                        gap = max(
                            float(np.linalg.norm(
                                tracks[ia][seg_s:seg_e, ca['joint_index']] - tracks[ib][seg_s:seg_e, cb['joint_index']],
                                axis=1,
                            ).max())
                            for seg_s, seg_e, act_a, act_b in span
                            for ca, _, _ in act_a for cb, _, _ in act_b
                        )
                        passed = gap <= HANDSHAKE_GAP_MAX_M
                        handshake_gap_max = gap if handshake_gap_max is None else max(handshake_gap_max, gap)
                        shared_interactions.append({
                            'kind': 'handshake',
                            'object_id': obj_id,
                            'actors': [ia + 1, ib + 1],
                            'start_frame': s,
                            'end_frame': e,
                            'max_gap_m': gap,
                            'limit_m': HANDSHAKE_GAP_MAX_M,
                            'passed': passed,
                        })
                        if not passed:
                            failures.append(f'角色 {ia + 1}/{ib + 1} 握手手腕间距 {gap:.3f}m > {HANDSHAKE_GAP_MAX_M:.3f}m')
                    else:
                        def implied_center(idx_actor, active_items, seg_s, seg_e):
                            est = np.zeros((seg_e - seg_s, 3))
                            for c_item, obj_item, _ in active_items:
                                rot = Rotation.from_euler('y', obj_item['heading_deg'], degrees=True)
                                est += tracks[idx_actor][seg_s:seg_e, c_item['joint_index']] - rot.apply(c_item['anchor_m'])
                            return est / len(active_items)

                        gap = max(
                            float(np.linalg.norm(
                                implied_center(ia, act_a, seg_s, seg_e) - implied_center(ib, act_b, seg_s, seg_e),
                                axis=1,
                            ).max())
                            for seg_s, seg_e, act_a, act_b in span
                        )
                        passed = gap <= CARRY_AGREEMENT_MAX_M
                        carry_gap_max = gap if carry_gap_max is None else max(carry_gap_max, gap)
                        shared_interactions.append({
                            'kind': 'co_carry',
                            'object_id': obj_id,
                            'actors': [ia + 1, ib + 1],
                            'start_frame': s,
                            'end_frame': e,
                            'max_gap_m': gap,
                            'limit_m': CARRY_AGREEMENT_MAX_M,
                            'passed': passed,
                        })
                        if not passed:
                            failures.append(f'角色 {ia + 1}/{ib + 1} 合抬箱体中心偏差 {gap:.3f}m > {CARRY_AGREEMENT_MAX_M:.3f}m')

    if len(tracks) >= 2:
        min_clearance = min(
            float(np.linalg.norm(tracks[i][:, 0] - tracks[j][:, 0], axis=1).min())
            for i in range(len(tracks)) for j in range(i + 1, len(tracks))
        )
        clearance_passed = min_clearance >= MIN_PELVIS_CLEARANCE_M
        if not clearance_passed:
            failures.append(f'角色间骨盆最小净距 {min_clearance:.3f}m < {MIN_PELVIS_CLEARANCE_M:.3f}m')
    else:
        min_clearance = None
        clearance_passed = True

    passed = (
        all(c['passed'] for c in contacts)
        and all(s['passed'] for s in shared_interactions)
        and clearance_passed
    )
    report = {
        'version': VERSION,
        'actor_count': len(tracks),
        'passed': bool(passed),
        'contacts': contacts,
        'shared_interactions': shared_interactions,
        'min_pelvis_clearance_m': min_clearance,
        'min_pelvis_clearance_limit_m': MIN_PELVIS_CLEARANCE_M,
        'clearance_passed': bool(clearance_passed),
        'failures': failures,
    }
    if handshake_gap_max is not None:
        report['wrist_gap_max_m'] = handshake_gap_max
    if carry_gap_max is not None:
        report['carry_gap_max_m'] = carry_gap_max
    return report
