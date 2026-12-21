#!/usr/bin/env python3
"""Continuous GPU-daemon-backed batch retargeting backfill for all Public Collections.

Talks directly to `/run/motionfarm-eido.sock` (single GPU owner, zero multi-process VRAM contention)
to populate `casbot02_27dof`, `casbot02_23dof`, and `unitree_g1_23dof` retargets across all collections.
Pass 1 populates the first N items of every collection round-robin so every dataset immediately has
multi-robot retargets; Pass 2 completes the remaining items from smallest collection to largest.
"""
from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import hashlib
import json
import os
from pathlib import Path
import socket
import sqlite3
import struct
import sys
import time

import mujoco
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT = SCRIPT_DIR.parent
for p in (str(PROJECT), str(SCRIPT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from retarget_robots import model_path
import public_collections as pc
import rights_policy as rp
from motion_verdict import (
    VERDICT_CONFIG_SHA256,
    VERDICT_VERSION,
    compute_robot_bundle_sha256,
    verify_robot_arrays,
)

ENGINE_CODE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
_ROBOT_MODEL_CACHE: dict[str, tuple[object, str, str, list[tuple[str, str]]]] = {}


def _get_robot_model(robot_id: str):
    if robot_id in _ROBOT_MODEL_CACHE:
        return _ROBOT_MODEL_CACHE[robot_id]
    from retarget_quality import collision_pairs
    mp = model_path(robot_id)
    model = mujoco.MjModel.from_xml_path(str(mp))
    sha = hashlib.sha256(mp.read_bytes()).hexdigest()
    bsha = compute_robot_bundle_sha256(robot_id)
    try:
        pairs = collision_pairs(model, robot_id)
    except ValueError:
        pairs = []
    _ROBOT_MODEL_CACHE[robot_id] = (model, sha, bsha, pairs)
    return _ROBOT_MODEL_CACHE[robot_id]

ROBOT_FAMILIES = (
    ('casbot02_27dof', 'casbot02_27dof', 'EIDO CASBOT02 27-DoF'),
    ('casbot02_23dof', 'casbot02', 'EIDO CASBOT02 23-DoF'),
    ('unitree_g1_23dof', 'g1', 'EIDO Unitree G1 23-DoF'),
)


def _robot_contract(robot_id: str) -> tuple[str, list[str]]:
    mp = model_path(robot_id)
    m = mujoco.MjModel.from_xml_path(str(mp))
    return hashlib.sha256(mp.read_bytes()).hexdigest(), [m.joint(i).name for i in range(1, m.njnt)]


def _pad_22_to_52(kp: np.ndarray) -> np.ndarray:
    if kp.shape[1] >= 52:
        return kp
    out = np.zeros((kp.shape[0], 52, 3), dtype=np.float64)
    out[:, :22] = kp
    out[:, 22:37] = kp[:, 20:21]
    out[:, 37:52] = kp[:, 21:22]
    return out


def _align_dof(q_full: np.ndarray, src_names: list[str], target_names: list[str]) -> np.ndarray:
    idx_map = {n: i for i, n in enumerate(src_names)}
    out = np.zeros((q_full.shape[0], len(target_names)), dtype=np.float32)
    for j, name in enumerate(target_names):
        if name in idx_map:
            out[:, j] = q_full[:, idx_map[name]]
    return out


def _recv_exact(conn: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            raise ConnectionError('unexpected EOF from EIDO daemon')
        buf.extend(chunk)
    return bytes(buf)


def _call_daemon_retarget(sock_path: str, kp: np.ndarray, tr: np.ndarray, family: str, fps: float, job_id: str) -> dict:
    kp_c = np.ascontiguousarray(kp, dtype='<f8')
    tr_c = np.ascontiguousarray(tr, dtype='<f8')
    payload = kp_c.tobytes() + tr_c.tobytes()
    hdr = json.dumps({
        'op': 'retarget',
        'family': family,
        'src_fps': float(fps),
        'kp_shape': list(kp_c.shape),
        'tr_shape': list(tr_c.shape),
        'job_id': job_id,
    }, separators=(',', ':')).encode('utf-8')
    last_exc: Exception | None = None
    for attempt in range(6):
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
                conn.settimeout(300.0)
                conn.connect(sock_path)
                conn.sendall(struct.pack('>II', len(hdr), len(payload)) + hdr + payload)
                hlen, plen = struct.unpack('>II', _recv_exact(conn, 8))
                resp = json.loads(_recv_exact(conn, hlen).decode('utf-8'))
                body = _recv_exact(conn, plen) if plen else b''
            last_exc = None
            break
        except (FileNotFoundError, ConnectionRefusedError, ConnectionResetError, BrokenPipeError, ConnectionError) as exc:
            last_exc = exc
            if attempt >= 5:
                raise
            time.sleep(min(5.0, 1.0 + attempt))
    if last_exc is not None:
        raise last_exc
    if not resp.get('ok'):
        raise RuntimeError(resp.get('error') or 'daemon retarget failed')
    shapes = resp['shapes']
    rp_n = int(np.prod(shapes['root_pos'])) * 8
    rq_n = int(np.prod(shapes['root_quat_wxyz'])) * 8
    rp_arr = np.frombuffer(body[:rp_n], dtype='<f8').reshape(shapes['root_pos'])
    rq = np.frombuffer(body[rp_n:rp_n + rq_n], dtype='<f8').reshape(shapes['root_quat_wxyz'])
    qf = np.frombuffer(body[rp_n + rq_n:], dtype='<f8').reshape(shapes['q_full'])
    return {
        'root_pos': rp_arr,
        'root_quat_wxyz': rq,
        'q_full': qf,
        'joint_names': resp['joint_names'],
        'fps': float(resp.get('fps', fps)),
        'passed': bool(resp.get('passed', True)),
        'engine_version': resp.get('engine_version', 'eido'),
        'eido_checkpoint_sha256': str(resp.get('eido_checkpoint_sha256') or ''),
    }


def _worker_retarget_one(task: tuple) -> tuple:
    (
        sock_path,
        storage_str,
        cid,
        iid,
        src_rel,
        src_sha_db,
        robot_id,
        family,
        note_label,
        sha,
        joint_names,
    ) = task
    storage = Path(storage_str)
    src_path = storage / src_rel
    with np.load(src_path, allow_pickle=False) as d:
        raw_kp = d['native_keypoints3d'] if 'native_keypoints3d' in d else (
            d['keypoints3d'] if 'keypoints3d' in d else d['joints']
        )
        kp = _pad_22_to_52(np.asarray(raw_kp, dtype=np.float64))
        raw_tr = d['native_transl'] if 'native_transl' in d else (
            d['transl'] if 'transl' in d else np.zeros((len(kp), 3), dtype=np.float64)
        )
        tr = np.asarray(raw_tr, dtype=np.float64)
        fps = float(np.asarray(d.get('fps', 30.0)).reshape(-1)[0])
    if len(kp) < 4:
        return ('skip', cid, iid, robot_id, None, None, None)

    res = _call_daemon_retarget(sock_path, kp, tr, family, fps, f'pub:{cid}:{iid}:{robot_id}')
    dof = _align_dof(res['q_full'], list(res['joint_names']), joint_names)
    qpos = np.concatenate([res['root_pos'], res['root_quat_wxyz'], dof], axis=1).astype(np.float32)
    if not np.isfinite(qpos).all() or len(qpos) < 2:
        raise ValueError('non-finite qpos')
    out_fps = float(res['fps'])
    passed = bool(res['passed'])

    dst_rel = f'{cid}/retarget/{robot_id}/{iid}.npz'
    dst_path = storage / dst_rel
    model_obj, _msha, bundle_sha, col_pairs = _get_robot_model(robot_id)
    meta = json.dumps({
        'robot': robot_id,
        'robot_sha256': sha,
        'robot_bundle_sha256': bundle_sha,
        'engine': res['engine_version'],
        'engine_code_sha256': ENGINE_CODE_SHA256,
        'provenance_tier': 'eido_live',
        'passed': passed,
    })
    tmp_path = dst_path.with_suffix(f'.{os.getpid()}.npz.tmp')
    with open(tmp_path, 'wb') as tmp_f:
        np.savez_compressed(
            tmp_f,
            qpos=qpos,
            fps=np.array(out_fps, dtype=np.float32),
            joint_names=np.array(joint_names),
            metadata=np.array(meta),
        )
    os.replace(tmp_path, dst_path)
    src_sha = src_sha_db or hashlib.sha256(src_path.read_bytes()).hexdigest()
    raw_bytes = dst_path.read_bytes()
    f_sha = hashlib.sha256(raw_bytes).hexdigest()
    ckpt_sha = str(res.get('eido_checkpoint_sha256') or '')
    prov_key = rp.compute_provenance_key_hash(src_sha, sha, ckpt_sha, VERDICT_VERSION)
    verdict = verify_robot_arrays(
        qpos,
        out_fps,
        robot_id,
        f_sha,
        joint_names=joint_names,
        declared_robot_sha256=sha,
        max_level='L2',
        model=model_obj,
        expected_model_sha256=sha,
        robot_bundle_sha256=bundle_sha,
        collision_body_pairs=col_pairs or None,
        ref={'collection_id': cid, 'item_id': iid, 'robot': robot_id},
    )
    now = time.time()
    row_tuple = (
        cid, iid, robot_id, '', dst_rel, f_sha, len(raw_bytes),
        int(len(qpos)), out_fps, 1 if verdict['status'] == 'PASS' else 0, note_label, now, now,
        src_sha, sha, ckpt_sha, VERDICT_VERSION, prov_key,
        'eido_live', ENGINE_CODE_SHA256, bundle_sha,
    )
    return ('ok', cid, iid, robot_id, row_tuple, f_sha, verdict)


def _flush_db(con: sqlite3.Connection, cid: str, pending_rows: list, pending_verdicts: list) -> None:
    if not pending_rows:
        return
    with con:
        con.executemany(
            """INSERT INTO public_collection_retargets
               (collection_id, item_id, robot, job_id, result_relpath, result_sha256,
                result_bytes, frames, fps, verified, note, created, updated,
                source_sha256, robot_sha256, eido_checkpoint_sha256, verifier_version, provenance_key_hash,
                provenance_tier, engine_code_sha256, robot_bundle_sha256)
               VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
               ON CONFLICT(collection_id, item_id, robot) DO UPDATE SET
                job_id=excluded.job_id, result_relpath=excluded.result_relpath,
                result_sha256=excluded.result_sha256, result_bytes=excluded.result_bytes,
                frames=excluded.frames, fps=excluded.fps, verified=excluded.verified,
                note=excluded.note, updated=excluded.updated,
                source_sha256=excluded.source_sha256, robot_sha256=excluded.robot_sha256,
                eido_checkpoint_sha256=excluded.eido_checkpoint_sha256,
                verifier_version=excluded.verifier_version,
                provenance_key_hash=excluded.provenance_key_hash,
                provenance_tier=excluded.provenance_tier,
                engine_code_sha256=excluded.engine_code_sha256,
                robot_bundle_sha256=excluded.robot_bundle_sha256""",
            pending_rows,
        )
        for v_cid, v_iid, v_robot, v_sha, v_obj in pending_verdicts:
            pc.upsert_retarget_verdict(con, v_cid, v_iid, v_robot, v_sha, v_obj)
        con.execute('UPDATE public_collections SET updated=? WHERE id=?', (time.time(), cid))
    pending_rows.clear()
    pending_verdicts.clear()


def _process_collection_slice(
    con: sqlite3.Connection,
    storage: Path,
    sock_paths: list[str],
    contracts: dict[str, tuple[str, list[str]]],
    cid: str,
    items: list[sqlite3.Row],
    *,
    pause_s: float = 0.01,
    executor: ProcessPoolExecutor | None = None,
    workers: int = 1,
) -> tuple[int, int]:
    have_by_robot = {
        robot_id: {
            r[0] for r in con.execute(
                "SELECT item_id FROM public_collection_retargets "
                "WHERE collection_id=? AND robot=? AND COALESCE(provenance_tier, 'eido_live') != 'legacy_quarantined'",
                (cid, robot_id),
            ).fetchall()
        }
        for robot_id, _, _ in ROBOT_FAMILIES
    }
    legacy_by_robot = {
        robot_id: {
            r[0]: dict(r) for r in con.execute(
                "SELECT * FROM public_collection_retargets "
                "WHERE collection_id=? AND robot=? AND provenance_tier = 'legacy_quarantined'",
                (cid, robot_id),
            ).fetchall()
        }
        for robot_id, _, _ in ROBOT_FAMILIES
    }
    for robot_id, _, _ in ROBOT_FAMILIES:
        (storage / cid / 'retarget' / robot_id).mkdir(parents=True, exist_ok=True)

    store_root = storage.parent.parent
    col_row_cache = None
    tasks: list[tuple] = []
    sock_idx = 0

    for row in items:
        iid = row['item_id']
        needed = [(r_id, fam, label) for r_id, fam, label in ROBOT_FAMILIES if iid not in have_by_robot[r_id]]
        if not needed:
            continue
        src_rel = row['source_relpath']
        if not src_rel or not (storage / src_rel).is_file():
            continue
        src_sha_db = str(row['source_sha256'] or '')
        for robot_id, family, note_label in needed:
            old_legacy = legacy_by_robot.get(robot_id, {}).get(iid)
            if old_legacy and old_legacy.get('result_relpath'):
                old_path = storage / old_legacy['result_relpath']
                if old_path.is_file():
                    try:
                        import artifact_revisions as ar
                        if col_row_cache is None:
                            col_row_cache = con.execute('SELECT * FROM public_collections WHERE id=?', (cid,)).fetchone()
                        ar.ensure_origin_revision(
                            con,
                            store_root,
                            artifact_id=f'public:{cid}:{iid}:{robot_id}:legacy',
                            kind='retarget_legacy',
                            blob_bytes=old_path.read_bytes(),
                            robot=robot_id,
                            fps=float(old_legacy.get('fps') or 30.0),
                            n_frames=int(old_legacy.get('frames') or 0),
                            rights_policy=rp.resolve_collection_policy(dict(col_row_cache) if col_row_cache else {'id': cid}),
                            producer_manifest={'note': old_legacy.get('note') or '', 'provenance_tier': 'legacy_quarantined'},
                        )
                    except Exception:
                        pass
            sha, joint_names = contracts[robot_id]
            sock_p = sock_paths[sock_idx % len(sock_paths)]
            sock_idx += 1
            tasks.append((
                sock_p, str(storage), cid, iid, src_rel, src_sha_db,
                robot_id, family, note_label, sha, joint_names,
            ))

    if not tasks:
        return 0, 0

    ok_cnt = 0
    fail_cnt = 0
    pending_rows = []
    pending_verdicts = []
    t_slice = time.perf_counter()

    def _consume(status, r_cid, r_iid, r_robot, row_tuple, f_sha, verdict):
        nonlocal ok_cnt
        if status == 'ok':
            pending_rows.append(row_tuple)
            pending_verdicts.append((r_cid, r_iid, r_robot, f_sha, verdict))
            have_by_robot[r_robot].add(r_iid)
            ok_cnt += 1
            if len(pending_rows) >= 30:
                _flush_db(con, cid, pending_rows, pending_verdicts)
            if ok_cnt % 250 == 0:
                dt_s = max(time.perf_counter() - t_slice, 1e-3)
                print(
                    f'  [Progress] {cid:22s}: {ok_cnt}/{len(tasks)} ok (fail={fail_cnt}, {ok_cnt/dt_s:.2f}/s)',
                    flush=True,
                )

    if executor is None or workers <= 1:
        for task in tasks:
            try:
                _consume(*_worker_retarget_one(task))
            except Exception as exc:
                fail_cnt += 1
                if fail_cnt <= 30:
                    print(f'  [WARN {task[6]}] {cid}/{task[3]}: {exc}', flush=True)
            if pause_s > 0:
                time.sleep(pause_s)
    else:
        max_in_flight = max(workers * 3, 12)
        it = iter(tasks)
        in_flight = {}
        for _ in range(min(max_in_flight, len(tasks))):
            t = next(it, None)
            if t is None:
                break
            in_flight[executor.submit(_worker_retarget_one, t)] = t
        while in_flight:
            done, _ = wait(in_flight.keys(), return_when=FIRST_COMPLETED)
            for fut in done:
                t = in_flight.pop(fut)
                try:
                    _consume(*fut.result())
                except Exception as exc:
                    fail_cnt += 1
                    if fail_cnt <= 30:
                        print(f'  [WARN {t[6]}] {cid}/{t[3]}: {exc}', flush=True)
                nxt = next(it, None)
                if nxt is not None:
                    in_flight[executor.submit(_worker_retarget_one, nxt)] = nxt

    _flush_db(con, cid, pending_rows, pending_verdicts)
    return ok_cnt, fail_cnt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', default='/home/jfc/MotionFarm/outputs/text_motion_farm')
    parser.add_argument('--sock', default=os.environ.get('KINORA_EIDO_SOCK', '/run/motionfarm-eido.sock'))
    parser.add_argument('--socks', default='', help='Comma-separated EIDO daemon sockets for multi-worker round-robin')
    parser.add_argument('--workers', type=int, default=1, help='Parallel worker processes for retarget + MuJoCo verification')
    parser.add_argument('--seed-per-collection', type=int, default=60,
                        help='Pass-1 round-robin items per collection so every collection gets retargets quickly')
    parser.add_argument('--pause-ms', type=float, default=5.0,
                        help='Brief yield between solves in single-worker mode')
    args = parser.parse_args()

    sock_paths = [s.strip() for s in args.socks.split(',') if s.strip()] if args.socks else [args.sock]
    workers = max(1, int(args.workers))

    root = Path(args.root).resolve()
    storage = root / 'review' / 'public_collections'
    db_path = root / 'review' / 'reviews.sqlite3'

    # Wait up to 30s for daemon sockets on boot
    for _ in range(30):
        if all(Path(s).exists() for s in sock_paths):
            break
        time.sleep(1.0)
    sock_paths = [s for s in sock_paths if Path(s).exists()] or [args.sock]

    contracts = {r_id: _robot_contract(r_id) for r_id, _, _ in ROBOT_FAMILIES}
    con = sqlite3.connect(db_path, timeout=60)
    con.row_factory = sqlite3.Row
    con.execute('PRAGMA journal_mode=WAL')
    con.execute('PRAGMA busy_timeout=30000')
    pc.setup(con)

    cols = [
        dict(r) for r in con.execute(
            'SELECT c.id, c.name, COUNT(i.item_id) AS cnt FROM public_collections c '
            'LEFT JOIN public_collection_items i ON i.collection_id=c.id '
            'GROUP BY c.id ORDER BY cnt ASC, c.id ASC'
        ).fetchall()
    ]
    print(f'[PublicBackfill] Starting across {len(cols)} collections via {len(sock_paths)} sockets, workers={workers}', flush=True)
    t0 = time.perf_counter()
    total_ok, total_fail = 0, 0
    pause_s = max(0.0, args.pause_ms / 1000.0)

    executor = ProcessPoolExecutor(max_workers=workers) if workers > 1 else None
    try:
        # Pass 1: Seed first N items of EVERY collection so no dataset has 0 retargets
        if args.seed_per_collection > 0:
            for col in cols:
                cid = col['id']
                head_items = con.execute(
                    'SELECT item_id, source_relpath, source_sha256 FROM public_collection_items '
                    'WHERE collection_id=? ORDER BY sort_order ASC, item_id ASC LIMIT ?',
                    (cid, args.seed_per_collection),
                ).fetchall()
                ok, fail = _process_collection_slice(
                    con, storage, sock_paths, contracts, cid, head_items,
                    pause_s=pause_s, executor=executor, workers=workers,
                )
                total_ok += ok
                total_fail += fail
                if ok or fail:
                    elapsed = time.perf_counter() - t0
                    print(f'[Pass1 Seed] {cid:22s}: +{ok:4d} retargets (fail={fail}, total_ok={total_ok}, {total_ok/max(elapsed,1e-3):.2f}/s)', flush=True)

        # Pass 2: Complete all remaining items from smallest collection to largest
        for col in cols:
            cid = col['id']
            all_items = con.execute(
                'SELECT item_id, source_relpath, source_sha256 FROM public_collection_items '
                'WHERE collection_id=? ORDER BY sort_order ASC, item_id ASC',
                (cid,),
            ).fetchall()
            ok, fail = _process_collection_slice(
                con, storage, sock_paths, contracts, cid, all_items,
                pause_s=pause_s, executor=executor, workers=workers,
            )
            total_ok += ok
            total_fail += fail
            elapsed = time.perf_counter() - t0
            print(f'[Pass2 Full] {cid:22s}: +{ok:5d} retargets (fail={fail}, total_ok={total_ok}, {total_ok/max(elapsed,1e-3):.2f}/s)', flush=True)
    finally:
        if executor is not None:
            executor.shutdown(wait=True)
        con.close()

    print(f'[PublicBackfill DONE] total_ok={total_ok}, total_fail={total_fail}, elapsed={time.perf_counter()-t0:.1f}s', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
