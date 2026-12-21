#!/usr/bin/env python3
"""Multiprocess kinematic & verdict indexer for Public Collections.

Workers ONLY read NPZs (zero SQLite connections in workers).
The main process commits 200-row batches in WAL mode with `--batch-pause-ms 20`
so `review_server.py` and `public_retarget_backfill.py` never contend.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT = SCRIPT_DIR.parent
for p in (str(PROJECT), str(SCRIPT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import public_collections as pc
from motion_digest import DIGEST_VERSION, _load_human_npz_bytes, _load_robot_npz_bytes, digest_human_arrays
from motion_verdict import (
    VERDICT_CONFIG_SHA256,
    VERDICT_VERSION,
    compute_robot_bundle_sha256,
    verify_robot_arrays,
)

# Per-worker MuJoCo model cache
_WORKER_MODELS: dict[str, tuple[object, str, str, list[tuple[str, str]]]] = {}


def _get_worker_robot_model(robot: str):
    if robot in _WORKER_MODELS:
        return _WORKER_MODELS[robot]
    import mujoco
    from retarget_quality import collision_pairs
    from retarget_robots import model_path
    mp = model_path(robot)
    model = mujoco.MjModel.from_xml_path(str(mp))
    sha = hashlib.sha256(mp.read_bytes()).hexdigest()
    bundle_sha = compute_robot_bundle_sha256(robot)
    try:
        pairs = collision_pairs(model, robot)
    except ValueError:
        pairs = []
    _WORKER_MODELS[robot] = (model, sha, bundle_sha, pairs)
    return _WORKER_MODELS[robot]


def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _index_item_worker(task: tuple[str, str, str, str]) -> tuple[str, str, dict | None, str | None]:
    cid, iid, full_path, stored_sha = task
    try:
        p = Path(full_path)
        raw = p.read_bytes()
        sha = stored_sha or _sha256_bytes(raw)
        kp, tr, fps = _load_human_npz_bytes(raw)
        dig = digest_human_arrays(kp, tr, fps, sha, source_kind="public_item", ref={"collection_id": cid, "item_id": iid})
        b = dig["boundary"]
        row = {
            "collection_id": cid,
            "item_id": iid,
            "source_sha256": sha,
            "digest_version": DIGEST_VERSION,
            "frames": dig["frames"],
            "fps": dig["fps"],
            "duration_s": dig["duration_s"],
            "start_support": b["start_support"],
            "end_support": b["end_support"],
            "start_speed_mps": b["start_speed_mps"],
            "end_speed_mps": b["end_speed_mps"],
            "mean_speed_mps": b["mean_speed_mps"],
            "start_heading_deg": b["start_heading_deg"],
            "end_heading_deg": b["end_heading_deg"],
            "yaw_delta_deg": b["yaw_delta_deg"],
            "pelvis_height_start_m": b["pelvis_height_start_m"],
            "pelvis_height_end_m": b["pelvis_height_end_m"],
            "pelvis_height_min_m": b["pelvis_height_min_m"],
            "loopability_score": b["loopability_score"],
            "max_skate_mps": b["max_skate_mps"],
            "min_floor_m": b["min_floor_m"],
            "dominant_phase": dig["dominant_phase"],
            "issue_count": len(dig["kinematic_issues"]),
            "segments_json": json.dumps(dig["segments"], separators=(",", ":")),
            "boundary_json": json.dumps(b, separators=(",", ":")),
        }
        return cid, iid, row, None
    except Exception as exc:
        return cid, iid, None, f"{type(exc).__name__}: {exc}"


def _index_retarget_worker(task: tuple[str, str, str, str, str, str, str]) -> tuple[str, str, str, dict | None, str | None]:
    cid, iid, robot, full_path, stored_res_sha, stored_rob_sha, max_level = task
    try:
        p = Path(full_path)
        raw = p.read_bytes()
        res_sha = stored_res_sha or _sha256_bytes(raw)
        qpos, fps, jnames, meta = _load_robot_npz_bytes(raw)
        model, model_sha, bundle_sha, pairs = _get_worker_robot_model(robot)
        verdict = verify_robot_arrays(
            qpos,
            fps,
            robot,
            res_sha,
            joint_names=jnames or None,
            declared_robot_sha256=meta.get("robot_sha256") or stored_rob_sha or None,
            max_level=max_level,
            model=model,
            expected_model_sha256=model_sha,
            robot_bundle_sha256=bundle_sha,
            collision_body_pairs=pairs or None,
            ref={"collection_id": cid, "item_id": iid, "robot": robot},
        )
        m = verdict["metrics"]
        row = {
            "collection_id": cid,
            "item_id": iid,
            "robot": robot,
            "result_sha256": res_sha,
            "verdict_version": VERDICT_VERSION,
            "robot_bundle_sha256": bundle_sha,
            "config_sha256": VERDICT_CONFIG_SHA256,
            "status": verdict["status"],
            "validation_level": verdict["validation_level"],
            "coverage_json": json.dumps(verdict["coverage"], separators=(",", ":")),
            "min_clearance_m": m.get("min_clearance_m"),
            "max_collision_penetration_m": m.get("max_collision_penetration_m"),
            "max_ground_penetration_m": m.get("max_ground_penetration_m"),
            "max_joint_violation_rad": m.get("max_joint_violation_rad"),
            "min_joint_margin_rad": m.get("min_joint_margin_rad"),
            "contact_slide_proxy_mps": m.get("contact_slide_proxy_mps"),
            "contact_coverage_ratio": m.get("contact_coverage_ratio"),
            "root_step_max_m": m.get("root_step_max_m"),
            "violating_intervals_json": json.dumps(verdict["violating_intervals"], separators=(",", ":")),
            "check_intervals_json": json.dumps(verdict.get("check_intervals") or {}, separators=(",", ":")),
            "conflict_reasons_json": json.dumps(verdict["conflict_reasons"], separators=(",", ":")),
            "unconverged_reasons_json": json.dumps(verdict["unconverged_reasons"], separators=(",", ":")),
        }
        return cid, iid, robot, row, None
    except Exception as exc:
        return cid, iid, robot, None, f"{type(exc).__name__}: {exc}"


def _commit_item_batch(con: sqlite3.Connection, batch: list[tuple]) -> None:
    with con:
        con.executemany(
            """INSERT INTO public_item_kinematics (
                   collection_id, item_id, source_sha256, digest_version, frames, fps, duration_s,
                   start_support, end_support, start_speed_mps, end_speed_mps, mean_speed_mps,
                   start_heading_deg, end_heading_deg, yaw_delta_deg,
                   pelvis_height_start_m, pelvis_height_end_m, pelvis_height_min_m,
                   loopability_score, max_skate_mps, min_floor_m, dominant_phase, issue_count,
                   segments_json, boundary_json, updated
               ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
               ON CONFLICT(collection_id, item_id) DO UPDATE SET
                   source_sha256=excluded.source_sha256,
                   digest_version=excluded.digest_version,
                   frames=excluded.frames,
                   fps=excluded.fps,
                   duration_s=excluded.duration_s,
                   start_support=excluded.start_support,
                   end_support=excluded.end_support,
                   start_speed_mps=excluded.start_speed_mps,
                   end_speed_mps=excluded.end_speed_mps,
                   mean_speed_mps=excluded.mean_speed_mps,
                   start_heading_deg=excluded.start_heading_deg,
                   end_heading_deg=excluded.end_heading_deg,
                   yaw_delta_deg=excluded.yaw_delta_deg,
                   pelvis_height_start_m=excluded.pelvis_height_start_m,
                   pelvis_height_end_m=excluded.pelvis_height_end_m,
                   pelvis_height_min_m=excluded.pelvis_height_min_m,
                   loopability_score=excluded.loopability_score,
                   max_skate_mps=excluded.max_skate_mps,
                   min_floor_m=excluded.min_floor_m,
                   dominant_phase=excluded.dominant_phase,
                   issue_count=excluded.issue_count,
                   segments_json=excluded.segments_json,
                   boundary_json=excluded.boundary_json,
                   updated=excluded.updated""",
            batch,
        )


def _commit_retarget_batch(con: sqlite3.Connection, batch: list[tuple]) -> None:
    with con:
        con.executemany(
            """INSERT INTO public_retarget_verdicts (
                   collection_id, item_id, robot, result_sha256, verdict_version,
                   robot_bundle_sha256, config_sha256,
                   status, validation_level, coverage_json,
                   min_clearance_m, max_collision_penetration_m, max_ground_penetration_m,
                   max_joint_violation_rad, min_joint_margin_rad, contact_slide_proxy_mps,
                   contact_coverage_ratio, root_step_max_m,
                   violating_intervals_json, check_intervals_json,
                   conflict_reasons_json, unconverged_reasons_json, updated
               ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
               ON CONFLICT(collection_id, item_id, robot) DO UPDATE SET
                   result_sha256=excluded.result_sha256,
                   verdict_version=excluded.verdict_version,
                   robot_bundle_sha256=excluded.robot_bundle_sha256,
                   config_sha256=excluded.config_sha256,
                   status=excluded.status,
                   validation_level=excluded.validation_level,
                   coverage_json=excluded.coverage_json,
                   min_clearance_m=excluded.min_clearance_m,
                   max_collision_penetration_m=excluded.max_collision_penetration_m,
                   max_ground_penetration_m=excluded.max_ground_penetration_m,
                   max_joint_violation_rad=excluded.max_joint_violation_rad,
                   min_joint_margin_rad=excluded.min_joint_margin_rad,
                   contact_slide_proxy_mps=excluded.contact_slide_proxy_mps,
                   contact_coverage_ratio=excluded.contact_coverage_ratio,
                   root_step_max_m=excluded.root_step_max_m,
                   violating_intervals_json=excluded.violating_intervals_json,
                   check_intervals_json=excluded.check_intervals_json,
                   conflict_reasons_json=excluded.conflict_reasons_json,
                   unconverged_reasons_json=excluded.unconverged_reasons_json,
                   updated=excluded.updated""",
            batch,
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="/home/jfc/MotionFarm/outputs/text_motion_farm")
    parser.add_argument("--only", choices=("items", "retargets", "both"), default="both")
    parser.add_argument("--workers", type=int, default=min(16, max(2, (os.cpu_count() or 4) // 2)))
    parser.add_argument("--batch-size", type=int, default=200)
    parser.add_argument("--batch-pause-ms", type=float, default=20.0)
    parser.add_argument("--limit-items", type=int, default=0)
    parser.add_argument("--limit-retargets", type=int, default=0)
    parser.add_argument("--max-level", default="L2", choices=("L0", "L1", "L2", "L3", "L4"))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    storage = root / "review" / "public_collections"
    db_path = root / "review" / "reviews.sqlite3"
    pause_s = max(0.0, args.batch_pause_ms / 1000.0)

    con = sqlite3.connect(db_path, timeout=30)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("PRAGMA busy_timeout=30000")
    pc.setup(con)

    summary: dict = {"ok": True, "workers": args.workers, "batch_size": args.batch_size}

    if args.only in ("items", "both"):
        existing = {}
        if not args.force:
            for r in con.execute(
                "SELECT collection_id, item_id, source_sha256, digest_version FROM public_item_kinematics"
            ).fetchall():
                existing[(r[0], r[1])] = (r[2], r[3])

        tasks = []
        skipped_missing = 0
        for r in con.execute(
            "SELECT collection_id, item_id, source_relpath, source_sha256 FROM public_collection_items ORDER BY collection_id, item_id"
        ).fetchall():
            cid, iid, rel, ssha = r[0], r[1], r[2], str(r[3] or "")
            if not rel:
                skipped_missing += 1
                continue
            if not args.force and (cid, iid) in existing:
                ex_sha, ex_ver = existing[(cid, iid)]
                if ex_ver == DIGEST_VERSION and (not ssha or ex_sha == ssha):
                    continue
            full = storage / rel
            if not full.is_file():
                skipped_missing += 1
                continue
            tasks.append((cid, iid, str(full), ssha))
            if args.limit_items > 0 and len(tasks) >= args.limit_items:
                break

        print(f"[KinIndex Items] Indexing {len(tasks)} items (skipped_missing={skipped_missing}) with {args.workers} workers", flush=True)
        t0 = time.perf_counter()
        ok = err = 0
        batch: list[tuple] = []
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for idx, (cid, iid, row, emsg) in enumerate(pool.map(_index_item_worker, tasks, chunksize=16), 1):
                if row is None:
                    err += 1
                    if err <= 20:
                        print(f"  [ITEM ERR] {cid}/{iid}: {emsg}", flush=True)
                    continue
                batch.append((
                    row["collection_id"], row["item_id"], row["source_sha256"], row["digest_version"],
                    row["frames"], row["fps"], row["duration_s"],
                    row["start_support"], row["end_support"], row["start_speed_mps"], row["end_speed_mps"], row["mean_speed_mps"],
                    row["start_heading_deg"], row["end_heading_deg"], row["yaw_delta_deg"],
                    row["pelvis_height_start_m"], row["pelvis_height_end_m"], row["pelvis_height_min_m"],
                    row["loopability_score"], row["max_skate_mps"], row["min_floor_m"],
                    row["dominant_phase"], row["issue_count"],
                    row["segments_json"], row["boundary_json"], time.time(),
                ))
                ok += 1
                if len(batch) >= args.batch_size:
                    _commit_item_batch(con, batch)
                    batch.clear()
                    if pause_s > 0:
                        time.sleep(pause_s)
                if idx % 2000 == 0 or idx == len(tasks):
                    dt = time.perf_counter() - t0
                    print(f"  [Items] {idx}/{len(tasks)} ok={ok} err={err} ({idx/max(dt,1e-3):.1f}/s)", flush=True)
        if batch:
            _commit_item_batch(con, batch)
            batch.clear()
        total_indexed = con.execute("SELECT COUNT(*) FROM public_item_kinematics").fetchone()[0]
        summary["items"] = {
            "scheduled": len(tasks),
            "ok": ok,
            "errors": err,
            "skipped_missing": skipped_missing,
            "total_in_db": total_indexed,
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }

    if args.only in ("retargets", "both"):
        existing_rt = {}
        if not args.force:
            for r in con.execute(
                "SELECT collection_id, item_id, robot, result_sha256, verdict_version, config_sha256 FROM public_retarget_verdicts"
            ).fetchall():
                existing_rt[(r[0], r[1], r[2])] = (r[3], r[4], r[5])

        rt_tasks = []
        rt_skipped_missing = 0
        for r in con.execute(
            "SELECT collection_id, item_id, robot, result_relpath, result_sha256, robot_sha256 "
            "FROM public_collection_retargets ORDER BY COALESCE(frames, 0) ASC, collection_id, robot, item_id"
        ).fetchall():
            cid, iid, robot, rel, rsha, rob_sha = r[0], r[1], r[2], r[3], str(r[4] or ""), str(r[5] or "")
            if not rel:
                rt_skipped_missing += 1
                continue
            if not args.force and (cid, iid, robot) in existing_rt:
                ex_sha, ex_ver, ex_cfg = existing_rt[(cid, iid, robot)]
                if ex_ver == VERDICT_VERSION and ex_cfg == VERDICT_CONFIG_SHA256 and (not rsha or ex_sha == rsha):
                    continue
            full = storage / rel
            if not full.is_file():
                rt_skipped_missing += 1
                continue
            rt_tasks.append((cid, iid, robot, str(full), rsha, rob_sha, args.max_level))
            if args.limit_retargets > 0 and len(rt_tasks) >= args.limit_retargets:
                break

        print(f"[KinIndex Retargets] Verifying {len(rt_tasks)} retargets (max_level={args.max_level}, skipped_missing={rt_skipped_missing}) with {args.workers} workers", flush=True)
        t0 = time.perf_counter()
        ok = err = 0
        batch = []
        status_counts: dict[str, int] = {}
        with mp.Pool(processes=args.workers) as pool:
            for idx, (cid, iid, robot, row, emsg) in enumerate(pool.imap_unordered(_index_retarget_worker, rt_tasks, chunksize=1), 1):
                if row is None:
                    err += 1
                    if err <= 20:
                        print(f"  [RT ERR] {cid}/{iid}/{robot}: {emsg}", flush=True)
                    continue
                status_counts[row["status"]] = status_counts.get(row["status"], 0) + 1
                batch.append((
                    row["collection_id"], row["item_id"], row["robot"],
                    row["result_sha256"], row["verdict_version"],
                    row["robot_bundle_sha256"], row["config_sha256"],
                    row["status"], row["validation_level"], row["coverage_json"],
                    row["min_clearance_m"], row["max_collision_penetration_m"], row["max_ground_penetration_m"],
                    row["max_joint_violation_rad"], row["min_joint_margin_rad"], row["contact_slide_proxy_mps"],
                    row["contact_coverage_ratio"], row["root_step_max_m"],
                    row["violating_intervals_json"], row["check_intervals_json"],
                    row["conflict_reasons_json"], row["unconverged_reasons_json"], time.time(),
                ))
                ok += 1
                if len(batch) >= args.batch_size:
                    _commit_retarget_batch(con, batch)
                    batch.clear()
                    if pause_s > 0:
                        time.sleep(pause_s)
                if idx % 500 == 0 or idx == len(rt_tasks):
                    dt = time.perf_counter() - t0
                    print(f"  [Retargets] {idx}/{len(rt_tasks)} ok={ok} err={err} ({idx/max(dt,1e-3):.1f}/s) {status_counts}", flush=True)
        if batch:
            _commit_retarget_batch(con, batch)
            batch.clear()
        total_rt = con.execute("SELECT COUNT(*) FROM public_retarget_verdicts").fetchone()[0]
        db_counts = {
            f"{r[0]}:{r[1]}:{r[2]}": r[3]
            for r in con.execute(
                "SELECT robot, status, validation_level, COUNT(*) FROM public_retarget_verdicts GROUP BY robot, status, validation_level"
            ).fetchall()
        }
        summary["retargets"] = {
            "scheduled": len(rt_tasks),
            "ok": ok,
            "errors": err,
            "skipped_missing": rt_skipped_missing,
            "total_in_db": total_rt,
            "run_status_counts": status_counts,
            "db_breakdown": db_counts,
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }

    con.close()
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
