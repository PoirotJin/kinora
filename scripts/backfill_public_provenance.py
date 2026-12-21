#!/usr/bin/env python3
"""WAL-safe provenance 4-tuple backfill for pre-existing public_collection_retargets rows."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
import time

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT = SCRIPT_DIR.parent
for p in (str(PROJECT), str(SCRIPT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import public_collections as pc
import rights_policy as rp
from motion_verdict import VERDICT_VERSION
from retarget_robots import ROBOTS, model_path


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _robot_sha_map() -> dict[str, str]:
    out = {}
    for rid in ROBOTS:
        mp = model_path(rid)
        if mp.is_file():
            out[rid] = _sha256_file(mp)
    return out


def _read_npz_metadata(path: Path) -> dict:
    try:
        with np.load(path, allow_pickle=False) as d:
            if "metadata" not in d:
                return {}
            raw = d["metadata"].item() if d["metadata"].ndim == 0 else d["metadata"][0]
            if isinstance(raw, (bytes, np.bytes_)):
                raw = raw.decode("utf-8")
            parsed = json.loads(str(raw))
            return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="/home/jfc/MotionFarm/outputs/text_motion_farm")
    parser.add_argument("--batch-size", type=int, default=200)
    parser.add_argument("--batch-pause-ms", type=float, default=20.0)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    root = Path(args.root).resolve()
    storage = root / "review" / "public_collections"
    db_path = root / "review" / "reviews.sqlite3"
    ckpt_27 = PROJECT / "eido_27dof" / "checkpoints" / "pd_spectral_eido_casbot02_27dof.pt"
    ckpt_27_sha = _sha256_file(ckpt_27) if ckpt_27.is_file() else ""
    robot_shas = _robot_sha_map()

    con = sqlite3.connect(db_path, timeout=30)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("PRAGMA busy_timeout=30000")
    pc.setup(con)

    # Fetch rows missing any provenance field or result_sha256
    sql = """
        SELECT r.collection_id, r.item_id, r.robot, r.result_relpath, r.result_sha256,
               r.source_sha256, r.robot_sha256, r.eido_checkpoint_sha256,
               r.verifier_version, r.provenance_key_hash,
               i.source_relpath, i.source_sha256 AS item_source_sha256
        FROM public_collection_retargets r
        LEFT JOIN public_collection_items i
          ON i.collection_id = r.collection_id AND i.item_id = r.item_id
        WHERE r.provenance_key_hash = ''
           OR r.source_sha256 = ''
           OR r.robot_sha256 = ''
           OR r.verifier_version = ''
           OR r.result_sha256 = ''
        ORDER BY r.collection_id ASC, r.item_id ASC, r.robot ASC
    """
    if args.limit > 0:
        sql += f" LIMIT {int(args.limit)}"
    rows = con.execute(sql).fetchall()

    t0 = time.perf_counter()
    updated = 0
    batch = []
    pause_s = max(0.0, args.batch_pause_ms / 1000.0)

    for r in rows:
        cid, iid, robot = r["collection_id"], r["item_id"], r["robot"]
        res_sha = str(r["result_sha256"] or "")
        res_rel = str(r["result_relpath"] or "")
        meta = {}
        res_path = (storage / res_rel) if res_rel else None
        if res_path and res_path.is_file():
            if not res_sha:
                res_sha = _sha256_file(res_path)
            meta = _read_npz_metadata(res_path)

        src_sha = str(r["source_sha256"] or "") or str(r["item_source_sha256"] or "")
        if not src_sha and r["source_relpath"]:
            sp = storage / r["source_relpath"]
            if sp.is_file():
                src_sha = _sha256_file(sp)

        rob_sha = str(r["robot_sha256"] or "") or str(meta.get("robot_sha256") or "") or robot_shas.get(robot, "")
        ckpt_sha = str(r["eido_checkpoint_sha256"] or "") or str(meta.get("eido_checkpoint_sha256") or "")
        if not ckpt_sha:
            if robot == "casbot02_27dof":
                ckpt_sha = ckpt_27_sha
            else:
                eng = str(meta.get("engine") or meta.get("source") or "precomputed_unknown")
                ckpt_sha = hashlib.sha256(f"legacy:{robot}:{eng}".encode("utf-8")).hexdigest()

        ver = str(r["verifier_version"] or "") or str(meta.get("verifier_version") or VERDICT_VERSION)
        pk = rp.compute_provenance_key_hash(src_sha, rob_sha, ckpt_sha, ver)
        batch.append((res_sha, src_sha, rob_sha, ckpt_sha, ver, pk, cid, iid, robot))

        if len(batch) >= args.batch_size:
            with con:
                con.executemany(
                    """UPDATE public_collection_retargets
                       SET result_sha256=?,
                           source_sha256=?,
                           robot_sha256=?,
                           eido_checkpoint_sha256=?,
                           verifier_version=?,
                           provenance_key_hash=?
                       WHERE collection_id=? AND item_id=? AND robot=?""",
                    batch,
                )
            updated += len(batch)
            batch.clear()
            if pause_s > 0:
                time.sleep(pause_s)

    if batch:
        with con:
            con.executemany(
                """UPDATE public_collection_retargets
                   SET result_sha256=?,
                       source_sha256=?,
                       robot_sha256=?,
                       eido_checkpoint_sha256=?,
                       verifier_version=?,
                       provenance_key_hash=?
                   WHERE collection_id=? AND item_id=? AND robot=?""",
                batch,
            )
        updated += len(batch)
        batch.clear()

    total_rows = con.execute("SELECT COUNT(*) FROM public_collection_retargets").fetchone()[0]
    complete_rows = con.execute(
        "SELECT COUNT(*) FROM public_collection_retargets "
        "WHERE provenance_key_hash!='' AND source_sha256!='' AND robot_sha256!='' AND result_sha256!='' AND verifier_version!=''"
    ).fetchone()[0]
    con.close()
    summary = {
        "ok": True,
        "updated": updated,
        "scanned": len(rows),
        "total_retargets": total_rows,
        "complete_provenance": complete_rows,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
