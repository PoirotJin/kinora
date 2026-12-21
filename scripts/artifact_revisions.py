"""Immutable Content-Addressed Artifact Revisions & Derivation DAG (M2.1).

Provides:
- Strictly append-only SQLite tables (`artifact_revisions`, `derivation_edges`) guarded by
  `BEFORE UPDATE` / `BEFORE DELETE` triggers and `PRAGMA foreign_keys = ON`.
- `tr_rev_inherit_anchor` enforcing `NEW.anchor_id == COALESCE(base.anchor_id, base.id)`
  whenever `NEW.base_id IS NOT NULL`, preventing anchor drift across chained edits.
- Content-addressed immutable blob storage under `review/cas_blobs/<sha[:2]>/<sha>.npz`
  with `fsync` + atomic `os.replace` and SHA-256 verification on read.
- Optimistic Compare-And-Swap (`commit_revision_cas`) raising `RevisionConflict` (HTTP 409)
  on concurrent head mismatch, and computing live ancestor rights meet via `rights_policy.meet_rights_policies`.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sqlite3
import time
from typing import Any

import rights_policy as rp

REVISION_SCHEMA_VERSION = "artifact-revisions-v1"
ANCHOR_OP_KINDS = frozenset(("origin", "source", "generate", "compose", "retarget"))


class RevisionConflict(RuntimeError):
    """Raised when optimistic CAS commit detects a stale `(head_revision_id, generation)`."""


def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
VALID_EDGE_ROLES = frozenset((
    "base",
    "source_motion",
    "robot_model",
    "checkpoint",
    "training_data",
    "segment",
    "transition",
    "transition_context",
    "transition_target",
    "human_source",
))


def _is_valid_edge_role(role: str) -> bool:
    if role in VALID_EDGE_ROLES:
        return True
    if role.startswith(("segment_", "transition_")):
        suffix = role.split("_", 1)[1]
        return suffix.isdigit()
    return False


def _compute_parents_digest(parent_edges: list[tuple[int, str]] | tuple[tuple[int, str], ...]) -> str:
    """Canonical SHA-256 over sorted unique `(parent_id, role)` edges; empty list -> ''."""
    uniq = sorted({(int(pid), str(role)) for pid, role in (parent_edges or ())})
    if not uniq:
        return ""
    payload = _canonical_json([[pid, role] for pid, role in uniq]).encode("utf-8")
    return _sha256_bytes(payload)


def enable_pragmas(db: sqlite3.Connection) -> None:
    """Enforce foreign keys and recursive triggers on every connection."""
    db.execute("PRAGMA foreign_keys = ON")
    db.execute("PRAGMA recursive_triggers = ON")


def _compute_revision_sha256(
    *,
    artifact_id: str,
    kind: str,
    blob_sha256: str,
    robot: str,
    robot_bundle_sha256: str,
    fps: float,
    n_frames: int,
    base_id: int | None,
    anchor_id: int | None,
    op_kind: str,
    op_params_json: str,
    producer_manifest_json: str,
    rights_snapshot_json: str,
    parent_ids: list[tuple[int, str]],
) -> str:
    sorted_parents = sorted({(int(pid), str(role)) for pid, role in parent_ids})
    p_digest = _compute_parents_digest(sorted_parents)
    payload = _canonical_json({
        "schema_version": REVISION_SCHEMA_VERSION,
        "artifact_id": artifact_id,
        "kind": kind,
        "blob_sha256": blob_sha256,
        "robot": robot,
        "robot_bundle_sha256": robot_bundle_sha256,
        "fps": round(float(fps), 6),
        "n_frames": int(n_frames),
        "base_id": base_id,
        "anchor_id": anchor_id,
        "op_kind": op_kind,
        "op_params_json": op_params_json,
        "producer_manifest_json": producer_manifest_json,
        "rights_snapshot_json": rights_snapshot_json,
        "parents": [[pid, role] for pid, role in sorted_parents],
        "parent_count": len(sorted_parents),
        "parents_digest": p_digest,
    }).encode("utf-8")
    return _sha256_bytes(payload)


def setup(db: sqlite3.Connection) -> None:
    """Create immutable revision DAG schema and append-only triggers (idempotent)."""
    enable_pragmas(db)
    db.executescript(
        """
        CREATE TABLE IF NOT EXISTS artifact_revisions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            revision_sha256 TEXT NOT NULL UNIQUE,
            artifact_id TEXT NOT NULL,
            kind TEXT NOT NULL,
            blob_sha256 TEXT NOT NULL,
            blob_relpath TEXT NOT NULL,
            robot TEXT NOT NULL DEFAULT '',
            robot_bundle_sha256 TEXT NOT NULL DEFAULT '',
            fps REAL NOT NULL DEFAULT 0.0,
            n_frames INTEGER NOT NULL DEFAULT 0,
            base_id INTEGER REFERENCES artifact_revisions(id),
            anchor_id INTEGER REFERENCES artifact_revisions(id),
            op_kind TEXT NOT NULL DEFAULT 'origin',
            op_params_json TEXT NOT NULL DEFAULT '{}',
            producer_manifest_json TEXT NOT NULL DEFAULT '{}',
            rights_snapshot_json TEXT NOT NULL DEFAULT '{}',
            parent_count INTEGER NOT NULL DEFAULT 0,
            parents_digest TEXT NOT NULL DEFAULT '',
            created_at REAL NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_artifact_rev_art
            ON artifact_revisions(artifact_id, id DESC);
        CREATE INDEX IF NOT EXISTS idx_artifact_rev_blob
            ON artifact_revisions(blob_sha256);

        CREATE TABLE IF NOT EXISTS derivation_edges (
            child_id INTEGER NOT NULL REFERENCES artifact_revisions(id),
            parent_id INTEGER NOT NULL REFERENCES artifact_revisions(id),
            role TEXT NOT NULL DEFAULT 'base',
            PRIMARY KEY(child_id, parent_id, role),
            CHECK(parent_id < child_id)
        );
        CREATE INDEX IF NOT EXISTS idx_deriv_parent
            ON derivation_edges(parent_id);

        CREATE TABLE IF NOT EXISTS artifact_heads (
            artifact_id TEXT PRIMARY KEY,
            head_revision_id INTEGER NOT NULL REFERENCES artifact_revisions(id),
            generation INTEGER NOT NULL DEFAULT 1,
            updated_at REAL NOT NULL
        );

        CREATE TABLE IF NOT EXISTS revision_verdicts (
            revision_id INTEGER NOT NULL REFERENCES artifact_revisions(id),
            verdict_version TEXT NOT NULL,
            config_sha256 TEXT NOT NULL DEFAULT '',
            status TEXT NOT NULL,
            validation_level TEXT NOT NULL,
            verdict_json TEXT NOT NULL DEFAULT '{}',
            created_at REAL NOT NULL,
            PRIMARY KEY(revision_id, verdict_version, config_sha256)
        );

        -- Append-only immutability triggers
        CREATE TRIGGER IF NOT EXISTS tr_rev_no_update
        BEFORE UPDATE ON artifact_revisions
        BEGIN
            SELECT RAISE(ABORT, 'artifact_revisions is append-only (UPDATE forbidden)');
        END;

        CREATE TRIGGER IF NOT EXISTS tr_rev_no_delete
        BEFORE DELETE ON artifact_revisions
        BEGIN
            SELECT RAISE(ABORT, 'artifact_revisions is append-only (DELETE forbidden)');
        END;

        CREATE TRIGGER IF NOT EXISTS tr_edges_no_update
        BEFORE UPDATE ON derivation_edges
        BEGIN
            SELECT RAISE(ABORT, 'derivation_edges is append-only (UPDATE forbidden)');
        END;

        CREATE TRIGGER IF NOT EXISTS tr_edges_no_delete
        BEFORE DELETE ON derivation_edges
        BEGIN
            SELECT RAISE(ABORT, 'derivation_edges is append-only (DELETE forbidden)');
        END;

        -- Anchor inheritance enforcement: derived revisions cannot drift anchor_id
        CREATE TRIGGER IF NOT EXISTS tr_rev_inherit_anchor
        BEFORE INSERT ON artifact_revisions
        WHEN NEW.base_id IS NOT NULL
        BEGIN
            SELECT RAISE(ABORT, 'anchor_id must equal base anchor_id')
            WHERE NEW.anchor_id IS NOT (
                SELECT COALESCE(anchor_id, id) FROM artifact_revisions WHERE id = NEW.base_id
            );
        END;

        -- Op-kind allowlist: block anchor laundering via base_id IS NULL on edit/repair/unknown ops
        CREATE TRIGGER IF NOT EXISTS tr_rev_op_kind_allowlist
        BEFORE INSERT ON artifact_revisions
        WHEN NEW.base_id IS NULL
        BEGIN
            SELECT RAISE(ABORT, 'base_id IS NULL forbidden for non-anchor op_kind')
            WHERE NEW.op_kind NOT IN ('origin', 'source', 'generate', 'compose', 'retarget');
        END;
        """
    )
    # Idempotent migration for pre-M3 databases missing parent_count / parents_digest
    cols = {row[1] for row in db.execute("PRAGMA table_info(artifact_revisions)").fetchall()}
    if "parent_count" not in cols:
        db.execute("ALTER TABLE artifact_revisions ADD COLUMN parent_count INTEGER NOT NULL DEFAULT 0")
    if "parents_digest" not in cols:
        db.execute("ALTER TABLE artifact_revisions ADD COLUMN parents_digest TEXT NOT NULL DEFAULT ''")

    # M4.1 additive tables: immutable program executions & async patch job ledger
    db.executescript(
        """
        CREATE TABLE IF NOT EXISTS program_executions (
            execution_id TEXT PRIMARY KEY,
            program_id TEXT NOT NULL,
            revision_id INTEGER,
            parent_execution_id TEXT,
            generation INTEGER NOT NULL DEFAULT 0,
            is_head INTEGER NOT NULL DEFAULT 0,
            status TEXT NOT NULL CHECK(status IN ('PREVIEW', 'COMMITTED', 'EXPIRED', 'SUPERSEDED')),
            owner TEXT NOT NULL DEFAULT '',
            idempotency_key TEXT NOT NULL DEFAULT '',
            program_hash TEXT NOT NULL,
            manifest_sha256 TEXT NOT NULL,
            manifest_json TEXT NOT NULL,
            created_at REAL NOT NULL,
            expires_at REAL
        );
        CREATE UNIQUE INDEX IF NOT EXISTS idx_prog_exec_single_head
            ON program_executions(program_id) WHERE is_head = 1;
        CREATE INDEX IF NOT EXISTS idx_prog_exec_pid
            ON program_executions(program_id, generation DESC, created_at DESC);

        CREATE TABLE IF NOT EXISTS program_patch_jobs (
            job_id TEXT PRIMARY KEY,
            program_id TEXT NOT NULL,
            owner TEXT NOT NULL,
            base_revision_id INTEGER NOT NULL,
            expected_generation INTEGER NOT NULL,
            idempotency_key TEXT NOT NULL,
            state TEXT NOT NULL CHECK(state IN (
                'QUEUED', 'PLANNING', 'COMPILING', 'RETARGETING',
                'VERIFYING', 'READY', 'BLOCKED', 'FAILED', 'CANCELLED', 'STALE'
            )),
            progress_pct INTEGER NOT NULL DEFAULT 0,
            stage_detail TEXT NOT NULL DEFAULT '',
            request_json TEXT NOT NULL,
            result_json TEXT,
            error_code TEXT,
            error_detail TEXT,
            preview_id TEXT,
            cancel_requested INTEGER NOT NULL DEFAULT 0,
            created_at REAL NOT NULL,
            updated_at REAL NOT NULL,
            UNIQUE(owner, program_id, idempotency_key)
        );
        CREATE INDEX IF NOT EXISTS idx_prog_patch_jobs_pid
            ON program_patch_jobs(program_id, created_at DESC);
        """
    )
    # Idempotent migration for pre-M4.3 databases missing owner / idempotency_key on program_executions
    pe_cols = {row[1] for row in db.execute("PRAGMA table_info(program_executions)").fetchall()}
    if "owner" not in pe_cols:
        db.execute("ALTER TABLE program_executions ADD COLUMN owner TEXT NOT NULL DEFAULT ''")
    if "idempotency_key" not in pe_cols:
        db.execute("ALTER TABLE program_executions ADD COLUMN idempotency_key TEXT NOT NULL DEFAULT ''")
    db.execute(
        """CREATE INDEX IF NOT EXISTS idx_prog_exec_owner_idem
           ON program_executions(owner, program_id, idempotency_key)
           WHERE idempotency_key != ''"""
    )


def cas_root(store_root: Path | str) -> Path:
    root = Path(store_root).resolve() / "review" / "cas_blobs"
    root.mkdir(parents=True, exist_ok=True)
    return root


def write_cas_blob(store_root: Path | str, raw_bytes: bytes, ext: str = ".npz") -> tuple[str, str]:
    """Write immutable bytes to content-addressed storage with fsync + atomic replace.

    Returns `(blob_sha256, blob_relpath)` relative to `review/cas_blobs`.
    """
    if not isinstance(raw_bytes, (bytes, bytearray)):
        raise TypeError("blob_bytes must be bytes")
    data = bytes(raw_bytes)
    sha = _sha256_bytes(data)
    rel = f"{sha[:2]}/{sha}{ext}"
    root = cas_root(store_root)
    dst = root / rel
    if dst.is_file():
        # Verify existing blob matches SHA; never overwrite blindly
        existing_sha = _sha256_bytes(dst.read_bytes())
        if existing_sha != sha:
            raise IOError(f"CAS blob corruption detected for {sha}")
        return sha, rel

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f".{sha}.{os.getpid()}.{time.time_ns()}.tmp"
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, dst)
    # fsync parent dir best-effort for durability
    try:
        dir_fd = os.open(str(dst.parent), os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    except OSError:
        pass
    return sha, rel


def read_cas_blob(store_root: Path | str, blob_relpath: str, expected_sha256: str = "") -> bytes:
    """Read a CAS blob and verify its SHA-256 integrity."""
    if not blob_relpath or blob_relpath.startswith("/") or ".." in Path(blob_relpath).parts:
        raise ValueError("Invalid CAS blob relpath")
    root = cas_root(store_root).resolve()
    target = (root / blob_relpath).resolve()
    target.relative_to(root)
    raw = target.read_bytes()
    actual = _sha256_bytes(raw)
    if expected_sha256 and actual != expected_sha256.strip().lower():
        raise IOError(f"CAS blob SHA mismatch: expected {expected_sha256}, got {actual}")
    return raw


def _format_revision(row: sqlite3.Row | dict[str, Any]) -> dict[str, Any]:
    d = dict(row)
    def _jload(s: str) -> dict[str, Any]:
        try:
            v = json.loads(s or "{}")
            return v if isinstance(v, dict) else {}
        except ValueError:
            return {}
    eff_anchor = d["anchor_id"] if d.get("anchor_id") is not None else d["id"]
    return {
        "id": int(d["id"]),
        "revision_sha256": d["revision_sha256"],
        "artifact_id": d["artifact_id"],
        "kind": d["kind"],
        "blob_sha256": d["blob_sha256"],
        "blob_relpath": d["blob_relpath"],
        "robot": d["robot"],
        "robot_bundle_sha256": d["robot_bundle_sha256"],
        "fps": d["fps"],
        "n_frames": d["n_frames"],
        "base_id": d["base_id"],
        "anchor_id": int(eff_anchor),
        "is_origin": d["base_id"] is None,
        "op_kind": d["op_kind"],
        "op_params": _jload(d.get("op_params_json", "{}")),
        "producer_manifest": _jload(d.get("producer_manifest_json", "{}")),
        "rights_snapshot": _jload(d.get("rights_snapshot_json", "{}")),
        "parent_count": int(d.get("parent_count") or 0),
        "parents_digest": str(d.get("parents_digest") or ""),
        "created_at": d["created_at"],
    }


def verify_revision_lineage_edges(db: sqlite3.Connection, rev_id: int) -> tuple[bool, str]:
    """Verify stored `(parent_count, parents_digest)` matches actual `derivation_edges` rows."""
    row = db.execute(
        "SELECT parent_count, parents_digest, base_id, op_kind FROM artifact_revisions WHERE id=?",
        (int(rev_id),),
    ).fetchone()
    if row is None:
        return False, f"missing_revision:{rev_id}"
    stored_cnt = int(row[0] or 0)
    stored_dig = str(row[1] or "")
    base_id = row[2]
    edges = [
        (int(er[0]), str(er[1]))
        for er in db.execute(
            "SELECT parent_id, role FROM derivation_edges WHERE child_id=?",
            (int(rev_id),),
        ).fetchall()
    ]
    actual_cnt = len(edges)
    actual_dig = _compute_parents_digest(edges)
    if base_id is not None and actual_cnt == 0:
        return False, f"missing_base_edge:{rev_id}"
    if stored_cnt != actual_cnt or stored_dig != actual_dig:
        return False, f"incomplete_lineage_edges:rev={rev_id}:expected=({stored_cnt},{stored_dig[:12]}):actual=({actual_cnt},{actual_dig[:12]})"
    return True, ""


def _collect_ancestor_rights(db: sqlite3.Connection, parent_ids: list[int]) -> list[dict[str, Any]]:
    """Collect rights snapshots from all specified parent revisions (and their ancestor origins).

    Verifies `(parent_count, parents_digest)` against actual `derivation_edges` for every visited node;
    any mismatch fails closed to `unknown_policy("incomplete_lineage_edges")`.
    """
    if not parent_ids:
        return []
    policies: list[dict[str, Any]] = []
    seen: set[int] = set()
    stack = list(parent_ids)
    while stack:
        pid = stack.pop()
        if pid in seen:
            continue
        seen.add(pid)
        row = db.execute(
            "SELECT rights_snapshot_json, parent_count, parents_digest, base_id FROM artifact_revisions WHERE id=?",
            (int(pid),),
        ).fetchone()
        if row is None:
            policies.append(rp.unknown_policy(f"missing_parent_revision:{pid}"))
            continue
        edges = [
            (int(er[0]), str(er[1]))
            for er in db.execute("SELECT parent_id, role FROM derivation_edges WHERE child_id=?", (int(pid),)).fetchall()
        ]
        stored_cnt = int(row[1] or 0)
        stored_dig = str(row[2] or "")
        base_id = row[3]
        actual_cnt = len(edges)
        actual_dig = _compute_parents_digest(edges)
        if (base_id is not None and actual_cnt == 0) or stored_cnt != actual_cnt or stored_dig != actual_dig:
            policies.append(rp.unknown_policy("incomplete_lineage_edges"))
            continue
        try:
            snap = json.loads(row[0] or "{}")
            if isinstance(snap, dict) and snap.get("license_family"):
                policies.append(snap)
            else:
                policies.append(rp.unknown_policy(f"empty_parent_rights:{pid}"))
        except ValueError:
            policies.append(rp.unknown_policy(f"corrupt_parent_rights:{pid}"))
        for ep, _erole in edges:
            if ep not in seen:
                stack.append(int(ep))
    return policies


def ensure_origin_revision(
    db: sqlite3.Connection,
    store_root: Path | str,
    *,
    artifact_id: str,
    kind: str,
    blob_bytes: bytes,
    robot: str = "",
    robot_bundle_sha256: str = "",
    fps: float = 0.0,
    n_frames: int = 0,
    rights_policy: dict[str, Any] | None = None,
    producer_manifest: dict[str, Any] | None = None,
    verdict: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Lazily register an existing public item or retarget as an immutable origin revision (`base_id=NULL`)."""
    setup(db)
    db.row_factory = sqlite3.Row
    blob_sha, blob_rel = write_cas_blob(store_root, blob_bytes)

    # Return existing head if already registered with same blob
    head = db.execute("SELECT head_revision_id, generation FROM artifact_heads WHERE artifact_id=?", (artifact_id,)).fetchone()
    if head is not None:
        rev = db.execute("SELECT * FROM artifact_revisions WHERE id=?", (head["head_revision_id"],)).fetchone()
        if rev is not None:
            return _format_revision(rev) | {"generation": int(head["generation"])}

    # Check if an origin revision for this artifact + blob already exists
    existing = db.execute(
        "SELECT * FROM artifact_revisions WHERE artifact_id=? AND blob_sha256=? AND base_id IS NULL ORDER BY id ASC LIMIT 1",
        (artifact_id, blob_sha),
    ).fetchone()
    if existing is not None:
        return _format_revision(existing)

    rights_snap = dict(rights_policy) if isinstance(rights_policy, dict) and rights_policy.get("license_family") else rp.unknown_policy("missing_origin_rights")
    op_params_j = "{}"
    prod_j = _canonical_json(producer_manifest or {})
    rights_j = _canonical_json(rights_snap)
    rev_sha = _compute_revision_sha256(
        artifact_id=artifact_id,
        kind=kind,
        blob_sha256=blob_sha,
        robot=robot,
        robot_bundle_sha256=robot_bundle_sha256,
        fps=fps,
        n_frames=n_frames,
        base_id=None,
        anchor_id=None,
        op_kind="origin",
        op_params_json=op_params_j,
        producer_manifest_json=prod_j,
        rights_snapshot_json=rights_j,
        parent_ids=[],
    )
    now = time.time()
    in_tx = db.in_transaction
    if not in_tx:
        db.execute("BEGIN IMMEDIATE")
    try:
        dup = db.execute("SELECT * FROM artifact_revisions WHERE revision_sha256=?", (rev_sha,)).fetchone()
        if dup is not None:
            rev_id = int(dup["id"])
        else:
            cur = db.execute(
                """INSERT INTO artifact_revisions (
                       revision_sha256, artifact_id, kind, blob_sha256, blob_relpath,
                       robot, robot_bundle_sha256, fps, n_frames,
                       base_id, anchor_id, op_kind, op_params_json,
                       producer_manifest_json, rights_snapshot_json,
                       parent_count, parents_digest, created_at
                   ) VALUES (?,?,?,?,?,?,?,?,?,NULL,NULL,'origin',?,?,?,?,?,?)""",
                (
                    rev_sha, artifact_id, kind, blob_sha, blob_rel,
                    robot, robot_bundle_sha256, float(fps), int(n_frames),
                    op_params_j, prod_j, rights_j, 0, "", now,
                ),
            )
            rev_id = int(cur.lastrowid)
        if verdict is not None:
            _insert_revision_verdict(db, rev_id, verdict, now)
        db.execute(
            "INSERT OR IGNORE INTO artifact_heads(artifact_id, head_revision_id, generation, updated_at) VALUES(?,?,1,?)",
            (artifact_id, rev_id, now),
        )
        row = db.execute("SELECT * FROM artifact_revisions WHERE id=?", (rev_id,)).fetchone()
        head_after = db.execute("SELECT generation FROM artifact_heads WHERE artifact_id=?", (artifact_id,)).fetchone()
        if not in_tx:
            db.commit()
    except Exception:
        if not in_tx:
            db.rollback()
        raise
    return _format_revision(row) | {"generation": int(head_after["generation"]) if head_after else 1}


def _insert_revision_verdict(db: sqlite3.Connection, rev_id: int, verdict: dict[str, Any], now: float) -> None:
    v_ver = str(verdict.get("verdict_version") or "unknown")
    cfg_sha = str(verdict.get("verdict_config_sha256") or "")
    status = str(verdict.get("status") or "NOT_EVALUATED")
    level = str(verdict.get("validation_level") or "L0")
    db.execute(
        """INSERT OR REPLACE INTO revision_verdicts (
               revision_id, verdict_version, config_sha256, status, validation_level, verdict_json, created_at
           ) VALUES (?,?,?,?,?,?,?)""",
        (int(rev_id), v_ver, cfg_sha, status, level, _canonical_json(verdict), now),
    )


def commit_revision_cas(
    db: sqlite3.Connection,
    store_root: Path | str,
    *,
    artifact_id: str,
    kind: str,
    blob_bytes: bytes,
    base_id: int,
    expected_head_id: int,
    expected_generation: int,
    robot: str = "",
    robot_bundle_sha256: str = "",
    fps: float = 0.0,
    n_frames: int = 0,
    op_kind: str = "repair",
    op_params: dict[str, Any] | None = None,
    producer_manifest: dict[str, Any] | None = None,
    extra_parents: list[tuple[int, str]] | None = None,
    checkpoint_policies: list[dict[str, Any]] | tuple[dict[str, Any], ...] = (),
    verdict: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Commit a new derived revision atomically using optimistic Compare-And-Swap.

    Raises `RevisionConflict` (HTTP 409) if `artifact_heads` does not match
    `(expected_head_id, expected_generation)`.
    """
    setup(db)
    db.row_factory = sqlite3.Row
    blob_sha, blob_rel = write_cas_blob(store_root, blob_bytes)
    now = time.time()

    in_tx = db.in_transaction
    if not in_tx:
        db.execute("BEGIN IMMEDIATE")
    try:
        head = db.execute(
            "SELECT head_revision_id, generation FROM artifact_heads WHERE artifact_id=?",
            (artifact_id,),
        ).fetchone()
        if head is None or int(head["head_revision_id"]) != int(expected_head_id) or int(head["generation"]) != int(expected_generation):
            actual_h = int(head["head_revision_id"]) if head else None
            actual_g = int(head["generation"]) if head else None
            raise RevisionConflict(
                f"CAS conflict on {artifact_id}: expected (head={expected_head_id}, gen={expected_generation}), "
                f"actual (head={actual_h}, gen={actual_g})"
            )

        base_row = db.execute("SELECT * FROM artifact_revisions WHERE id=?", (int(base_id),)).fetchone()
        if base_row is None:
            raise ValueError(f"Base revision {base_id} does not exist")
        eff_anchor_id = int(base_row["anchor_id"] if base_row["anchor_id"] is not None else base_row["id"])

        parent_edges: list[tuple[int, str]] = [(int(base_id), "base")]
        for pid, role in (extra_parents or ()):
            rname = str(role)
            if not _is_valid_edge_role(rname):
                raise ValueError(f"Invalid derivation_edges role: {rname}")
            parent_edges.append((int(pid), rname))
        uniq_edges = sorted({(int(pid), str(role)) for pid, role in parent_edges})
        parent_ids = sorted({pid for pid, _ in uniq_edges})
        p_count = len(uniq_edges)
        p_digest = _compute_parents_digest(uniq_edges)

        # Compute live ancestor rights meet
        parent_policies = _collect_ancestor_rights(db, parent_ids)
        rights_meet = rp.meet_rights_policies(parent_policies, checkpoint_policies=checkpoint_policies)

        op_params_j = _canonical_json(op_params or {})
        prod_j = _canonical_json(producer_manifest or {})
        rights_j = _canonical_json(rights_meet)
        rev_sha = _compute_revision_sha256(
            artifact_id=artifact_id,
            kind=kind,
            blob_sha256=blob_sha,
            robot=robot or base_row["robot"],
            robot_bundle_sha256=robot_bundle_sha256 or base_row["robot_bundle_sha256"],
            fps=fps or base_row["fps"],
            n_frames=n_frames or base_row["n_frames"],
            base_id=int(base_id),
            anchor_id=eff_anchor_id,
            op_kind=op_kind,
            op_params_json=op_params_j,
            producer_manifest_json=prod_j,
            rights_snapshot_json=rights_j,
            parent_ids=uniq_edges,
        )

        dup = db.execute("SELECT * FROM artifact_revisions WHERE revision_sha256=?", (rev_sha,)).fetchone()
        if dup is not None:
            new_id = int(dup["id"])
        else:
            cur = db.execute(
                """INSERT INTO artifact_revisions (
                       revision_sha256, artifact_id, kind, blob_sha256, blob_relpath,
                       robot, robot_bundle_sha256, fps, n_frames,
                       base_id, anchor_id, op_kind, op_params_json,
                       producer_manifest_json, rights_snapshot_json,
                       parent_count, parents_digest, created_at
                   ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    rev_sha, artifact_id, kind, blob_sha, blob_rel,
                    robot or base_row["robot"],
                    robot_bundle_sha256 or base_row["robot_bundle_sha256"],
                    float(fps or base_row["fps"]),
                    int(n_frames or base_row["n_frames"]),
                    int(base_id), eff_anchor_id, op_kind, op_params_j,
                    prod_j, rights_j, p_count, p_digest, now,
                ),
            )
            new_id = int(cur.lastrowid)
            for pid, role in uniq_edges:
                db.execute(
                    "INSERT INTO derivation_edges(child_id, parent_id, role) VALUES(?,?,?)",
                    (new_id, int(pid), role),
                )

        if verdict is not None:
            _insert_revision_verdict(db, new_id, verdict, now)

        upd = db.execute(
            """UPDATE artifact_heads
               SET head_revision_id=?, generation=generation+1, updated_at=?
               WHERE artifact_id=? AND head_revision_id=? AND generation=?""",
            (new_id, now, artifact_id, int(expected_head_id), int(expected_generation)),
        )
        if upd.rowcount != 1:
            raise RevisionConflict(f"CAS head update failed for {artifact_id}")

        row = db.execute("SELECT * FROM artifact_revisions WHERE id=?", (new_id,)).fetchone()
        new_gen = int(expected_generation) + 1
        if not in_tx:
            db.commit()
    except Exception:
        if not in_tx:
            db.rollback()
        raise

    return _format_revision(row) | {
        "generation": new_gen,
        "rights_meet": rights_meet,
        "parent_edges": [{"parent_id": pid, "role": role} for pid, role in uniq_edges],
    }


def create_derived_anchor_revision(
    db: sqlite3.Connection,
    store_root: Path | str,
    *,
    artifact_id: str,
    kind: str,
    blob_bytes: bytes,
    op_kind: str,
    parents: list[tuple[int, str]] | tuple[tuple[int, str], ...] = (),
    robot: str = "",
    robot_bundle_sha256: str = "",
    fps: float = 0.0,
    n_frames: int = 0,
    op_params: dict[str, Any] | None = None,
    producer_manifest: dict[str, Any] | None = None,
    origin_rights_policy: dict[str, Any] | None = None,
    checkpoint_policies: list[dict[str, Any]] | tuple[dict[str, Any], ...] = (),
    verdict: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Atomically create a new anchor revision (`base_id=NULL`) for multi-parent `compose`, `retarget`, or `generate`.

    Enforces:
    - `op_kind in ANCHOR_OP_KINDS` (repair/edit ops cannot launder anchors)
    - All parent edge roles validated against `VALID_EDGE_ROLES` (+ `segment_<i>` / `transition_<i>`)
    - `compose` requires `>= 2` distinct parent revision IDs unless `allow_single_parent` in `op_params`
    - `rights_meet` computed across full ancestor closure + `checkpoint_policies` in one `BEGIN IMMEDIATE` tx
    - Stored `(parent_count, parents_digest)` matches actual `derivation_edges` rows.
    """
    if op_kind not in ANCHOR_OP_KINDS:
        raise ValueError(f"op_kind={op_kind} is forbidden from creating a new anchor revision (base_id=NULL)")
    uniq_edges = sorted({(int(pid), str(role)) for pid, role in (parents or ())})
    for pid, role in uniq_edges:
        if pid <= 0:
            raise ValueError(f"Invalid parent_id: {pid}")
        if not _is_valid_edge_role(role):
            raise ValueError(f"Invalid derivation_edges role: {role}")
    parent_ids = sorted({pid for pid, _ in uniq_edges})
    if op_kind == "compose" and len(parent_ids) < 2 and not (op_params or {}).get("allow_single_parent"):
        raise ValueError("compose anchor revision requires at least 2 distinct parent revisions")

    setup(db)
    db.row_factory = sqlite3.Row
    blob_sha, blob_rel = write_cas_blob(store_root, blob_bytes)
    now = time.time()
    p_count = len(uniq_edges)
    p_digest = _compute_parents_digest(uniq_edges)

    in_tx = db.in_transaction
    if not in_tx:
        db.execute("BEGIN IMMEDIATE")
    try:
        if parent_ids:
            parent_policies = _collect_ancestor_rights(db, parent_ids)
            if origin_rights_policy:
                parent_policies = list(parent_policies) + [origin_rights_policy]
            rights_meet = rp.meet_rights_policies(parent_policies, checkpoint_policies=checkpoint_policies)
        else:
            base_pol = origin_rights_policy if isinstance(origin_rights_policy, dict) and origin_rights_policy.get("license_family") else rp.unknown_policy("missing_generate_origin_rights")
            rights_meet = rp.meet_rights_policies([base_pol], checkpoint_policies=checkpoint_policies)

        op_params_j = _canonical_json(op_params or {})
        prod_j = _canonical_json(producer_manifest or {})
        rights_j = _canonical_json(rights_meet)
        rev_sha = _compute_revision_sha256(
            artifact_id=artifact_id,
            kind=kind,
            blob_sha256=blob_sha,
            robot=robot,
            robot_bundle_sha256=robot_bundle_sha256,
            fps=fps,
            n_frames=n_frames,
            base_id=None,
            anchor_id=None,
            op_kind=op_kind,
            op_params_json=op_params_j,
            producer_manifest_json=prod_j,
            rights_snapshot_json=rights_j,
            parent_ids=uniq_edges,
        )

        dup = db.execute("SELECT * FROM artifact_revisions WHERE revision_sha256=?", (rev_sha,)).fetchone()
        if dup is not None:
            new_id = int(dup["id"])
        else:
            cur = db.execute(
                """INSERT INTO artifact_revisions (
                       revision_sha256, artifact_id, kind, blob_sha256, blob_relpath,
                       robot, robot_bundle_sha256, fps, n_frames,
                       base_id, anchor_id, op_kind, op_params_json,
                       producer_manifest_json, rights_snapshot_json,
                       parent_count, parents_digest, created_at
                   ) VALUES (?,?,?,?,?,?,?,?,?,NULL,NULL,?,?,?,?,?,?,?)""",
                (
                    rev_sha, artifact_id, kind, blob_sha, blob_rel,
                    robot, robot_bundle_sha256, float(fps), int(n_frames),
                    op_kind, op_params_j, prod_j, rights_j,
                    p_count, p_digest, now,
                ),
            )
            new_id = int(cur.lastrowid)
            for pid, role in uniq_edges:
                db.execute(
                    "INSERT INTO derivation_edges(child_id, parent_id, role) VALUES(?,?,?)",
                    (new_id, int(pid), role),
                )

        if verdict is not None:
            _insert_revision_verdict(db, new_id, verdict, now)

        head = db.execute("SELECT head_revision_id, generation FROM artifact_heads WHERE artifact_id=?", (artifact_id,)).fetchone()
        if head is None:
            db.execute(
                "INSERT INTO artifact_heads(artifact_id, head_revision_id, generation, updated_at) VALUES(?,?,1,?)",
                (artifact_id, new_id, now),
            )
            new_gen = 1
        elif int(head["head_revision_id"]) == new_id:
            new_gen = int(head["generation"])
        else:
            db.execute(
                "UPDATE artifact_heads SET head_revision_id=?, generation=generation+1, updated_at=? WHERE artifact_id=?",
                (new_id, now, artifact_id),
            )
            new_gen = int(head["generation"]) + 1

        row = db.execute("SELECT * FROM artifact_revisions WHERE id=?", (new_id,)).fetchone()
        if not in_tx:
            db.commit()
    except Exception:
        if not in_tx:
            db.rollback()
        raise

    return _format_revision(row) | {
        "generation": new_gen,
        "rights_meet": rights_meet,
        "parent_edges": [{"parent_id": pid, "role": role} for pid, role in uniq_edges],
    }


def list_revisions(db: sqlite3.Connection, artifact_id: str) -> dict[str, Any]:
    """Return full revision lineage, edges, head pointer, verdicts, and live rights_meet for `artifact_id`."""
    setup(db)
    db.row_factory = sqlite3.Row
    head = db.execute("SELECT * FROM artifact_heads WHERE artifact_id=?", (artifact_id,)).fetchone()
    revs = db.execute(
        "SELECT * FROM artifact_revisions WHERE artifact_id=? ORDER BY id ASC",
        (artifact_id,),
    ).fetchall()
    rev_ids = [int(r["id"]) for r in revs]
    edges: list[dict[str, Any]] = []
    verdicts_by_rev: dict[int, list[dict[str, Any]]] = {}
    if rev_ids:
        ph = ",".join("?" for _ in rev_ids)
        for er in db.execute(f"SELECT child_id, parent_id, role FROM derivation_edges WHERE child_id IN ({ph})", rev_ids).fetchall():
            edges.append({"child_id": int(er["child_id"]), "parent_id": int(er["parent_id"]), "role": er["role"]})
        for vr in db.execute(
            f"SELECT revision_id, verdict_version, config_sha256, status, validation_level, verdict_json, created_at "
            f"FROM revision_verdicts WHERE revision_id IN ({ph}) ORDER BY created_at DESC",
            rev_ids,
        ).fetchall():
            try:
                vobj = json.loads(vr["verdict_json"] or "{}")
            except ValueError:
                vobj = {}
            verdicts_by_rev.setdefault(int(vr["revision_id"]), []).append({
                "verdict_version": vr["verdict_version"],
                "config_sha256": vr["config_sha256"],
                "status": vr["status"],
                "validation_level": vr["validation_level"],
                "verdict": vobj,
                "created_at": vr["created_at"],
            })

    items = []
    lineage_errors: list[str] = []
    for r in revs:
        fmt = _format_revision(r)
        ok_lin, lin_err = verify_revision_lineage_edges(db, fmt["id"])
        fmt["lineage_valid"] = ok_lin
        if not ok_lin:
            fmt["lineage_error"] = lin_err
            lineage_errors.append(lin_err)
        fmt["verdicts"] = verdicts_by_rev.get(fmt["id"], [])
        items.append(fmt)

    live_rights_meet = None
    if head is not None:
        policies = _collect_ancestor_rights(db, [int(head["head_revision_id"])])
        live_rights_meet = rp.meet_rights_policies(policies)

    return {
        "artifact_id": artifact_id,
        "head_revision_id": int(head["head_revision_id"]) if head else None,
        "generation": int(head["generation"]) if head else 0,
        "revision_count": len(items),
        "lineage_valid": len(lineage_errors) == 0,
        "lineage_errors": lineage_errors,
        "revisions": items,
        "derivation_edges": edges,
        "rights_meet": live_rights_meet,
    }


# ---------------- M4.1 Program Execution & Patch Job Store ----------------

class ProgramVersionConflict(RevisionConflict):
    """Raised when atomic CAS on `program_executions` sees a stale `(base_revision_id, expected_generation)`."""

    def __init__(self, message: str, *, expected_generation: int, current_generation: int, current_revision_id: int | None, changed_blocks: list[str] | None = None):
        super().__init__(message)
        self.expected_generation = expected_generation
        self.current_generation = current_generation
        self.current_revision_id = current_revision_id
        self.changed_blocks = list(changed_blocks or [])


class ProgramNotFound(KeyError):
    """Raised when a program or execution does not exist or belongs to another owner."""


def save_program_execution(
    db: sqlite3.Connection,
    *,
    execution_id: str,
    program_id: str,
    manifest: dict[str, Any],
    status: str = "PREVIEW",
    owner: str = "",
    idempotency_key: str = "",
    revision_id: int | None = None,
    parent_execution_id: str | None = None,
    generation: int = 0,
    is_head: bool = False,
    expires_at: float | None = None,
) -> dict[str, Any]:
    """Persist a `MotionExecutionRecordV1` row. Use `commit_program_execution_cas` to advance HEAD."""
    manifest_json = _canonical_json(manifest)
    manifest_sha = _sha256_bytes(manifest_json.encode("utf-8"))
    program_hash = str(manifest.get("program_hash") or "")
    now = time.time()
    idem = str(idempotency_key or "").strip()
    own = str(owner or "")
    db.execute(
        """INSERT INTO program_executions (
               execution_id, program_id, revision_id, parent_execution_id,
               generation, is_head, status, owner, idempotency_key, program_hash,
               manifest_sha256, manifest_json, created_at, expires_at
           ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            execution_id,
            program_id,
            int(revision_id) if revision_id is not None else None,
            parent_execution_id,
            int(generation),
            1 if is_head else 0,
            status,
            own,
            idem,
            program_hash,
            manifest_sha,
            manifest_json,
            now,
            expires_at,
        ),
    )
    return {
        "execution_id": execution_id,
        "program_id": program_id,
        "revision_id": int(revision_id) if revision_id is not None else None,
        "parent_execution_id": parent_execution_id,
        "generation": int(generation),
        "is_head": bool(is_head),
        "status": status,
        "owner": own,
        "idempotency_key": idem,
        "program_hash": program_hash,
        "manifest_sha256": manifest_sha,
        "manifest": manifest,
        "created_at": now,
        "expires_at": expires_at,
    }


def _decode_program_execution(row: sqlite3.Row | tuple | None, db: sqlite3.Connection | None = None) -> dict[str, Any] | None:
    if row is None:
        return None
    if isinstance(row, sqlite3.Row):
        d = dict(row)
    else:
        cols = [
            "execution_id", "program_id", "revision_id", "parent_execution_id",
            "generation", "is_head", "status", "owner", "idempotency_key", "program_hash",
            "manifest_sha256", "manifest_json", "created_at", "expires_at",
        ]
        d = dict(zip(cols, row))
    try:
        manifest = json.loads(d.pop("manifest_json") or "{}")
    except Exception:
        manifest = {}
    d["manifest"] = manifest
    d["is_head"] = bool(d.get("is_head"))
    d.setdefault("owner", "")
    d.setdefault("idempotency_key", "")
    _ = db
    return d


def get_program_execution(db: sqlite3.Connection, execution_id: str) -> dict[str, Any] | None:
    row = db.execute(
        """SELECT execution_id, program_id, revision_id, parent_execution_id,
                  generation, is_head, status, owner, idempotency_key, program_hash,
                  manifest_sha256, manifest_json, created_at, expires_at
           FROM program_executions WHERE execution_id=?""",
        (execution_id,),
    ).fetchone()
    return _decode_program_execution(row)


def get_program_execution_by_idempotency(
    db: sqlite3.Connection,
    owner: str,
    program_id: str,
    idempotency_key: str,
    *,
    statuses: tuple[str, ...] = ("COMMITTED", "SUPERSEDED"),
) -> dict[str, Any] | None:
    idem = str(idempotency_key or "").strip()
    if not idem:
        return None
    placeholders = ",".join("?" for _ in statuses)
    row = db.execute(
        f"""SELECT execution_id, program_id, revision_id, parent_execution_id,
                   generation, is_head, status, owner, idempotency_key, program_hash,
                   manifest_sha256, manifest_json, created_at, expires_at
            FROM program_executions
            WHERE owner=? AND program_id=? AND idempotency_key=? AND status IN ({placeholders})
            ORDER BY generation DESC, created_at DESC LIMIT 1""",
        (str(owner or ""), program_id, idem, *statuses),
    ).fetchone()
    return _decode_program_execution(row)


def get_program_head(db: sqlite3.Connection, program_id: str) -> dict[str, Any] | None:
    row = db.execute(
        """SELECT execution_id, program_id, revision_id, parent_execution_id,
                  generation, is_head, status, owner, idempotency_key, program_hash,
                  manifest_sha256, manifest_json, created_at, expires_at
           FROM program_executions WHERE program_id=? AND is_head=1 LIMIT 1""",
        (program_id,),
    ).fetchone()
    return _decode_program_execution(row)


def list_program_revisions(db: sqlite3.Connection, program_id: str, limit: int = 40, *, owner: str | None = None) -> list[dict[str, Any]]:
    if owner is not None:
        rows = db.execute(
            """SELECT execution_id, program_id, revision_id, parent_execution_id,
                      generation, is_head, status, owner, idempotency_key, program_hash,
                      manifest_sha256, manifest_json, created_at, expires_at
               FROM program_executions
               WHERE program_id=? AND owner=? AND status IN ('COMMITTED', 'SUPERSEDED') AND revision_id IS NOT NULL
               ORDER BY generation DESC, created_at DESC LIMIT ?""",
            (program_id, str(owner), int(limit)),
        ).fetchall()
    else:
        rows = db.execute(
            """SELECT execution_id, program_id, revision_id, parent_execution_id,
                      generation, is_head, status, owner, idempotency_key, program_hash,
                      manifest_sha256, manifest_json, created_at, expires_at
               FROM program_executions
               WHERE program_id=? AND status IN ('COMMITTED', 'SUPERSEDED') AND revision_id IS NOT NULL
               ORDER BY generation DESC, created_at DESC LIMIT ?""",
            (program_id, int(limit)),
        ).fetchall()
    out: list[dict[str, Any]] = []
    for r in rows:
        dec = _decode_program_execution(r)
        if dec is not None:
            m = dec.get("manifest") or {}
            out.append({
                "execution_id": dec["execution_id"],
                "program_id": dec["program_id"],
                "revision_id": dec["revision_id"],
                "parent_execution_id": dec["parent_execution_id"],
                "generation": dec["generation"],
                "is_head": dec["is_head"],
                "status": dec["status"],
                "program_hash": dec["program_hash"],
                "manifest_sha256": dec["manifest_sha256"],
                "frame_count": m.get("frame_count"),
                "intended_use": m.get("intended_use"),
                "summary": (m.get("digest") or {}).get("summary") or (m.get("program_spec") or {}).get("text", ""),
                "reused_blocks": m.get("reused_blocks") or [],
                "recompiled_blocks": m.get("recompiled_blocks") or [],
                "created_at": dec["created_at"],
            })
    return out


def commit_program_execution_cas(
    db: sqlite3.Connection,
    *,
    program_id: str,
    new_execution_id: str,
    new_revision_id: int,
    new_manifest: dict[str, Any],
    base_revision_id: int | None,
    expected_generation: int,
    owner: str = "",
    idempotency_key: str = "",
    parent_execution_id: str | None = None,
    mark_preview_id: str | None = None,
) -> dict[str, Any]:
    """Atomically advance HEAD for `program_id` inside `BEGIN IMMEDIATE` transaction with owner CAS guard."""
    enable_pragmas(db)
    owns_tx = not db.in_transaction
    own = str(owner or "")
    if owns_tx:
        db.execute("BEGIN IMMEDIATE")
    try:
        head = get_program_head(db, program_id)
        if head is None:
            if int(expected_generation) != 0 or base_revision_id not in (None, 0):
                raise ProgramVersionConflict(
                    "Program head missing or generation mismatch",
                    expected_generation=int(expected_generation),
                    current_generation=0,
                    current_revision_id=None,
                )
            new_gen = 1
        else:
            if str(head.get("owner") or "") != own:
                raise ProgramNotFound(f"Program {program_id} not found")
            cur_gen = int(head["generation"])
            cur_rev = int(head["revision_id"]) if head["revision_id"] is not None else None
            if cur_gen != int(expected_generation) or (base_revision_id is not None and cur_rev != int(base_revision_id)):
                changed = list((head.get("manifest") or {}).get("recompiled_blocks") or [])
                raise ProgramVersionConflict(
                    f"Version conflict: expected gen={expected_generation}/rev={base_revision_id}, current gen={cur_gen}/rev={cur_rev}",
                    expected_generation=int(expected_generation),
                    current_generation=cur_gen,
                    current_revision_id=cur_rev,
                    changed_blocks=changed,
                )
            cur = db.execute(
                """UPDATE program_executions
                   SET is_head=0, status='SUPERSEDED'
                   WHERE execution_id=? AND program_id=? AND owner=? AND is_head=1 AND generation=?""",
                (head["execution_id"], program_id, own, cur_gen),
            )
            if cur.rowcount != 1:
                raise ProgramVersionConflict(
                    "Concurrent HEAD advancement detected",
                    expected_generation=int(expected_generation),
                    current_generation=cur_gen,
                    current_revision_id=cur_rev,
                )
            new_gen = cur_gen + 1

        if mark_preview_id:
            db.execute(
                "UPDATE program_executions SET status='SUPERSEDED' WHERE execution_id=? AND program_id=? AND owner=? AND status='PREVIEW'",
                (mark_preview_id, program_id, own),
            )

        manifest_copy = dict(new_manifest)
        manifest_copy["execution_id"] = new_execution_id
        manifest_copy["program_id"] = program_id
        manifest_copy["revision_id"] = int(new_revision_id)
        manifest_copy["parent_revision_id"] = base_revision_id
        manifest_copy["generation"] = new_gen
        manifest_copy["status"] = "COMMITTED"

        saved = save_program_execution(
            db,
            execution_id=new_execution_id,
            program_id=program_id,
            manifest=manifest_copy,
            status="COMMITTED",
            owner=own,
            idempotency_key=idempotency_key,
            revision_id=int(new_revision_id),
            parent_execution_id=parent_execution_id or (head["execution_id"] if head else None),
            generation=new_gen,
            is_head=True,
            expires_at=None,
        )
        if owns_tx:
            db.commit()
        return saved
    except Exception:
        if owns_tx and db.in_transaction:
            db.rollback()
        raise


def create_patch_job(
    db: sqlite3.Connection,
    *,
    job_id: str,
    program_id: str,
    owner: str,
    base_revision_id: int,
    expected_generation: int,
    idempotency_key: str,
    request_obj: dict[str, Any],
    state: str = "QUEUED",
) -> dict[str, Any]:
    now = time.time()
    req_json = _canonical_json(request_obj)
    db.execute(
        """INSERT INTO program_patch_jobs (
               job_id, program_id, owner, base_revision_id, expected_generation,
               idempotency_key, state, progress_pct, stage_detail, request_json,
               created_at, updated_at
           ) VALUES (?, ?, ?, ?, ?, ?, ?, 0, '', ?, ?, ?)""",
        (job_id, program_id, owner, int(base_revision_id), int(expected_generation), idempotency_key, state, req_json, now, now),
    )
    return get_patch_job(db, job_id) or {}


def get_patch_job(db: sqlite3.Connection, job_id: str) -> dict[str, Any] | None:
    row = db.execute(
        """SELECT job_id, program_id, owner, base_revision_id, expected_generation,
                  idempotency_key, state, progress_pct, stage_detail, request_json,
                  result_json, error_code, error_detail, preview_id, cancel_requested,
                  created_at, updated_at
           FROM program_patch_jobs WHERE job_id=?""",
        (job_id,),
    ).fetchone()
    if row is None:
        return None
    cols = [
        "job_id", "program_id", "owner", "base_revision_id", "expected_generation",
        "idempotency_key", "state", "progress_pct", "stage_detail", "request_json",
        "result_json", "error_code", "error_detail", "preview_id", "cancel_requested",
        "created_at", "updated_at",
    ]
    d = dict(row) if isinstance(row, sqlite3.Row) else dict(zip(cols, row))
    d["request"] = json.loads(d.pop("request_json") or "{}")
    rj = d.pop("result_json")
    d["result"] = json.loads(rj) if rj else None
    d["cancel_requested"] = bool(d.get("cancel_requested"))
    return d


def get_patch_job_by_idempotency(
    db: sqlite3.Connection,
    owner: str,
    program_id: str,
    idempotency_key: str,
) -> dict[str, Any] | None:
    row = db.execute(
        "SELECT job_id FROM program_patch_jobs WHERE owner=? AND program_id=? AND idempotency_key=? LIMIT 1",
        (owner, program_id, idempotency_key),
    ).fetchone()
    if row is None:
        return None
    jid = row["job_id"] if isinstance(row, sqlite3.Row) else row[0]
    return get_patch_job(db, str(jid))


def update_patch_job(
    db: sqlite3.Connection,
    job_id: str,
    *,
    state: str | None = None,
    progress_pct: int | None = None,
    stage_detail: str | None = None,
    result_obj: dict[str, Any] | None = None,
    error_code: str | None = None,
    error_detail: str | None = None,
    preview_id: str | None = None,
) -> None:
    sets = ["updated_at=?"]
    params: list[Any] = [time.time()]
    if state is not None:
        sets.append("state=?")
        params.append(state)
    if progress_pct is not None:
        sets.append("progress_pct=?")
        params.append(max(0, min(100, int(progress_pct))))
    if stage_detail is not None:
        sets.append("stage_detail=?")
        params.append(str(stage_detail)[:200])
    if result_obj is not None:
        sets.append("result_json=?")
        params.append(_canonical_json(result_obj))
    if error_code is not None:
        sets.append("error_code=?")
        params.append(str(error_code)[:80])
    if error_detail is not None:
        sets.append("error_detail=?")
        params.append(str(error_detail)[:500])
    if preview_id is not None:
        sets.append("preview_id=?")
        params.append(str(preview_id))
    params.append(job_id)
    db.execute(f"UPDATE program_patch_jobs SET {', '.join(sets)} WHERE job_id=?", params)


def request_cancel_patch_job(db: sqlite3.Connection, job_id: str, owner: str | None = None) -> dict[str, Any] | None:
    job = get_patch_job(db, job_id)
    if job is None:
        return None
    if owner is not None and str(job["owner"] or "") != str(owner):
        return None
    if job["state"] in ("READY", "BLOCKED", "FAILED", "CANCELLED"):
        return job
    db.execute(
        "UPDATE program_patch_jobs SET cancel_requested=1, state='CANCELLED', updated_at=? WHERE job_id=?",
        (time.time(), job_id),
    )
    return get_patch_job(db, job_id)
