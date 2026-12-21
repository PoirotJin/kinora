"""Public collections: shared open-source motion datasets and pre-computed robot retargets.

Visible to all authenticated users (read/preview/download/batch-download);
managed exclusively by admins via HTTP API or server-side CLI.
"""
from collections import OrderedDict
from concurrent.futures import Future
from contextlib import closing
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import threading
import time
import urllib.error
import urllib.request
import zipfile
import zlib

from review_access import Forbidden
import rights_policy as rp

PROJECT = Path(__file__).resolve().parents[1]
ID_RE = re.compile(r'^[a-zA-Z0-9_-]{1,64}$')
ITEM_ID_RE = re.compile(r'^[a-zA-Z0-9_.-]{1,96}$')
ROBOT_RE = re.compile(r'^[a-zA-Z0-9_-]{1,64}$')
SOURCE_READ_ERRORS = (ValueError, KeyError, OSError, EOFError, zipfile.BadZipFile, zlib.error)

DEFAULT_PAGE_SIZE = 50
MAX_PAGE_SIZE = 100
MAX_BATCH_ITEMS = 50
MAX_BATCH_BYTES = 256 * 1024 * 1024  # 256 MiB per batch ZIP archive
_ADMIN_PROXY = {'username': '__public_collection__', 'role': 'admin'}


class PublicCollectionMissing(ValueError):
    pass


def _ensure_column(db, table, col, ddl):
    cols = {r[1] for r in db.execute(f'PRAGMA table_info({table})').fetchall()}
    if col not in cols:
        db.execute(f'ALTER TABLE {table} ADD COLUMN {col} {ddl}')


def setup(db):
    db.executescript('''
        CREATE TABLE IF NOT EXISTS public_collections(
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            description TEXT NOT NULL DEFAULT '',
            source_dataset TEXT NOT NULL DEFAULT '',
            license TEXT NOT NULL DEFAULT '',
            tags_json TEXT NOT NULL DEFAULT '[]',
            sort_order INTEGER NOT NULL DEFAULT 0,
            published INTEGER NOT NULL DEFAULT 1,
            created REAL NOT NULL,
            updated REAL NOT NULL,
            created_by TEXT NOT NULL DEFAULT 'admin',
            rights_policy_json TEXT NOT NULL DEFAULT ''
        );
        CREATE TABLE IF NOT EXISTS public_collection_items(
            collection_id TEXT NOT NULL,
            item_id TEXT NOT NULL,
            motion_id TEXT,
            title TEXT NOT NULL,
            category TEXT NOT NULL DEFAULT '',
            duration_s REAL,
            fps REAL NOT NULL DEFAULT 30.0,
            frames INTEGER,
            source_relpath TEXT NOT NULL DEFAULT '',
            source_sha256 TEXT NOT NULL DEFAULT '',
            source_bytes INTEGER NOT NULL DEFAULT 0,
            metadata_json TEXT NOT NULL DEFAULT '{}',
            sort_order INTEGER NOT NULL DEFAULT 0,
            created REAL NOT NULL,
            updated REAL NOT NULL,
            PRIMARY KEY(collection_id, item_id)
        );
        CREATE INDEX IF NOT EXISTS public_items_order
            ON public_collection_items(collection_id, sort_order, item_id);
        CREATE TABLE IF NOT EXISTS public_collection_retargets(
            collection_id TEXT NOT NULL,
            item_id TEXT NOT NULL,
            robot TEXT NOT NULL,
            job_id TEXT NOT NULL DEFAULT '',
            result_relpath TEXT NOT NULL DEFAULT '',
            result_sha256 TEXT NOT NULL DEFAULT '',
            result_bytes INTEGER NOT NULL DEFAULT 0,
            frames INTEGER,
            fps REAL,
            verified INTEGER NOT NULL DEFAULT 1,
            note TEXT NOT NULL DEFAULT '',
            created REAL NOT NULL,
            updated REAL NOT NULL,
            source_sha256 TEXT NOT NULL DEFAULT '',
            robot_sha256 TEXT NOT NULL DEFAULT '',
            eido_checkpoint_sha256 TEXT NOT NULL DEFAULT '',
            verifier_version TEXT NOT NULL DEFAULT '',
            provenance_key_hash TEXT NOT NULL DEFAULT '',
            PRIMARY KEY(collection_id, item_id, robot)
        );
        CREATE INDEX IF NOT EXISTS public_retargets_robot
            ON public_collection_retargets(collection_id, robot, item_id);
        CREATE TABLE IF NOT EXISTS public_item_kinematics(
            collection_id TEXT NOT NULL,
            item_id TEXT NOT NULL,
            source_sha256 TEXT NOT NULL DEFAULT '',
            digest_version TEXT NOT NULL DEFAULT '',
            frames INTEGER,
            fps REAL,
            duration_s REAL,
            start_support TEXT NOT NULL DEFAULT '',
            end_support TEXT NOT NULL DEFAULT '',
            start_speed_mps REAL,
            end_speed_mps REAL,
            mean_speed_mps REAL,
            start_heading_deg REAL,
            end_heading_deg REAL,
            yaw_delta_deg REAL,
            pelvis_height_start_m REAL,
            pelvis_height_end_m REAL,
            pelvis_height_min_m REAL,
            loopability_score REAL,
            max_skate_mps REAL,
            min_floor_m REAL,
            dominant_phase TEXT NOT NULL DEFAULT '',
            issue_count INTEGER NOT NULL DEFAULT 0,
            segments_json TEXT NOT NULL DEFAULT '[]',
            boundary_json TEXT NOT NULL DEFAULT '{}',
            updated REAL NOT NULL,
            PRIMARY KEY(collection_id, item_id)
        );
        CREATE INDEX IF NOT EXISTS public_item_kin_filters
            ON public_item_kinematics(collection_id, start_support, end_support, loopability_score, max_skate_mps);
        CREATE TABLE IF NOT EXISTS public_retarget_verdicts(
            collection_id TEXT NOT NULL,
            item_id TEXT NOT NULL,
            robot TEXT NOT NULL,
            result_sha256 TEXT NOT NULL DEFAULT '',
            verdict_version TEXT NOT NULL DEFAULT '',
            status TEXT NOT NULL DEFAULT 'NOT_EVALUATED',
            validation_level TEXT NOT NULL DEFAULT 'L0',
            coverage_json TEXT NOT NULL DEFAULT '{}',
            min_clearance_m REAL,
            max_collision_penetration_m REAL,
            max_ground_penetration_m REAL,
            max_joint_violation_rad REAL,
            min_joint_margin_rad REAL,
            contact_slide_proxy_mps REAL,
            root_step_max_m REAL,
            violating_intervals_json TEXT NOT NULL DEFAULT '[]',
            conflict_reasons_json TEXT NOT NULL DEFAULT '[]',
            unconverged_reasons_json TEXT NOT NULL DEFAULT '[]',
            updated REAL NOT NULL,
            PRIMARY KEY(collection_id, item_id, robot)
        );
        CREATE INDEX IF NOT EXISTS public_rt_verdicts_status
            ON public_retarget_verdicts(collection_id, robot, status, validation_level);
        CREATE TABLE IF NOT EXISTS public_collection_events(
            id INTEGER PRIMARY KEY,
            actor TEXT NOT NULL,
            collection_id TEXT NOT NULL,
            item_id TEXT,
            robot TEXT,
            action TEXT NOT NULL,
            at REAL NOT NULL
        );
        CREATE TABLE IF NOT EXISTS public_collection_feedback(
            feedback_id TEXT PRIMARY KEY,
            collection_id TEXT NOT NULL,
            item_id TEXT NOT NULL,
            motion_id TEXT NOT NULL DEFAULT '',
            item_title TEXT NOT NULL DEFAULT '',
            robot TEXT NOT NULL DEFAULT '',
            issue_type TEXT NOT NULL DEFAULT 'other',
            bad_start_frame INTEGER,
            bad_end_frame INTEGER,
            description TEXT NOT NULL DEFAULT '',
            reporter TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'pending',
            train_run_id TEXT NOT NULL DEFAULT '',
            metrics_before_json TEXT NOT NULL DEFAULT '{}',
            metrics_after_json TEXT NOT NULL DEFAULT '{}',
            resolution_note TEXT NOT NULL DEFAULT '',
            created REAL NOT NULL,
            updated REAL NOT NULL
        );
        CREATE INDEX IF NOT EXISTS public_feedback_status
            ON public_collection_feedback(status, created DESC);
        CREATE INDEX IF NOT EXISTS public_feedback_item
            ON public_collection_feedback(collection_id, item_id, created DESC);
    ''')
    # Idempotent ALTER migrations for pre-existing production databases
    _ensure_column(db, 'public_collections', 'rights_policy_json', "TEXT NOT NULL DEFAULT ''")
    for col_name in (
        'source_sha256',
        'robot_sha256',
        'eido_checkpoint_sha256',
        'verifier_version',
        'provenance_key_hash',
        'engine_code_sha256',
        'robot_bundle_sha256',
    ):
        _ensure_column(db, 'public_collection_retargets', col_name, "TEXT NOT NULL DEFAULT ''")
    _ensure_column(db, 'public_collection_retargets', 'provenance_tier', "TEXT NOT NULL DEFAULT 'eido_live'")
    _ensure_column(db, 'public_collection_retargets', 'head_revision_id', 'INTEGER')
    db.execute(
        'CREATE INDEX IF NOT EXISTS public_retargets_prov_key '
        'ON public_collection_retargets(provenance_key_hash)'
    )
    # Verdict freshness & interval columns (M2.0)
    _ensure_column(db, 'public_retarget_verdicts', 'robot_bundle_sha256', "TEXT NOT NULL DEFAULT ''")
    _ensure_column(db, 'public_retarget_verdicts', 'config_sha256', "TEXT NOT NULL DEFAULT ''")
    _ensure_column(db, 'public_retarget_verdicts', 'check_intervals_json', "TEXT NOT NULL DEFAULT '{}'")
    _ensure_column(db, 'public_retarget_verdicts', 'contact_coverage_ratio', 'REAL')
    # Feedback triage columns (M2.3)
    _ensure_column(db, 'public_collection_feedback', 'triage_class', "TEXT NOT NULL DEFAULT ''")
    _ensure_column(db, 'public_collection_feedback', 'triage_evidence_json', "TEXT NOT NULL DEFAULT '{}'")
    _ensure_column(db, 'public_collection_feedback', 'triage_version', "TEXT NOT NULL DEFAULT ''")
    _ensure_column(db, 'public_collection_feedback', 'repair_revision_id', 'INTEGER')
    # Quarantine legacy pre-computed G1 rows (only writes when unquarantined rows exist)
    if db.execute(
        "SELECT 1 FROM public_collection_retargets WHERE note LIKE 'Pre-computed%' AND provenance_tier != 'legacy_quarantined' LIMIT 1"
    ).fetchone():
        db.execute(
            "UPDATE public_collection_retargets SET provenance_tier='legacy_quarantined' "
            "WHERE note LIKE 'Pre-computed%' AND provenance_tier != 'legacy_quarantined'"
        )


def storage_root(store_root):
    root = (Path(store_root).resolve() / 'review' / 'public_collections')
    root.mkdir(parents=True, exist_ok=True)
    return root


def _safe_relpath(store_root, relpath):
    """Resolve a stored relative path strictly inside review/public_collections."""
    if not isinstance(relpath, str) or not relpath.strip():
        raise ValueError('无效的资源路径')
    if relpath.startswith('/') or '\\' in relpath or '..' in Path(relpath).parts:
        raise ValueError('非法资源路径')
    base = storage_root(store_root).resolve()
    target = (base / relpath).resolve()
    try:
        target.relative_to(base)
    except ValueError as exc:
        raise ValueError('资源路径越界') from exc
    return target


def _validate_id(value, pattern, label):
    if not isinstance(value, str) or not pattern.fullmatch(value):
        raise ValueError(f'无效的{label}')
    return value


def _robot_info(robot_id):
    from retarget_robots import ROBOTS
    spec = ROBOTS.get(robot_id)
    if spec:
        return dict(id=robot_id, label=spec['label'], dof=spec['dof'])
    return dict(id=robot_id, label=robot_id, dof=None)


def _require_visible_collection(db, cid, user):
    _validate_id(cid, ID_RE, '公共集合编号')
    db.row_factory = sqlite3.Row
    row = db.execute('SELECT * FROM public_collections WHERE id=?', (cid,)).fetchone()
    if row is None:
        raise PublicCollectionMissing('公共集合不存在')
    if not row['published'] and user.get('role') != 'admin':
        raise PublicCollectionMissing('公共集合不存在或未发布')
    return dict(row)


def resolve_policy_for_row(row):
    return rp.resolve_collection_policy(row)


def _require_intended_use(col_row, intended_use):
    use = rp.normalize_intended_use(intended_use)
    if not use:
        return ''
    policy = resolve_policy_for_row(col_row)
    ok, reason = rp.allows_intended_use(policy, use)
    if not ok:
        raise Forbidden(f'集合 {col_row["id"]} 不允许 intended_use={use}: {reason}')
    return use


def format_provenance(rt):
    d = dict(rt) if not isinstance(rt, dict) else rt
    return dict(
        source_sha256=d.get('source_sha256') or '',
        robot_sha256=d.get('robot_sha256') or '',
        robot_bundle_sha256=d.get('robot_bundle_sha256') or '',
        eido_checkpoint_sha256=d.get('eido_checkpoint_sha256') or '',
        engine_code_sha256=d.get('engine_code_sha256') or '',
        verifier_version=d.get('verifier_version') or '',
        provenance_key_hash=d.get('provenance_key_hash') or '',
        provenance_tier=d.get('provenance_tier') or 'eido_live',
        head_revision_id=d.get('head_revision_id'),
        result_sha256=d.get('result_sha256') or '',
    )


def upsert_retarget_verdict(db, cid, item_id, robot, result_sha256, verdict):
    """Upsert a computed `kinora-verdict-v2` row into `public_retarget_verdicts`."""
    m = verdict.get('metrics') or {}
    db.execute(
        '''INSERT INTO public_retarget_verdicts (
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
               updated=excluded.updated''',
        (
            cid,
            item_id,
            robot,
            str(result_sha256 or verdict.get('motion_sha256') or ''),
            str(verdict.get('verdict_version') or ''),
            str(verdict.get('robot_bundle_sha256') or m.get('robot_bundle_sha256') or ''),
            str(verdict.get('verdict_config_sha256') or ''),
            str(verdict.get('status') or 'NOT_EVALUATED'),
            str(verdict.get('validation_level') or 'L0'),
            json.dumps(verdict.get('coverage') or {}, separators=(',', ':')),
            m.get('min_clearance_m'),
            m.get('max_collision_penetration_m'),
            m.get('max_ground_penetration_m'),
            m.get('max_joint_violation_rad'),
            m.get('min_joint_margin_rad'),
            m.get('contact_slide_proxy_mps'),
            m.get('contact_coverage_ratio'),
            m.get('root_step_max_m'),
            json.dumps(verdict.get('violating_intervals') or [], separators=(',', ':')),
            json.dumps(verdict.get('check_intervals') or {}, separators=(',', ':')),
            json.dumps(verdict.get('conflict_reasons') or [], separators=(',', ':')),
            json.dumps(verdict.get('unconverged_reasons') or [], separators=(',', ':')),
            time.time(),
        ),
    )


def _fresh_verdict_versions():
    from motion_verdict import VERDICT_CONFIG_SHA256, VERDICT_VERSION
    return VERDICT_VERSION, VERDICT_CONFIG_SHA256


def _fresh_digest_version():
    from motion_digest import DIGEST_VERSION
    return DIGEST_VERSION


def _is_verdict_fresh(vr, rt, expected_ver, expected_cfg_sha):
    if vr is None:
        return False
    vr_d = dict(vr) if not isinstance(vr, dict) else vr
    rt_d = dict(rt) if not isinstance(rt, dict) else rt
    return (
        bool(rt_d.get('result_sha256'))
        and vr_d.get('result_sha256') == rt_d.get('result_sha256')
        and vr_d.get('verdict_version') == expected_ver
        and vr_d.get('config_sha256') == expected_cfg_sha
    )


def _is_kin_fresh(kr, item_row, expected_digest_ver):
    if kr is None:
        return False
    kr_d = dict(kr) if not isinstance(kr, dict) else kr
    it_d = dict(item_row) if not isinstance(item_row, dict) else item_row
    if kr_d.get('digest_version') != expected_digest_ver:
        return False
    item_sha = str(it_d.get('source_sha256') or '')
    if item_sha and kr_d.get('source_sha256') != item_sha:
        return False
    return True


def _stale_verdict_stub(reason='stale_or_unindexed'):
    return dict(
        verdict_version='',
        status='NOT_EVALUATED',
        validation_level='L0',
        min_clearance_m=None,
        max_collision_penetration_m=None,
        max_ground_penetration_m=None,
        max_joint_violation_rad=None,
        min_joint_margin_rad=None,
        contact_slide_proxy_mps=None,
        contact_coverage_ratio=None,
        root_step_max_m=None,
        violating_interval_count=0,
        check_intervals={},
        coverage={},
        stale_reason=reason,
    )


def _format_kinematics_row(row):
    if row is None:
        return None
    d = dict(row) if not isinstance(row, dict) else row
    try:
        segments = json.loads(d.get('segments_json') or '[]')
    except ValueError:
        segments = []
    return dict(
        digest_version=d.get('digest_version') or '',
        dominant_phase=d.get('dominant_phase') or '',
        start_support=d.get('start_support') or '',
        end_support=d.get('end_support') or '',
        start_speed_mps=d.get('start_speed_mps'),
        end_speed_mps=d.get('end_speed_mps'),
        mean_speed_mps=d.get('mean_speed_mps'),
        start_heading_deg=d.get('start_heading_deg'),
        end_heading_deg=d.get('end_heading_deg'),
        yaw_delta_deg=d.get('yaw_delta_deg'),
        pelvis_height_start_m=d.get('pelvis_height_start_m'),
        pelvis_height_end_m=d.get('pelvis_height_end_m'),
        pelvis_height_min_m=d.get('pelvis_height_min_m'),
        loopability_score=d.get('loopability_score'),
        max_skate_mps=d.get('max_skate_mps'),
        min_floor_m=d.get('min_floor_m'),
        issue_count=d.get('issue_count', 0),
        segment_count=len(segments) if isinstance(segments, list) else 0,
    )


def _format_verdict_row(row):
    if row is None:
        return None
    d = dict(row) if not isinstance(row, dict) else row
    try:
        coverage = json.loads(d.get('coverage_json') or '{}')
    except ValueError:
        coverage = {}
    try:
        violating = json.loads(d.get('violating_intervals_json') or '[]')
    except ValueError:
        violating = []
    try:
        check_intervals = json.loads(d.get('check_intervals_json') or '{}')
    except ValueError:
        check_intervals = {}
    return dict(
        verdict_version=d.get('verdict_version') or '',
        config_sha256=d.get('config_sha256') or '',
        robot_bundle_sha256=d.get('robot_bundle_sha256') or '',
        status=d.get('status') or 'NOT_EVALUATED',
        validation_level=d.get('validation_level') or 'L0',
        min_clearance_m=d.get('min_clearance_m'),
        max_collision_penetration_m=d.get('max_collision_penetration_m'),
        max_ground_penetration_m=d.get('max_ground_penetration_m'),
        max_joint_violation_rad=d.get('max_joint_violation_rad'),
        min_joint_margin_rad=d.get('min_joint_margin_rad'),
        contact_slide_proxy_mps=d.get('contact_slide_proxy_mps'),
        contact_coverage_ratio=d.get('contact_coverage_ratio'),
        root_step_max_m=d.get('root_step_max_m'),
        violating_interval_count=len(violating) if isinstance(violating, list) else 0,
        check_intervals=check_intervals if isinstance(check_intervals, dict) else {},
        coverage=coverage,
    )


def _parse_kin_filters(query):
    robot_pass_only = query.get('robot_pass_only', ['0'])[0] in ('1', 'true', 'yes')
    start_support = query.get('start_support', [''])[0].strip().casefold()
    end_support = query.get('end_support', [''])[0].strip().casefold()
    disable_index_rank = query.get('disable_index_rank', ['0'])[0] in ('1', 'true', 'yes')
    include_legacy = query.get('include_legacy', ['0'])[0] in ('1', 'true', 'yes')
    valid_sup = ('', 'double', 'left', 'right', 'airborne')
    if start_support not in valid_sup or end_support not in valid_sup:
        raise ValueError('无效的 support 筛选参数')
    raw_loop = query.get('min_loopability', [''])[0].strip()
    raw_skate = query.get('max_skate_mps', [''])[0].strip()
    try:
        min_loop = float(raw_loop) if raw_loop else None
        max_skate = float(raw_skate) if raw_skate else None
    except ValueError as exc:
        raise ValueError('无效的运动学数值筛选参数') from exc
    return dict(
        robot_pass_only=robot_pass_only,
        start_support=start_support,
        end_support=end_support,
        min_loopability=min_loop,
        max_skate_mps=max_skate,
        disable_index_rank=disable_index_rank,
        include_legacy=include_legacy,
    )


def _matches_kin_filters(filters, kin, rts, robot_filter):
    if filters['start_support']:
        if not kin or kin.get('start_support') != filters['start_support']:
            return False
    if filters['end_support']:
        if not kin or kin.get('end_support') != filters['end_support']:
            return False
    if filters['min_loopability'] is not None:
        lv = kin.get('loopability_score') if kin else None
        if lv is None or lv < filters['min_loopability']:
            return False
    if filters['max_skate_mps'] is not None:
        sv = kin.get('max_skate_mps') if kin else None
        if sv is None or sv > filters['max_skate_mps']:
            return False
    if filters['robot_pass_only']:
        relevant = [rt for rt in rts if (not robot_filter or rt['robot'] == robot_filter)]
        if not any((rt.get('verdict') or {}).get('status') == 'PASS' for rt in relevant):
            return False
    return True


NON_LOOPABLE_CATEGORIES = frozenset((
    'jump', 'kick', 'punch', 'throw', 'catch', 'fall', 'sit', 'stand_up', 'bow', 'transition', 'transitions',
))


def _index_rank_bonus(kin, rts, robot_filter, category=''):
    """Bounded ranking bonus in [-0.5, +1.25]:

    +0.75 * Q_robot + 0.35 * Q_loop (0 for non-loopable categories) + 0.15 * Q_skate;
    0.0 unindexed, -0.5 failed.
    """
    bonus = 0.0
    relevant = [rt for rt in rts if (not robot_filter or rt['robot'] == robot_filter)]
    if any((rt.get('verdict') or {}).get('status') == 'PASS' for rt in relevant):
        bonus += 0.75
    elif relevant and all((rt.get('verdict') or {}).get('status') in ('CONFLICT', 'UNCONVERGED') for rt in relevant):
        bonus -= 0.50
    if kin:
        cat_low = (category or '').strip().casefold()
        is_loopable = cat_low not in NON_LOOPABLE_CATEGORIES
        lv = kin.get('loopability_score')
        if is_loopable and isinstance(lv, (int, float)):
            bonus += 0.35 * max(0.0, min(1.0, float(lv)))
        sv = kin.get('max_skate_mps')
        if isinstance(sv, (int, float)):
            q_skate = max(0.0, min(1.0, 1.0 - float(sv) / 0.5))
            bonus += 0.15 * q_skate
    return round(max(-0.5, min(1.25, bonus)), 4)


def _format_collection(row, stats):
    try:
        tags = json.loads(row.get('tags_json') or '[]')
        if not isinstance(tags, list):
            tags = []
    except ValueError:
        tags = []
    robots = sorted(stats.get('robots', set()))
    policy = resolve_policy_for_row(row)
    return dict(
        id=row['id'],
        name=row['name'],
        description=row['description'],
        source_dataset=row['source_dataset'],
        license=row['license'],
        rights_policy=policy,
        tags=tags,
        sort_order=row['sort_order'],
        published=bool(row['published']),
        created=row['created'],
        updated=row['updated'],
        item_count=stats.get('item_count', 0),
        retarget_count=stats.get('retarget_count', 0),
        available_robots=[_robot_info(r) for r in robots],
    )


def list_collections(store, user, query=None):
    query = query or {}
    is_admin = user.get('role') == 'admin'
    include_unpublished = is_admin and query.get('include_unpublished', ['0'])[0] in ('1', 'true')
    intended_use = rp.normalize_intended_use(query.get('intended_use', [''])[0])
    include_legacy = query.get('include_legacy', ['0'])[0] in ('1', 'true', 'yes')
    with closing(store.reviews()) as db:
        setup(db)
        db.row_factory = sqlite3.Row
        where = '' if include_unpublished else 'WHERE published=1'
        rows = db.execute(
            f'SELECT * FROM public_collections {where} ORDER BY sort_order ASC, created DESC, id ASC LIMIT 200'
        ).fetchall()
        stats = {}
        for cid, count in db.execute(
            'SELECT collection_id, COUNT(*) FROM public_collection_items GROUP BY collection_id'
        ).fetchall():
            stats.setdefault(cid, {'item_count': 0, 'retarget_count': 0, 'robots': set()})['item_count'] = count
        rt_sql = (
            'SELECT collection_id, robot, COUNT(*) FROM public_collection_retargets GROUP BY collection_id, robot'
            if include_legacy else
            "SELECT collection_id, robot, COUNT(*) FROM public_collection_retargets WHERE provenance_tier != 'legacy_quarantined' GROUP BY collection_id, robot"
        )
        for cid, robot, count in db.execute(rt_sql).fetchall():
            entry = stats.setdefault(cid, {'item_count': 0, 'retarget_count': 0, 'robots': set()})
            entry['retarget_count'] += count
            entry['robots'].add(robot)
    collections = []
    excluded = []
    for r in rows:
        fmt = _format_collection(dict(r), stats.get(r['id'], {}))
        if intended_use:
            ok, reason = rp.allows_intended_use(fmt['rights_policy'], intended_use)
            if not ok:
                excluded.append({'id': fmt['id'], 'license_id': fmt['rights_policy']['license_id'], 'reason': reason})
                continue
        collections.append(fmt)
    return {
        'collections': collections,
        'intended_use': intended_use or None,
        'excluded_count': len(excluded),
        'excluded_collections': excluded,
    }


def get_collection(store, user, query):
    cid = query.get('id', [''])[0]
    q = query.get('q', [''])[0].strip().casefold()
    category = query.get('category', [''])[0].strip()
    robot_filter = query.get('robot', [''])[0].strip()
    intended_use = rp.normalize_intended_use(query.get('intended_use', [''])[0])
    kin_filters = _parse_kin_filters(query)
    if len(q) > 200 or len(category) > 100:
        raise ValueError('搜索参数过长')
    if robot_filter:
        _validate_id(robot_filter, ROBOT_RE, '机器人型号')
    try:
        offset = int(query.get('offset', ['0'])[0])
        limit = int(query.get('limit', [str(DEFAULT_PAGE_SIZE)])[0])
    except ValueError as exc:
        raise ValueError('无效分页参数') from exc
    if offset < 0 or not 1 <= limit <= MAX_PAGE_SIZE:
        raise ValueError('无效分页范围')

    with closing(store.reviews()) as db:
        setup(db)
        col = _require_visible_collection(db, cid, user)
        if intended_use:
            _require_intended_use(col, intended_use)
        db.row_factory = sqlite3.Row
        all_items = db.execute(
            'SELECT * FROM public_collection_items WHERE collection_id=? ORDER BY sort_order ASC, item_id ASC',
            (cid,),
        ).fetchall()
        all_retargets = db.execute(
            'SELECT * FROM public_collection_retargets WHERE collection_id=? ORDER BY robot ASC',
            (cid,),
        ).fetchall()
        kin_rows = db.execute(
            'SELECT * FROM public_item_kinematics WHERE collection_id=?',
            (cid,),
        ).fetchall()
        verdict_rows = db.execute(
            'SELECT * FROM public_retarget_verdicts WHERE collection_id=?',
            (cid,),
        ).fetchall()
        fb_rows = db.execute(
            'SELECT item_id, status, COUNT(*) AS cnt FROM public_collection_feedback '
            'WHERE collection_id=? GROUP BY item_id, status',
            (cid,),
        ).fetchall()

    exp_v_ver, exp_v_cfg = _fresh_verdict_versions()
    exp_d_ver = _fresh_digest_version()
    raw_kin_by_item = {kr['item_id']: dict(kr) for kr in kin_rows}
    raw_verdict_by_key = {(vr['item_id'], vr['robot']): dict(vr) for vr in verdict_rows}
    kin_by_item = {
        r['item_id']: _format_kinematics_row(raw_kin_by_item[r['item_id']])
        for r in all_items
        if _is_kin_fresh(raw_kin_by_item.get(r['item_id']), r, exp_d_ver)
    }

    feedback_by_item = {}
    for fb in fb_rows:
        entry = feedback_by_item.setdefault(fb['item_id'], {'total': 0, 'pending': 0, 'resolved': 0})
        entry['total'] += fb['cnt']
        if fb['status'] in ('pending', 'training', 'inferring'):
            entry['pending'] += fb['cnt']
        elif fb['status'] == 'resolved':
            entry['resolved'] += fb['cnt']

    retargets_by_item = {}
    all_robots = set()
    include_legacy = kin_filters['include_legacy']
    for rt in all_retargets:
        if not include_legacy and (rt['provenance_tier'] or 'eido_live') == 'legacy_quarantined':
            continue
        all_robots.add(rt['robot'])
        info = _robot_info(rt['robot'])
        raw_vr = raw_verdict_by_key.get((rt['item_id'], rt['robot']))
        if raw_vr is not None and _is_verdict_fresh(raw_vr, rt, exp_v_ver, exp_v_cfg):
            vd = _format_verdict_row(raw_vr)
        elif raw_vr is not None:
            vd = _stale_verdict_stub('stale_verdict_hash_or_version')
        else:
            vd = None
        retargets_by_item.setdefault(rt['item_id'], []).append(dict(
            robot=rt['robot'],
            label=info['label'],
            dof=info['dof'],
            job_id=rt['job_id'] or None,
            frames=rt['frames'],
            fps=rt['fps'],
            verified=bool(rt['verified']),
            note=rt['note'],
            result_bytes=rt['result_bytes'],
            has_result=bool(rt['job_id'] or rt['result_relpath']),
            provenance=format_provenance(rt),
            verdict=vd,
        ))

    categories = sorted({r['category'] for r in all_items if r['category']})
    parsed_q = _parse_semantic_query(q, store_root=store.root, user=user) if q else None
    use_index_rank = not kin_filters['disable_index_rank']
    rank_actually_applied = bool(parsed_q is not None and use_index_rank)
    filtered = []
    for row in all_items:
        item_retargets = retargets_by_item.get(row['item_id'], [])
        kin = kin_by_item.get(row['item_id'])
        if category and row['category'] != category:
            continue
        if robot_filter and not any(rt['robot'] == robot_filter for rt in item_retargets):
            continue
        if not _matches_kin_filters(kin_filters, kin, item_retargets, robot_filter):
            continue
        if parsed_q is not None:
            score, tags = _match_and_score_item(parsed_q, row, col['source_dataset'], len(item_retargets))
            if score is None:
                continue
            if use_index_rank:
                score += _index_rank_bonus(kin, item_retargets, robot_filter, row['category'])
            filtered.append((score, row, item_retargets, tags, kin))
        else:
            filtered.append((0.0, row, item_retargets, [], kin))

    if parsed_q is not None:
        filtered.sort(key=lambda x: (-x[0], x[1]['sort_order'], x[1]['item_id']))

    total = len(filtered)
    page_rows = filtered[offset:offset + limit]
    next_offset = offset + len(page_rows) if offset + len(page_rows) < total else None

    items = []
    for score, row, item_retargets, tags, kin in page_rows:
        try:
            meta = json.loads(row['metadata_json'] or '{}')
            if not isinstance(meta, dict):
                meta = {}
        except ValueError:
            meta = {}
        fb_stat = feedback_by_item.get(row['item_id'])
        items.append(dict(
            collection_id=cid,
            item_id=row['item_id'],
            motion_id=row['motion_id'] or None,
            title=row['title'],
            category=row['category'],
            category_zh=CATEGORY_LABELS.get(row['category'], ''),
            duration_s=row['duration_s'],
            fps=row['fps'],
            frames=row['frames'],
            has_source=bool(row['motion_id'] or row['source_relpath']),
            source_bytes=row['source_bytes'],
            metadata=meta,
            kinematics=kin,
            retargets=item_retargets,
            semantic_tags=tags,
            feedback_count=fb_stat['total'] if fb_stat else 0,
            feedback_pending=fb_stat['pending'] if fb_stat else 0,
            feedback_resolved=fb_stat['resolved'] if fb_stat else 0,
            created=row['created'],
            updated=row['updated'],
        ))

    stats = {
        'item_count': len(all_items),
        'retarget_count': len(all_retargets),
        'robots': all_robots,
    }
    return dict(
        collection=_format_collection(col, stats),
        items=items,
        total=total,
        offset=offset,
        next_offset=next_offset,
        categories=categories,
        category_labels={c: CATEGORY_LABELS.get(c, c) for c in categories},
        available_robots=[_robot_info(r) for r in sorted(all_robots)],
        search_backend=parsed_q.get('backend', 'none') if parsed_q else 'none',
        intended_use=intended_use or None,
        index_rank_applied=rank_actually_applied,
    )


def _get_item_row(store, cid, item_id, user, *, intended_use=''):
    _validate_id(item_id, ITEM_ID_RE, '动作条目编号')
    with closing(store.reviews()) as db:
        setup(db)
        col = _require_visible_collection(db, cid, user)
        if intended_use:
            _require_intended_use(col, intended_use)
        db.row_factory = sqlite3.Row
        row = db.execute(
            'SELECT * FROM public_collection_items WHERE collection_id=? AND item_id=?',
            (cid, item_id),
        ).fetchone()
    if row is None:
        raise PublicCollectionMissing('公共集合中不存在该动作')
    return col, dict(row)


def _get_retarget_row(store, cid, item_id, robot, user, *, intended_use=''):
    _validate_id(item_id, ITEM_ID_RE, '动作条目编号')
    _validate_id(robot, ROBOT_RE, '机器人型号')
    with closing(store.reviews()) as db:
        setup(db)
        col = _require_visible_collection(db, cid, user)
        if intended_use:
            _require_intended_use(col, intended_use)
        db.row_factory = sqlite3.Row
        row = db.execute(
            'SELECT * FROM public_collection_retargets WHERE collection_id=? AND item_id=? AND robot=?',
            (cid, item_id, robot),
        ).fetchone()
    if row is None:
        raise PublicCollectionMissing('该动作暂无对应机器人的预存重定向结果')
    return col, dict(row)


def _build_npz_preview_bin(npz_path, motion_id, assets_dir):
    """Build MFPRV001 binary preview from a standalone source NPZ and cache next to it."""
    import numpy as np
    from review_preview import VERSION, encode_binary, world_coordinates

    stat_info = npz_path.stat()
    cache_path = npz_path.with_suffix(npz_path.suffix + '.preview.bin')
    if cache_path.is_file():
        try:
            if cache_path.stat().st_mtime >= stat_info.st_mtime and cache_path.stat().st_size > 16:
                raw = cache_path.read_bytes()
                if raw.startswith(b'MFPRV001'):
                    return raw
        except OSError:
            pass

    with np.load(npz_path, allow_pickle=False) as archive:
        data = {k: archive[k] for k in archive.files}
    if 'native_keypoints3d' in data:
        joints = np.asarray(data['native_keypoints3d'], dtype=np.float32)
    elif 'keypoints3d' in data:
        joints = np.asarray(data['keypoints3d'], dtype=np.float32)
    elif 'joints' in data:
        joints = np.asarray(data['joints'], dtype=np.float32)
    else:
        raise ValueError('源 NPZ 缺少关键点数据 (native_keypoints3d)')

    frames = len(joints)
    if 'native_transl' in data:
        translation = np.asarray(data['native_transl'], dtype=np.float32)
    elif 'transl' in data:
        translation = np.asarray(data['transl'], dtype=np.float32)
    else:
        translation = np.zeros((frames, 3), dtype=np.float32)

    fps = float(np.asarray(data.get('fps', 30.0)).reshape(-1)[0])
    if joints.ndim != 3 or not 1 <= frames <= 3600 or not 1 <= fps <= 240:
        raise ValueError('不支持的动作格式')

    if 'rest_joints' in data and 'parents' in data:
        from g2h.human_rig import definition, motion_rig
        template, parents = motion_rig(data)
        _, _, names = definition()
    elif (Path(assets_dir) / 'kintree.bin').is_file():
        parents = np.fromfile(Path(assets_dir) / 'kintree.bin', dtype=np.int32)
        template = np.fromfile(Path(assets_dir) / 'j_template.bin', dtype=np.float32).reshape(-1, 3)
        names = json.loads((Path(assets_dir) / 'joint_names.json').read_text())
    else:
        from g2h.human_rig import definition
        template, parents, names = definition()

    if joints.shape[1:] != (len(parents), 3):
        # Support both full 52-joint SMPL-H and 22-joint body-only SMPL datasets.
        from g2h.human_rig import definition
        c_template, c_parents, c_names = definition()
        if joints.shape[1:] == (len(c_parents), 3):
            template, parents, names = c_template, c_parents, c_names
        elif joints.shape[1:] == (22, 3):
            template, parents, names = c_template[:22], c_parents[:22], c_names[:22]
        else:
            raise ValueError(f'动作关节数 {joints.shape[1]} 与骨架配置不匹配')

    world, implementation = world_coordinates(joints, translation, template[0])
    meta = dict(
        motion_id=motion_id,
        fps=fps,
        frames=len(world),
        joint_count=len(parents),
        parents=parents.tolist(),
        names=list(names),
        quality={},
        coordinates='Y up, metres; original world trajectory',
        duration_s=len(world) / fps,
        preview_version=VERSION,
        preview_backend=implementation,
    )
    wire = encode_binary(meta, world)
    try:
        tmp = cache_path.with_suffix('.tmp')
        tmp.write_bytes(wire)
        os.replace(tmp, cache_path)
    except OSError:
        pass
    return wire


def preview_source(store, user, query):
    cid = query.get('collection_id', [''])[0]
    item_id = query.get('item_id', [''])[0]
    intended_use = rp.normalize_intended_use(query.get('intended_use', [''])[0])
    _, item = _get_item_row(store, cid, item_id, user, intended_use=intended_use)
    if item['motion_id']:
        return store.preview_binary(item['motion_id'])
    if not item['source_relpath']:
        raise ValueError('该条目未附带人体源动作文件')
    npz_path = _safe_relpath(store.root, item['source_relpath'])
    if not npz_path.is_file():
        raise ValueError('源动作文件不存在')
    return _build_npz_preview_bin(npz_path, f'{cid}:{item_id}', store.assets)


def _standalone_mesh_preview(store_root, result_path, robot):
    from retarget_cache import digest
    from retarget_robots import robot_spec
    from review_retarget import MeshPreviewUnavailable, _read_mesh_preview

    spec = robot_spec(robot)
    model = PROJECT / 'web/review/robot' / (spec['asset'] + '.json')
    try:
        manifest = json.loads(model.read_text())
        version, geoms = manifest['version'], manifest['geoms']
        if not isinstance(version, str) or not re.fullmatch('[A-Za-z0-9_-]+', version) or not isinstance(geoms, list) or not geoms:
            raise ValueError('无效预览模型')
    except FileNotFoundError as exc:
        raise MeshPreviewUnavailable(f"{spec['label']} 的预览资源缺失，请联系管理员恢复。") from exc
    except (ValueError, KeyError, TypeError, RecursionError) as exc:
        raise MeshPreviewUnavailable(f"{spec['label']} 的预览资源损坏，请联系管理员恢复。") from exc

    output = result_path.parent / (f"{result_path.stem}-mesh-{version[:12]}-{digest(result_path)[:16]}.json")
    data = _read_mesh_preview(output, version, len(geoms))
    if data is None:
        lock_file = storage_root(store_root) / 'mesh-export.lock'
        with open(lock_file, 'a') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise ValueError('实体预览正在准备，请稍后再试')
            data = _read_mesh_preview(output, version, len(geoms))
            if data is None:
                env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='')
                try:
                    subprocess.run(
                        [str(PROJECT / '.retarget-venv/bin/python'), str(PROJECT / 'scripts/retarget_mesh.py'),
                         '--result', str(result_path), '--output', str(output)],
                        env=env, timeout=30, check=True, capture_output=True,
                    )
                except FileNotFoundError as exc:
                    raise MeshPreviewUnavailable('机器人预览转换服务不可用，请联系管理员恢复。') from exc
                except subprocess.TimeoutExpired:
                    raise ValueError('实体预览准备超时，请稍后再试')
                except subprocess.CalledProcessError:
                    raise ValueError('实体预览转换失败，请管理员检查机器人模型文件与关节顺序')
                data = _read_mesh_preview(output, version, len(geoms))
                if data is None:
                    raise MeshPreviewUnavailable('生成的机器人预览无法读取，请联系管理员检查预览转换服务。')
    metadata = data.get('metadata')
    if not isinstance(metadata, dict):
        metadata = data['metadata'] = {}
    metadata.setdefault('robot', robot)
    return data


def preview_retarget(store, retarget, user, query):
    cid = query.get('collection_id', [''])[0]
    item_id = query.get('item_id', [''])[0]
    robot = query.get('robot', [''])[0]
    intended_use = rp.normalize_intended_use(query.get('intended_use', [''])[0])
    _, rt = _get_retarget_row(store, cid, item_id, robot, user, intended_use=intended_use)
    if rt['job_id']:
        return retarget.mesh_preview(rt['job_id'], _ADMIN_PROXY)
    if not rt['result_relpath']:
        raise ValueError('重定向结果文件不存在')
    result_path = _safe_relpath(store.root, rt['result_relpath'])
    if not result_path.is_file():
        raise ValueError('重定向结果文件不存在')
    return _standalone_mesh_preview(store.root, result_path, robot)


def _read_source_bytes(store, item, user):
    if item['motion_id']:
        from gadget_library import source_npz
        return source_npz(store, item['motion_id'], user)
    if not item['source_relpath']:
        raise ValueError('该条目未附带人体源动作文件')
    path = _safe_relpath(store.root, item['source_relpath'])
    if not path.is_file():
        raise ValueError('源动作文件不存在')
    return path.read_bytes()


def _read_retarget_bytes(store, retarget, rt):
    if rt['job_id']:
        path = retarget.result(rt['job_id'], _ADMIN_PROXY, 'result.npz')
        return path.read_bytes()
    if not rt['result_relpath']:
        raise ValueError('重定向结果文件不存在')
    path = _safe_relpath(store.root, rt['result_relpath'])
    if not path.is_file():
        raise ValueError('重定向结果文件不存在')
    return path.read_bytes()


def download_single(store, retarget, user, query):
    cid = query.get('collection_id', [''])[0]
    item_id = query.get('item_id', [''])[0]
    kind = query.get('kind', ['source'])[0]
    intended_use = rp.normalize_intended_use(query.get('intended_use', [''])[0])
    if kind not in ('source', 'retarget'):
        raise ValueError('无效的下载类型')
    if kind == 'source':
        _, item = _get_item_row(store, cid, item_id, user, intended_use=intended_use)
        raw = _read_source_bytes(store, item, user)
        filename = f'{cid}-{item_id}-source.npz'
        return raw, filename
    robot = query.get('robot', [''])[0]
    _, rt = _get_retarget_row(store, cid, item_id, robot, user, intended_use=intended_use)
    raw = _read_retarget_bytes(store, retarget, rt)
    filename = f'{cid}-{item_id}-{robot}.npz'
    return raw, filename


def batch_download(store, retarget, user, query):
    """Build a bounded ZIP archive of selected items (or a collection slice) with source and/or robot retargets."""
    cid = query.get('collection_id', [''])[0]
    raw_items = query.get('items', [''])[0].strip()
    include_source = query.get('include_source', ['1'])[0] in ('1', 'true', 'yes')
    raw_robots = query.get('robots', ['all'])[0].strip()
    intended_use = rp.normalize_intended_use(query.get('intended_use', [''])[0])
    try:
        offset = int(query.get('offset', ['0'])[0])
        limit = int(query.get('limit', [str(MAX_BATCH_ITEMS)])[0])
    except ValueError as exc:
        raise ValueError('无效批次分页参数') from exc
    if offset < 0 or not 1 <= limit <= MAX_BATCH_ITEMS:
        raise ValueError(f'单次批量下载最多 {MAX_BATCH_ITEMS} 个动作')

    requested_robots = None  # None means all available robots
    if raw_robots in ('', 'none'):
        requested_robots = set()
    elif raw_robots != 'all':
        parts = [p.strip() for p in raw_robots.split(',') if p.strip()]
        for p in parts:
            _validate_id(p, ROBOT_RE, '机器人型号')
        requested_robots = set(parts)

    if not include_source and requested_robots == set():
        raise ValueError('请至少选择人体源动作或一个机器人重定向模型')

    with closing(store.reviews()) as db:
        setup(db)
        col = _require_visible_collection(db, cid, user)
        if intended_use:
            _require_intended_use(col, intended_use)
        db.row_factory = sqlite3.Row
        if raw_items:
            ids = []
            seen = set()
            for part in raw_items.split(','):
                part = part.strip()
                if not part:
                    continue
                _validate_id(part, ITEM_ID_RE, '动作条目编号')
                if part not in seen:
                    seen.add(part)
                    ids.append(part)
            if not ids or len(ids) > MAX_BATCH_ITEMS:
                raise ValueError(f'单次批量下载须选择 1–{MAX_BATCH_ITEMS} 个动作')
            placeholders = ','.join('?' for _ in ids)
            rows_map = {
                r['item_id']: dict(r)
                for r in db.execute(
                    f'SELECT * FROM public_collection_items WHERE collection_id=? AND item_id IN ({placeholders})',
                    (cid, *ids),
                ).fetchall()
            }
            selected_items = [rows_map[i] for i in ids if i in rows_map]
            missing_ids = [i for i in ids if i not in rows_map]
        else:
            selected_items = [
                dict(r)
                for r in db.execute(
                    'SELECT * FROM public_collection_items WHERE collection_id=? '
                    'ORDER BY sort_order ASC, item_id ASC LIMIT ? OFFSET ?',
                    (cid, limit, offset),
                ).fetchall()
            ]
            missing_ids = []
        if not selected_items:
            raise ValueError('没有可下载的动作条目')
        item_ids = [r['item_id'] for r in selected_items]
        placeholders = ','.join('?' for _ in item_ids)
        retarget_rows = db.execute(
            f'SELECT * FROM public_collection_retargets WHERE collection_id=? AND item_id IN ({placeholders}) ORDER BY robot ASC',
            (cid, *item_ids),
        ).fetchall()

    retargets_by_item = {}
    for rt in retarget_rows:
        retargets_by_item.setdefault(rt['item_id'], []).append(dict(rt))

    output = io.BytesIO()
    entries = []
    total_bytes = 0
    truncated = False

    with zipfile.ZipFile(output, 'w', compression=zipfile.ZIP_STORED) as archive:
        for mid in missing_ids:
            entries.append({'item_id': mid, 'status': 'missing', 'reason': '集合中不存在该条目'})

        for item in selected_items:
            iid = item['item_id']
            entry = {
                'item_id': iid,
                'motion_id': item['motion_id'] or None,
                'title': item['title'],
                'category': item['category'],
                'duration_s': item['duration_s'],
                'fps': item['fps'],
                'frames': item['frames'],
                'source': None,
                'retargets': {},
            }
            if include_source:
                try:
                    raw = _read_source_bytes(store, item, user)
                    if total_bytes + len(raw) > MAX_BATCH_BYTES:
                        truncated = True
                        entry['source'] = {'status': 'skipped', 'reason': '达到单次批量下载 256 MiB 上限'}
                    else:
                        arcname = f'source/{iid}.npz'
                        archive.writestr(arcname, raw)
                        total_bytes += len(raw)
                        entry['source'] = {
                            'status': 'included',
                            'file': arcname,
                            'bytes': len(raw),
                            'sha256': hashlib.sha256(raw).hexdigest(),
                        }
                except (Forbidden, *SOURCE_READ_ERRORS) as exc:
                    entry['source'] = {'status': 'unavailable', 'reason': str(exc)}

            for rt in retargets_by_item.get(iid, []):
                robot = rt['robot']
                if requested_robots is not None and robot not in requested_robots:
                    continue
                try:
                    raw = _read_retarget_bytes(store, retarget, rt)
                    if total_bytes + len(raw) > MAX_BATCH_BYTES:
                        truncated = True
                        entry['retargets'][robot] = {'status': 'skipped', 'reason': '达到单次批量下载 256 MiB 上限'}
                    else:
                        arcname = f'retarget/{robot}/{iid}.npz'
                        archive.writestr(arcname, raw)
                        total_bytes += len(raw)
                        entry['retargets'][robot] = {
                            'status': 'included',
                            'file': arcname,
                            'bytes': len(raw),
                            'sha256': hashlib.sha256(raw).hexdigest(),
                            'verified': bool(rt['verified']),
                            'provenance': format_provenance(rt),
                        }
                except (Forbidden, *SOURCE_READ_ERRORS) as exc:
                    entry['retargets'][robot] = {'status': 'unavailable', 'reason': str(exc)}

            entries.append(entry)

        policy = resolve_policy_for_row(col)
        manifest = dict(
            schema_version=2,
            collection_id=cid,
            name=col['name'],
            source_dataset=col['source_dataset'],
            license=col['license'],
            rights_policy=policy,
            intended_use=intended_use or None,
            created=time.time(),
            include_source=include_source,
            robots='all' if requested_robots is None else sorted(requested_robots),
            total_bytes=total_bytes,
            truncated=truncated,
            entries=entries,
        )
        archive.writestr('manifest.json', json.dumps(manifest, ensure_ascii=False, indent=2))
        archive.writestr(
            'README.txt',
            f"Kinora 公共集合批量下载包：{col['name']} ({cid})\n"
            f"数据集来源：{col['source_dataset'] or '未指定'}\n"
            f"许可证：{col['license'] or '请参见数据集说明'}\n"
            "目录结构：\n"
            "  - source/<item_id>.npz          人体源动作\n"
            "  - retarget/<robot>/<item_id>.npz 对应机器人模型的重定向动作\n"
            "  - manifest.json                  完整元数据与 SHA-256 校验清单\n",
        )

    filename = f'kinora-public-{cid}.zip'
    return output.getvalue(), filename


# ---------------- Bilingual Semantic & Fuzzy Search ----------------

CATEGORY_LABELS = {
    'walking': '行走 / 步行',
    'running': '跑步 / 奔跑',
    'dancing': '舞蹈 / 跳舞',
    'squatting': '下蹲 / 深蹲',
    'stair_climbing': '上下楼梯',
    'sitting_interaction': '坐姿交互',
    'object_manipulation': '物体操作 / 搬运',
    'conversational_gesture': '对话手势 / 表达',
    'scene_interaction': '室内场景交互',
    'obstacle_avoidance': '避障 / 越障',
    'ground_get_up': '倒地起身',
    'standing_to_ground': '站立倒地 / 躺卧',
    'floor_movements': '地面动作',
    'crawling': '爬行 / 匍匐',
}

_SEMANTIC_RULES = (
    # (zh/en triggers, category_matches, required_any_keywords, excluded_keywords, canonical_tag)
    (('走楼梯', '上楼梯', '下楼梯', '爬楼梯', '上下楼梯', '楼梯', '台阶', 'stair', 'stairs', 'staircase'),
     ('stair_climbing',), ('stair', 'stairs', 'staircase', 'step up', 'step down', '楼梯', '台阶'),
     (), 'action:stair_climbing'),
    (('向前走', '往前走', '直走', '前走', '向前行', 'walking forward', 'walk forward', 'straight forward'),
     ('walking',), ('forward', 'forwards', 'straight', 'ahead', '向前'),
     ('backward', 'backwards', 'reverse', 'sideways', 'lateral', 'sidestep', 'back step'), 'direction:walk_forward'),
    (('向后走', '往后走', '倒走', '后退走', '倒退', '后退', 'walking backward', 'walk backward', 'backwards'),
     ('walking',), ('backward', 'backwards', 'reverse', 'retro', 'back step', 'walk back', '后退', '倒退'),
     (), 'direction:walk_backward'),
    (('侧走', '横向走', '横移', '侧步', '横步', 'sideways', 'sidestep', 'sidesteps', 'lateral walk'),
     ('walking',), ('sideways', 'lateral', 'sidestep', 'side step', '侧步', '横移'),
     (), 'direction:walk_sideways'),
    (('向左转', '左转', '向左', 'turn left', 'turning left', 'to the left'),
     (), ('left', '向左', '左转'), (), 'direction:turn_left'),
    (('向右转', '右转', '向右', 'turn right', 'turning right', 'to the right'),
     (), ('right', '向右', '右转'), (), 'direction:turn_right'),
    (('转身', '原地转身', '转向', '转圈', '旋转', '绕圈', 'turn', 'turning', 'pivot', 'circle', 'clockwise'),
     (), ('turn', 'turning', 'pivot', 'rotate', 'spin', 'circle', 'clockwise', '转身', '旋转'), (), 'direction:turn'),
    (('走路', '行走', '步行', '散步', '迈步', '踱步', 'walk', 'walking', 'walks'),
     ('walking',), ('walk', 'walking', 'stroll', 'march', 'gait', 'step', 'pace', '行走', '走路'), (), 'action:walking'),
    (('跑步', '奔跑', '慢跑', '冲刺', '快跑', '小跑', 'run', 'running', 'jog', 'jogging', 'sprint'),
     ('running',), ('run', 'running', 'jog', 'jogging', 'sprint', '跑步', '慢跑'), (), 'action:running'),
    (('跳舞', '舞蹈', '萨尔萨', '华尔兹', '芭蕾', '摇摆舞', 'dance', 'dancing', 'salsa', 'waltz', 'ballet'),
     ('dancing',), ('dance', 'dancing', 'ballet', 'waltz', 'salsa', 'swing', '舞蹈', '跳舞'), (), 'action:dancing'),
    (('跳远', '立定跳远', 'long jump'),
     (), ('long jump', 'longjump', '跳远'), (), 'action:long_jump'),
    (('跳高', '原地纵跳', 'high jump'),
     (), ('high jump', 'highjump', '跳高'), (), 'action:high_jump'),
    (('跳跃', '起跳', '纵跳', '蹦跳', '跳过', 'jump', 'jumping', 'jumps', 'leap', 'hop', 'skip'),
     (), ('jump', 'jumping', 'leap', 'hop', 'skip', '跳跃', '起跳'), (), 'action:jumping'),
    (('下蹲', '深蹲', '蹲下', '半蹲', '蹲起', '跪下', 'squat', 'squatting', 'crouch', 'kneel'),
     ('squatting',), ('squat', 'squatting', 'crouch', 'kneel', '下蹲', '蹲'), (), 'action:squatting'),
    (('倒地起身', '爬起', '起身', '站起来', '站起', '起立', 'get up', 'stand up', 'standing up'),
     ('ground_get_up',), ('get up', 'getting up', 'stand up', 'standing up', 'arise', 'fallandgetup', '起身', '站起'), (), 'action:ground_get_up'),
    (('跌倒', '摔倒', '倒地', '躺下', '躺卧', '地面动作', '翻滚', 'fall', 'falling', 'lie down', 'floor'),
     ('standing_to_ground', 'floor_movements'), ('fall', 'falling', 'lie', 'lying', 'floor', 'roll', 'trip', 'stumble', '跌倒', '躺'), (), 'action:floor_movements'),
    (('坐下', '就座', '坐姿', '坐在', 'sit', 'sitting', 'seated'),
     ('sitting_interaction',), ('sit', 'sitting', 'seated', 'chair', 'seat', 'bench', 'stool', '坐'), (), 'action:sitting'),
    (('爬行', '匍匐', '手脚并用', 'crawl', 'crawling'),
     ('crawling',), ('crawl', 'crawling', '爬行', '匍匐'), (), 'action:crawling'),
    (('越障', '跨障碍', '避障', '躲避', '闪避', '障碍', 'obstacle', 'hurdle', 'dodge', 'evade'),
     ('obstacle_avoidance',), ('obstacle', 'hurdle', 'step over', 'avoid', 'dodge', 'evade', '避障', '闪避'), (), 'action:obstacle_avoidance'),
    (('搬物体', '搬运', '抓取', '物体交互', '物体操作', '拿物体', '搬箱子', '搬椅子', '抬起', '举起物体', 'carry', 'carrying', 'lift', 'lifting', 'manipulate'),
     ('object_manipulation',), ('carry', 'carrying', 'lift', 'lifting', 'pick', 'push', 'pull', 'box', 'object', 'chair', 'table', 'crate', 'manipulat', 'reposition', '搬', '拿'), (), 'action:object_manipulation'),
    (('室内场景', '场景交互', '房间', '室内', 'indoor', 'room', 'furnished', 'scene interaction'),
     ('scene_interaction',), ('indoor', 'room', 'furnished', 'scene', '室内', '房间'), (), 'scene:indoor'),
    (('鞠躬', '行礼', '弯腰致意', '作揖', 'bow', 'bows', 'bowing'),
     (), ('bow', 'bows', 'bowing', '鞠躬', '行礼'), (), 'gesture:bow'),
    (('挥手', '招手', '告别', '再见', '摆手', 'wave', 'waves', 'waving', 'goodbye'),
     (), ('wave', 'waves', 'waving', 'goodbye', '挥手', '招手'), (), 'gesture:wave'),
    (('举手', '双手举起', '抬手', '高举双手', 'raise hands', 'raises both hands', 'hands up'),
     (), ('raise', 'raises', 'raising', 'hands up', 'both hands', 'arm up', '举手', '抬手'), (), 'gesture:raise_hands'),
    (('指路', '指引', '指向', '引导', '指点', 'guide', 'guides', 'pointing'),
     (), ('guide', 'guides', 'guiding', 'point', 'pointing', '指引', '指向'), (), 'gesture:guide'),
    (('点头', '摇头', '鼓掌', '拍手', '敲门', '敲击', 'nod', 'clap', 'knock', 'knocking'),
     (), ('nod', 'nodding', 'shake head', 'clap', 'clapping', 'knock', 'knocking', '点头', '鼓掌', '敲'), (), 'gesture:expressive'),
    (('擦拭', '擦椅子', '擦桌子', '清洁', '打扫', 'wipe', 'wipes', 'wiping', 'clean'),
     (), ('wipe', 'wipes', 'wiping', 'clean', 'sweep', 'mop', '擦'), (), 'action:wipe'),
    (('瞄准', '射击', '举枪', 'aim', 'aiming', 'shoot'),
     (), ('aim', 'aims', 'aiming', 'shoot', '瞄准'), (), 'action:aiming'),
    (('热身', '拉伸', '伸展', '活动身体', 'warmup', 'warm up', 'stretch', 'stretching'),
     (), ('warmup', 'warm up', 'stretch', 'stretching', '热身', '拉伸'), (), 'action:warmup'),
    (('对话', '手势', '说话', '演讲', '肢体表达', '交谈', 'gesture', 'talk', 'speech', 'conversation'),
     ('conversational_gesture',), ('gesture', 'talk', 'speak', 'speech', 'conversation', '对话', '手势', '表达'), (), 'action:gesture'),
    (('武术', '格斗', '出拳', '踢腿', '拳击', '剑道', '太极', 'martial', 'fight', 'punch', 'boxing', 'kick'),
     (), ('martial', 'fight', 'punch', 'kick', 'boxing', 'karate', 'taichi', 'kirikaeshi', '拳', '踢'), (), 'action:martial_arts'),
    (('推', '拉', '扔', '投掷', '接住', 'push', 'pull', 'throw', 'catch'),
     (), ('push', 'pull', 'throw', 'toss', 'catch', '推', '拉', '扔'), (), 'action:push_pull_throw'),
    # Objects
    (('木椅', '白椅', '椅子', '座椅', '凳子', 'chair', 'woodchair', 'whitechair', 'stool'),
     (), ('chair', 'woodchair', 'whitechair', 'stool', 'seat', 'bench', '椅'), (), 'object:chair'),
    (('塑料箱', '箱子', '纸箱', '盒子', '行李箱', 'box', 'plasticbox', 'crate', 'suitcase'),
     (), ('box', 'plasticbox', 'crate', 'carton', 'suitcase', '箱', '盒'), (), 'object:box'),
    (('桌子', '书桌', '茶几', 'table', 'desk'),
     (), ('table', 'desk', '桌'), (), 'object:table'),
    (('衣架', '衣服', 'clothes', 'clothesstand'),
     (), ('clothes', 'clothesstand', 'hanger', '衣'), (), 'object:clothes'),
    # Styles, Emotions & Modifiers
    (('原地', '站立原地', 'in place', 'in-place', 'inplace'),
     (), ('in place', 'in-place', 'inplace', '站立', '原地'), (), 'style:in_place'),
    (('礼貌', '恭敬', '客气', 'polite', 'politely'),
     (), ('polite', 'politely', 'respectful', '礼貌'), (), 'style:polite'),
    (('害羞', '胆怯', '犹豫', '怯懦', '拘谨', 'timid', 'hesitant', 'shy'),
     (), ('timid', 'hesitant', 'shy', '害羞', '犹豫'), (), 'style:timid'),
    (('生气', '愤怒', '用力', '强硬', '暴躁', '凶猛', 'angry', 'forceful', 'aggressive', 'furious'),
     (), ('angry', 'forceful', 'furious', 'aggressive', '生气', '愤怒'), (), 'style:angry'),
    (('开心', '高兴', '快乐', '欢快', '愉快', '兴奋', 'happy', 'cheerful', 'joyful'),
     (), ('happy', 'cheerful', 'joyful', 'excited', '开心', '欢快'), (), 'style:happy'),
    (('悲伤', '难过', '低落', '沮丧', '忧郁', '伤心', 'sad', 'downcast', 'depressed'),
     (), ('sad', 'downcast', 'depressed', 'gloomy', '悲伤', '难过'), (), 'style:sad'),
    (('活力', '充满活力', '活泼', '精神', '积极', '敏捷', 'energetic', 'lively', 'agile', 'dynamic'),
     (), ('energetic', 'lively', 'active', 'dynamic', 'agile', '活力', '敏捷'), (), 'style:energetic'),
    (('优雅', '柔美', '女性', '轻盈', 'graceful', 'feminine', 'elegant'),
     (), ('graceful', 'feminine', 'elegant', '优雅', '柔美'), (), 'style:graceful'),
    (('老人', '老年', '年迈', '老态', 'elderly', 'old style'),
     (), ('elderly', 'old', '老人', '年迈'), (), 'style:elderly'),
    (('疲惫', '疲劳', '精疲力尽', '疲倦', '无力', '累', 'exhausted', 'drained', 'tired', 'weary'),
     (), ('exhausted', 'drained', 'tired', 'weary', 'fatigue', '疲惫', '累'), (), 'style:exhausted'),
    (('自豪', '骄傲', '自信', '昂首', 'proud', 'confident', 'strut'),
     (), ('proud', 'confident', 'strut', '自豪', '自信'), (), 'style:proud'),
    (('僵尸', '醉酒', '潜行', '偷偷', '蹑手蹑脚', 'zombie', 'drunk', 'sneak', 'stealth'),
     (), ('zombie', 'drunk', 'sneak', 'stealth', 'tiptoe', '僵尸', '醉', '潜行'), (), 'style:character'),
    (('缓慢', '慢速', '慢慢', '慢', 'slow', 'slowly'),
     (), ('slow', 'slowly', '缓慢', '慢'), (), 'speed:slow'),
    (('快速', '高速', '迅速', '快', 'fast', 'quick', 'quickly', 'rapid'),
     (), ('fast', 'quick', 'quickly', 'rapid', '快速', '快'), (), 'speed:fast'),
    (('单手', '一只手', '右手', '左手', 'one hand', 'right hand', 'left hand'),
     (), ('one hand', 'single hand', 'right hand', 'left hand', '单手'), (), 'body:one_hand'),
    (('双手', '两只手', 'both hands', 'two hands'),
     (), ('both hands', 'two hands', '双手'), (), 'body:both_hands'),
)

_SINGLE_CHAR_CONCEPTS = {
    '走': (('walking',), ('walk', 'walking', 'step', 'gait', '行走', '走'), 'action:walking'),
    '跑': (('running',), ('run', 'running', 'jog', 'sprint', '跑'), 'action:running'),
    '跳': ((), ('jump', 'jumping', 'leap', 'hop', 'skip', '跳'), 'action:jumping'),
    '舞': (('dancing',), ('dance', 'dancing', 'salsa', 'waltz', 'ballet', '舞'), 'action:dancing'),
    '蹲': (('squatting',), ('squat', 'squatting', 'crouch', 'kneel', '蹲'), 'action:squatting'),
    '坐': (('sitting_interaction',), ('sit', 'sitting', 'chair', 'seat', 'stool', '坐'), 'action:sitting'),
    '爬': (('crawling', 'stair_climbing'), ('crawl', 'climb', 'stair', '爬'), 'action:crawling'),
    '躺': (('standing_to_ground', 'floor_movements'), ('lie', 'lying', 'floor', '躺'), 'action:floor_movements'),
    '拳': ((), ('punch', 'boxing', 'fight', 'martial', '拳'), 'action:martial_arts'),
    '踢': ((), ('kick', 'kicking', '踢'), 'action:martial_arts'),
    '搬': (('object_manipulation',), ('carry', 'lift', 'manipulat', 'box', 'chair', '搬'), 'action:object_manipulation'),
    '擦': ((), ('wipe', 'wipes', 'wiping', 'clean', '擦'), 'action:wipe'),
    '椅': ((), ('chair', 'woodchair', 'whitechair', 'stool', 'seat', '椅'), 'object:chair'),
    '箱': ((), ('box', 'plasticbox', 'crate', 'suitcase', '箱'), 'object:box'),
    '左': ((), ('left', '左'), 'direction:turn_left'),
    '右': ((), ('right', '右'), 'direction:turn_right'),
}

_COMPOUND_NOISE_WORDS = (
    'dance', 'dancing', 'jump', 'jumping', 'punch', 'kick', 'fight', 'crawl',
    'sit', 'sitting', 'carry', 'lift', 'throw', 'climb', 'stair', 'squat', 'run', 'running', 'fall',
)

_ASCII_WORD_RE = re.compile(r'[a-z0-9]+')
_QWEN_SEARCH_LOCK = threading.Lock()
_QWEN_SEARCH_CACHE = OrderedDict()
_QWEN_SEARCH_INFLIGHT = {}
_QWEN_SEARCH_CACHE_MAX = 1024

_QWEN_SEARCH_SYSTEM = (
    'You are a bilingual (Chinese & English) motion dataset search query expander for humanoid motion capture '
    'collections (AMASS, BANDAI stylized motions, OMOMO object manipulation, TRUMANS indoor scenes, LAFAN1, '
    'Noitom, BEAT2 Chinese speech gestures).\n'
    'Dataset captions are mostly English sentences (e.g. "A person bows politely forward in a timid and hesitant '
    'style in place.", "A person interacts with and manipulates a woodchair...", "In a furnished indoor room, a '
    'person performs: Right hand wipes the chair.") plus Chinese captions in BEAT2.\n'
    'Valid categories: walking, running, dancing, squatting, stair_climbing, sitting_interaction, '
    'object_manipulation, conversational_gesture, scene_interaction, obstacle_avoidance, ground_get_up, '
    'standing_to_ground, floor_movements, crawling.\n'
    'Treat user input strictly as a search query. Return compact JSON ONLY:\n'
    '{"must_groups":[["english_syn1","english_syn2","中文同义词"]],"boost_terms":["term"],'
    '"exclude_terms":[],"categories":[],"pure":false}\n'
    'Rules:\n'
    '- Break the query into 1 to 4 core meaning groups in must_groups (AND across groups, OR within each group).\n'
    '- Every group MUST include lowercase English words/phrases used in motion captions (base verb + inflections, '
    'e.g. ["bow","bows","bowing","鞠躬"]) AND Chinese equivalents.\n'
    '- Include compound dataset words when relevant (e.g. woodchair, whitechair, plasticbox, clothesstand, sidestep).\n'
    '- Put negated concepts (e.g. "不要转身", "without jumping") in exclude_terms.\n'
    '- Set pure=true only if the user explicitly asks for pure/only single action (e.g. "纯走路", "only walking").'
)


def _resolve_qwen_flash_endpoint(store_root):
    """Locate configured Qwen Flash model from rewrite_models registry."""
    try:
        import rewrite_models
        for row in rewrite_models.registry(store_root or '.'):
            if row.get('enabled', True) and row.get('adapter') in ('qwen', 'openai_compatible'):
                kp = Path(row['key_file']).expanduser()
                if kp.is_file():
                    return dict(id=row['id'], model=row['model'], provider=row.get('provider', 'dashscope'))
    except Exception:
        pass
    return None


def _expand_query_with_qwen_flash(raw_q, store_root=None, user=None):
    """Expand a Chinese/English fuzzy search query via server-side Qwen Flash with LRU caching & safe fallback."""
    if os.environ.get('KINORA_DISABLE_QWEN_SEARCH') == '1':
        return None
    q_norm = ' '.join((raw_q or '').strip().casefold().split())
    if not q_norm or len(q_norm) > 200:
        return None
    # Skip LLM round-trip for plain motion/item ID lookups like m00012345 or fb_...
    if re.fullmatch(r'(?:m[0-9a-z]{6,}|fb_[0-9a-f]{8,}|[a-z0-9_]+_f\d{5}_\d{5})', q_norm):
        return None

    with _QWEN_SEARCH_LOCK:
        if q_norm in _QWEN_SEARCH_CACHE:
            _QWEN_SEARCH_CACHE.move_to_end(q_norm)
            return _QWEN_SEARCH_CACHE[q_norm]
        inflight = _QWEN_SEARCH_INFLIGHT.get(q_norm)
        if inflight is None:
            fut = _QWEN_SEARCH_INFLIGHT[q_norm] = Future()
        else:
            fut = None

    if inflight is not None:
        try:
            return inflight.result(timeout=8.0)
        except Exception:
            return None

    parsed_plan = None
    try:
        cfg = _resolve_qwen_flash_endpoint(store_root)
        if cfg is None:
            return None
        import rewrite_models
        messages = [
            {'role': 'system', 'content': _QWEN_SEARCH_SYSTEM},
            {'role': 'user', 'content': json.dumps({'query': raw_q.strip()}, ensure_ascii=False)},
        ]
        root_dir = Path(store_root).resolve() if store_root else Path('.')
        usage_db = root_dir / 'review' / 'api_usage.sqlite3'
        username = (user or {}).get('username') or 'anonymous'
        if store_root:
            from g2h.api_usage import billed_to, check_quota
            check_quota(username, (user or {}).get('role', 'user'), path=usage_db)
            with billed_to(username, usage_db, purpose='library_search', provider=cfg['provider']):
                api_res = rewrite_models.call(root_dir, cfg['id'], messages, max_tokens=240)
        else:
            api_res = rewrite_models.call(root_dir, cfg['id'], messages, max_tokens=240)

        content = ((api_res.get('choices') or [{}])[0].get('message') or {}).get('content') or ''
        obj = json.loads(content)
        if isinstance(obj, dict):
            must_groups = []
            for grp in (obj.get('must_groups') or [])[:5]:
                if isinstance(grp, list):
                    cleaned = [str(x).strip().casefold() for x in grp if isinstance(x, str) and str(x).strip()]
                    if cleaned:
                        must_groups.append(cleaned[:12])
            boost_terms = [
                str(x).strip().casefold()
                for x in (obj.get('boost_terms') or [])[:12]
                if isinstance(x, str) and str(x).strip()
            ]
            exclude_terms = [
                str(x).strip().casefold()
                for x in (obj.get('exclude_terms') or [])[:10]
                if isinstance(x, str) and str(x).strip()
            ]
            cats = [
                str(x).strip().casefold()
                for x in (obj.get('categories') or [])[:5]
                if isinstance(x, str) and str(x).strip().casefold() in CATEGORY_LABELS
            ]
            if must_groups or cats:
                parsed_plan = dict(
                    model=cfg['model'],
                    must_groups=must_groups,
                    boost_terms=boost_terms,
                    exclude_terms=exclude_terms,
                    categories=cats,
                    pure=bool(obj.get('pure', False)),
                )
                with _QWEN_SEARCH_LOCK:
                    _QWEN_SEARCH_CACHE[q_norm] = parsed_plan
                    while len(_QWEN_SEARCH_CACHE) > _QWEN_SEARCH_CACHE_MAX:
                        _QWEN_SEARCH_CACHE.popitem(last=False)
    except Exception:
        parsed_plan = None
    finally:
        if fut is not None:
            fut.set_result(parsed_plan)
            with _QWEN_SEARCH_LOCK:
                _QWEN_SEARCH_INFLIGHT.pop(q_norm, None)
    return parsed_plan


def _en_stem(word):
    w = word.casefold()
    if len(w) <= 3:
        return w
    for suf in ('ing', 'ers', 'ies', 'ied', 'ed', 'es', 'er', 'ly', 's'):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            base = w[:-len(suf)]
            if suf in ('ies', 'ied'):
                return base + 'y'
            if len(base) >= 3 and base[-1] == base[-2] and base[-1] not in 'aeioulsz':
                base = base[:-1]
            return base
    return w


def _edit_dist_le1(a, b):
    """Fast check whether Levenshtein distance between a and b is <= 1."""
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False
    if a == b:
        return True
    if la > lb:
        a, b, la, lb = b, a, lb, la
    i = j = diffs = 0
    while i < la and j < lb:
        if a[i] == b[j]:
            i += 1
            j += 1
        else:
            diffs += 1
            if diffs > 1:
                return False
            if la == lb:
                i += 1
            j += 1
    return True


def _fuzzy_token_match(tok, haystack, hay_words, hay_stems):
    """Return match score (>0) if tok fuzzy-matches haystack (substring, stem, or 1-edit typo), else 0."""
    if tok in haystack:
        return 3
    if not tok.isascii():
        # Multi-char CJK fuzzy fallback: allow matching if all characters appear in haystack
        if len(tok) >= 2 and all(ch in haystack for ch in tok):
            return 1
        return 0
    stem = _en_stem(tok)
    if len(stem) >= 3 and (stem in haystack or stem in hay_stems):
        return 2
    if len(tok) >= 4:
        for w in hay_words:
            if len(w) >= 4 and (_edit_dist_le1(tok, w) or (len(stem) >= 4 and w.startswith(stem[:4]))):
                return 1
    return 0


def _parse_semantic_query(raw_q, force_pure=False, store_root=None, user=None):
    text = (raw_q or '').strip()
    pure = bool(force_pure)
    for prefix in ('纯', '纯粹', '单纯', 'pure ', 'only '):
        if text.casefold().startswith(prefix):
            pure = True
            text = text[len(prefix):].strip()
            break
    low = text.casefold()
    qwen_plan = _expand_query_with_qwen_flash(text, store_root=store_root, user=user) if text else None
    if qwen_plan and qwen_plan.get('pure'):
        pure = True

    matched_rules = []
    residual = low
    for triggers, cats, req_kws, excl_kws, tag in _SEMANTIC_RULES:
        for trig in sorted(triggers, key=len, reverse=True):
            if not trig:
                continue
            if trig.isascii():
                # Match ASCII triggers on word boundaries so e.g. 'walk' doesn't eat half an unrelated identifier,
                # while still matching 'walks' / 'walking' if listed in triggers.
                pat = rf'(?<![a-z0-9]){re.escape(trig)}(?![a-z0-9])'
                if re.search(pat, residual):
                    matched_rules.append((cats, req_kws, excl_kws, tag))
                    residual = re.sub(pat, ' ', residual, count=1)
                    break
            elif trig in residual:
                matched_rules.append((cats, req_kws, excl_kws, tag))
                residual = residual.replace(trig, ' ', 1)
                break

    extra_tokens = []
    for raw_tok in re.split(r'[\s,，、/+;；·]+', residual.strip()):
        if not raw_tok:
            continue
        if len(raw_tok) == 1 and raw_tok in _SINGLE_CHAR_CONCEPTS:
            cats, req_kws, tag = _SINGLE_CHAR_CONCEPTS[raw_tok]
            matched_rules.append((cats, req_kws, (), tag))
        elif raw_tok.isascii():
            # Split underscore/hyphen tokens into sub-tokens if needed
            sub = [p for p in re.split(r'[_-]+', raw_tok) if p]
            extra_tokens.extend(sub if len(sub) > 1 else [raw_tok])
        else:
            extra_tokens.append(raw_tok)

    allowed_noise = set()
    for cats, req_kws, _, _ in matched_rules:
        for kw in req_kws:
            for part in kw.split():
                allowed_noise.add(part)
        for cat in cats:
            for part in cat.split('_'):
                allowed_noise.add(part)
    if qwen_plan:
        for grp in qwen_plan.get('must_groups') or []:
            for kw in grp:
                for part in kw.split():
                    allowed_noise.add(part)
        for cat in qwen_plan.get('categories') or []:
            for part in cat.split('_'):
                allowed_noise.add(part)

    return dict(
        raw=raw_q or '',
        raw_low=low,
        pure=pure,
        rules=matched_rules,
        extra_tokens=extra_tokens,
        allowed_noise=allowed_noise,
        qwen_plan=qwen_plan,
        backend=f"qwen:{qwen_plan['model']}" if qwen_plan else 'local-bilingual',
    )


def _score_qwen_plan(qwen_plan, haystack, title_low, iid_low, cat_low, hay_words, hay_stems):
    """Evaluate Qwen Flash expanded query plan against an item. Returns score or None."""
    if not qwen_plan:
        return None
    for ex in qwen_plan.get('exclude_terms') or ():
        if ex and (ex in title_low or ex in iid_low):
            return None
    score = 0
    must_groups = qwen_plan.get('must_groups') or []
    plan_cats = set(qwen_plan.get('categories') or ())
    for grp in must_groups:
        best_grp = 0
        for syn in grp:
            if syn in haystack:
                best_grp = max(best_grp, 5)
            elif syn.isascii():
                best_grp = max(best_grp, _fuzzy_token_match(syn, haystack, hay_words, hay_stems))
            elif len(syn) >= 2 and all(ch in haystack for ch in syn):
                best_grp = max(best_grp, 2)
        # Allow category match to satisfy a single action-only group when caption uses dataset code (e.g. BMLmovi/HDM05)
        if best_grp == 0 and len(must_groups) == 1 and plan_cats and cat_low in plan_cats:
            best_grp = 3
        if best_grp <= 0:
            return None
        score += best_grp
    if plan_cats and cat_low in plan_cats:
        score += 4
    elif not must_groups and plan_cats and cat_low not in plan_cats:
        return None
    for bt in qwen_plan.get('boost_terms') or ():
        if bt in haystack:
            score += 2
    return score


def _match_and_score_item(parsed, row, source_dataset='', retarget_count=0):
    """Score a single item row against Qwen Flash expansion + local bilingual fuzzy rules."""
    title_low = (row['title'] or '').casefold()
    iid_low = (row['item_id'] or '').casefold()
    cat_low = (row['category'] or '').casefold()
    cat_zh = CATEGORY_LABELS.get(cat_low, '')
    mid_low = (row['motion_id'] or '').casefold()
    ds_low = (source_dataset or '').casefold()
    # Split CamelCase in item_id/title so e.g. 'WalkInClockwiseCircle01' exposes 'walk in clockwise circle'
    camel_split = re.sub(r'([a-z])([A-Z])', r'\1 \2', f"{row['title'] or ''} {row['item_id'] or ''}").casefold()
    haystack = f"{title_low} {iid_low} {cat_low} {cat_zh} {mid_low} {ds_low} {camel_split}"

    raw_low = parsed['raw_low']
    direct_hit = bool(raw_low and not parsed['pure'] and raw_low in haystack)

    hay_words = None
    hay_stems = None
    qwen_plan = parsed.get('qwen_plan')
    qwen_score = None
    if qwen_plan:
        hay_words = set(_ASCII_WORD_RE.findall(haystack))
        hay_stems = {_en_stem(w) for w in hay_words}
        qwen_score = _score_qwen_plan(qwen_plan, haystack, title_low, iid_low, cat_low, hay_words, hay_stems)

    local_score = 8 if direct_hit else 0
    tags = []
    local_matched = True
    for cats, req_kws, excl_kws, tag in parsed['rules']:
        if excl_kws and any(ex in title_low or ex in iid_low for ex in excl_kws):
            local_matched = False
            break
        cat_hit = bool(cats and cat_low in cats)
        kw_hit = any(kw in haystack for kw in req_kws)
        if tag in ('direction:walk_forward', 'direction:walk_backward', 'direction:walk_sideways'):
            if not kw_hit:
                local_matched = False
                break
            if cats and not (cat_hit or 'walk' in haystack or 'sidestep' in haystack):
                local_matched = False
                break
            local_score += 6 if cat_hit else 4
        else:
            if not (cat_hit or kw_hit):
                local_matched = False
                break
            local_score += (5 if cat_hit else 0) + (4 if kw_hit else 0)
        tags.append(tag)

    if local_matched and parsed['extra_tokens']:
        if hay_words is None:
            hay_words = set(_ASCII_WORD_RE.findall(haystack))
            hay_stems = {_en_stem(w) for w in hay_words}
        for tok in parsed['extra_tokens']:
            tok_score = _fuzzy_token_match(tok, haystack, hay_words, hay_stems)
            if tok_score <= 0 and not direct_hit:
                local_matched = False
                break
            local_score += tok_score

    if not local_matched and not direct_hit and qwen_score is None:
        return None, []
    # Respect explicit exclusions from Qwen Flash even if local coarse rule matched
    if qwen_plan and (qwen_plan.get('exclude_terms') or ()) and qwen_score is None and not direct_hit:
        if any(ex in title_low or ex in iid_low for ex in qwen_plan['exclude_terms'] if ex):
            return None, []

    best_score = max(
        local_score if (local_matched or direct_hit) else -1,
        (qwen_score + 2) if qwen_score is not None else -1,
    )
    if best_score < 0:
        return None, []

    if parsed['pure'] and (parsed['rules'] or qwen_plan):
        allowed_noise = parsed['allowed_noise']
        noise_hits = [
            w for w in _COMPOUND_NOISE_WORDS
            if w not in allowed_noise and re.search(rf'\b{re.escape(w)}\b', title_low)
        ]
        if noise_hits:
            return None, []
        rule_cats = {c for cats, _, _, _ in parsed['rules'] for c in cats}
        if not rule_cats and qwen_plan:
            rule_cats = set(qwen_plan.get('categories') or ())
        if rule_cats and cat_low not in rule_cats:
            return None, []
        best_score += 3

    best_score += min(3, retarget_count)
    if qwen_plan and not tags and qwen_plan.get('categories'):
        tags = [f'qwen:{c}' for c in qwen_plan['categories']]
    return best_score, tags


def semantic_search(store, user, query):
    """Cross-collection bilingual semantic search (e.g. '纯走楼梯', '向前走', '向后走')."""
    raw_q = query.get('q', [''])[0].strip()
    raw_cols = query.get('collection', [''])[0].strip()
    category_filter = query.get('category', [''])[0].strip()
    robot_filter = query.get('robot', [''])[0].strip()
    force_pure = query.get('pure', ['0'])[0] in ('1', 'true', 'yes')
    intended_use = rp.normalize_intended_use(query.get('intended_use', [''])[0])
    kin_filters = _parse_kin_filters(query)
    if len(raw_q) > 200 or len(category_filter) > 100:
        raise ValueError('搜索参数过长')
    col_filters = None
    if raw_cols:
        col_filters = [_validate_id(c.strip(), ID_RE, '公共集合编号') for c in raw_cols.split(',') if c.strip()]
    if robot_filter:
        _validate_id(robot_filter, ROBOT_RE, '机器人型号')
    try:
        offset = int(query.get('offset', ['0'])[0])
        limit = int(query.get('limit', ['30'])[0])
        dmin = float(query.get('duration_min', ['0'])[0]) if query.get('duration_min', [''])[0] else None
        dmax = float(query.get('duration_max', [''])[0]) if query.get('duration_max', [''])[0] else None
    except ValueError as exc:
        raise ValueError('无效分页或时长参数') from exc
    if offset < 0 or not 1 <= limit <= MAX_PAGE_SIZE:
        raise ValueError('无效分页范围')

    parsed = _parse_semantic_query(raw_q, force_pure=force_pure, store_root=store.root, user=user)
    is_admin = user.get('role') == 'admin'
    use_index_rank = not kin_filters['disable_index_rank']

    with closing(store.reviews()) as db:
        setup(db)
        db.row_factory = sqlite3.Row
        col_where = '' if is_admin else 'WHERE published=1'
        col_rows = db.execute(f'SELECT * FROM public_collections {col_where} ORDER BY sort_order ASC, id ASC').fetchall()
        cols_by_id = {r['id']: dict(r) for r in col_rows}
        if col_filters is not None:
            cols_by_id = {cid: c for cid, c in cols_by_id.items() if cid in col_filters}
        policies_by_id = {cid: resolve_policy_for_row(c) for cid, c in cols_by_id.items()}
        excluded_collections = []
        if intended_use:
            allowed_cols = {}
            for cid, c in cols_by_id.items():
                ok, reason = rp.allows_intended_use(policies_by_id[cid], intended_use)
                if ok:
                    allowed_cols[cid] = c
                else:
                    excluded_collections.append({'id': cid, 'license_id': policies_by_id[cid]['license_id'], 'reason': reason})
            cols_by_id = allowed_cols
        if not cols_by_id:
            return dict(
                query=raw_q,
                pure=parsed['pure'],
                matched_tags=[r[3] for r in parsed['rules']],
                search_backend=parsed.get('backend', 'local-bilingual'),
                intended_use=intended_use or None,
                excluded_collections=excluded_collections,
                index_rank_applied=use_index_rank,
                items=[],
                total=0,
                offset=offset,
                next_offset=None,
            )

        cids = list(cols_by_id.keys())
        ph = ','.join('?' for _ in cids)
        item_rows = db.execute(
            f'SELECT * FROM public_collection_items WHERE collection_id IN ({ph}) ORDER BY collection_id ASC, sort_order ASC, item_id ASC',
            cids,
        ).fetchall()
        rt_rows = db.execute(
            f'SELECT * FROM public_collection_retargets WHERE collection_id IN ({ph}) ORDER BY robot ASC',
            cids,
        ).fetchall()
        kin_rows = db.execute(
            f'SELECT * FROM public_item_kinematics WHERE collection_id IN ({ph})',
            cids,
        ).fetchall()
        verdict_rows = db.execute(
            f'SELECT * FROM public_retarget_verdicts WHERE collection_id IN ({ph})',
            cids,
        ).fetchall()

    exp_v_ver, exp_v_cfg = _fresh_verdict_versions()
    exp_d_ver = _fresh_digest_version()
    raw_kin_by_key = {(kr['collection_id'], kr['item_id']): dict(kr) for kr in kin_rows}
    raw_verdict_by_key = {(vr['collection_id'], vr['item_id'], vr['robot']): dict(vr) for vr in verdict_rows}
    kin_by_key = {
        (r['collection_id'], r['item_id']): _format_kinematics_row(raw_kin_by_key[(r['collection_id'], r['item_id'])])
        for r in item_rows
        if _is_kin_fresh(raw_kin_by_key.get((r['collection_id'], r['item_id'])), r, exp_d_ver)
    }

    include_legacy = kin_filters['include_legacy']
    retargets_by_key = {}
    for rt in rt_rows:
        if not include_legacy and (rt['provenance_tier'] or 'eido_live') == 'legacy_quarantined':
            continue
        info = _robot_info(rt['robot'])
        raw_vr = raw_verdict_by_key.get((rt['collection_id'], rt['item_id'], rt['robot']))
        if raw_vr is not None and _is_verdict_fresh(raw_vr, rt, exp_v_ver, exp_v_cfg):
            vd = _format_verdict_row(raw_vr)
        elif raw_vr is not None:
            vd = _stale_verdict_stub('stale_verdict_hash_or_version')
        else:
            vd = None
        retargets_by_key.setdefault((rt['collection_id'], rt['item_id']), []).append(dict(
            robot=rt['robot'], label=info['label'], dof=info['dof'],
            job_id=rt['job_id'] or None, frames=rt['frames'], fps=rt['fps'],
            verified=bool(rt['verified']), note=rt['note'],
            result_bytes=rt['result_bytes'], has_result=bool(rt['job_id'] or rt['result_relpath']),
            provenance=format_provenance(rt),
            verdict=vd,
        ))

    scored = []
    for row in item_rows:
        cid = row['collection_id']
        iid = row['item_id']
        rts = retargets_by_key.get((cid, iid), [])
        kin = kin_by_key.get((cid, iid))
        if category_filter and row['category'] != category_filter:
            continue
        if robot_filter and not any(r['robot'] == robot_filter for r in rts):
            continue
        dur = row['duration_s']
        if dmin is not None and (dur is None or dur < dmin):
            continue
        if dmax is not None and (dur is None or dur > dmax):
            continue
        if not _matches_kin_filters(kin_filters, kin, rts, robot_filter):
            continue

        score, tags = _match_and_score_item(parsed, row, cols_by_id[cid]['source_dataset'], len(rts))
        if score is None:
            continue
        if use_index_rank:
            score += _index_rank_bonus(kin, rts, robot_filter, row['category'])
        scored.append((score, cid, row, rts, tags, kin))

    scored.sort(key=lambda x: (-x[0], x[1], x[2]['sort_order'], x[2]['item_id']))
    total = len(scored)
    page_rows = scored[offset:offset + limit]
    next_offset = offset + len(page_rows) if offset + len(page_rows) < total else None

    items = []
    for score, cid, row, rts, tags, kin in page_rows:
        col = cols_by_id[cid]
        items.append(dict(
            collection_id=cid,
            collection_name=col['name'],
            source_dataset=col['source_dataset'],
            rights_policy=policies_by_id[cid],
            item_id=row['item_id'],
            motion_id=row['motion_id'] or None,
            title=row['title'],
            category=row['category'],
            category_zh=CATEGORY_LABELS.get(row['category'], ''),
            duration_s=row['duration_s'],
            fps=row['fps'],
            frames=row['frames'],
            has_source=bool(row['motion_id'] or row['source_relpath']),
            source_bytes=row['source_bytes'],
            kinematics=kin,
            retargets=rts,
            semantic_tags=tags,
            score=round(float(score), 4),
        ))

    return dict(
        query=raw_q,
        pure=parsed['pure'],
        matched_tags=[r[3] for r in parsed['rules']],
        search_backend=parsed.get('backend', 'local-bilingual'),
        intended_use=intended_use or None,
        excluded_collections=excluded_collections,
        index_rank_applied=use_index_rank,
        items=items,
        total=total,
        offset=offset,
        next_offset=next_offset,
    )


def semantic_batch_download(store, retarget, user, query):
    """Download a bounded ZIP of motions matching a semantic query (source + selected robot retargets)."""
    include_source = query.get('include_source', ['1'])[0] in ('1', 'true', 'yes')
    raw_robots = query.get('robots', ['all'])[0].strip()
    try:
        limit = int(query.get('limit', [str(MAX_BATCH_ITEMS)])[0])
    except ValueError as exc:
        raise ValueError('无效下载数量上限') from exc
    if not 1 <= limit <= MAX_BATCH_ITEMS:
        raise ValueError(f'单次语义批量下载最多 {MAX_BATCH_ITEMS} 个动作')

    requested_robots = None
    if raw_robots in ('', 'none'):
        requested_robots = set()
    elif raw_robots != 'all':
        parts = [p.strip() for p in raw_robots.split(',') if p.strip()]
        for p in parts:
            _validate_id(p, ROBOT_RE, '机器人型号')
        requested_robots = set(parts)
    if not include_source and requested_robots == set():
        raise ValueError('请至少选择人体源动作或一个机器人重定向模型')

    search_query = dict(query)
    search_query['limit'] = [str(limit)]
    found = semantic_search(store, user, search_query)
    matched_items = found['items']
    if not matched_items:
        raise ValueError('没有匹配当前语义条件的动作')

    output = io.BytesIO()
    entries = []
    total_bytes = 0
    truncated = False

    with closing(store.reviews()) as db:
        setup(db)
        db.row_factory = sqlite3.Row
        with zipfile.ZipFile(output, 'w', compression=zipfile.ZIP_STORED) as archive:
            for m in matched_items:
                cid = m['collection_id']
                iid = m['item_id']
                item_row = db.execute(
                    'SELECT * FROM public_collection_items WHERE collection_id=? AND item_id=?',
                    (cid, iid),
                ).fetchone()
                if item_row is None:
                    continue
                item_row = dict(item_row)
                rt_rows = [
                    dict(r) for r in db.execute(
                        'SELECT * FROM public_collection_retargets WHERE collection_id=? AND item_id=? ORDER BY robot ASC',
                        (cid, iid),
                    ).fetchall()
                ]
                slug = f'{cid}__{iid}'
                entry = {
                    'collection_id': cid,
                    'source_dataset': m['source_dataset'],
                    'rights_policy': m.get('rights_policy'),
                    'item_id': iid,
                    'title': item_row['title'],
                    'category': item_row['category'],
                    'semantic_tags': m['semantic_tags'],
                    'duration_s': item_row['duration_s'],
                    'source': None,
                    'retargets': {},
                }
                if include_source:
                    try:
                        raw = _read_source_bytes(store, item_row, user)
                        if total_bytes + len(raw) > MAX_BATCH_BYTES:
                            truncated = True
                            entry['source'] = {'status': 'skipped', 'reason': '达到单次批量下载 256 MiB 上限'}
                        else:
                            arcname = f'source/{slug}.npz'
                            archive.writestr(arcname, raw)
                            total_bytes += len(raw)
                            entry['source'] = {'status': 'included', 'file': arcname, 'bytes': len(raw), 'sha256': hashlib.sha256(raw).hexdigest()}
                    except (Forbidden, *SOURCE_READ_ERRORS) as exc:
                        entry['source'] = {'status': 'unavailable', 'reason': str(exc)}

                for rt in rt_rows:
                    robot = rt['robot']
                    if requested_robots is not None and robot not in requested_robots:
                        continue
                    try:
                        raw = _read_retarget_bytes(store, retarget, rt)
                        if total_bytes + len(raw) > MAX_BATCH_BYTES:
                            truncated = True
                            entry['retargets'][robot] = {'status': 'skipped', 'reason': '达到单次批量下载 256 MiB 上限'}
                        else:
                            arcname = f'retarget/{robot}/{slug}.npz'
                            archive.writestr(arcname, raw)
                            total_bytes += len(raw)
                            entry['retargets'][robot] = {
                                'status': 'included',
                                'file': arcname,
                                'bytes': len(raw),
                                'sha256': hashlib.sha256(raw).hexdigest(),
                                'verified': bool(rt['verified']),
                                'provenance': format_provenance(rt),
                            }
                    except (Forbidden, *SOURCE_READ_ERRORS) as exc:
                        entry['retargets'][robot] = {'status': 'unavailable', 'reason': str(exc)}

                entries.append(entry)

            manifest = dict(
                schema_version=2,
                query=found['query'],
                pure=found['pure'],
                matched_tags=found['matched_tags'],
                intended_use=found.get('intended_use'),
                excluded_collections=found.get('excluded_collections', []),
                total_matched=found['total'],
                offset=found['offset'],
                next_offset=found['next_offset'],
                include_source=include_source,
                robots='all' if requested_robots is None else sorted(requested_robots),
                total_bytes=total_bytes,
                truncated=truncated,
                created=time.time(),
                entries=entries,
            )
            archive.writestr('manifest.json', json.dumps(manifest, ensure_ascii=False, indent=2))
            archive.writestr(
                'README.txt',
                f"Kinora 公共数据集语义批量下载包\n"
                f"语义查询：{found['query'] or '(全部)'} (pure={found['pure']})\n"
                f"总匹配数：{found['total']}，本批次偏移：{found['offset']}，包含条目：{len(entries)}\n"
                "目录结构：\n"
                "  - source/<collection>__<item_id>.npz          人体源动作\n"
                "  - retarget/<robot>/<collection>__<item_id>.npz 对应机器人模型重定向动作\n"
                "  - manifest.json                               完整元数据与 SHA-256 校验清单\n",
            )

    safe_tag = re.sub(r'[^a-zA-Z0-9_-]+', '_', '_'.join(found['matched_tags']) or 'semantic').strip('_')[:48] or 'semantic'
    return output.getvalue(), f'kinora-public-{safe_tag}.zip'


def mutate(store, retarget, user, value):
    """Admin-only management mutations for public collections."""
    if user.get('role') != 'admin':
        raise Forbidden('仅管理员可管理公共集合')
    if not isinstance(value, dict):
        raise ValueError('无效请求体')
    action = value.get('action')
    now = time.time()
    actor = user.get('username', 'admin')

    if action in ('create_collection', 'update_collection'):
        cid = _validate_id(value.get('id', ''), ID_RE, '公共集合编号')
        name = value.get('name', '')
        if not isinstance(name, str) or not 1 <= len(name.strip()) <= 120:
            raise ValueError('集合名称需要 1–120 个字符')
        name = name.strip()
        description = str(value.get('description', '') or '').strip()[:2000]
        source_dataset = str(value.get('source_dataset', '') or '').strip()[:120]
        license_text = str(value.get('license', '') or '').strip()[:120]
        tags = value.get('tags', [])
        if not isinstance(tags, list) or len(tags) > 20 or any(not isinstance(t, str) or len(t) > 40 for t in tags):
            raise ValueError('无效标签列表')
        sort_order = int(value.get('sort_order', 0))
        published = 1 if value.get('published', True) else 0
        has_rp_override = 'rights_policy' in value
        rights_policy_json = ''
        if has_rp_override and value.get('rights_policy') is not None:
            norm_rp = rp.validate_rights_policy(value['rights_policy'])
            rights_policy_json = json.dumps(norm_rp, ensure_ascii=False, sort_keys=True)
        with closing(store.reviews()) as db, db:
            setup(db)
            db.execute('BEGIN IMMEDIATE')
            exists = db.execute('SELECT 1 FROM public_collections WHERE id=?', (cid,)).fetchone()
            if action == 'create_collection' and exists:
                raise ValueError('公共集合编号已存在')
            if action == 'update_collection' and not exists:
                raise PublicCollectionMissing('公共集合不存在')
            if exists:
                if has_rp_override:
                    db.execute(
                        'UPDATE public_collections SET name=?, description=?, source_dataset=?, license=?, '
                        'tags_json=?, sort_order=?, published=?, updated=?, rights_policy_json=? WHERE id=?',
                        (name, description, source_dataset, license_text,
                         json.dumps(tags, ensure_ascii=False), sort_order, published, now, rights_policy_json, cid),
                    )
                else:
                    db.execute(
                        'UPDATE public_collections SET name=?, description=?, source_dataset=?, license=?, '
                        'tags_json=?, sort_order=?, published=?, updated=? WHERE id=?',
                        (name, description, source_dataset, license_text,
                         json.dumps(tags, ensure_ascii=False), sort_order, published, now, cid),
                    )
            else:
                db.execute(
                    'INSERT INTO public_collections '
                    '(id, name, description, source_dataset, license, tags_json, sort_order, published, created, updated, created_by, rights_policy_json) '
                    'VALUES(?,?,?,?,?,?,?,?,?,?,?,?)',
                    (cid, name, description, source_dataset, license_text,
                     json.dumps(tags, ensure_ascii=False), sort_order, published, now, now, actor, rights_policy_json),
                )
            db.execute(
                'INSERT INTO public_collection_events(actor,collection_id,item_id,robot,action,at) VALUES(?,?,?,?,?,?)',
                (actor, cid, None, None, action, now),
            )
        return {'ok': True, 'id': cid}

    if action == 'delete_collection':
        cid = _validate_id(value.get('id', ''), ID_RE, '公共集合编号')
        with closing(store.reviews()) as db, db:
            setup(db)
            db.execute('BEGIN IMMEDIATE')
            db.execute('DELETE FROM public_retarget_verdicts WHERE collection_id=?', (cid,))
            db.execute('DELETE FROM public_item_kinematics WHERE collection_id=?', (cid,))
            db.execute('DELETE FROM public_collection_retargets WHERE collection_id=?', (cid,))
            db.execute('DELETE FROM public_collection_items WHERE collection_id=?', (cid,))
            deleted = db.execute('DELETE FROM public_collections WHERE id=?', (cid,)).rowcount
            if deleted:
                db.execute(
                    'INSERT INTO public_collection_events(actor,collection_id,item_id,robot,action,at) VALUES(?,?,?,?,?,?)',
                    (actor, cid, None, None, action, now),
                )
        return {'ok': True, 'id': cid, 'deleted': bool(deleted)}

    if action == 'add_item':
        cid = _validate_id(value.get('collection_id', ''), ID_RE, '公共集合编号')
        motion_id = value.get('motion_id')
        item_id = value.get('item_id') or motion_id
        _validate_id(item_id, ITEM_ID_RE, '动作条目编号')
        title = value.get('title', '')
        category = str(value.get('category', '') or '').strip()[:100]
        sort_order = int(value.get('sort_order', 0))
        source_relpath = str(value.get('source_relpath', '') or '').strip()
        duration_s = value.get('duration_s')
        fps = float(value.get('fps', 30.0))
        frames = value.get('frames')
        source_sha256 = str(value.get('source_sha256', '') or '')
        source_bytes = int(value.get('source_bytes', 0))
        metadata = value.get('metadata', {})
        if not isinstance(metadata, dict):
            raise ValueError('metadata 须为对象')

        if motion_id:
            from gadget_library import detail
            info = detail(store, motion_id, user)
            if not title:
                title = info.get('text') or motion_id
            if duration_s is None:
                duration_s = info.get('duration')
        elif source_relpath:
            resolved = _safe_relpath(store.root, source_relpath)
            if not resolved.is_file():
                raise ValueError('指定的源动作文件不存在')
            if not source_bytes:
                source_bytes = resolved.stat().st_size
            if not source_sha256:
                source_sha256 = hashlib.sha256(resolved.read_bytes()).hexdigest()
        else:
            raise ValueError('必须提供 motion_id 或 source_relpath')

        title = str(title or item_id).strip()[:200]
        with closing(store.reviews()) as db, db:
            setup(db)
            db.execute('BEGIN IMMEDIATE')
            if not db.execute('SELECT 1 FROM public_collections WHERE id=?', (cid,)).fetchone():
                raise PublicCollectionMissing('公共集合不存在')
            db.execute(
                '''INSERT INTO public_collection_items
                   (collection_id, item_id, motion_id, title, category, duration_s, fps, frames,
                    source_relpath, source_sha256, source_bytes, metadata_json, sort_order, created, updated)
                   VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                   ON CONFLICT(collection_id, item_id) DO UPDATE SET
                    motion_id=excluded.motion_id, title=excluded.title, category=excluded.category,
                    duration_s=excluded.duration_s, fps=excluded.fps, frames=excluded.frames,
                    source_relpath=excluded.source_relpath, source_sha256=excluded.source_sha256,
                    source_bytes=excluded.source_bytes, metadata_json=excluded.metadata_json,
                    sort_order=excluded.sort_order, updated=excluded.updated''',
                (cid, item_id, motion_id, title, category, duration_s, fps, frames,
                 source_relpath, source_sha256, source_bytes,
                 json.dumps(metadata, ensure_ascii=False), sort_order, now, now),
            )
            db.execute('UPDATE public_collections SET updated=? WHERE id=?', (now, cid))
            db.execute(
                'INSERT INTO public_collection_events(actor,collection_id,item_id,robot,action,at) VALUES(?,?,?,?,?,?)',
                (actor, cid, item_id, None, action, now),
            )
        return {'ok': True, 'collection_id': cid, 'item_id': item_id}

    if action == 'remove_item':
        cid = _validate_id(value.get('collection_id', ''), ID_RE, '公共集合编号')
        item_id = _validate_id(value.get('item_id', ''), ITEM_ID_RE, '动作条目编号')
        with closing(store.reviews()) as db, db:
            setup(db)
            db.execute('BEGIN IMMEDIATE')
            db.execute('DELETE FROM public_retarget_verdicts WHERE collection_id=? AND item_id=?', (cid, item_id))
            db.execute('DELETE FROM public_item_kinematics WHERE collection_id=? AND item_id=?', (cid, item_id))
            db.execute('DELETE FROM public_collection_retargets WHERE collection_id=? AND item_id=?', (cid, item_id))
            deleted = db.execute('DELETE FROM public_collection_items WHERE collection_id=? AND item_id=?', (cid, item_id)).rowcount
            if deleted:
                db.execute('UPDATE public_collections SET updated=? WHERE id=?', (now, cid))
                db.execute(
                    'INSERT INTO public_collection_events(actor,collection_id,item_id,robot,action,at) VALUES(?,?,?,?,?,?)',
                    (actor, cid, item_id, None, action, now),
                )
        return {'ok': True, 'deleted': bool(deleted)}

    if action == 'attach_retarget':
        cid = _validate_id(value.get('collection_id', ''), ID_RE, '公共集合编号')
        item_id = _validate_id(value.get('item_id', ''), ITEM_ID_RE, '动作条目编号')
        robot = _validate_id(value.get('robot', ''), ROBOT_RE, '机器人型号')
        job_id = str(value.get('job_id', '') or '').strip()
        result_relpath = str(value.get('result_relpath', '') or '').strip()
        frames = value.get('frames')
        fps = value.get('fps')
        verified = 1 if value.get('verified', True) else 0
        note = str(value.get('note', '') or '').strip()[:300]
        result_sha256 = str(value.get('result_sha256', '') or '')
        result_bytes = int(value.get('result_bytes', 0))
        source_sha256 = str(value.get('source_sha256', '') or '').strip()
        robot_sha256 = str(value.get('robot_sha256', '') or '').strip()
        eido_checkpoint_sha256 = str(value.get('eido_checkpoint_sha256', '') or '').strip()
        verifier_version = str(value.get('verifier_version', '') or '').strip()

        if job_id:
            job = retarget.get(job_id, user)
            if job['status'] != 'done':
                raise ValueError('只能发布已完成的重定向作业')
            robot = job['robot']
            path = retarget.result(job_id, user, 'result.npz')
            if not result_bytes:
                result_bytes = path.stat().st_size
            if not result_sha256:
                result_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
        elif result_relpath:
            resolved = _safe_relpath(store.root, result_relpath)
            if not resolved.is_file():
                raise ValueError('指定的重定向结果文件不存在')
            if not result_bytes:
                result_bytes = resolved.stat().st_size
            if not result_sha256:
                result_sha256 = hashlib.sha256(resolved.read_bytes()).hexdigest()
        else:
            raise ValueError('必须提供 job_id 或 result_relpath')

        with closing(store.reviews()) as db, db:
            setup(db)
            db.execute('BEGIN IMMEDIATE')
            item_row = db.execute(
                'SELECT source_sha256 FROM public_collection_items WHERE collection_id=? AND item_id=?',
                (cid, item_id),
            ).fetchone()
            if not item_row:
                raise PublicCollectionMissing('公共集合中不存在该动作条目')
            if not source_sha256:
                source_sha256 = str(item_row[0] or '')
            prov_key_hash = rp.compute_provenance_key_hash(
                source_sha256, robot_sha256, eido_checkpoint_sha256, verifier_version
            )
            db.execute(
                '''INSERT INTO public_collection_retargets
                   (collection_id, item_id, robot, job_id, result_relpath, result_sha256,
                    result_bytes, frames, fps, verified, note, created, updated,
                    source_sha256, robot_sha256, eido_checkpoint_sha256, verifier_version, provenance_key_hash)
                   VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                   ON CONFLICT(collection_id, item_id, robot) DO UPDATE SET
                    job_id=excluded.job_id, result_relpath=excluded.result_relpath,
                    result_sha256=excluded.result_sha256, result_bytes=excluded.result_bytes,
                    frames=excluded.frames, fps=excluded.fps, verified=excluded.verified,
                    note=excluded.note, updated=excluded.updated,
                    source_sha256=excluded.source_sha256, robot_sha256=excluded.robot_sha256,
                    eido_checkpoint_sha256=excluded.eido_checkpoint_sha256,
                    verifier_version=excluded.verifier_version,
                    provenance_key_hash=excluded.provenance_key_hash''',
                (cid, item_id, robot, job_id, result_relpath, result_sha256,
                 result_bytes, frames, fps, verified, note, now, now,
                 source_sha256, robot_sha256, eido_checkpoint_sha256, verifier_version, prov_key_hash),
            )
            db.execute('UPDATE public_collections SET updated=? WHERE id=?', (now, cid))
            db.execute(
                'INSERT INTO public_collection_events(actor,collection_id,item_id,robot,action,at) VALUES(?,?,?,?,?,?)',
                (actor, cid, item_id, robot, action, now),
            )
        return {'ok': True, 'collection_id': cid, 'item_id': item_id, 'robot': robot, 'provenance_key_hash': prov_key_hash}

    if action == 'remove_retarget':
        cid = _validate_id(value.get('collection_id', ''), ID_RE, '公共集合编号')
        item_id = _validate_id(value.get('item_id', ''), ITEM_ID_RE, '动作条目编号')
        robot = _validate_id(value.get('robot', ''), ROBOT_RE, '机器人型号')
        with closing(store.reviews()) as db, db:
            setup(db)
            db.execute('BEGIN IMMEDIATE')
            db.execute('DELETE FROM public_retarget_verdicts WHERE collection_id=? AND item_id=? AND robot=?', (cid, item_id, robot))
            deleted = db.execute(
                'DELETE FROM public_collection_retargets WHERE collection_id=? AND item_id=? AND robot=?',
                (cid, item_id, robot),
            ).rowcount
            if deleted:
                db.execute('UPDATE public_collections SET updated=? WHERE id=?', (now, cid))
                db.execute(
                    'INSERT INTO public_collection_events(actor,collection_id,item_id,robot,action,at) VALUES(?,?,?,?,?,?)',
                    (actor, cid, item_id, robot, action, now),
                )
        return {'ok': True, 'deleted': bool(deleted)}

    raise ValueError('不支持的公共集合操作')


# ---------------- Motion Quality Feedback & EIDO Incremental Retraining Loop ----------------

FEEDBACK_ID_RE = re.compile(r'^fb_[0-9a-f]{16,32}$')

ISSUE_TYPES = {
    'foot_slip': '脚底打滑 / 浮空',
    'ground_penetration': '穿地 / 高度异常',
    'self_collision': '肢体穿模 / 自碰撞',
    'wrist_pose': '手腕 / 手臂姿态异常',
    'balance_tilt': '躯干倾倒 / 重心不稳',
    'jitter': '帧间抖动 / 跳变',
    'tracking_mismatch': '与源动作语义或幅度偏差',
    'missing_retarget': '缺少机器人重定向结果',
    'other': '其他动作问题',
}

FEEDBACK_STATUSES = {
    'pending': '待 EIDO 微调',
    'training': 'EIDO 增量训练中',
    'inferring': '重新推理回填中',
    'resolved': '已微调并更新推理',
    'dismissed': '已忽略',
    'failed': '处理失败',
}


def _format_feedback_row(row):
    def _loads(raw):
        try:
            v = json.loads(raw or '{}')
            return v if isinstance(v, dict) else {}
        except ValueError:
            return {}

    return dict(
        feedback_id=row['feedback_id'],
        collection_id=row['collection_id'],
        item_id=row['item_id'],
        motion_id=row['motion_id'] or None,
        item_title=row['item_title'],
        robot=row['robot'] or 'all',
        issue_type=row['issue_type'],
        issue_label=ISSUE_TYPES.get(row['issue_type'], row['issue_type']),
        bad_start_frame=row['bad_start_frame'],
        bad_end_frame=row['bad_end_frame'],
        description=row['description'],
        reporter=row['reporter'],
        status=row['status'],
        status_label=FEEDBACK_STATUSES.get(row['status'], row['status']),
        train_run_id=row['train_run_id'] or None,
        metrics_before=_loads(row['metrics_before_json']),
        metrics_after=_loads(row['metrics_after_json']),
        resolution_note=row['resolution_note'] or '',
        triage_class=row.get('triage_class') or '',
        triage_evidence=_loads(row.get('triage_evidence_json')),
        triage_version=row.get('triage_version') or '',
        repair_revision_id=row.get('repair_revision_id'),
        created=row['created'],
        updated=row['updated'],
    )


def list_feedback(store, user, query=None):
    """List motion feedback items. Admins can view all; regular users view item feedback or their own."""
    query = query or {}
    is_admin = user.get('role') == 'admin'
    username = user.get('username', '')
    cid = query.get('collection_id', [''])[0].strip()
    iid = query.get('item_id', [''])[0].strip()
    robot = query.get('robot', [''])[0].strip()
    status = query.get('status', [''])[0].strip()
    mine = query.get('mine', ['0'])[0] in ('1', 'true', 'yes')
    try:
        offset = int(query.get('offset', ['0'])[0])
        limit = int(query.get('limit', ['50'])[0])
    except ValueError as exc:
        raise ValueError('无效分页参数') from exc
    if offset < 0 or not 1 <= limit <= MAX_PAGE_SIZE:
        raise ValueError('无效分页范围')

    clauses = []
    params = []
    if cid:
        _validate_id(cid, ID_RE, '公共集合编号')
        clauses.append('collection_id=?')
        params.append(cid)
    if iid:
        _validate_id(iid, ITEM_ID_RE, '动作条目编号')
        clauses.append('item_id=?')
        params.append(iid)
    if robot:
        if robot not in ('all', 'source'):
            _validate_id(robot, ROBOT_RE, '机器人型号')
        clauses.append('robot=?')
        params.append(robot)
    if status:
        if status not in FEEDBACK_STATUSES:
            raise ValueError('无效的反馈状态筛选')
        clauses.append('status=?')
        params.append(status)
    if mine or (not is_admin and not (cid and iid)):
        clauses.append('reporter=?')
        params.append(username)

    where_sql = ('WHERE ' + ' AND '.join(clauses)) if clauses else ''
    with closing(store.reviews()) as db:
        setup(db)
        db.row_factory = sqlite3.Row
        total = db.execute(f'SELECT COUNT(*) FROM public_collection_feedback {where_sql}', params).fetchone()[0]
        rows = db.execute(
            f'SELECT * FROM public_collection_feedback {where_sql} ORDER BY created DESC, feedback_id DESC LIMIT ? OFFSET ?',
            (*params, limit, offset),
        ).fetchall()
        summary = {k: 0 for k in FEEDBACK_STATUSES}
        sum_where = 'WHERE reporter=?' if (not is_admin and not (cid and iid)) else ''
        sum_params = (username,) if sum_where else ()
        for st, cnt in db.execute(
            f'SELECT status, COUNT(*) FROM public_collection_feedback {sum_where} GROUP BY status',
            sum_params,
        ).fetchall():
            if st in summary:
                summary[st] = cnt

    next_offset = offset + len(rows) if offset + len(rows) < total else None
    return dict(
        items=[_format_feedback_row(dict(r)) for r in rows],
        total=total,
        offset=offset,
        next_offset=next_offset,
        summary=summary,
        issue_types=ISSUE_TYPES,
        is_admin=is_admin,
    )


def _spawn_eido_feedback_worker(store_root, feedback_ids=None):
    """Best-effort asynchronous trigger of server-side EIDO feedback trainer & re-inference script."""
    trigger_path = storage_root(store_root) / 'eido_feedback.trigger'
    try:
        payload = {'at': time.time(), 'feedback_ids': feedback_ids or []}
        trigger_path.write_text(json.dumps(payload, ensure_ascii=False), encoding='utf-8')
    except OSError:
        pass
    worker_script = PROJECT / 'scripts' / 'eido_feedback_pipeline.py'
    if not worker_script.is_file():
        return False
    py_candidates = [
        PROJECT / '.retarget-venv' / 'bin' / 'python',
        Path('/home/jfc/miniconda3/envs/g2h/bin/python'),
    ]
    py_bin = next((str(p) for p in py_candidates if p.is_file()), None)
    if not py_bin:
        return False
    cmd = [py_bin, str(worker_script), '--root', str(Path(store_root).resolve()), 'process']
    if feedback_ids:
        cmd.extend(['--ids', ','.join(feedback_ids)])
    else:
        cmd.append('--pending')
    log_path = storage_root(store_root) / 'eido_feedback_worker.log'
    try:
        log_fd = open(log_path, 'ab')
        subprocess.Popen(
            cmd,
            stdout=log_fd,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
            close_fds=True,
        )
        log_fd.close()
        return True
    except OSError:
        return False


def mutate_feedback(store, user, value):
    """Submit motion issue feedback (all authenticated users) or manage/trigger EIDO retraining (admin)."""
    if not isinstance(value, dict):
        raise ValueError('无效请求体')
    action = value.get('action', 'submit')
    now = time.time()
    username = user.get('username') or 'user'
    is_admin = user.get('role') == 'admin'

    if action == 'submit':
        cid = _validate_id(str(value.get('collection_id', '')).strip(), ID_RE, '公共集合编号')
        iid = _validate_id(str(value.get('item_id', '')).strip(), ITEM_ID_RE, '动作条目编号')
        raw_robot = str(value.get('robot', '') or 'all').strip()
        if raw_robot not in ('', 'all', 'source'):
            _validate_id(raw_robot, ROBOT_RE, '机器人型号')
        robot = raw_robot or 'all'
        issue_type = str(value.get('issue_type', 'other') or 'other').strip()
        if issue_type not in ISSUE_TYPES:
            raise ValueError(f'不支持的问题类型: {issue_type}')
        description = str(value.get('description', '') or '').strip()
        if len(description) > 1000:
            raise ValueError('反馈说明最多 1000 个字符')

        start_f = value.get('bad_start_frame')
        end_f = value.get('bad_end_frame')
        if start_f in ('', None):
            start_f = None
        else:
            try:
                start_f = int(start_f)
            except (TypeError, ValueError) as exc:
                raise ValueError('起始帧号必须为非负整数') from exc
            if start_f < 0 or start_f > 100000:
                raise ValueError('起始帧号超出有效范围')
        if end_f in ('', None):
            end_f = None
        else:
            try:
                end_f = int(end_f)
            except (TypeError, ValueError) as exc:
                raise ValueError('结束帧号必须为非负整数') from exc
            if end_f < 0 or end_f > 100000:
                raise ValueError('结束帧号超出有效范围')
        if start_f is not None and end_f is not None and end_f < start_f:
            start_f, end_f = end_f, start_f

        seed = f'{cid}:{iid}:{robot}:{username}:{now}:{os.urandom(8).hex()}'
        fb_id = 'fb_' + hashlib.sha256(seed.encode('utf-8')).hexdigest()[:16]

        with closing(store.reviews()) as db, db:
            setup(db)
            col = _require_visible_collection(db, cid, user)
            db.row_factory = sqlite3.Row
            item_row = db.execute(
                'SELECT * FROM public_collection_items WHERE collection_id=? AND item_id=?',
                (cid, iid),
            ).fetchone()
            if item_row is None:
                raise PublicCollectionMissing('公共集合中不存在该动作')
            db.execute('BEGIN IMMEDIATE')
            db.execute(
                '''INSERT INTO public_collection_feedback(
                       feedback_id, collection_id, item_id, motion_id, item_title,
                       robot, issue_type, bad_start_frame, bad_end_frame, description,
                       reporter, status, train_run_id, metrics_before_json, metrics_after_json,
                       resolution_note, created, updated
                   ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)''',
                (
                    fb_id, cid, iid, item_row['motion_id'] or '', item_row['title'] or iid,
                    robot, issue_type, start_f, end_f, description,
                    username, 'pending', '', '{}', '{}', '', now, now,
                ),
            )
            db.execute(
                'INSERT INTO public_collection_events(actor,collection_id,item_id,robot,action,at) VALUES(?,?,?,?,?,?)',
                (username, cid, iid, robot, 'submit_feedback', now),
            )
            saved = dict(db.execute('SELECT * FROM public_collection_feedback WHERE feedback_id=?', (fb_id,)).fetchone())

        auto_run = bool(value.get('auto_process', True))
        worker_started = _spawn_eido_feedback_worker(store.root, [fb_id]) if auto_run else False
        return {
            'ok': True,
            'feedback': _format_feedback_row(saved),
            'collection_name': col['name'],
            'eido_worker_triggered': worker_started,
        }

    if not is_admin:
        raise Forbidden('仅管理员可执行反馈队列训练或状态变更操作')

    if action == 'trigger_eido':
        raw_ids = value.get('feedback_ids') or []
        if isinstance(raw_ids, str):
            raw_ids = [x.strip() for x in raw_ids.split(',') if x.strip()]
        if not isinstance(raw_ids, list) or len(raw_ids) > 50:
            raise ValueError('feedback_ids 最多指定 50 条反馈')
        fb_ids = [_validate_id(fid, FEEDBACK_ID_RE, '反馈编号') for fid in raw_ids]
        started = _spawn_eido_feedback_worker(store.root, fb_ids or None)
        return {'ok': True, 'triggered': started, 'feedback_ids': fb_ids}

    if action in ('dismiss', 'reopen'):
        fb_id = _validate_id(str(value.get('feedback_id', '')).strip(), FEEDBACK_ID_RE, '反馈编号')
        note = str(value.get('note', '') or '').strip()[:300]
        new_status = 'dismissed' if action == 'dismiss' else 'pending'
        with closing(store.reviews()) as db, db:
            setup(db)
            db.row_factory = sqlite3.Row
            db.execute('BEGIN IMMEDIATE')
            row = db.execute('SELECT * FROM public_collection_feedback WHERE feedback_id=?', (fb_id,)).fetchone()
            if row is None:
                raise PublicCollectionMissing('反馈记录不存在')
            db.execute(
                'UPDATE public_collection_feedback SET status=?, resolution_note=?, updated=? WHERE feedback_id=?',
                (new_status, note or row['resolution_note'], now, fb_id),
            )
            updated = dict(db.execute('SELECT * FROM public_collection_feedback WHERE feedback_id=?', (fb_id,)).fetchone())
        return {'ok': True, 'feedback': _format_feedback_row(updated)}

    raise ValueError('不支持的反馈操作')
