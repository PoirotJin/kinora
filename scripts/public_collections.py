"""Public collections: shared open-source motion datasets and pre-computed robot retargets.

Visible to all authenticated users (read/preview/download/batch-download);
managed exclusively by admins via HTTP API or server-side CLI.
"""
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
import time
import zipfile
import zlib

from review_access import Forbidden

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
            created_by TEXT NOT NULL DEFAULT 'admin'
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
            PRIMARY KEY(collection_id, item_id, robot)
        );
        CREATE INDEX IF NOT EXISTS public_retargets_robot
            ON public_collection_retargets(collection_id, robot, item_id);
        CREATE TABLE IF NOT EXISTS public_collection_events(
            id INTEGER PRIMARY KEY,
            actor TEXT NOT NULL,
            collection_id TEXT NOT NULL,
            item_id TEXT,
            robot TEXT,
            action TEXT NOT NULL,
            at REAL NOT NULL
        );
    ''')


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


def _format_collection(row, stats):
    try:
        tags = json.loads(row.get('tags_json') or '[]')
        if not isinstance(tags, list):
            tags = []
    except ValueError:
        tags = []
    robots = sorted(stats.get('robots', set()))
    return dict(
        id=row['id'],
        name=row['name'],
        description=row['description'],
        source_dataset=row['source_dataset'],
        license=row['license'],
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
        for cid, robot, count in db.execute(
            'SELECT collection_id, robot, COUNT(*) FROM public_collection_retargets GROUP BY collection_id, robot'
        ).fetchall():
            entry = stats.setdefault(cid, {'item_count': 0, 'retarget_count': 0, 'robots': set()})
            entry['retarget_count'] += count
            entry['robots'].add(robot)
    collections = [_format_collection(dict(r), stats.get(r['id'], {})) for r in rows]
    return {'collections': collections}


def get_collection(store, user, query):
    cid = query.get('id', [''])[0]
    q = query.get('q', [''])[0].strip().casefold()
    category = query.get('category', [''])[0].strip()
    robot_filter = query.get('robot', [''])[0].strip()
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
        db.row_factory = sqlite3.Row
        all_items = db.execute(
            'SELECT * FROM public_collection_items WHERE collection_id=? ORDER BY sort_order ASC, item_id ASC',
            (cid,),
        ).fetchall()
        all_retargets = db.execute(
            'SELECT * FROM public_collection_retargets WHERE collection_id=? ORDER BY robot ASC',
            (cid,),
        ).fetchall()

    retargets_by_item = {}
    all_robots = set()
    for rt in all_retargets:
        all_robots.add(rt['robot'])
        info = _robot_info(rt['robot'])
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
        ))

    categories = sorted({r['category'] for r in all_items if r['category']})
    tokens = q.split() if q else []
    filtered = []
    for row in all_items:
        item_retargets = retargets_by_item.get(row['item_id'], [])
        if category and row['category'] != category:
            continue
        if robot_filter and not any(rt['robot'] == robot_filter for rt in item_retargets):
            continue
        if tokens:
            haystack = f"{row['title']} {row['item_id']} {row['category']} {row['motion_id'] or ''}".casefold()
            if not all(t in haystack for t in tokens):
                continue
        filtered.append((row, item_retargets))

    total = len(filtered)
    page_rows = filtered[offset:offset + limit]
    next_offset = offset + len(page_rows) if offset + len(page_rows) < total else None

    items = []
    for row, item_retargets in page_rows:
        try:
            meta = json.loads(row['metadata_json'] or '{}')
            if not isinstance(meta, dict):
                meta = {}
        except ValueError:
            meta = {}
        items.append(dict(
            collection_id=cid,
            item_id=row['item_id'],
            motion_id=row['motion_id'] or None,
            title=row['title'],
            category=row['category'],
            duration_s=row['duration_s'],
            fps=row['fps'],
            frames=row['frames'],
            has_source=bool(row['motion_id'] or row['source_relpath']),
            source_bytes=row['source_bytes'],
            metadata=meta,
            retargets=item_retargets,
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
        available_robots=[_robot_info(r) for r in sorted(all_robots)],
    )


def _get_item_row(store, cid, item_id, user):
    _validate_id(item_id, ITEM_ID_RE, '动作条目编号')
    with closing(store.reviews()) as db:
        setup(db)
        col = _require_visible_collection(db, cid, user)
        db.row_factory = sqlite3.Row
        row = db.execute(
            'SELECT * FROM public_collection_items WHERE collection_id=? AND item_id=?',
            (cid, item_id),
        ).fetchone()
    if row is None:
        raise PublicCollectionMissing('公共集合中不存在该动作')
    return col, dict(row)


def _get_retarget_row(store, cid, item_id, robot, user):
    _validate_id(item_id, ITEM_ID_RE, '动作条目编号')
    _validate_id(robot, ROBOT_RE, '机器人型号')
    with closing(store.reviews()) as db:
        setup(db)
        col = _require_visible_collection(db, cid, user)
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
    _, item = _get_item_row(store, cid, item_id, user)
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
    _, rt = _get_retarget_row(store, cid, item_id, robot, user)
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
    if kind not in ('source', 'retarget'):
        raise ValueError('无效的下载类型')
    if kind == 'source':
        _, item = _get_item_row(store, cid, item_id, user)
        raw = _read_source_bytes(store, item, user)
        filename = f'{cid}-{item_id}-source.npz'
        return raw, filename
    robot = query.get('robot', [''])[0]
    _, rt = _get_retarget_row(store, cid, item_id, robot, user)
    raw = _read_retarget_bytes(store, retarget, rt)
    filename = f'{cid}-{item_id}-{robot}.npz'
    return raw, filename


def batch_download(store, retarget, user, query):
    """Build a bounded ZIP archive of selected items (or a collection slice) with source and/or robot retargets."""
    cid = query.get('collection_id', [''])[0]
    raw_items = query.get('items', [''])[0].strip()
    include_source = query.get('include_source', ['1'])[0] in ('1', 'true', 'yes')
    raw_robots = query.get('robots', ['all'])[0].strip()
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
                        }
                except (Forbidden, *SOURCE_READ_ERRORS) as exc:
                    entry['retargets'][robot] = {'status': 'unavailable', 'reason': str(exc)}

            entries.append(entry)

        manifest = dict(
            schema_version=1,
            collection_id=cid,
            name=col['name'],
            source_dataset=col['source_dataset'],
            license=col['license'],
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
        with closing(store.reviews()) as db, db:
            setup(db)
            db.execute('BEGIN IMMEDIATE')
            exists = db.execute('SELECT 1 FROM public_collections WHERE id=?', (cid,)).fetchone()
            if action == 'create_collection' and exists:
                raise ValueError('公共集合编号已存在')
            if action == 'update_collection' and not exists:
                raise PublicCollectionMissing('公共集合不存在')
            if exists:
                db.execute(
                    'UPDATE public_collections SET name=?, description=?, source_dataset=?, license=?, '
                    'tags_json=?, sort_order=?, published=?, updated=? WHERE id=?',
                    (name, description, source_dataset, license_text,
                     json.dumps(tags, ensure_ascii=False), sort_order, published, now, cid),
                )
            else:
                db.execute(
                    'INSERT INTO public_collections VALUES(?,?,?,?,?,?,?,?,?,?,?)',
                    (cid, name, description, source_dataset, license_text,
                     json.dumps(tags, ensure_ascii=False), sort_order, published, now, now, actor),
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
            if not db.execute('SELECT 1 FROM public_collection_items WHERE collection_id=? AND item_id=?', (cid, item_id)).fetchone():
                raise PublicCollectionMissing('公共集合中不存在该动作条目')
            db.execute(
                '''INSERT INTO public_collection_retargets
                   (collection_id, item_id, robot, job_id, result_relpath, result_sha256,
                    result_bytes, frames, fps, verified, note, created, updated)
                   VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)
                   ON CONFLICT(collection_id, item_id, robot) DO UPDATE SET
                    job_id=excluded.job_id, result_relpath=excluded.result_relpath,
                    result_sha256=excluded.result_sha256, result_bytes=excluded.result_bytes,
                    frames=excluded.frames, fps=excluded.fps, verified=excluded.verified,
                    note=excluded.note, updated=excluded.updated''',
                (cid, item_id, robot, job_id, result_relpath, result_sha256,
                 result_bytes, frames, fps, verified, note, now, now),
            )
            db.execute('UPDATE public_collections SET updated=? WHERE id=?', (now, cid))
            db.execute(
                'INSERT INTO public_collection_events(actor,collection_id,item_id,robot,action,at) VALUES(?,?,?,?,?,?)',
                (actor, cid, item_id, robot, action, now),
            )
        return {'ok': True, 'collection_id': cid, 'item_id': item_id, 'robot': robot}

    if action == 'remove_retarget':
        cid = _validate_id(value.get('collection_id', ''), ID_RE, '公共集合编号')
        item_id = _validate_id(value.get('item_id', ''), ITEM_ID_RE, '动作条目编号')
        robot = _validate_id(value.get('robot', ''), ROBOT_RE, '机器人型号')
        with closing(store.reviews()) as db, db:
            setup(db)
            db.execute('BEGIN IMMEDIATE')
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
