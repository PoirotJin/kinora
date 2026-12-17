#!/usr/bin/env python3
"""Server-side CLI for creating and batch-importing Kinora public collections.

Examples:
  # 1. Create a public collection
  python3 scripts/manage_public_collections.py --root /data/motionfarm create \
    --id amass_locomotion --name "AMASS · 基础运动集" \
    --source-dataset AMASS --license "AMASS Academic License" \
    --description "精选开源人体运动数据集与预计算多型号机器人重定向结果" \
    --tags locomotion,amass,open-source

  # 2. Batch-import source NPZs and pre-computed robot retarget NPZs from local directories
  python3 scripts/manage_public_collections.py --root /data/motionfarm import-dir \
    --collection amass_locomotion \
    --source-dir /mnt/datasets/amass_npz \
    --retarget-dir casbot02_23dof=/mnt/datasets/amass_retarget/casbot02_23dof \
    --retarget-dir unitree_g1_23dof=/mnt/datasets/amass_retarget/unitree_g1_23dof

  # 3. Publish existing farm motions and their completed retarget jobs
  python3 scripts/manage_public_collections.py --root /data/motionfarm publish-farm \
    --collection featured_demo --motions m00000001,m00000002 --robots casbot02_23dof,unitree_g1_23dof
"""
import argparse
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import sys
import time

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT = SCRIPT_DIR.parent
for path in (str(PROJECT), str(SCRIPT_DIR)):
    if path not in sys.path:
        sys.path.insert(0, path)

import numpy as np
import public_collections as pc

ADMIN_USER = {'username': 'cli-admin', 'role': 'admin'}


class _StoreAdapter:
    """Minimal store adapter compatible with public_collections functions."""

    def __init__(self, root):
        self.root = Path(root).resolve()
        self.path = self.root / 'review' / 'reviews.sqlite3'
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.assets = PROJECT / 'assets'

    def reviews(self):
        db = sqlite3.connect(self.path, timeout=15)
        db.execute('PRAGMA synchronous=FULL')
        return db

    def catalog(self):
        path = (self.root / 'prompts.sqlite3').resolve()
        return sqlite3.connect(path.as_uri() + '?mode=ro', uri=True, timeout=10)


def _slugify_item_id(stem):
    cleaned = re.sub(r'[^a-zA-Z0-9_.-]+', '_', stem).strip('._-')
    return (cleaned or 'item')[:96]


def _inspect_npz(path):
    """Extract (frames, fps, duration_s) from a source or retarget NPZ without failing on partial schemas."""
    frames = None
    fps = 30.0
    try:
        with np.load(path, allow_pickle=False) as archive:
            if 'fps' in archive.files:
                val = np.asarray(archive['fps']).reshape(-1)
                if val.size > 0 and np.isfinite(val[0]) and float(val[0]) > 0:
                    fps = float(val[0])
            for key in ('native_keypoints3d', 'keypoints3d', 'joints', 'qpos', 'dof_pos', 'root_pos', 'smpl_poses'):
                if key in archive.files:
                    arr = archive[key]
                    if arr.ndim >= 1 and len(arr) > 0:
                        frames = int(len(arr))
                        break
    except Exception:
        pass
    duration_s = round(frames / fps, 4) if frames and fps > 0 else None
    return frames, fps, duration_s


def _stage_file(src, dst, *, link=False):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if link:
        os.link(src, dst)
    else:
        tmp = dst.with_suffix(dst.suffix + '.tmp')
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)
    raw = dst.read_bytes()
    return hashlib.sha256(raw).hexdigest(), len(raw)


def cmd_create(args):
    store = _StoreAdapter(args.root)
    tags = [t.strip() for t in (args.tags or '').split(',') if t.strip()]
    payload = {
        'action': 'update_collection' if args.update else 'create_collection',
        'id': args.id,
        'name': args.name,
        'description': args.description or '',
        'source_dataset': args.source_dataset or '',
        'license': args.license or '',
        'tags': tags,
        'sort_order': args.sort_order,
        'published': not args.draft,
    }
    res = pc.mutate(store, None, ADMIN_USER, payload)
    print(json.dumps(res, ensure_ascii=False, indent=2))


def cmd_list(args):
    store = _StoreAdapter(args.root)
    res = pc.list_collections(store, ADMIN_USER, {'include_unpublished': ['1']})
    print(json.dumps(res, ensure_ascii=False, indent=2))


def cmd_delete(args):
    store = _StoreAdapter(args.root)
    res = pc.mutate(store, None, ADMIN_USER, {'action': 'delete_collection', 'id': args.id})
    if args.purge_files:
        folder = pc.storage_root(store.root) / args.id
        if folder.is_dir():
            shutil.rmtree(folder)
            res['purged_files'] = str(folder)
    print(json.dumps(res, ensure_ascii=False, indent=2))


def _load_manifest(path):
    if not path:
        return {}
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    if isinstance(data, list):
        return {str(entry['item_id']): entry for entry in data if isinstance(entry, dict) and entry.get('item_id')}
    if isinstance(data, dict):
        if 'items' in data and isinstance(data['items'], list):
            return {str(entry['item_id']): entry for entry in data['items'] if isinstance(entry, dict) and entry.get('item_id')}
        return data
    raise ValueError('manifest.json 格式须为对象或包含 item_id 的数组')


def cmd_import_dir(args):
    store = _StoreAdapter(args.root)
    cid = args.collection
    pc._validate_id(cid, pc.ID_RE, '公共集合编号')
    manifest = _load_manifest(args.manifest)
    base_storage = pc.storage_root(store.root)

    retarget_dirs = {}
    for spec in (args.retarget_dir or []):
        if '=' not in spec:
            raise ValueError(f'--retarget-dir 格式须为 <robot>=<dir>，收到：{spec}')
        robot, folder = spec.split('=', 1)
        pc._validate_id(robot, pc.ROBOT_RE, '机器人型号')
        folder_path = Path(folder).resolve()
        if not folder_path.is_dir():
            raise ValueError(f'重定向目录不存在：{folder_path}')
        retarget_dirs[robot] = {p.stem: p for p in sorted(folder_path.rglob('*.npz'))}

    source_files = {}
    if args.source_dir:
        src_dir = Path(args.source_dir).resolve()
        if not src_dir.is_dir():
            raise ValueError(f'源动作目录不存在：{src_dir}')
        for p in sorted(src_dir.rglob('*.npz')):
            rel = p.relative_to(src_dir)
            stem_key = str(rel.with_suffix('')).replace(os.sep, '_') if len(rel.parts) > 1 else p.stem
            source_files[stem_key] = (p, p.stem, rel.parent.as_posix() if len(rel.parts) > 1 else '')

    # Also include items that only exist in retarget dirs if no source_dir is given
    all_keys = list(source_files.keys())
    if not source_files:
        seen = set()
        for rmap in retarget_dirs.values():
            for stem in rmap:
                if stem not in seen:
                    seen.add(stem)
                    all_keys.append(stem)

    if not all_keys:
        raise ValueError('未在指定目录中找到任何 .npz 文件')

    imported_items = 0
    imported_retargets = 0
    for idx, key in enumerate(all_keys):
        item_id = _slugify_item_id(key)
        src_entry = source_files.get(key)
        meta_entry = manifest.get(item_id) or manifest.get(key) or {}
        raw_stem = src_entry[1] if src_entry else key
        default_category = src_entry[2] if src_entry else ''

        source_relpath = ''
        source_sha = ''
        source_bytes = 0
        frames, fps, duration_s = None, 30.0, None

        if src_entry:
            src_path = src_entry[0]
            rel = f'{cid}/source/{item_id}.npz'
            dst = base_storage / rel
            source_sha, source_bytes = _stage_file(src_path, dst, link=args.link)
            source_relpath = rel
            frames, fps, duration_s = _inspect_npz(dst)

            # Optional sidecar <stem>.json metadata
            sidecar = src_path.with_suffix('.json')
            if sidecar.is_file():
                try:
                    sidecar_data = json.loads(sidecar.read_text(encoding='utf-8'))
                    if isinstance(sidecar_data, dict):
                        meta_entry = {**sidecar_data, **meta_entry}
                except ValueError:
                    pass

        title = str(meta_entry.get('title') or meta_entry.get('text') or raw_stem.replace('_', ' ')).strip()
        category = str(meta_entry.get('category') or args.category or default_category).strip()
        extra_meta = {k: v for k, v in meta_entry.items() if k not in ('item_id', 'title', 'text', 'category', 'sort_order')}

        # Insert item directly if standalone (even without source if retarget-only)
        now = time.time()
        with closing(store.reviews()) as db, db:
            pc.setup(db)
            db.execute('BEGIN IMMEDIATE')
            if not db.execute('SELECT 1 FROM public_collections WHERE id=?', (cid,)).fetchone():
                raise pc.PublicCollectionMissing(f'公共集合 {cid} 不存在，请先用 create 创建')
            db.execute(
                '''INSERT INTO public_collection_items
                   (collection_id, item_id, motion_id, title, category, duration_s, fps, frames,
                    source_relpath, source_sha256, source_bytes, metadata_json, sort_order, created, updated)
                   VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                   ON CONFLICT(collection_id, item_id) DO UPDATE SET
                    title=excluded.title, category=excluded.category,
                    duration_s=COALESCE(excluded.duration_s, public_collection_items.duration_s),
                    fps=excluded.fps, frames=COALESCE(excluded.frames, public_collection_items.frames),
                    source_relpath=CASE WHEN excluded.source_relpath!='' THEN excluded.source_relpath ELSE public_collection_items.source_relpath END,
                    source_sha256=CASE WHEN excluded.source_sha256!='' THEN excluded.source_sha256 ELSE public_collection_items.source_sha256 END,
                    source_bytes=CASE WHEN excluded.source_bytes>0 THEN excluded.source_bytes ELSE public_collection_items.source_bytes END,
                    metadata_json=excluded.metadata_json, sort_order=excluded.sort_order, updated=excluded.updated''',
                (cid, item_id, None, title[:200], category[:100], duration_s, fps, frames,
                 source_relpath, source_sha, source_bytes,
                 json.dumps(extra_meta, ensure_ascii=False), int(meta_entry.get('sort_order', idx)), now, now),
            )
            db.execute('UPDATE public_collections SET updated=? WHERE id=?', (now, cid))
        imported_items += 1

        for robot, rmap in retarget_dirs.items():
            r_src = rmap.get(raw_stem) or rmap.get(item_id) or rmap.get(key)
            if r_src is None:
                continue
            r_rel = f'{cid}/retarget/{robot}/{item_id}.npz'
            r_dst = base_storage / r_rel
            r_sha, r_bytes = _stage_file(r_src, r_dst, link=args.link)
            r_frames, r_fps, _ = _inspect_npz(r_dst)
            pc.mutate(store, None, ADMIN_USER, {
                'action': 'attach_retarget',
                'collection_id': cid,
                'item_id': item_id,
                'robot': robot,
                'result_relpath': r_rel,
                'result_sha256': r_sha,
                'result_bytes': r_bytes,
                'frames': r_frames,
                'fps': r_fps,
                'verified': True,
            })
            imported_retargets += 1

    print(json.dumps({
        'ok': True,
        'collection_id': cid,
        'imported_items': imported_items,
        'imported_retargets': imported_retargets,
    }, ensure_ascii=False, indent=2))


def cmd_publish_farm(args):
    from review_retarget import Retarget
    from review_server import ReviewStore

    store = ReviewStore(args.root, PROJECT / 'assets')
    retarget = Retarget(args.root)
    cid = args.collection
    motion_ids = [m.strip() for m in args.motions.split(',') if m.strip()]
    robots = [r.strip() for r in (args.robots or '').split(',') if r.strip()]
    published_items = 0
    attached_retargets = 0

    for idx, mid in enumerate(motion_ids):
        pc.mutate(store, retarget, ADMIN_USER, {
            'action': 'add_item',
            'collection_id': cid,
            'item_id': mid,
            'motion_id': mid,
            'category': args.category or '',
            'sort_order': idx,
        })
        published_items += 1

        if robots:
            with closing(retarget.db()) as rdb:
                for robot in robots:
                    row = rdb.execute(
                        "SELECT id FROM jobs WHERE motion_id=? AND robot=? AND status='done' ORDER BY created DESC LIMIT 1",
                        (mid, robot),
                    ).fetchone()
                    if row is None:
                        continue
                    pc.mutate(store, retarget, ADMIN_USER, {
                        'action': 'attach_retarget',
                        'collection_id': cid,
                        'item_id': mid,
                        'robot': robot,
                        'job_id': row['id'],
                    })
                    attached_retargets += 1

    print(json.dumps({
        'ok': True,
        'collection_id': cid,
        'published_items': published_items,
        'attached_retargets': attached_retargets,
    }, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description='Manage Kinora public collections (open-source datasets & retargets).')
    parser.add_argument('--root', required=True, help='MotionFarm/Kinora data root directory')
    sub = parser.add_subparsers(dest='command', required=True)

    p_create = sub.add_parser('create', help='Create or update a public collection')
    p_create.add_argument('--id', required=True)
    p_create.add_argument('--name', required=True)
    p_create.add_argument('--description', default='')
    p_create.add_argument('--source-dataset', default='')
    p_create.add_argument('--license', default='')
    p_create.add_argument('--tags', default='')
    p_create.add_argument('--sort-order', type=int, default=0)
    p_create.add_argument('--draft', action='store_true')
    p_create.add_argument('--update', action='store_true')
    p_create.set_defaults(func=cmd_create)

    p_list = sub.add_parser('list', help='List all public collections')
    p_list.set_defaults(func=cmd_list)

    p_delete = sub.add_parser('delete', help='Delete a public collection')
    p_delete.add_argument('--id', required=True)
    p_delete.add_argument('--purge-files', action='store_true')
    p_delete.set_defaults(func=cmd_delete)

    p_import = sub.add_parser('import-dir', help='Batch-import source NPZs and robot retarget NPZs')
    p_import.add_argument('--collection', required=True)
    p_import.add_argument('--source-dir', default='')
    p_import.add_argument('--retarget-dir', action='append', default=[], help='Format: <robot>=<dir>, repeatable')
    p_import.add_argument('--manifest', default='', help='Optional JSON manifest with titles/categories/metadata')
    p_import.add_argument('--category', default='')
    p_import.add_argument('--link', action='store_true', help='Hard-link instead of copying files')
    p_import.set_defaults(func=cmd_import_dir)

    p_pub = sub.add_parser('publish-farm', help='Publish existing farm motion IDs and their latest done retarget jobs')
    p_pub.add_argument('--collection', required=True)
    p_pub.add_argument('--motions', required=True, help='Comma-separated motion IDs')
    p_pub.add_argument('--robots', default='', help='Comma-separated robot IDs to auto-attach')
    p_pub.add_argument('--category', default='')
    p_pub.set_defaults(func=cmd_publish_farm)

    args = parser.parse_args()
    args.func(args)


if __name__ == '__main__':
    main()
