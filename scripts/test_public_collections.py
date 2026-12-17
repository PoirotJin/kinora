"""Tests for public collections: visibility, CLI import, 3D preview, single & batch downloads, and route/nginx contracts."""
import io
import json
from pathlib import Path
import sqlite3
import struct
import subprocess
import sys
import zipfile

import numpy as np
import pytest

PROJECT = Path(__file__).resolve().parents[1]
SCRIPTS = PROJECT / 'scripts'
for p in (str(PROJECT), str(SCRIPTS)):
    if p not in sys.path:
        sys.path.insert(0, p)

import public_collections as pc
from review_access import Forbidden, allowed
from review_routes import download_route_allowed, verify_nginx_contract


class FakeStore:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.path = self.root / 'review' / 'reviews.sqlite3'
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.assets = PROJECT / 'assets'

    def reviews(self):
        return sqlite3.connect(self.path, timeout=10)


def _write_source_npz(path, frames=15, fps=30.0):
    joints = np.zeros((frames, 22, 3), dtype=np.float32)
    joints[:, :, 1] = 1.0
    transl = np.linspace(0.0, 1.0, frames * 3, dtype=np.float32).reshape(frames, 3)
    np.savez_compressed(path, native_keypoints3d=joints, native_transl=transl, fps=np.array(fps, dtype=np.float32))


def _write_retarget_npz(path, frames=15, fps=30.0, dof=23):
    qpos = np.zeros((frames, 7 + dof), dtype=np.float32)
    np.savez_compressed(path, qpos=qpos, fps=np.array(fps, dtype=np.float32))


def test_public_collection_lifecycle_visibility_and_downloads(tmp_path):
    store = FakeStore(tmp_path)
    admin = {'username': 'root', 'role': 'admin'}
    alice = {'username': 'alice', 'role': 'user'}

    # Normal user cannot create or mutate public collections
    with pytest.raises(Forbidden):
        pc.mutate(store, None, alice, {'action': 'create_collection', 'id': 'amass', 'name': 'AMASS'})

    # Admin creates one published and one draft collection
    pc.mutate(store, None, admin, {
        'action': 'create_collection',
        'id': 'amass_locomotion',
        'name': 'AMASS · Locomotion',
        'source_dataset': 'AMASS',
        'license': 'AMASS Academic',
        'description': 'Open-source locomotion motions with robot retargets',
        'tags': ['amass', 'locomotion'],
        'published': True,
    })
    pc.mutate(store, None, admin, {
        'action': 'create_collection',
        'id': 'draft_set',
        'name': 'Internal Draft',
        'published': False,
    })

    # Normal user only sees published collections
    user_list = pc.list_collections(store, alice)
    assert [c['id'] for c in user_list['collections']] == ['amass_locomotion']

    admin_list = pc.list_collections(store, admin, {'include_unpublished': ['1']})
    assert {c['id'] for c in admin_list['collections']} == {'amass_locomotion', 'draft_set'}

    with pytest.raises(pc.PublicCollectionMissing):
        pc.get_collection(store, alice, {'id': ['draft_set']})

    # Use CLI import-dir to batch-import source NPZs + 2 robot retarget dirs
    src_dir = tmp_path / 'raw_amass'
    rt_casbot = tmp_path / 'rt_casbot'
    rt_g1 = tmp_path / 'rt_g1'
    (src_dir / 'walk').mkdir(parents=True)
    rt_casbot.mkdir()
    rt_g1.mkdir()

    _write_source_npz(src_dir / 'walk' / 'walk_01.npz', frames=20, fps=30.0)
    _write_source_npz(src_dir / 'walk' / 'run_02.npz', frames=30, fps=30.0)
    _write_retarget_npz(rt_casbot / 'walk_01.npz', frames=20, dof=23)
    _write_retarget_npz(rt_casbot / 'run_02.npz', frames=30, dof=23)
    _write_retarget_npz(rt_g1 / 'walk_01.npz', frames=20, dof=23)

    res = subprocess.run(
        [
            sys.executable, str(SCRIPTS / 'manage_public_collections.py'),
            '--root', str(tmp_path),
            'import-dir',
            '--collection', 'amass_locomotion',
            '--source-dir', str(src_dir),
            '--retarget-dir', f'casbot02_23dof={rt_casbot}',
            '--retarget-dir', f'unitree_g1_23dof={rt_g1}',
        ],
        check=True, capture_output=True, text=True,
    )
    summary = json.loads(res.stdout)
    assert summary['imported_items'] == 2
    assert summary['imported_retargets'] == 3

    # Query collection as regular user
    page = pc.get_collection(store, alice, {'id': ['amass_locomotion']})
    assert page['total'] == 2
    assert page['categories'] == ['walk']
    assert {r['id'] for r in page['available_robots']} == {'casbot02_23dof', 'unitree_g1_23dof'}

    # Filter by robot
    g1_page = pc.get_collection(store, alice, {'id': ['amass_locomotion'], 'robot': ['unitree_g1_23dof']})
    assert g1_page['total'] == 1
    assert g1_page['items'][0]['item_id'] == 'walk_walk_01'

    # Source 3D binary preview works and returns MFPRV001 format
    wire = pc.preview_source(store, alice, {'collection_id': ['amass_locomotion'], 'item_id': ['walk_walk_01']})
    assert wire[:8] == b'MFPRV001'
    header_len = struct.unpack('<I', wire[8:12])[0]
    meta = json.loads(wire[12:12 + header_len].decode())
    assert meta['frames'] == 20
    assert meta['joint_count'] == 22

    # Single downloads: source + retarget
    src_bytes, src_name = pc.download_single(store, None, alice, {
        'collection_id': ['amass_locomotion'], 'item_id': ['walk_walk_01'], 'kind': ['source'],
    })
    assert src_name == 'amass_locomotion-walk_walk_01-source.npz'
    assert len(src_bytes) > 0

    rt_bytes, rt_name = pc.download_single(store, None, alice, {
        'collection_id': ['amass_locomotion'], 'item_id': ['walk_walk_01'],
        'kind': ['retarget'], 'robot': ['casbot02_23dof'],
    })
    assert rt_name == 'amass_locomotion-walk_walk_01-casbot02_23dof.npz'
    assert len(rt_bytes) > 0

    # Batch download ZIP: both source and all robots
    zip_bytes, zip_name = pc.batch_download(store, None, alice, {
        'collection_id': ['amass_locomotion'],
        'items': ['walk_walk_01,walk_run_02'],
        'include_source': ['1'],
        'robots': ['all'],
    })
    assert zip_name == 'kinora-public-amass_locomotion.zip'
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        names = set(zf.namelist())
        assert 'manifest.json' in names
        assert 'README.txt' in names
        assert 'source/walk_walk_01.npz' in names
        assert 'source/walk_run_02.npz' in names
        assert 'retarget/casbot02_23dof/walk_walk_01.npz' in names
        assert 'retarget/casbot02_23dof/walk_run_02.npz' in names
        assert 'retarget/unitree_g1_23dof/walk_walk_01.npz' in names
        manifest = json.loads(zf.read('manifest.json'))
        assert manifest['truncated'] is False
        assert len(manifest['entries']) == 2

    # Batch download ZIP: retarget-only for one robot via collection slice
    rt_only_bytes, _ = pc.batch_download(store, None, alice, {
        'collection_id': ['amass_locomotion'],
        'include_source': ['0'],
        'robots': ['unitree_g1_23dof'],
        'offset': ['0'],
        'limit': ['50'],
    })
    with zipfile.ZipFile(io.BytesIO(rt_only_bytes)) as zf:
        names = set(zf.namelist())
        assert not any(n.startswith('source/') for n in names)
        assert 'retarget/unitree_g1_23dof/walk_walk_01.npz' in names
        assert not any('casbot02_23dof' in n for n in names)


def test_path_traversal_rejected(tmp_path):
    store = FakeStore(tmp_path)
    admin = {'username': 'root', 'role': 'admin'}
    pc.mutate(store, None, admin, {'action': 'create_collection', 'id': 'safe', 'name': 'Safe'})
    with pytest.raises(ValueError):
        pc.mutate(store, None, admin, {
            'action': 'add_item',
            'collection_id': 'safe',
            'item_id': 'evil',
            'source_relpath': '../../etc/passwd',
        })


def test_routes_access_and_nginx_contract():
    user = {'username': 'alice', 'role': 'user'}
    admin = {'username': 'root', 'role': 'admin'}
    assert allowed(user, '/api/library/public-collections', False) is True
    assert allowed(user, '/api/library/public-collections', True) is False
    assert allowed(admin, '/api/library/public-collections', True) is True
    assert allowed(user, '/api/library/public-collections/preview.bin', False) is True
    assert allowed(user, '/api/library/public-collections/retarget-preview', False) is True
    assert allowed(user, '/api/library/public-collections/download', False) is True
    assert allowed(user, '/api/library/public-collections/batch-download', False) is True

    assert download_route_allowed('/api/library/public-collections/download') is True
    assert download_route_allowed('/api/library/public-collections/batch-download') is True

    nginx_text = (PROJECT / 'deploy' / 'nginx.conf').read_text(encoding='utf-8')
    violations = verify_nginx_contract(nginx_text)
    assert violations == [], f'Nginx contract violations: {violations}'
