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


def test_bilingual_semantic_search_and_batch_download(tmp_path):
    store = FakeStore(tmp_path)
    admin = {'username': 'root', 'role': 'admin'}
    alice = {'username': 'alice', 'role': 'user'}

    pc.mutate(store, None, admin, {'action': 'create_collection', 'id': 'amass_cmu', 'name': 'AMASS · CMU', 'source_dataset': 'AMASS / CMU'})
    base = pc.storage_root(tmp_path) / 'amass_cmu'
    (base / 'source').mkdir(parents=True)
    (base / 'retarget' / 'casbot02_27dof').mkdir(parents=True)

    samples = [
        ('s_stairs', 'A person climbing stairs steadily up a staircase', 'stair_climbing'),
        ('s_stairs_dance', 'A person climbing stairs while dancing and jumping', 'stair_climbing'),
        ('s_walk_fwd', 'A person walking forward in a straight line', 'walking'),
        ('s_walk_bwd', 'A person walking backward slowly', 'walking'),
    ]
    for iid, title, cat in samples:
        _write_source_npz(base / 'source' / f'{iid}.npz')
        _write_retarget_npz(base / 'retarget' / 'casbot02_27dof' / f'{iid}.npz', dof=27)
        pc.mutate(store, None, admin, {
            'action': 'add_item', 'collection_id': 'amass_cmu', 'item_id': iid,
            'title': title, 'category': cat, 'source_relpath': f'amass_cmu/source/{iid}.npz',
        })
        pc.mutate(store, None, admin, {
            'action': 'attach_retarget', 'collection_id': 'amass_cmu', 'item_id': iid,
            'robot': 'casbot02_27dof', 'result_relpath': f'amass_cmu/retarget/casbot02_27dof/{iid}.npz',
        })

    # 纯走楼梯 -> excludes the compound dancing/jumping clip
    res_stairs = pc.semantic_search(store, alice, {'q': ['纯走楼梯']})
    assert [it['item_id'] for it in res_stairs['items']] == ['s_stairs']

    # 向前走 -> matches forward walk, excludes backward walk
    res_fwd = pc.semantic_search(store, alice, {'q': ['向前走']})
    assert [it['item_id'] for it in res_fwd['items']] == ['s_walk_fwd']

    # 向后走 -> matches backward walk
    res_bwd = pc.semantic_search(store, alice, {'q': ['向后走'], 'robot': ['casbot02_27dof']})
    assert [it['item_id'] for it in res_bwd['items']] == ['s_walk_bwd']

    # Semantic batch download ZIP
    zbytes, zname = pc.semantic_batch_download(store, None, alice, {
        'q': ['向后走'], 'include_source': ['1'], 'robots': ['casbot02_27dof'],
    })
    assert zname.endswith('.zip')
    with zipfile.ZipFile(io.BytesIO(zbytes)) as zf:
        names = set(zf.namelist())
        assert 'source/amass_cmu__s_walk_bwd.npz' in names
        assert 'retarget/casbot02_27dof/amass_cmu__s_walk_bwd.npz' in names
        assert 'manifest.json' in names


def test_bilingual_fuzzy_in_collection_qwen_flash_and_feedback(tmp_path, monkeypatch):
    monkeypatch.setenv('KINORA_DISABLE_QWEN_SEARCH', '1')
    store = FakeStore(tmp_path)
    admin = {'username': 'root', 'role': 'admin'}
    alice = {'username': 'alice', 'role': 'user'}
    bob = {'username': 'bob', 'role': 'user'}

    assert allowed(alice, '/api/library/public-collections/feedback', False) is True
    assert allowed(alice, '/api/library/public-collections/feedback', True) is True

    pc.mutate(store, None, admin, {'action': 'create_collection', 'id': 'bandai', 'name': 'BANDAI', 'source_dataset': 'BANDAI'})
    base = pc.storage_root(tmp_path) / 'bandai' / 'source'
    base.mkdir(parents=True)
    clips = [
        ('bow_01', 'A person bows politely forward in a timid and hesitant style in place.', 'conversational_gesture'),
        ('wave_02', 'A person waves goodbye with one hand in a sad and downcast style in place.', 'conversational_gesture'),
        ('chair_03', 'In a furnished indoor room, a person performs: Right hand wipes the chair.', 'scene_interaction'),
    ]
    for iid, title, cat in clips:
        _write_source_npz(base / f'{iid}.npz')
        pc.mutate(store, None, admin, {
            'action': 'add_item', 'collection_id': 'bandai', 'item_id': iid,
            'title': title, 'category': cat, 'source_relpath': f'bandai/source/{iid}.npz',
        })

    # Chinese compound query matches English stylized caption inside get_collection
    r_bow = pc.get_collection(store, alice, {'id': ['bandai'], 'q': ['礼貌鞠躬']})
    assert [it['item_id'] for it in r_bow['items']] == ['bow_01']

    # English inflection + 1-edit typo fuzzy match ("bowing timd")
    r_fuzzy = pc.get_collection(store, alice, {'id': ['bandai'], 'q': ['bowing timd']})
    assert [it['item_id'] for it in r_fuzzy['items']] == ['bow_01']

    # Chinese object + action ("擦椅子")
    r_chair = pc.get_collection(store, alice, {'id': ['bandai'], 'q': ['擦椅子']})
    assert [it['item_id'] for it in r_chair['items']] == ['chair_03']

    # Qwen Flash semantic expansion plan
    monkeypatch.setattr(pc, '_expand_query_with_qwen_flash', lambda q, store_root=None, user=None: {
        'model': 'qwen3.8-flash',
        'must_groups': [['goodbye', 'farewell', 'wave', 'waves', '道别'], ['downcast', 'sad', 'gloomy', '垂头丧气']],
        'boost_terms': ['one hand'],
        'exclude_terms': ['happy'],
        'categories': ['conversational_gesture'],
        'pure': False,
    })
    r_qwen = pc.get_collection(store, alice, {'id': ['bandai'], 'q': ['垂头丧气挥手道别']})
    assert r_qwen['search_backend'] == 'qwen:qwen3.8-flash'
    assert [it['item_id'] for it in r_qwen['items']] == ['wave_02']

    # Submit feedback as regular user
    fb_res = pc.mutate_feedback(store, alice, {
        'action': 'submit',
        'collection_id': 'bandai',
        'item_id': 'bow_01',
        'robot': 'casbot02_27dof',
        'issue_type': 'foot_slip',
        'bad_start_frame': 15,
        'bad_end_frame': 45,
        'description': '鞠躬时左脚轻微打滑',
        'auto_process': False,
    })
    assert fb_res['ok'] is True
    fb_id = fb_res['feedback']['feedback_id']
    assert fb_id.startswith('fb_')

    # Item reflects pending feedback badge count
    col_after = pc.get_collection(store, alice, {'id': ['bandai']})
    bow_item = next(it for it in col_after['items'] if it['item_id'] == 'bow_01')
    assert bow_item['feedback_count'] == 1
    assert bow_item['feedback_pending'] == 1

    # Bob only sees his own feedback in global list, while admin sees all
    assert pc.list_feedback(store, bob, {})['total'] == 0
    assert pc.list_feedback(store, alice, {})['total'] == 1
    admin_list = pc.list_feedback(store, admin, {'status': ['pending']})
    assert admin_list['total'] == 1
    assert admin_list['items'][0]['feedback_id'] == fb_id

    # Non-admin cannot dismiss
    with pytest.raises(Forbidden):
        pc.mutate_feedback(store, bob, {'action': 'dismiss', 'feedback_id': fb_id})
    dismissed = pc.mutate_feedback(store, admin, {'action': 'dismiss', 'feedback_id': fb_id, 'note': '已归档'})
    assert dismissed['feedback']['status'] == 'dismissed'

