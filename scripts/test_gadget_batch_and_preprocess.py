"""Tests for Gadget batch APIs, SSE, webhooks, Retry-After 429s, and leading T-pose trimming."""
from http.server import BaseHTTPRequestHandler, HTTPServer
import base64
import hashlib
import hmac
import io
import json
import os
from pathlib import Path
import secrets
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
import urllib.error
import urllib.request

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / 'scripts'))
sys.path.insert(0, str(PROJECT / 'gadget'))
sys.path.insert(0, str(PROJECT))

from gadget_events import Webhooks, validate_webhook_url
from gadget_keys import DEFAULT_RATE_LIMIT, Keys, RateLimitExceeded, gadget_rate_limit
from retarget_preprocess import detect_leading_tpose, trim_leading_tpose
from review_auth import Auth
from review_retarget import Retarget
from review_server import Handler, Server, Store


def _make_smplh_npz(frames=10, leading_tpose=False, root_jump_z=5.0):
    kp = np.zeros((frames, 52, 3), dtype=np.float32)
    tr = np.zeros((frames, 3), dtype=np.float32)
    poses = np.full((frames, 156), 0.2, dtype=np.float32)
    for t in range(frames):
        tr[t] = [0.0, 0.02, 0.01 * t]
        kp[t, 0] = [0.0, 0.99, 0.01 * t]
        kp[t, 1:] = kp[t, 0] + 0.1
    if leading_tpose:
        poses[0] = 0.0
        tr[1:, 2] += root_jump_z
        tr[1:, 0] += 0.5
        kp[1:, :, 2] += root_jump_z
        kp[1:, :, 0] += 0.5
    buf = io.BytesIO()
    np.savez_compressed(
        buf,
        fps=np.array(30, dtype=np.int64),
        native_keypoints3d=kp,
        native_transl=tr,
        smpl_poses=poses,
    )
    return buf.getvalue()


class LeadingTPosePreprocessTests(unittest.TestCase):
    def _motion(self, frames=10, leading_tpose=False, root_jump_z=5.0):
        raw = _make_smplh_npz(frames=frames, leading_tpose=leading_tpose, root_jump_z=root_jump_z)
        with np.load(io.BytesIO(raw), allow_pickle=False) as d:
            return {k: d[k].copy() for k in d.files}

    def test_trims_qingtong_zero_tpose_and_recenters_xz(self):
        motion = self._motion(frames=12, leading_tpose=True, root_jump_z=10.12)
        orig_len = len(motion['native_transl'])
        trimmed, info = trim_leading_tpose(motion)
        self.assertTrue(info['trimmed'])
        self.assertEqual(info['reason'], 'leading_zero_tpose_frame')
        self.assertEqual(info['original_frames'], 12)
        self.assertEqual(info['new_frames'], 11)
        self.assertEqual(len(motion['native_transl']), orig_len)  # caller dict untouched
        self.assertEqual(trimmed['native_transl'].shape, (11, 3))
        self.assertEqual(trimmed['native_keypoints3d'].shape, (11, 52, 3))
        self.assertEqual(trimmed['smpl_poses'].shape, (11, 156))
        # Recentered XZ at new frame 0, Y preserved
        self.assertAlmostEqual(float(trimmed['native_transl'][0, 0]), 0.0, places=5)
        self.assertAlmostEqual(float(trimmed['native_transl'][0, 2]), 0.0, places=5)
        self.assertAlmostEqual(float(trimmed['native_transl'][0, 1]), 0.02, places=5)
        steps = np.linalg.norm(np.diff(trimmed['native_transl'], axis=0), axis=1)
        self.assertLess(float(steps.max()), 0.05)

    def test_trims_rotated_body_tpose_with_root_jump(self):
        motion = self._motion(frames=8, leading_tpose=True, root_jump_z=5.0)
        motion['smpl_poses'][0, 0:3] = [0.0, 1.57, 0.0]  # rotated root, body joints still 0
        trimmed, info = trim_leading_tpose(motion)
        self.assertTrue(info['trimmed'])
        self.assertEqual(info['reason'], 'leading_body_tpose_with_root_jump')
        self.assertEqual(len(trimmed['native_transl']), 7)

    def test_does_not_trim_normal_motion_or_two_frame_clip(self):
        normal = self._motion(frames=10, leading_tpose=False)
        out, info = trim_leading_tpose(normal)
        self.assertFalse(info['trimmed'])
        self.assertIs(out, normal)

        short = self._motion(frames=2, leading_tpose=True, root_jump_z=5.0)
        out2, info2 = trim_leading_tpose(short)
        self.assertFalse(info2['trimmed'])
        self.assertEqual(info2['reason'], 'too_short')

    def test_preserves_scene_world_coordinates(self):
        motion = self._motion(frames=8, leading_tpose=True, root_jump_z=4.0)
        motion['scene_spec_json'] = np.frombuffer(b'{}', dtype=np.uint8)
        trimmed, info = trim_leading_tpose(motion)
        self.assertTrue(info['trimmed'])
        self.assertIsNone(info['recentered_xz'])
        self.assertGreater(float(trimmed['native_transl'][0, 2]), 3.5)


class GadgetBatchEventsAndRateLimitTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        cfg = self.root / 'topics.json'
        cfg.write_text(json.dumps({'topics': [{'id': 'walking', 'name': '走路', 'definition': 'walking'}]}))
        rig_dir = PROJECT / 'data/human_rig'
        self.store = Store(self.root, cfg, rig_dir)
        self.auth = Auth(self.root / 'review')
        self.auth.create('yxz', 'temp-pass-123', role='user')
        self.auth.change_password('yxz', 'temp-pass-123', 'real-pass-456')
        self.key_info = Keys(self.root).create('yxz', {'name': 'batch-test', 'scopes': ['read', 'retarget'], 'days': 7})
        self.api_key = self.key_info['key']

        self.server = Server(('127.0.0.1', 0), Handler)
        self.server.store = self.store
        self.server.web = self.root
        self.server.auth = self.auth
        self.server.retarget = Retarget(self.root)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base = f'http://127.0.0.1:{self.server.server_port}'

        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=3)
        self.tmp.cleanup()

    def _call(self, endpoint, body=None, method=None):
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(
            self.base + '/api/gadget/v1/' + endpoint,
            data=data,
            method=method or ('POST' if body is not None else 'GET'),
            headers={'Authorization': 'Bearer ' + self.api_key, 'Content-Type': 'application/json'},
        )
        try:
            with self.opener.open(req, timeout=5) as resp:
                return resp.status, dict(resp.headers.items()), json.load(resp)
        except urllib.error.HTTPError as err:
            raw = err.read()
            return err.code, dict(err.headers.items()), json.loads(raw) if raw else {'raw': ''}

    def _import_motion(self, tag='clip'):
        raw = _make_smplh_npz(frames=8)
        code, _, body = self._call('import', {
            'id': secrets.token_hex(16),
            'text': f'A person walks forward calmly in test {tag}.',
            'npz_base64': base64.b64encode(raw).decode('ascii'),
        })
        self.assertEqual(code, 201, body)
        return body['motion_id']

    def test_default_rate_limit_is_600_and_429_includes_retry_after(self):
        self.assertEqual(DEFAULT_RATE_LIMIT, 600)
        with patch.dict(os.environ, {'MOTIONFARM_GADGET_RATE_LIMIT': '10'}):
            self.assertEqual(gadget_rate_limit(), 10)
            for _ in range(10):
                code, _, _ = self._call('identity')
                self.assertEqual(code, 200)
            code, headers, body = self._call('identity')
            self.assertEqual(code, 429)
            self.assertIn('Retry-After', headers)
            self.assertGreaterEqual(int(headers['Retry-After']), 1)
            self.assertLessEqual(int(headers['Retry-After']), 60)
            self.assertEqual(headers.get('X-RateLimit-Limit'), '10')
            self.assertEqual(headers.get('X-RateLimit-Remaining'), '0')
            self.assertEqual(body.get('code'), 'rate_limit_exceeded')
            self.assertEqual(body.get('retry_after_seconds'), int(headers['Retry-After']))
            self.assertIn('reason', body)

    def test_batch_submit_batch_status_and_sse_events(self):
        mid1 = self._import_motion('m1')
        mid2 = self._import_motion('m2')
        jid1 = secrets.token_hex(16)
        jid2 = secrets.token_hex(16)

        code, _, res = self._call('retarget_batch', {
            'robot': 'unitree_g1_23dof',
            'items': [
                {'id': jid1, 'motion_id': mid1},
                {'id': jid2, 'motion_id': mid2},
                {'id': secrets.token_hex(16), 'motion_id': 'mimp' + '0' * 32},  # missing motion -> per-item error
            ],
        })
        self.assertEqual(code, 202, res)
        self.assertEqual(res['submitted'], 2)
        self.assertEqual(res['failed'], 1)
        self.assertEqual(res['job_ids'], [jid1, jid2])
        self.assertFalse(res['items'][2]['ok'])

        # Batch status (POST)
        missing_id = secrets.token_hex(16)
        code, _, st = self._call('retarget_batch_status', {'ids': [jid1, jid2, missing_id]})
        self.assertEqual(code, 200, st)
        self.assertEqual(st['summary']['found'], 2)
        self.assertEqual(st['summary']['queued'], 2)
        self.assertEqual(st['missing'], [missing_id])

        # SSE stream: start stream, then transition both jobs to terminal states
        events = []

        def read_sse():
            req = urllib.request.Request(
                self.base + f'/api/gadget/v1/events?ids={jid1},{jid2}&timeout=5&interval=0.2',
                headers={'Authorization': 'Bearer ' + self.api_key},
            )
            with self.opener.open(req, timeout=8) as resp:
                self.assertIn('text/event-stream', resp.headers.get('Content-Type', ''))
                ev = None
                for raw_line in resp:
                    line = raw_line.decode('utf-8').rstrip('\r\n')
                    if line.startswith('event:'):
                        ev = line[6:].strip()
                    elif line.startswith('data:'):
                        events.append((ev, json.loads(line[5:].strip())))

        sse_thread = threading.Thread(target=read_sse, daemon=True)
        sse_thread.start()
        time.sleep(0.35)
        self.server.retarget.update(jid1, status='done', done=8, total=8, message='完成')
        self.server.retarget.cancel(jid2, {'username': 'yxz', 'role': 'user'})
        sse_thread.join(timeout=5)

        ev_names = [e[0] for e in events]
        self.assertIn('snapshot', ev_names)
        self.assertIn('job_complete', ev_names)
        self.assertIn('batch_complete', ev_names)

    def test_webhook_ssrf_guard_and_signed_delivery(self):
        # By default localhost/private URLs are rejected
        with self.assertRaises(ValueError):
            validate_webhook_url('http://127.0.0.1:9999/hook')
        with self.assertRaises(ValueError):
            validate_webhook_url('https://127.0.0.1/hook')

        received = []

        class HookHandler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get('Content-Length', '0'))
                raw = self.rfile.read(length)
                received.append((dict(self.headers.items()), raw))
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'ok')

            def log_message(self, *args):
                pass

        hook_srv = HTTPServer(('127.0.0.1', 0), HookHandler)
        hook_thread = threading.Thread(target=hook_srv.serve_forever, daemon=True)
        hook_thread.start()
        try:
            hook_url = f'http://127.0.0.1:{hook_srv.server_port}/cb'
            with patch.dict(os.environ, {'MOTIONFARM_ALLOW_LOCAL_WEBHOOK': '1'}):
                mid = self._import_motion('wh')
                jid = secrets.token_hex(16)
                code, _, res = self._call('retarget_batch', {
                    'robot': 'unitree_g1_23dof',
                    'webhook_url': hook_url,
                    'webhook_secret': 'test-secret-123456',
                    'items': [{'id': jid, 'motion_id': mid}],
                })
                self.assertEqual(code, 202, res)
                wid = res['webhook']['id']

                # Cancel triggers terminal webhook notification
                self.server.retarget.cancel(jid, {'username': 'yxz', 'role': 'user'})
                deadline = time.monotonic() + 4
                while not received and time.monotonic() < deadline:
                    time.sleep(0.1)
                self.assertEqual(len(received), 1)
                hdrs, raw = received[0]
                hdrs_lower = {k.lower(): v for k, v in hdrs.items()}
                self.assertEqual(hdrs_lower.get('x-motionfarm-event'), 'retarget.cancelled')
                expected_sig = 'sha256=' + hmac.new(b'test-secret-123456', raw, hashlib.sha256).hexdigest()
                self.assertEqual(hdrs_lower.get('x-motionfarm-signature'), expected_sig)
                payload = json.loads(raw.decode('utf-8'))
                self.assertEqual(payload['job']['id'], jid)

                # List and revoke webhook
                code, _, listed = self._call('webhooks')
                self.assertEqual(code, 200)
                self.assertTrue(any(w['id'] == wid and w['active'] for w in listed['webhooks']))
                code, _, rev = self._call('webhooks_revoke', {'id': wid})
                self.assertEqual(code, 200)
                self.assertTrue(rev['ok'])
        finally:
            hook_srv.shutdown()
            hook_srv.server_close()
            hook_thread.join(timeout=3)


if __name__ == '__main__':
    unittest.main()
