"""End-to-end loopback tests for Kinora Inference Gateway API v1."""
from __future__ import annotations

import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

from g2h.generation_backend import (
    KIMODO_MODEL,
    KORA2_MODEL,
    KORA2_RECIPE,
    available_generation_models,
    kimodo_edit_readiness,
    kimodo_readiness,
    kora2_readiness,
    recipe_for_model,
)
from g2h.human_rig import load as load_human_rig
from g2h.inference_gateway import (
    PROTOCOL,
    clear_models_cache,
    run_batch_via_gateway,
)
from g2h.kora2_adapter import to_kinora_arrays
from g2h.motion_assets import validate_motion
import inference_worker


def _make_canonical_npz(frames: int = 90, z_shift: float = 0.0) -> bytes:
    rest, parents = load_human_rig()
    transl = np.zeros((frames, 3), dtype=np.float32)
    transl[:, 1] = 0.92
    transl[:, 2] = np.linspace(0.0, 1.2, frames, dtype=np.float32) + z_shift
    rot6d = np.zeros((frames, 22, 6), dtype=np.float32)
    rot6d[..., 0] = 1.0
    rot6d[..., 4] = 1.0
    arrays, _ = to_kinora_arrays(transl, rot6d, rest, parents, fps=30, post_smooth=None)
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    return buf.getvalue()


class _MockInferenceState:
    def __init__(self, expected_token: str = 'secret-gateway-token'):
        self.expected_token = expected_token
        self.jobs: dict[str, dict] = {}
        self.cancelled_ids: list[str] = []
        self.corrupt_exterior: bool = False
        self.hang_job: bool = False
        self.last_operations: list[str] = []


def _start_mock_server(state: _MockInferenceState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def _check_auth(self) -> bool:
            if not state.expected_token:
                return True
            if self.headers.get('Authorization') != f'Bearer {state.expected_token}':
                self._send_json(401, {'error': 'unauthorized'})
                return False
            return True

        def _send_json(self, code: int, obj: dict):
            raw = json.dumps(obj).encode('utf-8')
            self.send_response(code)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if not self._check_auth():
                return
            if self.path == '/v1/models':
                self._send_json(200, {
                    'protocol': PROTOCOL,
                    'models': [
                        {
                            'id': KIMODO_MODEL,
                            'label': 'Kimodo',
                            'available': True,
                            'supports_scene': True,
                            'supports_native_bilingual': False,
                            'supports_repair': True,
                            'supports_splice': True,
                            'duration_max_seconds': 120,
                            'preview': False,
                        },
                        {
                            'id': KORA2_MODEL,
                            'label': 'Kora 2 Preview',
                            'available': True,
                            'supports_scene': True,
                            'supports_native_bilingual': True,
                            'supports_repair': False,
                            'supports_splice': False,
                            'duration_max_seconds': 120,
                            'preview': True,
                        },
                    ],
                })
                return
            if self.path.startswith('/v1/jobs/') and self.path.endswith('/artifact'):
                jid = self.path.split('/')[3]
                job = state.jobs.get(jid)
                if not job or not job.get('artifact'):
                    self._send_json(404, {'error': 'artifact not found'})
                    return
                raw = job['artifact']
                self.send_response(200)
                self.send_header('Content-Type', 'application/octet-stream')
                self.send_header('Content-Length', str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            if self.path.startswith('/v1/jobs/'):
                jid = self.path.split('/')[3]
                job = state.jobs.get(jid)
                if not job:
                    self._send_json(404, {'error': 'job not found'})
                    return
                job['polls'] += 1
                if not state.hang_job and job['polls'] >= 2:
                    job['status'] = 'succeeded'
                self._send_json(200, {
                    'job_id': jid,
                    'status': job['status'],
                    'progress': 1.0 if job['status'] == 'succeeded' else 0.5,
                    'metadata': {'model': job['model'], 'elapsed_seconds': 0.12},
                })
                return
            self._send_json(404, {'error': 'not found'})

        def do_POST(self):
            if not self._check_auth():
                return
            if self.path.startswith('/v1/jobs/') and self.path.endswith('/cancel'):
                jid = self.path.split('/')[3]
                state.cancelled_ids.append(jid)
                if jid in state.jobs:
                    state.jobs[jid]['status'] = 'cancelled'
                self._send_json(200, {'job_id': jid, 'status': 'cancelled'})
                return
            if self.path == '/v1/jobs':
                length = int(self.headers.get('Content-Length', '0'))
                body = json.loads(self.rfile.read(length).decode('utf-8'))
                op = body['operation']
                state.last_operations.append(op)
                jid = f'inf_{len(state.jobs) + 1}'
                if op in ('repair', 'splice'):
                    src_raw = base64.b64decode(body['edit']['source_npz_b64'])
                    with np.load(io.BytesIO(src_raw), allow_pickle=False) as npz:
                        arrs = {k: npz[k].copy() for k in npz.files}
                    s, e = int(body['edit']['start_frame']), int(body['edit']['end_frame'])
                    # Modify interior frames only (unless testing exterior corruption)
                    arrs['native_transl'][s:e, 0] += 0.05
                    arrs['smpl_trans'][s:e, 0] += 0.05
                    if state.corrupt_exterior:
                        arrs['native_transl'][0, 0] += 0.25
                        arrs['smpl_trans'][0, 0] += 0.25
                    out = io.BytesIO()
                    np.savez_compressed(out, **arrs)
                    artifact = out.getvalue()
                else:
                    frames = round(body['spec']['duration_s'] * 30)
                    artifact = _make_canonical_npz(frames=frames)
                state.jobs[jid] = {
                    'model': body['spec']['model'],
                    'status': 'running',
                    'polls': 0,
                    'artifact': artifact,
                }
                self._send_json(202, {'job_id': jid, 'status': 'queued'})
                return
            self._send_json(404, {'error': 'not found'})

    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f'http://127.0.0.1:{server.server_port}'


class InferenceGatewayTests(unittest.TestCase):
    def setUp(self):
        clear_models_cache()
        self.state = _MockInferenceState()
        self.server, self.url = _start_mock_server(self.state)

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        clear_models_cache()

    def test_models_readiness_and_auth_enforcement(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env = {
                'MOTIONFARM_INFERENCE_API_URL': self.url,
                'MOTIONFARM_INFERENCE_API_KEY': 'secret-gateway-token',
                'MOTIONFARM_GENERATOR_MODEL': KIMODO_MODEL,
            }
            with patch.dict(os.environ, env, clear=False):
                self.assertTrue(kimodo_readiness(root)['available'])
                self.assertTrue(kimodo_edit_readiness(root))
                self.assertTrue(kora2_readiness(root)['available'])
                models = available_generation_models(root)
                self.assertTrue(all(m['available'] for m in models))

            clear_models_cache()
            bad_env = {
                'MOTIONFARM_INFERENCE_API_URL': self.url,
                'MOTIONFARM_INFERENCE_API_KEY': 'wrong-token',
            }
            with patch.dict(os.environ, bad_env, clear=False):
                res = kora2_readiness(root)
                self.assertFalse(res['available'])
                self.assertIn('401', res['reason'])

    def test_generate_via_inference_worker_and_secret_redaction(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_npz = root / 'clip.npz'
            batch = root / 'batch.json'
            batch.write_text(json.dumps([{
                'id': 'gen_kora2_01',
                'spec': {
                    **KORA2_RECIPE,
                    'text': '一个人自然地向前行走并挥手',
                    'duration_s': 3,
                    'seed': 101,
                    'representation': 'human_smplh_y_up_v1',
                },
                'features': str(root / 'clip.pt'),
                'motion': str(out_npz),
            }]))
            env = {
                'MOTIONFARM_INFERENCE_API_URL': self.url,
                'MOTIONFARM_INFERENCE_API_KEY': 'secret-gateway-token',
                'MOTIONFARM_INFERENCE_API_POLL_S': '0.05',
            }
            with patch.dict(os.environ, env, clear=False):
                result = inference_worker.request_batch(root, batch, gpu_fd=-1, timeout_s=30)
            self.assertEqual(result['mode'], PROTOCOL)
            self.assertEqual(result['completed'], 1)
            self.assertTrue(out_npz.is_file())
            with np.load(out_npz, allow_pickle=False) as npz:
                validate_motion({k: npz[k] for k in npz.files})
                self.assertEqual(npz['native_transl'].shape, (90, 3))
            receipt_text = out_npz.with_suffix('.npz.meta.json').read_text()
            self.assertNotIn('secret-gateway-token', receipt_text)
            receipt = json.loads(receipt_text)
            self.assertEqual(receipt['operation'], 'generate')
            self.assertEqual(receipt['model'], KORA2_MODEL)

    def test_repair_and_splice_exterior_verification_and_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src_bytes = _make_canonical_npz(frames=90)
            src_path = root / 'source.npz'
            src_path.write_bytes(src_bytes)
            src_sha = hashlib.sha256(src_bytes).hexdigest()

            out_repair = root / 'repaired.npz'
            batch = root / 'batch.json'
            batch.write_text(json.dumps([{
                'id': 'repair_01',
                'spec': {
                    **recipe_for_model(KIMODO_MODEL),
                    'text': 'A person waves gently with the left hand.',
                    'duration_s': 3,
                    'seed': 211,
                    'representation': 'human_smplh_y_up_v1',
                },
                'features': str(root / 'repaired.pt'),
                'motion': str(out_repair),
                'edit': {
                    'source': str(src_path),
                    'source_sha256': src_sha,
                    'start_frame': 20,
                    'end_frame': 70,
                    'follow_root': False,
                    'staged_bridge': False,
                },
            }]))
            env = {
                'MOTIONFARM_INFERENCE_API_URL': self.url,
                'MOTIONFARM_INFERENCE_API_KEY': 'secret-gateway-token',
                'MOTIONFARM_INFERENCE_API_POLL_S': '0.05',
            }
            with patch.dict(os.environ, env, clear=False):
                run_batch_via_gateway(batch)
            self.assertTrue(out_repair.is_file())
            receipt = json.loads(out_repair.with_suffix('.npz.meta.json').read_text())
            self.assertEqual(receipt['operation'], 'repair')
            self.assertTrue(receipt['gateway_exterior_check']['exterior_verified'])

            # Now simulate a buggy remote backend that mutates exterior frame 0 -> Gateway MUST reject
            self.state.corrupt_exterior = True
            out_bad = root / 'bad_splice.npz'
            batch.write_text(json.dumps([{
                'id': 'splice_bad_01',
                'spec': {
                    **recipe_for_model(KIMODO_MODEL),
                    'text': 'Walk forward smoothly.',
                    'duration_s': 3,
                    'seed': 212,
                    'representation': 'human_smplh_y_up_v1',
                },
                'features': str(root / 'bad_splice.pt'),
                'motion': str(out_bad),
                'edit': {
                    'source': str(src_path),
                    'source_sha256': src_sha,
                    'start_frame': 20,
                    'end_frame': 70,
                    'follow_root': True,
                    'staged_bridge': True,
                },
            }]))
            with patch.dict(os.environ, env, clear=False):
                with self.assertRaises(ValueError) as ctx:
                    run_batch_via_gateway(batch)
            self.assertIn('Exterior preservation violated', str(ctx.exception))
            self.assertFalse(out_bad.exists())
            self.assertEqual(self.state.last_operations[-1], 'splice')

    def test_cancellation_propagates_to_remote_job(self):
        self.state.hang_job = True
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            batch = root / 'batch.json'
            batch.write_text(json.dumps([{
                'id': 'cancel_01',
                'spec': {
                    **KORA2_RECIPE,
                    'text': 'Stand still',
                    'duration_s': 2,
                    'seed': 7,
                    'representation': 'human_smplh_y_up_v1',
                },
                'features': str(root / 'c.pt'),
                'motion': str(root / 'c.npz'),
            }]))
            calls = {'n': 0}

            def cancel_after_one():
                calls['n'] += 1
                return calls['n'] >= 2

            env = {
                'MOTIONFARM_INFERENCE_API_URL': self.url,
                'MOTIONFARM_INFERENCE_API_KEY': 'secret-gateway-token',
                'MOTIONFARM_INFERENCE_API_POLL_S': '0.05',
            }
            with patch.dict(os.environ, env, clear=False):
                with self.assertRaises(InterruptedError):
                    run_batch_via_gateway(batch, cancelled=cancel_after_one)
            self.assertEqual(len(self.state.cancelled_ids), 1)


if __name__ == '__main__':
    unittest.main()
