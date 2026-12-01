"""Regression tests for owner-scoped video-motion jobs, quotas, cleanup, and 404 handling."""
import base64
from contextlib import closing, nullcontext
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

from g2h import human_rig, resource_quota
from g2h.kimodo_adapter import fk
from review_auth import Auth
from review_server import Store
from scipy.spatial.transform import Rotation
import video_motion


def _fixture_arrays():
    rest, parents, _ = human_rig.definition()
    poses = np.zeros((10, 52, 3), dtype=np.float32)
    mats = Rotation.from_rotvec(poses.reshape(-1, 3)).as_matrix().reshape(10, 52, 3, 3)
    kp3d, _ = fk(mats, rest, parents)
    return dict(
        native_keypoints3d=kp3d.astype(np.float32),
        smpl_poses=poses.reshape(10, 156),
        native_transl=np.zeros((10, 3), dtype=np.float32),
        fps=np.asarray(30),
        parents=parents,
        rest_joints=rest,
    )


class VideoMotionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.config = self.root / 'topics.json'
        self.config.write_text(json.dumps({'topics': []}))
        self.assets = self.root / 'assets'
        self.assets.mkdir()
        self.store = Store(self.root, self.config, self.assets)
        auth = Auth(self.root / 'review')
        auth.create('alice', 'fixture-password-123')
        with closing(auth.connect()) as db, db:
            db.execute("UPDATE users SET must_change=0 WHERE username='alice'")
        from harness_service import HarnessService
        self.service = HarnessService(self.root, legacy_store=self.store)
        self.user = {'username': 'alice', 'role': 'user'}

    def test_missing_job_raises_key_error_and_returns_http_404(self):
        from test_review_access import AccessTests

        missing = 'a' * 64
        with self.assertRaises(KeyError):
            video_motion.status(self.service, self.user, missing)

        fixture = AccessTests()
        fixture.setUp()
        self.addCleanup(fixture.tearDown)
        status, body = fixture.call('/api/harness/video-motion/' + missing)
        self.assertEqual(status, 404, body)
        self.assertIn('不存在', body['error'])

    def test_submit_enqueues_once_checks_quota_and_get_status_does_not_submit_pool(self):
        raw = b'fake-video-bytes-0123456789'
        payload = {'request_id': 'vid-req-0001', 'video_base64': base64.b64encode(raw).decode()}
        before = resource_quota.snapshot(self.root, 'alice', 'user')['resources']['storage_bytes']['used']
        with patch.object(video_motion, 'available', return_value=True), \
             patch.object(self.service, '_scene_enabled', return_value=True), \
             patch.object(video_motion.POOL, 'submit') as submit_pool, \
             patch('g2h.capacity.reservation', side_effect=lambda *a, **k: nullcontext(Mock())):
            job = video_motion.submit(self.service, self.user, payload)
            submit_pool.assert_called_once()
            # Polling status must not re-submit into the worker pool.
            polled = video_motion.status(self.service, self.user, job['id'])
            self.assertEqual(polled['id'], job['id'])
            submit_pool.assert_called_once()
        after = resource_quota.snapshot(self.root, 'alice', 'user')['resources']['storage_bytes']['used']
        self.assertGreater(after, before)

        # Exhausted quota fails before writing input.video for a new request_id.
        cap = resource_quota.snapshot(self.root, 'alice', 'user')['resources']['storage_bytes']['limit']
        fill = cap - after
        resource_quota.reserve(self.root, 'fill-video', 'alice', {'storage_bytes': fill}, 'user')
        resource_quota.settle(self.root, 'fill-video', {'storage_bytes': fill})
        rejected_key = hashlib.sha256(b'vid-req-0002').hexdigest()
        with patch.object(video_motion, 'available', return_value=True), \
             patch.object(self.service, '_scene_enabled', return_value=True), \
             patch.object(video_motion.POOL, 'submit') as submit_pool:
            with self.assertRaises(resource_quota.QuotaExceeded):
                video_motion.submit(self.service, self.user, {'request_id': 'vid-req-0002', 'video_base64': payload['video_base64']})
            submit_pool.assert_not_called()
        self.assertFalse((video_motion.owner_folder(self.service, self.user) / rejected_key / 'input.video').exists())

    def test_run_cleans_intermediate_files_on_done_and_failed_and_assemble_charges_quota(self):
        raw = b'fake-video-bytes-abcdef'
        payload = {'request_id': 'vid-clean-0001', 'video_base64': base64.b64encode(raw).decode()}
        with patch.object(video_motion, 'available', return_value=True), \
             patch.object(self.service, '_scene_enabled', return_value=True), \
             patch.object(video_motion.POOL, 'submit'), \
             patch('g2h.capacity.reservation', side_effect=lambda *a, **k: nullcontext(Mock())):
            job = video_motion.submit(self.service, self.user, payload)
        folder = video_motion.owner_folder(self.service, self.user) / job['id']
        arrays = _fixture_arrays()
        np.savez_compressed(folder / 'observed.npz', smpl_poses=arrays['smpl_poses'], confidence=np.ones(10, dtype=np.float32))
        (folder / 'reference.json').write_text(json.dumps({
            'frames': 10,
            'shots': [{'start_frame': 0, 'end_frame': 10}],
            'segments': [{'start': 0, 'end': 10, 'request': {'text': 'stand', 'duration': 1, 'scene': {}}}],
        }))
        seg_asset = self.service.assets.register('alice', arrays, description='seg 0')
        before = resource_quota.snapshot(self.root, 'alice', 'user')['resources']['storage_bytes']['used']
        with patch.object(self.service, 'scene', return_value={'id': 't1', 'operations': [], 'candidates': [{'motion_id': seg_asset['id']}]}), \
             patch('g2h.capacity.reservation', side_effect=lambda *a, **k: nullcontext(Mock())):
            video_motion.run(self.service, self.user, folder)
        done_job = video_motion.status(self.service, self.user, job['id'])
        self.assertEqual(done_job['status'], 'done', done_job)
        self.assertFalse((folder / 'input.video').exists())
        self.assertFalse((folder / 'observed.npz').exists())
        after = resource_quota.snapshot(self.root, 'alice', 'user')['resources']['storage_bytes']['used']
        self.assertEqual(after - before, self.service.assets.artifact_size('alice', done_job['motion_id']))

        # Failure path must also clean input.video and observed.npz.
        payload_fail = {'request_id': 'vid-clean-0002', 'video_base64': base64.b64encode(raw).decode()}
        with patch.object(video_motion, 'available', return_value=True), \
             patch.object(self.service, '_scene_enabled', return_value=True), \
             patch.object(video_motion.POOL, 'submit'), \
             patch('g2h.capacity.reservation', side_effect=lambda *a, **k: nullcontext(Mock())):
            fail_job = video_motion.submit(self.service, self.user, payload_fail)
        fail_folder = video_motion.owner_folder(self.service, self.user) / fail_job['id']
        (fail_folder / 'observed.npz').write_bytes(b'obs')
        with patch('video_motion.subprocess.run', return_value=Mock(returncode=1)):
            video_motion.run(self.service, self.user, fail_folder)
        self.assertEqual(video_motion.status(self.service, self.user, fail_job['id'])['status'], 'failed')
        self.assertFalse((fail_folder / 'input.video').exists())
        self.assertFalse((fail_folder / 'observed.npz').exists())

    def test_discontinuous_shots_soft_quality_and_clean_error_stripping(self):
        raw = b'fake-video-bytes-discontinuous'
        payload = {'request_id': 'vid-soft-0001', 'video_base64': base64.b64encode(raw).decode()}
        with patch.object(video_motion, 'available', return_value=True), \
             patch.object(self.service, '_scene_enabled', return_value=True), \
             patch.object(video_motion.POOL, 'submit'), \
             patch('g2h.capacity.reservation', side_effect=lambda *a, **k: nullcontext(Mock())):
            job = video_motion.submit(self.service, self.user, payload)
        folder = video_motion.owner_folder(self.service, self.user) / job['id']
        arrays = _fixture_arrays()
        # Shift observed pose far (> 0.15m MPJPE) to ensure soft warning still completes & publishes.
        shifted_poses = arrays['smpl_poses'].reshape(10, 52, 3).copy()
        shifted_poses[:, 1:, 2] = 1.5
        np.savez_compressed(folder / 'observed.npz', smpl_poses=shifted_poses.reshape(10, 156), confidence=np.ones(10, dtype=np.float32))
        (folder / 'reference.json').write_text(json.dumps({
            'frames': 10,
            'shots': [{'start_frame': 0, 'end_frame': 5}, {'start_frame': 5, 'end_frame': 10}],
            'segments': [
                {'start': 0, 'end': 5, 'overlap': 0, 'keep_frames': 5, 'request': {'text': 'shot 1', 'duration': 1, 'scene': {}}},
                {'start': 5, 'end': 10, 'overlap': 0, 'keep_frames': 5, 'request': {'text': 'shot 2', 'duration': 1, 'scene': {}}},
            ],
        }))
        seg_asset = self.service.assets.register('alice', arrays, description='seg')
        with patch.object(self.service, 'scene', return_value={'id': 't1', 'operations': [], 'candidates': [{'motion_id': seg_asset['id']}]}), \
             patch('g2h.capacity.reservation', side_effect=lambda *a, **k: nullcontext(Mock())):
            video_motion.run(self.service, self.user, folder)
        done = video_motion.status(self.service, self.user, job['id'])
        self.assertEqual(done['status'], 'done', done)
        self.assertFalse(done['quality']['passed'])
        self.assertTrue(done['quality'].get('warnings'))

        # Verify exception prefixes in observations.log tail are stripped cleanly.
        payload2 = {'request_id': 'vid-err-0002', 'video_base64': base64.b64encode(raw).decode()}
        with patch.object(video_motion, 'available', return_value=True), \
             patch.object(self.service, '_scene_enabled', return_value=True), \
             patch.object(video_motion.POOL, 'submit'), \
             patch('g2h.capacity.reservation', side_effect=lambda *a, **k: nullcontext(Mock())):
            err_job = video_motion.submit(self.service, self.user, payload2)
        err_folder = video_motion.owner_folder(self.service, self.user) / err_job['id']
        def write_noisy_log(*args, **kwargs):
            (err_folder / 'observations.log').write_text('Traceback (most recent call last):\nRuntimeError: ValueError: 姿态跟踪关键点不足\n')
            return Mock(returncode=1)
        with patch('video_motion.subprocess.run', side_effect=write_noisy_log):
            video_motion.run(self.service, self.user, err_folder)
        failed = video_motion.status(self.service, self.user, err_job['id'])
        self.assertEqual(failed['status'], 'failed')
        self.assertEqual(failed['error'], '姿态跟踪关键点不足')

    def _prepare_segment_job(self, req_id, user=None):
        user = self.user if user is None else user
        raw = f'fake-video-bytes-{req_id}'.encode()
        payload = {'request_id': req_id, 'video_base64': base64.b64encode(raw).decode()}
        with patch.object(video_motion, 'available', return_value=True), \
             patch.object(self.service, '_scene_enabled', return_value=True), \
             patch.object(video_motion.POOL, 'submit'), \
             patch('g2h.capacity.reservation', side_effect=lambda *a, **k: nullcontext(Mock())):
            job = video_motion.submit(self.service, user, payload)
        folder = video_motion.owner_folder(self.service, user) / job['id']
        arrays = _fixture_arrays()
        np.savez_compressed(folder / 'observed.npz', smpl_poses=arrays['smpl_poses'], confidence=np.ones(10, dtype=np.float32))
        (folder / 'reference.json').write_text(json.dumps({
            'frames': 10,
            'shots': [{'start_frame': 0, 'end_frame': 10}],
            'segments': [{'start': 0, 'end': 10, 'request': {'text': 'stand', 'duration': 1, 'scene': {}}}],
        }))
        return job, folder, arrays

    def test_run_exits_on_terminal_task_or_op_status_and_segment_timeout(self):
        for idx, task_state in enumerate([
            {'id': 't1', 'status': 'cancelled', 'operations': [], 'candidates': []},
            {'id': 't2', 'status': 'failed', 'operations': [], 'candidates': []},
            {'id': 't3', 'status': 'needs_attention', 'operations': [], 'candidates': []},
            {'id': 't4', 'status': 'budget_exhausted', 'operations': [], 'candidates': []},
            {'id': 't5', 'status': 'waiting_user', 'operations': [], 'candidates': []},
            {'id': 't6', 'status': 'running', 'operations': [{'status': 'unknown'}], 'candidates': []},
        ]):
            with self.subTest(task_state=task_state):
                job, folder, _ = self._prepare_segment_job(f'vid-term-{idx:04d}')
                with patch.object(self.service, 'scene', return_value=task_state), \
                     patch.object(self.service, 'scene_status', side_effect=AssertionError('should not poll terminal task')):
                    video_motion.run(self.service, self.user, folder)
                res = video_motion.status(self.service, self.user, job['id'])
                self.assertEqual(res['status'], 'failed', res)

        # Stuck segment task must hit SEGMENT_TIMEOUT_S instead of hanging POOL forever.
        job, folder, _ = self._prepare_segment_job('vid-timeout-0001')
        stuck = {'id': 't-stuck', 'status': 'running', 'operations': [{'status': 'waiting'}], 'candidates': []}
        with patch.object(video_motion, 'SEGMENT_TIMEOUT_S', 0.05), \
             patch.object(video_motion, 'POLL_INTERVAL_S', 0.01), \
             patch.object(self.service, 'scene', return_value=stuck), \
             patch.object(self.service, 'scene_status', return_value=stuck):
            video_motion.run(self.service, self.user, folder)
        res = video_motion.status(self.service, self.user, job['id'])
        self.assertEqual(res['status'], 'failed', res)
        self.assertIn('超时', res['error'])

    def test_run_skips_quarantined_candidate_and_fails_when_only_quarantined(self):
        job_ok, folder_ok, arrays = self._prepare_segment_job('vid-quar-ok-0001')
        bad_asset = self.service.assets.register('alice', arrays, description='bad seg')
        good_asset = self.service.assets.register('alice', arrays, description='good seg')
        mixed_task = {
            'id': 't-mix', 'status': 'completed', 'operations': [{'status': 'succeeded'}],
            'candidates': [
                {'motion_id': bad_asset['id'], 'status': 'quarantined'},
                {'motion_id': good_asset['id'], 'status': 'active'},
            ],
        }
        with patch.object(self.service, 'scene', return_value=mixed_task), \
             patch('g2h.capacity.reservation', side_effect=lambda *a, **k: nullcontext(Mock())):
            video_motion.run(self.service, self.user, folder_ok)
        done = video_motion.status(self.service, self.user, job_ok['id'])
        self.assertEqual(done['status'], 'done', done)
        _, meta = self.service.assets.load('alice', done['motion_id'])
        self.assertEqual(meta['provenance']['segments'], [good_asset['id']])

        job_bad, folder_bad, _ = self._prepare_segment_job('vid-quar-only-01')
        only_quar = {
            'id': 't-quar', 'status': 'completed', 'operations': [{'status': 'succeeded'}],
            'candidates': [{'motion_id': bad_asset['id'], 'status': 'quarantined'}],
        }
        with patch.object(self.service, 'scene', return_value=only_quar), \
             patch.object(self.service, 'scene_status', side_effect=AssertionError('should fail immediately')):
            video_motion.run(self.service, self.user, folder_bad)
        failed = video_motion.status(self.service, self.user, job_bad['id'])
        self.assertEqual(failed['status'], 'failed', failed)
        self.assertIn('校验', failed['error'])

    def test_cross_user_same_request_id_and_retry_after_transient_failure(self):
        from g2h.capacity import CapacityUnavailable

        auth = Auth(self.root / 'review')
        auth.create('bob', 'fixture-password-456')
        with closing(auth.connect()) as db, db:
            db.execute("UPDATE users SET must_change=0 WHERE username='bob'")
        bob = {'username': 'bob', 'role': 'user'}
        shared_req = 'same-req-12345678'
        raw = b'fake-video-cross-user-bytes'
        payload = {'request_id': shared_req, 'video_base64': base64.b64encode(raw).decode()}
        with patch.object(video_motion, 'available', return_value=True), \
             patch.object(self.service, '_scene_enabled', return_value=True), \
             patch.object(video_motion.POOL, 'submit'), \
             patch('g2h.capacity.reservation', side_effect=lambda *a, **k: nullcontext(Mock())):
            job_a = video_motion.submit(self.service, self.user, payload)
            job_b = video_motion.submit(self.service, bob, payload)
        expected_id = hashlib.sha256(shared_req.encode()).hexdigest()
        self.assertEqual(job_a['id'], expected_id)
        self.assertEqual(job_b['id'], expected_id)
        self.assertEqual(video_motion.status(self.service, self.user, expected_id)['id'], expected_id)
        self.assertEqual(video_motion.status(self.service, bob, expected_id)['id'], expected_id)

        # Both users can also run assemble() for the same request_id without quota ticket collision.
        arrays = _fixture_arrays()
        for u in (self.user, bob):
            folder = video_motion.owner_folder(self.service, u) / expected_id
            np.savez_compressed(folder / 'observed.npz', smpl_poses=arrays['smpl_poses'], confidence=np.ones(10, dtype=np.float32))
            (folder / 'reference.json').write_text(json.dumps({
                'frames': 10,
                'shots': [{'start_frame': 0, 'end_frame': 10}],
                'segments': [{'start': 0, 'end': 10, 'request': {'text': 'stand', 'duration': 1, 'scene': {}}}],
            }))
            seg = self.service.assets.register(u['username'], arrays, description='seg')
            with patch.object(self.service, 'scene', return_value={'id': 't1', 'operations': [], 'candidates': [{'motion_id': seg['id']}]}), \
                 patch('g2h.capacity.reservation', side_effect=lambda *a, **k: nullcontext(Mock())):
                video_motion.run(self.service, u, folder)
            self.assertEqual(video_motion.status(self.service, u, expected_id)['status'], 'done')

        # Transient capacity failure settles to 0; retry must reserve a fresh ticket & honor quota.
        retry_payload = {'request_id': 'vid-retry-0001', 'video_base64': base64.b64encode(raw).decode()}
        before = resource_quota.snapshot(self.root, 'alice', 'user')['resources']['storage_bytes']['used']
        with patch.object(video_motion, 'available', return_value=True), \
             patch.object(self.service, '_scene_enabled', return_value=True), \
             patch.object(video_motion.POOL, 'submit'), \
             patch('g2h.capacity.reservation', side_effect=CapacityUnavailable('busy')):
            with self.assertRaises(CapacityUnavailable):
                video_motion.submit(self.service, self.user, retry_payload)
        self.assertEqual(resource_quota.snapshot(self.root, 'alice', 'user')['resources']['storage_bytes']['used'], before)
        with patch.object(video_motion, 'available', return_value=True), \
             patch.object(self.service, '_scene_enabled', return_value=True), \
             patch.object(video_motion.POOL, 'submit'), \
             patch('g2h.capacity.reservation', side_effect=lambda *a, **k: nullcontext(Mock())):
            job_retry = video_motion.submit(self.service, self.user, retry_payload)
        self.assertEqual(job_retry['status'], 'queued')
        after = resource_quota.snapshot(self.root, 'alice', 'user')['resources']['storage_bytes']['used']
        self.assertGreater(after, before)

    def test_observations_timeout_kills_process_group_and_cleans_temp_subdirs(self):
        import os
        import sys
        import time

        raw = b'fake-video-timeout-cleanup'
        payload = {'request_id': 'vid-obs-timeout-1', 'video_base64': base64.b64encode(raw).decode()}
        with patch.object(video_motion, 'available', return_value=True), \
             patch.object(self.service, '_scene_enabled', return_value=True), \
             patch.object(video_motion.POOL, 'submit'), \
             patch('g2h.capacity.reservation', side_effect=lambda *a, **k: nullcontext(Mock())):
            job = video_motion.submit(self.service, self.user, payload)
        folder = video_motion.owner_folder(self.service, self.user) / job['id']
        pid_file = folder / 'child.pid'
        fake_script = self.root / 'hang_obs.py'
        fake_script.write_text(
            'import pathlib, subprocess, sys, time\n'
            'folder = pathlib.Path(sys.argv[1])\n'
            'tmp = folder / "obs-tmp-orphan"\n'
            'tmp.mkdir(exist_ok=True)\n'
            '(tmp / "camera-master.mp4").write_bytes(b"mp4")\n'
            'child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])\n'
            '(folder / "child.pid").write_text(str(child.pid))\n'
            'time.sleep(30)\n'
        )
        fake_proj = self.root / 'fake_proj'
        (fake_proj / 'scripts').mkdir(parents=True)
        (fake_proj / 'scripts' / 'video_observations.py').write_text(fake_script.read_text())
        with patch.object(video_motion, 'PROJECT', fake_proj), \
             patch.object(video_motion, 'runtime', return_value=(Path(sys.executable), Path('model.task'))), \
             patch.object(video_motion, 'OBSERVATION_TIMEOUT_S', 0.4):
            video_motion.run(self.service, self.user, folder)
        failed = video_motion.status(self.service, self.user, job['id'])
        self.assertEqual(failed['status'], 'failed', failed)
        self.assertEqual(failed['error'], '视频姿态提取超时')
        self.assertFalse((folder / 'input.video').exists())
        self.assertFalse((folder / 'obs-tmp-orphan').exists())
        if pid_file.is_file():
            child_pid = int(pid_file.read_text())
            deadline = time.monotonic() + 2.0
            alive = True
            while time.monotonic() < deadline:
                try:
                    os.kill(child_pid, 0)
                except ProcessLookupError:
                    alive = False
                    break
                time.sleep(0.05)
            self.assertFalse(alive, f'child process {child_pid} leaked after observations timeout')

    def test_video_pose_scene_conditions_recenters_segments_past_100m_root_travel(self):
        from g2h import human_interaction, video_pose
        frames = 240
        poses = np.zeros((frames, 156), dtype=np.float32)
        transl = np.zeros((frames, 3), dtype=np.float32)
        # Segment 1 ([149, 240)) starts past 120m along +X and -150m along -Z.
        transl[:, 0] = np.linspace(0.0, 180.0, frames)
        transl[:, 2] = np.linspace(0.0, -160.0, frames)
        rel = np.ones(frames, dtype=np.float32)
        shots = [{'start_frame': 0, 'end_frame': frames}]
        req = video_pose.scene_conditions({'smpl_poses': poses, 'native_transl': transl}, rel, shots, 149, 240)
        human_interaction.check(req['scene'], req['duration'] * 30)
        obj = req['scene']['objects'][0]
        self.assertTrue(all(abs(v) <= 100.0 for v in obj['center_m']))
        for wp in req['scene']['waypoints']:
            self.assertTrue(all(abs(v) <= 100.0 for v in wp['xz_m']))
        # Also verify extreme single-segment spike > 200m stays valid.
        transl_spike = np.zeros((60, 3), dtype=np.float32)
        transl_spike[:, 0] = np.linspace(0.0, 260.0, 60)
        req_spike = video_pose.scene_conditions({'smpl_poses': poses[:60], 'native_transl': transl_spike}, rel[:60], [{'start_frame': 0, 'end_frame': 60}], 0, 60)
        human_interaction.check(req_spike['scene'], req_spike['duration'] * 30)


if __name__ == '__main__':
    unittest.main()
