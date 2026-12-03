"""Regression tests for Kinora 1.0.5 security, server, and Gadget fixes."""
import io
import json
import math
from pathlib import Path
import tempfile
import time
import unittest
import zipfile

import numpy as np


class Kinora105RegressionTests(unittest.TestCase):
    def test_webhook_ssrf_blocks_cgnat_and_mapped_ipv6(self):
        import ipaddress
        import gadget_events

        for ip in ('100.100.100.200', '100.64.0.1', '127.0.0.1', '169.254.169.254',
                   '10.0.0.1', '::ffff:127.0.0.1', '::ffff:100.100.100.200', '::1', 'fc00::1'):
            self.assertFalse(gadget_events._is_public_ip(ipaddress.ip_address(ip)), ip)
        self.assertTrue(gadget_events._is_public_ip(ipaddress.ip_address('93.184.216.34')))
        with self.assertRaises(ValueError):
            gadget_events.validate_webhook_url('https://100.100.100.200/hook')

    def test_gadget_imports_rejects_non_deflate_compression_and_int64_min(self):
        import gadget_imports

        buf = io.BytesIO()
        with zipfile.ZipFile(buf, 'w', compression=zipfile.ZIP_LZMA) as zf:
            zf.writestr('smpl_poses.npy', b'x' * 64)
        with self.assertRaises(ValueError):
            gadget_imports.validate_npz(buf.getvalue())

        # int64 minimum (-2**63) in float-only array must be rejected cleanly without OverflowError.
        buf2 = io.BytesIO()
        with zipfile.ZipFile(buf2, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
            for name, arr in [
                ('smpl_poses.npy', np.full((30, 156), np.int64(-2**63), dtype=np.int64)),
                ('native_transl.npy', np.zeros((30, 3), dtype=np.float32)),
                ('native_keypoints3d.npy', np.zeros((30, 52, 3), dtype=np.float32)),
                ('fps.npy', np.asarray(30, dtype=np.int32)),
            ]:
                arr_buf = io.BytesIO()
                np.save(arr_buf, arr)
                zf.writestr(name, arr_buf.getvalue())
        with self.assertRaises(ValueError):
            gadget_imports.validate_npz(buf2.getvalue())

    def test_bvh_import_redos_linear_time(self):
        from g2h import bvh_import

        payload = b'\n' * 12000
        start = time.monotonic()
        with self.assertRaises(ValueError):
            bvh_import.read(payload)
        elapsed = time.monotonic() - start
        self.assertLess(elapsed, 0.5, f'BVH split took {elapsed:.3f}s (possible ReDoS)')

    def test_review_auth_rejects_dot_usernames_and_protects_jfc_reset_kick(self):
        from review_auth import Auth

        with tempfile.TemporaryDirectory() as tmp:
            auth = Auth(Path(tmp))
            for bad in ('.', '..', '.alice', 'alice.', 'a..b'):
                with self.assertRaises(ValueError, msg=bad):
                    auth.create(bad, 'valid-password-1234')
            auth.create('jfc', 'valid-password-1234', role='admin')
            auth.create('admin2', 'valid-password-1234', role='admin')
            with self.assertRaises(ValueError):
                auth.reset_password('jfc', actor='admin2')
            with self.assertRaises(ValueError):
                auth.kick('jfc', actor='admin2')
            with self.assertRaises(ValueError):
                auth.reset_password('admin2', actor='admin2')
            with self.assertRaises(ValueError):
                auth.kick('admin2', actor='admin2')

    def test_gadget_mcp_handles_nested_schema_without_required_and_manifest_blocks_traversal(self):
        import motionfarm
        import motionfarm_mcp

        schema = {
            'type': 'object',
            'properties': {
                'opts': {'type': 'object', 'properties': {'k': {'type': 'string'}}},
            },
        }
        motionfarm_mcp.validate(schema, {'opts': {'k': 'v'}})

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'out'
            out.mkdir()
            manifest = Path(tmp) / 'manifest.json'
            manifest.write_text(json.dumps({
                'items': [{'id': 'i1', 'workflow': 'retarget', 'motion_id': '../../escape', 'robot': 'unitree_g1_23dof'}],
            }), encoding='utf-8')
            with self.assertRaises(ValueError):
                motionfarm.run_manifest(None, manifest, out, 5)

    def test_multi_actor_and_object_response_reject_non_int_frames_and_1frame_drift(self):
        from g2h import human_interaction, human_rig, multi_actor, object_response
        from g2h.kimodo_adapter import fk
        from scipy.spatial.transform import Rotation

        rest, parents, _ = human_rig.definition()
        frames = 30
        poses = np.zeros((frames, 52, 3), dtype=np.float32)
        mats = Rotation.from_rotvec(poses.reshape(-1, 3)).as_matrix().reshape(frames, 52, 3, 3)
        kp3d, _ = fk(mats, rest, parents)
        arrays = {
            'native_keypoints3d': kp3d.astype(np.float32),
            'smpl_poses': poses.reshape(frames, 156),
            'native_transl': np.zeros((frames, 3), dtype=np.float32),
            'fps': np.asarray(30),
            'parents': parents,
            'rest_joints': rest,
        }
        objs = [{'id': 'box1', 'center_m': [0.0, 0.25, 0.5], 'size_m': [0.5, 0.5, 0.44], 'heading_deg': 0.0}]
        with self.assertRaises(ValueError):
            object_response.attach_object_to_motion(
                arrays, objs, {'object_id': 'box1', 'start_frame': float('inf'), 'end_frame': 20}, rest, parents
            )
        with self.assertRaises(ValueError):
            multi_actor.build_multi_plans({
                'duration': 2,
                'actors': [{'id': 'R1', 'x': 0, 'z': 0}, {'id': 'R2', 'x': 1, 'z': 0}],
                'interactions': [{'kind': 'co_carry', 'actors': [0, 1], 'start_frame': float('inf'), 'end_frame': 10}],
            })
        # 1-frame interaction window must not drift the box across the clip.
        plans = multi_actor.build_multi_plans({
            'duration': 2,
            'actors': [{'id': 'R1', 'x': 0, 'z': -1}, {'id': 'R2', 'x': 0, 'z': 1}],
            'interactions': [{'kind': 'co_carry', 'actors': [0, 1], 'start_frame': 0, 'end_frame': 1, 'to_xz_m': [5.0, 0.0]}],
        })
        prop = plans[0]['scene']['objects'][0]
        self.assertEqual(prop['trajectory'][-1]['center_m'], prop['center_m'])

        # Explicit None objects in actor scene must raise ValueError, not TypeError.
        with self.assertRaises(ValueError):
            multi_actor.build_multi_plans({
                'duration': 2,
                'objects': objs,
                'actors': [{
                    'id': 'R1', 'x': 0, 'z': -1,
                    'scene': {'kind': human_interaction.VERSION, 'objects': None, 'waypoints': [], 'keyframes': [], 'contacts': []},
                }],
            })

    def test_video_pose_returns_root_offset_for_recentered_segments(self):
        from g2h import video_pose

        frames = 240
        poses = np.zeros((frames, 156), dtype=np.float32)
        transl = np.zeros((frames, 3), dtype=np.float32)
        transl[:, 0] = np.linspace(0.0, 180.0, frames)
        rel = np.ones(frames, dtype=np.float32)
        shots = [{'start_frame': 0, 'end_frame': frames}]
        req, offset = video_pose.scene_conditions(
            {'smpl_poses': poses, 'native_transl': transl}, rel, shots, 149, 240, return_offset=True
        )
        self.assertGreater(offset[0], 100.0)
        self.assertAlmostEqual(offset[1], 0.0)
        self.assertAlmostEqual(offset[2], 0.0)
        self.assertEqual(req['duration'], 4)


if __name__ == '__main__':
    unittest.main()
