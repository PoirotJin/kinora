"""Unit tests for Kora 2 Preview backend integration (Option A alongside Kimodo)."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

from g2h.generation_backend import (
    HY_MODEL,
    KIMODO_MODEL,
    KORA2_ADAPTER,
    KORA2_MAX_SECONDS,
    KORA2_MODEL,
    KORA2_RECIPE,
    available_generation_models,
    kora2_paths,
    kora2_readiness,
    manifest_recipe,
    recipe_for_model,
    validate_spec,
)
from g2h.human_rig import load as load_human_rig
from g2h.kora2_adapter import (
    kinora_scene_to_static_boxes,
    to_kinora_arrays,
    transform_static_boxes_to_se2,
)
from g2h.motion_assets import REQUIRED, validate_motion


class Kora2BackendTests(unittest.TestCase):
    def test_recipe_and_spec_validation(self):
        recipe = recipe_for_model(KORA2_MODEL)
        self.assertEqual(recipe, KORA2_RECIPE)
        self.assertEqual(manifest_recipe({'generation': recipe}), KORA2_RECIPE)

        spec = {
            **KORA2_RECIPE,
            'text': '一个人自然地向前行走并向左转弯。',
            'duration_s': 8,
            'seed': 42,
            'representation': 'human_smplh_y_up_v1',
        }
        self.assertEqual(validate_spec(spec), KORA2_MODEL)

        bad_dur = dict(spec, duration_s=KORA2_MAX_SECONDS + 1)
        with self.assertRaises(ValueError):
            validate_spec(bad_dur)

        bad_recipe = dict(spec, adapter_version='wrong')
        with self.assertRaises(ValueError):
            validate_spec(bad_recipe)

    def test_native_human52_adapter_roundtrip(self):
        rest, parents = load_human_rig()
        frames = 60
        transl = np.zeros((frames, 3), dtype=np.float32)
        transl[:, 1] = 0.92
        transl[:, 2] = np.linspace(0.0, 1.5, frames, dtype=np.float32)
        rot6d = np.zeros((frames, 22, 6), dtype=np.float32)
        rot6d[..., 0] = 1.0
        rot6d[..., 4] = 1.0

        arrays, meta = to_kinora_arrays(transl, rot6d, rest, parents, fps=30)
        self.assertTrue(REQUIRED.issubset(set(arrays)))
        validate_motion(arrays)
        self.assertEqual(arrays['native_transl'].shape, (frames, 3))
        self.assertEqual(arrays['native_keypoints3d'].shape, (frames, 52, 3))
        self.assertEqual(arrays['smpl_poses'].shape, (frames, 156))
        self.assertEqual(meta['version'], KORA2_ADAPTER)
        self.assertEqual(meta['source_skeleton'], 'kora2_human52')
        self.assertEqual(meta['post_smooth'], 'savgol-7-3')

    def test_savgol_smoothing_suppresses_high_freq_jitter(self):
        rest, parents = load_human_rig()
        frames = 90
        t = np.arange(frames, dtype=np.float64)
        transl = np.zeros((frames, 3), dtype=np.float64)
        transl[:, 1] = 0.92 + 0.015 * ((-1.0) ** t)  # 15 Hz alternating frame jitter
        transl[:, 2] = np.linspace(0.0, 2.0, frames)
        rot6d = np.zeros((frames, 22, 6), dtype=np.float64)
        rot6d[..., 0] = 1.0
        rot6d[..., 4] = 1.0

        raw_arr, _ = to_kinora_arrays(transl, rot6d, rest, parents, fps=30, post_smooth=None)
        sm_arr, meta = to_kinora_arrays(transl, rot6d, rest, parents, fps=30, post_smooth='savgol-7-3')
        self.assertEqual(meta['post_smooth'], 'savgol-7-3')

        def jerk(arr):
            pts = (arr['native_keypoints3d'] + arr['native_transl'][:, None, :])[:, :22, :]
            d3 = pts[3:] - 3 * pts[2:-1] + 3 * pts[1:-2] - pts[:-3]
            return float(np.linalg.norm(d3, axis=-1).mean() * 1000.0)

        self.assertLess(jerk(sm_arr), jerk(raw_arr) * 0.25)
        # Preserve overall walking displacement
        self.assertAlmostEqual(float(sm_arr['native_transl'][-1, 2] - sm_arr['native_transl'][0, 2]), 2.0, delta=0.05)

    def test_scene_box_conversion_and_se2_transform(self):
        scene = {
            'kind': 'human_interaction_v1',
            'objects': [
                {'id': 'chair_1', 'center_m': [1.0, 0.25, 2.0], 'size_m': [0.5, 0.5, 0.5], 'heading_deg': 90.0},
                {'id': 'wall_1', 'center_m': [-1.0, 1.0, 0.0], 'size_m': [0.2, 2.0, 2.0], 'heading_deg': 0.0},
            ],
            'waypoints': [{'frame': 0, 'xz_m': [0.0, 0.0], 'heading_deg': 0.0}],
            'keyframes': [],
            'contacts': [],
        }
        boxes = kinora_scene_to_static_boxes(scene, frame_idx=0, total_frames=120)
        self.assertEqual(len(boxes), 2)
        self.assertTrue(boxes[0]['walkable'])
        self.assertFalse(boxes[1]['walkable'])

        local = transform_static_boxes_to_se2(boxes, np.array([1.0, 0.0, 2.0]), np.deg2rad(90.0))
        self.assertAlmostEqual(local[0]['center_m'][0], 0.0, places=5)
        self.assertAlmostEqual(local[0]['center_m'][2], 0.0, places=5)
        self.assertAlmostEqual(local[0]['heading_deg'], 0.0, places=5)

    def test_kora2_readiness_and_available_models(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Initially unavailable
            self.assertFalse(kora2_readiness(root)['available'])

            # Populate fake files + receipt
            paths = kora2_paths(root)
            py = root / '.kimodo-venv/bin/python'
            py.parent.mkdir(parents=True, exist_ok=True)
            py.write_text('#!/bin/sh\n')
            paths['checkpoint'].parent.mkdir(parents=True, exist_ok=True)
            paths['checkpoint'].write_bytes(b'ckpt')
            paths['qwen3'].mkdir(parents=True, exist_ok=True)
            q_files = [
                'config.json', 'tokenizer.json', 'tokenizer_config.json',
                'model.safetensors.index.json',
                'model-00001-of-00002.safetensors', 'model-00002-of-00002.safetensors',
            ]
            required = [paths['checkpoint']]
            for name in q_files:
                p = paths['qwen3'] / name
                p.write_bytes(b'{}')
                required.append(p)
            paths['ready'].write_text(json.dumps({
                'model': KORA2_MODEL,
                'smoke_test_passed': True,
                'files': {str(p.resolve()): [p.stat().st_size, p.stat().st_mtime_ns] for p in required},
            }))

            with patch.dict(os.environ, {'MOTIONFARM_GENERATOR_MODEL': KIMODO_MODEL}):
                self.assertTrue(kora2_readiness(root)['available'])
                models = available_generation_models(root)
                ids = [m['id'] for m in models]
                self.assertEqual(ids, [KIMODO_MODEL, KORA2_MODEL])
                kora = next(m for m in models if m['id'] == KORA2_MODEL)
                self.assertTrue(kora['available'])
                self.assertTrue(kora['supports_native_bilingual'])
                self.assertTrue(kora['supports_scene'])
                self.assertTrue(kora['preview'])

    def test_custom_submit_kora2_native_bilingual(self):
        from review_auth import Auth
        from review_custom import Custom

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            Auth(root / 'review').create('alice', 'temporary-password-123')
            custom = Custom(root)
            with patch('g2h.generation_backend.kora2_readiness', return_value={'available': True, 'reason': '', 'model': KORA2_MODEL}), \
                 patch.dict(os.environ, {'MOTIONFARM_GENERATOR_MODEL': KIMODO_MODEL}):
                res = custom.submit({
                    'request_id': 'kora2_preview_test_01',
                    'description': '一个人向前小跑几步然后原地起跳挥手',
                    'n': 1,
                    'duration': 6,
                    'generator_model': KORA2_MODEL,
                    'prompt_mode': 'native',
                }, 'alice')
                self.assertEqual(res['request_id'], 'kora2_preview_test_01')

                # Idempotent replay succeeds
                replay = custom.submit({
                    'request_id': 'kora2_preview_test_01',
                    'description': '一个人向前小跑几步然后原地起跳挥手',
                    'n': 1,
                    'duration': 6,
                    'generator_model': KORA2_MODEL,
                    'prompt_mode': 'native',
                }, 'alice')
                self.assertEqual(replay['request_id'], 'kora2_preview_test_01')

                # Native mode rejected for Kimodo
                with self.assertRaises(ValueError):
                    custom.submit({
                        'request_id': 'kimodo_native_fail_01',
                        'description': '一个人向前走',
                        'n': 1,
                        'duration': 6,
                        'generator_model': KIMODO_MODEL,
                        'prompt_mode': 'native',
                    }, 'alice')

                status = custom.status({'username': 'alice', 'role': 'user'})
                self.assertEqual(status['jobs'][0]['generator_model'], KORA2_MODEL)

    def test_external_runtime_missing_refuses_cleanly(self):
        from collection_kora2 import run_batch

        with self.assertRaises(RuntimeError) as ctx:
            run_batch(None, {})
        self.assertIn('External Kora 2 Preview inference runtime is not installed', str(ctx.exception))


if __name__ == '__main__':
    unittest.main()
