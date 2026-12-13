#!/usr/bin/env python3
"""Offline smoke validation for Kora 2 Preview; writes ckpts/kora2/ready.json on pass."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

from g2h.generation_backend import KORA2_MODEL, KORA2_RECIPE, kora2_paths, kora2_readiness


def main() -> int:
    paths = kora2_paths(ROOT)
    required = [
        paths['checkpoint'],
        paths['qwen3'] / 'config.json',
        paths['qwen3'] / 'tokenizer.json',
        paths['qwen3'] / 'tokenizer_config.json',
        paths['qwen3'] / 'model.safetensors.index.json',
        paths['qwen3'] / 'model-00001-of-00002.safetensors',
        paths['qwen3'] / 'model-00002-of-00002.safetensors',
    ]
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        raise FileNotFoundError('Missing Kora 2 files: ' + ', '.join(missing))

    import numpy as np
    import torch
    from collection_kora2 import run_batch

    t0 = time.monotonic()
    with tempfile.TemporaryDirectory(prefix='kora2_smoke_') as tmp:
        tmp_dir = Path(tmp)
        jobs = [
            {
                'id': 'smoke_zh_4s',
                'spec': {
                    **KORA2_RECIPE,
                    'text': '一个人自然地向前走几步，然后挥挥手打招呼。',
                    'duration_s': 4,
                    'seed': 202601,
                    'representation': 'human_smplh_y_up_v1',
                },
                'features': str(tmp_dir / 'zh_4s.pt'),
                'motion': str(tmp_dir / 'zh_4s.npz'),
            },
            {
                'id': 'smoke_en_8s',
                'spec': {
                    **KORA2_RECIPE,
                    'text': 'A person walks forward steadily, turns smoothly to the left, and stops in balance.',
                    'duration_s': 8,
                    'seed': 202602,
                    'representation': 'human_smplh_y_up_v1',
                },
                'features': str(tmp_dir / 'en_8s.pt'),
                'motion': str(tmp_dir / 'en_8s.npz'),
            },
        ]
        batch_path = tmp_dir / 'batch.json'
        batch_path.write_text(json.dumps(jobs, ensure_ascii=False))
        args = SimpleNamespace(stage='run', batch=batch_path, model=KORA2_MODEL, persistent=False)
        state = {}
        result = run_batch(args, state)
        peak_gib = torch.cuda.max_memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0

        from g2h.motion_assets import REQUIRED, validate_motion
        for job, expected_frames in zip(jobs, (120, 240)):
            with np.load(job['motion']) as npz:
                arrays = {k: npz[k] for k in npz.files}
            missing_keys = REQUIRED - set(arrays)
            if missing_keys:
                raise ValueError(f'{job["id"]} missing required keys: {sorted(missing_keys)}')
            validate_motion(arrays)
            if len(arrays['native_transl']) != expected_frames:
                raise ValueError(f'{job["id"]} frame mismatch: {len(arrays["native_transl"])} != {expected_frames}')
            pts = arrays['native_keypoints3d'] + arrays['native_transl'][:, None, :]
            foot_min = float(pts[:, (7, 8, 10, 11), 1].min())
            if foot_min < -0.05 or not np.isfinite(pts).all():
                raise ValueError(f'{job["id"]} invalid foot height {foot_min:.4f}')
            body = pts[:, :22, :]
            d3 = body[3:] - 3 * body[2:-1] + 3 * body[1:-2] - body[:-3]
            jerk_mm = float(np.linalg.norm(d3, axis=-1).mean() * 1000.0)
            vel = np.diff(body, axis=0) * 30.0
            fft = np.abs(np.fft.rfft(vel, axis=0)) ** 2
            freqs = np.fft.rfftfreq(len(vel), 1.0 / 30.0)
            hf_pct = float(fft[freqs >= 6.0].sum() / max(fft.sum(), 1e-12) * 100.0)
            print(f'SMOKE_OK {job["id"]}: frames={expected_frames}, foot_min_y={foot_min:.4f}m, jerk={jerk_mm:.2f}mm/f3, HF>=6Hz={hf_pct:.2f}%', flush=True)

    receipt = {
        'model': KORA2_MODEL,
        'smoke_test_passed': True,
        'validated_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'elapsed_seconds': round(time.monotonic() - t0, 2),
        'peak_vram_gib': round(peak_gib, 2),
        'result': result,
        'files': {str(p.resolve()): [p.stat().st_size, p.stat().st_mtime_ns] for p in required},
    }
    tmp_ready = paths['ready'].with_suffix('.tmp')
    tmp_ready.write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
    os.replace(tmp_ready, paths['ready'])

    check = kora2_readiness(ROOT)
    if not check['available']:
        raise RuntimeError('Readiness check failed right after smoke write: ' + str(check))
    print(f'KORA2_READY_OK peak_vram_gib={peak_gib:.2f} elapsed={receipt["elapsed_seconds"]}s', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
