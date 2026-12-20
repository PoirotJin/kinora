"""External-runtime dispatcher for the optional Kora 2 Preview backend.

This sanitized server distribution does not bundle the private Kora 2 Preview
inference runtime or model weights. Install the external runtime under
`.vendor/kora2_runtime` (or set `MOTIONFARM_KORA2_RUNTIME_PATH`) to enable it.
"""
from __future__ import annotations

import importlib
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from g2h.generation_backend import kora2_paths


def _load_external_runner():
    runtime_dir = kora2_paths(ROOT)['runtime']
    if runtime_dir.is_dir():
        parent = str(runtime_dir.parent)
        if parent not in sys.path:
            sys.path.insert(0, parent)
    try:
        mod = importlib.import_module('kora2_runtime.worker')
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            'External Kora 2 Preview inference runtime is not installed. '
            'This sanitized server distribution only ships the backend adapter interface; '
            'install the external runtime at .vendor/kora2_runtime or set '
            'MOTIONFARM_KORA2_RUNTIME_PATH.'
        ) from exc
    runner = getattr(mod, 'run_batch', None)
    if not callable(runner):
        raise RuntimeError('External Kora 2 Preview runtime does not expose run_batch(args, state)')
    return runner


def run_batch(args, state):
    from g2h.inference_gateway import gateway_enabled, run_batch_via_gateway
    if gateway_enabled():
        return run_batch_via_gateway(args.batch)
    runner = _load_external_runner()
    return runner(args, state)
