"""Model-agnostic HTTP Inference Gateway client (protocol: kinora-inference-gateway-v1).

Dispatches generation, local repair, and splicing requests to a separate inference
service (loopback on the same GPU host or a remote hosted API) while keeping all
artifact contract verification (safe NPZ loading, canonical Human52 validation,
and exact exterior preservation for edits) inside the open-source Gateway.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import os
from pathlib import Path
import time
from typing import Any, Callable
import urllib.error
import urllib.parse
import urllib.request

import numpy as np

from g2h.motion_assets import REQUIRED, validate_motion

PROTOCOL = 'kinora-inference-gateway-v1'
MAX_JSON_BYTES = 1 * 1024 * 1024
MAX_ARTIFACT_BYTES = 64 * 1024 * 1024
_MODELS_CACHE_TTL_S = 5.0
_models_cache: dict[str, tuple[float, list[dict[str, Any]]]] = {}

_EXTERIOR_KEYS = (
    'native_keypoints3d',
    'native_transl',
    'native_root_rotations_mat',
    'native_rot6d',
    'smpl_poses',
    'smpl_trans',
    'smpl_Rh',
)


def gateway_url() -> str:
    raw = (os.environ.get('MOTIONFARM_INFERENCE_API_URL') or '').strip().rstrip('/')
    if not raw:
        return ''
    parsed = urllib.parse.urlparse(raw)
    if parsed.scheme not in ('http', 'https') or not parsed.netloc:
        raise ValueError('MOTIONFARM_INFERENCE_API_URL must be a valid http(s) URL')
    return raw


def gateway_enabled() -> bool:
    return bool((os.environ.get('MOTIONFARM_INFERENCE_API_URL') or '').strip())


def gateway_api_key() -> str:
    direct = (os.environ.get('MOTIONFARM_INFERENCE_API_KEY') or '').strip()
    if direct:
        return direct
    key_file = (os.environ.get('MOTIONFARM_INFERENCE_API_KEY_FILE') or '').strip()
    if key_file:
        path = Path(key_file).expanduser()
        if path.is_file():
            return path.read_text(encoding='utf-8').strip()
    return ''


def _http_timeout() -> float:
    try:
        val = float(os.environ.get('MOTIONFARM_INFERENCE_API_TIMEOUT_S', '30'))
    except ValueError:
        val = 30.0
    return max(2.0, min(300.0, val))


def _poll_interval() -> float:
    try:
        val = float(os.environ.get('MOTIONFARM_INFERENCE_API_POLL_S', '0.25'))
    except ValueError:
        val = 0.25
    return max(0.05, min(5.0, val))


def _redacted_url(url: str) -> str:
    parsed = urllib.parse.urlparse(url)
    host = parsed.hostname or ''
    if parsed.port:
        host = f'{host}:{parsed.port}'
    return f'{parsed.scheme}://{host}'


def _headers(extra: dict[str, str] | None = None) -> dict[str, str]:
    hdrs = {'User-Agent': 'Kinora-Gateway/1.0.10'}
    token = gateway_api_key()
    if token:
        hdrs['Authorization'] = f'Bearer {token}'
    if extra:
        hdrs.update(extra)
    return hdrs


def _request_bytes(
    method: str,
    path: str,
    *,
    payload: dict[str, Any] | None = None,
    timeout_s: float | None = None,
    max_bytes: int = MAX_JSON_BYTES,
) -> bytes:
    base = gateway_url()
    if not base:
        raise RuntimeError('MOTIONFARM_INFERENCE_API_URL is not configured')
    url = base + path
    body = None
    extra: dict[str, str] = {}
    if payload is not None:
        body = json.dumps(payload, ensure_ascii=False).encode('utf-8')
        extra['Content-Type'] = 'application/json; charset=utf-8'
    req = urllib.request.Request(url, data=body, headers=_headers(extra), method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout_s or _http_timeout()) as resp:
            data = resp.read(max_bytes + 1)
            if len(data) > max_bytes:
                raise RuntimeError(f'Inference gateway response exceeded {max_bytes} bytes')
            return data
    except urllib.error.HTTPError as exc:
        detail = ''
        try:
            err_body = exc.read(4096).decode('utf-8', errors='replace').strip()
            if err_body:
                parsed = json.loads(err_body)
                if isinstance(parsed, dict) and parsed.get('error'):
                    detail = str(parsed['error'])[:200]
                else:
                    detail = err_body[:200]
        except Exception:
            detail = ''
        msg = f'Inference gateway HTTP {exc.code}'
        if detail:
            msg = f'{msg}: {detail}'
        raise RuntimeError(msg) from None
    except urllib.error.URLError as exc:
        raise RuntimeError(f'Inference gateway unreachable: {exc.reason}') from None


def _request_json(
    method: str,
    path: str,
    *,
    payload: dict[str, Any] | None = None,
    timeout_s: float | None = None,
) -> dict[str, Any]:
    raw = _request_bytes(method, path, payload=payload, timeout_s=timeout_s, max_bytes=MAX_JSON_BYTES)
    data = json.loads(raw.decode('utf-8'))
    if not isinstance(data, dict):
        raise RuntimeError('Inference gateway returned non-object JSON')
    return data


def clear_models_cache() -> None:
    _models_cache.clear()


def fetch_models(*, use_cache: bool = True) -> list[dict[str, Any]]:
    base = gateway_url()
    if not base:
        return []
    now = time.monotonic()
    if use_cache and base in _models_cache:
        ts, cached = _models_cache[base]
        if now - ts < _MODELS_CACHE_TTL_S:
            return [dict(item) for item in cached]
    data = _request_json('GET', '/v1/models', timeout_s=min(5.0, _http_timeout()))
    models = data.get('models')
    if not isinstance(models, list):
        raise RuntimeError('Inference gateway /v1/models missing models list')
    cleaned = [dict(m) for m in models if isinstance(m, dict) and isinstance(m.get('id'), str)]
    _models_cache[base] = (now, cleaned)
    return [dict(item) for item in cleaned]


def model_readiness(model_id: str, *, require_edit: bool = False) -> dict[str, Any]:
    """Query Gateway readiness for a specific model (and optional repair/splice support)."""
    try:
        models = fetch_models()
    except Exception as exc:
        return {'available': False, 'reason': str(exc)[:200], 'model': model_id, 'mode': 'gateway_api_v1'}
    entry = next((m for m in models if m.get('id') == model_id), None)
    if entry is None:
        return {
            'available': False,
            'reason': f'Model {model_id} is not exposed by the configured inference gateway',
            'model': model_id,
            'mode': 'gateway_api_v1',
        }
    if not entry.get('available'):
        return {
            'available': False,
            'reason': str(entry.get('reason') or f'Model {model_id} is unavailable on inference gateway'),
            'model': model_id,
            'mode': 'gateway_api_v1',
        }
    if require_edit and not (entry.get('supports_repair') or entry.get('supports_splice')):
        return {
            'available': False,
            'reason': f'Model {model_id} does not support repair/splice on inference gateway',
            'model': model_id,
            'mode': 'gateway_api_v1',
        }
    return {'available': True, 'reason': '', 'model': model_id, 'mode': 'gateway_api_v1'}


def _load_npz_bytes(raw: bytes) -> dict[str, np.ndarray]:
    with np.load(io.BytesIO(raw), allow_pickle=False) as npz:
        return {k: npz[k] for k in npz.files}


def _verify_exterior_preservation(
    source_path: Path,
    candidate: dict[str, np.ndarray],
    start_frame: int,
    end_frame: int,
) -> dict[str, Any]:
    with np.load(source_path, allow_pickle=False) as src_npz:
        source = {k: src_npz[k] for k in src_npz.files}
    src_frames = int(source['native_transl'].shape[0])
    cand_frames = int(candidate['native_transl'].shape[0])
    if cand_frames != src_frames:
        raise ValueError(f'Edited artifact frame count mismatch: {cand_frames} != {src_frames}')
    if not (0 <= start_frame < end_frame <= src_frames):
        raise ValueError(f'Invalid edit interval [{start_frame}, {end_frame}) for {src_frames} frames')

    checked_keys: list[str] = []
    for key in _EXTERIOR_KEYS:
        if key not in source or key not in candidate:
            continue
        s_arr = np.asarray(source[key])
        c_arr = np.asarray(candidate[key])
        if s_arr.shape != c_arr.shape:
            raise ValueError(f'Edited array shape mismatch for {key}: {c_arr.shape} != {s_arr.shape}')
        if start_frame > 0 and not np.array_equal(s_arr[:start_frame], c_arr[:start_frame]):
            raise ValueError(f'Exterior preservation violated before start_frame in {key}')
        if end_frame < src_frames and not np.array_equal(s_arr[end_frame:], c_arr[end_frame:]):
            raise ValueError(f'Exterior preservation violated after end_frame in {key}')
        checked_keys.append(key)
    return {
        'exterior_verified': True,
        'checked_keys': checked_keys,
        'start_frame': int(start_frame),
        'end_frame': int(end_frame),
        'frames': src_frames,
    }


def _cancel_remote_job(job_id: str) -> None:
    try:
        _request_bytes('POST', f'/v1/jobs/{urllib.parse.quote(job_id, safe="")}/cancel', timeout_s=3.0)
    except Exception:
        pass


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + '\n', encoding='utf-8')
    os.replace(tmp, path)


def run_batch_via_gateway(
    batch_path: Path | str,
    *,
    timeout_s: int = 1800,
    cancelled: Callable[[], bool] = lambda: False,
) -> dict[str, Any]:
    """Execute every job in `batch.json` through the configured Inference Gateway API."""
    from g2h.generation_backend import validate_spec

    batch_file = Path(batch_path)
    jobs = json.loads(batch_file.read_text(encoding='utf-8'))
    if not isinstance(jobs, list) or not 1 <= len(jobs) <= 16:
        raise ValueError('Inference batch must have 1..16 jobs')

    started = time.perf_counter()
    deadline = time.monotonic() + min(1800, max(1, int(timeout_s)))
    base = gateway_url()
    redacted = _redacted_url(base)
    poll_base = _poll_interval()
    completed = 0

    for job in jobs:
        if cancelled():
            raise InterruptedError('Inference cancelled before dispatch')
        spec = job['spec']
        validate_spec(spec)
        motion_path = Path(job['motion'])
        if motion_path.exists():
            completed += 1
            continue

        edit = job.get('edit')
        operation = 'generate'
        payload: dict[str, Any] = {
            'protocol': PROTOCOL,
            'operation': operation,
            'request_id': str(job.get('id', motion_path.stem)),
            'spec': spec,
        }
        source_path: Path | None = None
        if isinstance(edit, dict):
            operation = 'splice' if (edit.get('staged_bridge') or edit.get('follow_root')) else 'repair'
            payload['operation'] = operation
            source_path = Path(edit['source']).resolve(strict=True)
            src_bytes = source_path.read_bytes()
            if len(src_bytes) > MAX_ARTIFACT_BYTES:
                raise ValueError('Edit source exceeds 64 MiB limit')
            src_sha = hashlib.sha256(src_bytes).hexdigest()
            if edit.get('source_sha256') and src_sha != edit['source_sha256']:
                raise ValueError('Edit source SHA-256 mismatch before gateway dispatch')
            edit_payload = {k: v for k, v in edit.items() if k != 'source'}
            edit_payload['source_sha256'] = src_sha
            edit_payload['source_npz_b64'] = base64.b64encode(src_bytes).decode('ascii')
            payload['edit'] = edit_payload

        submit = _request_json('POST', '/v1/jobs', payload=payload)
        remote_job_id = str(submit.get('job_id') or '').strip()
        if not remote_job_id:
            raise RuntimeError('Inference gateway did not return job_id')

        status_obj = submit
        poll_s = poll_base
        while True:
            status = str(status_obj.get('status') or '').lower()
            if status == 'succeeded':
                break
            if status == 'failed':
                err = str(status_obj.get('error') or 'Remote inference job failed')[:240]
                raise RuntimeError(err)
            if status == 'cancelled':
                raise InterruptedError('Remote inference job was cancelled')
            if cancelled():
                _cancel_remote_job(remote_job_id)
                raise InterruptedError('Inference cancelled')
            if time.monotonic() >= deadline:
                _cancel_remote_job(remote_job_id)
                raise TimeoutError('Inference gateway request timed out')
            time.sleep(min(poll_s, max(0.05, deadline - time.monotonic())))
            poll_s = min(1.0, poll_s * 1.35)
            status_obj = _request_json('GET', f'/v1/jobs/{urllib.parse.quote(remote_job_id, safe="")}')

        raw_npz = _request_bytes(
            'GET',
            f'/v1/jobs/{urllib.parse.quote(remote_job_id, safe="")}/artifact',
            max_bytes=MAX_ARTIFACT_BYTES,
        )
        arrays = _load_npz_bytes(raw_npz)
        missing = REQUIRED - set(arrays)
        if missing:
            raise ValueError(f'Gateway artifact missing required arrays: {sorted(missing)}')
        validate_motion(arrays)

        exterior_report = None
        if isinstance(edit, dict) and source_path is not None:
            exterior_report = _verify_exterior_preservation(
                source_path,
                arrays,
                int(edit['start_frame']),
                int(edit['end_frame']),
            )

        motion_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_npz = motion_path.with_suffix('.tmp')
        tmp_npz.write_bytes(raw_npz)
        meta_path = motion_path.with_suffix(motion_path.suffix + '.meta.json')
        remote_meta = status_obj.get('metadata') if isinstance(status_obj.get('metadata'), dict) else {}
        receipt = {
            'inference_mode': PROTOCOL,
            'gateway_endpoint': redacted,
            'operation': operation,
            'model': spec['model'],
            'effective_seed': spec.get('inference_seed', spec['seed']),
            'backend_job_id': remote_job_id,
            'artifact_sha256': hashlib.sha256(raw_npz).hexdigest(),
            'remote_metadata': remote_meta,
        }
        if exterior_report is not None:
            receipt['gateway_exterior_check'] = exterior_report
        _write_json_atomic(meta_path, receipt)
        os.replace(tmp_npz, motion_path)
        completed += 1

    return {
        'mode': PROTOCOL,
        'gateway_endpoint': redacted,
        'completed': completed,
        'seconds': round(time.perf_counter() - started, 3),
    }
