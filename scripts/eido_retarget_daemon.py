"""Persistent CUDA/CPU EIDO retargeting daemon over Unix domain socket (including native 27-DoF CASBOT02)."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import gc
import hashlib
import json
import logging
import os
from pathlib import Path
import signal
import socket
import socketserver
import struct
import sys
import threading
import time
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[1]
EIDO27_ROOT = PROJECT / "eido_27dof"
if str(EIDO27_ROOT) not in sys.path:
    sys.path.insert(0, str(EIDO27_ROOT))

import kinora_retarget_accel as accel

SOCK_PATH = os.environ.get("KINORA_EIDO_SOCK", "/run/motionfarm-eido.sock")
DEFAULT_DEVICE = os.environ.get("KINORA_EIDO_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
CKPT_27_PATH = Path(os.environ.get("KINORA_EIDO27_CKPT", str(EIDO27_ROOT / "checkpoints/pd_spectral_eido_casbot02_27dof.pt")))
GPU_LOCK = threading.Lock()
LOG = logging.getLogger("eido-daemon")
CACHE_MAX_ENTRIES = max(0, int(os.environ.get("KINORA_EIDO_CACHE_MAX", "2")))
IDLE_RELEASE_S = max(5.0, float(os.environ.get("KINORA_EIDO_IDLE_RELEASE_S", "25")))
VRAM_SOFT_LIMIT_BYTES = max(256, int(os.environ.get("KINORA_EIDO_VRAM_SOFT_LIMIT_MIB", "1536"))) * 1024 * 1024
VRAM_HARD_LIMIT_BYTES = max(1024, int(os.environ.get("KINORA_EIDO_VRAM_HARD_LIMIT_MIB", "6144"))) * 1024 * 1024
GC_EVERY_N_JOBS = max(1, int(os.environ.get("KINORA_EIDO_GC_EVERY", "32")))

_EIDO27_STATE: dict | None = None
_CKPT_SHA_CACHE: dict[str, str] = {}
_LAST_GPU_ACTIVITY: float = time.monotonic()
_IDLE_FLUSHED: bool = False
_GPU_JOB_COUNT: int = 0
_GPU_EXECUTOR: ThreadPoolExecutor | None = None
_SERVER_REF = None
_RECYCLE_TRIGGERED = threading.Event()


def _get_gpu_executor() -> ThreadPoolExecutor:
    global _GPU_EXECUTOR
    if _GPU_EXECUTOR is None:
        _GPU_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="eido-gpu")
    return _GPU_EXECUTOR


def _vram_mib() -> tuple[float, float]:
    if not torch.cuda.is_available():
        return 0.0, 0.0
    return (
        torch.cuda.memory_allocated() / (1024.0 * 1024.0),
        torch.cuda.memory_reserved() / (1024.0 * 1024.0),
    )


def _check_vram_hard_watermark() -> None:
    if not torch.cuda.is_available() or _RECYCLE_TRIGGERED.is_set():
        return
    alloc = int(torch.cuda.memory_allocated())
    if alloc <= VRAM_HARD_LIMIT_BYTES:
        return
    # Force an aggressive cleanup first before deciding to recycle
    evicted, before, after = _release_gpu_caches(clear_all=True, force_empty_cache=True)
    alloc_after = int(torch.cuda.memory_allocated())
    LOG.warning(
        "VRAM hard-watermark check: alloc=%.1f MiB (limit=%.1f MiB), evicted=%d, res %.1f -> %.1f MiB",
        alloc_after / (1024.0 * 1024.0),
        VRAM_HARD_LIMIT_BYTES / (1024.0 * 1024.0),
        evicted,
        before / (1024.0 * 1024.0),
        after / (1024.0 * 1024.0),
    )
    if alloc_after > VRAM_HARD_LIMIT_BYTES and _SERVER_REF is not None:
        _RECYCLE_TRIGGERED.set()
        LOG.error(
            "Allocated VRAM %.1f MiB still exceeds hard limit %.1f MiB after cleanup; "
            "triggering graceful daemon recycle for systemd restart",
            alloc_after / (1024.0 * 1024.0),
            VRAM_HARD_LIMIT_BYTES / (1024.0 * 1024.0),
        )
        threading.Thread(target=_SERVER_REF.shutdown, name="eido-recycle", daemon=True).start()


def _file_sha256_cached(path: Path) -> str:
    key = str(path.resolve())
    try:
        st = path.stat()
        cache_key = f"{key}:{st.st_size}:{int(st.st_mtime)}"
    except OSError:
        return ""
    if cache_key in _CKPT_SHA_CACHE:
        return _CKPT_SHA_CACHE[cache_key]
    h = hashlib.sha256()
    try:
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
    except OSError:
        return ""
    digest = h.hexdigest()
    _CKPT_SHA_CACHE[cache_key] = digest
    return digest


def _accel_code_sha256() -> str:
    mod_file = getattr(accel, "__file__", None)
    if mod_file:
        p = Path(mod_file)
        if p.is_file():
            return _file_sha256_cached(p)
    return hashlib.sha256(str(getattr(accel, "ENGINE_VERSION", "kinora-accel")).encode("utf-8")).hexdigest()


def _family_ckpt_sha256(family: str) -> str:
    if family == "casbot02_27dof":
        st = _EIDO27_STATE
        if st and st.get("ckpt_sha256"):
            return str(st["ckpt_sha256"])
        if CKPT_27_PATH.is_file():
            return _file_sha256_cached(CKPT_27_PATH)
        return ""
    return _accel_code_sha256()


def _trim_mapping(mapping, max_entries: int) -> int:
    if not isinstance(mapping, dict):
        return 0
    before = len(mapping)
    if max_entries <= 0:
        mapping.clear()
        return before
    while len(mapping) > max_entries:
        mapping.pop(next(iter(mapping)))
    return before - len(mapping)


def _trim_all_gpu_caches(max_entries: int) -> int:
    evicted = 0
    for mod_name, attr_names in (
        ("kinora_retarget_accel._spectral", ("_SPECTRAL_MAT_CACHE",)),
        ("kinora_retarget_accel._solver", ("_MIN_JERK_CHOL_CACHE",)),
        ("g2h.pd_spectral_eido", ("_SPECTRAL_MAT_CACHE", "_DECAY_MAT_CACHE", "_CUBIC_RESAMPLE_CACHE")),
        ("g2h.meta_retarget", ("_MIN_JERK_CHOL_CACHE", "_FIR_KERNEL_CACHE")),
    ):
        mod = sys.modules.get(mod_name)
        if mod is None:
            continue
        for attr in attr_names:
            evicted += _trim_mapping(getattr(mod, attr, None), max_entries)
    return evicted


def _release_gpu_caches(*, clear_all: bool = False, force_empty_cache: bool = False) -> tuple[int, int, int]:
    """Trim or clear GPU matrix caches and reclaim PyTorch reserved VRAM. Must be called under GPU_LOCK."""
    reserved_before = int(torch.cuda.memory_reserved()) if torch.cuda.is_available() else 0
    over_budget = reserved_before > VRAM_SOFT_LIMIT_BYTES
    evicted = _trim_all_gpu_caches(0 if (clear_all or over_budget) else CACHE_MAX_ENTRIES)
    if not torch.cuda.is_available():
        return evicted, 0, 0
    if clear_all or force_empty_cache or evicted > 0 or over_budget:
        gc.collect()
        torch.cuda.empty_cache()
    reserved_after = int(torch.cuda.memory_reserved())
    return evicted, reserved_before, reserved_after


def _idle_vram_reaper(stop_event: threading.Event) -> None:
    global _IDLE_FLUSHED
    poll_s = min(10.0, max(2.0, IDLE_RELEASE_S / 4.0))
    while not stop_event.wait(poll_s):
        if _IDLE_FLUSHED:
            continue
        if time.monotonic() - _LAST_GPU_ACTIVITY < IDLE_RELEASE_S:
            continue
        if not GPU_LOCK.acquire(blocking=False):
            continue
        try:
            if not _IDLE_FLUSHED and (time.monotonic() - _LAST_GPU_ACTIVITY) >= IDLE_RELEASE_S:
                evicted, before, after = _release_gpu_caches(clear_all=True, force_empty_cache=True)
                _IDLE_FLUSHED = True
                if evicted > 0 or before > after:
                    LOG.info(
                        "Idle VRAM cleanup: evicted=%d cached ops, torch reserved %.1f -> %.1f MiB",
                        evicted, before / (1024 * 1024), after / (1024 * 1024),
                    )
        except Exception as exc:
            LOG.warning("Idle VRAM cleanup failed: %s", exc)
        finally:
            GPU_LOCK.release()


def _load_eido27():
    global _EIDO27_STATE
    if _EIDO27_STATE is not None:
        return _EIDO27_STATE
    if not CKPT_27_PATH.is_file():
        return None
    from g2h.eido_casbot02_27dof import (
        ENGINE_VERSION_27,
        PrimalDualEidoNet27,
        make_casbot02_27_robot,
    )
    ckpt = torch.load(CKPT_27_PATH, map_location="cpu", weights_only=False)
    dev = DEFAULT_DEVICE
    robot = make_casbot02_27_robot(dev)
    net = PrimalDualEidoNet27(
        in_dim=int(ckpt["in_dim"]),
        d_model=int(ckpt["d_model"]),
        num_steps=int(ckpt["num_steps"]),
        use_primal_dual=bool(ckpt["use_primal_dual"]),
        use_spectral=bool(ckpt["use_spectral"]),
        spectral_fc_q=float(ckpt["spectral_fc_q"]),
        spectral_fc_r=float(ckpt["spectral_fc_r"]),
    ).to(dev)
    net.load_state_dict(ckpt["model_state_dict"])
    net.eval()
    _EIDO27_STATE = {
        "robot": robot,
        "net": net,
        "engine_version": str(ckpt.get("engine_version", ENGINE_VERSION_27)),
        "ckpt_path": str(CKPT_27_PATH),
        "ckpt_sha256": _file_sha256_cached(CKPT_27_PATH),
    }
    LOG.info("Loaded native 27-DoF CASBOT02 EIDO checkpoint %s on %s", CKPT_27_PATH, dev)
    return _EIDO27_STATE


def _recv_exact(conn: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("unexpected EOF")
        buf.extend(chunk)
    return bytes(buf)


def _send_msg(conn: socket.socket, header: dict, payload: bytes = b"") -> None:
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    conn.sendall(struct.pack(">II", len(hdr_bytes), len(payload)))
    conn.sendall(hdr_bytes)
    if payload:
        conn.sendall(payload)


def _recv_msg(conn: socket.socket) -> tuple[dict, bytes]:
    hlen, plen = struct.unpack(">II", _recv_exact(conn, 8))
    if hlen > 1_000_000 or plen > 512_000_000:
        raise ValueError("message too large")
    hdr = json.loads(_recv_exact(conn, hlen).decode("utf-8"))
    payload = _recv_exact(conn, plen) if plen else b""
    return hdr, payload


def _chunked_accel_retarget(kp: np.ndarray, tr: np.ndarray, family: str, src_fps: float, dev: str,
                            chunk_frames: int = 900, overlap_frames: int = 90) -> dict:
    """Overlap-chunked 23-DoF/G1 retargeting so multi-minute clips keep O(1) GPU memory and fast Cholesky solves."""
    t_total = len(kp)
    if t_total <= chunk_frames:
        res = accel.retarget_human52(kp, tr, family, src_fps=src_fps, device=dev, return_canonical=False)
        res["chunks"] = 1
        return res

    rp_out = None
    rq_out = None
    qf_out = None
    joint_names = None
    all_passed = True
    leg_scale = 1.0
    stride = max(60, chunk_frames - overlap_frames)
    start = 0
    chunks = 0

    while start < t_total:
        end = min(t_total, start + chunk_frames)
        if end == t_total and start > 0 and (end - start) < max(120, overlap_frames + 30):
            start = max(0, t_total - chunk_frames)
        sub = accel.retarget_human52(kp[start:end], tr[start:end], family, src_fps=src_fps, device=dev, return_canonical=False)
        _release_gpu_caches(clear_all=False, force_empty_cache=False)
        rp_c = np.asarray(sub["root_pos"], dtype=np.float64).copy()
        rq_c = np.asarray(sub["root_quat_wxyz"], dtype=np.float64).copy()
        qf_c = np.asarray(sub["q_full"], dtype=np.float64).copy()
        all_passed = all_passed and bool(sub.get("passed", True))
        leg_scale = float(sub.get("leg_scale", 1.0))
        joint_names = list(sub["joint_names"])
        chunks += 1

        if rp_out is None:
            rp_out = np.zeros((t_total, 3), dtype=np.float64)
            rq_out = np.zeros((t_total, 4), dtype=np.float64)
            qf_out = np.zeros((t_total, qf_c.shape[1]), dtype=np.float64)
            rp_out[:end] = rp_c
            rq_out[:end] = rq_c
            qf_out[:end] = qf_c
        else:
            ov = min(overlap_frames, end - start)
            w = (0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, ov))))[:, None]
            xy_bias = np.median(rp_out[start:start + ov, :2] - rp_c[:ov, :2], axis=0)
            rp_c[:, :2] += xy_bias[None, :]
            rp_out[start:start + ov] = (1.0 - w) * rp_out[start:start + ov] + w * rp_c[:ov]
            qf_out[start:start + ov] = (1.0 - w) * qf_out[start:start + ov] + w * qf_c[:ov]
            for k in range(ov):
                q_prev = rq_out[start + k]
                q_next = rq_c[k]
                if float(np.dot(q_prev, q_next)) < 0.0:
                    q_next = -q_next
                q_blend = (1.0 - w[k, 0]) * q_prev + w[k, 0] * q_next
                rq_out[start + k] = q_blend / max(float(np.linalg.norm(q_blend)), 1e-8)
            if end > start + ov:
                rp_out[start + ov:end] = rp_c[ov:]
                qf_out[start + ov:end] = qf_c[ov:]
                rq_tail = rq_c[ov:].copy()
                if len(rq_tail):
                    prev_q = rq_out[start + ov - 1]
                    for k in range(len(rq_tail)):
                        if float(np.dot(prev_q, rq_tail[k])) < 0.0:
                            rq_tail[k] = -rq_tail[k]
                        prev_q = rq_tail[k]
                    rq_out[start + ov:end] = rq_tail

        if end >= t_total:
            break
        start += stride

    return {
        "root_pos": rp_out,
        "root_quat_wxyz": rq_out,
        "q_full": qf_out,
        "joint_names": joint_names or [],
        "fps": float(src_fps),
        "passed": all_passed,
        "leg_scale": leg_scale,
        "chunks": chunks,
    }


def _run_retarget_on_gpu_thread(kp: np.ndarray, tr: np.ndarray, family: str, src_fps: float, device: str | None, parameters: dict | None = None) -> dict:
    global _LAST_GPU_ACTIVITY, _IDLE_FLUSHED, _GPU_JOB_COUNT
    if family == "casbot02_27dof":
        st = _load_eido27()
        if st is None:
            raise RuntimeError("casbot02_27dof checkpoint not available")
        from g2h.eido_casbot02_27dof import retarget_human52_27dof
        with GPU_LOCK:
            try:
                res = None
                for chunk_try in (900, 450, 240):
                    try:
                        res = retarget_human52_27dof(
                            st["robot"], st["net"], kp, tr,
                            src_fps=src_fps, chunk_frames=chunk_try, parameters=parameters,
                        )
                        break
                    except torch.cuda.OutOfMemoryError:
                        LOG.warning(
                            "CUDA OOM in casbot02_27dof (frames=%d, chunk=%d); clearing GPU caches",
                            len(kp), chunk_try,
                        )
                        _release_gpu_caches(clear_all=True, force_empty_cache=True)
                        if chunk_try == 240:
                            raise
            finally:
                _GPU_JOB_COUNT += 1
                _LAST_GPU_ACTIVITY = time.monotonic()
                _IDLE_FLUSHED = False
                periodic = (_GPU_JOB_COUNT % GC_EVERY_N_JOBS == 0)
                _release_gpu_caches(clear_all=False, force_empty_cache=periodic)
                _check_vram_hard_watermark()
        res["engine_version"] = st["engine_version"]
        res["eido_checkpoint_sha256"] = st.get("ckpt_sha256") or _file_sha256_cached(CKPT_27_PATH)
        return res

    dev = device or DEFAULT_DEVICE
    if dev.startswith("cuda"):
        with GPU_LOCK:
            try:
                out = _chunked_accel_retarget(kp, tr, family, src_fps, dev)
                out["eido_checkpoint_sha256"] = _accel_code_sha256()
                return out
            except torch.cuda.OutOfMemoryError:
                LOG.warning("CUDA OOM; falling back to CPU for family=%s frames=%d", family, len(kp))
                _release_gpu_caches(clear_all=True, force_empty_cache=True)
            finally:
                _GPU_JOB_COUNT += 1
                _LAST_GPU_ACTIVITY = time.monotonic()
                _IDLE_FLUSHED = False
                periodic = (_GPU_JOB_COUNT % GC_EVERY_N_JOBS == 0)
                _release_gpu_caches(clear_all=False, force_empty_cache=periodic)
                _check_vram_hard_watermark()
    out = _chunked_accel_retarget(kp, tr, family, src_fps, "cpu")
    out["eido_checkpoint_sha256"] = _accel_code_sha256()
    return out


def _run_retarget(kp: np.ndarray, tr: np.ndarray, family: str, src_fps: float, device: str | None, parameters: dict | None = None) -> dict:
    if threading.current_thread().name.startswith("eido-gpu"):
        return _run_retarget_on_gpu_thread(kp, tr, family, src_fps, device, parameters=parameters)
    return _get_gpu_executor().submit(
        _run_retarget_on_gpu_thread, kp, tr, family, src_fps, device, parameters
    ).result()


class Handler(socketserver.BaseRequestHandler):
    def handle(self):
        self.request.settimeout(600.0)
        try:
            hdr, payload = _recv_msg(self.request)
            op = hdr.get("op")
            if op == "info":
                fams = list(accel.SUPPORTED_FAMILIES)
                e27 = _load_eido27()
                if e27 is not None and "casbot02_27dof" not in fams:
                    fams.append("casbot02_27dof")
                _send_msg(self.request, {
                    "ok": True,
                    "supported_families": fams,
                    "engine_version": str(getattr(accel, "ENGINE_VERSION", "kinora-accel-2.0.0")),
                    "engine_version_27dof": e27["engine_version"] if e27 is not None else None,
                    "eido_checkpoint_sha256": {
                        "casbot02_27dof": e27["ckpt_sha256"] if e27 is not None else "",
                        "casbot02": _accel_code_sha256(),
                        "g1": _accel_code_sha256(),
                    },
                    "supports_custom_parameters": e27 is not None,
                    "device": DEFAULT_DEVICE,
                    "vram_allocated_mib": round(_vram_mib()[0], 2),
                    "vram_reserved_mib": round(_vram_mib()[1], 2),
                    "gpu_jobs": _GPU_JOB_COUNT,
                })
                return
            if op == "reload_checkpoints":
                global _EIDO27_STATE
                with GPU_LOCK:
                    _EIDO27_STATE = None
                    _release_gpu_caches(clear_all=True, force_empty_cache=True)
                    e27 = _load_eido27()
                _send_msg(self.request, {
                    "ok": True,
                    "reloaded_27dof": e27 is not None,
                    "ckpt_path": e27["ckpt_path"] if e27 is not None else None,
                })
                LOG.info("Hot-reloaded EIDO checkpoints on request")
                return
            if op == "retarget":
                kp_shape = tuple(hdr["kp_shape"])
                tr_shape = tuple(hdr["tr_shape"])
                kp_nbytes = int(np.prod(kp_shape)) * 8
                tr_nbytes = int(np.prod(tr_shape)) * 8
                if len(payload) != kp_nbytes + tr_nbytes:
                    raise ValueError("payload size mismatch")
                kp = np.frombuffer(payload[:kp_nbytes], dtype="<f8").reshape(kp_shape).copy()
                tr = np.frombuffer(payload[kp_nbytes:], dtype="<f8").reshape(tr_shape).copy()
                t0 = time.perf_counter()
                res = _run_retarget(kp, tr, str(hdr["family"]), float(hdr["src_fps"]), hdr.get("device"), parameters=hdr.get("parameters"))
                dt = time.perf_counter() - t0
                rp = np.ascontiguousarray(res["root_pos"], dtype="<f8")
                rq = np.ascontiguousarray(res["root_quat_wxyz"], dtype="<f8")
                qf = np.ascontiguousarray(res["q_full"], dtype="<f8")
                out_payload = rp.tobytes() + rq.tobytes() + qf.tobytes()
                _send_msg(self.request, {
                    "ok": True,
                    "joint_names": list(res["joint_names"]),
                    "fps": float(res.get("fps", hdr["src_fps"])),
                    "passed": bool(res.get("passed", True)),
                    "leg_scale": float(res.get("leg_scale", 1.0)),
                    "chunks": int(res.get("chunks", 1)),
                    "engine_version": res.get("engine_version") or str(getattr(accel, "ENGINE_VERSION", "kinora-accel-2.0.0")),
                    "eido_checkpoint_sha256": res.get("eido_checkpoint_sha256") or _family_ckpt_sha256(str(hdr["family"])),
                    "shapes": {"root_pos": list(rp.shape), "root_quat_wxyz": list(rq.shape), "q_full": list(qf.shape)},
                    "solve_s": round(dt, 4),
                }, out_payload)
                LOG.info("retarget job=%s family=%s frames=%d chunks=%d solve=%.3fs (%.1f fps)", hdr.get("job_id") or "-", hdr["family"], kp_shape[0], int(res.get("chunks", 1)), dt, kp_shape[0] / max(dt, 1e-6))
                return
            _send_msg(self.request, {"ok": False, "error": f"unknown op: {op}"})
        except Exception as exc:
            LOG.exception("request failed")
            try:
                _send_msg(self.request, {"ok": False, "error": str(exc)})
            except Exception:
                pass


class ThreadingUnixServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True
    allow_reuse_address = True


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    sock_p = Path(SOCK_PATH)
    sock_p.parent.mkdir(parents=True, exist_ok=True)
    if sock_p.exists():
        sock_p.unlink()

    # Warm up legacy CUDA/CPU runtimes
    for fam in accel.SUPPORTED_FAMILIES:
        try:
            kp0 = np.zeros((16, 52, 3), dtype=np.float64)
            kp0[:, 0, 1] = 0.95; kp0[:, 1, :] = [0.1, 0.85, 0.0]; kp0[:, 2, :] = [-0.1, 0.85, 0.0]
            kp0[:, 4, :] = [0.1, 0.45, 0.0]; kp0[:, 5, :] = [-0.1, 0.45, 0.0]
            kp0[:, 7, :] = [0.1, 0.05, 0.0]; kp0[:, 8, :] = [-0.1, 0.05, 0.0]
            kp0[:, 9, :] = [0.0, 1.35, 0.0]; kp0[:, 12, :] = [0.0, 1.45, 0.0]
            kp0[:, 16, :] = [0.2, 1.35, 0.0]; kp0[:, 17, :] = [-0.2, 1.35, 0.0]
            kp0[:, 18, :] = [0.4, 1.35, 0.0]; kp0[:, 19, :] = [-0.4, 1.35, 0.0]
            kp0[:, 20, :] = [0.6, 1.35, 0.0]; kp0[:, 21, :] = [-0.6, 1.35, 0.0]
            _run_retarget(kp0, np.zeros((16, 3), dtype=np.float64), fam, 30.0, DEFAULT_DEVICE)
            LOG.info("Warmed up legacy family=%s on device=%s", fam, DEFAULT_DEVICE)
        except Exception as exc:
            LOG.warning("Warmup failed for family=%s: %s", fam, exc)

    # Warm up native 27-DoF CASBOT02 EIDO if checkpoint is present
    try:
        st = _load_eido27()
        if st is not None:
            kp0 = np.zeros((16, 52, 3), dtype=np.float64)
            kp0[:, 0, 1] = 0.95; kp0[:, 1, :] = [0.1, 0.85, 0.0]; kp0[:, 2, :] = [-0.1, 0.85, 0.0]
            kp0[:, 4, :] = [0.1, 0.45, 0.0]; kp0[:, 5, :] = [-0.1, 0.45, 0.0]
            kp0[:, 7, :] = [0.1, 0.05, 0.0]; kp0[:, 8, :] = [-0.1, 0.05, 0.0]
            kp0[:, 9, :] = [0.0, 1.35, 0.0]; kp0[:, 12, :] = [0.0, 1.45, 0.0]
            kp0[:, 16, :] = [0.2, 1.35, 0.0]; kp0[:, 17, :] = [-0.2, 1.35, 0.0]
            kp0[:, 18, :] = [0.4, 1.35, 0.0]; kp0[:, 19, :] = [-0.4, 1.35, 0.0]
            kp0[:, 20, :] = [0.6, 1.35, 0.0]; kp0[:, 21, :] = [-0.6, 1.35, 0.0]
            _run_retarget(kp0, np.zeros((16, 3), dtype=np.float64), "casbot02_27dof", 30.0, DEFAULT_DEVICE)
            LOG.info("Warmed up native 27-DoF CASBOT02 EIDO on device=%s", DEFAULT_DEVICE)
    except Exception as exc:
        LOG.warning("27-DoF warmup failed: %s", exc)

    with GPU_LOCK:
        _release_gpu_caches(clear_all=True, force_empty_cache=True)

    stop_reaper = threading.Event()
    reaper = threading.Thread(target=_idle_vram_reaper, args=(stop_reaper,), name="eido-vram-reaper", daemon=True)
    reaper.start()

    global _SERVER_REF
    server = ThreadingUnixServer(str(sock_p), Handler)
    _SERVER_REF = server
    os.chmod(sock_p, 0o666)

    def _shutdown(signum, _frame):
        LOG.info("Received signal %d; shutting down", signum)
        stop_reaper.set()
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)
    LOG.info(
        "EIDO daemon listening on %s (device=%s, cache_max=%d, idle_release_s=%.0f, vram_soft=%.0fMiB, vram_hard=%.0fMiB, gc_every=%d)",
        sock_p, DEFAULT_DEVICE, CACHE_MAX_ENTRIES, IDLE_RELEASE_S,
        VRAM_SOFT_LIMIT_BYTES / (1024 * 1024), VRAM_HARD_LIMIT_BYTES / (1024 * 1024), GC_EVERY_N_JOBS,
    )
    try:
        server.serve_forever(poll_interval=0.5)
    finally:
        stop_reaper.set()
        server.server_close()
        sock_p.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
