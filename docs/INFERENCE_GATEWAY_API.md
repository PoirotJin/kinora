# Kinora Inference Gateway API (`v1`)

Kinora `1.0.10` introduces a **model-agnostic Inference Gateway API** so that the open-source Kinora server can run purely as an authoring, queuing, validation, and robot-retargeting gateway with **zero bundled model inference code**.

All motion-generation operations—**text-to-motion generation (`generate`)**, **local interval repair (`repair`)**, and **two-clip splicing (`splice`)**—are dispatched over HTTP to a separate inference service (either on `http://127.0.0.1:<port>` on the same GPU host, or to a remote hosted API).

All artifact contracts—canonical Human52 `.npz` schema validation, `allow_pickle=False` safe loading, exact exterior frame preservation for edits (`Y_t = X_t` for `t ∉ [start, end)`), quarantine metadata, robot retargeting, and MuJoCo validation—remain enforced locally inside the open-source Gateway.

---

## Configuration

Set these environment variables on the Kinora Gateway server:

| Variable | Required | Description |
| --- | --- | --- |
| `MOTIONFARM_INFERENCE_API_URL` | Yes (to enable Gateway mode) | Base URL of the inference service (`http://` or `https://`), e.g. `http://127.0.0.1:8100`. |
| `MOTIONFARM_INFERENCE_API_KEY` | Optional | Bearer token sent as `Authorization: Bearer <token>`. Never logged or written to receipts. |
| `MOTIONFARM_INFERENCE_API_KEY_FILE` | Optional | Path to a file containing the Bearer token (used if `MOTIONFARM_INFERENCE_API_KEY` is unset). |
| `MOTIONFARM_INFERENCE_API_TIMEOUT_S` | Optional | Per-HTTP-request timeout in seconds (default `30`, clamped to `2..300`). |
| `MOTIONFARM_INFERENCE_API_POLL_S` | Optional | Initial polling interval in seconds (default `0.25`, clamped to `0.05..5.0`). |

When `MOTIONFARM_INFERENCE_API_URL` is unset, Kinora falls back to its legacy local worker behavior.

---

## Endpoints

All JSON requests and responses use `Content-Type: application/json; charset=utf-8` and protocol identifier `"kinora-inference-gateway-v1"`.

### 1. `GET /v1/models`

Returns available generation backends and their declared capabilities.

**Response (`200 OK`):**
```json
{
  "protocol": "kinora-inference-gateway-v1",
  "models": [
    {
      "id": "Kimodo-SOMA-RP-v1.2",
      "label": "Kimodo",
      "description": "Text-to-motion and scene interaction backend",
      "available": true,
      "reason": "",
      "duration_max_seconds": 120,
      "supports_scene": true,
      "supports_native_bilingual": false,
      "supports_repair": true,
      "supports_splice": true,
      "default_prompt_mode": "translate",
      "preview": false
    }
  ]
}
```

### 2. `POST /v1/jobs`

Submits a single generation, local repair, or splice job asynchronously.

**Request:**
```json
{
  "protocol": "kinora-inference-gateway-v1",
  "operation": "generate",
  "request_id": "job_0123456789abcdef",
  "spec": {
    "model": "Kimodo-SOMA-RP-v1.2",
    "text": "A person walks forward steadily.",
    "duration_s": 5,
    "seed": 42,
    "cfg_scale": 2.0,
    "representation": "human_smplh_y_up_v1"
  }
}
```

For `operation: "repair"` or `operation: "splice"`, an `"edit"` object is included:
```json
{
  "edit": {
    "start_frame": 25,
    "end_frame": 125,
    "source_sha256": "<64-hex-sha256>",
    "follow_root": false,
    "staged_bridge": false,
    "source_npz_b64": "<base64-encoded canonical Human52 .npz>"
  }
}
```

**Response (`202 Accepted` or `200 OK`):**
```json
{
  "job_id": "inf_9f8e7d6c",
  "status": "queued"
}
```

### 3. `GET /v1/jobs/{job_id}`

Polls job execution state.

**Response (`200 OK`):**
```json
{
  "job_id": "inf_9f8e7d6c",
  "status": "succeeded",
  "progress": 1.0,
  "error": "",
  "metadata": {
    "model": "Kimodo-SOMA-RP-v1.2",
    "adapter_version": "soma77-smplh52-tpose-fk-v1",
    "elapsed_seconds": 3.41
  }
}
```

Allowed `status` values: `"queued"`, `"running"`, `"succeeded"`, `"failed"`, `"cancelled"`.

### 4. `GET /v1/jobs/{job_id}/artifact`

Downloads the generated canonical Human52 `.npz` binary (`application/octet-stream`, max 64 MiB).

### 5. `POST /v1/jobs/{job_id}/cancel` (Optional)

Best-effort cancellation invoked when a queued or running job is cancelled in the Gateway.

---

## Gateway-Side Verification Guarantees

Before writing an artifact returned by `/v1/jobs/{job_id}/artifact` into the topic workspace, the Gateway independently verifies:

1. **Bounded size**: Artifact payload does not exceed 64 MiB.
2. **Safe deserialization**: Loaded strictly with `numpy.load(..., allow_pickle=False)`.
3. **Canonical schema**: Passes `g2h.motion_assets.validate_motion(arrays)` (all required Human52 arrays, finite values, valid 30 fps frame count).
4. **Exact exterior preservation (edits)**: For `repair` and `splice`, every canonical time-indexed array outside `[start_frame, end_frame)` is checked for exact equality against the source `.npz`. Non-conforming candidates are rejected rather than silently admitted.
5. **Atomic persistence & provenance**: Written atomically with a sanitized metadata receipt containing `inference_mode: "gateway_api_v1"`, `backend_job_id`, `artifact_sha256`, and `exterior_verified`.
