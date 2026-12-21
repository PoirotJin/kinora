"""Single declarative source of truth for Kinora HTTP routes, access rules, download allowlist, and body limits.

Drives:
- `review_access.allowed(user, path, write)` (default-deny user role authorization)
- `review_server.download_path_allowed(path)` (separate download listener allowlist)
- `review_gadget.ROUTES` (Gadget v1 Bearer API endpoints & scopes)
- Nginx contract tests (`verify_nginx_contract`) to prevent route/body-limit drift.
"""
from dataclasses import dataclass
import re
from typing import Optional

from retarget_limits import MAX_IMPORT_BODY_BYTES


@dataclass(frozen=True)
class RouteSpec:
    pattern: str
    methods: frozenset
    access: str  # 'public' | 'user' | 'admin' | 'gadget'
    regex: bool = False
    download: bool = False
    max_body_bytes: int = 16000
    scope: Optional[str] = None  # Gadget Bearer scope when access == 'gadget'
    sample_path: Optional[str] = None
    _compiled: Optional[re.Pattern] = None

    def __post_init__(self):
        if self.regex:
            object.__setattr__(self, '_compiled', re.compile(self.pattern))

    def matches(self, path):
        if self.regex:
            return bool(self._compiled.fullmatch(path))
        return path == self.pattern

    def example(self):
        return self.sample_path or self.pattern


GET = frozenset(('GET',))
POST = frozenset(('POST',))
GET_POST = frozenset(('GET', 'POST'))

BROWSER_ROUTES = (
    # Public desktop release downloads
    RouteSpec(r'/desktop/releases/[A-Za-z0-9_.-]{1,180}', GET, 'public', regex=True, download=True,
              sample_path='/desktop/releases/Kinora-1.0.6.dmg'),

    # Admin-only download endpoints
    RouteSpec('/api/storage/download', GET, 'admin', download=True),
    RouteSpec('/api/storage/archive', GET, 'admin', download=True),

    # Harness core & personal assets
    RouteSpec('/api/harness/capabilities', GET, 'user'),
    RouteSpec('/api/harness/export', GET, 'user', download=True),
    RouteSpec('/api/harness/results', GET, 'user'),
    RouteSpec('/api/harness/personal-assets/rigs', GET_POST, 'user', max_body_bytes=12 * 1024 * 1024),
    RouteSpec('/api/harness/personal-assets/poses', GET_POST, 'user'),
    RouteSpec('/api/harness/personal-assets/objects', GET_POST, 'user', max_body_bytes=12 * 1024 * 1024),
    RouteSpec('/api/harness/personal-assets/snapshots', GET_POST, 'user'),
    RouteSpec('/api/harness/personal-assets/inspect-bvh', POST, 'user', max_body_bytes=12 * 1024 * 1024),
    RouteSpec('/api/harness/personal-assets/import-bvh', POST, 'user', max_body_bytes=12 * 1024 * 1024),
    RouteSpec('/api/harness/personal-assets/apply-pose', POST, 'user'),
    RouteSpec('/api/harness/personal-assets/motions', GET, 'user'),
    RouteSpec('/api/harness/personal-assets/history', GET, 'user'),
    RouteSpec('/api/harness/personal-assets/snapshot-source', GET, 'user'),
    RouteSpec(r'/api/harness/personal-assets/(?:(?:rigs|poses|objects|snapshots|snapshot-jobs)/[0-9a-f]{32}|objects/[0-9a-f]{32}/mesh|rigs/[0-9a-f]{32}/calibration)',
              GET, 'user', regex=True,
              sample_path='/api/harness/personal-assets/rigs/' + 'a' * 32),
    RouteSpec(r'/api/harness/personal-assets/snapshots/[0-9a-f]{32}/download',
              GET, 'user', regex=True, download=True,
              sample_path='/api/harness/personal-assets/snapshots/' + 'a' * 32 + '/download'),

    # Harness robots, video-motion, scenes, splice, robot-edits, tasks
    RouteSpec('/api/harness/robots', GET_POST, 'user', max_body_bytes=45 * 1024 * 1024),
    RouteSpec(r'/api/harness/robots/robot_[0-9a-f]{32}/preview', GET, 'user', regex=True,
              sample_path='/api/harness/robots/robot_' + 'a' * 32 + '/preview'),
    RouteSpec(r'/api/harness/robots/robot_[0-9a-f]{32}/profiles', GET_POST, 'user', regex=True,
              max_body_bytes=24576, sample_path='/api/harness/robots/robot_' + 'a' * 32 + '/profiles'),
    RouteSpec('/api/harness/tasks', GET_POST, 'user', max_body_bytes=24576),
    RouteSpec('/api/harness/video-motion', GET_POST, 'user', max_body_bytes=45 * 1024 * 1024),
    RouteSpec(r'/api/harness/video-motion/[0-9a-f]{64}', GET, 'user', regex=True,
              sample_path='/api/harness/video-motion/' + 'a' * 64),
    RouteSpec(r'/api/harness/tasks/[A-Za-z0-9_-]{1,96}/(?:paired-preview|multi-preview)', GET, 'user', regex=True,
              sample_path='/api/harness/tasks/task_demo/paired-preview'),
    RouteSpec('/api/harness/splice', POST, 'user', max_body_bytes=8192),
    RouteSpec('/api/harness/splice-preview', POST, 'user', max_body_bytes=8192),
    RouteSpec('/api/harness/robot-edits', POST, 'user', max_body_bytes=24576),
    RouteSpec('/api/harness/dynamics-validation', POST, 'user', max_body_bytes=8192),
    RouteSpec('/api/harness/scene', POST, 'user', max_body_bytes=96 * 1024),
    RouteSpec('/api/harness/paired-scene', POST, 'user', max_body_bytes=4096),
    RouteSpec('/api/harness/multi-scene', POST, 'user', max_body_bytes=128 * 1024),
    RouteSpec('/api/harness/object-response', POST, 'user', max_body_bytes=64 * 1024),
    RouteSpec(r'/api/harness/robot-edits/[a-f0-9]{32}', GET, 'user', regex=True,
              sample_path='/api/harness/robot-edits/' + 'a' * 32),
    RouteSpec(r'/api/harness/robot-edits/[a-f0-9]{32}/(?:preview|model)', GET, 'user', regex=True,
              sample_path='/api/harness/robot-edits/' + 'a' * 32 + '/preview'),
    RouteSpec(r'/api/harness/robot-edits/[a-f0-9]{32}/download', GET, 'user', regex=True, download=True,
              sample_path='/api/harness/robot-edits/' + 'a' * 32 + '/download'),
    RouteSpec(r'/api/harness/robot-edits/[a-f0-9]{32}/(?:edit|history)', POST, 'user', regex=True,
              max_body_bytes=65536, sample_path='/api/harness/robot-edits/' + 'a' * 32 + '/edit'),
    RouteSpec(r'/api/harness/robot-edits/[a-f0-9]{32}/import-repair', POST, 'user', regex=True,
              max_body_bytes=17 * 1024 * 1024, sample_path='/api/harness/robot-edits/' + 'a' * 32 + '/import-repair'),
    RouteSpec(r'/api/harness/tasks/[A-Za-z0-9_-]{1,96}', GET, 'user', regex=True,
              sample_path='/api/harness/tasks/task_demo'),
    RouteSpec(r'/api/harness/tasks/[A-Za-z0-9_-]{1,96}/(?:feedback|repair)', POST, 'user', regex=True,
              max_body_bytes=24576, sample_path='/api/harness/tasks/task_demo/feedback'),
    RouteSpec(r'/api/harness/tasks/[A-Za-z0-9_-]{1,96}/(?:advance|cancel|accept|repair-status|scene-status|scene-resume)',
              POST, 'user', regex=True, max_body_bytes=16000, sample_path='/api/harness/tasks/task_demo/advance'),
    RouteSpec(r'/api/harness/tasks/[A-Za-z0-9_-]{1,96}/import-patch', POST, 'user', regex=True,
              max_body_bytes=6 * 1024 * 1024, sample_path='/api/harness/tasks/task_demo/import-patch'),
    RouteSpec(r'/api/harness/motions/[A-Za-z0-9_-]{1,96}/preview', GET, 'user', regex=True,
              sample_path='/api/harness/motions/m00000001/preview'),
    RouteSpec(r'/api/harness/motions/[A-Za-z0-9_-]{1,96}/download', GET, 'user', regex=True, download=True,
              sample_path='/api/harness/motions/m00000001/download'),

    # Motions, library, research, personal, tags
    RouteSpec(r'/api/motions/m[0-9a-z]{8,}/review', POST, 'user', regex=True,
              sample_path='/api/motions/m00000001/review'),
    RouteSpec(r'/api/motions/m[0-9a-z]{8,}/remove', POST, 'user', regex=True,
              sample_path='/api/motions/m00000001/remove'),
    RouteSpec(r'/api/motions/m[0-9a-z]{8,}/presence', GET_POST, 'user', regex=True,
              sample_path='/api/motions/m00000001/presence'),
    RouteSpec('/api/library/collections', GET_POST, 'user'),
    RouteSpec('/api/library/public-collections', GET, 'user'),
    RouteSpec('/api/library/public-collections', POST, 'admin'),
    RouteSpec('/api/library/public-collections/search', GET, 'user'),
    RouteSpec('/api/library/public-collections/feedback', GET_POST, 'user'),
    RouteSpec('/api/library/public-collections/preview.bin', GET, 'user'),
    RouteSpec('/api/library/public-collections/retarget-preview', GET, 'user'),
    RouteSpec('/api/library/public-collections/download', GET, 'user', download=True),
    RouteSpec('/api/library/public-collections/batch-download', GET, 'user', download=True),
    RouteSpec('/api/library/saved-searches', GET_POST, 'user'),
    RouteSpec('/api/library/export', GET, 'user', download=True),
    RouteSpec('/api/library/search', GET, 'user'),
    RouteSpec('/api/library/find', GET, 'user'),
    RouteSpec('/api/library/aliases', GET, 'user'),
    RouteSpec('/api/research/report', GET, 'user'),
    RouteSpec('/api/research/retarget', GET, 'user'),
    RouteSpec('/api/research/digest', GET, 'user'),
    RouteSpec('/api/research/verdict', GET, 'user'),
    RouteSpec('/api/research/revisions', GET, 'user'),
    RouteSpec('/api/research/repair', POST, 'user', max_body_bytes=16 * 1024),
    RouteSpec('/api/research/compile-intent', POST, 'user', max_body_bytes=16 * 1024),
    RouteSpec('/api/research/generate-v2', POST, 'user', max_body_bytes=16 * 1024),
    RouteSpec('/api/research/execute-program', POST, 'user', max_body_bytes=16 * 1024),
    RouteSpec('/api/research/motion-program-resolve', GET, 'user'),
    RouteSpec('/api/research/motion-program-onboard', POST, 'user', max_body_bytes=16 * 1024),
    RouteSpec('/api/research/motion-program-propose', POST, 'user', max_body_bytes=16 * 1024),
    RouteSpec('/api/research/motion-program-patch', POST, 'user', max_body_bytes=16 * 1024),
    RouteSpec('/api/research/motion-program-commit', POST, 'user', max_body_bytes=8 * 1024),
    RouteSpec('/api/research/motion-program-revert', POST, 'user', max_body_bytes=8 * 1024),
    RouteSpec('/api/research/motion-program-cancel', POST, 'user', max_body_bytes=4 * 1024),
    RouteSpec('/api/research/motion-program-status', GET, 'user'),
    RouteSpec('/api/research/motion-program-preview.bin', GET, 'user'),
    RouteSpec('/api/research/motion-program-robot-preview', GET, 'user'),
    RouteSpec('/api/research/preview', GET, 'user'),
    RouteSpec('/api/research/assessment', GET, 'user'),
    RouteSpec('/api/research/active-queue', GET, 'user'),
    RouteSpec('/api/research/calibration', GET_POST, 'user'),
    RouteSpec(r'/api/motions/m[0-9a-z]{8,}/review-history', GET, 'user', regex=True,
              sample_path='/api/motions/m00000001/review-history'),
    RouteSpec('/api/personal/presets', GET_POST, 'user', max_body_bytes=24576),
    RouteSpec('/api/personal/motions', GET, 'user'),
    RouteSpec('/api/tags', GET, 'user'),
    RouteSpec(r'/api/motions/m[0-9a-z]{8,}/tags', GET_POST, 'user', regex=True,
              sample_path='/api/motions/m00000001/tags'),

    # Gadget key management, retarget, rewrite, custom, catalog
    RouteSpec('/api/gadget/keys', GET_POST, 'user'),
    RouteSpec('/api/gadget/keys/revoke', POST, 'user'),
    RouteSpec('/api/retarget', GET_POST, 'user'),
    RouteSpec('/api/retarget/model', GET, 'user'),
    RouteSpec('/api/retarget/mesh-data', GET, 'user'),
    RouteSpec('/api/retarget/mesh-preview', GET, 'user'),
    RouteSpec('/api/retarget/cancel', POST, 'user'),
    RouteSpec('/api/retarget/preview', GET, 'user'),
    RouteSpec('/api/retarget/download', GET, 'user', download=True),
    RouteSpec('/api/retarget/repair-download', GET, 'user', download=True),
    RouteSpec('/api/rewrite/models', GET, 'user'),
    RouteSpec('/api/custom', GET_POST, 'user', max_body_bytes=96 * 1024),
    RouteSpec('/api/custom/cancel', POST, 'user'),
    RouteSpec('/api/custom/results', GET, 'user'),
    RouteSpec('/api/topics', GET, 'user'),
    RouteSpec('/api/motions', GET, 'user'),
    RouteSpec(r'/api/motions/(?:m[0-9a-z]{8,}|ma_[0-9a-f]{32})(/preview(?:\.bin)?|/thumbnail)?', GET, 'user', regex=True,
              sample_path='/api/motions/m00000001/preview'),
)

GADGET_ROUTES = (
    RouteSpec('/api/gadget/v1/identity', GET, 'gadget', scope=None),
    RouteSpec('/api/gadget/v1/recovery', GET, 'gadget', scope='read'),
    RouteSpec('/api/gadget/v1/report', GET, 'gadget', scope='read'),
    RouteSpec('/api/gadget/v1/retarget_report', GET, 'gadget', scope='read'),
    RouteSpec('/api/gadget/v1/tags', GET, 'gadget', scope='read'),
    RouteSpec('/api/gadget/v1/info', GET, 'gadget', scope='read'),
    RouteSpec('/api/gadget/v1/generate', GET_POST, 'gadget', scope='generate', max_body_bytes=96 * 1024),
    RouteSpec('/api/gadget/v1/retarget', GET_POST, 'gadget', scope='retarget'),
    RouteSpec('/api/gadget/v1/retarget_batch', POST, 'gadget', scope='retarget', max_body_bytes=512 * 1024),
    RouteSpec('/api/gadget/v1/retarget_batch_status', GET_POST, 'gadget', scope='read', max_body_bytes=64 * 1024),
    RouteSpec('/api/gadget/v1/events', GET, 'gadget', scope='read'),
    RouteSpec('/api/gadget/v1/webhooks', GET_POST, 'gadget', scope='retarget', max_body_bytes=64 * 1024),
    RouteSpec('/api/gadget/v1/webhooks_revoke', POST, 'gadget', scope='retarget'),
    RouteSpec('/api/gadget/v1/download', GET, 'gadget', scope='read', download=True),
    RouteSpec('/api/gadget/v1/import', POST, 'gadget', scope='retarget', max_body_bytes=MAX_IMPORT_BODY_BYTES),
    RouteSpec('/api/gadget/v1/cancel', POST, 'gadget', scope='retarget'),
    RouteSpec('/api/gadget/v1/search', GET, 'gadget', scope='read'),
    RouteSpec('/api/gadget/v1/motion', GET, 'gadget', scope='read'),
    RouteSpec('/api/gadget/v1/source', GET, 'gadget', scope='read', download=True),
    RouteSpec('/api/gadget/v1/cancel_generate', POST, 'gadget', scope='generate'),
    RouteSpec('/api/gadget/v1/harness_capabilities', GET, 'gadget', scope='read'),
    RouteSpec('/api/gadget/v1/harness_tasks', GET, 'gadget', scope='read'),
    RouteSpec('/api/gadget/v1/harness_task', GET, 'gadget', scope='read'),
    RouteSpec('/api/gadget/v1/harness_create', POST, 'gadget', scope='generate', max_body_bytes=32 * 1024),
    RouteSpec('/api/gadget/v1/harness_feedback', POST, 'gadget', scope='generate', max_body_bytes=32 * 1024),
    RouteSpec('/api/gadget/v1/harness_step', POST, 'gadget', scope='generate', max_body_bytes=96 * 1024),
    RouteSpec('/api/gadget/v1/harness_cancel', POST, 'gadget', scope='generate'),
    RouteSpec('/api/gadget/v1/harness_import', POST, 'gadget', scope='generate', max_body_bytes=MAX_IMPORT_BODY_BYTES),
    RouteSpec('/api/gadget/v1/public_collections', GET, 'gadget', scope='read'),
    RouteSpec('/api/gadget/v1/public_search', GET, 'gadget', scope='read'),
    RouteSpec('/api/gadget/v1/motion_digest', GET, 'gadget', scope='read'),
    RouteSpec('/api/gadget/v1/motion_verdict', GET, 'gadget', scope='read'),
    RouteSpec('/api/gadget/v1/artifact_revisions', GET, 'gadget', scope='read'),
    RouteSpec('/api/gadget/v1/motion_repair', POST, 'gadget', scope='retarget', max_body_bytes=16 * 1024),
    RouteSpec('/api/gadget/v1/compile_motion_intent', POST, 'gadget', scope='read', max_body_bytes=16 * 1024),
    RouteSpec('/api/gadget/v1/generate_motion_v2', POST, 'gadget', scope='retarget', max_body_bytes=16 * 1024),
    RouteSpec('/api/gadget/v1/execute_motion_program', POST, 'gadget', scope='retarget', max_body_bytes=16 * 1024),
    RouteSpec('/api/gadget/v1/resolve_motion_program', GET, 'gadget', scope='read'),
    RouteSpec('/api/gadget/v1/onboard_motion_program', POST, 'gadget', scope='retarget', max_body_bytes=16 * 1024),
    RouteSpec('/api/gadget/v1/propose_motion_program', POST, 'gadget', scope='read', max_body_bytes=16 * 1024),
    RouteSpec('/api/gadget/v1/patch_motion_program', POST, 'gadget', scope='retarget', max_body_bytes=16 * 1024),
    RouteSpec('/api/gadget/v1/get_motion_program_status', GET, 'gadget', scope='read'),
    RouteSpec('/api/gadget/v1/commit_motion_patch', POST, 'gadget', scope='retarget', max_body_bytes=8 * 1024),
    RouteSpec('/api/gadget/v1/revert_motion_revision', POST, 'gadget', scope='retarget', max_body_bytes=8 * 1024),
    RouteSpec('/api/gadget/v1/public_feedback_list', GET, 'gadget', scope='read'),
    RouteSpec('/api/gadget/v1/public_feedback', POST, 'gadget', scope='retarget', max_body_bytes=16 * 1024),
    RouteSpec('/api/gadget/v1/public_download', GET, 'gadget', scope='read', download=True),
    RouteSpec('/api/gadget/v1/public_batch_download', GET, 'gadget', scope='read', download=True),
)

ALL_ROUTES = BROWSER_ROUTES + GADGET_ROUTES

_EXACT_USER_METHODS = {}
_REGEX_USER_ROUTES = []
_EXACT_DOWNLOADS = set()
_REGEX_DOWNLOADS = []
for _r in ALL_ROUTES:
    if _r.download:
        if _r.regex:
            _REGEX_DOWNLOADS.append(_r._compiled)
        else:
            _EXACT_DOWNLOADS.add(_r.pattern)
    if _r.access == 'user':
        if _r.regex:
            _REGEX_USER_ROUTES.append(_r)
        else:
            _EXACT_USER_METHODS[_r.pattern] = _EXACT_USER_METHODS.get(_r.pattern, frozenset()) | _r.methods

GADGET_SCOPE_MAP = {
    r.pattern.removeprefix('/api/gadget/v1/'): r.scope
    for r in GADGET_ROUTES
}


def user_route_allowed(path, write):
    method = 'POST' if write else 'GET'
    exact = _EXACT_USER_METHODS.get(path)
    if exact is not None:
        return method in exact
    for route in _REGEX_USER_ROUTES:
        if route.matches(path) and method in route.methods:
            return True
    return False


def download_route_allowed(path):
    return path in _EXACT_DOWNLOADS or any(p.fullmatch(path) for p in _REGEX_DOWNLOADS)


def _parse_nginx_size(raw):
    text = raw.strip().lower()
    mult = 1
    if text.endswith('k'):
        mult, text = 1024, text[:-1]
    elif text.endswith('m'):
        mult, text = 1024 * 1024, text[:-1]
    elif text.endswith('g'):
        mult, text = 1024 * 1024 * 1024, text[:-1]
    return int(text) * mult


def _parse_nginx_locations(nginx_text):
    default_body = 16 * 1024
    m_def = re.search(r'client_max_body_size\s+([0-9]+[kmgKMG]?)\s*;', nginx_text.split('server {', 1)[0])
    if m_def:
        default_body = _parse_nginx_size(m_def.group(1))
    blocks = []
    for match in re.finditer(r'location\s+(?:(=|~)\s+)?(?:"([^"]+)"|([^\s{]+))\s*\{([^}]*)\}', nginx_text, re.DOTALL):
        kind = match.group(1) or 'prefix'
        expr = match.group(2) if match.group(2) is not None else match.group(3)
        body = match.group(4)
        m_size = re.search(r'client_max_body_size\s+([0-9]+[kmgKMG]?)\s*;', body)
        m_pass = re.search(r'proxy_pass\s+http://127\.0\.0\.1:(\d+)\s*;', body)
        blocks.append({
            'kind': kind,
            'expr': expr,
            'max_body_bytes': _parse_nginx_size(m_size.group(1)) if m_size else default_body,
            'upstream_port': int(m_pass.group(1)) if m_pass else None,
        })
    return blocks


def _nginx_match_block(blocks, path):
    for b in blocks:
        if b['kind'] == '=' and path == b['expr']:
            return b
    for b in blocks:
        if b['kind'] == '~' and re.search(b['expr'], path):
            return b
    best = None
    for b in blocks:
        if b['kind'] == 'prefix' and path.startswith(b['expr']):
            if best is None or len(b['expr']) > len(best['expr']):
                best = b
    return best


def verify_nginx_contract(nginx_text, *, app_port=18765, download_port=18767):
    """Verify deploy/nginx.conf matches the declarative route table's routing, download, and upload contracts.

    Returns a list of violation messages (empty list means contract is satisfied).
    """
    blocks = _parse_nginx_locations(nginx_text)
    errors = []
    for route in ALL_ROUTES:
        sample = route.example()
        block = _nginx_match_block(blocks, sample)
        if block is None:
            errors.append(f'No nginx location matches {sample}')
            continue
        expected_port = download_port if route.download else app_port
        if block['upstream_port'] != expected_port:
            errors.append(f'Route {sample} routed to port {block["upstream_port"]} instead of {expected_port}')
        if 'POST' in route.methods and route.max_body_bytes > block['max_body_bytes']:
            errors.append(
                f'POST route {sample} allows {route.max_body_bytes}B in app but nginx caps at {block["max_body_bytes"]}B'
            )
    return errors
