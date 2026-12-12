"""Gadget completion events: SSRF-safe webhooks and bounded SSE streaming."""
from contextlib import closing
import hashlib
import hmac
import http.client
import ipaddress
import json
import os
from pathlib import Path
import re
import secrets
import socket
import sqlite3
import ssl
import threading
import time
import urllib.parse

from review_access import private_file

ALLOWED_EVENTS = ('retarget.done', 'retarget.failed', 'retarget.cancelled')
TERMINAL_STATUSES = ('done', 'failed', 'cancelled')
MAX_WEBHOOKS_PER_USER = 10
MAX_SSE_PER_USER = 4
MAX_SSE_GLOBAL = 8
_SSE_LOCK = threading.Lock()
_SSE_COUNTS = {}
_SSE_TOTAL = 0


def _allow_local_webhook():
    return os.environ.get('MOTIONFARM_ALLOW_LOCAL_WEBHOOK') == '1'


def _is_public_ip(addr):
    if addr.version == 6 and addr.ipv4_mapped is not None:
        addr = addr.ipv4_mapped
    if (addr.is_private or addr.is_loopback or addr.is_link_local or
            addr.is_multicast or addr.is_reserved or addr.is_unspecified):
        return False
    return bool(addr.is_global)


def _resolve_webhook(url):
    if not isinstance(url, str) or not 1 <= len(url.strip()) <= 1024:
        raise ValueError('webhook url 长度需为 1–1024 字符')
    clean = url.strip()
    parsed = urllib.parse.urlsplit(clean)
    allow_local = _allow_local_webhook()
    if parsed.scheme not in (('https', 'http') if allow_local else ('https',)):
        raise ValueError('webhook url 仅支持 HTTPS')
    if not parsed.hostname or parsed.username or parsed.password or parsed.fragment:
        raise ValueError('webhook url 格式无效')
    host = parsed.hostname
    port = parsed.port or (443 if parsed.scheme == 'https' else 80)
    if parsed.scheme == 'http' and host not in ('127.0.0.1', 'localhost', '::1'):
        raise ValueError('非本地 webhook url 必须使用 HTTPS')
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise ValueError('webhook 主机无法解析') from exc
    if not infos:
        raise ValueError('webhook 主机无有效地址')
    validated = []
    for info in infos:
        ip_str = info[4][0]
        addr = ipaddress.ip_address(ip_str)
        if not allow_local and not _is_public_ip(addr):
            raise ValueError('webhook url 不能指向内网或本机地址')
        validated.append((info[0], ip_str))
    return clean, parsed, port, validated


def validate_webhook_url(url):
    clean, _, _, _ = _resolve_webhook(url)
    return clean


def validate_webhook_secret(secret):
    if secret is None:
        return None
    if not isinstance(secret, str) or not 8 <= len(secret) <= 256:
        raise ValueError('secret 长度需为 8–256 字符')
    return secret


class _PinnedHTTPConnection(http.client.HTTPConnection):
    def __init__(self, host, port, pinned_ip, timeout=8):
        super().__init__(host, port=port, timeout=timeout)
        self._pinned_ip = pinned_ip

    def connect(self):
        self.sock = socket.create_connection((self._pinned_ip, self.port), self.timeout)


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    def __init__(self, host, port, pinned_ip, timeout=8, context=None):
        super().__init__(host, port=port, timeout=timeout, context=context or ssl.create_default_context())
        self._pinned_ip = pinned_ip

    def connect(self):
        raw = socket.create_connection((self._pinned_ip, self.port), self.timeout)
        self.sock = self._context.wrap_socket(raw, server_hostname=self.host)


def _init_webhooks_schema(db):
    db.executescript('''
      CREATE TABLE IF NOT EXISTS webhooks(
        id TEXT PRIMARY KEY,
        owner TEXT NOT NULL,
        url TEXT NOT NULL,
        secret TEXT NOT NULL,
        events TEXT NOT NULL,
        job_ids TEXT NOT NULL DEFAULT '[]',
        created REAL NOT NULL,
        active INTEGER NOT NULL DEFAULT 1
      );
      CREATE INDEX IF NOT EXISTS webhooks_owner ON webhooks(owner, active);
      CREATE TABLE IF NOT EXISTS deliveries(
        id TEXT PRIMARY KEY,
        webhook_id TEXT NOT NULL,
        owner TEXT NOT NULL,
        job_id TEXT NOT NULL,
        event TEXT NOT NULL,
        status TEXT NOT NULL,
        http_status INTEGER,
        attempts INTEGER NOT NULL DEFAULT 0,
        last_error TEXT NOT NULL DEFAULT '',
        created REAL NOT NULL,
        delivered_at REAL
      );
      CREATE INDEX IF NOT EXISTS deliveries_owner ON deliveries(owner, created DESC);
    ''')


class Webhooks:
    def __init__(self, root):
        from g2h.db import ensure_schema
        self.root = Path(root).resolve()
        self.path = self.root / 'review/gadget/events.sqlite3'
        ensure_schema(self.path, _init_webhooks_schema, wal=True, timeout=5.0, key='gadget_events_v1')

    def db(self):
        from g2h.db import open_db
        return open_db(self.path, mode='rw', timeout=5.0, row_factory=sqlite3.Row)

    def check_capacity(self, owner):
        with closing(self.db()) as db:
            active_count = db.execute(
                'SELECT count(*) FROM webhooks WHERE owner=? AND active=1', (owner,)
            ).fetchone()[0]
        if active_count >= MAX_WEBHOOKS_PER_USER:
            raise ValueError(f'每个账户最多 {MAX_WEBHOOKS_PER_USER} 个启用中的 webhook')

    def create(self, owner, value):
        if not isinstance(value, dict):
            raise ValueError('webhook 参数必须为对象')
        url = validate_webhook_url(value.get('url'))
        events = value.get('events') or list(ALLOWED_EVENTS)
        if (not isinstance(events, list) or not events or
                any(not isinstance(e, str) or e not in ALLOWED_EVENTS for e in events)):
            raise ValueError('events 仅支持: ' + ', '.join(ALLOWED_EVENTS))
        events = sorted(set(events))
        job_ids = value.get('job_ids') or []
        if not isinstance(job_ids, list) or len(job_ids) > 200 or any(
                not isinstance(j, str) or not re.fullmatch('[a-f0-9]{32}', j) for j in job_ids):
            raise ValueError('job_ids 须为最多 200 个 32 位十六进制作业 ID')
        secret = validate_webhook_secret(value.get('secret'))
        if secret is None:
            secret = 'whsec_' + secrets.token_urlsafe(24)
        wid = 'wh_' + secrets.token_hex(12)
        now = time.time()
        with closing(self.db()) as db, db:
            db.execute('BEGIN IMMEDIATE')
            active_count = db.execute(
                'SELECT count(*) FROM webhooks WHERE owner=? AND active=1', (owner,)
            ).fetchone()[0]
            if active_count >= MAX_WEBHOOKS_PER_USER:
                raise ValueError(f'每个账户最多 {MAX_WEBHOOKS_PER_USER} 个启用中的 webhook')
            db.execute(
                'INSERT INTO webhooks(id,owner,url,secret,events,job_ids,created,active) VALUES(?,?,?,?,?,?,?,1)',
                (wid, owner, url, secret, json.dumps(events), json.dumps(job_ids), now),
            )
        return dict(id=wid, url=url, secret=secret, events=events, job_ids=job_ids, created=now, active=True)

    def list(self, owner):
        with closing(self.db()) as db:
            rows = db.execute(
                'SELECT id,url,events,job_ids,created,active FROM webhooks WHERE owner=? ORDER BY created DESC LIMIT 100',
                (owner,),
            ).fetchall()
        return [
            dict(
                id=r['id'],
                url=r['url'],
                events=json.loads(r['events']),
                job_ids=json.loads(r['job_ids']),
                created=r['created'],
                active=bool(r['active']),
            )
            for r in rows
        ]

    def revoke(self, owner, wid):
        if not isinstance(wid, str) or not re.fullmatch('wh_[a-f0-9]{24}', wid):
            raise ValueError('无效 webhook ID')
        with closing(self.db()) as db, db:
            cur = db.execute('UPDATE webhooks SET active=0 WHERE id=? AND owner=?', (wid, owner))
            if cur.rowcount == 0:
                raise ValueError('webhook 不存在')
        return {'ok': True, 'id': wid}

    def matching(self, owner, event_name, job_id):
        with closing(self.db()) as db:
            rows = db.execute(
                'SELECT id,url,secret,events,job_ids FROM webhooks WHERE owner=? AND active=1',
                (owner,),
            ).fetchall()
        matched = []
        for r in rows:
            events = json.loads(r['events'])
            if event_name not in events:
                continue
            job_ids = json.loads(r['job_ids'])
            if job_ids and job_id not in job_ids:
                continue
            matched.append(dict(id=r['id'], url=r['url'], secret=r['secret']))
        return matched

    def is_delivered(self, delivery_id):
        with closing(self.db()) as db:
            row = db.execute(
                "SELECT 1 FROM deliveries WHERE id=? AND status='delivered'",
                (delivery_id,),
            ).fetchone()
        return row is not None

    def record_delivery(self, delivery_id, webhook_id, owner, job_id, event_name, status, http_status, attempts, last_error, delivered_at):
        with closing(self.db()) as db, db:
            db.execute(
                'INSERT INTO deliveries(id,webhook_id,owner,job_id,event,status,http_status,attempts,last_error,created,delivered_at) '
                'VALUES(?,?,?,?,?,?,?,?,?,?,?) '
                'ON CONFLICT(id) DO UPDATE SET '
                'status=excluded.status, http_status=excluded.http_status, attempts=excluded.attempts, '
                'last_error=excluded.last_error, delivered_at=COALESCE(excluded.delivered_at, deliveries.delivered_at) '
                "WHERE deliveries.status != 'delivered'",
                (delivery_id, webhook_id, owner, job_id, event_name, status, http_status, attempts, last_error[:300], time.time(), delivered_at),
            )


def stable_delivery_id(webhook_id, job_id, event_name):
    """Deterministic delivery ID per (webhook, job, event) for idempotent deduplication."""
    digest = hashlib.sha256(f'{webhook_id}:{job_id}:{event_name}'.encode('utf-8')).hexdigest()
    return 'dlv_' + digest[:24]


def _deliver_one(root, hook, owner, job_id, event_name, payload_bytes, *, delays=(0, 1, 4)):
    delivery_id = stable_delivery_id(hook['id'], job_id, event_name)
    webhooks = Webhooks(root)
    if webhooks.is_delivered(delivery_id):
        return True, ''
    sig = hmac.new(hook['secret'].encode('utf-8'), payload_bytes, hashlib.sha256).hexdigest()
    last_error = ''
    http_status = None
    for attempt, delay in enumerate(delays, 1):
        if delay:
            time.sleep(delay)
        conn = None
        try:
            _, parsed, port, validated = _resolve_webhook(hook['url'])
            pinned_ip = validated[0][1]
            target_path = parsed.path or '/'
            if parsed.query:
                target_path += '?' + parsed.query
            headers = {
                'Host': parsed.netloc,
                'Content-Type': 'application/json; charset=utf-8',
                'Content-Length': str(len(payload_bytes)),
                'Connection': 'close',
                'User-Agent': 'Kinora-Gadget-Webhook/1',
                'X-MotionFarm-Event': event_name,
                'X-MotionFarm-Delivery': delivery_id,
                'X-MotionFarm-Signature': 'sha256=' + sig,
            }
            if parsed.scheme == 'https':
                conn = _PinnedHTTPSConnection(parsed.hostname, port, pinned_ip, timeout=8)
            else:
                conn = _PinnedHTTPConnection(parsed.hostname, port, pinned_ip, timeout=8)
            conn.request('POST', target_path, body=payload_bytes, headers=headers)
            resp = conn.getresponse()
            http_status = resp.status
            if 200 <= http_status < 300:
                try:
                    resp.read(4096)
                except OSError:
                    pass
                webhooks.record_delivery(delivery_id, hook['id'], owner, job_id, event_name, 'delivered', http_status, attempt, '', time.time())
                return True, ''
            try:
                resp.read(4096)
            except OSError:
                pass
            last_error = f'HTTP {http_status}'
        except Exception as exc:
            last_error = f'{type(exc).__name__}: {exc}'
        finally:
            if conn is not None:
                try:
                    conn.close()
                except OSError:
                    pass
    webhooks.record_delivery(delivery_id, hook['id'], owner, job_id, event_name, 'failed', http_status, len(delays), last_error, None)
    return False, last_error


def _terminal_payload_bytes(job, event_name):
    job_id = job.get('id')
    payload = {
        'event': event_name,
        'timestamp': time.time(),
        'job': {
            'id': job_id,
            'motion_id': job.get('motion_id'),
            'robot': job.get('robot'),
            'status': job.get('status'),
            'done': job.get('done'),
            'total': job.get('total'),
            'message': job.get('message'),
            'export_verified': job.get('export_verified'),
            'export_reason': job.get('export_reason'),
            'download': ('download?id=' + job_id) if job.get('export_verified') is True else None,
        },
    }
    return json.dumps(payload, ensure_ascii=False, allow_nan=False).encode('utf-8')


def deliver_retarget_terminal_sync(root, job, *, hooks=None, delays=(0, 1, 4)):
    """Synchronously deliver a terminal retarget event; returns (all_ok, delivered_count, last_error)."""
    status = job.get('status')
    if status not in TERMINAL_STATUSES:
        return True, 0, ''
    owner = job.get('owner')
    job_id = job.get('id')
    if not owner or not job_id:
        return True, 0, ''
    event_name = 'retarget.' + status
    if hooks is None:
        hooks = Webhooks(root).matching(owner, event_name, job_id)
    if not hooks:
        return True, 0, ''
    payload_bytes = _terminal_payload_bytes(job, event_name)
    all_ok = True
    delivered = 0
    last_error = ''
    for hook in hooks:
        ok, err = _deliver_one(root, hook, owner, job_id, event_name, payload_bytes, delays=delays)
        if ok:
            delivered += 1
        else:
            all_ok = False
            last_error = err
    return all_ok, delivered, last_error


def notify_retarget_terminal(root, job, *, block=False, join_timeout=18.0, hooks=None):
    """Deliver webhook notifications when a retarget job reaches a terminal state.

    One-shot worker subprocesses pass ``block=True`` so non-daemon delivery threads
    are joined before interpreter exit instead of being terminated prematurely.
    """
    try:
        status = job.get('status')
        if status not in TERMINAL_STATUSES:
            return
        owner = job.get('owner')
        job_id = job.get('id')
        if not owner or not job_id:
            return
        event_name = 'retarget.' + status
        if hooks is None:
            hooks = Webhooks(root).matching(owner, event_name, job_id)
        if not hooks:
            return
        payload_bytes = _terminal_payload_bytes(job, event_name)
        threads = []
        for hook in hooks:
            t = threading.Thread(
                target=_deliver_one,
                args=(root, hook, owner, job_id, event_name, payload_bytes),
                daemon=not block,
            )
            t.start()
            threads.append(t)
        if block:
            deadline = time.monotonic() + float(join_timeout)
            for t in threads:
                remaining = max(0.0, deadline - time.monotonic())
                if remaining <= 0:
                    break
                t.join(timeout=remaining)
    except Exception:
        pass


def _format_sse(event, data, event_id=None):
    lines = []
    if event_id is not None:
        lines.append(f'id: {event_id}')
    if event:
        lines.append(f'event: {event}')
    body = json.dumps(data, ensure_ascii=False, allow_nan=False)
    for line in body.splitlines():
        lines.append(f'data: {line}')
    return ('\n'.join(lines) + '\n\n').encode('utf-8')


def stream_retarget_events(handler, queue, user, query, *, auth_check=None, auth_check_interval=10.0):
    """Stream retarget job progress and completion events over SSE."""
    global _SSE_TOTAL
    raw_ids = [item.strip() for part in query.get('ids', []) for item in part.split(',') if item.strip()]
    if len(raw_ids) > 200:
        raise ValueError('单次 SSE 订阅最多跟踪 200 个作业 ID')
    for jid in raw_ids:
        if not re.fullmatch('[a-f0-9]{32}', jid):
            raise ValueError('无效作业 ID: ' + jid)
    try:
        timeout = float(query.get('timeout', ['55'])[0])
    except ValueError as exc:
        raise ValueError('timeout 必须为数字') from exc
    if not 1 <= timeout <= 300:
        raise ValueError('timeout 范围需为 1–300 秒')
    try:
        interval = float(query.get('interval', ['0.5'])[0])
    except ValueError as exc:
        raise ValueError('interval 必须为数字') from exc
    interval = min(5.0, max(0.2, interval))

    owner = user['username']
    with _SSE_LOCK:
        active = _SSE_COUNTS.get(owner, 0)
        if active >= MAX_SSE_PER_USER:
            from gadget_keys import RateLimitExceeded
            raise RateLimitExceeded(
                f'当前账户最多同时打开 {MAX_SSE_PER_USER} 个事件流连接，请关闭旧连接后重试',
                retry_after=5,
                limit=MAX_SSE_PER_USER,
                reset_at=int(time.time()) + 5,
            )
        if _SSE_TOTAL >= MAX_SSE_GLOBAL:
            from gadget_keys import RateLimitExceeded
            raise RateLimitExceeded(
                '服务器事件流连接繁忙，请稍后重试',
                retry_after=5,
                limit=MAX_SSE_GLOBAL,
                reset_at=int(time.time()) + 5,
            )
        _SSE_COUNTS[owner] = active + 1
        _SSE_TOTAL += 1

    headers_sent = False
    try:
        def fetch_rows():
            if raw_ids:
                res = queue.get_many(raw_ids, user)
                return res['items'], res['missing']
            with closing(queue.db()) as db:
                rows = [
                    dict(r)
                    for r in db.execute(
                        "SELECT * FROM jobs WHERE owner=? AND (status IN ('queued','running','stopping') OR updated>=?) ORDER BY updated DESC LIMIT 200",
                        (owner, time.time() - 60),
                    ).fetchall()
                ]
            queue._enrich_jobs(rows)
            return rows, []

        def compact(row):
            return {
                'id': row['id'],
                'motion_id': row['motion_id'],
                'robot': row['robot'],
                'status': row['status'],
                'done': row['done'],
                'total': row['total'],
                'message': row['message'],
                'updated': row['updated'],
                'export_verified': row.get('export_verified'),
                'export_reason': row.get('export_reason'),
                'download': ('download?id=' + row['id']) if row.get('export_verified') is True else None,
            }

        # Fetch the initial snapshot before sending 200 headers so DB errors return proper 503 JSON.
        rows, missing = fetch_rows()
        if auth_check is not None:
            pre_state = auth_check()
            if pre_state is False or pre_state == 'revoked':
                from review_access import Forbidden
                raise Forbidden('密钥已撤销或账户不可用')
        items = [compact(r) for r in rows]

        handler._response_status = 200
        handler.send_response(200)
        handler.send_header('Content-Type', 'text/event-stream; charset=utf-8')
        handler.send_header('Cache-Control', 'no-store')
        handler.send_header('Connection', 'keep-alive')
        handler.send_header('X-Accel-Buffering', 'no')
        req_id = getattr(handler, '_request_id', None)
        if req_id:
            handler.send_header('X-Request-Id', req_id)
        if hasattr(handler, '_send_security_headers'):
            handler._send_security_headers()
        else:
            handler.send_header('X-Content-Type-Options', 'nosniff')
            handler.send_header('X-Frame-Options', 'DENY')
            handler.send_header('Referrer-Policy', 'no-referrer')
            if getattr(handler.server, 'secure', False):
                handler.send_header('Strict-Transport-Security', 'max-age=31536000; includeSubDomains')
        handler.end_headers()
        handler.close_connection = True
        headers_sent = True

        seq = 0
        seen = {}
        for item in items:
            seen[item['id']] = (item['status'], item['done'], item['message'], item['updated'])
        seq += 1
        handler.wfile.write(_format_sse('snapshot', {'items': items, 'missing': missing}, seq))
        handler.wfile.flush()

        def all_terminal(current_items):
            if not raw_ids:
                return False
            by_id = {x['id']: x for x in current_items}
            return all((jid in missing) or (jid in by_id and by_id[jid]['status'] in TERMINAL_STATUSES) for jid in raw_ids)

        if all_terminal(items):
            seq += 1
            handler.wfile.write(_format_sse('batch_complete', {'items': items, 'missing': missing}, seq))
            handler.wfile.flush()
            return

        deadline = time.monotonic() + timeout
        last_keepalive = time.monotonic()
        last_auth_check = time.monotonic()
        recheck_every = max(0.05, float(auth_check_interval))
        while time.monotonic() < deadline:
            time.sleep(min(interval, max(0.05, deadline - time.monotonic())))
            if auth_check is not None and (time.monotonic() - last_auth_check) >= recheck_every:
                last_auth_check = time.monotonic()
                state = auth_check()
                if state is False or state == 'revoked':
                    seq += 1
                    handler.wfile.write(_format_sse('revoked', {'reason': 'credentials_revoked'}, seq))
                    handler.wfile.flush()
                    return
            rows, missing = fetch_rows()
            items = [compact(r) for r in rows]
            changed = False
            for item in items:
                sig = (item['status'], item['done'], item['message'], item['updated'])
                prev = seen.get(item['id'])
                if prev != sig:
                    seen[item['id']] = sig
                    changed = True
                    ev = 'job_complete' if item['status'] in TERMINAL_STATUSES else 'job_update'
                    seq += 1
                    handler.wfile.write(_format_sse(ev, item, seq))
            if changed:
                handler.wfile.flush()
                last_keepalive = time.monotonic()
            if all_terminal(items):
                seq += 1
                handler.wfile.write(_format_sse('batch_complete', {'items': items, 'missing': missing}, seq))
                handler.wfile.flush()
                return
            if time.monotonic() - last_keepalive >= 15:
                handler.wfile.write(b': keepalive\n\n')
                handler.wfile.flush()
                last_keepalive = time.monotonic()
        seq += 1
        handler.wfile.write(_format_sse('timeout', {'reason': 'stream_window_elapsed'}, seq))
        handler.wfile.flush()
    except (BrokenPipeError, ConnectionResetError, OSError):
        pass
    except Exception:
        if not headers_sent:
            raise
        try:
            handler.wfile.write(_format_sse('error', {'error': '事件流暂时中断，请重新连接'}))
            handler.wfile.flush()
        except OSError:
            pass
    finally:
        with _SSE_LOCK:
            _SSE_TOTAL = max(0, _SSE_TOTAL - 1)
            remaining = _SSE_COUNTS.get(owner, 1) - 1
            if remaining <= 0:
                _SSE_COUNTS.pop(owner, None)
            else:
                _SSE_COUNTS[owner] = remaining
