"""Regression tests for Kinora backend hardening improvements (auth, batch, SSE, backpressure, WAL/DDL)."""
from contextlib import closing
import io
import json
import logging
from pathlib import Path
import socket
import sqlite3
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock, patch
import urllib.error
import urllib.request

PROJECT = Path(__file__).resolve().parents[1]
for entry in (str(PROJECT / 'scripts'), str(PROJECT)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

from g2h import api_usage, db as g2h_db, resource_quota
from g2h.harness.store import Store as HarnessStore
import gadget_events
from gadget_keys import Keys
from review_access import backfill_custom_owners, cancel_owner_jobs, owners_map
from review_auth import AccountBlocked, Auth
from review_custom import Custom
import review_server


class DummySSEHandler:
    def __init__(self):
        self.wfile = io.BytesIO()
        self.headers_sent = []
        self.status = None
        self.close_connection = False
        self.server = type('Srv', (), {'secure': False})()

    def send_response(self, status):
        self.status = status

    def send_header(self, k, v):
        self.headers_sent.append((k, v))

    def end_headers(self):
        pass


class BackendHardeningTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / 'review').mkdir(parents=True, exist_ok=True)

    def tearDown(self):
        self.tmp.cleanup()

    def test_reset_password_preserves_disabled_state(self):
        auth = Auth(self.root / 'review')
        auth.create('alice', 'initial-password-123', role='user')
        auth.set_disabled('alice', True, actor='jfc')
        self.assertTrue(auth.is_disabled('alice'))

        new_pw = auth.reset_password('alice', actor='jfc')
        # Must remain disabled until explicitly enabled.
        self.assertTrue(auth.is_disabled('alice'))
        with self.assertRaises(AccountBlocked):
            auth.login('alice', new_pw, '127.0.0.1')

        auth.set_disabled('alice', False, actor='jfc')
        session, user = auth.login('alice', new_pw, '127.0.0.1')
        self.assertTrue(session)
        self.assertTrue(user['must_change'])

    def test_set_disabled_reports_partial_queue_cancel_failure(self):
        auth = Auth(self.root / 'review')
        auth.create('alice', 'initial-password-123', role='user')
        # Seed a real custom queue job and a corrupted retarget DB to simulate lock/IO failure.
        custom = Custom(self.root)
        with closing(custom.db()) as db, db:
            db.execute(
                "INSERT INTO requests(id,description,n,duration,owner,created,updated,status) VALUES('req1','walk',1,4,'alice',1,1,'queued')"
            )
        bad_retarget = self.root / 'review/retarget/jobs.sqlite3'
        bad_retarget.parent.mkdir(parents=True, exist_ok=True)
        bad_retarget.write_text('not-a-valid-sqlite-db')

        result = auth.set_disabled('alice', True, actor='jfc')
        self.assertTrue(result['ok'])
        self.assertTrue(result['disabled'])
        self.assertEqual(result.get('queue_cancel_pending'), ['retarget'])
        with closing(custom.db()) as db:
            row = db.execute("SELECT status,cancel FROM requests WHERE id='req1'").fetchone()
        self.assertEqual(row['status'], 'cancelled')
        self.assertEqual(row['cancel'], 1)

    def test_hot_sqlite_dbs_use_wal_and_cache_schema_init(self):
        g2h_db.reset_schema_cache()
        keys = Keys(self.root)
        harness = HarnessStore(self.root)
        custom = Custom(self.root)
        with closing(resource_quota.connect(self.root)) as db:
            rq_mode = db.execute('PRAGMA journal_mode').fetchone()[0]
        with closing(api_usage.ledger(self.root / 'review/api_usage.sqlite3')) as db:
            aq_mode = db.execute('PRAGMA journal_mode').fetchone()[0]
        with closing(keys.db()) as db:
            k_mode = db.execute('PRAGMA journal_mode').fetchone()[0]
        with closing(custom.db()) as db:
            c_mode = db.execute('PRAGMA journal_mode').fetchone()[0]
        with harness._db() as db:
            h_mode = db.execute('PRAGMA journal_mode').fetchone()[0]

        for name, mode in [('keys', k_mode), ('harness', h_mode), ('custom', c_mode), ('resource_quota', rq_mode), ('api_quota', aq_mode)]:
            self.assertEqual(str(mode).lower(), 'wal', f'{name} should be WAL')

        # Second init on same inode should hit cache without invoking init_fn.
        called = []
        ran = g2h_db.ensure_schema(keys.path, lambda db: called.append(1), wal=True, key='gadget_keys_v1')
        self.assertFalse(ran)
        self.assertEqual(called, [])

        # Removing and recreating file must re-run init_fn cleanly.
        keys.path.unlink()
        ran_after = g2h_db.ensure_schema(keys.path, lambda db: called.append(1), wal=True, key='gadget_keys_v1')
        self.assertTrue(ran_after)
        self.assertEqual(called, [1])

    def test_keys_check_active_is_read_only_and_sse_emits_revoked(self):
        auth = Auth(self.root / 'review')
        auth.create('alice', 'initial-password-123', role='user')
        auth.change_password('alice', 'initial-password-123', 'updated-password-456')
        keys = Keys(self.root)
        created = keys.create('alice', {'name': 'agent', 'scopes': ['read'], 'days': 7})
        raw_token = created['key']
        key_id = created['id']

        self.assertEqual(keys.check_active(raw_token, 'read'), 'active')
        # Transient DB error must return 'error' rather than falsely claiming 'revoked'.
        with patch.object(keys, 'ro_db', side_effect=sqlite3.OperationalError('database is locked')):
            self.assertEqual(keys.check_active(raw_token, 'read'), 'error')
        # Must not consume rate quota or update last_used.
        with closing(keys.ro_db()) as db:
            rate_row = db.execute('SELECT * FROM rates WHERE id=?', (key_id,)).fetchone()
            key_row = db.execute('SELECT last_used FROM keys WHERE id=?', (key_id,)).fetchone()
        self.assertIsNone(rate_row)
        self.assertEqual(key_row['last_used'], 0)

        # Simulate an active SSE stream where the key is revoked mid-stream.
        class StubQueue:
            def get_many(self, ids, user):
                return {
                    'items': [{
                        'id': ids[0], 'motion_id': 'm00000001', 'robot': 'g1',
                        'status': 'running', 'done': 1, 'total': 10, 'message': 'ok', 'updated': 1.0,
                    }],
                    'missing': [],
                }

        handler = DummySSEHandler()
        jid = 'a' * 32

        def revoke_soon():
            time.sleep(0.15)
            keys.revoke('alice', key_id)

        revoker = threading.Thread(target=revoke_soon, daemon=True)
        revoker.start()
        gadget_events.stream_retarget_events(
            handler,
            StubQueue(),
            {'username': 'alice', 'role': 'user'},
            {'ids': [jid], 'timeout': ['5'], 'interval': ['0.2']},
            auth_check=lambda: keys.check_active(raw_token, 'read'),
            auth_check_interval=0.1,
        )
        revoker.join(timeout=2)
        stream_text = handler.wfile.getvalue().decode('utf-8')
        self.assertIn('event: snapshot', stream_text)
        self.assertIn('event: revoked', stream_text)
        self.assertIn('credentials_revoked', stream_text)

    def test_retarget_batch_preserves_submitted_ids_on_item_db_error_and_webhook_failure(self):
        import review_gadget
        from urllib.parse import urlsplit

        auth = Auth(self.root / 'review')
        auth.create('alice', 'initial-password-123', role='user')
        auth.change_password('alice', 'initial-password-123', 'updated-password-456')
        keys = Keys(self.root)
        token = keys.create('alice', {'name': 'agent', 'scopes': ['read', 'retarget'], 'days': 7})['key']

        captured = {}

        class FakeQueue:
            def __init__(self):
                self.calls = 0

            def submit(self, item, user, store, **kwargs):
                self.calls += 1
                if self.calls == 2:
                    raise sqlite3.OperationalError('database is locked')
                return {'id': item['id'], 'motion_id': item['motion_id'], 'status': 'queued', 'owner': user['username']}

            def get_many(self, ids, user):
                return {'items': [], 'missing': []}

        class FakeHandler:
            headers = {'Authorization': 'Bearer ' + token, 'Content-Type': 'application/json'}
            server = type('Srv', (), {
                'store': type('St', (), {'root': self.root})(),
                'retarget': FakeQueue(),
            })()

            def origin_allowed(self):
                return True

            def body(self, limit=16000):
                return {
                    'items': [
                        {'id': '1' * 32, 'motion_id': 'm00000001'},
                        {'id': '2' * 32, 'motion_id': 'm00000002'},
                    ],
                    'webhook_url': 'https://example.com/hook',
                }

            def send(self, status, data, *args, **kwargs):
                captured['status'] = status
                captured['data'] = data

        with patch('gadget_library.detail', return_value={'motion_id': 'm00000001'}), \
             patch('gadget_events.validate_webhook_url', return_value='https://example.com/hook'), \
             patch('gadget_events.validate_webhook_secret', return_value=None), \
             patch.object(gadget_events.Webhooks, 'check_capacity', return_value=None), \
             patch.object(gadget_events.Webhooks, 'create', side_effect=ValueError('每个账户最多 20 个启用中的 webhook')):
            review_gadget.handle_api(FakeHandler(), urlsplit('/api/gadget/v1/retarget_batch'), True)

        self.assertEqual(captured['status'], 202)
        self.assertEqual(captured['data']['submitted'], 1)
        self.assertEqual(captured['data']['failed'], 1)
        self.assertEqual(captured['data']['job_ids'], ['1' * 32])
        self.assertEqual(captured['data']['items'][1]['status_code'], 503)
        self.assertEqual(captured['data']['webhook_error']['status_code'], 400)

    def test_slots_full_returns_plaintext_503_with_retry_after_and_request_id(self):
        server = review_server.Server(('127.0.0.1', 0), review_server.Handler)
        server.max_slots = 1
        server.slots = threading.BoundedSemaphore(1)
        server.slots.acquire()  # Exhaust all slots.
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with self.assertLogs('kinora.http', level='WARNING') as logs:
                with socket.create_connection(('127.0.0.1', server.server_port), timeout=3) as sock:
                    sock.sendall(b'GET /api/auth/me HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n')
                    raw = sock.recv(4096).decode('utf-8', errors='replace')
            self.assertIn('HTTP/1.1 503 Service Unavailable', raw)
            self.assertIn('Retry-After: 2', raw)
            self.assertIn('"code": "server_busy"', raw)
            self.assertEqual(server.rejected_slots, 1)
            self.assertTrue(any('slots_full' in line for line in logs.output))
        finally:
            server.slots.release()
            server.shutdown()
            server.server_close()

    def test_route_template_collapses_ids_and_gadget_kit_memoizes(self):
        self.assertEqual(review_server.route_template('/api/motions/m00000123/preview'), '/api/motions/:id/preview')
        self.assertEqual(review_server.route_template('/api/users/alice/reset'), '/api/users/:user/reset')
        self.assertEqual(review_server.route_template('/api/harness/tasks/task_abc_123/feedback'), '/api/harness/tasks/:id/feedback')

        web_dir = self.root / 'web'
        web_dir.mkdir()
        review_server._GADGET_KIT_CACHE.clear()
        calls = []

        def fake_build(dest):
            calls.append(dest)
            Path(dest).write_bytes(b'PK\x05\x06' + b'\x00' * 18)

        with patch('build_gadget.build', side_effect=fake_build):
            first = review_server.gadget_kit_bytes(web_dir)
            second = review_server.gadget_kit_bytes(web_dir)
        self.assertEqual(first, second)
        self.assertEqual(len(calls), 1)

    def test_backfill_custom_owners_batches_all_rows(self):
        custom = Custom(self.root)
        with closing(custom.db()) as db, db:
            db.execute(
                "INSERT INTO requests(id,description,n,duration,owner,created,updated,status,seed) VALUES('req_a','walk',3,4,'alice',1,1,'done',100)"
            )
        cat = self.root / 'prompts.sqlite3'
        with closing(sqlite3.connect(cat)) as db, db:
            db.execute('CREATE TABLE motion_links(number INTEGER PRIMARY KEY, task_id TEXT, text_id TEXT, topic TEXT, seed INTEGER)')
            db.executemany(
                'INSERT INTO motion_links VALUES(?,?,?,?,?)',
                [(10, 't1', 'x1', 'custom', 100), (11, 't2', 'x2', 'custom', 101), (12, 't3', 'x3', 'custom', 102)],
            )
        backfill_custom_owners(self.root)
        from g2h.farm_index import short_id
        ids = [short_id(10), short_id(11), short_id(12)]
        found = owners_map(self.root, ids)
        self.assertEqual({k: v['owner'] for k, v in found.items()}, {mid: 'alice' for mid in ids})

    def test_retarget_outbox_crash_recovery_dedup_and_retry_backoff(self):
        from http.server import BaseHTTPRequestHandler, HTTPServer
        import os
        from review_retarget import Retarget

        queue = Retarget(self.root)
        received = []
        fail_first = {'fail': True}

        class HookHandler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get('Content-Length', '0'))
                raw = self.rfile.read(length)
                if fail_first['fail']:
                    fail_first['fail'] = False
                    self.send_response(500)
                    self.end_headers()
                    return
                received.append((dict(self.headers.items()), raw))
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'ok')

            def log_message(self, *args):
                pass

        srv = HTTPServer(('127.0.0.1', 0), HookHandler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            jid = 'c' * 32
            hook_url = f'http://127.0.0.1:{srv.server_port}/hook'
            with patch.dict(os.environ, {'MOTIONFARM_ALLOW_LOCAL_WEBHOOK': '1'}):
                hook = gadget_events.Webhooks(self.root).create('alice', {
                    'url': hook_url, 'secret': 'outbox-secret-1234', 'job_ids': [jid],
                })
                # Simulate job running -> done commit followed by worker crash BEFORE _notify_terminal.
                with closing(queue.db()) as db, db:
                    db.execute(
                        "INSERT INTO jobs(id,owner,motion_id,robot,status,created,updated,done,total,message) "
                        "VALUES(?,?,?,?,?,?,?,?,?,?)",
                        (jid, 'alice', 'm00000001', 'casbot02_23dof', 'running', 10.0, 10.0, 0, 10, 'running'),
                    )
                    db.execute("UPDATE jobs SET status='done', done=10, updated=11.0 WHERE id=?", (jid,))

                # Trigger must have atomically persisted the outbox record in the same transaction.
                with closing(queue.db()) as db:
                    ob = db.execute('SELECT * FROM webhook_outbox WHERE job_id=?', (jid,)).fetchone()
                self.assertIsNotNone(ob)
                self.assertIsNone(ob['dispatched_at'])

                # First drain hits HTTP 500 -> schedules retry with backoff, not marked dispatched.
                first = queue.drain_outbox(delays=(0,))
                self.assertEqual(first, {'claimed': 1, 'dispatched': 0, 'retried': 1, 'exhausted': 0})
                with closing(queue.db()) as db:
                    ob = db.execute('SELECT attempts, next_attempt, dispatched_at, exhausted_at FROM webhook_outbox WHERE job_id=?', (jid,)).fetchone()
                    self.assertEqual(ob['attempts'], 1)
                    self.assertIsNone(ob['dispatched_at'])
                    self.assertIsNone(ob['exhausted_at'])
                    self.assertGreater(ob['next_attempt'], time.time())
                    # Fast-forward next_attempt to simulate backoff expiry.
                    db.execute('UPDATE webhook_outbox SET next_attempt=0 WHERE job_id=?', (jid,))
                    db.commit()

                # Second drain succeeds and marks outbox dispatched.
                second = queue.drain_outbox(delays=(0,))
                self.assertEqual(second, {'claimed': 1, 'dispatched': 1, 'retried': 0, 'exhausted': 0})
                self.assertEqual(len(received), 1)
                hdrs = {k.lower(): v for k, v in received[0][0].items()}
                expected_dlv = gadget_events.stable_delivery_id(hook['id'], jid, 'retarget.done')
                self.assertEqual(hdrs.get('x-motionfarm-delivery'), expected_dlv)

                # A late failure write must never overwrite an already-delivered record.
                hooks_db = gadget_events.Webhooks(self.root)
                hooks_db.record_delivery(expected_dlv, hook['id'], 'alice', jid, 'retarget.done', 'failed', 409, 2, 'conflict', None)
                self.assertTrue(hooks_db.is_delivered(expected_dlv))

                # Replaying delivery for the same (webhook, job, event) must be deduplicated.
                ok, delivered, _ = gadget_events.deliver_retarget_terminal_sync(
                    self.root,
                    {'id': jid, 'owner': 'alice', 'motion_id': 'm00000001', 'robot': 'casbot02_23dof', 'status': 'done'},
                    hooks=[hook],
                    delays=(0,),
                )
                self.assertTrue(ok)
                self.assertEqual(delivered, 1)
                self.assertEqual(len(received), 1)
        finally:
            srv.shutdown()
            srv.server_close()
            t.join(timeout=3)

    def test_motion_infos_batches_by_topic_without_n_plus_1(self):
        from g2h import farm_index

        for topic, tasks in [('walking', ['tw1', 'tw2', 'tw3']), ('jumping', ['tj1', 'tj2', 'tj3'])]:
            tdir = self.root / 'topics' / topic
            tdir.mkdir(parents=True, exist_ok=True)
            (tdir / 'motions_000000.pkl').write_bytes(b'stub')
            with closing(sqlite3.connect(tdir / 'index.sqlite3')) as db, db:
                db.executescript('''
                    CREATE TABLE tasks(id TEXT PRIMARY KEY, state TEXT, error TEXT, spec TEXT);
                    CREATE TABLE records(id TEXT PRIMARY KEY, shard INTEGER, offset INTEGER, bytes INTEGER, sha256 TEXT);
                ''')
                for idx, tid in enumerate(tasks):
                    db.execute('INSERT INTO tasks VALUES(?,?,?,?)', (tid, 'done', None, json.dumps({'farm': {'source': {}}})))
                    db.execute('INSERT INTO records VALUES(?,?,?,?,?)', (tid, 0, idx * 10, 10, 'ab' * 32))

        rows = [
            (1, 'tw1', 'tx1', 'walking', 1),
            (2, 'tj1', 'tx2', 'jumping', 2),
            (3, 'tw2', 'tx3', 'walking', 3),
            (4, 'tj2', 'tx4', 'jumping', 4),
            (5, 'tw3', 'tx5', 'walking', 5),
            (6, 'tj3', 'tx6', 'jumping', 6),
        ]
        real_connect = sqlite3.connect
        connect_calls = []

        def counting_connect(*args, **kwargs):
            connect_calls.append(args[0])
            return real_connect(*args, **kwargs)

        with patch('g2h.farm_index.sqlite3.connect', side_effect=counting_connect):
            batched = farm_index.motion_infos(self.root, rows)

        self.assertEqual(len(connect_calls), 2, f'Expected 1 open per topic, got {len(connect_calls)}')
        singles = [farm_index.motion_info(self.root, r) for r in rows]
        self.assertEqual(batched, singles)

    def test_declarative_route_table_matches_nginx_contract(self):
        import review_routes
        nginx_text = (PROJECT / 'deploy/nginx.conf').read_text()
        violations = review_routes.verify_nginx_contract(nginx_text)
        self.assertEqual(violations, [], f'Nginx contract drift detected: {violations}')
        # Mutating app upstream port must be detected (no false negative).
        broken = review_routes.verify_nginx_contract(nginx_text.replace('18765', '19999'))
        self.assertTrue(broken)

    def test_db_rejects_symlink_before_resolve(self):
        target = self.root / 'outside.sqlite3'
        target.write_bytes(b'untouched')
        link = self.root / 'review/evil.sqlite3'
        link.symlink_to(target)
        with self.assertRaises(PermissionError):
            g2h_db.ensure_schema(link, lambda db: None, wal=True, key='symlink_test')
        self.assertEqual(target.read_bytes(), b'untouched')

    def test_retarget_worker_subprocess_imports_without_pythonpath(self):
        import os
        import subprocess
        lock_file = self.root / 'worker.lock'
        env = {k: v for k, v in os.environ.items() if k != 'PYTHONPATH'}
        with lock_file.open('w') as lock:
            proc = subprocess.run(
                [sys.executable, str(PROJECT / 'scripts/review_retarget.py'), str(self.root), str(lock.fileno()), '0', '0'],
                env=env,
                pass_fds=(lock.fileno(),),
                capture_output=True,
                text=True,
                timeout=10,
            )
        self.assertEqual(proc.returncode, 0, proc.stderr)


if __name__ == '__main__':
    unittest.main()
