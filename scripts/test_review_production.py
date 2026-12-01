import json
import os
import fcntl
import sqlite3
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch,Mock
from contextlib import closing
from review_production import Production


class ProductionTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
        self.config=self.root/'topics.json';self.config.write_text(json.dumps({'topics':[{'id':'walking','name':'走路'}]}))
        self.p=Production(self.root,self.config)
        self.settings=dict(topics=['walking'],per_topic=1,k=2,rounds=1,duration=8)

    def tearDown(self): self.tmp.cleanup()

    def launch(self):
        with patch('review_production.subprocess.Popen') as popen:
            popen.return_value.pid=os.getpid();popen.return_value.wait.return_value=0
            return self.p.launch(self.settings,'tester')['job_id']

    def test_single_job_and_stop(self):
        job=self.launch()
        with self.assertRaises(ValueError): self.launch()
        self.p.cancel();self.assertTrue(self.p.cancelled(job))
        self.p.update(job,status='stopped')
        self.assertNotEqual(job,self.launch())

    def test_cancel_before_worker_claim_releases_slot_even_if_a_worker_already_read_the_job(self):
        job = self.launch()
        replacement = Production(self.root, self.config)
        validate = self.p.validate
        next_job = None

        def cancel_while_worker_is_starting(settings):
            nonlocal next_job
            validated = validate(settings)
            self.p.cancel()
            next_job = replacement.launch(self.settings, 'tester')['job_id']
            return validated

        with patch.object(self.p, 'validate', side_effect=cancel_while_worker_is_starting), \
                patch.object(self.p, 'command') as command:
            self.p.execute(job)
        command.assert_not_called()
        with closing(self.p.db()) as db:
            old = db.execute('SELECT status,stage,stop FROM jobs WHERE id=?', (job,)).fetchone()
            new = db.execute('SELECT status FROM jobs WHERE id=?', (next_job,)).fetchone()
        self.assertEqual(tuple(old), ('stopped', 'stopped', 1))
        self.assertEqual(new['status'], 'queued')

    def test_cancelled_queued_production_releases_slot_over_http_and_on_worker_recovery(self):
        from test_review_access import AccessTests

        fixture = AccessTests()
        fixture.setUp()
        self.addCleanup(fixture.tearDown)
        api = fixture.server.production = Production(fixture.root, fixture.fixture.config)
        first_status, first = fixture.call('/api/production/start', 'jfc', self.settings)
        self.assertEqual(first_status, 202, first)
        self.assertEqual(fixture.call('/api/production/stop', 'jfc', {})[0], 202)
        second_status, second = fixture.call('/api/production/start', 'jfc', self.settings)
        self.assertEqual(second_status, 202, second)
        jobs = fixture.call('/api/production', 'jfc')[1]['jobs']
        self.assertEqual([(job['id'], job['status']) for job in jobs],
                         [(second['job_id'], 'queued'), (first['job_id'], 'stopped')])
        with closing(api.db()) as db, db:
            db.execute("UPDATE jobs SET stop=1,status='stopping',updated=0 WHERE id=?", (second['job_id'],))
        worker = Production(fixture.root, fixture.fixture.config, worker=True)
        with (fixture.root / 'gpu_worker.lock').open('a') as busy_gpu:
            fcntl.flock(busy_gpu, fcntl.LOCK_EX | fcntl.LOCK_NB)
            worker.recover()
        rows = fixture.call('/api/production', 'jfc')[1]['jobs']
        self.assertTrue(all(row['status'] == 'stopped' for row in rows))

    def test_scheduler_skip_and_pause_and_restart(self):
        self.p.configure(dict(enabled=True,settings=self.settings,interval_minutes=5),'tester')
        job=self.launch()
        with closing(self.p.db()) as db, db: db.execute('UPDATE schedule SET next_at=0')
        worker = Production(self.root, self.config, worker=True)
        with patch.object(worker,'launch') as launch, patch.object(worker,'_spawn'):
            worker.tick(custom=False);launch.assert_not_called()
        with closing(self.p.db()) as db:
            self.assertIn('跳过',db.execute('SELECT last_message FROM schedule').fetchone()[0])
        self.p.update(job,status='completed')
        with closing(self.p.db()) as db, db: db.execute('UPDATE schedule SET next_at=0')
        other=Production(self.root,self.config,worker=True)
        with patch.object(other,'launch') as launch:
            other.tick(custom=False);launch.assert_called_once_with({**self.settings,'continuous':False},'tester','scheduler')
        other.configure({'enabled':False},'tester')
        with patch.object(other,'launch') as launch: other.tick(custom=False);launch.assert_not_called()

    def test_stale_worker_recovery(self):
        job=self.launch()
        with closing(self.p.db()) as db, db:
            db.execute("UPDATE jobs SET identity=NULL,pid=NULL,updated=0,status='running'")
        worker = Production(self.root, self.config, worker=True)
        with patch.object(worker,'_spawn') as spawn:
            worker.recover();spawn.assert_called_once_with(job)
        with closing(self.p.db()) as db: self.assertEqual(db.execute('SELECT stage FROM jobs').fetchone()[0],'recovering')

    def test_pipeline_failure_and_cancel_before_gpu(self):
        job=self.launch()
        def api_cancel(*args,**kwargs): self.p.cancel();return False
        with patch.object(self.p,'command',side_effect=api_cancel) as command:
            self.p.execute(job);self.assertEqual(command.call_count,1)
        with closing(self.p.db()) as db:self.assertEqual(db.execute('SELECT status FROM jobs WHERE id=?',(job,)).fetchone()[0],'stopped')
        job=self.launch()
        with patch.object(self.p,'command',side_effect=RuntimeError('test failure')):
            self.p.execute(job)
        with closing(self.p.db()) as db:self.assertEqual(db.execute('SELECT status FROM jobs WHERE id=?',(job,)).fetchone()[0],'failed')

    def test_validation_and_process_launch_failure(self):
        for bad in [dict(k=0),dict(topics=['../bad']),dict(duration=99),dict(rounds=True)]:
            with self.assertRaises(ValueError):self.p.validate({**self.settings,**bad})
        worker = Production(self.root, self.config, worker=True)
        with patch('review_production.subprocess.Popen',side_effect=OSError('unavailable')) as popen:
            job = self.p.launch(self.settings,'tester')['job_id']
            popen.assert_not_called()
            with self.assertRaises(OSError):
                worker.recover()
        with closing(self.p.db()) as db:
            self.assertEqual(db.execute('SELECT status FROM jobs WHERE id=?', (job,)).fetchone()[0], 'queued')
        with patch.object(worker, '_spawn') as spawn:
            worker.recover()
            spawn.assert_called_once_with(job)

    def test_full_command_sequence_and_gpu_exclusion(self):
        folder=self.root/'topics/walking';folder.mkdir(parents=True)
        with closing(sqlite3.connect(folder/'index.sqlite3')) as db:
            db.executescript('CREATE TABLE tasks(state);CREATE TABLE shards(number,bytes);')
        job=self.launch()
        with patch.object(self.p,'command',return_value=True) as command:
            self.p.execute(job)
            self.assertEqual(command.call_count,1) # Empty queue does not launch GPU.
            self.assertIn('--enqueue',command.call_args_list[0].args[1])
        with closing(self.p.db()) as db:self.assertEqual(db.execute('SELECT status FROM jobs WHERE id=?',(job,)).fetchone()[0],'completed')
        job=self.launch()
        with closing(sqlite3.connect(folder/'index.sqlite3')) as db, db:
            db.executemany('INSERT INTO tasks VALUES (?)', [('pending',)] * 5)
        with (self.root/'gpu_worker.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            with patch.object(self.p,'command') as command,patch('production_flow.time.sleep',side_effect=lambda _:self.p.cancel()):
                self.p.execute(job);command.assert_not_called()
        with closing(self.p.db()) as db:self.assertEqual(db.execute('SELECT status FROM jobs WHERE id=?',(job,)).fetchone()[0],'stopped')

    def test_continuous_without_rounds_and_stop_after_two_rounds(self):
        self.settings={k:v for k,v in self.settings.items() if k!='rounds'}
        self.settings['continuous']=True
        self.assertTrue(self.p.validate(self.settings)['continuous'])
        with self.assertRaises(ValueError):self.p.configure(dict(enabled=True,settings=self.settings,interval_minutes=5),'tester')
        job=self.launch();count=[]
        def command(*args):
            count.append(1)
            if len(count)==2:self.p.cancel();return False
            return True
        with patch.object(self.p,'command',side_effect=command):self.p.execute(job)
        self.assertEqual(len(count),2)
        with closing(self.p.db()) as db:self.assertEqual(db.execute('SELECT status FROM jobs WHERE id=?',(job,)).fetchone()[0],'stopped')

    def test_prompt_skip_is_recoverable_but_api_failure_is_not(self):
        job=self.launch()
        child=Mock();child.poll.return_value=3;child.returncode=3
        with patch('review_production.subprocess.Popen',return_value=child),patch('review_production.time.sleep'):
            self.assertTrue(self.p.command(job,['/project/qwen_motion_agent.py'],1))
            child.returncode=1
            with self.assertRaisesRegex(RuntimeError,'文本生成 / 语义审核'):
                self.p.command(job,['/project/qwen_motion_agent.py'],1)

    def test_legacy_batch_setting_becomes_one_prompt(self):
        self.assertEqual(self.p.validate({**self.settings,'per_topic':3})['per_topic'],1)

    def test_transient_backoff_capped_then_recovers(self):
        job=self.launch()
        with patch.object(self.p,'_command_once',side_effect=[75]*5+[True]) as run, \
                patch('review_production.time.sleep') as sleep:
            self.assertTrue(self.p.command(job,['qwen_motion_agent.py'],1))
        self.assertEqual(run.call_count,6)
        self.assertEqual(sleep.call_count,10+30+60+300+300)

    def test_stop_during_recovery_wait(self):
        job=self.launch()
        with patch.object(self.p,'_command_once',return_value=75) as run, \
                patch('review_production.time.sleep',side_effect=lambda _:self.p.cancel()):
            self.assertFalse(self.p.command(job,['qwen_motion_agent.py'],1))
        run.assert_called_once()

    def test_only_api_transient_exit_is_retryable(self):
        job=self.launch()
        child=Mock();child.poll.return_value=75;child.returncode=75
        with patch('review_production.subprocess.Popen',return_value=child):
            self.assertEqual(self.p._command_once(job,['qwen_motion_agent.py'],1),75)
            with self.assertRaisesRegex(RuntimeError,'动作生成'):
                self.p.command(job,['motion_collector.py'],1)

    def test_command_launcher_uses_existing_python_or_wrapper(self):
        import sys
        import review_production
        cmd = review_production._python_command('qwen_motion_agent.py')
        self.assertNotIn(str(review_production.PROJECT / 'python3'), cmd)
        if cmd[0] == 'bash':
            self.assertTrue(Path(cmd[1]).is_file())
        else:
            self.assertEqual(cmd[0], sys.executable)
            self.assertTrue(Path(cmd[0]).is_file())

        job = self.launch()
        child = Mock(); child.poll.return_value = 0; child.returncode = 0
        with tempfile.TemporaryDirectory() as fake_proj:
            fake = Path(fake_proj)
            with patch.object(review_production, 'PROJECT', fake), \
                    patch('review_production.subprocess.Popen', return_value=child) as popen:
                self.assertTrue(self.p._command_once(job, ['worker.py', '--flag'], None))
                self.assertEqual(popen.call_args.args[0], [sys.executable, 'worker.py', '--flag'])
            wrapper = fake / 'commands/python_on_jfc.sh'
            wrapper.parent.mkdir(parents=True)
            wrapper.write_text('#!/usr/bin/env bash\nexec python3 "$@"\n')
            with patch.object(review_production, 'PROJECT', fake), \
                    patch('review_production.subprocess.Popen', return_value=child) as popen:
                self.assertTrue(self.p._command_once(job, ['worker.py', '--flag'], None))
                self.assertEqual(popen.call_args.args[0], ['bash', str(wrapper), 'worker.py', '--flag'])

    def test_production_flow_pending_accepts_relative_root(self):
        import production_flow
        from g2h.collection_store import connect
        old_cwd = os.getcwd()
        try:
            os.chdir(self.root)
            rel = Path('rel_farm')
            db = connect(rel / 'topics/walking')
            try:
                with db:
                    db.execute("INSERT INTO tasks(id, spec) VALUES (?, ?)", ('t1', '{}'))
            finally:
                db.close()
            self.assertEqual(production_flow.pending(rel, 'walking'), 1)
            self.assertEqual(production_flow.pending('rel_farm', 'walking'), 1)
        finally:
            os.chdir(old_cwd)

    def test_superseded_semantic_reject_does_not_brick_topic_but_terminal_failure_still_stops(self):
        import production_flow
        from g2h.collection_store import CollectionStore, task_id
        from g2h.semantic_queue import reject

        folder = self.root / 'topics/walking'
        spec1 = {'text': 'A person walks left.', 'topic': 'walking', 'seed': 42, 'duration_s': 8}
        id1 = task_id(spec1)
        report = {'status': 'fail', 'reasons': ['要求向左侧移'], 'checks': []}

        with CollectionStore(folder) as store:
            with store.db:
                store.db.execute("INSERT INTO tasks(id, spec) VALUES (?, ?)", (id1, json.dumps(spec1)))
            job1 = {'id': id1, 'spec': spec1, 'motion': str(folder / 'work/missing.npz')}
            reject(store, job1, report)
            self.assertFalse(production_flow._has_terminal_failure(store.db))
            id2, raw2 = store.db.execute("SELECT id, spec FROM tasks WHERE state='pending'").fetchone()

        # Batch production continues past superseded semantic failure and completes when retry succeeds.
        job = self.launch()
        def fake_command(job_id, arguments, gpu_fd, cmd_folder=None):
            if Path(arguments[0]).name == 'motion_collector.py':
                with closing(sqlite3.connect(folder / 'index.sqlite3')) as db, db:
                    db.execute("UPDATE tasks SET state='done' WHERE state='pending'")
            return True

        with patch.object(self.p, 'command', side_effect=fake_command):
            self.p.execute(job)
        with closing(self.p.db()) as db:
            self.assertEqual(db.execute('SELECT status FROM jobs WHERE id=?', (job,)).fetchone()[0], 'completed')

        # Future run on the same topic is not bricked by historical superseded semantic-reject row.
        with closing(sqlite3.connect(folder / 'index.sqlite3')) as db, db:
            db.execute("INSERT INTO tasks(id, spec) VALUES (?, ?)", ('future-task', json.dumps({'seed': 99})))
        job_next = self.launch()
        with patch.object(self.p, 'command', side_effect=fake_command):
            self.p.execute(job_next)
        with closing(self.p.db()) as db:
            self.assertEqual(db.execute('SELECT status FROM jobs WHERE id=?', (job_next,)).fetchone()[0], 'completed')

        # Exhausted semantic failure (attempt 3/3 with no retry child) still stops production.
        with CollectionStore(folder) as store:
            spec2 = json.loads(raw2)
            reject(store, {'id': id2, 'spec': spec2, 'motion': str(folder / 'work/missing.npz')}, report)
            id3, raw3 = store.db.execute("SELECT id, spec FROM tasks WHERE state='pending'").fetchone()
            spec3 = json.loads(raw3)
            reject(store, {'id': id3, 'spec': spec3, 'motion': str(folder / 'work/missing.npz')}, report)
            self.assertTrue(production_flow._has_terminal_failure(store.db))
            with store.db:
                store.db.execute("INSERT INTO tasks(id, spec) VALUES (?, ?)", ('pending-after-exhaust', '{}'))

        job_fail = self.launch()
        with patch.object(self.p, 'command', side_effect=fake_command):
            self.p.execute(job_fail)
        with closing(self.p.db()) as db:
            row = db.execute('SELECT status, message FROM jobs WHERE id=?', (job_fail,)).fetchone()
            self.assertEqual(row['status'], 'failed')
            self.assertIn('有失败任务', row['message'])

        # Non-semantic failure (including NULL error) is always terminal.
        with CollectionStore(self.root / 'topics/running') as store:
            with store.db:
                store.db.execute("INSERT INTO tasks(id, spec, state, error) VALUES (?, ?, 'failed', NULL)", ('f1', '{}'))
            self.assertTrue(production_flow._has_terminal_failure(store.db))

    def test_supervisor_submits_custom_robot_slot_when_external_scheduler_enabled(self):
        import sys
        import production_supervisor
        from review_retarget import SLOT_LIMIT

        class OneShotEvent:
            def __init__(self):
                self._set = False
            def is_set(self):
                return self._set
            def set(self):
                self._set = True
            def wait(self, timeout=None):
                self._set = True

        for external in (True, False):
            with self.subTest(external=external), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                cfg = root / 'topics.json'
                cfg.write_text(json.dumps({'topics': [{'id': 'walking', 'name': '走路'}]}))
                if external:
                    sched = root / 'review/retarget/scheduler.json'
                    sched.parent.mkdir(parents=True, exist_ok=True)
                    sched.write_text(json.dumps({'external_scheduler': True, 'total_slots': 8}))
                prod_mock = Mock()
                prod_mock.folder = root / 'review/production'
                prod_mock.folder.mkdir(parents=True, exist_ok=True)
                retarget_stage = Mock()
                control_stage = Mock()
                pipeline_mock = Mock()
                pipeline_mock.stages = {'control': control_stage, 'retarget': retarget_stage}
                retarget_mock = Mock()
                stop_ev = OneShotEvent()
                with patch.dict(os.environ, {'SQLITE_TMPDIR': tmp}), \
                        patch.object(sys, 'argv', ['production_supervisor.py', '--root', str(root), '--config', str(cfg)]), \
                        patch.object(production_supervisor, 'Production', return_value=prod_mock), \
                        patch.object(production_supervisor, 'Pipeline', return_value=pipeline_mock), \
                        patch.object(production_supervisor, 'Custom', return_value=Mock()), \
                        patch.object(production_supervisor, 'Retarget', return_value=retarget_mock), \
                        patch.object(production_supervisor, 'MotionEdits', return_value=Mock()), \
                        patch.object(production_supervisor.threading, 'Event', return_value=stop_ev), \
                        patch.object(production_supervisor.signal, 'signal'):
                    production_supervisor.main()
                if external:
                    retarget_stage.submit.assert_called_once_with(
                        'custom-robot', retarget_mock.tick, SLOT_LIMIT - 1, True, stop_ev, True
                    )
                else:
                    names = [c.args[0] for c in retarget_stage.submit.call_args_list]
                    self.assertEqual(names, ['retarget-0', 'retarget-1'])


if __name__=='__main__':unittest.main()
