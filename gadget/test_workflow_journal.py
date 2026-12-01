import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import motionfarm_mcp as mcp
from workflow_journal import Journal

TEXT='A person walks slowly forward with relaxed arms and separate foot tracks throughout the motion.'
class Client:
    url='https://example.invalid'
    key='private-api-key'
    def __init__(self,fail=False):self.fail=fail;self.calls=[]
    def request(self,endpoint,value=None,binary=False):
        if endpoint=='identity':return dict(schema_version='gadget-account-v1',server_id='1'*32,account_id='2'*32,username='alice')
        self.calls.append(endpoint)
        if self.fail:raise TimeoutError('secret server failure')
        if binary:return b'artifact'
        return {'job':{'status':'completed'},'checks':{'balance':'unknown'}}

class JournalTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory();self.addCleanup(tmp.cleanup);self.root=Path(tmp.name)
        env=patch.dict(os.environ,{'MOTIONFARM_OUTPUT_DIR':tmp.name});env.start();self.addCleanup(env.stop)
    def test_uncertain_post_is_durable_and_recovery_never_posts(self):
        c=Client(True);args=dict(request_id='stable-001',text=TEXT)
        with self.assertRaises(TimeoutError):mcp.invoke('generate_motion',args,c)
        recovered=mcp.invoke('workflow_recovery',{},Client())['records'][0]
        self.assertEqual(recovered['submission'],'uncertain')
        self.assertEqual(recovered['id'],'stable-001')
        raw=next(Journal(c).root.glob('*.json')).read_text()
        for secret in (TEXT,c.key,'secret server failure'):self.assertNotIn(secret,raw)
        c=Client();mcp.invoke('get_job',dict(kind='generate',id='stable-001'),c)
        mcp.invoke('generate_motion',args,c)
        self.assertEqual(c.calls,['generate?id=stable-001&after=0','generate'])
        with self.assertRaisesRegex(ValueError,'different arguments'):mcp.invoke('generate_motion',dict(args,n=2),c)
    def test_files_quality_and_status_survive_new_client(self):
        c=Client();args=dict(kind='retarget',id='a'*32)
        mcp.invoke('get_job',args,c);mcp.invoke('download_artifact',args,c);mcp.invoke('quality_report',args,c)
        record=mcp.invoke('workflow_recovery',args,Client())['record']
        self.assertEqual(record['server_status'],'completed');self.assertTrue(record['artifact']['sha256'])
        self.assertTrue(record['quality_report_fetched']);self.assertIn('unverified',record['quality_state'])
    def test_account_isolation_and_cursor(self):
        c=Client();j=Journal(c)
        for i in range(3):j.update('generate',str(i),server_status='unknown')
        page=j.recover(limit=2);other=j.recover(limit=2,after=page['next_after'])
        self.assertEqual(len(page['records'])+len(other['records']),3)
        c.key='another-private-key';self.assertEqual(Journal(c).recover()['records'],[])
    def test_symlinks_and_oversize_fail_closed(self):
        j=Journal(Client());target=self.root/'outside';target.write_text('original')
        path=j.path('generate','x');path.symlink_to(target)
        with self.assertRaises(ValueError):j.update('generate','x')
        self.assertEqual(target.read_text(),'original');path.unlink();path.write_text('x'*65537)
        with self.assertRaises(ValueError):j.read('generate','x')
    def test_submit_written_before_send_and_locked(self):
        j=Journal(Client())
        def send():
            self.assertEqual(j.read('generate','x')['submission'],'uncertain')
            with self.assertRaises((BlockingIOError,OSError)):
                with j.lock('generate','x'):pass
            return {'ok':True}
        j.submit('generate','x',{'n':1},send)
        self.assertEqual(j.read('generate','x')['submission'],'acknowledged')

    def test_imported_source_mimp_and_bare_id_share_one_journal_record(self):
        upload_id = 'c' * 32
        mid = 'mimp' + upload_id
        npz_path = self.root / 'clip.npz'
        npz_path.write_bytes(b'numeric npz fixture')
        class ImportClient(Client):
            def request(self, endpoint, value=None, binary=False):
                if endpoint == 'identity':
                    return dict(schema_version='gadget-account-v1', server_id='1'*32, account_id='2'*32, username='alice')
                self.calls.append(endpoint)
                if endpoint == 'import':
                    return {'motion_id': mid, 'sha256': '0'*64}
                if binary:
                    return b'numeric npz fixture'
                return {'motion_id': mid, 'quality': {'status': 'incomplete'}}
        c = ImportClient()
        mcp.invoke('import_motion', {'id': upload_id, 'file': str(npz_path), 'text': 'walk'}, c)
        mcp.invoke('download_artifact', {'kind': 'source', 'id': mid}, c)
        mcp.invoke('quality_report', {'kind': 'source', 'id': mid}, c)
        by_bare = mcp.invoke('workflow_recovery', {'kind': 'source', 'id': upload_id}, ImportClient())['record']
        by_mimp = mcp.invoke('workflow_recovery', {'kind': 'source', 'id': mid}, ImportClient())['record']
        self.assertEqual(by_bare, by_mimp)
        self.assertEqual(by_bare['id'], upload_id)
        self.assertEqual(by_bare['server_motion_id'], mid)
        self.assertEqual(by_bare['submission'], 'acknowledged')
        self.assertTrue(by_bare['artifact']['sha256'])
        self.assertTrue(by_bare['quality_report_fetched'])
        listed = mcp.invoke('workflow_recovery', {}, ImportClient())['records']
        self.assertEqual(len(listed), 1)
        self.assertEqual(listed[0]['id'], upload_id)

    def test_legacy_split_source_files_merge_without_duplicates_across_pages(self):
        import hashlib
        upload_id = 'd' * 32
        mid = 'mimp' + upload_id
        c = Client()
        j = Journal(c).ensure_account()
        j.update('generate', 'other-job-01', server_status='done')
        bare_file = j.root / (hashlib.sha256(('source\0' + upload_id).encode()).hexdigest() + '.json')
        mimp_file = j.root / (hashlib.sha256(('source\0' + mid).encode()).hexdigest() + '.json')
        bare_file.write_text(json.dumps({'kind': 'source', 'id': upload_id, 'submission': 'acknowledged', 'updated_at': 10}))
        mimp_file.write_text(json.dumps({'kind': 'source', 'id': mid, 'artifact': {'path': '/tmp/a.npz', 'sha256': '1'*64}, 'updated_at': 20}))
        merged = j.read('source', upload_id)
        self.assertEqual(merged['submission'], 'acknowledged')
        self.assertEqual(merged['artifact']['sha256'], '1'*64)
        all_records = []
        after = ''
        while True:
            page = j.recover(limit=1, after=after)
            all_records.extend(page['records'])
            after = page['next_after']
            if after is None:
                break
        source_records = [r for r in all_records if r['kind'] == 'source']
        self.assertEqual(len(source_records), 1)
        self.assertEqual(source_records[0]['id'], upload_id)
        self.assertEqual(source_records[0]['submission'], 'acknowledged')
        self.assertEqual(source_records[0]['artifact']['sha256'], '1'*64)

if __name__=='__main__':unittest.main()
