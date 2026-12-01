import base64
import io
import json
from pathlib import Path
import tempfile
import unittest
import zipfile
from custom_robots import CustomRobots, unpack, prepare_xml

MODEL = b'''<mujoco model="Import test"><compiler angle="radian"/><worldbody><body name="base" pos="0 0 0.7"><freejoint/><geom name="torso" type="box" size=".15 .1 .3"/><body name="arm" pos="0 .2 .2"><joint name="shoulder" type="hinge" axis="1 0 0" range="-1 1"/><geom type="capsule" size=".04 .2"/></body></body></worldbody></mujoco>'''
URDF = b'''<robot name="test"><link name="base"><visual><geometry><box size=".2 .2 .4"/></geometry></visual></link></robot>'''
def archive(files):
    stream=io.BytesIO()
    with zipfile.ZipFile(stream,'w') as z:
        for name,raw in files.items():z.writestr(name,raw)
    return stream.getvalue()

def request(raw=MODEL,name='robot.xml',**extra):
    return dict(name=name,data=base64.b64encode(raw).decode(),**extra)

class Imports(unittest.TestCase):
    def test_import_retry_returns_committed_robot_without_recompiling(self):
        from subprocess import CompletedProcess
        from unittest.mock import patch

        def compile_fixture(args, **kwargs):
            Path(args[-1]).write_text(json.dumps({'summary': {'format': 'URDF', 'dof': 0, 'joints': []}}))
            return CompletedProcess(args, 0)

        with tempfile.TemporaryDirectory() as tmp, patch('custom_robots.subprocess.run', side_effect=compile_fixture) as compile_model:
            alice = CustomRobots(tmp, {'username': 'alice'})
            bob = CustomRobots(tmp, {'username': 'bob'})
            body = request(URDF, 'fixture.urdf', request_id='1' * 32)
            first = alice.import_model(body)['robot']
            for index in range(19):
                (alice.folder / ('robot_' + f'{index:032x}')).mkdir()

            self.assertEqual(alice.import_model(body)['robot'], first)
            self.assertEqual(compile_model.call_count, 1)
            self.assertEqual(len(alice.list()['items']), 1)
            with self.assertRaisesRegex(ValueError, '已用于其他模型或参数'):
                alice.import_model({**body, 'label': 'New label'})
            with self.assertRaisesRegex(ValueError, '最多导入 20'):
                alice.import_model({**body, 'request_id': '2' * 32})
            self.assertNotEqual(bob.import_model(body)['robot']['id'], first['id'])
            self.assertEqual(compile_model.call_count, 2)

    def test_mjcf_compile_and_owner_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            a=CustomRobots(tmp,{'username':'alice'});b=CustomRobots(tmp,{'username':'bob'})
            record=a.import_model(request())['robot'];self.assertFalse(record['retarget_ready']);self.assertEqual(record['dof'],1)
            preview=a.preview(record['id']);self.assertEqual(len(preview['manifest']['geoms']),2)
            self.assertEqual(preview['manifest']['geoms'][1]['primitive'],'capsule')
            self.assertEqual(preview['clip']['poses'][0][0][:3],[0,0,.7])
            self.assertEqual((a.path(record['id'])/'package/model.xml').read_bytes(),MODEL)
            self.assertEqual((a.path(record['id'])/'original.bin').read_bytes(),MODEL)
            self.assertEqual(len(a.list()['items']),1);self.assertEqual(b.list()['items'],[])
            with self.assertRaises(ValueError):b.preview(record['id'])
    def test_multiple_entries_and_urdf(self):
        with tempfile.TemporaryDirectory() as tmp:
            a=CustomRobots(tmp,{'username':'a'});raw=archive({'a.xml':MODEL,'b.xml':MODEL})
            self.assertEqual(a.import_model(request(raw,'robot.zip'))['choose_entry'],['a.xml','b.xml'])
            self.assertEqual(a.list()['items'],[])
            record=a.import_model(request(raw,'robot.zip',entry='b.xml'))['robot'];self.assertEqual(record['entry'],'b.xml')
            self.assertEqual(a.import_model(request(URDF,'test.urdf'))['robot']['format'],'URDF')
    def test_reject_archive_escape_duplicates_entities_and_plugins(self):
        cases=[archive({'../evil.xml':MODEL}),archive({'/evil.xml':MODEL}),archive({'a.xml':MODEL,'A.xml':MODEL}),archive({'a.xml':b'<!DOCTYPE robot [<!ENTITY x "bad">]><robot name="x"/>'})]
        for raw in cases:
            with tempfile.TemporaryDirectory() as tmp, self.assertRaises(ValueError):unpack(raw,'robot.zip',Path(tmp))
        for xml in [b'<mujoco><extension><plugin plugin="bad"/></extension></mujoco>',b'<mujoco><include file="/etc/passwd"/></mujoco>',b'<mujoco><include file="../../secret.xml"/></mujoco>']:
            with tempfile.TemporaryDirectory() as tmp:
                p=Path(tmp);(p/'model.xml').write_bytes(xml)
                with self.assertRaises(ValueError):prepare_xml(p,'model.xml')
    def test_include_relative_mesh_and_missing_resource(self):
        mesh=b'v 0 0 0\nv .1 0 0\nv 0 .1 0\nv 0 0 .1\nf 1 3 2\nf 1 2 4\nf 1 4 3\nf 2 3 4\n'
        xml=b'<mujoco><compiler meshdir="meshes"/><asset><mesh name="tetra" file="part.obj"/></asset><include file="body.xml"/></mujoco>'
        body=b'<mujocoinclude><worldbody><body name="base"><geom type="mesh" mesh="tetra"/></body></worldbody></mujocoinclude>'
        with tempfile.TemporaryDirectory() as tmp:
            a=CustomRobots(tmp,{'username':'a'})
            raw=archive({'robot/model.xml':xml,'robot/body.xml':body,'robot/meshes/part.obj':mesh})
            record=a.import_model(request(raw,'test.zip'))['robot'];self.assertEqual(record['geometries'],1)
            self.assertTrue(a.preview(record['id'])['binary'])
            bad=archive({'model.xml':xml,'body.xml':body})
            with self.assertRaisesRegex(ValueError,'缺少资源'):a.import_model(request(bad,'bad.zip'))

    def test_concurrent_imports_cannot_exceed_owner_limit(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Event
        from unittest.mock import patch
        import subprocess
        started, release = Event(), Event()
        real_run = subprocess.run
        def compile_after_release(*args, **kwargs):
            started.set()
            if not release.wait(10): raise AssertionError('Import was not released')
            return real_run(*args, **kwargs)
        with tempfile.TemporaryDirectory() as tmp:
            a = CustomRobots(tmp, {'username': 'alice'})
            a.folder.mkdir(parents=True)
            for i in range(19): (a.folder / ('robot_' + f'{i:032x}')).mkdir()
            with patch('custom_robots.subprocess.run', side_effect=compile_after_release), ThreadPoolExecutor(max_workers=1) as pool:
                pending = pool.submit(a.import_model, request())
                try:
                    self.assertTrue(started.wait(10))
                    with self.assertRaisesRegex(ValueError, '正在导入'):
                        CustomRobots(tmp, {'username': 'alice'}).import_model(request())
                finally:
                    release.set()
                self.assertIn('robot', pending.result(timeout=50))
            with self.assertRaisesRegex(ValueError, '最多导入 20'):
                a.import_model(request())
            self.assertEqual(len(list(a.folder.glob('robot_*'))), 20)

    def test_import_lock_excludes_other_process_and_is_owner_scoped(self):
        import subprocess
        import sys
        with tempfile.TemporaryDirectory() as tmp:
            a = CustomRobots(tmp, {'username': 'alice'})
            a.folder.mkdir(parents=True)
            code = "import fcntl,sys; f=open(sys.argv[1],'a'); fcntl.flock(f,fcntl.LOCK_EX); print('locked',flush=True); sys.stdin.read()"
            process = subprocess.Popen([sys.executable, '-c', code, str(a.folder / '.import.lock')], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
            try:
                self.assertEqual(process.stdout.readline().strip(), 'locked')
                with self.assertRaisesRegex(ValueError, '正在导入'): a.import_model(request())
                self.assertIn('robot', CustomRobots(tmp, {'username': 'bob'}).import_model(request()))
            finally:
                process.communicate(input='', timeout=10)
            self.assertIn('robot', a.import_model(request()))
            self.assertEqual((a.folder / '.import.lock').stat().st_mode & 0o777, 0o600)

    def test_import_lock_rejects_symlink_and_hardlink(self):
        import os
        with tempfile.TemporaryDirectory() as tmp:
            a = CustomRobots(tmp, {'username': 'alice'})
            a.folder.mkdir(parents=True)
            target = Path(tmp) / 'unrelated'; target.write_text('preserve')
            lock = a.folder / '.import.lock'
            lock.symlink_to(target)
            with self.assertRaisesRegex(ValueError, '导入锁'): a.import_model(request())
            lock.unlink(); os.link(target, lock)
            with self.assertRaisesRegex(ValueError, '导入锁'): a.import_model(request())
            self.assertEqual(target.read_text(), 'preserve')

    def test_http_route_policy_and_owner_field_rejected(self):
        from review_access import allowed, Forbidden
        from review_harness import handle
        from types import SimpleNamespace
        from urllib.parse import urlsplit
        with tempfile.TemporaryDirectory() as tmp:
            class Handler:
                server=SimpleNamespace(store=SimpleNamespace(root=Path(tmp)), harness_service=object())
                value=request()
                def body(self,limit):return self.value
                def send(self,status,value):return status,value
            h=Handler();user={'username':'a','role':'user'};route='/api/harness/robots'
            self.assertTrue(allowed(user,route,True))
            self.assertFalse(allowed({'role':'viewer'},route,True))
            status,result=handle(h,urlsplit(route),True,user);self.assertEqual(status,201)
            preview=route+'/'+result['robot']['id']+'/preview'
            self.assertTrue(allowed(user,preview,False));self.assertFalse(allowed(user,preview,True))
            with self.assertRaises(ValueError):handle(h,urlsplit(preview),False,{'username':'b','role':'admin'})
            with self.assertRaises(Forbidden):handle(h,urlsplit(route),False,None)
            h.value=request(owner='b')
            with self.assertRaises(ValueError):handle(h,urlsplit(route),True,user)

    def test_reject_texture_cube_face_escape_and_unknown_file_attrs(self):
        for attr in ('file', 'filename', 'fileright', 'fileleft', 'fileup', 'filedown', 'filefront', 'fileback'):
            xml = f'<mujoco><asset><texture name="sky" type="cube" {attr}="/etc/passwd"/></asset><worldbody/></mujoco>'.encode()
            with tempfile.TemporaryDirectory() as tmp:
                p = Path(tmp); (p / 'model.xml').write_bytes(xml)
                with self.assertRaises(ValueError):
                    prepare_xml(p, 'model.xml')
            rel = f'<mujoco><asset><texture name="sky" type="cube" {attr}="../../secret.png"/></asset><worldbody/></mujoco>'.encode()
            with tempfile.TemporaryDirectory() as tmp:
                p = Path(tmp); (p / 'model.xml').write_bytes(rel)
                with self.assertRaises(ValueError):
                    prepare_xml(p, 'model.xml')
        # Valid in-package cube-face textures succeed.
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / 'tex').mkdir()
            for face in ('px', 'nx', 'py', 'ny', 'pz', 'nz'):
                (p / 'tex' / f'{face}.png').write_bytes(b'png')
            xml = (b'<mujoco><compiler texturedir="tex"/><asset>'
                   b'<texture name="sky" type="cube" fileright="px.png" fileleft="nx.png" '
                   b'fileup="py.png" filedown="ny.png" filefront="pz.png" fileback="nz.png"/>'
                   b'</asset><worldbody/></mujoco>')
            (p / 'model.xml').write_bytes(xml)
            self.assertIsNone(prepare_xml(p, 'model.xml'))
        # Unknown file* attribute is rejected.
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / 'model.xml').write_bytes(b'<mujoco><asset><texture name="t" filecustom="/etc/passwd"/></asset><worldbody/></mujoco>')
            with self.assertRaises(ValueError):
                prepare_xml(p, 'model.xml')

    def test_reject_spoofed_zip_header_size_bomb_and_file_dir_collision(self):
        import struct
        from unittest.mock import patch

        def spoof_zip_sizes(payload_bytes, fake_size):
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
                zf.writestr('model.xml', payload_bytes)
            raw = bytearray(buf.getvalue())
            real_size = len(payload_bytes)
            self.assertEqual(struct.unpack_from('<I', raw, 22)[0], real_size)
            struct.pack_into('<I', raw, 22, fake_size)
            cd_offset = raw.index(b'PK\x01\x02')
            self.assertEqual(struct.unpack_from('<I', raw, cd_offset + 24)[0], real_size)
            struct.pack_into('<I', raw, cd_offset + 24, fake_size)
            return bytes(raw)

        payload = b'<mujoco><worldbody>' + (b' ' * 4096) + b'</worldbody></mujoco>'
        spoofed = spoof_zip_sizes(payload, fake_size=16)
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                unpack(spoofed, 'bomb.zip', Path(tmp))

        # Direct streaming enforcement when an entry decompresses more bytes than declared or MAX_EXPANDED.
        valid_zip = archive({'model.xml': payload})
        with tempfile.TemporaryDirectory() as tmp, patch('custom_robots.MAX_EXPANDED', 1024), \
             patch.object(zipfile.ZipFile, 'infolist', lambda s: [setattr(i, 'file_size', 16) or i for i in s.filelist]), \
             patch.object(zipfile.ZipFile, 'open', lambda s, i, m='r': io.BytesIO(payload)):
            with self.assertRaisesRegex(ValueError, '解压后'):
                unpack(valid_zip, 'stream-bomb.zip', Path(tmp))
            self.assertLessEqual((Path(tmp) / 'model.xml').stat().st_size, 1024)
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(zipfile.ZipFile, 'infolist', lambda s: [setattr(i, 'file_size', 16) or i for i in s.filelist]), \
             patch.object(zipfile.ZipFile, 'open', lambda s, i, m='r': io.BytesIO(payload)):
            with self.assertRaisesRegex(ValueError, 'ZIP 文件损坏'):
                unpack(valid_zip, 'size-mismatch.zip', Path(tmp))

        # Unsupported compression methods (which lack max_length streaming bounds) are rejected.
        lzma_buf = io.BytesIO()
        with zipfile.ZipFile(lzma_buf, 'w', compression=zipfile.ZIP_LZMA) as zf:
            zf.writestr('model.xml', MODEL)
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, '压缩方式'):
                unpack(lzma_buf.getvalue(), 'lzma.zip', Path(tmp))

        # Conflicting file vs directory paths raise ValueError cleanly (never FileExistsError/IsADirectoryError).
        for files in ({'a.xml': MODEL, 'a.xml/b.xml': MODEL}, {'a.xml/b.xml': MODEL, 'a.xml': MODEL}):
            with tempfile.TemporaryDirectory() as tmp:
                with self.assertRaises(ValueError):
                    unpack(archive(files), 'collision.zip', Path(tmp))

    def test_urdf_mujoco_compiler_meshdir_resolution_and_security(self):
        mesh = b'v 0 0 0\nv .1 0 0\nv 0 .1 0\nv 0 0 .1\nf 1 3 2\nf 1 2 4\nf 1 4 3\nf 2 3 4\n'
        urdf_same = (
            b'<robot name="meshdir_test">'
            b'<mujoco><compiler meshdir="meshes"/></mujoco>'
            b'<link name="base"><visual><geometry><mesh filename="part.obj"/></geometry></visual></link>'
            b'</robot>'
        )
        urdf_parent = (
            b'<robot name="meshdir_parent">'
            b'<mujoco><compiler meshdir="../meshes"/></mujoco>'
            b'<link name="base"><visual><geometry><mesh filename="part.obj"/></geometry></visual></link>'
            b'</robot>'
        )
        with tempfile.TemporaryDirectory() as tmp:
            a = CustomRobots(tmp, {'username': 'alice'})
            r1 = a.import_model(request(archive({'robot.urdf': urdf_same, 'meshes/part.obj': mesh}), 'u1.zip'))['robot']
            self.assertEqual(r1['format'], 'URDF')
            self.assertEqual(r1['geometries'], 1)
            r2 = a.import_model(request(archive({'urdf/robot.urdf': urdf_parent, 'meshes/part.obj': mesh}), 'u2.zip'))['robot']
            self.assertEqual(r2['format'], 'URDF')
            self.assertEqual(r2['geometries'], 1)
        # Reject absolute meshdir, escaping meshdir, escaping mesh filename, and symlinked meshdir/asset.
        for bad_xml in (
            b'<robot name="bad1"><mujoco><compiler meshdir="/etc"/></mujoco><link name="base"/></robot>',
            b'<robot name="bad2"><mujoco><compiler meshdir="../../outside"/></mujoco><link name="base"/></robot>',
            b'<robot name="bad3"><mujoco><compiler meshdir="meshes"/></mujoco><link name="base"><visual><geometry><mesh filename="../../outside.obj"/></geometry></visual></link></robot>',
        ):
            with tempfile.TemporaryDirectory() as tmp:
                p = Path(tmp)
                (p / 'meshes').mkdir()
                (p / 'robot.urdf').write_bytes(bad_xml)
                with self.assertRaises(ValueError):
                    prepare_xml(p, 'robot.urdf')
        with tempfile.TemporaryDirectory() as outer, tempfile.TemporaryDirectory() as tmp:
            outside = Path(outer) / 'part.obj'
            outside.write_bytes(mesh)
            pkg = Path(tmp)
            (pkg / 'robot.urdf').write_bytes(urdf_same)
            (pkg / 'meshes').symlink_to(Path(outer))
            with self.assertRaisesRegex(ValueError, '符号链接'):
                prepare_xml(pkg, 'robot.urdf')
            (pkg / 'meshes').unlink()
            (pkg / 'meshes').mkdir()
            (pkg / 'meshes' / 'part.obj').symlink_to(outside)
            with self.assertRaisesRegex(ValueError, '符号链接'):
                prepare_xml(pkg, 'robot.urdf')

    def test_import_uses_retarget_python_when_venv_present(self):
        from subprocess import CompletedProcess
        from unittest.mock import patch

        seen = []
        def fake_compile(args, **kwargs):
            seen.append(args[0])
            Path(args[-1]).write_text(json.dumps({'summary': {'format': 'URDF', 'dof': 0, 'joints': []}}))
            return CompletedProcess(args, 0)

        with tempfile.TemporaryDirectory() as tmp:
            fake_project = Path(tmp) / 'proj'
            venv_py = fake_project / '.retarget-venv/bin/python'
            venv_py.parent.mkdir(parents=True)
            venv_py.write_text('#!/bin/sh\n')
            with patch('retarget_cache.PROJECT', fake_project), \
                 patch('custom_robots.subprocess.run', side_effect=fake_compile):
                alice = CustomRobots(Path(tmp) / 'data', {'username': 'alice'})
                alice.import_model(request(URDF, 'fixture.urdf'))
        self.assertEqual(seen, [str(venv_py)])

if __name__=='__main__':unittest.main()
