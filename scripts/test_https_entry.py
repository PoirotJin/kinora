"""Bounded localhost regression: idle TLS clients cannot stall new requests."""
from pathlib import Path
import shutil
import socket
import ssl
import subprocess
import tempfile
import threading
import unittest
import urllib.request
from review_server import Server, Handler


class TLSEntryTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which('openssl'),'openssl needed for temporary localhost certificate')
    def test_unfinished_handshake_does_not_block_accept(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            (root/'index.html').write_text('entry-ok')
            cert=root/'cert.pem';key=root/'key.pem'
            subprocess.run(['openssl','req','-x509','-newkey','ec','-pkeyopt','ec_paramgen_curve:prime256v1',
                            '-nodes','-subj','/CN=localhost','-days','1','-keyout',str(key),'-out',str(cert)],
                           check=True,timeout=10,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            server=Server(('127.0.0.1',0),Handler);server.web=root
            context=ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER);context.load_cert_chain(cert,key)
            server.tls_context=context;server.secure=True
            thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
            idle=socket.create_connection(server.server_address,timeout=2)
            try:
                # This context bypass applies only to this temporary localhost test.
                with urllib.request.urlopen('https://127.0.0.1:%d/'%server.server_port,
                                            context=ssl._create_unverified_context(),timeout=2) as response:
                    self.assertEqual(response.read(),b'entry-ok')
            finally:
                idle.close();server.shutdown();server.server_close();thread.join(timeout=2)

    def test_control_tls_san_default_origins_and_tls_download_listener(self):
        import review_control
        self.assertEqual(review_control.tls_san('127.0.0.1'),'subjectAltName=IP:127.0.0.1,DNS:127.0.0.1,DNS:localhost')
        self.assertEqual(review_control.tls_san('localhost'),'subjectAltName=DNS:localhost,IP:127.0.0.1')
        self.assertEqual(review_control.tls_san('kinora.internal'),'subjectAltName=DNS:kinora.internal,DNS:localhost')
        origins=review_control.default_start_origins('127.0.0.1',8765,False).split(',')
        self.assertIn('http://127.0.0.1:8765',origins)
        self.assertIn('http://localhost:8765',origins)
        if shutil.which('openssl'):
            with tempfile.TemporaryDirectory() as folder:
                root=Path(folder)
                for host in ('localhost','kinora.internal','127.0.0.1'):
                    cert=root/(host+'.crt');key=root/(host+'.key')
                    subprocess.run(['openssl','req','-x509','-newkey','rsa:2048','-sha256','-days','1','-nodes',
                                    '-keyout',str(key),'-out',str(cert),'-subj','/CN='+host,
                                    '-addext',review_control.tls_san(host)],
                                   check=True,timeout=15,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
                server=Server(('127.0.0.1',0),Handler)
                server.store=server.web=server.auth=server.storage=server.retarget=None
                server.behind_proxy=False;server.secure=True
                ctx=ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
                ctx.load_cert_chain(root/'127.0.0.1.crt',root/'127.0.0.1.key')
                server.tls_context=ctx
                downloads=server.download_listener(0)
                try:
                    self.assertIs(downloads.tls_context,ctx)
                finally:
                    downloads.server_close();server.server_close()


if __name__=='__main__':unittest.main()
