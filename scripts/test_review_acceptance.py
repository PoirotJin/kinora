"""Regression tests for Acceptance SQLite initialization and POSIX lock safety."""
import fcntl
import os
from pathlib import Path
import sqlite3
import stat
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import review_acceptance
from review_acceptance import Acceptance


class AcceptanceLockTests(unittest.TestCase):
    def test_reinstantiation_preserves_in_process_posix_locks_and_private_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = Acceptance(root)
            self.assertEqual(stat.S_IMODE(first.path.stat().st_mode), 0o600)
            os.chmod(first.path, 0o644)
            # Hold a POSIX fcntl byte-range lock on acceptance.sqlite3 in this process.
            with first.path.open('r+b') as holder:
                fcntl.lockf(holder.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                # Stub _connect to isolate the file-creation guard: under the old
                # O_CREAT|O_RDWR + os.close(fd), closing the newly opened fd dropped
                # every POSIX fcntl lock held by this process on that inode.
                with patch.object(Acceptance, '_connect', return_value=sqlite3.connect(':memory:')):
                    with patch.object(review_acceptance.os, 'close', wraps=os.close) as close_spy:
                        Acceptance(root)
                    close_spy.assert_not_called()
                self.assertEqual(stat.S_IMODE(first.path.stat().st_mode), 0o600)
                probe = subprocess.run(
                    [sys.executable, '-c',
                     'import fcntl, sys; f = open(sys.argv[1], "r+b"); '
                     'fcntl.lockf(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)',
                     str(first.path)],
                    capture_output=True, text=True, timeout=5,
                )
                self.assertNotEqual(probe.returncode, 0, 'POSIX fcntl lock was dropped by Acceptance.__init__')


if __name__ == '__main__':
    unittest.main()
