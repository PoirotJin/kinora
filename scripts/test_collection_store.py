"""Storage guarantees with small byte limits, without model imports."""
import pickle
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from g2h.collection_store import CollectionStore, iter_committed, iter_records


class StoreTests(unittest.TestCase):
    def test_rotation_roundtrip_dedup_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            records = [{"id": str(i), "text": "站立", "motion": bytes(150)} for i in range(8)]
            size = len(pickle.dumps(records[0], protocol=5))
            with CollectionStore(tmp, max_bytes=size*2) as store:
                for rec in records:
                    self.assertTrue(store.append(rec))
                self.assertFalse(store.append(records[0]))
            files = sorted(Path(tmp).glob("motions_*.pkl"))
            self.assertEqual(len(files), 4)
            self.assertTrue(all(p.stat().st_size <= size*2 for p in files))
            self.assertEqual([r for p in files for r in iter_records(p)], records)
            self.assertEqual(list(iter_committed(tmp)), records)
            with CollectionStore(tmp, max_bytes=size*2) as store:
                self.assertFalse(store.append(records[-1]))
                self.assertTrue(store.append({"id": "8", "motion": b"new"}))
            self.assertEqual(len(list(iter_committed(tmp))), 9)

    def test_recovers_uncommitted_tail(self):
        with tempfile.TemporaryDirectory() as tmp:
            with CollectionStore(tmp) as store:
                store.append({"id": "a", "motion": b"ok"})
            path = Path(tmp) / "motions_000000.pkl"
            size = path.stat().st_size
            with path.open("ab") as f:
                f.write(b"broken uncommitted pickle")
            with CollectionStore(tmp) as store:
                self.assertEqual(path.stat().st_size, size)
                store.append({"id": "b", "motion": b"ok2"})
            self.assertEqual([r["id"] for r in iter_records(path)], ["a", "b"])

    def test_rejects_corrupt_committed_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            with CollectionStore(tmp) as store:
                store.append({"id": "a"})
            (Path(tmp) / "motions_000000.pkl").write_bytes(b"")
            with self.assertRaises(RuntimeError):
                CollectionStore(tmp)

    def test_oversized_record_and_writer_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            with CollectionStore(tmp, max_bytes=100) as store:
                with self.assertRaises(ValueError):
                    store.append({"id": "a", "payload": bytes(500)})
                with self.assertRaises(RuntimeError):
                    CollectionStore(tmp)
                self.assertEqual(list(iter_committed(tmp)), [])

    def test_interrupted_shard_creation(self):
        with tempfile.TemporaryDirectory() as tmp:
            with CollectionStore(tmp) as store:
                with store.db:
                    store.db.execute("INSERT INTO shards VALUES (0, 0)")
            with CollectionStore(tmp) as store:
                store.append({"id": "a"})
            self.assertEqual(len(list(iter_committed(tmp))), 1)

    def test_checksums_detect_mutation(self):
        with tempfile.TemporaryDirectory() as tmp:
            with CollectionStore(tmp) as store:
                store.append({"id": "a", "text": "hello"})
            p = Path(tmp) / "motions_000000.pkl"
            data = p.read_bytes().replace(b"hello", b"world")
            p.write_bytes(data)
            with self.assertRaises(ValueError):
                list(iter_committed(tmp))

    def test_partial_write_oserror_truncates_shard_for_subsequent_appends(self):
        import errno
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp:
            with CollectionStore(tmp) as store:
                self.assertTrue(store.append({"id": "a", "text": "first"}))
                shard = Path(tmp) / "motions_000000.pkl"
                committed_size = shard.stat().st_size
                real_open = Path.open
                class FailingStream:
                    def __init__(self, inner):
                        self._inner = inner
                    def __enter__(self):
                        return self
                    def __exit__(self, *args):
                        return self._inner.__exit__(*args)
                    def write(self, data):
                        self._inner.write(data[:5])
                        self._inner.flush()
                        raise OSError(errno.ENOSPC, "No space left on device")
                def fail_once(path, mode="r", *args, **kwargs):
                    if path == shard and mode == "ab":
                        return FailingStream(real_open(path, mode, *args, **kwargs))
                    return real_open(path, mode, *args, **kwargs)
                with patch.object(Path, "open", autospec=True, side_effect=fail_once):
                    with self.assertRaises(OSError):
                        store.append({"id": "b", "text": "second"})
                self.assertEqual(shard.stat().st_size, committed_size)
                self.assertTrue(store.append({"id": "c", "text": "third"}))
            self.assertEqual([r["id"] for r in iter_committed(tmp)], ["a", "c"])
            with CollectionStore(tmp) as reopened:
                self.assertTrue(reopened.append({"id": "d", "text": "fourth"}))
            self.assertEqual([r["id"] for r in iter_committed(tmp)], ["a", "c", "d"])


if __name__ == "__main__":
    unittest.main()
