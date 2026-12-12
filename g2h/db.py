"""Unified SQLite connection factory and per-inode schema initialization cache.

Keeps connection PRAGMAs (WAL, busy_timeout, foreign_keys, synchronous) consistent
across Kinora backend databases and keeps DDL/migrations out of hot request paths.
"""
from contextlib import closing
import fcntl
import os
from pathlib import Path
import sqlite3
import stat
import threading

_CACHE_LOCK = threading.Lock()
_SCHEMA_CACHE = set()
_PATH_LOCKS = {}


def _path_lock(path_str):
    with _CACHE_LOCK:
        lock = _PATH_LOCKS.get(path_str)
        if lock is None:
            lock = threading.Lock()
            _PATH_LOCKS[path_str] = lock
        return lock


def reset_schema_cache():
    """Clear the in-process schema initialization cache (primarily for tests)."""
    with _CACHE_LOCK:
        _SCHEMA_CACHE.clear()


def _reject_symlink(path):
    """Fail closed if the target path itself is a symlink (checked before resolve())."""
    p = Path(path)
    try:
        info = p.lstat()
    except FileNotFoundError:
        return None
    if stat.S_ISLNK(info.st_mode):
        raise PermissionError('SQLite database path must not be a symbolic link')
    if not stat.S_ISREG(info.st_mode):
        raise PermissionError('SQLite database path must be a regular file')
    return info


def private_sqlite_file(path):
    """Create a 0o600 SQLite file safely without disturbing existing POSIX locks."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    _reject_symlink(path)
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
    except FileExistsError:
        info = _reject_symlink(path)
        if info is not None and (info.st_mode & 0o777) != 0o600:
            os.chmod(path, 0o600)
    else:
        try:
            os.fchmod(fd, 0o600)
        finally:
            os.close(fd)
    return path


def open_db(
    path,
    *,
    mode='rw',
    timeout=5.0,
    row_factory=None,
    foreign_keys=False,
    synchronous=None,
    private=True,
):
    """Open a SQLite connection with consistent busy_timeout and safety PRAGMAs."""
    path = Path(path)
    busy_ms = max(100, int(float(timeout) * 1000))
    if mode == 'ro':
        _reject_symlink(path)
        resolved = path.resolve()
        db = sqlite3.connect(resolved.as_uri() + '?mode=ro', uri=True, timeout=timeout)
    elif mode == 'rw':
        if private:
            private_sqlite_file(path)
        else:
            _reject_symlink(path)
            path.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(path, timeout=timeout)
    else:
        raise ValueError(f'Unsupported SQLite open mode: {mode}')
    try:
        if row_factory is not None:
            db.row_factory = row_factory
        db.execute(f'PRAGMA busy_timeout={busy_ms}')
        if foreign_keys:
            db.execute('PRAGMA foreign_keys=ON')
        if mode == 'rw' and synchronous:
            sync = str(synchronous).upper()
            if sync not in ('OFF', 'NORMAL', 'FULL', 'EXTRA'):
                raise ValueError(f'Invalid SQLite synchronous mode: {synchronous}')
            db.execute(f'PRAGMA synchronous={sync}')
    except BaseException:
        db.close()
        raise
    return db


def _cache_token(path, key):
    try:
        st = os.lstat(path)
    except OSError:
        return None
    if not stat.S_ISREG(st.st_mode) or st.st_size == 0:
        return None
    return (str(path), st.st_dev, st.st_ino, key)


def _user_version_ok(path, expected):
    if expected is None:
        return True
    try:
        with closing(open_db(path, mode='ro', timeout=1.0, private=False)) as db:
            row = db.execute('PRAGMA user_version').fetchone()
        return bool(row and row[0] >= expected)
    except (OSError, sqlite3.Error):
        return False


def ensure_schema(
    path,
    init_fn,
    *,
    lock_path=None,
    wal=True,
    timeout=5.0,
    foreign_keys=False,
    row_factory=None,
    key='',
    private=True,
    expected_user_version=None,
):
    """Run init_fn(db) once per process per (resolved path, inode, key).

    Rejects symlinks on the raw target path before resolution. When wal=True and
    private=True, serializes first-time WAL/schema setup across processes via flock.
    """
    raw_path = Path(path)
    _reject_symlink(raw_path)
    resolved = raw_path.resolve()
    token = _cache_token(resolved, key)
    if token is not None:
        with _CACHE_LOCK:
            cached = token in _SCHEMA_CACHE
        if cached and _user_version_ok(resolved, expected_user_version):
            return False

    plock = _path_lock(str(resolved))
    with plock:
        _reject_symlink(raw_path)
        token = _cache_token(resolved, key)
        if token is not None:
            with _CACHE_LOCK:
                cached = token in _SCHEMA_CACHE
            if cached and _user_version_ok(resolved, expected_user_version):
                return False
            if cached:
                with _CACHE_LOCK:
                    _SCHEMA_CACHE.discard(token)

        if private:
            private_sqlite_file(raw_path)
        else:
            raw_path.parent.mkdir(parents=True, exist_ok=True)

        effective_lock = lock_path
        if effective_lock is None and wal and private:
            effective_lock = resolved.with_name(resolved.name + '.init.lock')

        wal_confirmed = True

        def _run_init():
            nonlocal wal_confirmed
            with closing(
                open_db(
                    raw_path,
                    mode='rw',
                    timeout=timeout,
                    row_factory=row_factory,
                    foreign_keys=foreign_keys,
                    private=private,
                )
            ) as db:
                if wal:
                    current = db.execute('PRAGMA journal_mode').fetchone()
                    if not current or str(current[0]).lower() != 'wal':
                        switched = db.execute('PRAGMA journal_mode=WAL').fetchone()
                        wal_confirmed = bool(switched and str(switched[0]).lower() == 'wal')
                init_fn(db)

        if effective_lock is not None:
            gate_path = private_sqlite_file(effective_lock) if private else Path(effective_lock)
            if not private:
                gate_path.parent.mkdir(parents=True, exist_ok=True)
                gate_path.touch(exist_ok=True)
            with gate_path.open('rb') as gate:
                fcntl.flock(gate, fcntl.LOCK_EX)
                try:
                    _run_init()
                finally:
                    fcntl.flock(gate, fcntl.LOCK_UN)
        else:
            _run_init()

        new_token = _cache_token(resolved, key)
        if wal_confirmed and new_token is not None:
            with _CACHE_LOCK:
                _SCHEMA_CACHE.add(new_token)
        return True
