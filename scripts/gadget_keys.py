"""Owner-bound, expiring API keys. Only token digests are stored."""
from contextlib import closing
import hashlib
import json
import math
import os
from pathlib import Path
import secrets
import sqlite3
import sys
import time
_PROJECT = Path(__file__).resolve().parents[1]
if __name__ == '__main__':
    for _entry in (str(_PROJECT / 'scripts'), str(_PROJECT)):
        if _entry not in sys.path:
            sys.path.insert(0, _entry)
from g2h.db import ensure_schema, open_db
from review_access import private_file,Forbidden

SCOPES={'generate','retarget','read'}
DEFAULT_RATE_LIMIT = 600


def gadget_rate_limit():
    raw = os.environ.get('MOTIONFARM_GADGET_RATE_LIMIT')
    if raw is None or not raw.strip():
        return DEFAULT_RATE_LIMIT
    value = int(raw)
    if not 10 <= value <= 6000:
        raise ValueError('MOTIONFARM_GADGET_RATE_LIMIT must be 10..6000')
    return value


class RateLimitExceeded(PermissionError):
    def __init__(self, message, *, retry_after, limit, reset_at, remaining=0):
        super().__init__(message)
        self.retry_after = max(1, int(retry_after))
        self.limit = int(limit)
        self.reset_at = int(reset_at)
        self.remaining = max(0, int(remaining))
        self.reason = message

def _init_keys_schema(db):
    db.executescript('''CREATE TABLE IF NOT EXISTS keys(
      id TEXT PRIMARY KEY,owner TEXT NOT NULL,name TEXT NOT NULL,digest TEXT UNIQUE NOT NULL,
      scopes TEXT NOT NULL,created REAL,expires REAL,revoked INTEGER DEFAULT 0,last_used REAL DEFAULT 0,account_salt TEXT NOT NULL);
      CREATE INDEX IF NOT EXISTS keys_owner ON keys(owner);
      CREATE TABLE IF NOT EXISTS rates(id TEXT PRIMARY KEY,minute INTEGER,count INTEGER);
      CREATE TABLE IF NOT EXISTS journal_server(singleton INTEGER PRIMARY KEY CHECK(singleton=1),subject TEXT NOT NULL);
      CREATE TABLE IF NOT EXISTS journal_accounts(owner TEXT PRIMARY KEY,created_event INTEGER NOT NULL,subject TEXT NOT NULL);''')


class Keys:
    def __init__(self,root):
        self.root=Path(root).resolve()
        self.path=self.root/'review/gadget/keys.sqlite3'
        ensure_schema(self.path, _init_keys_schema, wal=True, timeout=5.0, key='gadget_keys_v1')
    def db(self):
        return open_db(self.path, mode='rw', timeout=5.0, row_factory=sqlite3.Row)
    def ro_db(self):
        return open_db(self.path, mode='ro', timeout=2.0, row_factory=sqlite3.Row)
    def list(self,owner):
        with closing(sqlite3.connect((self.root/'review/accounts.sqlite3').as_uri()+'?mode=ro',uri=True,timeout=2)) as accounts:
            account=accounts.execute('SELECT salt,disabled,must_change FROM users WHERE username=?',(owner,)).fetchone()
        now=time.time()
        with closing(self.db()) as db:
            rows=[dict(r) for r in db.execute('SELECT id,name,scopes,created,expires,revoked,last_used,account_salt FROM keys WHERE owner=? ORDER BY created DESC LIMIT 100',(owner,))]
        for row in rows:
            salt=row.pop('account_salt')
            status=('revoked' if row['revoked'] else 'expired' if row['expires']<=now else
                    'account_unavailable' if not account or account[1] else 'password_changed' if salt!=account[0] else
                    'password_change_required' if account[2] else 'active')
            row.update(status=status,active=status=='active')
        return rows
    def create(self,owner,value):
        name=value.get('name','Local agent');scopes=value.get('scopes',['read','generate','retarget']);days=value.get('days',30)
        if not isinstance(name,str) or not 1<=len(name)<=80:raise ValueError('名称需要1–80个字符')
        if not isinstance(scopes,list) or not scopes or any(not isinstance(s,str) or s not in SCOPES for s in scopes):raise ValueError('无效权限范围')
        if type(days)!=int or not 1<=days<=90:raise ValueError('有效期需要1–90天')
        raw='mfg_'+secrets.token_urlsafe(32);key=secrets.token_hex(12);now=time.time()
        with closing(sqlite3.connect((self.root/'review/accounts.sqlite3').as_uri()+'?mode=ro',uri=True,timeout=2)) as accounts:
            account=accounts.execute('SELECT salt,disabled,must_change FROM users WHERE username=?',(owner,)).fetchone()
        if not account or account[1] or account[2]:raise Forbidden('账户不可用')
        with closing(self.db()) as db,db:
            db.execute('BEGIN IMMEDIATE')
            if db.execute('SELECT count(*) FROM keys WHERE owner=? AND revoked=0 AND expires>? AND account_salt=?',(owner,now,account[0])).fetchone()[0]>=10:raise ValueError('最多10个有效密钥')
            db.execute('DELETE FROM keys WHERE owner=? AND (revoked=1 OR expires<=?)',(owner,now))
            db.execute('INSERT INTO keys(id,owner,name,digest,scopes,created,expires,account_salt) VALUES(?,?,?,?,?,?,?,?)',
                (key,owner,name,hashlib.sha256(raw.encode()).hexdigest(),json.dumps(sorted(set(scopes))),now,now+days*86400,account[0]))
        return dict(id=key,key=raw,expires=now+days*86400,scopes=scopes)
    def revoke(self,owner,key):
        with closing(self.db()) as db,db:
            db.execute('UPDATE keys SET revoked=1 WHERE id=? AND owner=?',(key,owner))
        return {'ok':True}

    def identity(self,owner):
        """Stable non-secret subjects, only after the caller authenticates its key.

        Password/key changes do not change an account subject. A deleted and
        recreated username has a new account.create event and a new subject.
        """
        with closing(sqlite3.connect((self.root/'review/accounts.sqlite3').as_uri()+'?mode=ro',uri=True,timeout=2)) as accounts:
            row=accounts.execute('SELECT disabled,must_change FROM users WHERE username=?',(owner,)).fetchone()
            if not row or row[0] or row[1]:raise Forbidden('账户不可用')
            event=accounts.execute("SELECT COALESCE(MAX(id),0) FROM security_events WHERE action='account.create' AND target=?",(owner,)).fetchone()[0]
        with closing(self.db()) as db,db:
            db.execute('BEGIN IMMEDIATE')
            db.execute('INSERT OR IGNORE INTO journal_server VALUES(1,?)',(secrets.token_hex(16),))
            row=db.execute('SELECT created_event,subject FROM journal_accounts WHERE owner=?',(owner,)).fetchone()
            if not row or row['created_event']!=event:
                db.execute('INSERT OR REPLACE INTO journal_accounts VALUES(?,?,?)',(owner,event,secrets.token_hex(16)))
            subject=db.execute('SELECT subject FROM journal_accounts WHERE owner=?',(owner,)).fetchone()[0]
            server=db.execute('SELECT subject FROM journal_server WHERE singleton=1').fetchone()[0]
        return dict(schema_version='gadget-account-v1',server_id=server,account_id=subject,username=owner)

    def check_active(self, raw, scope):
        """Read-only revocation/disablement check without consuming rate quota or writing last_used.

        Returns 'active', 'revoked', or 'error' (transient DB/IO error; callers should not
        misreport transient backend faults as credential revocation).
        """
        if not isinstance(raw, str) or not raw.startswith('mfg_') or len(raw) > 100:
            return 'revoked'
        now = time.time()
        digest = hashlib.sha256(raw.encode()).hexdigest()
        try:
            with closing(self.ro_db()) as db:
                row = db.execute(
                    'SELECT owner,scopes,account_salt FROM keys WHERE digest=? AND revoked=0 AND expires>?',
                    (digest, now),
                ).fetchone()
            if row is None:
                return 'revoked'
            granted_scopes = frozenset(json.loads(row['scopes']))
            if scope is not None and scope not in granted_scopes:
                return 'revoked'
            accounts = self.root / 'review/accounts.sqlite3'
            with closing(open_db(accounts, mode='ro', timeout=2.0)) as db:
                user = db.execute(
                    'SELECT disabled,must_change,salt FROM users WHERE username=?',
                    (row['owner'],),
                ).fetchone()
            return 'active' if (user and not user[0] and not user[1] and user[2] == row['account_salt']) else 'revoked'
        except (OSError, sqlite3.Error):
            return 'error'

    def authenticate(self,raw,scope):
        if not isinstance(raw,str) or not raw.startswith('mfg_') or len(raw)>100:raise Forbidden('无效Gadget API Key')
        now=time.time()
        with closing(self.db()) as db:
            row=db.execute('SELECT * FROM keys WHERE digest=? AND revoked=0 AND expires>?',(hashlib.sha256(raw.encode()).hexdigest(),now)).fetchone()
        if row is None:raise Forbidden('密钥无效、已过期或权限不足')
        granted_scopes = frozenset(json.loads(row['scopes']))
        if scope is not None and scope not in granted_scopes:raise Forbidden('密钥无效、已过期或权限不足')
        accounts=self.root/'review/accounts.sqlite3'
        with closing(sqlite3.connect(accounts.as_uri()+'?mode=ro',uri=True,timeout=2)) as db:
            user=db.execute('SELECT role,disabled,must_change,salt FROM users WHERE username=?',(row['owner'],)).fetchone()
        if not user or user[1] or user[2] or user[3]!=row['account_salt']:raise Forbidden('账户不可用、密码已变更或需要先修改临时密码')
        limit=gadget_rate_limit()
        with closing(self.db()) as db,db:
            db.execute('BEGIN IMMEDIATE');minute=int(now//60)
            prior=db.execute('SELECT minute,count FROM rates WHERE id=?',(row['id'],)).fetchone()
            count=prior['count']+1 if prior and prior['minute']==minute else 1
            if count>limit:
                reset_at=(minute+1)*60
                retry_after=max(1,int(math.ceil(reset_at-now)))
                raise RateLimitExceeded(
                    f'Gadget每分钟最多{limit}次请求，请在 {retry_after} 秒后重试',
                    retry_after=retry_after,
                    limit=limit,
                    reset_at=reset_at,
                    remaining=0,
                )
            db.execute('INSERT OR REPLACE INTO rates VALUES(?,?,?)',(row['id'],minute,count))
            db.execute('UPDATE keys SET last_used=? WHERE id=?',(now,row['id']))
        # Even an administrator's API key is restricted to owner-scoped workflows.
        return dict(username=row['owner'],role='user',must_change=False,gadget_scopes=granted_scopes)


def _write_key_file(path, secret):
    import os, tempfile
    target = Path(path).expanduser()
    if target.is_symlink():
        raise ValueError('密钥输出路径不能为符号链接')
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix='.gadget-key-', dir=target.parent)
    try:
        os.chmod(fd, 0o600)
        with os.fdopen(fd, 'w', encoding='utf-8') as handle:
            handle.write(secret + '\n')
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, target)
        os.chmod(target, 0o600)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def main(argv=None):
    import argparse, sys
    project = Path(__file__).resolve().parents[1]
    for entry in (str(project / 'scripts'), str(project)):
        if entry not in sys.path:
            sys.path.insert(0, entry)
    parser = argparse.ArgumentParser(description='Manage owner-bound Gadget API keys.')
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--owner', required=True)
    commands = parser.add_subparsers(dest='command', required=True)
    create = commands.add_parser('create')
    create.add_argument('--name', default='Local agent')
    create.add_argument('--days', type=int, default=30)
    create.add_argument('--scope', action='append', choices=sorted(SCOPES), dest='scopes')
    create.add_argument('--key-file', type=Path)
    commands.add_parser('list')
    revoke = commands.add_parser('revoke')
    revoke.add_argument('--id', required=True)
    args = parser.parse_args(argv)
    keys = Keys(args.root)
    if args.command == 'create':
        scopes = args.scopes if args.scopes else ['read']
        result = keys.create(args.owner, {'name': args.name, 'days': args.days, 'scopes': scopes})
        if args.key_file is not None:
            _write_key_file(args.key_file, result['key'])
            output = {k: v for k, v in result.items() if k != 'key'}
            output['key_file'] = str(args.key_file)
            print(json.dumps(output, ensure_ascii=False, indent=2))
        else:
            print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.command == 'list':
        print(json.dumps({'keys': keys.list(args.owner)}, ensure_ascii=False, indent=2))
    else:
        print(json.dumps(keys.revoke(args.owner, args.id), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
