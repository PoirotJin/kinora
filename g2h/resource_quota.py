"""Durable user resource reservations, independent of best-effort telemetry.

Reserve one bounded work quantum at claim time, not an entire large request.
Uncertain/crashed quanta remain charged conservatively; successful settlement is
idempotent. Storage is a cumulative produced-byte allowance (not disk occupancy).
"""
from contextlib import closing
import os
from pathlib import Path
import sqlite3
import time

DAY=86400
DEFAULTS={'motion_seconds':120000, 'gpu_seconds':21600,
          'retarget_seconds':0, 'storage_bytes':20*1024**3}


class QuotaExceeded(PermissionError):
    pass


def limits():
    result={}
    for name,value in DEFAULTS.items():
        raw=os.environ.get('MOTIONFARM_USER_'+name.upper())
        cap=value if raw is None else int(raw)
        result[name]=None if cap is None or cap<=0 else cap
    return result


def _init_resource_quota_schema(db):
    db.executescript('''CREATE TABLE IF NOT EXISTS reservations(
      id TEXT PRIMARY KEY,owner TEXT NOT NULL,kind TEXT NOT NULL,ts REAL NOT NULL,
      reserved REAL NOT NULL,charged REAL NOT NULL,state TEXT NOT NULL);
      CREATE INDEX IF NOT EXISTS resource_owner_kind_ts ON reservations(owner,kind,ts);
    ''')


def connect(root):
    from g2h.db import ensure_schema, open_db
    path=Path(root)/'review/resource_quota.sqlite3'
    ensure_schema(path, _init_resource_quota_schema, wal=True, timeout=5.0, key='resource_quota_v1')
    return open_db(path, mode='rw', timeout=5.0)


def usage(db,owner,kind,now):
    # Storage limits cumulative output, including retained/archived results.
    cutoff=0 if kind=='storage_bytes' else now-DAY
    return float(db.execute('SELECT coalesce(sum(charged),0) FROM reservations WHERE owner=? AND kind=? AND ts>?',
                            (owner,kind,cutoff)).fetchone()[0])


def _is_exempt(root,owner,role):
    if role=='admin':return True
    try:
        import json as _json
        p=Path(root)/'review/retarget/user-overrides.json'
        if p.is_file():
            return owner in set(_json.loads(p.read_text()).get('quota_exempt_users') or ())
    except Exception:
        pass
    return False


def reserve(root,key,owner,amounts,role='user'):
    """Atomic all-or-nothing admission; repeated IDs never double-reserve."""
    if not key or not owner or not amounts or not set(amounts)<=set(DEFAULTS):
        raise ValueError('Invalid resource reservation')
    if any(not isinstance(v,(int,float)) or not 0<=v<float('inf') for v in amounts.values()):
        raise ValueError('Invalid resource quantity')
    caps=limits();now=time.time()
    exempt=_is_exempt(root,owner,role)
    with closing(connect(root)) as db,db:
        db.execute('BEGIN IMMEDIATE')
        existing={r[0]:r for r in db.execute('SELECT kind,owner,reserved,state FROM reservations WHERE id IN ('+
                  ','.join('?' for _ in amounts)+')',[key+':'+kind for kind in amounts])}
        for kind,amount in amounts.items():
            old=existing.get(kind)
            if old:
                if old[3]!='reserved':raise ValueError('Reservation ID already settled')
                if old[1]!=owner or old[2]!=amount:raise ValueError('Reservation ID reused with different values')
                continue
            used=usage(db,owner,kind,now)
            cap=caps[kind]
            if not exempt and cap is not None and cap>0 and used+amount>cap:
                scope='累计生成存储' if kind=='storage_bytes' else '近 24 小时'
                raise QuotaExceeded('%s %s 配额不足（已占用 %.0f，需预留 %.0f，上限 %.0f）；保留队列，请稍后再试或联系管理员。'%
                                    (scope,kind,used,amount,cap))
        for kind,amount in amounts.items():
            db.execute('INSERT OR IGNORE INTO reservations VALUES(?,?,?,?,?,?,?)',
                       (key+':'+kind,owner,kind,now,amount,amount,'reserved'))
    return key


def settle(root,key,actual):
    if not set(actual)<=set(DEFAULTS) or any(not isinstance(v,(int,float)) or not 0<=v<float('inf') for v in actual.values()):
        raise ValueError('Invalid settlement')
    with closing(connect(root)) as db,db:
        db.execute('BEGIN IMMEDIATE')
        for kind,amount in actual.items():
            changed=db.execute("UPDATE reservations SET charged=?,state='settled' WHERE id=? AND state='reserved'",
                               (amount,key+':'+kind)).rowcount
            if not changed and not db.execute('SELECT 1 FROM reservations WHERE id=?',(key+':'+kind,)).fetchone():
                raise ValueError('Missing resource reservation')


def snapshot(root,owner,role='user'):
    caps=limits();now=time.time()
    exempt=_is_exempt(root,owner,role)
    with closing(connect(root)) as db:
        values={kind:dict(used=round(usage(db,owner,kind,now),2),
                          limit=None if exempt or cap is None or cap<=0 else cap,
                          window='lifetime_generated' if kind=='storage_bytes' else '24h')
                for kind,cap in caps.items()}
    return {'limited':not exempt and any(v['limit'] is not None for v in values.values()),'resources':values}
