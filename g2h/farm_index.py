"""Small relational indexes. Motion arrays remain in the original PKL shards."""
import hashlib
import json
from pathlib import Path
import pickle
import sqlite3
from g2h.cold_storage import archive_path, read_payload


def initialize(db):
    db.executescript("""
        CREATE INDEX IF NOT EXISTS prompts_topic ON prompts(topic);
        CREATE TABLE IF NOT EXISTS topic_counts(topic TEXT PRIMARY KEY, total INTEGER NOT NULL);
        CREATE TABLE IF NOT EXISTS family_counts(
          topic TEXT, family TEXT, total INTEGER NOT NULL, example_id TEXT NOT NULL,
          PRIMARY KEY(topic,family));
        CREATE INDEX IF NOT EXISTS family_rank ON family_counts(topic,total DESC);
        CREATE TABLE IF NOT EXISTS motion_links(
          number INTEGER PRIMARY KEY AUTOINCREMENT, task_id TEXT UNIQUE NOT NULL,
          text_id TEXT NOT NULL REFERENCES prompts(id), topic TEXT NOT NULL, seed INTEGER NOT NULL);
        CREATE INDEX IF NOT EXISTS motions_text ON motion_links(text_id,number);
        CREATE INDEX IF NOT EXISTS motions_topic ON motion_links(topic,number);
        CREATE TABLE IF NOT EXISTS index_meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TRIGGER IF NOT EXISTS prompt_added AFTER INSERT ON prompts BEGIN
          INSERT INTO topic_counts VALUES(new.topic,1)
            ON CONFLICT(topic) DO UPDATE SET total=total+1;
          INSERT INTO family_counts VALUES(new.topic,
            COALESCE(json_extract(new.item,'$.source.semantic_review.family'),'unreviewed'),1,new.id)
            ON CONFLICT(topic,family) DO UPDATE SET total=total+1;
        END;
    """)
    # One-time migration; normal rounds use indexed counters and bounded SELECTs.
    if not db.execute("SELECT 1 FROM index_meta WHERE key='summary_v1'").fetchone():
        with db:
            db.execute("DELETE FROM topic_counts")
            db.execute("DELETE FROM family_counts")
            db.execute("INSERT INTO topic_counts SELECT topic,COUNT(*) FROM prompts GROUP BY topic")
            db.execute("""INSERT INTO family_counts SELECT topic,
                COALESCE(json_extract(item,'$.source.semantic_review.family'),'unreviewed'),
                COUNT(*),MIN(id) FROM prompts GROUP BY 1,2""")
            db.execute("INSERT INTO index_meta VALUES('summary_v1','1')")


def short_id(number):
    alphabet, value = '0123456789abcdefghijklmnopqrstuvwxyz', ''
    while number:
        number, digit = divmod(number, 36)
        value = alphabet[digit] + value
    return 'm' + value.rjust(8, '0')


def motion_number(value):
    if not isinstance(value, str) or not value.startswith('m') or len(value) < 9:
        raise ValueError('Invalid motion ID')
    try:
        number = int(value[1:], 36)
    except ValueError:
        raise ValueError('Invalid motion ID') from None
    if number < 1 or short_id(number) != value:
        raise ValueError('Invalid motion ID')
    return number


def register_motion(db, text_id, topic, task_id, seed):
    if not db.execute('SELECT 1 FROM prompts WHERE id=? AND topic=?', (text_id, topic)).fetchone():
        raise ValueError('Motion refers to a missing text or mismatched topic')
    with db:
        db.execute('INSERT OR IGNORE INTO motion_links(task_id,text_id,topic,seed) VALUES(?,?,?,?)',
                   (task_id, text_id, topic, seed))
    row = db.execute('SELECT number,text_id,topic,seed FROM motion_links WHERE task_id=?', (task_id,)).fetchone()
    if row[1:] != (text_id, topic, seed):
        raise ValueError('Conflicting motion identity')
    return short_id(row[0])


def history_snapshot(db, topics, limit):
    result = {}
    for topic in topics:
        key = topic['id']
        row = db.execute('SELECT total FROM topic_counts WHERE topic=?', (key,)).fetchone()
        total = row[0] if row else 0
        families = db.execute('SELECT family,total,example_id FROM family_counts WHERE topic=? '
                              'ORDER BY total DESC,family LIMIT 60', (key,)).fetchall()
        count = limit if total <= limit else max(1, limit // 2)
        rows = db.execute('SELECT item FROM prompts WHERE topic=? ORDER BY rowid DESC LIMIT ?', (key, count)).fetchall()
        examples, seen = [], set()
        for (raw,) in rows:
            item = json.loads(raw)
            examples.append({k: item[k] for k in ('id', 'text', 'attributes')})
            seen.add(item['id'])
        for _, _, example_id in families:
            if len(examples) >= limit:
                break
            if example_id not in seen:
                item = json.loads(db.execute('SELECT item FROM prompts WHERE id=?', (example_id,)).fetchone()[0])
                examples.append({k: item[k] for k in ('id', 'text', 'attributes')})
                seen.add(example_id)
        result[key] = dict(total_saved_prompts=total, family_counts={f: n for f,n,_ in families},
            other_family_count=total-sum(n for _,n,_ in families),
            family_count_note='Model-assigned text families, not verified motion classes; labels may overlap.',
            history_is_sampled=len(examples)<total, examples=examples)
    return result


def motion_infos(root, rows):
    """Batch metadata lookup across topics (one topic SQLite open + deduped shard stat per topic)."""
    rows = list(rows)
    if not rows:
        return []
    results = []
    by_topic = {}
    for idx, row in enumerate(rows):
        number, task, text_id, topic, seed = row
        results.append(dict(
            motion_id=short_id(number),
            task_id=task,
            text_id=text_id,
            topic=topic,
            seed=seed,
            state='not_enqueued',
            location=None,
        ))
        by_topic.setdefault(topic, []).append((idx, task))

    root_path = Path(root)
    for topic, entries in by_topic.items():
        path = root_path / 'topics' / topic / 'index.sqlite3'
        if not path.exists():
            continue
        task_ids = list(dict.fromkeys(task for _, task in entries))
        tasks_map = {}
        records_map = {}
        cold_set = set()
        db = sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True, timeout=5)
        try:
            db.execute('BEGIN')
            for start in range(0, len(task_ids), 500):
                chunk = task_ids[start:start + 500]
                placeholders = ','.join('?' for _ in chunk)
                for tid, state, error, spec in db.execute(
                    f'SELECT id,state,error,spec FROM tasks WHERE id IN ({placeholders})', chunk
                ):
                    tasks_map[tid] = (state, error, spec)
                for tid, shard, offset, size, digest in db.execute(
                    f'SELECT id,shard,offset,bytes,sha256 FROM records WHERE id IN ({placeholders})', chunk
                ):
                    records_map[tid] = (shard, offset, size, digest)
            shards = list({rec[0] for rec in records_map.values()})
            has_cold_table = bool(shards) and (
                db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='cold_shards'").fetchone() is not None
            )
            if has_cold_table:
                for start in range(0, len(shards), 500):
                    chunk = shards[start:start + 500]
                    placeholders = ','.join('?' for _ in chunk)
                    for (shard_num,) in db.execute(
                        f'SELECT number FROM cold_shards WHERE number IN ({placeholders})', chunk
                    ):
                        cold_set.add(shard_num)
            db.rollback()
        finally:
            db.close()

        raw_exists_cache = {}
        cold_exists_cache = {}
        topic_dir = path.parent
        for idx, task in entries:
            result = results[idx]
            state = tasks_map.get(task)
            if state:
                result.update(state=state[0], error=state[1])
                variant = json.loads(state[2]).get('farm', {}).get('source', {}).get('production_variant')
                if isinstance(variant, dict):
                    result['production_variant'] = variant
            record = records_map.get(task)
            if record:
                shard, offset, size, digest = record
                raw_path = topic_dir / ('motions_%06d.pkl' % shard)
                result['location'] = dict(
                    file=str(raw_path),
                    offset=offset,
                    bytes=size,
                    sha256=digest,
                    shard=shard,
                )
                is_cold = shard in cold_set
                if not is_cold:
                    raw_ok = raw_exists_cache.get(shard)
                    if raw_ok is None:
                        raw_ok = raw_path.exists()
                        raw_exists_cache[shard] = raw_ok
                else:
                    raw_ok = False
                if is_cold or not raw_ok:
                    cold_info = cold_exists_cache.get(shard)
                    if cold_info is None:
                        cold_file = archive_path(topic_dir, shard)
                        cold_info = (cold_file, cold_file.exists())
                        cold_exists_cache[shard] = cold_info
                    cold_file, cold_ok = cold_info
                    if cold_ok:
                        result['storage_tier'] = 'cold'
                        result['location'].update(file=str(cold_file), member='motions/' + task + '.pkl')
                    else:
                        result['storage_tier'] = 'hot'
                else:
                    result['storage_tier'] = 'hot'
    return results


def motion_info(root, row):
    return motion_infos(root, [row])[0]


def lookup_motion(db, root, motion_id):
    row = db.execute('SELECT number,task_id,text_id,topic,seed FROM motion_links WHERE number=?',
                     (motion_number(motion_id),)).fetchone()
    if not row:
        raise ValueError('Unknown motion ID')
    return motion_info(root, row)


def read_motion(db, root, motion_id):
    """Direct seek into a trusted local shard; no scan of other motions."""
    info = lookup_motion(db, root, motion_id)
    location = info['location']
    if location is None:
        raise ValueError('Motion is not committed yet')
    payload=read_payload(Path(root)/'topics'/info['topic'],location['shard'],location['offset'],location['bytes'],location['sha256'],info['task_id'])
    try:
        record = pickle.loads(payload)
    except (pickle.UnpicklingError, EOFError, AttributeError, ImportError, IndexError, ValueError) as exc:
        raise ValueError('无法解析已保存的源动作记录') from exc
    if record['id'] != info['task_id']:
        raise ValueError('Motion ID mismatch')
    return {**record, 'motion_id': motion_id, 'text_id': info['text_id']}


def sync_legacy(db, root, topics, limit=1000):
    """Incremental metadata-only migration; never deserialize motion arrays."""
    added = 0
    for topic in topics:
        path = Path(root) / 'topics' / topic['id'] / 'index.sqlite3'
        if not path.exists():
            continue
        meta = 'queue_cursor:' + topic['id']
        cursor = db.execute('SELECT value FROM index_meta WHERE key=?', (meta,)).fetchone()
        queue = sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)
        try:
            rows = queue.execute('SELECT rowid,id,spec FROM tasks WHERE rowid>? ORDER BY rowid LIMIT ?',
                                  (int(cursor[0]) if cursor else 0, limit)).fetchall()
        finally:
            queue.close()
        for seq, task, raw in rows:
            spec = json.loads(raw)
            text_id = spec.get('farm', {}).get('prompt_id')
            if not text_id:
                raise ValueError('Legacy task lacks prompt_id; explicit import required: ' + task)
            register_motion(db, text_id, topic['id'], task, spec['seed'])
            with db:
                db.execute('INSERT OR REPLACE INTO index_meta VALUES(?,?)', (meta, str(seq)))
            added += 1
    return added
