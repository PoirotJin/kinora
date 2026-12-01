'use strict';
const assert = require('assert');
const fs = require('fs');
const path = require('path');
const vm = require('vm');

const root = path.resolve(__dirname, '..');
const htmlPath = path.join(root, 'web/review/index.html');
const jsPath = path.join(root, 'web/review/admin-ops.js');
const html = fs.readFileSync(htmlPath, 'utf8');
const source = fs.readFileSync(jsPath, 'utf8');

class ClassList {
  constructor(owner) { this.owner = owner; this.set = new Set(); }
  _sync() { this.owner._className = [...this.set].join(' '); }
  setFromString(value) {
    this.set = new Set(String(value || '').split(/\s+/).filter(Boolean));
    this._sync();
  }
  add(...names) { names.forEach(n => n && this.set.add(n)); this._sync(); }
  remove(...names) { names.forEach(n => this.set.delete(n)); this._sync(); }
  toggle(name, force) {
    const on = force === undefined ? !this.set.has(name) : Boolean(force);
    if (on) this.set.add(name); else this.set.delete(name);
    this._sync();
    return on;
  }
  contains(name) { return this.set.has(name); }
}

class Node {
  constructor(tag, text) {
    this.tagName = String(tag || 'DIV').toUpperCase();
    this.children = [];
    this.parentNode = null;
    this.attrs = new Map();
    this.dataset = {};
    this.listeners = new Map();
    this.classList = new ClassList(this);
    this._className = '';
    this._text = text === undefined ? '' : String(text);
    this.hidden = false;
    this.disabled = false;
    this.value = '';
    this.open = false;
    this.elements = {};
  }
  get className() { return this._className; }
  set className(value) { this.classList.setFromString(value); }
  get textContent() {
    if (!this.children.length) return this._text;
    return this.children.map(c => c.textContent).join('');
  }
  set textContent(value) {
    this.children = [];
    this._text = value == null ? '' : String(value);
  }
  append(...items) {
    for (const item of items) {
      if (item === undefined || item === null) continue;
      const child = item instanceof Node ? item : new Node('#TEXT', String(item));
      child.parentNode = this;
      this.children.push(child);
    }
  }
  replaceChildren(...items) {
    this.children = [];
    this._text = '';
    this.append(...items);
  }
  setAttribute(k, v) { this.attrs.set(k, String(v)); }
  getAttribute(k) { return this.attrs.has(k) ? this.attrs.get(k) : null; }
  removeAttribute(k) { this.attrs.delete(k); }
  addEventListener(type, fn) {
    if (!this.listeners.has(type)) this.listeners.set(type, []);
    this.listeners.get(type).push(fn);
  }
  dispatch(type, event = {}) {
    for (const fn of this.listeners.get(type) || []) fn(event);
  }
  showModal() { this.open = true; }
  close() { this.open = false; this.dispatch('close', {}); }
  reset() {
    for (const el of Object.values(this.elements)) {
      if (el && el.tagName !== 'SELECT') el.value = '';
    }
  }
  querySelectorAll(sel) {
    const out = [];
    const walk = node => {
      for (const c of node.children) {
        if (matches(c, sel)) out.push(c);
        walk(c);
      }
    };
    walk(this);
    return out;
  }
  querySelector(sel) { return this.querySelectorAll(sel)[0] || null; }
}

function matches(node, sel) {
  if (sel === 'button') return node.tagName === 'BUTTON';
  if (sel === 'button[type=submit]') return node.tagName === 'BUTTON' && node.attrs.get('type') === 'submit';
  if (sel === 'dialog') return node.tagName === 'DIALOG';
  if (sel === 'dialog[open]') return node.tagName === 'DIALOG' && node.open;
  if (sel === '[data-view]') return Boolean(node.dataset.view);
  if (sel === 'nav [data-view]') return Boolean(node.dataset.view) && node._inNav;
  if (sel.startsWith('.')) return node.classList.contains(sel.slice(1));
  return node.tagName === sel.toUpperCase();
}

function deferred() {
  let resolve, reject;
  const promise = new Promise((res, rej) => { resolve = res; reject = rej; });
  return { promise, resolve, reject };
}

function jsonResponse(status, body) {
  return {
    ok: status >= 200 && status < 300,
    status,
    async json() { return body; },
  };
}

function flush() {
  return new Promise(resolve => setImmediate(resolve));
}

function mount(fetchImpl) {
  const byId = new Map();
  const rootNode = new Node('BODY');
  const make = (tag, id, opts = {}) => {
    const n = new Node(tag);
    if (id) { n.id = id; byId.set(id, n); }
    Object.assign(n, opts);
    rootNode.append(n);
    return n;
  };
  for (const m of html.matchAll(/<([a-z0-9-]+)([^>]*)>/gi)) {
    const tag = m[1].toLowerCase(), attrs = m[2];
    const idMatch = attrs.match(/\bid="([^"]+)"/);
    if (!idMatch) continue;
    const id = idMatch[1];
    const n = make(tag, id, {
      hidden: /\bhidden\b/.test(attrs),
      disabled: /\bdisabled\b/.test(attrs),
    });
    const cls = attrs.match(/\bclass="([^"]+)"/);
    if (cls) n.className = cls[1];
  }
  const addForm = (id, inputs, submitType = null) => {
    const f = byId.get(id);
    for (const [name, tag = 'input', val = ''] of inputs) {
      const inp = new Node(tag);
      inp.value = val;
      f.elements[name] = inp;
      f.append(inp);
    }
    const btn = new Node('button');
    if (submitType) btn.setAttribute('type', submitType);
    if (id === 'storage-policy') btn.disabled = true;
    f.append(btn);
    return { form: f, button: btn };
  };
  addForm('login-form', [['username'], ['password']], 'submit');
  addForm('password-form', [['old_password'], ['new_password'], ['confirm']], 'submit');
  addForm('create-user', [['username']], 'submit');
  addForm('storage-policy', [['days', 'select', '7']], 'submit');
  addForm('audit-search', [['actor']], 'submit');
  addForm('trash-search', [['q']], 'submit');
  byId.get('application-filter').value = 'pending';

  const navButtons = [];
  for (const view of ['overview', 'accounts', 'services', 'storage', 'audit']) {
    const b = new Node('button');
    b.dataset.view = view;
    b._inNav = true;
    rootNode.append(b);
    navButtons.push(b);
  }

  const timers = [];
  const doc = {
    hidden: false,
    getElementById: id => byId.get(id) || null,
    createElement: tag => new Node(tag),
    createTextNode: text => new Node('#TEXT', text),
    querySelectorAll: sel => rootNode.querySelectorAll(sel),
    querySelector: sel => rootNode.querySelector(sel),
  };
  const ctx = {
    document: doc,
    Node,
    DOMException,
    URLSearchParams,
    AbortSignal: { timeout: () => undefined },
    Date,
    Set,
    Map,
    Object,
    Array,
    Number,
    String,
    Boolean,
    Promise,
    JSON,
    encodeURIComponent,
    confirm: () => true,
    setInterval: fn => { timers.push(fn); return timers.length; },
    fetch: (url, opts) => fetchImpl(url, opts || {}),
  };
  vm.createContext(ctx);
  vm.runInContext(source, ctx, { filename: jsPath });
  return { ctx, byId, navButtons, rootNode };
}

function allTexts(node) {
  const out = [];
  const walk = n => {
    if (n.tagName === 'P' || n.tagName === 'H2' || n.tagName === 'H3') {
      out.push({ text: n.textContent, warning: n.classList.contains('warning'), muted: n.classList.contains('muted') });
    }
    for (const c of n.children) walk(c);
  };
  walk(node);
  return out;
}

const passed = [];
async function test(name, fn) {
  await fn();
  passed.push(name);
}

(async () => {
  await test('CSP, XSS, and index.html DOM ID parity', async () => {
    const htmlIds = new Set([...html.matchAll(/\bid="([^"]+)"/g)].map(m => m[1]));
    const jsIds = new Set([...source.matchAll(/\$\('([^']+)'\)/g)].map(m => m[1]));
    const missing = [...jsIds].filter(id => !htmlIds.has(id));
    assert.deepStrictEqual(missing, [], 'Missing DOM IDs in index.html: ' + missing.join(','));
    assert.strictEqual(/innerHTML|outerHTML|insertAdjacentHTML|document\.write|\beval\(|new Function/.test(source), false);
    assert.strictEqual(/<script(?![^>]*\bsrc=)|<style|\bon[a-z]+\s*=|\bstyle\s*=/i.test(html), false);
  });

  await test('#17.2 startup /api/auth/me 401 never aborts concurrent /api/admin/login 200', async () => {
    const meDef = deferred();
    const loginDef = deferred();
    const calls = [];
    const env = mount((url) => {
      calls.push(url);
      if (url === '/api/auth/me') return meDef.promise;
      if (url === '/api/admin/login') return loginDef.promise;
      if (url === '/api/monitor') return Promise.resolve(jsonResponse(200, { ready: false }));
      if (url === '/api/account-applications') return Promise.resolve(jsonResponse(200, { applications: [] }));
      if (url === '/api/recovery') return Promise.resolve(jsonResponse(200, { backup: { configured: false }, motion_backup: { configured: false } }));
      throw new Error('Unexpected fetch ' + url);
    });
    const f = env.byId.get('login-form');
    f.elements.username.value = 'jfc';
    f.elements.password.value = 'valid-password-123';
    const submitPromise = f.onsubmit({ preventDefault() {}, currentTarget: f });
    // Startup /api/auth/me rejects with 401 while login is still in flight
    meDef.resolve(jsonResponse(401, { error: '请登录后继续' }));
    await flush();
    // Concurrent login succeeds with 200
    loginDef.resolve(jsonResponse(200, { user: { username: 'jfc', role: 'admin', must_change: false } }));
    await submitPromise;
    await flush();
    assert.strictEqual(env.byId.get('app').hidden, false, 'Admin app must open after login');
    assert.strictEqual(env.byId.get('login-view').hidden, true);
    assert.strictEqual(env.byId.get('login-error').textContent, '');
    assert.strictEqual(env.byId.get('operator').textContent, 'jfc · 管理员');
  });

  await test('#17.2 cold-start /api/auth/me 503 still surfaces error, and late /api/auth/me does not overwrite failed login error', async () => {
    const env1 = mount(url => {
      if (url === '/api/auth/me') return Promise.resolve(jsonResponse(503, { error: '数据库暂不可用' }));
      throw new Error('Unexpected ' + url);
    });
    await flush();
    assert.strictEqual(env1.byId.get('login-error').textContent, '数据库暂不可用');

    const meDef = deferred();
    const loginDef = deferred();
    const env2 = mount(url => {
      if (url === '/api/auth/me') return meDef.promise;
      if (url === '/api/admin/login') return loginDef.promise;
      throw new Error('Unexpected ' + url);
    });
    const f = env2.byId.get('login-form');
    f.elements.username.value = 'jfc';
    f.elements.password.value = 'wrong-password-123';
    const submitPromise = f.onsubmit({ preventDefault() {}, currentTarget: f });
    loginDef.resolve(jsonResponse(401, { error: '用户名或密码不正确' }));
    await submitPromise;
    meDef.resolve(jsonResponse(503, { error: '旧初始化失败' }));
    await flush();
    assert.strictEqual(env2.byId.get('login-error').textContent, '用户名或密码不正确');
  });

  await test('#17.1 backup status surfaces missing snapshots, failed attempts, failed verification drills, stale snapshot verification, and verification.restore.scope', async () => {
    let recoveryPayload = null;
    const env = mount(url => {
      if (url === '/api/auth/me') return Promise.resolve(jsonResponse(200, { user: { username: 'jfc', role: 'admin', must_change: false } }));
      if (url === '/api/monitor') return Promise.resolve(jsonResponse(200, { ready: false }));
      if (url === '/api/account-applications') return Promise.resolve(jsonResponse(200, { applications: [] }));
      if (url === '/api/recovery') return Promise.resolve(jsonResponse(200, recoveryPayload));
      if (url.startsWith('/api/storage')) return Promise.resolve(jsonResponse(200, { days: 7, items: [], jobs: [], usage: null }));
      throw new Error('Unexpected ' + url);
    });
    const healthyDb = { configured: true, available: true, last_success: 1700000000, restore_verified: true, offsite: false };

    // Case A: available dir, no latest snapshot
    recoveryPayload = { backup: healthyDb, motion_backup: { configured: true, available: true, offsite: false } };
    await flush();
    assert.strictEqual(env.byId.get('overview-backup').children[0].classList.contains('warning'), true, 'Missing latest snapshot must warn on Overview');

    // Case B: failed verification drill with nested restore.scope + failed last_attempt with skipped_count
    recoveryPayload = {
      backup: healthyDb,
      motion_backup: {
        configured: true,
        available: true,
        offsite: false,
        latest: { id: 'snap-2', created: 1700000100, file_count: 12 },
        last_attempt: { created: 1700000200, complete: false, skipped_count: 3 },
        verification: {
          created: 1700000300,
          snapshot: 'snap-2',
          complete: false,
          error_type: 'ValueError',
          metadata_missing: true,
          references: { checked_shards: 4, missing: [{ topic: 'walk', shard: 0 }], truncated: false, consistent_in_scope: false },
          restore: { scope: 'sample', verified_files: 3, total_files: 12 },
        },
      },
    };
    env.navButtons[0].onclick(); // overview
    await flush();
    assert.strictEqual(env.byId.get('overview-backup').children[0].classList.contains('warning'), true, 'Failed verification/attempt must warn on Overview');

    env.navButtons[3].onclick(); // storage
    await flush();
    const linesB = allTexts(env.byId.get('backup-summary'));
    assert(linesB.some(l => l.text.includes('验证未通过') && l.warning), 'Failed verification must be styled warning');
    assert(linesB.some(l => l.text.includes('ValueError') && l.warning), 'Verification error_type must be displayed');
    assert(linesB.some(l => l.text.includes('1 项未匹配') && l.warning), 'Missing shard references must be displayed');
    assert(linesB.some(l => l.text.includes('有 3 个文件未备份') && l.warning), 'Skipped count must be displayed');
    assert(linesB.some(l => l.text === '验证范围：抽样'), 'Nested verification.restore.scope must display 验证范围：抽样');

    // Case C: verification passed, but for an older snapshot
    recoveryPayload = {
      backup: healthyDb,
      motion_backup: {
        configured: true,
        available: true,
        offsite: false,
        latest: { id: 'snap-2', created: 1700000100, file_count: 12 },
        last_attempt: { created: 1700000100, complete: true },
        verification: { created: 1700000050, snapshot: 'snap-1', complete: true, restore: { scope: 'full' } },
      },
    };
    env.navButtons[0].onclick();
    await flush();
    assert.strictEqual(env.byId.get('overview-backup').children[0].classList.contains('warning'), true, 'Outdated snapshot verification must warn on Overview');
    env.navButtons[3].onclick();
    await flush();
    const linesC = allTexts(env.byId.get('backup-summary'));
    assert(linesC.some(l => l.text.includes('最新快照尚未验证') && l.warning));
    assert(linesC.some(l => l.text === '验证范围：全量'));

    // Case D: completely healthy DB + motion backups
    recoveryPayload = {
      backup: healthyDb,
      motion_backup: {
        configured: true,
        available: true,
        offsite: false,
        latest: { id: 'snap-2', created: 1700000100, file_count: 12 },
        last_attempt: { created: 1700000100, complete: true },
        verification: { created: 1700000150, snapshot: 'snap-2', complete: true, restore: { scope: 'sample' } },
      },
    };
    env.navButtons[0].onclick();
    await flush();
    assert.strictEqual(env.byId.get('overview-backup').children[0].classList.contains('warning'), false, 'Healthy backups must not warn on Overview');
    assert.strictEqual(env.byId.get('overview-backup').children[0].classList.contains('muted'), true);
    env.navButtons[3].onclick();
    await flush();
    const linesD = allTexts(env.byId.get('backup-summary'));
    assert(linesD.some(l => l.text.includes('（已通过）') && !l.warning));
    assert(linesD.some(l => l.text === '验证范围：抽样'));

    // Case E: failed verification without restore must NOT borrow stale restore-evidence.scope
    recoveryPayload = {
      backup: healthyDb,
      motion_backup: {
        configured: true,
        available: true,
        offsite: false,
        latest: { id: 'snap-2', created: 1700000100, file_count: 12 },
        last_attempt: { created: 1700000100, complete: true },
        verification: { created: 1700000200, snapshot: 'snap-2', complete: false, error_type: 'ValueError' },
        'restore-evidence': { created: 1700000050, snapshot: 'snap-1', scope: 'full' },
      },
    };
    env.navButtons[0].onclick();
    await flush();
    env.navButtons[3].onclick();
    await flush();
    const linesE = allTexts(env.byId.get('backup-summary'));
    assert(linesE.some(l => l.text.includes('验证未通过') && l.warning));
    assert(linesE.some(l => l.text.includes('恢复验证失败：ValueError') && l.warning));
    assert(!linesE.some(l => l.text.startsWith('验证范围：')), 'Failed verification without restore must not borrow stale restore-evidence.scope');

    // Case F: legacy restore-evidence alone (no verification) still displays its scope
    recoveryPayload = {
      backup: healthyDb,
      motion_backup: {
        configured: true,
        available: true,
        offsite: false,
        latest: { id: 'snap-2', created: 1700000100, file_count: 12 },
        last_attempt: { created: 1700000100, complete: true },
        'restore-evidence': { created: 1700000150, snapshot: 'snap-2', scope: 'full' },
      },
    };
    env.navButtons[0].onclick();
    await flush();
    env.navButtons[3].onclick();
    await flush();
    const linesF = allTexts(env.byId.get('backup-summary'));
    assert(linesF.some(l => l.text === '验证范围：全量'), 'Legacy restore-evidence without verification must still show scope');
  });

  await test('#17.5 mutate() does not re-enable #stop-production or #storage-policy after load() disables them, while still unlocking #create-user and failed mutations', async () => {
    let prodStatus = 'running';
    let stopFails = false;
    let storageFails = false;
    const env = mount((url, opts) => {
      if (url === '/api/auth/me') return Promise.resolve(jsonResponse(200, { user: { username: 'jfc', role: 'admin', must_change: false } }));
      if (url === '/api/monitor') return Promise.resolve(jsonResponse(200, { ready: false }));
      if (url === '/api/account-applications') return Promise.resolve(jsonResponse(200, { applications: [] }));
      if (url === '/api/recovery') return Promise.resolve(jsonResponse(200, { backup: { configured: false }, motion_backup: { configured: false } }));
      if (url === '/api/pipeline') return Promise.resolve(jsonResponse(200, { available: false }));
      if (url === '/api/production') return Promise.resolve(jsonResponse(200, { jobs: [{ id: 'j1', status: prodStatus, stage: 'gpu', updated: 1700000000, message: '' }] }));
      if (url === '/api/production/stop') {
        if (stopFails) return Promise.resolve(jsonResponse(503, { error: '暂不可停止' }));
        prodStatus = 'stopping';
        return Promise.resolve(jsonResponse(202, { ok: true }));
      }
      if (url.startsWith('/api/storage?')) {
        if (storageFails) return Promise.resolve(jsonResponse(503, { error: '存储读取失败' }));
        return Promise.resolve(jsonResponse(200, { days: 30, items: [], jobs: [], usage: null }));
      }
      if (url === '/api/storage/settings') return Promise.resolve(jsonResponse(202, { ok: true }));
      if (url === '/api/users' && opts.method === 'POST') return Promise.resolve(jsonResponse(201, { username: 'bob', temporary_password: 'temp-password-123' }));
      if (url === '/api/users') return Promise.resolve(jsonResponse(200, { users: [{ username: 'jfc', role: 'admin', must_change: false, disabled: false, sessions: 1 }] }));
      throw new Error('Unexpected ' + url);
    });
    await flush();

    // Services -> stop fails -> button re-enabled for retry
    env.navButtons[2].onclick();
    await flush();
    const stopBtn = env.byId.get('stop-production');
    assert.strictEqual(stopBtn.disabled, false);
    stopFails = true;
    await stopBtn.onclick({ currentTarget: stopBtn });
    assert.strictEqual(stopBtn.disabled, false, 'Failed stop must re-enable button');

    // Stop succeeds -> job becomes stopping -> button MUST stay disabled
    stopFails = false;
    await stopBtn.onclick({ currentTarget: stopBtn });
    assert.strictEqual(stopBtn.disabled, true, 'Stop button must stay disabled when job is stopping');

    // Storage -> policy submit succeeds, then reload fails -> submit button MUST stay disabled
    env.navButtons[3].onclick();
    await flush();
    const policyForm = env.byId.get('storage-policy');
    const policyBtn = policyForm.querySelector('button');
    assert.strictEqual(policyBtn.disabled, false);
    storageFails = true;
    policyForm.onsubmit({ preventDefault() {}, currentTarget: policyForm });
    await flush();
    assert.strictEqual(policyBtn.disabled, true, 'Storage policy button must stay disabled when reload fails');

    // Storage reload succeeds -> policy button re-enabled
    storageFails = false;
    env.byId.get('refresh').onclick();
    await flush();
    assert.strictEqual(policyBtn.disabled, false);

    // Accounts -> #create-user submit button MUST unlock after success
    env.navButtons[1].onclick();
    await flush();
    const createForm = env.byId.get('create-user');
    const createBtn = createForm.querySelector('button');
    createForm.elements.username.value = 'bob';
    createForm.onsubmit({ preventDefault() {}, currentTarget: createForm });
    await flush();
    assert.strictEqual(createBtn.disabled, false);
    assert.strictEqual(env.byId.get('secret-dialog').open, true);
  });

  await test('#17.6 expired-session logout does not leak red notice into next login and clearPrivate() resets all controls', async () => {
    let loggedOut = false;
    let failLogout503 = false;
    const env = mount((url, opts) => {
      if (url === '/api/auth/me') return Promise.resolve(jsonResponse(200, { user: { username: 'jfc', role: 'admin', must_change: false } }));
      if (url === '/api/admin/login') { loggedOut = false; return Promise.resolve(jsonResponse(200, { user: { username: 'jfc', role: 'admin', must_change: false } })); }
      if (url === '/api/auth/logout') {
        if (failLogout503) return Promise.resolve(jsonResponse(503, { error: '服务繁忙' }));
        return Promise.resolve(jsonResponse(401, { error: '请登录后继续' }));
      }
      if (url === '/api/monitor') return Promise.resolve(jsonResponse(200, { ready: false }));
      if (url === '/api/account-applications') return Promise.resolve(jsonResponse(200, { applications: [{ username: 'u1', display_name: 'U1', reason: 'r', status: 'pending', created: 1700000000 }] }));
      if (url === '/api/recovery') return Promise.resolve(jsonResponse(200, { backup: { configured: false }, motion_backup: { configured: false } }));
      if (url.startsWith('/api/admin/audit')) return Promise.resolve(jsonResponse(200, { items: [{ id: 10, ts: 1700000000, action: 'login', actor: 'jfc', target: 'jfc', peer: '127.0.0.1', outcome: 'ok' }], next_before: 10 }));
      if (url.startsWith('/api/removed')) return Promise.resolve(jsonResponse(200, { items: [{ motion_id: 'm00000001', removed_at: 1700000000, username: 'jfc', reason: 'r' }], next_after: 'cur1' }));
      if (url.startsWith('/api/storage')) return Promise.resolve(jsonResponse(200, { days: 7, items: [], jobs: [], usage: null, next_after: 50 }));
      throw new Error('Unexpected ' + url);
    });
    await flush();
    assert.strictEqual(env.byId.get('pending-count').hidden, false);
    assert.strictEqual(env.byId.get('pending-count').textContent, '1');

    // Visit storage & audit so pagination buttons are active
    env.navButtons[3].onclick(); await flush();
    assert.strictEqual(env.byId.get('storage-next').disabled, false);
    env.navButtons[4].onclick(); await flush();
    assert.strictEqual(env.byId.get('audit-more').hidden, false);
    assert.strictEqual(env.byId.get('trash-more').hidden, false);

    // 503 logout error while active DOES display error notice
    failLogout503 = true;
    await env.byId.get('logout').onclick();
    assert.strictEqual(env.byId.get('notice').hidden, false);
    assert(env.byId.get('notice').textContent.includes('服务繁忙'));

    // Expired-session 401 logout transitions cleanly without leaving notice or stale controls
    failLogout503 = false;
    await env.byId.get('logout').onclick();
    assert.strictEqual(env.byId.get('login-view').hidden, false);
    assert.strictEqual(env.byId.get('app').hidden, true);
    assert.strictEqual(env.byId.get('notice').hidden, true);
    assert.strictEqual(env.byId.get('notice').textContent, '');
    assert.strictEqual(env.byId.get('pending-count').hidden, true);
    assert.strictEqual(env.byId.get('audit-more').hidden, true);
    assert.strictEqual(env.byId.get('trash-more').hidden, true);
    assert.strictEqual(env.byId.get('storage-next').disabled, true);
    assert.strictEqual(env.byId.get('stop-production').disabled, true);
    assert.strictEqual(env.byId.get('operator').textContent, '');

    // Next admin login sees clean notice
    const f = env.byId.get('login-form');
    f.elements.username.value = 'jfc';
    f.elements.password.value = 'valid-password-123';
    await f.onsubmit({ preventDefault() {}, currentTarget: f });
    await flush();
    assert.strictEqual(env.byId.get('app').hidden, false);
    assert.strictEqual(env.byId.get('notice').hidden, true);
    assert.strictEqual(env.byId.get('notice').textContent, '');
  });

  await test('#17.7 failed Audit/Trash refresh or invalid search hides more-buttons and clears stale cursors', async () => {
    let failAudit = false;
    let failAuditAppend = false;
    const requestedUrls = [];
    const env = mount(url => {
      requestedUrls.push(url);
      if (url === '/api/auth/me') return Promise.resolve(jsonResponse(200, { user: { username: 'jfc', role: 'admin', must_change: false } }));
      if (url === '/api/monitor') return Promise.resolve(jsonResponse(200, { ready: false }));
      if (url === '/api/account-applications') return Promise.resolve(jsonResponse(200, { applications: [] }));
      if (url === '/api/recovery') return Promise.resolve(jsonResponse(200, { backup: { configured: false }, motion_backup: { configured: false } }));
      if (url.startsWith('/api/admin/audit')) {
        if (url.includes('before=') && failAuditAppend) return Promise.resolve(jsonResponse(503, { error: '分页失败' }));
        if (failAudit) return Promise.resolve(jsonResponse(503, { error: '审计暂不可用' }));
        return Promise.resolve(jsonResponse(200, { items: [{ id: 100, ts: 1700000000, action: 'login', actor: 'jfc', target: 'jfc', peer: '127.0.0.1', outcome: 'ok' }], next_before: 100 }));
      }
      if (url.startsWith('/api/removed')) {
        if (url.includes('q=bad')) return Promise.resolve(jsonResponse(400, { error: '请输入完整动作编号，例如 m00000001' }));
        return Promise.resolve(jsonResponse(200, { items: [{ motion_id: 'm00000001', removed_at: 1700000000, username: 'jfc', reason: 'r' }], next_after: 'cur1' }));
      }
      throw new Error('Unexpected ' + url);
    });
    await flush();
    env.navButtons[4].onclick(); // audit view
    await flush();
    assert.strictEqual(env.byId.get('audit-more').hidden, false);
    assert.strictEqual(env.byId.get('trash-more').hidden, false);

    // Page-2 append error keeps page 1 and keeps #audit-more visible for retry
    failAuditAppend = true;
    await env.byId.get('audit-more').onclick({ currentTarget: env.byId.get('audit-more') });
    assert.strictEqual(env.byId.get('audit-more').hidden, false);
    assert(env.byId.get('notice').textContent.includes('分页失败'));
    failAuditAppend = false;

    // Invalid trash search (400) hides #trash-more and clears cursor
    const trashForm = env.byId.get('trash-search');
    trashForm.elements.q.value = 'bad';
    trashForm.onsubmit({ preventDefault() {}, currentTarget: trashForm });
    await flush();
    assert.strictEqual(env.byId.get('trash-more').hidden, true, '#trash-more must hide after invalid search error');
    const beforeClickCount = requestedUrls.length;
    await env.byId.get('trash-more').onclick({ currentTarget: env.byId.get('trash-more') });
    assert.strictEqual(requestedUrls.length, beforeClickCount, 'Clicking hidden #trash-more with cleared cursor must not issue a request');

    // Failed Audit refresh (503) hides #audit-more and discards stale cursor before=100
    failAudit = true;
    env.byId.get('refresh').onclick();
    await flush();
    assert.strictEqual(env.byId.get('audit-more').hidden, true, '#audit-more must hide after failed refresh');
    const beforeAuditClick = requestedUrls.length;
    await env.byId.get('audit-more').onclick({ currentTarget: env.byId.get('audit-more') });
    assert.strictEqual(requestedUrls.length, beforeAuditClick, 'Stale audit cursor must not fire after failed refresh');
  });

  await test('#17.8 renderHealth deduplicates production_health.alerts already present in d.alerts', async () => {
    const now = Date.now() / 1000;
    const env = mount(url => {
      if (url === '/api/auth/me') return Promise.resolve(jsonResponse(200, { user: { username: 'jfc', role: 'admin', must_change: false } }));
      if (url === '/api/monitor') return Promise.resolve(jsonResponse(200, {
        ready: true,
        sampled_at: now,
        cpu: 25,
        cpu_count: 8,
        memory: { percent: 40, used: 4e9, total: 10e9 },
        disk: { free: 50e9, total: 100e9 },
        gpu: { available: false, reason: 'no gpu' },
        alerts: [
          { key: 'cpu', severity: 'warning', message: 'CPU 持续超过 95%' },
          { key: 'production_failed', severity: 'critical', message: '持续生产已失败停止：OOM' },
        ],
        production_health: {
          last_error: 'OOM',
          alerts: [
            { key: 'production_failed', severity: 'critical', message: '持续生产已失败停止：OOM' },
            { key: 'extra_prod', severity: 'warning', message: '仅在 production_health 中的告警' },
          ],
        },
      }));
      if (url === '/api/account-applications') return Promise.resolve(jsonResponse(200, { applications: [] }));
      if (url === '/api/recovery') return Promise.resolve(jsonResponse(200, { backup: { configured: false }, motion_backup: { configured: false } }));
      if (url === '/api/pipeline') return Promise.resolve(jsonResponse(200, { available: false }));
      if (url === '/api/production') return Promise.resolve(jsonResponse(200, { jobs: [] }));
      throw new Error('Unexpected ' + url);
    });
    await flush();
    env.navButtons[2].onclick(); // services
    await flush();
    const healthLines = allTexts(env.byId.get('service-health')).map(x => x.text);
    assert.strictEqual(healthLines.filter(t => t === '持续生产已失败停止：OOM').length, 1, 'Duplicate production alert must appear only once');
    assert.strictEqual(healthLines.filter(t => t === 'CPU 持续超过 95%').length, 1);
    assert.strictEqual(healthLines.filter(t => t === '仅在 production_health 中的告警').length, 1);
  });

  console.log(JSON.stringify({ source: jsPath, tests: passed.length, passed }, null, 2));
})().catch(error => {
  console.error(error);
  process.exit(1);
});
