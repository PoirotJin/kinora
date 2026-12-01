'use strict';
const assert = require('assert');
const fs = require('fs');
const path = require('path');
const vm = require('vm');

const root = path.resolve(__dirname, '..');
const reviewDir = path.join(root, 'web', 'review');

class MockClassList {
  constructor() { this.set = new Set(); }
  add(...xs) { xs.forEach(x => this.set.add(x)); }
  remove(...xs) { xs.forEach(x => this.set.delete(x)); }
  contains(x) { return this.set.has(x); }
  toggle(x, force) {
    const on = force === undefined ? !this.set.has(x) : Boolean(force);
    if (on) this.set.add(x); else this.set.delete(x);
    return on;
  }
}

class MockElement {
  constructor(tag = 'div', id = '') {
    this.tagName = String(tag).toUpperCase();
    this.id = id;
    this.value = '';
    this.textContent = '';
    this.href = '';
    this.type = '';
    this.title = '';
    this.checked = false;
    this.disabled = false;
    this.hidden = false;
    this.max = 0;
    this.open = false;
    this.clientWidth = 800;
    this.clientHeight = 600;
    this.dataset = {};
    this.attrs = {};
    this.style = {};
    this.children = [];
    this.options = [];
    this.parentNode = null;
    this.parentElement = null;
    this.className = '';
    this.classList = new MockClassList();
    this.listeners = new Map();
  }
  append(...nodes) {
    for (const n of nodes) {
      if (n && typeof n === 'object') { n.parentNode = this; n.parentElement = this; }
      this.children.push(n);
      if (this.tagName === 'SELECT' && n?.tagName === 'OPTION') this.options.push(n);
    }
  }
  replaceChildren(...nodes) {
    this.children = [];
    this.options = [];
    this.append(...nodes);
  }
  insertBefore(node, ref) {
    const idx = this.children.indexOf(ref);
    if (node && typeof node === 'object') { node.parentNode = this; node.parentElement = this; }
    if (idx >= 0) this.children.splice(idx, 0, node);
    else this.children.push(node);
    return node;
  }
  replaceWith(node) {
    if (!this.parentNode) return;
    const idx = this.parentNode.children.indexOf(this);
    if (idx >= 0) {
      node.parentNode = this.parentNode;
      node.parentElement = this.parentNode;
      this.parentNode.children[idx] = node;
    }
  }
  add(opt) { this.append(opt); }
  get firstChild() { return this.children[0] || null; }
  get lastChild() { return this.children[this.children.length - 1] || null; }
  get nextSibling() {
    if (!this.parentNode) return null;
    const i = this.parentNode.children.indexOf(this);
    return i >= 0 ? (this.parentNode.children[i + 1] || null) : null;
  }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  getAttribute(k) { return this.attrs[k]; }
  addEventListener(type, fn) {
    if (!this.listeners.has(type)) this.listeners.set(type, []);
    this.listeners.get(type).push(fn);
  }
  dispatch(type, event = {}) {
    for (const fn of this.listeners.get(type) || []) fn(event);
  }
  querySelector(sel) { return this.querySelectorAll(sel)[0] || null; }
  querySelectorAll(sel) {
    const out = [];
    const want = sel.split(',').map(s => s.trim().toLowerCase());
    const walk = node => {
      for (const c of node.children || []) {
        if (!c || typeof c !== 'object' || !c.tagName) continue;
        const tag = c.tagName.toLowerCase();
        if (want.some(w => w === tag || (w === 'article[data-job]' && tag === 'article' && c.dataset.job))) out.push(c);
        walk(c);
      }
    };
    walk(this);
    return out;
  }
  closest() { return null; }
  focus() {}
  reset() { this.dispatch('reset'); }
  setPointerCapture() {}
}

class MockOption extends MockElement {
  constructor(text = '', value = '') {
    super('option');
    this.textContent = text;
    this.value = value;
  }
}

function collectNodes(rootNode, pred, out = []) {
  if (!rootNode || typeof rootNode !== 'object') return out;
  if (pred(rootNode)) out.push(rootNode);
  for (const c of rootNode.children || []) collectNodes(c, pred, out);
  return out;
}

function makeThreeMock() {
  const createdGeometries = [];
  const createdMaterials = [];
  const createdShadowMaps = [];
  const renderers = [];

  class Disposable {
    constructor(bucket) {
      this.disposed = false;
      this.disposeCount = 0;
      bucket.push(this);
    }
    dispose() { this.disposed = true; this.disposeCount++; }
  }
  class Vec3 {
    constructor(x = 0, y = 0, z = 0) { this.x = x; this.y = y; this.z = z; }
    set(x, y, z) { this.x = x; this.y = y; this.z = z; return this; }
  }
  class Quat {
    constructor() { this.x = 0; this.y = 0; this.z = 0; this.w = 1; }
    set(x, y, z, w) { this.x = x; this.y = y; this.z = z; this.w = w; return this; }
  }
  class BufferGeometry extends Disposable {
    constructor() { super(createdGeometries); this.attrs = {}; this.index = null; }
    setAttribute(name, attr) { this.attrs[name] = attr; }
    setIndex(idx) { this.index = idx; }
    computeVertexNormals() {}
    computeBoundingSphere() {}
  }
  class BoxGeometry extends Disposable { constructor(...args) { super(createdGeometries); this.args = args; } }
  class PlaneGeometry extends Disposable { constructor(...args) { super(createdGeometries); this.args = args; } }
  class MeshStandardMaterial extends Disposable { constructor(opts) { super(createdMaterials); this.opts = opts; } }
  class LineBasicMaterial extends Disposable { constructor(opts) { super(createdMaterials); this.opts = opts; } }
  class BufferAttribute {
    constructor(array, itemSize) { this.array = array; this.itemSize = itemSize; this.needsUpdate = false; }
  }
  class Object3D {
    constructor() { this.position = new Vec3(); this.quaternion = new Quat(); this.children = []; }
    add(...items) { this.children.push(...items); }
    traverse(fn) { fn(this); for (const c of this.children) c.traverse?.(fn); }
  }
  class Scene extends Object3D {}
  class Mesh extends Object3D {
    constructor(geometry, material) { super(); this.geometry = geometry; this.material = material; }
  }
  class LineSegments extends Object3D {
    constructor(geometry, material) { super(); this.geometry = geometry; this.material = material; }
  }
  class PerspectiveCamera extends Object3D {
    constructor(fov, aspect, near, far) {
      super();
      this.fov = fov; this.aspect = aspect; this.near = near; this.far = far;
      this.up = new Vec3();
      this.updateProjectionMatrixCalls = 0;
    }
    updateProjectionMatrix() { this.updateProjectionMatrixCalls++; }
    lookAt(x, y, z) { this.lastLookAt = [x, y, z]; }
  }
  class HemisphereLight extends Object3D {}
  class DirectionalLight extends Object3D {
    constructor() {
      super();
      this.target = new Object3D();
      this.shadow = {
        mapSize: { set() {} },
        camera: {},
        map: new Disposable(createdShadowMaps),
      };
    }
  }
  class WebGLRenderer {
    constructor(opts) {
      this.opts = opts;
      this.shadowMap = {};
      this.setSizeCalls = 0;
      this.renderCalls = 0;
      this.clearCalls = 0;
      renderers.push(this);
    }
    setPixelRatio() {}
    setSize(w, h, updateStyle) { this.setSizeCalls++; this.lastSize = [w, h, updateStyle]; }
    render(scene, camera) { this.renderCalls++; this.lastRender = { scene, camera }; }
    clear() { this.clearCalls++; }
  }
  class Color { constructor(v) { this.v = v; } }
  class Fog { constructor(c, near, far) { this.c = c; this.near = near; this.far = far; } }

  return {
    THREE: {
      WebGLRenderer, Scene, PerspectiveCamera, HemisphereLight, DirectionalLight,
      Mesh, LineSegments, PlaneGeometry, BoxGeometry, BufferGeometry, BufferAttribute,
      MeshStandardMaterial, LineBasicMaterial, Color, Fog,
      PCFSoftShadowMap: 1, SRGBColorSpace: 'srgb', ACESFilmicToneMapping: 2,
    },
    createdGeometries, createdMaterials, createdShadowMaps, renderers,
  };
}

function makeBinaryPreview(frames, joints) {
  const meta = {
    frames,
    joint_count: joints,
    fps: 30,
    parents: Array.from({ length: joints }, (_, i) => (i === 0 ? -1 : i - 1)),
    names: Array.from({ length: joints }, (_, i) => 'j' + i),
  };
  let headerBytes = Buffer.from(JSON.stringify(meta), 'utf8');
  const pad = (4 - (headerBytes.length % 4)) % 4;
  if (pad) headerBytes = Buffer.concat([headerBytes, Buffer.alloc(pad, 0x20)]);
  const payloadBytes = frames * joints * 12;
  const total = 12 + headerBytes.length + payloadBytes;
  const ab = new ArrayBuffer(total);
  const u8 = new Uint8Array(ab);
  u8.set(Buffer.from('MFPRV001', 'ascii'), 0);
  const view = new DataView(ab);
  view.setUint32(8, headerBytes.length, true);
  u8.set(headerBytes, 12);
  const dataOffset = 12 + headerBytes.length;
  view.setFloat32(dataOffset, 1.25, true);
  view.setFloat32(dataOffset + payloadBytes - 4, -2.5, true);
  return ab;
}

const passed = [];
async function test(name, fn) {
  await fn();
  passed.push(name);
}

(async () => {
  await test('CSP & XSS hygiene on all 5 modified legacy workbench JS files', async () => {
    for (const file of ['retarget.js', 'robot-viewer.js', 'custom.js', 'storage.js', 'preview-worker.js']) {
      const src = fs.readFileSync(path.join(reviewDir, file), 'utf8');
      assert.strictEqual(
        /innerHTML|outerHTML|insertAdjacentHTML|document\.write|\beval\(|new Function/.test(src),
        false,
        file + ' must not contain DOM/code injection sinks'
      );
    }
  });

  await test('#17.9 retarget.js: showRetarget closes harness & gadget, gates download on export_verified, and uses /api/retarget/preview for robot_*', async () => {
    const elements = new Map();
    const mk = (id, tag = 'div') => { const el = new MockElement(tag, id); elements.set(id, el); return el; };
    for (const id of [
      'production', 'workspace', 'gallery', 'monitor', 'tasks', 'storage', 'retarget',
      'show-retarget', 'show-gallery', 'retarget-current', 'retarget-gallery', 'retarget-motion',
      'retarget-robot', 'retarget-robot-note', 'retarget-parameters', 'retarget-summary',
      'retarget-jobs', 'retarget-jobs-more', 'retarget-history', 'retarget-notice',
      'retarget-preview-title', 'retarget-text', 'retarget-timeline', 'retarget-time',
      'retarget-play', 'retarget-canvas',
    ]) mk(id, id === 'retarget-robot' ? 'select' : id === 'retarget-canvas' ? 'canvas' : 'div');
    const pageNav = mk('page-nav');
    pageNav.append(elements.get('show-retarget'));
    const form = mk('retarget-form', 'form');
    const presetWrap = new MockElement('label');
    presetWrap.append(new MockElement('span'), mk('retarget-preset', 'input'));
    const versionWrap = new MockElement('label');
    versionWrap.append(new MockElement('span'), mk('retarget-preset-version', 'input'));
    const submitWrap = new MockElement('div');
    submitWrap.append(mk('retarget-submit', 'button'));
    form.append(presetWrap, versionWrap, submitWrap);

    const $ = id => {
      if (!elements.has(id)) throw new Error('Unexpected element #' + id);
      return elements.get(id);
    };
    const apiCalls = [];
    const viewerLoaded = [];
    let closedHarness = 0, closedPersonal = 0, closedGadget = 0;
    let jobsPayload = [];

    const ctx = {
      $,
      state: { session: 1, user: { username: 'alice', role: 'user' }, saving: false, dirty: false, current: null, playing: false, request: 0 },
      leave: () => true,
      fillReview() {},
      closeRetarget() {},
      switchPage() {},
      async selectMotion() {},
      robotViewer: {
        async load(clip) { viewerLoaded.push(clip); return true; },
        render() {},
        clear() {},
      },
      window: {
        closeHarness() { closedHarness++; },
        closePersonal() { closedPersonal++; },
        closeGadget() { closedGadget++; },
      },
      document: {
        hidden: false,
        activeElement: null,
        createElement: tag => new MockElement(tag),
        createTextNode: text => ({ textContent: text }),
      },
      Option: MockOption,
      crypto: { getRandomValues: arr => arr.fill(1) },
      requestAnimationFrame() {},
      setInterval() {},
      api: async (url, opts) => {
        apiCalls.push({ url, opts });
        if (url === '/api/personal/presets') return { items: [], parameter_schema: { parameters: {} }, next_after: null };
        if (url.startsWith('/api/retarget?history=') || url === '/api/retarget') {
          if (opts?.method === 'POST') {
            return { id: 'a'.repeat(32), status: 'done', reused_from: 'old', robot: 'robot_custom1' };
          }
          return { running: 0, queued: 0, robots: [{ id: 'unitree_g1_23dof', label: 'G1', note: '' }, { id: 'robot_custom1', label: 'MyRobot', note: '' }], items: jobsPayload, next_after: null };
        }
        if (url.startsWith('/api/retarget/preview?id=')) {
          return { frames: 10, fps: 30, duration_s: 10 / 30, joints: Array.from({ length: 10 }, () => [[0, 1, 0], [0, 1.5, 0]]), parents: [-1, 0], names: ['root', 'head'], metadata: { motion_id: 'm12345678', robot: 'robot_custom1', robot_label: 'MyRobot', text: 'walk' } };
        }
        if (url === '/api/retarget/mesh-preview?id=fallback_custom') {
          const e = new Error('自定义机器人请读取该作业的 preview.json 骨架预览');
          e.status = 400;
          throw e;
        }
        if (url.startsWith('/api/retarget/mesh-preview?id=')) {
          return { version: 'v1', frames: 10, fps: 30, duration_s: 10 / 30, poses: [], roots: [], metadata: { motion_id: 'm12345678', robot: 'unitree_g1_23dof', text: 'walk' } };
        }
        throw new Error('Unexpected API ' + url);
      },
      console, Date, Math, Number, JSON, Object, Array, Set, Uint8Array, Error, encodeURIComponent,
    };
    vm.createContext(ctx);
    vm.runInContext(fs.readFileSync(path.join(reviewDir, 'retarget.js'), 'utf8'), ctx);
    elements.set('retarget-preset', presetWrap.children[1]);
    elements.set('retarget-preset-version', versionWrap.children[1]);

    jobsPayload = [
      { id: '1'.repeat(32), motion_id: 'm10000001', owner: 'alice', created: 1700000000, robot: 'unitree_g1_23dof', status: 'done', done: 10, total: 10, message: 'ok', export_verified: true },
      { id: '2'.repeat(32), motion_id: 'm10000002', owner: 'alice', created: 1700000001, robot: 'unitree_g1_23dof', status: 'done', done: 10, total: 10, message: 'warn', export_verified: false, repair_available: true, export_reason: '尚未通过当前验收', repair_warning: '足滑未通过，可下载后修复' },
      { id: '3'.repeat(32), motion_id: 'm10000003', owner: 'alice', created: 1700000002, robot: 'robot_custom1', status: 'done', done: 10, total: 10, message: 'quarantined', export_verified: false, repair_available: false, source_quarantined: true, export_reason: '源动作已标记为隔离候选' },
      { id: '4'.repeat(32), motion_id: 'm10000004', owner: 'alice', created: 1700000003, robot: 'unitree_g1_23dof', status: 'failed', done: 0, total: 10, message: 'failed', export_verified: false, repair_available: true, repair_warning: '轨迹待复检，可下载后修复' },
    ];

    await ctx.showRetarget('m10000001');
    assert.strictEqual(closedHarness, 1, 'showRetarget must call closeHarness');
    assert.strictEqual(closedPersonal, 1, 'showRetarget must call closePersonal');
    assert.strictEqual(closedGadget, 1, 'showRetarget must call closeGadget');

    const cards = $('retarget-jobs').children;
    assert.strictEqual(cards.length, 4);

    // Card 0: export_verified: true -> has /api/retarget/download
    const links0 = collectNodes(cards[0], n => n.tagName === 'A');
    assert.strictEqual(links0.length, 1);
    assert(links0[0].href.startsWith('/api/retarget/download?id=' + '1'.repeat(32)));

    // Card 1: export_verified: false, repair_available: true -> NO /download, YES /repair-download + reason text
    const links1 = collectNodes(cards[1], n => n.tagName === 'A');
    assert.strictEqual(links1.length, 1);
    assert(links1[0].href.startsWith('/api/retarget/repair-download?id=' + '2'.repeat(32)));
    assert(!links1.some(a => a.href.includes('/api/retarget/download')), 'Unverified job must not expose /api/retarget/download');
    const texts1 = collectNodes(cards[1], n => n.tagName === 'P').map(p => p.textContent).join(' | ');
    assert(texts1.includes('尚未通过当前验收') && texts1.includes('足滑未通过'));

    // Card 2: quarantined -> NO download and NO repair-download, shows export_reason; clicking 播放结果 hits /api/retarget/preview directly!
    const links2 = collectNodes(cards[2], n => n.tagName === 'A');
    assert.strictEqual(links2.length, 0);
    const texts2 = collectNodes(cards[2], n => n.tagName === 'P').map(p => p.textContent).join(' | ');
    assert(texts2.includes('源动作已标记为隔离候选'));
    const playBtn2 = collectNodes(cards[2], n => n.tagName === 'BUTTON' && n.textContent === '播放结果')[0];
    apiCalls.length = 0;
    await playBtn2.onclick();
    assert.strictEqual(apiCalls.some(c => c.url.startsWith('/api/retarget/preview?id=' + '3'.repeat(32))), true, 'Custom robot_* must use /api/retarget/preview');
    assert.strictEqual(apiCalls.some(c => c.url.includes('/mesh-preview')), false, 'Custom robot_* must not hit /mesh-preview');
    assert.strictEqual(viewerLoaded.length, 1);

    // Card 3: failed job with repair_available -> exposes /api/retarget/repair-download
    const links3 = collectNodes(cards[3], n => n.tagName === 'A');
    assert.strictEqual(links3.length, 1);
    assert(links3[0].href.startsWith('/api/retarget/repair-download?id=' + '4'.repeat(32)));

    // Fallback when robot is omitted and mesh-preview returns 400 mentioning preview.json
    apiCalls.length = 0;
    const okFallback = await ctx.previewRetarget('fallback_custom');
    assert.strictEqual(okFallback, true);
    assert(apiCalls.some(c => c.url === '/api/retarget/mesh-preview?id=fallback_custom'));
    assert(apiCalls.some(c => c.url === '/api/retarget/preview?id=fallback_custom'));
  });

  await test('#17.9 robot-viewer.js: mesh-data 401/503 handling, atomic build-before-dispose, cached setSize, and skeleton rendering', async () => {
    const threeMock = makeThreeMock();
    const canvas = new MockElement('canvas', 'retarget-canvas');
    canvas.clientWidth = 800;
    canvas.clientHeight = 600;
    let loginCalls = 0, passwordCalls = 0;
    let fetchHandler = null;
    let apiHandler = null;
    const ctx = {
      $: id => { assert.strictEqual(id, 'retarget-canvas'); return canvas; },
      THREE: threeMock.THREE,
      devicePixelRatio: 1,
      state: { session: 1 },
      showLogin() { loginCalls++; },
      showPassword() { passwordCalls++; },
      api: url => apiHandler(url),
      fetch: (url, opts) => fetchHandler(url, opts),
      DOMException, Error, Float32Array, Uint32Array, Object, Array, Set, Math, encodeURIComponent,
    };
    vm.createContext(ctx);
    vm.runInContext(fs.readFileSync(path.join(reviewDir, 'robot-viewer.js'), 'utf8'), ctx);
    const rv = vm.runInContext('robotViewer', ctx);

    const validBinary = new ArrayBuffer(64);
    const manifestV1 = {
      version: 'v1',
      meshes: { body: { vertex_offset: 0, vertices: 3, index_offset: 36, indices: 3 } },
      geoms: [{ body: 'torso', mesh: 'body', size: [0.1, 0.1, 0.1] }],
    };
    apiHandler = async () => manifestV1;
    fetchHandler = async (_url, opts) => {
      assert.strictEqual(opts.headers['X-MotionFarm-Request'], '1');
      return { ok: true, status: 200, arrayBuffer: async () => validBinary };
    };
    const clipV1 = {
      version: 'v1',
      metadata: { robot: 'unitree_g1_23dof' },
      poses: [[[0, 0, 1, 0, 0, 0, 1]]],
      roots: [[0, 0]],
    };
    assert.strictEqual(await rv.load(clipV1), true);
    const v1Geoms = threeMock.createdGeometries.slice();
    const v1Mats = threeMock.createdMaterials.slice();
    const v1Shadow = threeMock.createdShadowMaps[0];

    // (c) setSize only called when canvas dimensions change
    const camState = { yaw: 0.6, pitch: 0.25, zoom: 1 };
    for (let i = 0; i < 5; i++) rv.render(clipV1, 0, camState);
    assert.strictEqual(threeMock.renderers[0].setSizeCalls, 1, 'setSize must not run on every frame');
    assert.strictEqual(rv.camera.updateProjectionMatrixCalls, 1);
    canvas.clientWidth = 1024; canvas.clientHeight = 768;
    for (let i = 0; i < 3; i++) rv.render(clipV1, 0, camState);
    assert.strictEqual(threeMock.renderers[0].setSizeCalls, 2, 'setSize must run once after resize');

    // (a) 401 calls showLogin and surfaces server error
    apiHandler = async () => ({ ...manifestV1, version: 'v401' });
    fetchHandler = async () => ({ ok: false, status: 401, json: async () => ({ error: '请登录后继续' }) });
    await assert.rejects(() => rv.load({ ...clipV1, version: 'v401' }), err => err.status === 401 && err.message === '请登录后继续');
    assert.strictEqual(loginCalls, 1);

    // (a) 503 surfaces server JSON error message
    apiHandler = async () => ({ ...manifestV1, version: 'v503' });
    fetchHandler = async () => ({ ok: false, status: 503, json: async () => ({ error: 'Unitree G1 · 23 DoF 的预览资源缺失，请联系管理员恢复。' }) });
    await assert.rejects(() => rv.load({ ...clipV1, version: 'v503' }), err => err.status === 503 && err.message.includes('预览资源缺失'));

    // (b) Truncated binary throws RangeError during new mesh build -> old v1 scene MUST stay undisposed and cached intact!
    apiHandler = async () => ({
      version: 'v2-bad',
      meshes: {
        okPart: { vertex_offset: 0, vertices: 1, index_offset: 12, indices: 1 },
        badPart: { vertex_offset: 999999, vertices: 100, index_offset: 0, indices: 3 },
      },
      geoms: [{ body: 'torso', mesh: 'okPart', size: [0.1, 0.1, 0.1] }],
    });
    fetchHandler = async () => ({ ok: true, status: 200, arrayBuffer: async () => new ArrayBuffer(32) });
    const geomBeforeBad = threeMock.createdGeometries.length;
    await assert.rejects(() => rv.load({ ...clipV1, version: 'v2-bad' }), RangeError);
    assert.strictEqual(rv.version, 'v1', 'Failed build must keep previous version');
    assert.strictEqual(rv.robot, 'unitree_g1_23dof');
    assert(v1Geoms.every(g => !g.disposed), 'Old geometries must NOT be disposed when new build fails');
    assert(v1Mats.every(m => !m.disposed), 'Old materials must NOT be disposed when new build fails');
    assert.strictEqual(v1Shadow.disposed, false, 'Old shadow map must NOT be disposed when new build fails');
    assert(threeMock.createdGeometries.slice(geomBeforeBad).every(g => g.disposed), 'Partially built geometries must be disposed on rollback');

    // Successful v2 build atomically replaces and disposes v1
    apiHandler = async () => ({ ...manifestV1, version: 'v2' });
    fetchHandler = async () => ({ ok: true, status: 200, arrayBuffer: async () => validBinary });
    assert.strictEqual(await rv.load({ ...clipV1, version: 'v2' }), true);
    assert.strictEqual(rv.version, 'v2');
    assert(v1Geoms.every(g => g.disposed), 'Old v1 geometries must be disposed after v2 commits');
    assert(v1Mats.every(m => m.disposed), 'Old v1 materials must be disposed after v2 commits');
    assert.strictEqual(v1Shadow.disposed, true);

    // (d) Custom robot_* skeleton preview loads & renders Y-up -> Z-up cleanly
    const skelClip = {
      frames: 2, fps: 30, duration_s: 2 / 30,
      parents: [-1, 0], names: ['root', 'head'],
      joints: [[[1, 2, 3], [1, 3, 2]], [[0, 1, 0], [0, 2, 0]]],
      metadata: { robot: 'robot_custom1' },
    };
    assert.strictEqual(await rv.load(skelClip), true);
    assert.strictEqual(rv.mode, 'skeleton');
    rv.render(skelClip, 0, camState);
    assert.deepStrictEqual([...rv.skeleton.positions], [1, -3, 2, 1, -2, 3]);
  });

  await test('#17.9 custom.js: owner-gates retry button and clears retryParent on edit or failure', async () => {
    const elements = new Map();
    const mk = (id, tag = 'div') => { const el = new MockElement(tag, id); elements.set(id, el); return el; };
    for (const id of [
      'production', 'custom-form', 'custom-rewrite-model', 'custom-description', 'custom-count',
      'custom-duration', 'custom-submit', 'custom-notice', 'custom-history', 'custom-jobs',
      'custom-jobs-more', 'custom-results', 'custom-result-more', 'custom-result-items',
      'custom-result-label', 'custom-quota', 'custom-queue-summary', 'custom-updated', 'custom-rewrite-help',
    ]) mk(id, id === 'custom-form' ? 'form' : 'div');
    const $ = id => elements.get(id);
    const posted = [];
    let submitBehavior = 'ok';
    const jobs = [
      { id: 'job_alice', owner: 'alice', status: 'failed', done: 0, n: 2, duration: 5, description: 'alice job', prompt_mode: 'translate', rewrite_model: 'qwen-default', created: 1700000000 },
      { id: 'job_jfc', owner: 'jfc', status: 'failed', done: 0, n: 3, duration: 6, description: 'jfc job', prompt_mode: 'translate', rewrite_model: 'qwen-default', created: 1700000001 },
    ];
    let randSeq = 1;
    const ctx = {
      $,
      state: { session: 1, user: { username: 'jfc', role: 'admin' }, saving: false },
      leave: () => true,
      notice() {},
      switchPage() {},
      async selectMotion() {},
      document: { hidden: false, createElement: tag => new MockElement(tag) },
      crypto: { getRandomValues: arr => arr.fill(randSeq++) },
      AbortSignal: { timeout: () => ({}) },
      URLSearchParams,
      setInterval() {},
      api: async (url, opts) => {
        if (url === '/api/custom' && opts?.method === 'POST') {
          const body = JSON.parse(opts.body);
          posted.push(body);
          if (submitBehavior === '403') {
            const err = new Error('无权访问该作业或作业不存在');
            err.status = 403;
            throw err;
          }
          if (submitBehavior === 'timeout') throw new Error('请求超时');
          return { request_id: body.request_id };
        }
        if (url.startsWith('/api/custom')) {
          return { quota: { limited: false }, queue: { gpu_jobs: 0, preparing_jobs: 0, policy: 'FIFO' }, jobs, next_after: null };
        }
        throw new Error('Unexpected ' + url);
      },
      console, Date, Math, Number, JSON, Object, Array, Uint8Array, Error, encodeURIComponent,
    };
    vm.createContext(ctx);
    vm.runInContext(fs.readFileSync(path.join(reviewDir, 'custom.js'), 'utf8'), ctx);
    const customState = vm.runInContext('customState', ctx);
    $('production').hidden = false;

    await ctx.refreshCustom(false, true);
    const cards = $('custom-jobs').children;
    assert.strictEqual(cards.length, 2);
    assert.strictEqual(collectNodes(cards[0], n => n.tagName === 'BUTTON' && n.textContent === '以新任务重试').length, 0, 'Admin must not see retry button on another user job');
    const ownRetry = collectNodes(cards[1], n => n.tagName === 'BUTTON' && n.textContent === '以新任务重试');
    assert.strictEqual(ownRetry.length, 1, 'Viewer must see retry button on own failed job');

    // Click own retry, edit form -> retryParent must clear
    ownRetry[0].onclick();
    assert.strictEqual(customState.retryParent, 'job_jfc');
    $('custom-form').dispatch('input');
    assert.strictEqual(customState.retryParent, null, 'Form edit must clear retryParent');
    await $('custom-form').onsubmit({ preventDefault() {} });
    assert.strictEqual(posted[0].parent_request_id, undefined);

    // Click own retry, hit 403 -> retryParent & key cleared, next submit succeeds without parent_request_id
    ownRetry[0].onclick();
    submitBehavior = '403';
    await $('custom-form').onsubmit({ preventDefault() {} });
    assert.strictEqual(posted[1].parent_request_id, 'job_jfc');
    assert.strictEqual(customState.retryParent, null, '403 failure must clear retryParent');
    submitBehavior = 'ok';
    await $('custom-form').onsubmit({ preventDefault() {} });
    assert.strictEqual(posted[2].parent_request_id, undefined, 'Subsequent submit after 403 must not stay stuck');
    assert.notStrictEqual(posted[2].request_id, posted[1].request_id, '403 must not reuse rejected request_id');

    // Timeout on fresh submit preserves request_id for idempotent retry
    submitBehavior = 'timeout';
    await $('custom-form').onsubmit({ preventDefault() {} });
    submitBehavior = 'ok';
    await $('custom-form').onsubmit({ preventDefault() {} });
    assert.strictEqual(posted[4].request_id, posted[3].request_id, 'Timeout retry of identical fresh form must reuse request_id');
  });

  await test('#17.9 storage.js: handles tier==="missing" and usage.ready===false / sampled_at===null without new Date(0)', async () => {
    const elements = new Map();
    const mk = (id, tag = 'div') => { const el = new MockElement(tag, id); elements.set(id, el); return el; };
    for (const id of [
      'storage', 'show-storage', 'storage-save-policy', 'storage-days', 'storage-refresh',
      'storage-first', 'storage-next', 'storage-shards', 'storage-jobs', 'storage-summary', 'storage-capacity',
      'production', 'workspace', 'gallery', 'monitor', 'tasks',
      'show-home', 'show-review', 'show-gallery', 'show-monitor', 'show-tasks',
    ]) mk(id);
    const $ = id => elements.get(id);
    let payload = null;
    const ctx = {
      $,
      state: { session: 1, user: { username: 'jfc', role: 'admin' }, saving: false, dirty: false, request: 0 },
      leave: () => true,
      fillReview() {},
      closeRetarget() {},
      notice() {},
      document: { hidden: false, createElement: tag => new MockElement(tag) },
      AbortSignal: { timeout: () => ({}) },
      URLSearchParams,
      setInterval() {},
      api: async () => payload,
      console, Date, Math, Number, String, JSON, Object, Array, Boolean, Error, encodeURIComponent,
    };
    vm.createContext(ctx);
    vm.runInContext(fs.readFileSync(path.join(reviewDir, 'storage.js'), 'utf8'), ctx);
    $('storage').hidden = false;

    // Unready capacity (sampled_at: null) + missing/hot/cold shards
    payload = {
      days: 7,
      total_shards: 3,
      next_after: null,
      usage: { ready: false, total: null, hot: null, cold: null, exports: null, limit: 8e11, sampled_at: null, stale: true },
      items: [
        { topic: 'walk', name: '行走', shard: 0, raw_bytes: 1024, bytes: null, tier: 'missing' },
        { topic: 'walk', name: '行走', shard: 1, raw_bytes: 2048, bytes: 2048, tier: 'hot' },
        { topic: 'walk', name: '行走', shard: 2, raw_bytes: 4096, bytes: 1024, tier: 'cold' },
      ],
      jobs: [],
    };
    await ctx.refreshStorage(true);
    const summary = $('storage-summary').textContent;
    assert(summary.includes('正在统计容量'), 'Unready usage should say 正在统计容量');
    assert(!summary.includes('08:00:00') && !summary.includes('00:00:00'), 'Must not render new Date(0): ' + summary);
    assert.strictEqual($('storage-capacity').value, 0);

    const rows = $('storage-shards').children;
    assert.strictEqual(rows.length, 3);
    // Missing shard row
    assert.strictEqual(rows[0].children[1].textContent, '文件不可用');
    assert.strictEqual(collectNodes(rows[0], n => n.tagName === 'BUTTON' || n.tagName === 'A').length, 0, 'Missing shard must have no archive/export buttons');
    assert(rows[0].children[4].textContent.includes('不可用'));
    // Hot shard row (admin)
    assert.strictEqual(rows[1].children[1].textContent, '热 · 直接读取');
    assert.strictEqual(collectNodes(rows[1], n => n.tagName === 'BUTTON').length, 2);
    // Cold shard row
    assert.strictEqual(rows[2].children[1].textContent, '冷 · 按需解压');
    assert.strictEqual(collectNodes(rows[2], n => n.tagName === 'A').length, 1);
  });

  await test('#17.9 preview-worker.js: accepts 3600x128 binary (~5.53 MB) and rejects >6 MB', async () => {
    const messages = [];
    const ctx = {
      self: { postMessage: msg => messages.push(msg) },
      ArrayBuffer, Uint8Array, DataView, Float32Array, TextDecoder, JSON, Number, Array, Error,
    };
    vm.createContext(ctx);
    vm.runInContext(fs.readFileSync(path.join(reviewDir, 'preview-worker.js'), 'utf8'), ctx);

    const maxValid = makeBinaryPreview(3600, 128);
    assert(maxValid.byteLength > 4000000 && maxValid.byteLength < 6000000);
    ctx.self.onmessage({ data: maxValid });
    const res1 = messages.pop();
    assert.strictEqual(res1.error, undefined, '3600x128 preview must decode cleanly: ' + res1.error);
    assert.strictEqual(res1.meta.frames, 3600);
    assert.strictEqual(res1.meta.joint_count, 128);
    const floats = new Float32Array(res1.buffer);
    assert.strictEqual(floats[0], 1.25);
    assert.strictEqual(floats[floats.length - 1], -2.5);

    const tooLarge = new ArrayBuffer(6000001);
    ctx.self.onmessage({ data: tooLarge });
    const res2 = messages.pop();
    assert.strictEqual(res2.error, '预览数据长度错误');
  });

  console.log(JSON.stringify({ root, tests: passed.length, passed }, null, 2));
})().catch(err => {
  console.error(err);
  process.exit(1);
});
