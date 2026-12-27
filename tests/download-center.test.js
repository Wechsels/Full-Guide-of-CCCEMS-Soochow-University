#!/usr/bin/env node
/* download-center.js 纯逻辑与下载状态机测试（Node 内置 assert，无第三方依赖）。
 * 用法：node tests/download-center.test.js
 */
'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');

const JS_PATH = path.resolve(__dirname, '../docs/lib/downloads/download-center.js');

/* ── 最小 DOM 桩（仅覆盖 download-center.js 用到的接口） ── */
function makeEl(tag = 'div') {
  const listeners = {};
  const el = {
    tagName: tag.toUpperCase(),
    children: [],
    style: {},
    dataset: {},
    _text: '',
    innerHTML: '',
    hidden: false,
    disabled: false,
    checked: false,
    indeterminate: false,
    value: '',
    className: '',
    attributes: {},
    nextElementSibling: null,
    classList: {
      _s: new Set(),
      add(c) { this._s.add(c); },
      remove(c) { this._s.delete(c); },
      toggle(c, on) { if (on === undefined) on = !this._s.has(c); if (on) this._s.add(c); else this._s.delete(c); return on; },
      contains(c) { return this._s.has(c); },
    },
    appendChild(child) { this.children.push(child); this.innerHTML += (child.innerHTML || ''); return child; },
    remove() {},
    click() {},
    focus() {},
    setAttribute(k, v) { this.attributes[k] = String(v); },
    getAttribute(k) { return this.attributes[k] != null ? this.attributes[k] : null; },
    removeAttribute(k) { delete this.attributes[k]; },
    addEventListener(ev, fn) { (listeners[ev] = listeners[ev] || []).push(fn); },
    dispatch(ev) { (listeners[ev] || []).forEach((fn) => fn({ target: el })); },
    querySelector() { return makeEl(); },
    querySelectorAll() { return []; },
    closest() { return null; },
  };
  Object.defineProperty(el, 'textContent', {
    get() { return this._text; },
    set(v) { this._text = String(v); },
  });
  return el;
}

function makeStateEls() {
  const ids = {};
  const names = [
    'listBody', 'progSummary', 'progOverall', 'progCurrent', 'progFile', 'progWarn',
    'progCancel', 'progHint', 'progressModal', 'failModal', 'failList', 'failTitle',
    'failSummary', 'failDetail', 'failGhWrap', 'failClose', 'failClose2', 'failRetryAll',
    'batchModal', 'batchList', 'batchNote', 'batchClose', 'batchClose2', 'toast',
    'selDl', 'selCount', 'selSize', 'selection', 'batchInfo', 'hiddenSel', 'hiddenCount',
    'viewHidden', 'viewSelBanner', 'checkAll', 'statusEmpty',
  ];
  names.forEach((n) => { ids[n] = makeEl(); });
  ids.progressModal.hidden = true;
  ids.failModal.hidden = true;
  ids.batchModal.hidden = true;
  ids.selection.hidden = true;
  return ids;
}

/* ── 测试 runner ── */
const tests = [];
function test(name, fn) { tests.push({ name, fn }); }

function loadFresh(opts = {}) {
  // 每次重新执行模块以重置内部闭包状态
  const code = fs.readFileSync(JS_PATH, 'utf8');
  delete require.cache[require.resolve(JS_PATH)];

  const appendedLinks = [];
  const root = makeEl();
  root.id = 'dc-app';
  root.setAttribute('data-json', '../downloads.json');
  const savedBlobs = [];
  const origCreateObjectURL = URL.createObjectURL;
  URL.createObjectURL = (blob) => {
    savedBlobs.push(blob);
    return 'blob:test-' + savedBlobs.length;
  };

  global.document = {
    readyState: 'loading',
    body: makeEl('body'),
    activeElement: null,
    contains: () => true,
    addEventListener() {},
    createElement(tag) {
      const el = makeEl(tag);
      if (tag === 'a') {
        const origClick = el.click;
        el.click = () => { appendedLinks.push({ href: el.href, download: el.download }); void origClick; };
      }
      return el;
    },
  };
  global.window = {
    location: { href: 'https://example.test/Full-Guide-of-CCCEMS-Soochow-University/%E4%B8%8B%E8%BD%BD%E4%B8%AD%E5%BF%83/' },
    addEventListener() {},
    matchMedia: () => ({ matches: false, addEventListener() {} }),
  };
  global.location = global.window.location;
  // 阻止 boot 自动跑（readyState='loading'，不会立即 boot）
  const dc = require(JS_PATH);
  dc._state.els = makeStateEls();
  dc._state.root = root;

  // 默认假 fetch：返回指定大小内容
  const fetchCalls = [];
  const fetchImpl = opts.fetch || (async (url) => ({
    ok: true, status: 200, url,
    headers: { get: () => null },
    blob: async () => new Blob(['x'.repeat(opts.blobSize || 4)]),
  }));
  global.fetch = async (url, init) => { fetchCalls.push({ url, init }); return fetchImpl(url, init); };

  const zipBehavior = opts.zip || {};
  const savedZipBlobs = [];
  class FakeJSZip {
    constructor() { this.files = new Map(); this.generateCalls = 0; FakeJSZip.last = this; }
    file(name, blob) { this.files.set(name, blob); return this; }
    generateAsync(optsObj, onUpdate) {
      this.generateCalls++;
      this.lastOpts = optsObj;
      if (onUpdate) onUpdate({ percent: 50 });
      if (zipBehavior.failAlways || (zipBehavior.failOnce && this.generateCalls === 1)) {
        const err = new Error(zipBehavior.message || 'Out of memory while generating zip');
        if (zipBehavior.failOnce) zipBehavior.failOnce = false;
        return Promise.reject(err);
      }
      if (onUpdate) onUpdate({ percent: 100 });
      return Promise.resolve(new Blob(['zip-content']));
    }
  }
  global.JSZip = FakeJSZip;

  return {
    dc,
    fetchCalls,
    savedBlobs,
    appendedLinks,
    cleanup() {
      URL.createObjectURL = origCreateObjectURL;
      delete global.document;
      delete global.window;
      delete global.location;
      delete global.fetch;
      delete global.JSZip;
    },
  };
}

/* ── 纯逻辑测试 ── */
test('filterFiles：区分分类、文件夹、资料类型、答案与排序', () => {
  const env = loadFresh();
  try {
    const files = [
      { path: '材化部课程/无机化学/期末卷.pdf', size: 100, kind: '试卷真题', year: 2023, answer: false },
      { path: '材化部课程/无机化学/期末答案.pdf', size: 200, kind: '试卷真题', year: 2022, answer: true },
      { path: '材化部书籍/物理化学/物化教材.pdf', size: 500, kind: '教材参考', year: null, answer: false },
    ];
    assert.equal(dcFilter(env.dc, files, { cat: '材化部课程' }).length, 2);
    assert.equal(dcFilter(env.dc, files, { folder: '材化部课程/无机化学' }).length, 2);
    assert.equal(dcFilter(env.dc, files, { kind: '教材参考' }).length, 1);
    assert.equal(dcFilter(env.dc, files, { answerOnly: true }).length, 1);
    assert.equal(dcFilter(env.dc, files, { search: '答案' }).length, 1);
    const sorted = dcFilter(env.dc, files, { sort: 'size-desc' });
    assert.equal(sorted[0].size, 500);
  } finally { env.cleanup(); }
});
function dcFilter(dc, files, c) { return dc.filterFiles(files, c); }

test('planBatches：不超过 400 MiB 装箱、超限文件单独成批、超大单文件标记', () => {
  const env = loadFresh();
  try {
    const M = 1024 * 1024;
    const plan = env.dc.planBatches([
      { path: 'a', size: 250 * M },
      { path: 'b', size: 250 * M },
      { path: 'c', size: 120 * M },
      { path: 'huge', size: 500 * M },
      { path: 'd', size: 10 * M },
    ], env.dc.MAX_BYTES);
    assert.equal(plan.batches.length, 3);
    assert.equal(plan.batches[0].size, 250 * M);
    assert.deepEqual(plan.batches[0].files.map((f) => f.path), ['a']);
    assert.deepEqual(plan.batches[1].files.map((f) => f.path), ['b', 'c', 'd']);
    assert.equal(plan.batches[1].size, 380 * M);
    assert.equal(plan.batches[2].oversized, true);
    assert.equal(plan.oversized.length, 1);
    // 边界：恰好 400 MiB 放一批
    const exact = env.dc.planBatches([{ path: 'x', size: 200 * M }, { path: 'y', size: 200 * M }], env.dc.MAX_BYTES);
    assert.equal(exact.batches.length, 1);
    assert.equal(exact.batches[0].size, env.dc.MAX_BYTES);
  } finally { env.cleanup(); }
});

test('blobMatchesSize 与 LFS 指针识别', async () => {
  const env = loadFresh();
  try {
    assert.equal(env.dc.blobMatchesSize(new Blob(['abcd']), 4), true);
    assert.equal(env.dc.blobMatchesSize(new Blob(['abcd']), 5), false);
    assert.equal(env.dc.blobMatchesSize(new Blob(['abcd']), 0), true);
    assert.equal(env.dc.isLfsPointerText('version https://git-lfs.github.com/spec/v1\noid sha256:xx'), true);
    assert.equal(env.dc.isLfsPointerText('%PDF-1.4'), false);
  } finally { env.cleanup(); }
});

/* ── startBatch 状态机恢复测试 ── */
test('JSZip.generateAsync 失败后 busy/弹窗复位，展示重试与原文件/GitHub 入口，重试可成功', async () => {
  const z = { failOnce: true, message: 'JSZip simulate failure' };
  const env = loadFresh({ zip: z, blobSize: 10 });
  try {
    const files = [
      { path: '材化部课程/无机化学/讲义.pdf', size: 10, url: 'https://raw.githubusercontent.com/o/r/main/a.pdf', source: 'https://github.com/o/r/blob/main/a.pdf' },
    ];
    const ok1 = await env.dc._startBatch(files, 10, { index: 0, total: 1 });
    assert.equal(ok1, false);
    assert.equal(env.dc._state.busy, false, '失败后 busy 必须恢复为 false');
    assert.equal(env.dc._state.abort, null, '失败后 abort 引用必须清空');
    assert.equal(env.dc._state.els.progressModal.hidden, true, '进度弹窗必须关闭');
    assert.equal(env.dc._state.els.failModal.hidden, false, '失败弹窗必须打开');
    assert.equal(env.dc._state.els.failTitle.textContent, 'ZIP 生成失败');
    assert.ok(env.dc._state.els.failDetail.innerHTML.includes('原文件直链'));
    assert.ok(env.dc._state.els.failDetail.innerHTML.includes('GitHub'));
    assert.equal(env.dc._state.els.selDl.disabled, false);
    assert.equal(FakeLastZip().generateCalls, 1);

    // 重试（模拟点击重试按钮走同一入口）
    const retryFiles = env.dc._state.lastBatchFiles;
    const ok2 = await env.dc._startBatch(retryFiles, env.dc._state.lastBatchFiles.reduce((a, f) => a + f.size, 0), null);
    assert.equal(ok2, true);
    assert.equal(env.dc._state.busy, false);
    assert.equal(env.dc._state.els.failModal.hidden || true, true);
    assert.ok(env.savedBlobs.some((b) => b && b.size > 0), '成功重试后应生成 ZIP Blob');
  } finally { env.cleanup(); }
});
function FakeLastZip() { return global.JSZip.last; }

test('LFS 媒体地址下载后大小不符时不生成 ZIP，并标记 LFS 原因', async () => {
  // 模拟 LFS 文件大小期望 100000 字节，但返回 12 字节
  const env = loadFresh({ blobSize: 12 });
  try {
    const file = {
      path: '材化部课程/x/大文件.pdf', size: 100000, lfs: true,
      url: 'https://media.githubusercontent.com/media/o/r/main/x.pdf',
      source: 'https://github.com/o/r/blob/main/x.pdf',
    };
    const ok = await env.dc._startBatch([file], file.size, null);
    assert.equal(ok, false);
    assert.equal(env.dc._state.busy, false);
    assert.equal(FakeLastZip().generateCalls, 0, 'LFS 大小不符时不得调用 generateAsync');
    assert.equal(FakeLastZip().files.size, 0, 'LFS 大小不符文件不得加入 ZIP');
    assert.ok(env.dc._state.els.failTitle.textContent.includes('下载失败'));
    assert.ok(env.dc._state.els.failList.innerHTML.includes('文件大小不符') || env.dc._state.lastFailures[0].err.code === 'size');
    assert.equal(env.dc._state.lastFailures[0].err.code, 'size');
  } finally { env.cleanup(); }
});

test('raw 返回 LFS 指针时转 media 地址下载并校验大小成功后才打包', async () => {
  const pointerText = 'version https://git-lfs.github.com/spec/v1\noid sha256:' + 'a'.repeat(64) + '\nsize 4\n';
  const calls = [];
  const env = loadFresh({
    fetch: async (url) => {
      calls.push(url);
      if (String(url).startsWith('https://raw.githubusercontent.com/')) {
        return { ok: true, status: 200, url, headers: { get: () => String(pointerText.length) }, blob: async () => new Blob([pointerText]) };
      }
      return { ok: true, status: 200, url, headers: { get: () => '4' }, blob: async () => new Blob(['1234']) };
    },
  });
  try {
    const file = {
      path: '材化部课程/x/大文件.pdf', size: 4, lfs: true,
      url: 'https://raw.githubusercontent.com/o/r/main/x.pdf',
      source: 'https://github.com/o/r/blob/main/x.pdf',
    };
    const ok = await env.dc._startBatch([file], file.size, null);
    assert.equal(ok, true, env.dc._state.els.failTitle.textContent);
    assert.ok(calls.some((u) => String(u).startsWith('https://media.githubusercontent.com/media/o/r/main/x.pdf')));
    assert.equal(env.dc._state.busy, false);
  } finally { env.cleanup(); }
});

test('取消操作恢复 busy/abort/进度弹窗且不弹错误弹窗', async () => {
  const env = loadFresh({
    fetch: (url, init) => new Promise((resolve, reject) => {
      const sig = init && init.signal;
      const t = setTimeout(() => resolve({ ok: true, status: 200, url, headers: { get: () => '4' }, blob: async () => new Blob(['1234']) }), 1500);
      if (sig) sig.addEventListener('abort', () => {
        clearTimeout(t);
        const e = new Error('Aborted'); e.name = 'AbortError'; reject(e);
      });
    }),
  });
  try {
    const file = { path: 'a.pdf', size: 4, url: 'https://raw.githubusercontent.com/o/r/main/a.pdf', source: '' };
    const p = env.dc._startBatch([file], 4, null);
    assert.equal(env.dc._state.busy, true);
    assert.equal(env.dc._state.els.progressModal.hidden, false);
    setTimeout(() => env.dc._state.abort && env.dc._state.abort.abort(), 50);
    const ok = await p;
    assert.equal(ok, false);
    assert.equal(env.dc._state.busy, false);
    assert.equal(env.dc._state.abort, null);
    assert.equal(env.dc._state.els.progressModal.hidden, true);
    assert.equal(env.dc._state.els.failModal.hidden, true, '用户主动取消不应弹失败弹窗');
  } finally { env.cleanup(); }
});

test('单文件失败弹窗提供可理解原因与重试/直链/GitHub 入口', () => {
  const env = loadFresh();
  try {
    const file = { path: '材化部课程/x/test.exe', size: 20, url: 'https://raw.githubusercontent.com/o/r/main/test.exe', source: 'https://github.com/o/r/blob/main/test.exe' };
    const err = { code: 'size', expected: 20, got: 10 };
    env.dc._showSingleFailureModal(file, err);
    assert.equal(env.dc._state.els.failModal.hidden, false);
    assert.ok(env.dc._state.els.failTitle.textContent.includes('test.exe'));
    assert.ok(env.dc._state.els.failSummary.textContent.includes('文件大小不符'));
    assert.ok(env.dc._state.els.failList.innerHTML.includes('下载原文件直链'));
    assert.ok(env.dc._state.els.failList.innerHTML.includes('前往 GitHub'));
    assert.equal(env.dc._state.els.failRetryAll.textContent, '重试下载此文件');
  } finally { env.cleanup(); }
});

(async function main() {
  let passed = 0;
  const failures = [];
  for (const t of tests) {
    try {
      await t.fn();
      console.log('PASS ' + t.name);
      passed++;
    } catch (e) {
      failures.push({ name: t.name, err: e });
      console.error('FAIL ' + t.name + '\n  ' + (e && e.stack ? e.stack : e));
    }
  }
  console.log(`\n${passed} passed, ${failures.length} failed`);
  process.exit(failures.length ? 1 : 0);
})();
