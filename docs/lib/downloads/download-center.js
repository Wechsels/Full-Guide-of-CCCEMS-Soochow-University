/*!
 * 下载中心前端 —— 苏大材化完全指南（vanilla JS，无构建，无外部运行时依赖）
 *
 * 功能：按分类/文件夹/资料类型筛选、答案过滤、排序、多选（跨筛选保留并提示隐藏选择）、
 *       原文件单独下载（附直链与 GitHub 备用入口）、浏览器端 ZIP 打包、超 400 MiB 自动分批逐批下载。
 * 依赖：JSZip（本地 vendored，见 jszip.min.js，MIT/GPLv3 双许可）。
 * 数据：site/downloads.json，结构 {"files":[{"path","size","url","source","lfs","kind","year","answer","risk"}]}。
 *       path 相对 docs；url 为可跨域 fetch 的绝对地址（LFS 为 media 地址）；source 为 GitHub blob 绝对地址。
 *
 * 页面支持 ?path=材化部课程/无机化学 目录预筛；清单固定从同站 ../downloads.json 获取。
 */
(function () {
  'use strict';

  var CHUNK = 300;                      // 列表每次渲染条数
  var FETCH_TIMEOUT = 60000;            // 单次请求超时（毫秒）
  var MAX_RETRIES = 1;                  // 瞬时错误自动重试次数
  var WARN_BYTES = 150 * 1024 * 1024;   // 打包前警告阈值
  var MAX_BYTES = 400 * 1024 * 1024;    // 单批 ZIP 硬上限（400 MiB，约 419.4 MB）
  var DIRECT_DL_BYTES = 80 * 1024 * 1024; // 超过 80 MiB 的单文件优先走浏览器原生直链，减少 Blob 内存压力
  var MAX_FILE_BYTES_IN_ZIP_HINT = '单批 ZIP 硬上限 400 MiB（约 419 MB），超限内容会自动预分为多批';
  // 与 hooks/downloads.py 的 CATEGORY_DIRS 顺序保持一致
  var PREFERRED_CATS = ['材化部课程', '材化部学习', '材化部书籍', '材化部资料'];
  var MATERIAL_KINDS = ['试卷真题', '复习笔记', '课件', '习题作业', '教材参考', '实验报告', '压缩/安装包', '其他'];

  var collator = (typeof Intl !== 'undefined' && Intl.Collator)
    ? new Intl.Collator('zh-Hans-CN', { numeric: true, sensitivity: 'base' })
    : { compare: function (a, b) { return a < b ? -1 : a > b ? 1 : 0; } };

  /* ── 图标 ──────────────────────────────────────────── */
  var svgCheck = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M5 13l4 4L19 7"/></svg>';
  var svgDash = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3.5" stroke-linecap="round" aria-hidden="true"><path d="M5 12h14"/></svg>';
  var svgSearch = '<svg class="dc-ico-search" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" aria-hidden="true"><circle cx="11" cy="11" r="7"/><path d="M21 21l-4.3-4.3"/></svg>';
  var svgGithub = '<svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><path d="M12 .5C5.65.5.5 5.65.5 12c0 5.08 3.29 9.39 7.86 10.91.58.11.79-.25.79-.56 0-.28-.01-1.02-.02-2-3.2.7-3.88-1.54-3.88-1.54-.52-1.33-1.28-1.68-1.28-1.68-1.04-.71.08-.7.08-.7 1.15.08 1.76 1.18 1.76 1.18 1.03 1.76 2.7 1.25 3.35.96.1-.75.4-1.25.72-1.54-2.55-.29-5.24-1.28-5.24-5.69 0-1.26.45-2.28 1.18-3.09-.12-.29-.51-1.46.11-3.05 0 0 .97-.31 3.17 1.18a11 11 0 0 1 5.78 0c2.2-1.49 3.17-1.18 3.17-1.18.62 1.59.23 2.76.11 3.05.74.81 1.18 1.83 1.18 3.09 0 4.42-2.7 5.39-5.26 5.68.41.36.78 1.06.78 2.14 0 1.54-.01 2.78-.01 3.16 0 .31.2.68.8.56A10.52 10.52 0 0 0 23.5 12C23.5 5.65 18.35.5 12 .5z"/></svg>';

  /* ── 小工具 ────────────────────────────────────────── */
  function esc(s) {
    return String(s == null ? '' : s).replace(/[&<>"']/g, function (c) {
      return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c];
    });
  }
  function basename(p) { var s = p.split('/'); return s[s.length - 1]; }
  function dirOf(p) { var i = p.lastIndexOf('/'); return i >= 0 ? p.slice(0, i) : ''; }
  function topSegment(p) { var i = p.indexOf('/'); return i >= 0 ? p.slice(0, i) : p; }
  function shortCat(c) { return c.indexOf('材化部') === 0 ? c.slice(3) : c; }
  function extOf(p) {
    var b = basename(p); var i = b.lastIndexOf('.');
    return i > 0 ? b.slice(i + 1).toLowerCase() : '';
  }
  function fmtBytes(n) {
    if (n == null || isNaN(n) || n < 0) return '—';
    if (n === 0) return '0 B';
    var u = ['B', 'KB', 'MB', 'GB', 'TB']; var v = n; var i = 0;
    while (v >= 1024 && i < u.length - 1) { v /= 1024; i++; }
    return (v >= 100 || i === 0 ? Math.round(v) : v.toFixed(1)) + ' ' + u[i];
  }
  function iconFor(ext) {
    if (ext === 'pdf') return { label: 'PDF', cls: 'dc-ico--pdf' };
    if (['doc', 'docx', 'dotx', 'rtf'].indexOf(ext) >= 0) return { label: 'DOC', cls: 'dc-ico--doc' };
    if (['ppt', 'pptx'].indexOf(ext) >= 0) return { label: 'PPT', cls: 'dc-ico--ppt' };
    if (['xls', 'xlsx'].indexOf(ext) >= 0) return { label: 'XLS', cls: 'dc-ico--xls' };
    if (['jpg', 'jpeg', 'png', 'gif', 'tif', 'tiff', 'psd', 'bmp', 'svg', 'webp'].indexOf(ext) >= 0) return { label: 'IMG', cls: 'dc-ico--img' };
    if (['mp3', 'm4a', 'wma', 'wav', 'aac', 'flac', 'ogg'].indexOf(ext) >= 0) return { label: 'AUD', cls: 'dc-ico--aud' };
    if (['mp4', 'wmv', 'avi', 'mov', 'mkv', 'flv', 'webm'].indexOf(ext) >= 0) return { label: 'VID', cls: 'dc-ico--vid' };
    if (['rar', 'zip', '7z', 'z01', 'z02', 'z03', 'gz', 'tar'].indexOf(ext) >= 0) return { label: 'ZIP', cls: 'dc-ico--arc' };
    if (ext === 'exe') return { label: 'EXE', cls: 'dc-ico--exe' };
    if (['txt', 'md', 'py', 'cfg', 'json', 'yml', 'yaml'].indexOf(ext) >= 0) return { label: 'TXT', cls: 'dc-ico--txt' };
    return { label: ext ? ext.slice(0, 4).toUpperCase() : 'FILE', cls: 'dc-ico--file' };
  }
  function debounce(fn, ms) {
    var t; return function () { var a = arguments, s = this; clearTimeout(t); t = setTimeout(function () { fn.apply(s, a); }, ms); };
  }

  /* ── 纯函数：筛选、自动分批、单文件大小校验（可独立测试） ── */
  function filterFiles(files, criteria) {
    var c = criteria || {};
    var q = (c.search || '').trim().toLowerCase();
    var cat = c.cat || '';
    var folder = c.folder || '';
    var kind = c.kind || '';
    var answerOnly = !!c.answerOnly;
    var onlySelected = c.onlySelected || null; // Set of paths（可选）
    var sort = c.sort || 'path';
    var out = files.filter(function (f) {
      if (onlySelected && !onlySelected.has(f.path)) return false;
      if (cat && topSegment(f.path) !== cat) return false;
      if (folder && !(f.path === folder || f.path.indexOf(folder + '/') === 0)) return false;
      if (kind && (f.kind || '其他') !== kind) return false;
      if (answerOnly && !f.answer) return false;
      if (q && f.path.toLowerCase().indexOf(q) === -1) return false;
      return true;
    });
    out.sort(function (a, b) {
      if (sort === 'size-desc') return (b.size || 0) - (a.size || 0) || collator.compare(a.path, b.path);
      if (sort === 'size-asc') return (a.size || 0) - (b.size || 0) || collator.compare(a.path, b.path);
      if (sort === 'year-desc') return (b.year || 0) - (a.year || 0) || collator.compare(a.path, b.path);
      return collator.compare(a.path, b.path);
    });
    return out;
  }

  // 贪心按顺序装箱：普通文件先装满批次，超过上限的单文件单独排在最后（避免把后续普通文件切散）
  function planBatches(files, maxBytes) {
    var limit = (maxBytes && maxBytes > 0) ? maxBytes : MAX_BYTES;
    var normalBatches = [];
    var overBatches = [];
    var oversized = [];
    var cur = { files: [], size: 0 };
    var totalSize = 0;
    files.forEach(function (f) {
      var s = Math.max(0, f.size || 0);
      totalSize += s;
      if (s > limit) {
        oversized.push(f);
        overBatches.push({ files: [f], size: s, oversized: true });
        return;
      }
      if (cur.files.length && cur.size + s > limit) {
        normalBatches.push(cur);
        cur = { files: [], size: 0 };
      }
      cur.files.push(f);
      cur.size += s;
    });
    if (cur.files.length) normalBatches.push(cur);
    var batches = normalBatches.concat(overBatches);
    return { batches: batches, oversized: oversized, totalSize: totalSize, totalCount: files.length };
  }

  function isLfsPointerText(head) {
    return /git-lfs\.github\.com\/spec|^version https?:\/\/git-lfs/i.test(head || '');
  }

  // 校验已下载 Blob 大小与指针状态；不符时返回 false（由调用方抛出具体错误）
  function blobMatchesSize(blob, expectedSize) {
    if (!expectedSize || expectedSize <= 0) return true;
    return !!(blob && blob.size === expectedSize);
  }

  /* ── 状态 ──────────────────────────────────────────── */
  var state = {
    root: null, els: {},
    files: [], byPath: new Map(), list: [],
    selected: new Set(),
    cat: '', folder: '', search: '', kind: '', answerOnly: false, sort: 'path',
    viewSelectedOnly: false,
    expandedPaths: new Set(),
    jsonUrl: '', loaded: false, busy: false,
    abort: null, lastFailures: [], lastBatchFiles: [], lastBatchMeta: null,
    lastFocus: null, batchPlan: null
  };

  /* ── 安全校验：仅同源清单、仅安全协议、拒绝路径穿越 ───── */
  var LOOPBACK_HOSTS = { 'localhost': 1, '127.0.0.1': 1, '[::1]': 1, '::1': 1 };

  function isSafeSourceUrl(raw) {
    try {
      var u = new URL(raw);
      if (u.username || u.password) return false;
      if (u.protocol === 'https:') return true;
      if (u.protocol === 'http:' && LOOPBACK_HOSTS[u.hostname]) return true;
      return false;
    } catch (e) { return false; }
  }

  function isSafeRelPath(raw) {
    if (typeof raw !== 'string' || !raw || raw.length > 1024) return false;
    if (/[\u0000-\u001f\u007f\\]/.test(raw)) return false;
    if (raw.charAt(0) === '/') return false;
    var segs = raw.split('/');
    for (var i = 0; i < segs.length; i++) {
      var s = segs[i];
      if (!s || s === '.' || s === '..') return false;
      if (/^[A-Za-z]:$/.test(s)) return false;
    }
    return true;
  }

  function resolveJsonUrl(root) {
    var fallback = new URL('../downloads.json', window.location.href).href;
    try {
      var attr = root.getAttribute('data-json');
      if (!attr) return fallback;
      var u = new URL(attr, document.baseURI || window.location.href);
      if (u.origin === window.location.origin) return u.href;
    } catch (e) {}
    return fallback;
  }

  /* ── 骨架：筛选器、统计、选择栏、文件列表都在最前面 ────── */
  var SKELETON = '' +
    '<div class="dc-toolbar" aria-label="筛选与搜索">' +
    '  <div class="dc-cats" role="group" aria-label="按分类筛选"></div>' +
    '  <div class="dc-toolbar-row">' +
    '    <div class="dc-search-wrap">' + svgSearch +
    '      <input class="dc-search" type="search" placeholder="搜索文件名或路径…" aria-label="搜索文件名或路径">' +
    '      <button class="dc-search-clear" type="button" aria-label="清除搜索">✕</button>' +
    '    </div>' +
    '    <div class="dc-folder-wrap">' +
    '      <select class="dc-folder" aria-label="按文件夹筛选"></select>' +
    '    </div>' +
    '    <div class="dc-kind-wrap">' +
    '      <select class="dc-kind" aria-label="按资料类型筛选"></select>' +
    '    </div>' +
    '    <label class="dc-answer-filter"><input type="checkbox" class="dc-answer-only"> 含答案/解析</label>' +
    '    <div class="dc-sort-wrap">' +
    '      <select class="dc-sort" aria-label="排序方式">' +
    '        <option value="path">按路径排序</option>' +
    '        <option value="size-desc">按大小：从大到小</option>' +
    '        <option value="size-asc">按大小：从小到大</option>' +
    '        <option value="year-desc">按年份：从新到旧</option>' +
    '      </select>' +
    '    </div>' +
    '    <button class="dc-btn dc-btn-ghost dc-btn-sm dc-reset" type="button">清空筛选</button>' +
    '  </div>' +
    '  <div class="dc-stats" aria-live="polite">' +
    '    全部文件 <b class="dc-total-count">0</b> 个 · 当前筛选 <b class="dc-filtered-count">0</b> 个 · 已渲染 <b class="dc-rendered-count">0</b> 个' +
    '  </div>' +
    '</div>' +
    '<div class="dc-selection" hidden aria-label="已选文件操作">' +
    '  <div class="dc-sel-row">' +
    '    <span class="dc-sel-info">已选 <b class="dc-sel-count">0</b> 个文件 · 共 <b class="dc-sel-size">0 B</b></span>' +
    '    <div class="dc-sel-actions">' +
    '      <button class="dc-btn dc-btn-sm dc-sel-all" type="button">全选当前</button>' +
    '      <button class="dc-btn dc-btn-sm dc-btn-ghost dc-sel-clear" type="button">清空选择</button>' +
    '      <button class="dc-btn dc-btn-sm dc-btn-primary dc-sel-dl" type="button">打包下载 (ZIP)</button>' +
    '    </div>' +
    '  </div>' +
    '  <div class="dc-batch-info dc-sel-batch-info" hidden></div>' +
    '  <div class="dc-hidden-sel" hidden>' +
    '    <span>当前结果外还有 <b class="dc-hidden-count">0</b> 个已选文件</span>' +
    '    <button class="dc-link-btn dc-view-hidden" type="button">查看已选</button>' +
    '    <button class="dc-link-btn dc-clear-hidden" type="button">清空选择</button>' +
    '  </div>' +
    '  <div class="dc-view-sel-banner" hidden>正在仅显示已选文件 <button class="dc-link-btn dc-back-filter" type="button">返回当前筛选</button></div>' +
    '</div>' +
    '<div class="dc-list" role="group" aria-label="文件列表">' +
    '  <div class="dc-list-head">' +
    '    <label class="dc-cb"><input type="checkbox" class="dc-check dc-check-all" aria-label="全选当前筛选结果"><span class="dc-checkbox">' + svgCheck + '</span></label>' +
    '    <div class="dc-col-file">文件</div>' +
    '    <div class="dc-col-size">大小</div>' +
    '    <div class="dc-col-act">操作</div>' +
    '  </div>' +
    '  <div class="dc-list-body" role="list"></div>' +
    '</div>' +
    '<div class="dc-status dc-status-loading"><div class="dc-spinner"></div><span>正在加载文件列表…</span></div>' +
    '<div class="dc-status dc-status-error" hidden></div>' +
    '<div class="dc-status dc-status-empty" hidden>没有符合条件的文件，试试「清空筛选」。</div>' +
    '<div class="dc-more-wrap" hidden><button class="dc-btn dc-more" type="button">加载更多</button></div>' +
    '<div class="dc-overlay dc-progress-modal" hidden>' +
    '  <div class="dc-dialog" role="dialog" aria-modal="true" aria-labelledby="dc-prog-title">' +
    '    <div class="dc-dlg-head"><h3 id="dc-prog-title">批量下载</h3></div>' +
    '    <div class="dc-dlg-body">' +
    '      <div class="dc-progress-text dc-prog-summary">准备中…</div>' +
    '      <div class="dc-progress"><div class="dc-progress-bar dc-prog-overall"></div></div>' +
    '      <div class="dc-current-file dc-prog-file"></div>' +
    '      <div class="dc-progress"><div class="dc-progress-bar dc-prog-current"></div></div>' +
    '      <p class="dc-note dc-prog-warn" hidden>总大小较大，生成 ZIP 可能耗时并占用较多内存，建议按文件夹分批下载。</p>' +
    '    </div>' +
    '    <div class="dc-dlg-foot"><span class="dc-dlg-hint dc-prog-hint" aria-live="polite"></span><button class="dc-btn dc-prog-cancel" type="button">取消</button></div>' +
    '  </div>' +
    '</div>' +
    '<div class="dc-overlay dc-fail-modal" hidden>' +
    '  <div class="dc-dialog" role="dialog" aria-modal="true" aria-labelledby="dc-fail-title">' +
    '    <div class="dc-dlg-head"><h3 id="dc-fail-title">部分文件下载失败</h3><button class="dc-dlg-close dc-fail-close" type="button" aria-label="关闭弹窗">✕</button></div>' +
    '    <div class="dc-dlg-body">' +
    '      <p class="dc-note dc-note--danger dc-fail-summary">本次未生成 ZIP。</p>' +
    '      <div class="dc-fail-detail" hidden></div>' +
    '      <ul class="dc-fail-list"></ul>' +
    '      <p class="dc-note dc-fail-gh-wrap"><a class="dc-fail-gh-folder" href="https://github.com/Wechsels/Full-Guide-of-CCCEMS-Soochow-University/tree/main/docs" target="_blank" rel="noopener noreferrer">在 GitHub 文件夹中浏览/下载（备用入口）↗</a></p>' +
    '    </div>' +
    '    <div class="dc-dlg-foot"><button class="dc-btn dc-btn-primary dc-fail-retry-all" type="button">重试完整批次</button><button class="dc-btn dc-btn-ghost dc-fail-close2" type="button">关闭</button></div>' +
    '  </div>' +
    '</div>' +
    '<div class="dc-overlay dc-batch-modal" hidden>' +
    '  <div class="dc-dialog dc-batch-dialog" role="dialog" aria-modal="true" aria-labelledby="dc-batch-title">' +
    '    <div class="dc-dlg-head"><h3 id="dc-batch-title">分批下载计划</h3><button class="dc-dlg-close dc-batch-close" type="button" aria-label="关闭弹窗">✕</button></div>' +
    '    <div class="dc-dlg-body">' +
    '      <p class="dc-note dc-batch-note"></p>' +
    '      <ul class="dc-batch-list"></ul>' +
    '    </div>' +
    '    <div class="dc-dlg-foot"><span class="dc-dlg-hint">每批单独生成 ZIP，不合并超出上限</span><button class="dc-btn dc-btn-ghost dc-batch-close2" type="button">完成</button></div>' +
    '  </div>' +
    '</div>' +
    '<div class="dc-toast" role="status" aria-live="polite"></div>';

  /* ── 下载核心 ──────────────────────────────────────── */
  function toMediaUrl(url) {
    try {
      var u = new URL(url);
      if (u.hostname === 'raw.githubusercontent.com') {
        var parts = u.pathname.split('/').filter(Boolean);
        if (parts.length >= 3) {
          u.hostname = 'media.githubusercontent.com';
          u.pathname = '/media/' + parts.join('/');
          return u.href;
        }
      }
      return null;
    } catch (e) { return null; }
  }

  function doFetch(url, signal, onProgress) {
    return new Promise(function (resolve, reject) {
      var ctrl = new AbortController();
      var timedOut = false;
      var onAbort = function () { ctrl.abort(); };
      if (signal) signal.addEventListener('abort', onAbort);
      var timer = setTimeout(function () { timedOut = true; ctrl.abort(); }, FETCH_TIMEOUT);
      fetch(url, { signal: ctrl.signal, mode: 'cors', credentials: 'omit', cache: 'no-store' })
        .then(function (res) {
          if (!res.ok) { var e = new Error('HTTP ' + res.status); e.code = 'http'; e.status = res.status; throw e; }
          var total = parseInt(res.headers.get('content-length') || '0', 10) || 0;
          if (res.body && res.body.getReader) {
            var reader = res.body.getReader();
            var chunks = []; var received = 0;
            return (function pump() {
              return reader.read().then(function (r) {
                if (r.done) return new Blob(chunks);
                if (r.value) { chunks.push(r.value); received += r.value.byteLength; if (onProgress) onProgress(received, total); }
                return pump();
              });
            })();
          }
          return res.blob();
        })
        .then(resolve)
        .catch(function (e) {
          if (signal && signal.aborted) { var a = new Error('aborted'); a.code = 'abort'; reject(a); return; }
          if (timedOut) { var t = new Error('timeout'); t.code = 'timeout'; reject(t); return; }
          if (e && e.code) { reject(e); return; }
          var n = new Error('network'); n.code = 'network'; n.cause = e; reject(n);
        })
        .then(function () {
          clearTimeout(timer);
          if (signal) signal.removeEventListener('abort', onAbort);
        });
    });
  }

  function fetchBlobWithProgress(url, signal, onProgress) {
    var attempt = 0;
    return (function next() {
      return doFetch(url, signal, onProgress).catch(function (e) {
        var transient = e.code === 'network' || e.code === 'timeout' || (e.code === 'http' && e.status >= 500);
        attempt++;
        if (transient && attempt <= MAX_RETRIES && !(signal && signal.aborted)) {
          return new Promise(function (r) { setTimeout(r, 400 * attempt); }).then(next);
        }
        throw e;
      });
    })();
  }

  function isLfsPointer(blob) {
    if (!blob || (blob.size > 2048)) return Promise.resolve(false);
    return blob.slice(0, 512).text().then(isLfsPointerText).catch(function () { return false; });
  }

  function withFileMeta(err, file, via) {
    err = err || new Error('unknown');
    if (!err.code) err.code = 'network';
    err.file = file;
    err.via = via || err.via || 'url';
    if (file && file.source) err.source = file.source;
    if (file && file.url) err.url = file.url;
    if (file && file.lfs && err.code !== 'abort') err.isLfs = true;
    return err;
  }

  // 校验单个 Blob：大小匹配 + 不是 LFS 指针；不符抛错（绝不放进 ZIP）
  function verifyBlob(blob, file, signal, onProgress) {
    return isLfsPointer(blob).then(function (lfs) {
      if (lfs) {
        var media = toMediaUrl(file.url);
        if (!media) {
          var e0 = new Error('lfs'); e0.code = 'lfs'; throw withFileMeta(e0, file, 'media');
        }
        return fetchBlobWithProgress(media, signal, onProgress).then(function (b2) {
          return isLfsPointer(b2).then(function (stillLfs) {
            if (stillLfs || !blobMatchesSize(b2, file.size)) {
              var se = new Error('size');
              se.code = (stillLfs ? 'lfs' : 'size');
              se.expected = file.size; se.got = b2 ? b2.size : 0;
              throw withFileMeta(se, file, 'media');
            }
            return { blob: b2, via: 'media', lfs: true };
          });
        }).catch(function (err) {
          throw withFileMeta(err, file, 'media');
        });
      }
      if (!blobMatchesSize(blob, file.size)) {
        var e = new Error('size'); e.code = 'size';
        e.expected = file.size; e.got = blob ? blob.size : 0;
        throw withFileMeta(e, file, 'url');
      }
      return { blob: blob, via: 'url', lfs: !!file.lfs };
    });
  }

  // 获取并校验单个文件，返回 { blob }；失败抛出带 code 的错误。
  function acquireFile(file, signal, onProgress) {
    return fetchBlobWithProgress(file.url, signal, onProgress).then(function (blob) {
      return verifyBlob(blob, file, signal, onProgress);
    }).catch(function (err) {
      throw withFileMeta(err, file, err && err.via);
    });
  }

  function errText(e) {
    var base;
    switch (e && e.code) {
      case 'lfs': base = 'Git LFS 文件读取异常（可能仍为指针文件），请改用直链或 GitHub 下载'; break;
      case 'size': base = '文件大小不符（期望 ' + fmtBytes(e.expected) + '，实际 ' + fmtBytes(e.got) + '）'; break;
      case 'http': base = 'HTTP 状态码 ' + (e.status || '?'); break;
      case 'network': base = '网络错误或跨域请求被拒绝'; break;
      case 'timeout': base = '请求超时'; break;
      case 'abort': base = '已取消'; break;
      default: base = (e && e.message) ? e.message : '未知错误';
    }
    if (e && e.isLfs && e.code !== 'lfs' && e.code !== 'abort') {
      return 'Git LFS 大文件下载失败（' + base + '）';
    }
    return base;
  }

  function openInNewTab(url) {
    if (!url) return;
    var a = document.createElement('a');
    a.href = url; a.target = '_blank'; a.rel = 'noopener noreferrer';
    document.body.appendChild(a); a.click(); a.remove();
  }

  function triggerUrlDownload(url, name) {
    var a = document.createElement('a');
    a.href = url;
    a.download = name || '';
    a.target = '_blank';
    a.rel = 'noopener noreferrer';
    document.body.appendChild(a); a.click(); a.remove();
  }

  function saveBlob(blob, name) {
    var a = document.createElement('a');
    var url = URL.createObjectURL(blob);
    a.href = url; a.download = name; a.rel = 'noopener';
    document.body.appendChild(a); a.click(); a.remove();
    setTimeout(function () { URL.revokeObjectURL(url); }, 15000);
  }

  /* ── 渲染 ──────────────────────────────────────────── */
  function rowHtml(f) {
    var on = state.selected.has(f.path);
    var ico = iconFor(extOf(f.path));
    var name = basename(f.path), dir = dirOf(f.path);
    var expanded = state.expandedPaths.has(f.path);
    var riskHtml = '';
    if (f.risk === 'exe' || extOf(f.path) === 'exe') {
      riskHtml = '<span class="dc-risk-tag" title="可执行程序：来源未逐一核验，运行前请自行杀毒">可执行文件</span>';
    } else if (f.risk === 'archive') {
      riskHtml = '<span class="dc-archive-tag">压缩包</span>';
    }
    var dupHtml = '';
    if (f.duplicateOf) {
      dupHtml = '<span class="dc-dup-tag" title="与以下路径内容完全相同（同一对象哈希）：' + esc(f.duplicateOf) + '">有相同副本</span>';
    }
    var ghLabel = '在 GitHub 查看或下载：' + name;
    var dlLabel = '下载：' + name;
    return '<div class="dc-row' + (on ? ' is-selected' : '') + '" data-path="' + esc(f.path) + '" role="listitem">' +
      '<label class="dc-cb"><input type="checkbox" class="dc-check" data-path="' + esc(f.path) + '"' + (on ? ' checked' : '') + ' aria-label="选择：' + esc(name) + '"><span class="dc-checkbox">' + svgCheck + '</span></label>' +
      '<span class="dc-ico ' + ico.cls + '" aria-hidden="true">' + ico.label + '</span>' +
      '<div class="dc-file-info"><span class="dc-name" title="' + esc(f.path) + '">' + esc(name) + '</span>' + riskHtml + dupHtml +
      '<span class="dc-sub"><button type="button" class="dc-path' + (expanded ? ' is-expanded' : '') + '" data-path-toggle="' + esc(f.path) + '" aria-expanded="' + (expanded ? 'true' : 'false') + '" aria-label="所在目录（点击' + (expanded ? '收起' : '展开') + '完整路径）：' + esc(dir) + '" title="' + esc(dir) + '">' + esc(dir) + '</button>' +
      '<span class="dc-size-m">' + fmtBytes(f.size) + '</span></span></div>' +
      '<span class="dc-size">' + fmtBytes(f.size) + '</span>' +
      '<div class="dc-actions">' +
      '<button class="dc-btn dc-btn-sm dc-dl" type="button" aria-label="' + esc(dlLabel) + '" title="' + esc(dlLabel) + '">下载</button>' +
      '<a class="dc-direct" href="' + esc(f.url) + '" download="' + esc(name) + '" target="_blank" rel="noopener noreferrer" aria-label="直接下载原文件（不经页面打包）：' + esc(name) + '" title="原文件直链下载（浏览器原生下载，减少内存占用）：' + esc(name) + '">直链</a>' +
      (f.source ? '<a class="dc-gh" href="' + esc(f.source) + '" target="_blank" rel="noopener noreferrer" aria-label="' + esc(ghLabel) + '" title="' + esc(ghLabel) + '">' + svgGithub + '<span class="dc-sr-only">' + esc(ghLabel) + '</span></a>' : '') +
      '</div>' +
      '</div>';
  }

  function computeList() {
    state.list = filterFiles(state.files, {
      cat: state.viewSelectedOnly ? '' : state.cat,
      folder: state.viewSelectedOnly ? '' : state.folder,
      kind: state.viewSelectedOnly ? '' : state.kind,
      answerOnly: state.viewSelectedOnly ? false : state.answerOnly,
      search: state.viewSelectedOnly ? '' : state.search,
      sort: state.sort,
      onlySelected: state.viewSelectedOnly ? state.selected : null
    });
  }

  function renderMore() {
    var start = state.els.listBody.children.length;
    var end = Math.min(start + CHUNK, state.list.length);
    var html = '';
    for (var i = start; i < end; i++) html += rowHtml(state.list[i]);
    state.els.listBody.insertAdjacentHTML('beforeend', html);
    updateMoreVisibility();
    updateStats();
  }

  function render() {
    computeList();
    state.els.listBody.innerHTML = '';
    renderMore();
    updateSelectAll();
    updateEmptyState();
    updateHiddenSelectionUI();
  }

  function updateMoreVisibility() { state.els.moreWrap.hidden = state.els.listBody.children.length >= state.list.length; }
  function updateStats() {
    state.els.totalCount.textContent = state.files.length;
    state.els.filteredCount.textContent = state.list.length;
    state.els.renderedCount.textContent = state.els.listBody.children.length;
  }
  function updateEmptyState() { state.els.statusEmpty.hidden = state.list.length !== 0; }

  /* ── 选择 ──────────────────────────────────────────── */
  function hiddenSelectionCount() {
    var n = 0;
    state.selected.forEach(function (p) {
      var inView = false;
      for (var i = 0; i < state.list.length; i++) {
        if (state.list[i].path === p) { inView = true; break; }
      }
      if (!inView) n++;
    });
    return n;
  }

  function updateHiddenSelectionUI() {
    if (!state.els.hiddenSel) return;
    var hidden = hiddenSelectionCount();
    var filtersActive = !!(state.cat || state.folder || state.search || state.kind || state.answerOnly);
    state.els.hiddenSel.hidden = !(hidden > 0 && filtersActive && !state.viewSelectedOnly);
    state.els.hiddenCount.textContent = hidden;
    state.els.viewSelBanner.hidden = !state.viewSelectedOnly;
    state.els.viewHidden.textContent = '查看这 ' + hidden + ' 个';
  }

  function refreshSelectionUI() {
    var n = state.selected.size, size = 0, unknown = 0;
    state.selected.forEach(function (p) {
      var f = state.byPath.get(p); if (!f) return;
      if (f.size > 0) size += f.size; else unknown++;
    });
    state.els.selCount.textContent = n;
    state.els.selSize.textContent = fmtBytes(size) + (unknown ? ' + ' + unknown + ' 个未知' : '');
    state.els.selection.hidden = n === 0;
    if (n === 0 && state.viewSelectedOnly) {
      state.viewSelectedOnly = false;
      render();
    }
    updateBatchHint();
    updateSelectAll();
    syncVisibleRows();
    updateHiddenSelectionUI();
  }

  function updateBatchHint() {
    var el = state.els.batchInfo;
    if (!el) return;
    var files = selectedFiles();
    if (!files.length) { el.hidden = true; return; }
    var total = totalSize(files);
    if (total <= MAX_BYTES) {
      el.hidden = false;
      el.textContent = '未超上限：可一次打包（预计 ' + fmtBytes(total) + '）。若文件较大或内存紧张，可在弹窗后选择分批。';
      el.classList.remove('dc-batch-info--warn');
    } else {
      var plan = planBatches(files, MAX_BYTES);
      var planParts = plan.batches.map(function (b, i) {
        return '第 ' + (i + 1) + ' 批 ' + fmtBytes(b.size) + (b.oversized ? '（单文件超限）' : '');
      });
      el.hidden = false;
      el.textContent = '已预分为 ' + plan.batches.length + ' 批：' + planParts.join('、') + '。点击「打包下载」可逐批保存。';
      el.classList.add('dc-batch-info--warn');
    }
  }

  function syncVisibleRows() {
    var rows = state.els.listBody.querySelectorAll('.dc-row');
    for (var i = 0; i < rows.length; i++) {
      var p = rows[i].getAttribute('data-path');
      var on = state.selected.has(p);
      rows[i].classList.toggle('is-selected', on);
      var cb = rows[i].querySelector('.dc-check');
      if (cb) cb.checked = on;
    }
  }
  function updateSelectAll() {
    var total = state.list.length;
    var sel = 0;
    for (var i = 0; i < state.list.length; i++) if (state.selected.has(state.list[i].path)) sel++;
    var cb = state.els.checkAll;
    cb.checked = total > 0 && sel === total;
    cb.indeterminate = sel > 0 && sel < total;
    var box = cb.nextElementSibling;
    if (box) box.innerHTML = (cb.indeterminate && !cb.checked) ? svgDash : svgCheck;
  }
  function toggleSelect(path, on) {
    if (on) state.selected.add(path); else state.selected.delete(path);
    refreshSelectionUI();
  }
  function selectAllVisible(on) {
    for (var i = 0; i < state.list.length; i++) {
      if (on) state.selected.add(state.list[i].path); else state.selected.delete(state.list[i].path);
    }
    refreshSelectionUI();
  }

  /* ── 单文件下载 ────────────────────────────────────── */
  function downloadSingle(file, btn) {
    if (state.busy) return;
    var label = '下载：' + basename(file.path);
    if (btn) { btn.disabled = true; btn.textContent = '下载中…'; }
    // 大文件直接交给浏览器原生下载，避免在页面内存中拼 Blob
    if ((file.size || 0) > DIRECT_DL_BYTES) {
      triggerUrlDownload(file.url, basename(file.path));
      toast('文件较大（' + fmtBytes(file.size) + '），已交由浏览器直接下载原文件：' + basename(file.path));
      if (btn) { btn.disabled = false; btn.textContent = '下载'; }
      return;
    }
    acquireFile(file, null).then(function (r) {
      saveBlob(r.blob, basename(file.path));
      toast('开始下载：' + basename(file.path));
    }).catch(function (e) {
      if (e && e.code === 'abort') return;
      showSingleFailureModal(file, e);
    }).then(function () {
      if (btn) {
        btn.disabled = false;
        btn.textContent = '下载';
        btn.setAttribute('aria-label', label);
      }
    }, function () {
      if (btn) {
        btn.disabled = false;
        btn.textContent = '下载';
        btn.setAttribute('aria-label', label);
      }
    });
  }

  function singleFileItem(file, err) {
    return { file: file, err: err || new Error('download failed') };
  }

  function showSingleFailureModal(file, err) {
    showFailureDialog({
      title: '文件下载失败：' + basename(file.path),
      summary: '失败原因：' + errText(err) + '。可点击「重试下载」重新尝试，或直接下载原文件 / 前往 GitHub 获取。',
      failures: [singleFileItem(file, err)],
      batchFiles: [file],
      batchMeta: null,
      retryAllText: '重试下载此文件',
      showRetryAll: true,
      detailHtml: '',
      showGhFolder: false
    });
  }

  /* ── 批量打包与分批计划 ────────────────────────────── */
  function selectedFiles() {
    var arr = [];
    state.selected.forEach(function (p) { var f = state.byPath.get(p); if (f) arr.push(f); });
    arr.sort(function (a, b) { return collator.compare(a.path, b.path); });
    return arr;
  }
  function totalSize(files) {
    var s = 0; for (var i = 0; i < files.length; i++) s += files[i].size || 0; return s;
  }
  function commonDir(files) {
    if (!files.length) return '';
    var dirs = files.map(function (f) { return f.path.split('/').slice(0, -1); });
    var first = dirs[0], acc = [];
    for (var i = 0; i < first.length; i++) {
      var seg = first[i], same = true;
      for (var j = 1; j < dirs.length; j++) { if (dirs[j][i] !== seg) { same = false; break; } }
      if (!same) break;
      acc.push(seg);
    }
    return acc.join('/');
  }
  function zipNameFor(files) {
    var d = commonDir(files);
    var base = d ? d.split('/').pop() : '材化资料';
    if (files.length === 1) return basename(files[0].path) + '.zip';
    return base + '_' + files.length + '个文件.zip';
  }
  function batchZipName(files, index, totalBatches) {
    var base = zipNameFor(files).replace(/\.zip$/i, '');
    return totalBatches > 1 ? (base + '_第' + (index + 1) + '批_共' + totalBatches + '批.zip') : (base + '.zip');
  }

  function onBatch() {
    if (state.busy) return;
    var files = selectedFiles();
    if (!files.length) return;
    var plan = planBatches(files, MAX_BYTES);
    if (plan.batches.length === 1 && !plan.batches[0].oversized) {
      startBatch(plan.batches[0].files, plan.batches[0].size, { index: 0, total: 1, files: files });
      return;
    }
    showBatchPlanModal(plan);
  }

  function showBatchPlanModal(plan) {
    state.batchPlan = plan;
    var doneMap = state.batchDoneMap || (state.batchDoneMap = new Map());
    state.els.batchNote.textContent = '已选 ' + plan.totalCount + ' 个文件，共 ' + fmtBytes(plan.totalSize) +
      '，超过单批上限 ' + fmtBytes(MAX_BYTES) + '（约 419 MB），已自动切分为 ' + plan.batches.length +
      ' 批。请逐批点击「下载 ZIP」，每个批次大小独立受控。';
    renderBatchList();
    openDialog(state.els.batchModal, state.els.batchClose);
  }

  function renderBatchList() {
    var plan = state.batchPlan;
    if (!plan) return;
    var doneMap = state.batchDoneMap || new Map();
    var html = '';
    plan.batches.forEach(function (b, i) {
      var key = batchZipName(b.files, i, plan.batches.length);
      var done = doneMap.get(key);
      var oversizeTip = b.oversized ? '（此单个文件已超过 400 MiB，建议用行内「直链」或 GitHub 单独下载，浏览器仍可能因内存不足失败）' : '';
      html += '<li class="dc-batch-item">' +
        '<div class="dc-batch-item-info"><div class="dc-batch-item-title">第 ' + (i + 1) + ' / ' + plan.batches.length +
        ' 批 · ' + b.files.length + ' 个文件 · ' + fmtBytes(b.size) + '</div>' +
        '<div class="dc-batch-item-sub">' + esc(commonDir(b.files) || b.files[0].path) + ' ' + oversizeTip + '</div></div>' +
        '<button class="dc-btn dc-btn-sm dc-btn-primary dc-batch-run" type="button" data-batch-idx="' + i + '"' +
        (state.busy ? ' disabled' : '') + '>' + (done ? '✓ 已下载，再次下载' : '下载第 ' + (i + 1) + ' 批 ZIP') + '</button>' +
        '</li>';
    });
    state.els.batchList.innerHTML = html;
  }

  function showFailureDialog(opts) {
    state.lastFailures = opts.failures || [];
    state.lastBatchFiles = (opts.batchFiles || []).slice();
    state.lastBatchMeta = opts.batchMeta || null;
    var list = state.els.failList;
    list.innerHTML = '';
    state.lastFailures.forEach(function (item, idx) {
      var li = document.createElement('li');
      li.className = 'dc-fail-item';
      li.innerHTML = '<div class="dc-fail-name">' + esc(item.file.path) + '</div>' +
        '<div class="dc-fail-reason">' + esc(errText(item.err)) + '</div>' +
        '<div class="dc-fail-actions">' +
        '<button class="dc-btn dc-btn-sm dc-fail-retry" type="button" data-idx="' + idx + '">单独重试</button>' +
        '<a class="dc-btn dc-btn-sm dc-btn-ghost dc-fail-direct" href="' + esc(item.file.url) + '" download="' + esc(basename(item.file.path)) + '" target="_blank" rel="noopener noreferrer">下载原文件直链</a>' +
        (item.file.source ? '<a class="dc-btn dc-btn-sm dc-btn-ghost dc-fail-gh-link" href="' + esc(item.file.source) + '" target="_blank" rel="noopener noreferrer">前往 GitHub</a>' : '') +
        '</div>';
      list.appendChild(li);
    });
    state.els.failTitle.textContent = opts.title;
    state.els.failSummary.textContent = opts.summary;
    state.els.failSummary.hidden = !opts.summary;
    state.els.failDetail.hidden = !opts.detailHtml;
    state.els.failDetail.innerHTML = opts.detailHtml || '';
    state.els.failRetryAll.textContent = opts.retryAllText || ('重试完整批次（' + state.lastBatchFiles.length + ' 个文件）');
    state.els.failRetryAll.hidden = opts.showRetryAll === false;
    state.els.failGhWrap.hidden = opts.showGhFolder === false;
    openDialog(state.els.failModal, state.els.failClose2);
  }

  function buildFileLinksHtml(files) {
    var html = '<div class="dc-fail-file-links">';
    files.slice(0, 200).forEach(function (f) {
      html += '<div class="dc-fail-link-row"><span>' + esc(basename(f.path)) + '</span> ' +
        '<a href="' + esc(f.url) + '" download="' + esc(basename(f.path)) + '" target="_blank" rel="noopener noreferrer">原文件直链</a> · ' +
        (f.source ? '<a href="' + esc(f.source) + '" target="_blank" rel="noopener noreferrer">GitHub</a>' : '') + '</div>';
    });
    if (files.length > 200) html += '<div>（其余 ' + (files.length - 200) + ' 个文件请通过「重试完整批次」获取）</div>';
    html += '</div>';
    return html;
  }

  function showFailuresModal(failures, originalFiles, batchMeta) {
    showFailureDialog({
      title: failures.length + ' 个文件下载失败',
      summary: '本次未生成 ZIP。点「重试完整批次」将重新下载原批次全部 ' + originalFiles.length +
        ' 个文件，确保 ZIP 完整；也可单独重试某个文件、点「下载原文件直链」或「前往 GitHub」。',
      failures: failures,
      batchFiles: originalFiles,
      batchMeta: batchMeta,
      showRetryAll: true,
      detailHtml: '',
      showGhFolder: true
    });
  }

  function showZipGenerateFailure(err, originalFiles, batchMeta) {
    var reason = (err && err.message) ? err.message : String(err || '未知异常');
    showFailureDialog({
      title: 'ZIP 生成失败',
      summary: '文件已下载完成，但生成 ZIP 时出错（可能因浏览器可用内存不足）：' + reason +
        '。本次未保存 ZIP；可降低每批文件数后重试，或逐个点「原文件直链」下载。',
      failures: [],
      batchFiles: originalFiles,
      batchMeta: batchMeta,
      retryAllText: '重试打包此批次',
      showRetryAll: true,
      detailHtml: buildFileLinksHtml(originalFiles),
      showGhFolder: true
    });
  }

  function showActualSizeExceeded(actualBytes, originalFiles, batchMeta) {
    var e = new Error('实际大小超过单批上限');
    showFailureDialog({
      title: '文件实际大小超过 400 MiB 上限',
      summary: '下载后发现实际内容共 ' + fmtBytes(actualBytes) + '，超过单批硬上限 ' + fmtBytes(MAX_BYTES) +
        '（部分文件大小信息不完整）。本次未生成 ZIP，请减少每批文件数后重试，或使用下方直链分批下载。',
      failures: [],
      batchFiles: originalFiles,
      batchMeta: batchMeta,
      retryAllText: '分更小批次重试（去掉后 1/4 文件）',
      showRetryAll: true,
      detailHtml: buildFileLinksHtml(originalFiles),
      showGhFolder: true
    });
    state._reduceQuarterOnRetry = true;
    return e;
  }

  function resetBatchRuntime() {
    state.busy = false;
    state.abort = null;
    closeProgress();
    if (state.els.selDl) state.els.selDl.disabled = false;
    if (state.els.progCancel) state.els.progCancel.disabled = false;
    renderBatchList();
  }

  function startBatch(files, total, batchMeta) {
    if (state.busy) return Promise.resolve(false);
    if (!(total <= MAX_BYTES)) {
      showFailureDialog({
        title: '选择超过大小上限',
        summary: '已选共 ' + fmtBytes(total) + '，超过 ' + MAX_FILE_BYTES_IN_ZIP_HINT + '。请使用自动分批功能。',
        failures: [], batchFiles: files, batchMeta: batchMeta, showRetryAll: false, detailHtml: '', showGhFolder: true
      });
      return Promise.resolve(false);
    }
    if (typeof JSZip === 'undefined') {
      toast('打包组件（JSZip）加载失败，请改用单个下载或刷新页面');
      return Promise.resolve(false);
    }
    state.busy = true;
    state.lastBatchFiles = files.slice();
    state.lastBatchMeta = batchMeta || null;
    state._reduceQuarterOnRetry = false;
    var ctrl = new AbortController();
    state.abort = ctrl;
    var zip = new JSZip();
    var failures = [];
    var doneFiles = 0, doneBytes = 0, aborted = false, actualBytes = 0;

    openProgress(files.length, total, batchMeta);
    if (state.els.selDl) state.els.selDl.disabled = true;
    if (total > WARN_BYTES) state.els.progWarn.hidden = false;

    var loop = Promise.resolve();
    files.forEach(function (f) {
      loop = loop.then(function () {
        if (ctrl.signal.aborted) { aborted = true; return null; }
        setProgressFile('下载中：' + f.path);
        resetCurrentProgress();
        return acquireFile(f, ctrl.signal, function (recv) {
          setCurrentProgress(recv, f.size);
        }).then(function (r) {
          if (ctrl.signal.aborted) { aborted = true; return; }
          zip.file(f.path, r.blob);
          doneFiles++; doneBytes += r.blob.size; actualBytes += r.blob.size;
          setOverall(doneFiles, files.length, doneBytes, total);
          return null;
        }).catch(function (e) {
          if ((e && e.code === 'abort') || ctrl.signal.aborted) { aborted = true; return null; }
          failures.push({ file: f, err: e });
          return null;
        });
      });
    });

    return loop.then(function () {
      if (aborted || ctrl.signal.aborted) {
        closeProgress();
        toast('已取消本批打包');
        return false;
      }
      if (failures.length) {
        closeProgress();
        showFailuresModal(failures, files, batchMeta);
        return false;
      }
      if (actualBytes > MAX_BYTES) {
        closeProgress();
        showActualSizeExceeded(actualBytes, files, batchMeta);
        return false;
      }
      setProgressFile('正在生成 ZIP（STORE 不压缩模式）…');
      setOverallIndeterminate();
      state.els.progCancel.disabled = true;
      state.els.progHint.textContent = '正在打包，请稍候…';
      return zip.generateAsync({ type: 'blob', compression: 'STORE', streamFiles: true, mimeType: 'application/zip' }, function (meta) {
        if (meta && typeof meta.percent === 'number') setZipProgress(meta.percent);
      }).then(function (out) {
        closeProgress();
        saveBlob(out, batchZipName(files, batchMeta ? batchMeta.index : 0, batchMeta ? batchMeta.total : 1));
        var suffix = batchMeta && batchMeta.total > 1 ? ('（第 ' + (batchMeta.index + 1) + '/' + batchMeta.total + ' 批）') : '';
        toast('已打包下载 ' + files.length + ' 个文件' + suffix);
    if (batchMeta) {
          var key = batchZipName(files, batchMeta.index, batchMeta.total);
          if (!state.batchDoneMap) state.batchDoneMap = new Map();
          state.batchDoneMap.set(key, true);
        }
        return true;
      });
    }).catch(function (err) {
      closeProgress();
      if (aborted || ctrl.signal.aborted || (err && err.code === 'abort')) {
        toast('已取消本批打包');
        return false;
      }
      showZipGenerateFailure(err, files, batchMeta);
      return false;
    }).then(function (ok) {
      resetBatchRuntime();
      return ok;
    }, function (finErr) {
      // 兜底：无论上面哪一步意外抛错，也绝不让 busy 卡死
      resetBatchRuntime();
      toast('下载流程异常结束：' + ((finErr && finErr.message) || '未知错误'));
      return false;
    });
  }

  /* ── 进度弹窗 ──────────────────────────────────────── */
  function openProgress(n, total, batchMeta) {
    var title = state.root.querySelector('#dc-prog-title');
    if (title) {
      title.textContent = (batchMeta && batchMeta.total > 1)
        ? ('批量下载 · 第 ' + (batchMeta.index + 1) + ' / ' + batchMeta.total + ' 批')
        : '批量下载';
    }
    state.els.progWarn.hidden = true;
    state.els.progCancel.disabled = false;
    state.els.progHint.textContent = '';
    setOverall(0, n, 0, total);
    setProgressFile('准备中…');
    resetCurrentProgress();
    showOverlay(state.els.progressModal);
    if (state.els.progCancel.focus) state.els.progCancel.focus();
  }
  function closeProgress() { hideOverlay(state.els.progressModal); }
  function setOverall(done, total, doneBytes, totalBytes) {
    var pct = total ? Math.round(done / total * 100) : 0;
    state.els.progOverall.style.width = pct + '%';
    state.els.progOverall.classList.remove('dc-progress-bar--indeterminate');
    state.els.progSummary.textContent = '已下载 ' + done + ' / ' + total + ' 个文件' +
      (totalBytes ? '（' + fmtBytes(doneBytes) + ' / ' + fmtBytes(totalBytes) + '）' : '');
  }
  function setOverallIndeterminate() {
    state.els.progOverall.style.width = '30%';
    state.els.progOverall.classList.add('dc-progress-bar--indeterminate');
  }
  function setCurrentProgress(recv, size) {
    if (size && size > 0) {
      var pct = Math.min(100, Math.round(recv / size * 100));
      state.els.progCurrent.style.width = pct + '%';
      state.els.progCurrent.classList.remove('dc-progress-bar--indeterminate');
    } else {
      state.els.progCurrent.style.width = '30%';
      state.els.progCurrent.classList.add('dc-progress-bar--indeterminate');
    }
  }
  function resetCurrentProgress() {
    state.els.progCurrent.style.width = '0%';
    state.els.progCurrent.classList.remove('dc-progress-bar--indeterminate');
  }
  function setZipProgress(pct) {
    state.els.progOverall.style.width = pct + '%';
    state.els.progOverall.classList.remove('dc-progress-bar--indeterminate');
    state.els.progSummary.textContent = '正在生成 ZIP… ' + pct + '%';
  }
  function setProgressFile(text) { state.els.progFile.textContent = text; state.els.progFile.title = text; }

  /* ── 弹窗焦点与遮罩 ────────────────────────────────── */
  function showOverlay(el) { el.hidden = false; }
  function hideOverlay(el) { el.hidden = true; }

  function openDialog(modal, focusEl) {
    if (state.els.failModal.hidden && state.els.batchModal.hidden) {
      state.lastFocus = document.activeElement;
    }
    showOverlay(modal);
    var target = focusEl || modal.querySelector('button, a');
    if (target && target.focus) {
      try { target.focus(); } catch (e) {}
    }
  }

  function hideDialog(modal) {
    hideOverlay(modal);
    if (state.els.failModal.hidden && state.els.batchModal.hidden && state.els.progressModal.hidden) {
      if (state.lastFocus && document.contains && document.contains(state.lastFocus) && state.lastFocus.focus) {
        try { state.lastFocus.focus(); } catch (e) {}
      }
      state.lastFocus = null;
    }
  }

  function closeFailModal() { hideDialog(state.els.failModal); }
  function closeBatchModal() {
    if (state.busy) return;
    hideDialog(state.els.batchModal);
  }

  var toastTimer = null;
  function toast(msg) {
    var t = state.els.toast;
    t.textContent = msg;
    t.classList.add('show');
    clearTimeout(toastTimer);
    toastTimer = setTimeout(function () { t.classList.remove('show'); }, 3600);
  }

  /* ── 数据加载 ──────────────────────────────────────── */
  function applyPrefilter() {
    try {
      var q = new URLSearchParams(window.location.search);
      var p = q.get('path');
      if (p) {
        p = p.replace(/\\/g, '/').replace(/^\/+|\/+$/g, '');
        if (p.indexOf('docs/') === 0) p = p.slice(5);
        if (p) { state.folder = p; state.cat = topSegment(p) || ''; }
      }
    } catch (e) {}
  }

  function buildCats() {
    var tops = {};
    state.files.forEach(function (f) { tops[topSegment(f.path)] = true; });
    var order = [];
    PREFERRED_CATS.forEach(function (c) { if (tops[c]) order.push(c); });
    Object.keys(tops).filter(function (c) { return PREFERRED_CATS.indexOf(c) === -1; }).sort(collator.compare).forEach(function (c) { order.push(c); });

    var html = '<button class="dc-chip" type="button" data-cat="" aria-pressed="' + (state.cat === '' ? 'true' : 'false') + '">全部</button>';
    order.forEach(function (c) {
      var cnt = state.files.filter(function (f) { return topSegment(f.path) === c; }).length;
      html += '<button class="dc-chip" type="button" data-cat="' + esc(c) + '" aria-label="' + esc(c) + '（' + cnt + ' 个文件）" aria-pressed="' + (state.cat === c ? 'true' : 'false') + '">' + esc(shortCat(c)) + ' ' + cnt + '</button>';
    });
    state.els.cats.innerHTML = html;
  }

  function buildFolders() {
    var dirs = {};
    state.files.forEach(function (f) {
      var segs = f.path.split('/'); var acc = '';
      for (var i = 0; i < segs.length - 1; i++) { acc = acc ? acc + '/' + segs[i] : segs[i]; dirs[acc] = true; }
    });
    if (state.folder) dirs[state.folder] = true;

    var byTop = {};
    Object.keys(dirs).forEach(function (d) {
      var t = topSegment(d);
      (byTop[t] = byTop[t] || []).push(d);
    });
    var order = [];
    PREFERRED_CATS.forEach(function (c) { if (byTop[c]) order.push(c); });
    Object.keys(byTop).filter(function (c) { return PREFERRED_CATS.indexOf(c) === -1; }).sort(collator.compare).forEach(function (c) { order.push(c); });

    var html = '<option value="">全部文件夹</option>';
    order.forEach(function (t) {
      html += '<optgroup label="' + esc(shortCat(t)) + '">';
      byTop[t].sort(collator.compare).forEach(function (d) {
        html += '<option value="' + esc(d) + '">' + esc(d) + '</option>';
      });
      html += '</optgroup>';
    });
    state.els.folder.innerHTML = html;
    state.els.folder.value = state.folder || '';
  }

  function buildKinds() {
    var present = {};
    state.files.forEach(function (f) { present[f.kind || '其他'] = true; });
    var html = '<option value="">全部资料类型</option>';
    MATERIAL_KINDS.forEach(function (k) {
      if (present[k]) html += '<option value="' + esc(k) + '">' + esc(k) + '</option>';
    });
    Object.keys(present).filter(function (k) { return MATERIAL_KINDS.indexOf(k) === -1; }).sort().forEach(function (k) {
      html += '<option value="' + esc(k) + '">' + esc(k) + '</option>';
    });
    state.els.kind.innerHTML = html;
    state.els.kind.value = state.kind || '';
  }

  function showLoading() {
    state.els.statusLoading.hidden = false;
    state.els.statusError.hidden = true;
  }
  function hideLoading() { state.els.statusLoading.hidden = true; }

  function showLoadError(e) {
    state.els.statusError.hidden = false;
    state.els.statusError.innerHTML =
      '<span>文件列表加载失败：' + esc(e && e.message ? e.message : e) + '</span>' +
      '<span class="dc-load-err-url">数据地址：' + esc(state.jsonUrl) + '</span>' +
      '<button class="dc-btn dc-btn-sm" type="button" data-action="reload">重新加载</button>';
  }

  function loadData() {
    showLoading();
    var sameOrigin = false;
    try { sameOrigin = new URL(state.jsonUrl, window.location.href).origin === window.location.origin; } catch (e) {}
    if (!sameOrigin) { hideLoading(); showLoadError(new Error('清单必须来自同站')); return; }
    fetch(state.jsonUrl, { cache: 'no-store', credentials: 'omit' })
      .then(function (res) {
        if (!res.ok) throw new Error('HTTP ' + res.status);
        if (res.url) {
          var finalOrigin = '';
          try { finalOrigin = new URL(res.url).origin; } catch (e) {}
          if (finalOrigin !== window.location.origin) throw new Error('清单必须来自同站');
        }
        return res.json();
      })
      .then(function (data) {
        if (!data || !Array.isArray(data.files)) throw new Error('数据格式错误');
        var seen = Object.create(null);
        var safe = [];
        for (var i = 0; i < data.files.length; i++) {
          var f = data.files[i];
          if (!f || typeof f !== 'object') continue;
          var path = String(f.path == null ? '' : f.path);
          var url = String(f.url == null ? '' : f.url);
          var source = String(f.source == null ? '' : f.source);
          if (!isSafeRelPath(path) || seen[path]) continue;
          if (!isSafeSourceUrl(url)) continue;
          if (source && !isSafeSourceUrl(source)) source = '';
          var size = Number(f.size);
          if (!isFinite(size) || size < 0) size = 0;
          seen[path] = true;
          var year = Number(f.year);
          safe.push({
            path: path,
            size: Math.floor(size),
            url: url,
            source: source,
            lfs: !!f.lfs,
            kind: (typeof f.kind === 'string' && f.kind) ? f.kind : '其他',
            year: (isFinite(year) && year >= 1990 && year <= 2100) ? Math.floor(year) : null,
            answer: !!f.answer,
            risk: (typeof f.risk === 'string') ? f.risk : null,
            duplicateOf: (typeof f.duplicateOf === 'string' && isSafeRelPath(f.duplicateOf)) ? f.duplicateOf : null
          });
        }
        state.files = safe;
        state.byPath = new Map(state.files.map(function (f) { return [f.path, f]; }));
        applyPrefilter();
        buildCats();
        buildFolders();
        buildKinds();
        if (state.folder && topSegment(state.folder) !== state.cat) {
          state.folder = '';
          state.els.folder.value = '';
        } else if (state.folder) {
          state.els.folder.value = state.folder;
        }
        hideLoading();
        state.loaded = true;
        render();
      })
      .catch(function (e) {
        hideLoading();
        showLoadError(e);
      });
  }

  /* ── 深浅色：跟随 Material body[data-md-color-scheme] ── */
  function effectiveDark() {
    var scheme = document.body ? document.body.getAttribute('data-md-color-scheme') : null;
    if (scheme === 'slate') return true;
    if (scheme === 'default') return false;
    return !!(window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches);
  }
  function applyTheme() {
    state.root.classList.toggle('dc-dark', effectiveDark());
  }

  /* ── 事件绑定 ──────────────────────────────────────── */
  function bindEvents() {
    var els = state.els;

    els.cats.addEventListener('click', function (e) {
      var b = e.target.closest('.dc-chip');
      if (!b) return;
      state.cat = b.getAttribute('data-cat') || '';
      state.viewSelectedOnly = false;
      if (state.folder && topSegment(state.folder) !== state.cat) state.folder = '';
      var chips = els.cats.querySelectorAll('.dc-chip');
      for (var i = 0; i < chips.length; i++) chips[i].setAttribute('aria-pressed', chips[i] === b ? 'true' : 'false');
      els.folder.value = state.folder || '';
      render();
    });

    els.search.addEventListener('input', debounce(function () {
      state.search = els.search.value || '';
      els.searchWrap.classList.toggle('has-value', !!state.search);
      state.viewSelectedOnly = false;
      render();
    }, 120));
    els.searchClear.addEventListener('click', function () {
      els.search.value = ''; state.search = '';
      els.searchWrap.classList.remove('has-value');
      render(); els.search.focus();
    });

    els.folder.addEventListener('change', function () {
      state.folder = els.folder.value || '';
      state.cat = state.folder ? topSegment(state.folder) : state.cat;
      if (state.folder) state.viewSelectedOnly = false;
      var chips = els.cats.querySelectorAll('.dc-chip');
      for (var i = 0; i < chips.length; i++) chips[i].setAttribute('aria-pressed', chips[i].getAttribute('data-cat') === state.cat ? 'true' : 'false');
      render();
    });

    els.kind.addEventListener('change', function () {
      state.kind = els.kind.value || '';
      state.viewSelectedOnly = false;
      render();
    });
    els.answerOnly.addEventListener('change', function () {
      state.answerOnly = !!els.answerOnly.checked;
      state.viewSelectedOnly = false;
      render();
    });
    els.sort.addEventListener('change', function () {
      state.sort = els.sort.value || 'path';
      render();
    });

    els.reset.addEventListener('click', function () {
      state.cat = ''; state.folder = ''; state.search = '';
      state.kind = ''; state.answerOnly = false; state.sort = 'path';
      state.viewSelectedOnly = false;
      els.search.value = '';
      els.searchWrap.classList.remove('has-value');
      els.folder.value = '';
      els.kind.value = '';
      els.answerOnly.checked = false;
      els.sort.value = 'path';
      var chips = els.cats.querySelectorAll('.dc-chip');
      for (var i = 0; i < chips.length; i++) chips[i].setAttribute('aria-pressed', chips[i].getAttribute('data-cat') === '' ? 'true' : 'false');
      render();
    });

    els.checkAll.addEventListener('change', function () { selectAllVisible(els.checkAll.checked); });
    els.selAll.addEventListener('click', function () {
      var all = state.list.length > 0 && state.list.every(function (f) { return state.selected.has(f.path); });
      selectAllVisible(!all);
    });
    els.selClear.addEventListener('click', function () { state.selected.clear(); refreshSelectionUI(); });
    els.clearHidden.addEventListener('click', function () { state.selected.clear(); refreshSelectionUI(); });
    els.selDl.addEventListener('click', onBatch);
    els.more.addEventListener('click', renderMore);

    els.viewHidden.addEventListener('click', function () {
      state.viewSelectedOnly = true;
      render();
    });
    els.backFilter.addEventListener('click', function () {
      state.viewSelectedOnly = false;
      render();
    });

    els.listBody.addEventListener('click', function (e) {
      var pathToggle = e.target.closest('.dc-path');
      if (pathToggle) {
        e.preventDefault();
        var tp = pathToggle.getAttribute('data-path-toggle');
        if (state.expandedPaths.has(tp)) state.expandedPaths.delete(tp); else state.expandedPaths.add(tp);
        var rowEl = pathToggle.closest('.dc-row');
        if (rowEl) {
          var fObj = state.byPath.get(tp);
          if (fObj) {
            var tmp = document.createElement('div');
            tmp.innerHTML = rowHtml(fObj);
            rowEl.replaceWith(tmp.firstChild);
          }
        }
        return;
      }
      var dl = e.target.closest('.dc-dl');
      if (dl) {
        var row = dl.closest('.dc-row');
        var f = state.byPath.get(row.getAttribute('data-path'));
        if (f) downloadSingle(f, dl);
        return;
      }
      if (e.target.closest('.dc-gh') || e.target.closest('.dc-direct') || e.target.closest('.dc-cb')) return;
      var r = e.target.closest('.dc-row');
      if (!r) return;
      var cb = r.querySelector('.dc-check');
      if (!cb) return;
      cb.checked = !cb.checked;
      cb.dispatchEvent(new Event('change', { bubbles: true }));
    });
    els.listBody.addEventListener('change', function (e) {
      var cb = e.target.closest('.dc-check');
      if (!cb) return;
      var p = cb.getAttribute('data-path');
      if (!p) return;
      toggleSelect(p, cb.checked);
    });

    els.progCancel.addEventListener('click', function () {
      if (state.abort && !state.abort.signal.aborted) {
        state.abort.abort();
        state.els.progHint.textContent = '正在取消…';
      }
    });

    els.failClose.addEventListener('click', closeFailModal);
    els.failClose2.addEventListener('click', closeFailModal);
    els.failRetryAll.addEventListener('click', function () {
      var files = state.lastBatchFiles.slice();
      if (!files.length) return;
      var meta = state.lastBatchMeta;
      var reduce = !!state._reduceQuarterOnRetry;
      closeFailModal();
      if (reduce) {
        files = files.slice(0, Math.max(1, Math.floor(files.length * 3 / 4)));
        meta = null;
      }
      startBatch(files, totalSize(files), meta);
    });
    els.failList.addEventListener('click', function (e) {
      var retry = e.target.closest('.dc-fail-retry');
      if (retry) {
        var item = state.lastFailures[Number(retry.getAttribute('data-idx'))];
        if (!item) return;
        closeFailModal();
        // 若原失败发生在批次内且仍有多个失败项，点「单独重试」指重试打包完整原批次中该文件所在批次；
        // 对单文件失败场景直接单独下载该文件。
        if (state.lastBatchFiles.length === 1) downloadSingle(item.file, null);
        else downloadSingle(item.file, null);
      }
    });

    els.batchClose.addEventListener('click', closeBatchModal);
    els.batchClose2.addEventListener('click', closeBatchModal);
    els.batchModal.addEventListener('click', function (e) {
      if (e.target === els.batchModal) { closeBatchModal(); return; }
      var run = e.target.closest('.dc-batch-run');
      if (run && !state.busy) {
        var idx = Number(run.getAttribute('data-batch-idx'));
        var plan = state.batchPlan;
        if (!plan || !plan.batches[idx]) return;
        var b = plan.batches[idx];
        hideOverlay(els.batchModal);
        startBatch(b.files, b.size, { index: idx, total: plan.batches.length }).then(function () {
          // 当前批次结束后：若未弹出失败弹窗，回到批次列表便于继续下载下一批
          if (els.failModal.hidden && !state.busy) {
            renderBatchList();
            openDialog(els.batchModal, els.batchClose2);
          }
        });
      }
    });

    els.statusError.addEventListener('click', function (e) {
      if (e.target.closest('[data-action="reload"]')) loadData();
    });

    els.failModal.addEventListener('click', function (e) { if (e.target === els.failModal) closeFailModal(); });
    document.addEventListener('keydown', function (e) {
      if (e.key === 'Escape') {
        if (!els.failModal.hidden && !state.busy) { closeFailModal(); return; }
        if (!els.batchModal.hidden && !state.busy) { closeBatchModal(); return; }
      }
    });

    if (window.matchMedia) {
      var mq = window.matchMedia('(prefers-color-scheme: dark)');
      if (mq.addEventListener) mq.addEventListener('change', applyTheme);
    }
    if (window.MutationObserver && document.body) {
      var mo = new MutationObserver(applyTheme);
      mo.observe(document.body, { attributes: true, attributeFilter: ['data-md-color-scheme'] });
    }
  }

  /* ── 启动 ──────────────────────────────────────────── */
  function boot() {
    var root = document.getElementById('dc-app');
    if (!root) return;
    state.root = root;
    root.classList.add('dc-app');
    state.jsonUrl = resolveJsonUrl(root);
    root.innerHTML = SKELETON;

    var els = state.els;
    els.cats = root.querySelector('.dc-cats');
    els.search = root.querySelector('.dc-search');
    els.searchWrap = root.querySelector('.dc-search-wrap');
    els.searchClear = root.querySelector('.dc-search-clear');
    els.folder = root.querySelector('.dc-folder');
    els.kind = root.querySelector('.dc-kind');
    els.answerOnly = root.querySelector('.dc-answer-only');
    els.sort = root.querySelector('.dc-sort');
    els.reset = root.querySelector('.dc-reset');
    els.totalCount = root.querySelector('.dc-total-count');
    els.filteredCount = root.querySelector('.dc-filtered-count');
    els.renderedCount = root.querySelector('.dc-rendered-count');
    els.selection = root.querySelector('.dc-selection');
    els.selCount = root.querySelector('.dc-sel-count');
    els.selSize = root.querySelector('.dc-sel-size');
    els.selAll = root.querySelector('.dc-sel-all');
    els.selClear = root.querySelector('.dc-sel-clear');
    els.selDl = root.querySelector('.dc-sel-dl');
    els.batchInfo = root.querySelector('.dc-sel-batch-info');
    els.hiddenSel = root.querySelector('.dc-hidden-sel');
    els.hiddenCount = root.querySelector('.dc-hidden-count');
    els.viewHidden = root.querySelector('.dc-view-hidden');
    els.clearHidden = root.querySelector('.dc-clear-hidden');
    els.viewSelBanner = root.querySelector('.dc-view-sel-banner');
    els.backFilter = root.querySelector('.dc-back-filter');
    els.listBody = root.querySelector('.dc-list-body');
    els.checkAll = root.querySelector('.dc-check-all');
    els.statusLoading = root.querySelector('.dc-status-loading');
    els.statusError = root.querySelector('.dc-status-error');
    els.statusEmpty = root.querySelector('.dc-status-empty');
    els.moreWrap = root.querySelector('.dc-more-wrap');
    els.more = root.querySelector('.dc-more');
    els.progressModal = root.querySelector('.dc-progress-modal');
    els.progSummary = root.querySelector('.dc-prog-summary');
    els.progOverall = root.querySelector('.dc-prog-overall');
    els.progCurrent = root.querySelector('.dc-prog-current');
    els.progFile = root.querySelector('.dc-prog-file');
    els.progWarn = root.querySelector('.dc-prog-warn');
    els.progCancel = root.querySelector('.dc-prog-cancel');
    els.progHint = root.querySelector('.dc-prog-hint');
    els.failModal = root.querySelector('.dc-fail-modal');
    els.failTitle = root.querySelector('#dc-fail-title');
    els.failSummary = root.querySelector('.dc-fail-summary');
    els.failDetail = root.querySelector('.dc-fail-detail');
    els.failList = root.querySelector('.dc-fail-list');
    els.failGhWrap = root.querySelector('.dc-fail-gh-wrap');
    els.failClose = root.querySelector('.dc-fail-close');
    els.failClose2 = root.querySelector('.dc-fail-close2');
    els.failRetryAll = root.querySelector('.dc-fail-retry-all');
    els.batchModal = root.querySelector('.dc-batch-modal');
    els.batchNote = root.querySelector('.dc-batch-note');
    els.batchList = root.querySelector('.dc-batch-list');
    els.batchClose = root.querySelector('.dc-batch-close');
    els.batchClose2 = root.querySelector('.dc-batch-close2');
    els.toast = root.querySelector('.dc-toast');

    applyTheme();
    bindEvents();
    loadData();
  }

  // 公开纯逻辑与内部测试钩子（不依赖网络即可单测）
  var api = {
    filterFiles: filterFiles,
    planBatches: planBatches,
    blobMatchesSize: blobMatchesSize,
    isLfsPointerText: isLfsPointerText,
    errText: errText,
    fmtBytes: fmtBytes,
    MAX_BYTES: MAX_BYTES,
    _state: state,
    _acquireFile: acquireFile,
    _startBatch: startBatch,
    _resetBatchRuntime: resetBatchRuntime,
    _refreshSelectionUI: refreshSelectionUI,
    _computeList: computeList,
    _render: render,
    _renderMore: renderMore,
    _updateStats: updateStats,
    _showSingleFailureModal: showSingleFailureModal
  };
  if (typeof window !== 'undefined') window.SudaDownloadCenter = api;
  if (typeof module !== 'undefined' && module.exports) module.exports = api;

  if (typeof document !== 'undefined') {
    if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', boot);
    else boot();
  }
})();
