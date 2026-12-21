/*!
 * 下载中心前端 —— 苏大材化完全指南（vanilla JS，无构建，无外部运行时依赖）
 *
 * 功能：按分类/文件夹筛选、搜索、多选（跨筛选保留）、全选当前结果、
 *       原文件单独下载、浏览器端打包 ZIP（保留中文目录结构）、批量下载。
 * 依赖：JSZip（本地 vendored，见 jszip.min.js，MIT/GPLv3 双许可）。
 * 数据：site/downloads.json，结构 {"files":[{"path","size","url","source"}]}。
 *       path 相对 docs；url 为可跨域 fetch 的绝对地址；source 为 GitHub blob 绝对地址。
 *
 * 页面支持 ?path=材化部课程/无机化学 目录预筛；清单固定从同站 ../downloads.json 获取。
 */
(function () {
  'use strict';

  var CHUNK = 300;                      // 列表每次渲染条数
  var FETCH_TIMEOUT = 60000;            // 单次请求超时（毫秒）
  var MAX_RETRIES = 1;                  // 瞬时错误自动重试次数
  var WARN_BYTES = 150 * 1024 * 1024;   // 打包前警告阈值
  var MAX_BYTES = 400 * 1024 * 1024;    // 打包硬上限
  // 与 hooks/downloads.py 的 CATEGORY_DIRS 顺序保持一致
  var PREFERRED_CATS = ['材化部课程', '材化部学习', '材化部书籍', '材化部资料'];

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
  // 类别短文案：材化部课程 → 课程，便于手机端单行展示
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

  /* ── 状态 ──────────────────────────────────────────── */
  var state = {
    root: null, els: {},
    files: [], byPath: new Map(), list: [],
    selected: new Set(),
    cat: '', folder: '', search: '',
    jsonUrl: '', loaded: false, busy: false,
    abort: null, lastFailures: [], lastBatchFiles: []
  };

  /* ── 安全校验：仅同源清单、仅安全协议、拒绝路径穿越 ───── */
  var LOOPBACK_HOSTS = { 'localhost': 1, '127.0.0.1': 1, '[::1]': 1, '::1': 1 };

  function isSafeSourceUrl(raw) {
    try {
      var u = new URL(raw);
      if (u.username || u.password) return false;
      if (u.protocol === 'https:') return true;
      // 允许本机回环 http（仅本地预览/测试；浏览器将其视为安全上下文）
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

  /* ── 骨架 ──────────────────────────────────────────── */
  var SKELETON = '' +
    '<div class="dc-toolbar">' +
    '  <div class="dc-cats" role="group" aria-label="按分类筛选"></div>' +
    '  <div class="dc-toolbar-row">' +
    '    <div class="dc-search-wrap">' + svgSearch +
    '      <input class="dc-search" type="search" placeholder="搜索文件名或路径…" aria-label="搜索文件名或路径">' +
    '      <button class="dc-search-clear" type="button" aria-label="清除搜索">✕</button>' +
    '    </div>' +
    '    <div class="dc-folder-wrap">' +
    '      <select class="dc-folder" aria-label="按文件夹筛选"></select>' +
    '    </div>' +
    '    <button class="dc-btn dc-btn-ghost dc-btn-sm dc-reset" type="button">清除筛选</button>' +
    '  </div>' +
    '  <div class="dc-stats">共 <b class="dc-total-count">0</b> 个文件<span class="dc-shown"> · 显示 <b class="dc-shown-count">0</b></span></div>' +
    '</div>' +
    '<div class="dc-selection" hidden>' +
    '  <span class="dc-sel-info">已选 <b class="dc-sel-count">0</b> 个文件 · 共 <b class="dc-sel-size">0 B</b></span>' +
    '  <div class="dc-sel-actions">' +
    '    <button class="dc-btn dc-btn-sm dc-sel-all" type="button">全选当前</button>' +
    '    <button class="dc-btn dc-btn-sm dc-btn-ghost dc-sel-clear" type="button">清空</button>' +
    '    <button class="dc-btn dc-btn-sm dc-btn-primary dc-sel-dl" type="button">打包下载 (ZIP)</button>' +
    '  </div>' +
    '</div>' +
    '<div class="dc-list" role="group" aria-label="文件列表">' +
    '  <div class="dc-list-head">' +
    '    <label class="dc-cb"><input type="checkbox" class="dc-check dc-check-all" aria-label="全选当前结果"><span class="dc-checkbox">' + svgCheck + '</span></label>' +
    '    <div class="dc-col-file">文件</div>' +
    '    <div class="dc-col-size">大小</div>' +
    '    <div class="dc-col-act">操作</div>' +
    '  </div>' +
    '  <div class="dc-list-body"></div>' +
    '</div>' +
    '<div class="dc-status dc-status-loading"><div class="dc-spinner"></div><span>正在加载文件列表…</span></div>' +
    '<div class="dc-status dc-status-error" hidden></div>' +
    '<div class="dc-status dc-status-empty" hidden>没有符合条件的文件</div>' +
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
    '    <div class="dc-dlg-foot"><span class="dc-dlg-hint dc-prog-hint"></span><button class="dc-btn dc-prog-cancel" type="button">取消</button></div>' +
    '  </div>' +
    '</div>' +
    '<div class="dc-overlay dc-fail-modal" hidden>' +
    '  <div class="dc-dialog" role="dialog" aria-modal="true" aria-labelledby="dc-fail-title">' +
    '    <div class="dc-dlg-head"><h3 id="dc-fail-title">部分文件下载失败</h3><button class="dc-dlg-close dc-fail-close" type="button" aria-label="关闭">✕</button></div>' +
    '    <div class="dc-dlg-body">' +
    '      <p class="dc-note dc-note--danger">本次未生成 ZIP。可重试原批次全部文件，或单独重试 / 前往 GitHub 下载。</p>' +
    '      <ul class="dc-fail-list"></ul>' +
    '    </div>' +
    '    <div class="dc-dlg-foot"><button class="dc-btn dc-fail-retry-all" type="button">重试完整批次</button><button class="dc-btn dc-btn-ghost dc-fail-close2" type="button">关闭</button></div>' +
    '  </div>' +
    '</div>' +
    '<div class="dc-toast" role="status"></div>';

  /* ── 下载核心 ──────────────────────────────────────── */
  function toMediaUrl(url) {
    try {
      var u = new URL(url);
      if (u.hostname === 'raw.githubusercontent.com') {
        var parts = u.pathname.split('/').filter(Boolean); // [owner, repo, ref, ...]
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
    var attempt = 0; var lastErr;
    return (function next() {
      return doFetch(url, signal, onProgress).catch(function (e) {
        lastErr = e;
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
    return blob.slice(0, 512).text().then(function (head) {
      return /git-lfs\.github\.com\/spec|^version https?:\/\/git-lfs/i.test(head);
    }).catch(function () { return false; });
  }

  // 获取并校验单个文件，返回 { blob }；失败抛出带 code 的错误。
  function acquireFile(file, signal, onProgress) {
    return fetchBlobWithProgress(file.url, signal, onProgress).then(function (blob) {
      return isLfsPointer(blob).then(function (lfs) {
        if (lfs) {
          var media = toMediaUrl(file.url);
          if (media) {
            return fetchBlobWithProgress(media, signal, onProgress).then(function (b2) {
              return { blob: b2, via: 'media', lfs: true };
            }).catch(function () {
              var e = new Error('lfs'); e.code = 'lfs'; e.source = file.source; e.url = file.url; throw e;
            });
          }
          var e2 = new Error('lfs'); e2.code = 'lfs'; e2.source = file.source; e2.url = file.url; throw e2;
        }
        if (file.size && file.size > 0 && blob.size !== file.size) {
          var se = new Error('size'); se.code = 'size'; se.expected = file.size; se.got = blob.size; se.source = file.source; se.url = file.url; throw se;
        }
        if (blob.size === 0 && file.size && file.size > 0) {
          var z = new Error('size'); z.code = 'size'; z.expected = file.size; z.got = 0; z.source = file.source; z.url = file.url; throw z;
        }
        return { blob: blob, via: 'url', lfs: false };
      });
    });
  }

  function errText(e) {
    switch (e.code) {
      case 'lfs': return 'Git LFS 指针文件（需前往 GitHub 下载）';
      case 'size': return '文件大小不符（期望 ' + fmtBytes(e.expected) + '，实际 ' + fmtBytes(e.got) + '）';
      case 'http': return 'HTTP 状态码 ' + (e.status || '?');
      case 'network': return '网络错误，请检查网络后重试';
      case 'timeout': return '请求超时';
      case 'abort': return '已取消';
      default: return e.message || '未知错误';
    }
  }

  function openInNewTab(url) {
    if (!url) return;
    var a = document.createElement('a');
    a.href = url; a.target = '_blank'; a.rel = 'noopener noreferrer';
    document.body.appendChild(a); a.click(); a.remove();
  }

  function saveBlob(blob, name) {
    var a = document.createElement('a');
    var url = URL.createObjectURL(blob);
    a.href = url; a.download = name; a.rel = 'noopener';
    document.body.appendChild(a); a.click(); a.remove();
    setTimeout(function () { URL.revokeObjectURL(url); }, 10000);
  }

  /* ── 渲染 ──────────────────────────────────────────── */
  function rowHtml(f) {
    var on = state.selected.has(f.path);
    var ico = iconFor(extOf(f.path));
    var name = basename(f.path), dir = dirOf(f.path);
    return '<div class="dc-row' + (on ? ' is-selected' : '') + '" data-path="' + esc(f.path) + '" role="listitem">' +
      '<label class="dc-cb"><input type="checkbox" class="dc-check" data-path="' + esc(f.path) + '"' + (on ? ' checked' : '') + ' aria-label="选择 ' + esc(name) + '"><span class="dc-checkbox">' + svgCheck + '</span></label>' +
      '<span class="dc-ico ' + ico.cls + '">' + ico.label + '</span>' +
      '<div class="dc-file-info"><span class="dc-name" title="' + esc(f.path) + '">' + esc(name) + '</span>' +
      '<span class="dc-sub"><span class="dc-path" title="' + esc(dir) + '">' + esc(dir) + '</span>' +
      '<span class="dc-size-m">' + fmtBytes(f.size) + '</span></span></div>' +
      '<span class="dc-size">' + fmtBytes(f.size) + '</span>' +
      '<div class="dc-actions">' +
      '<button class="dc-btn dc-btn-sm dc-dl" type="button">下载</button>' +
      (f.source ? '<a class="dc-gh" href="' + esc(f.source) + '" target="_blank" rel="noopener noreferrer" title="在 GitHub 查看/下载">' + svgGithub + '</a>' : '') +
      '</div>' +
      '</div>';
  }

  function computeList() {
    var q = state.search.trim().toLowerCase();
    state.list = state.files.filter(function (f) {
      if (state.cat && topSegment(f.path) !== state.cat) return false;
      if (state.folder && !(f.path === state.folder || f.path.indexOf(state.folder + '/') === 0)) return false;
      if (q && f.path.toLowerCase().indexOf(q) === -1) return false;
      return true;
    });
    state.list.sort(function (a, b) { return collator.compare(a.path, b.path); });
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
  }

  function updateMoreVisibility() { state.els.moreWrap.hidden = state.els.listBody.children.length >= state.list.length; }
  function updateStats() {
    state.els.totalCount.textContent = state.files.length;
    state.els.shownCount.textContent = state.els.listBody.children.length + ' / ' + state.list.length;
  }
  function updateEmptyState() { state.els.statusEmpty.hidden = state.list.length !== 0; }

  /* ── 选择 ──────────────────────────────────────────── */
  function refreshSelectionUI() {
    var n = state.selected.size, size = 0, unknown = 0;
    state.selected.forEach(function (p) {
      var f = state.byPath.get(p); if (!f) return;
      if (f.size > 0) size += f.size; else unknown++;
    });
    state.els.selCount.textContent = n;
    state.els.selSize.textContent = fmtBytes(size) + (unknown ? ' + ' + unknown + ' 个未知' : '');
    state.els.selection.hidden = n === 0;
    syncBarSpacer();
    updateSelectAll();
    syncVisibleRows();
  }
  // 固定底栏不遮挡列表最后一行：按底栏实际高度给容器留出底部空间
  function syncBarSpacer() {
    var sel = state.els.selection;
    var h = sel.hidden ? 0 : sel.offsetHeight;
    state.root.style.paddingBottom = h ? (h + 16) + 'px' : '';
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
    if (btn) { btn.disabled = true; btn.textContent = '下载中…'; }
    acquireFile(file, null).then(function (r) {
      saveBlob(r.blob, basename(file.path));
      toast('开始下载：' + basename(file.path));
    }).catch(function (e) {
      if (e.code === 'abort') return;
      toast('下载失败：' + errText(e) + '。可点行尾 GitHub 图标前往源文件。');
    }).then(function () {
      if (btn) { btn.disabled = false; btn.textContent = '下载'; }
    });
  }

  /* ── 批量打包 ──────────────────────────────────────── */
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
      for (var j = 1; j < dirs.length; j++) if (dirs[j][i] !== seg) { same = false; break; }
      if (same) acc.push(seg); else break;
    }
    return acc.join('/');
  }
  function zipNameFor(files) {
    var dir = commonDir(files);
    if (dir) return basename(dir) + '.zip';
    var d = new Date(), p = function (n) { return String(n).padStart(2, '0'); };
    return '苏大材化下载_' + d.getFullYear() + p(d.getMonth() + 1) + p(d.getDate()) + '.zip';
  }

  function onBatch() {
    var files = selectedFiles();
    if (!files.length) { toast('请先勾选要下载的文件'); return; }
    var total = totalSize(files);
    if (total > MAX_BYTES) { showBlockModal(files, total); return; }
    startBatch(files, total);
  }

  function showBlockModal(files, total) {
    var list = state.els.failList;
    list.innerHTML = '';
    var li = document.createElement('li');
    li.className = 'dc-fail-item';
    li.innerHTML = '<div class="dc-fail-name">已选 ' + files.length + ' 个文件，共 ' + fmtBytes(total) + '</div>' +
      '<div class="dc-fail-reason">超过单次打包上限 ' + fmtBytes(MAX_BYTES) + '，未开始下载。</div>';
    list.appendChild(li);
    state.els.failTitle.textContent = '选择超过大小上限';
    state.els.failNote.textContent = '请缩小范围分批选择并打包（例如按文件夹或分类分批），每批不超过 ' + fmtBytes(MAX_BYTES) +
      '；也可改用每个文件行尾的「下载」按钮单独下载。';
    state.els.failNote.hidden = false;
    state.els.failRetryAll.hidden = true;
    state.lastFailures = [];
    state.lastBatchFiles = [];
    showOverlay(state.els.failModal);
  }

  function startBatch(files, total) {
    if (state.busy) return;
    if (!(total <= MAX_BYTES)) { showBlockModal(files, total); return; }
    if (typeof JSZip === 'undefined') { toast('打包组件（JSZip）加载失败，请改用单个下载或刷新页面'); return; }
    state.busy = true;
    state.lastBatchFiles = files.slice();
    state.abort = new AbortController();
    var zip = new JSZip();
    var failures = [];
    var doneFiles = 0, doneBytes = 0, aborted = false;

    openProgress(files.length, total);
    if (total > WARN_BYTES) state.els.progWarn.hidden = false;

    var loop = Promise.resolve();
    files.forEach(function (f) {
      loop = loop.then(function () {
        if (state.abort.signal.aborted) { aborted = true; return; }
        setProgressFile('下载中：' + f.path, 0, 0);
        resetCurrentProgress();
        return acquireFile(f, state.abort.signal, function (recv) {
          setCurrentProgress(recv, f.size);
        }).then(function (r) {
          zip.file(f.path, r.blob);
          doneFiles++; doneBytes += f.size || r.blob.size;
          setOverall(doneFiles, files.length, doneBytes, total);
        }).catch(function (e) {
          if (e.code === 'abort') { aborted = true; return; }
          failures.push({ file: f, err: e });
        });
      });
    });

    loop.then(function () {
      if (aborted) { closeProgress(); toast('已取消'); return; }
      if (failures.length) { closeProgress(); showFailuresModal(failures, files); return; }
      // 生成 ZIP（STORE，无需压缩；PDF 等已压缩格式零额外开销）
      setProgressFile('正在生成 ZIP…', 0, 0);
      setOverallIndeterminate();
      state.els.progCancel.disabled = true;
      state.els.progHint.textContent = '正在打包，请稍候…';
      return zip.generateAsync({ type: 'blob', compression: 'STORE', streamFiles: true, mimeType: 'application/zip' }, function (meta) {
        if (meta && typeof meta.percent === 'number') setZipProgress(meta.percent);
      }).then(function (out) {
        closeProgress();
        saveBlob(out, zipNameFor(files));
        toast('已打包下载 ' + files.length + ' 个文件');
      });
    }).then(function () {
      state.busy = false;
      state.abort = null;
    });
  }

  /* ── 进度弹窗 ──────────────────────────────────────── */
  function openProgress(n, total) {
    state.els.progWarn.hidden = true;
    state.els.progCancel.disabled = false;
    state.els.progHint.textContent = '';
    setOverall(0, n, 0, total);
    setProgressFile('准备中…', 0, 0);
    resetCurrentProgress();
    showOverlay(state.els.progressModal);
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

  /* ── 失败弹窗 ──────────────────────────────────────── */
  function showFailuresModal(failures, originalFiles) {
    state.lastFailures = failures;
    state.lastBatchFiles = originalFiles.slice();
    var list = state.els.failList;
    list.innerHTML = '';
    failures.forEach(function (item, idx) {
      var li = document.createElement('li');
      li.className = 'dc-fail-item';
      li.innerHTML = '<div class="dc-fail-name">' + esc(item.file.path) + '</div>' +
        '<div class="dc-fail-reason">' + esc(errText(item.err)) + '</div>' +
        '<div class="dc-fail-actions">' +
        '<button class="dc-btn dc-btn-sm dc-fail-retry" type="button" data-idx="' + idx + '">单独重试</button>' +
        '<button class="dc-btn dc-btn-sm dc-btn-ghost dc-fail-gh" type="button" data-idx="' + idx + '">前往 GitHub</button>' +
        '</div>';
      list.appendChild(li);
    });
    state.els.failTitle.textContent = failures.length + ' 个文件下载失败';
    state.els.failNote.textContent = '本次未生成 ZIP。点「重试完整批次」将重新下载原批次全部 ' + originalFiles.length +
      ' 个文件，确保 ZIP 完整；也可单独重试某个文件或前往 GitHub 下载。';
    state.els.failNote.hidden = false;
    state.els.failRetryAll.textContent = '重试完整批次（' + originalFiles.length + ' 个文件）';
    state.els.failRetryAll.hidden = false;
    showOverlay(state.els.failModal);
  }
  function closeFailModal() { hideOverlay(state.els.failModal); }

  /* ── 遮罩/提示 ─────────────────────────────────────── */
  function showOverlay(el) { el.hidden = false; }
  function hideOverlay(el) { el.hidden = true; }
  var toastTimer = null;
  function toast(msg) {
    var t = state.els.toast;
    t.textContent = msg;
    t.classList.add('show');
    clearTimeout(toastTimer);
    toastTimer = setTimeout(function () { t.classList.remove('show'); }, 3200);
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
      html += '<button class="dc-chip" type="button" data-cat="' + esc(c) + '" title="' + esc(c) + '" aria-label="' + esc(c) + '" aria-pressed="' + (state.cat === c ? 'true' : 'false') + '">' + esc(shortCat(c)) + '</button>';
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

  function showLoading() {
    state.els.statusLoading.hidden = false;
    state.els.statusError.hidden = true;
  }
  function hideLoading() { state.els.statusLoading.hidden = true; }

  function showLoadError(e) {
    state.els.statusError.hidden = false;
    state.els.statusError.innerHTML =
      '<span>文件列表加载失败：' + esc(e && e.message ? e.message : e) + '</span>' +
      '<span style="font-size:12px;color:var(--dc-text-3);word-break:break-all">数据地址：' + esc(state.jsonUrl) + '</span>' +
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
          safe.push({ path: path, size: Math.floor(size), url: url, source: source });
        }
        state.files = safe;
        state.byPath = new Map(state.files.map(function (f) { return [f.path, f]; }));
        applyPrefilter();
        buildCats();
        buildFolders();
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
      var chip = e.target.closest('.dc-chip'); if (!chip) return;
      state.cat = chip.getAttribute('data-cat') || '';
      var chips = els.cats.querySelectorAll('.dc-chip');
      for (var i = 0; i < chips.length; i++) chips[i].setAttribute('aria-pressed', chips[i] === chip ? 'true' : 'false');
      render();
    });

    els.folder.addEventListener('change', function () { state.folder = els.folder.value; render(); });

    els.search.addEventListener('input', debounce(function () {
      state.search = els.search.value;
      els.searchWrap.classList.toggle('has-value', !!els.search.value);
      render();
    }, 150));
    els.searchClear.addEventListener('click', function () {
      els.search.value = ''; state.search = '';
      els.searchWrap.classList.remove('has-value');
      render(); els.search.focus();
    });

    els.reset.addEventListener('click', function () {
      state.cat = ''; state.folder = ''; state.search = '';
      els.search.value = '';
      els.searchWrap.classList.remove('has-value');
      els.folder.value = '';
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
    els.selDl.addEventListener('click', onBatch);
    els.more.addEventListener('click', renderMore);

    els.listBody.addEventListener('click', function (e) {
      var dl = e.target.closest('.dc-dl');
      if (dl) {
        var row = dl.closest('.dc-row');
        var f = state.byPath.get(row.getAttribute('data-path'));
        if (f) downloadSingle(f, dl);
        return;
      }
      if (e.target.closest('.dc-gh') || e.target.closest('.dc-cb')) return;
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
      if (state.abort) state.abort.abort();
      state.els.progHint.textContent = '正在取消…';
    });

    els.failClose.addEventListener('click', closeFailModal);
    els.failClose2.addEventListener('click', closeFailModal);
    els.failRetryAll.addEventListener('click', function () {
      // 重试完整原批次，保证最终 ZIP 是原完整选择，而不是只有失败文件
      var files = state.lastBatchFiles.slice();
      if (!files.length) return;
      closeFailModal();
      startBatch(files, totalSize(files));
    });
    els.failList.addEventListener('click', function (e) {
      var retry = e.target.closest('.dc-fail-retry');
      var gh = e.target.closest('.dc-fail-gh');
      if (retry) {
        var item = state.lastFailures[Number(retry.getAttribute('data-idx'))];
        if (item) { closeFailModal(); downloadSingle(item.file, null); }
      } else if (gh) {
        var item2 = state.lastFailures[Number(gh.getAttribute('data-idx'))];
        if (item2) openInNewTab(item2.file.source || item2.file.url);
      }
    });

    els.statusError.addEventListener('click', function (e) {
      if (e.target.closest('[data-action="reload"]')) loadData();
    });

    // 弹窗遮罩：点背景或按 Esc 关闭失败弹窗
    els.failModal.addEventListener('click', function (e) { if (e.target === els.failModal) closeFailModal(); });
    document.addEventListener('keydown', function (e) {
      if (e.key === 'Escape') {
        if (!els.failModal.hidden && !state.busy) closeFailModal();
      }
    });

    if (window.matchMedia) {
      var mq = window.matchMedia('(prefers-color-scheme: dark)');
      if (mq.addEventListener) mq.addEventListener('change', applyTheme);
    }
    window.addEventListener('resize', debounce(syncBarSpacer, 100));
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
    els.reset = root.querySelector('.dc-reset');
    els.totalCount = root.querySelector('.dc-total-count');
    els.shownCount = root.querySelector('.dc-shown-count');
    els.selection = root.querySelector('.dc-selection');
    els.selCount = root.querySelector('.dc-sel-count');
    els.selSize = root.querySelector('.dc-sel-size');
    els.selAll = root.querySelector('.dc-sel-all');
    els.selClear = root.querySelector('.dc-sel-clear');
    els.selDl = root.querySelector('.dc-sel-dl');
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
    els.failNote = root.querySelector('.dc-fail-modal .dc-note');
    els.failList = root.querySelector('.dc-fail-list');
    els.failClose = root.querySelector('.dc-fail-close');
    els.failClose2 = root.querySelector('.dc-fail-close2');
    els.failRetryAll = root.querySelector('.dc-fail-retry-all');
    els.toast = root.querySelector('.dc-toast');

    applyTheme();
    bindEvents();
    loadData();
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', boot);
  else boot();
})();
