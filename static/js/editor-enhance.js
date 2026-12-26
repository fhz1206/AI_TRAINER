/* editor-enhance.js — 测试代码编辑器的能力增强层
 *
 * 在 check.js 的基础上（不重写原高亮引擎）做增量增强：
 *  1. 撤销/重做栈（Ctrl+Z / Ctrl+Y），支持中文输入法组合结束才落栈
 *  2. 查找与替换（Ctrl+F / Ctrl+H），高亮全部命中 + 计数
 *  3. 光标所在行高亮、当前行/列/字符/行数状态栏
 *  4. Tab / Shift+Tab 多行缩进与反缩进，Enter 自动保持缩进
 *  5. Ctrl+/ 行注释切换，Shift+Alt+F 简易整篇格式化（按冒号缩进推断）
 *  6. Ctrl+Enter 直接运行
 *  7. 语法错误行标记（运行失败时给出行号提示）
 *  8. AI 代码助手（/api/assistant/status 与 /api/assistant/chat）
 *
 * 所有状态挂在 window.EditorEnhance 上，供 check.js 调用。
 */
(function () {
  'use strict';

  var NL = '\n';
  var MAX_HISTORY = 200;
  var history = [];
  var historyIndex = -1;
  var composing = false;
  var composingSnapshot = null;

  function $(id) { return document.getElementById(id); }

  function editor() { return $('testCode'); }

  // ---------- 撤销/重做 ----------
  function snapshot() {
    var ed = editor();
    if (!ed) return;
    var val = ed.value;
    if (historyIndex >= 0 && history[historyIndex] === val) return;
    history = history.slice(0, historyIndex + 1);
    history.push(val);
    if (history.length > MAX_HISTORY) history.shift();
    historyIndex = history.length - 1;
    updateUndoButtons();
  }

  function restore(idx) {
    if (idx < 0 || idx >= history.length) return;
    var ed = editor();
    var pos = ed.selectionStart;
    ed.value = history[idx];
    historyIndex = idx;
    ed.selectionStart = ed.selectionEnd = Math.min(pos, ed.value.length);
    refreshAll();
    updateUndoButtons();
  }

  function undo() { if (historyIndex > 0) restore(historyIndex - 1); }
  function redo() { if (historyIndex < history.length - 1) restore(historyIndex + 1); }

  function updateUndoButtons() {
    var ub = $('undoBtn'), rb = $('redoBtn');
    if (ub) ub.disabled = historyIndex <= 0;
    if (rb) rb.disabled = historyIndex >= history.length - 1;
  }

  // ---------- 状态栏 ----------
  function updateCursorStatus() {
    var ed = editor();
    if (!ed) return;
    var pos = ed.selectionStart;
    var before = ed.value.slice(0, pos);
    var line = before.split(NL).length;
    var col = pos - before.lastIndexOf(NL);
    var posEl = $('cursorPos');
    if (posEl) posEl.textContent = '行 ' + line + ', 列 ' + col;
    var stats = $('codeStats');
    if (stats) {
      var lines = ed.value.split(NL).length;
      stats.textContent = ed.value.length + ' 字符 · ' + lines + ' 行';
    }
    highlightCurrentLine(line);
  }

  function highlightCurrentLine(line) {
    var ed = editor();
    var cl = $('currentLine');
    if (!ed || !cl) return;
    var style = window.getComputedStyle(ed);
    var lh = parseFloat(style.lineHeight) || 22.4;
    var padTop = parseFloat(style.paddingTop) || 0;
    cl.style.height = lh + 'px';
    cl.style.top = (padTop + (line - 1) * lh - ed.scrollTop) + 'px';
    cl.style.display = 'block';
  }

  function refreshAll() {
    if (typeof window.refreshEditor === 'function') window.refreshEditor();
    updateCursorStatus();
    if (findState.query) doFind(false, true);
  }

  // ---------- 查找替换 ----------
  var findState = { query: '', matches: [], index: 0 };

  function toggleFindBar(show) {
    var bar = $('findBar');
    if (!bar) return;
    var willShow = (typeof show === 'boolean') ? show : bar.style.display === 'none';
    bar.style.display = willShow ? 'flex' : 'none';
    if (willShow) {
      var input = $('findInput');
      var ed = editor();
      var sel = ed.value.substring(ed.selectionStart, ed.selectionEnd);
      if (sel && sel.indexOf(NL) === -1) input.value = sel;
      input.focus();
      input.select();
      doFind(false);
    }
  }

  function doFind(selectNext, silent) {
    var ed = editor();
    var input = $('findInput');
    if (!ed || !input) return;
    var q = input.value;
    findState.query = q;
    var countEl = $('findCount');
    if (!q) {
      findState.matches = [];
      if (countEl) countEl.textContent = '';
      if (typeof window.clearFindHighlights === 'function') window.clearFindHighlights();
      return;
    }
    var matches = [];
    var lowerText = ed.value.toLowerCase();
    var lowerQ = q.toLowerCase();
    var p = 0;
    while (true) {
      var i = lowerText.indexOf(lowerQ, p);
      if (i === -1) break;
      matches.push(i);
      p = i + Math.max(1, q.length);
      if (matches.length > 5000) break;
    }
    findState.matches = matches;
    if (!matches.length) {
      if (countEl) countEl.textContent = '无匹配';
      if (typeof window.clearFindHighlights === 'function') window.clearFindHighlights();
      return;
    }
    // 选出当前匹配：优先选中光标之后最近的
    if (!silent) {
      var from = ed.selectionEnd;
      var idx = matches.findIndex(function (m) { return m >= from; });
      findState.index = idx === -1 ? 0 : idx;
    }
    findState.index = ((findState.index % matches.length) + matches.length) % matches.length;
    if (countEl) countEl.textContent = (findState.index + 1) + ' / ' + matches.length;
    if (selectNext || !silent) {
      var pos = matches[findState.index];
      ed.selectionStart = pos;
      ed.selectionEnd = pos + q.length;
      scrollSelectionIntoView(ed, pos);
      updateCursorStatus();
    }
    if (typeof window.renderFindHighlights === 'function') {
      window.renderFindHighlights(matches.map(function (pos) { return { start: pos, length: q.length }; }));
    }
  }

  function onFindKey(e) {
    if (e.key === 'Enter') {
      e.preventDefault();
      if (e.shiftKey) {
        findState.index -= 2;
        if (findState.index < -1) findState.index = -1;
      }
      doFind(true);
    } else if (e.key === 'Escape') {
      toggleFindBar(false);
    }
  }

  function scrollSelectionIntoView(ed, pos) {
    var before = ed.value.slice(0, pos);
    var line = before.split(NL).length;
    var lh = parseFloat(window.getComputedStyle(ed).lineHeight) || 22.4;
    var top = (line - 1) * lh;
    if (top < ed.scrollTop + lh) ed.scrollTop = Math.max(0, top - lh * 2);
    else if (top > ed.scrollTop + ed.clientHeight - lh * 2) ed.scrollTop = top - ed.clientHeight + lh * 3;
  }

  function replaceSelection(ed, replacement) {
    var start = ed.selectionStart, end = ed.selectionEnd;
    ed.value = ed.value.slice(0, start) + replacement + ed.value.slice(end);
    ed.selectionStart = start;
    ed.selectionEnd = start + replacement.length;
    refreshAll();
    snapshot();
  }

  function doReplaceOne() {
    var ed = editor();
    var q = $('findInput').value, rep = $('replaceInput').value;
    if (!q || !findState.matches.length) return;
    var pos = findState.matches[findState.index];
    if (ed.selectionStart === pos && ed.selectionEnd === pos + q.length) {
      replaceSelection(ed, rep);
      doFind(false);
    } else {
      doFind(true);
    }
  }

  function doReplaceAll() {
    var ed = editor();
    var q = $('findInput').value, rep = $('replaceInput').value;
    if (!q) return;
    var re = new RegExp(q.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'), 'gi');
    var beforeCount = findState.matches.length;
    ed.value = ed.value.replace(re, rep);
    refreshAll();
    snapshot();
    var countEl = $('findCount');
    if (countEl) countEl.textContent = '已替换 ' + beforeCount + ' 处';
  }

  // ---------- 缩进 / 注释 / 格式化 ----------
  function getLineRange(ed) {
    var start = ed.value.lastIndexOf(NL, ed.selectionStart - 1) + 1;
    var endIdx = ed.value.indexOf(NL, ed.selectionEnd);
    var end = endIdx === -1 ? ed.value.length : endIdx;
    return [start, end];
  }

  function indentSelection(outdent) {
    var ed = editor();
    var range = getLineRange(ed);
    var block = ed.value.slice(range[0], range[1]);
    var lines = block.split(NL);
    var changed = lines.map(function (l) {
      if (outdent) {
        if (l.startsWith('    ')) return l.slice(4);
        if (l.startsWith('\t')) return l.slice(1);
        return l.replace(/^ {1,3}/, '');
      }
      return '    ' + l;
    });
    var newBlock = changed.join(NL);
    var delta = newBlock.length - block.length;
    ed.value = ed.value.slice(0, range[0]) + newBlock + ed.value.slice(range[1]);
    ed.selectionStart = range[0];
    ed.selectionEnd = range[0] + newBlock.length;
    if (delta === 0) { /* 无变化 */ }
    refreshAll();
    snapshot();
  }

  function toggleComment() {
    var ed = editor();
    var range = getLineRange(ed);
    var lines = ed.value.slice(range[0], range[1]).split(NL);
    var allCommented = lines.every(function (l) { return l.trim() === '' || l.trimStart().startsWith('#'); });
    var changed = lines.map(function (l) {
      if (l.trim() === '') return l;
      if (allCommented) return l.replace(/^(\s*)#\s?/, '$1');
      return l.replace(/^(\s*)/, '$1# ');
    });
    var newBlock = changed.join(NL);
    ed.value = ed.value.slice(0, range[0]) + newBlock + ed.value.slice(range[1]);
    ed.selectionStart = range[0];
    ed.selectionEnd = range[0] + newBlock.length;
    refreshAll();
    snapshot();
  }

  function formatCode() {
    var ed = editor();
    var lines = ed.value.split(NL);
    var out = [];
    var indent = 0;
    lines.forEach(function (line) {
      var t = line.trim();
      if (!t) { out.push(''); return; }
      if (/^(elif|else|except|finally)\b/.test(t)) indent = Math.max(0, indent - 1);
      out.push('    '.repeat(indent) + t);
      if (t.endsWith(':') && !t.startsWith('#')) indent += 1;
      if (/^(return|break|continue|pass|raise)\b/.test(t)) indent = Math.max(0, indent - 1);
    });
    ed.value = out.join(NL);
    refreshAll();
    snapshot();
  }

  // ---------- 键盘处理 ----------
  function onKeyDown(e) {
    var ed = editor();
    if (!ed) return;
    var ctrl = e.ctrlKey || e.metaKey;

    if (ctrl && !e.shiftKey && e.key.toLowerCase() === 'z') { e.preventDefault(); undo(); return; }
    if (ctrl && (e.key.toLowerCase() === 'y' || (e.shiftKey && e.key.toLowerCase() === 'z'))) { e.preventDefault(); redo(); return; }
    if (ctrl && e.key.toLowerCase() === 'f') { e.preventDefault(); toggleFindBar(true); return; }
    if (ctrl && e.key.toLowerCase() === 'h') { e.preventDefault(); toggleFindBar(true); $('replaceInput').focus(); return; }
    if (ctrl && e.key === '/') { e.preventDefault(); toggleComment(); return; }
    if (ctrl && e.key === 'Enter') { e.preventDefault(); if (typeof window.runTest === 'function' && !window.isRunning) window.runTest(); return; }
    if (e.shiftKey && e.altKey && e.key.toLowerCase() === 'f') { e.preventDefault(); formatCode(); return; }

    if (e.key === 'Tab') {
      e.preventDefault();
      if (ed.selectionStart !== ed.selectionEnd && ed.value.slice(ed.selectionStart, ed.selectionEnd).indexOf(NL) !== -1) {
        indentSelection(e.shiftKey);
      } else if (e.shiftKey) {
        var ls = ed.value.lastIndexOf(NL, ed.selectionStart - 1) + 1;
        var seg = ed.value.slice(ls, ed.selectionStart);
        var m = seg.match(/ {1,4}$/);
        if (m) {
          ed.value = ed.value.slice(0, ed.selectionStart - m[0].length) + ed.value.slice(ed.selectionStart);
          ed.selectionStart = ed.selectionEnd = ed.selectionStart - m[0].length;
          refreshAll();
        }
      } else {
        var s = ed.selectionStart, ee = ed.selectionEnd;
        ed.value = ed.value.slice(0, s) + '    ' + ed.value.slice(ee);
        ed.selectionStart = ed.selectionEnd = s + 4;
        refreshAll();
        snapshot();
      }
      return;
    }

    if (e.key === 'Enter') {
      var start = ed.selectionStart;
      var lineStart = ed.value.lastIndexOf(NL, start - 1) + 1;
      var curLine = ed.value.slice(lineStart, start);
      var indentMatch = curLine.match(/^(\s*)/);
      var extra = /:\s*$/.test(curLine) ? '    ' : '';
      if (indentMatch && (indentMatch[1] || extra)) {
        e.preventDefault();
        var ins = NL + indentMatch[1] + extra;
        ed.value = ed.value.slice(0, start) + ins + ed.value.slice(ed.selectionEnd);
        ed.selectionStart = ed.selectionEnd = start + ins.length;
        refreshAll();
        snapshot();
      }
      return;
    }

    // 括号自动配对
    if (e.key === '(' || e.key === '[' || e.key === '{' || e.key === '"' || e.key === "'") {
      if (ed.selectionStart !== ed.selectionEnd) return;
      var close = { '(': ')', '[': ']', '{': '}', '"': '"', "'": "'" }[e.key];
      var pos = ed.selectionStart;
      var next = ed.value[pos] || '';
      if (next && next !== close && next !== NL && /[\w)]/.test(next)) return;
      if (next === close) { // 跳过已有右括号
        e.preventDefault();
        ed.selectionStart = ed.selectionEnd = pos + 1;
        return;
      }
      e.preventDefault();
      ed.value = ed.value.slice(0, pos) + e.key + close + ed.value.slice(ed.selectionEnd);
      ed.selectionStart = ed.selectionEnd = pos + 1;
      refreshAll();
      snapshot();
    }
  }

  function onKeyUp() { updateCursorStatus(); }
  function onClick() { updateCursorStatus(); }

  // ---------- 错误行定位 ----------
  function markErrorLine(line) {
    if (typeof window.setErrorLine === 'function') window.setErrorLine(line);
  }

  // ---------- AI 助手 ----------
  // 已整体迁移到 static/js/assistant-widget.js（训练页/测试页共用的通用组件）。
  // 这里不再定义任何 AI 函数，避免与组件重名相互覆盖。

  // ---------- 初始化 ----------
  function init() {
    var ed = editor();
    if (!ed) return;
    // 先接管 check.js 的绑定：check.js 以 defer 加载，本文件同属 defer 且在其后
    ed.addEventListener('keydown', onKeyDown);
    ed.addEventListener('keyup', onKeyUp);
    ed.addEventListener('click', onClick);
    ed.addEventListener('compositionstart', function () { composing = true; });
    ed.addEventListener('compositionend', function () { composing = false; refreshAll(); snapshot(); });
    ed.addEventListener('input', function () {
      if (composing) return;
      updateCursorStatus();
      if (!history.length) snapshot();
    });
    ed.addEventListener('scroll', function () { highlightCurrentLine(lastLine()); });

    // 首次同步历史与状态
    syncFromTemplate();
    updateUndoButtons();
    updateCursorStatus();

  }

  function lastLine() {
    var ed = editor();
    var before = ed.value.slice(0, ed.selectionStart);
    return before.split(NL).length;
  }

  function syncFromTemplate() {
    var ed = editor();
    if (!ed) return;
    history = [ed.value];
    historyIndex = 0;
  }

  // 挂到 window 供 HTML 内联 onclick/onkeydown 调用（IIFE 作用域内的函数默认不可见）
  Object.assign(window, {
    editorUndo: undo,
    editorRedo: redo,
    toggleFindBar: toggleFindBar,
    doFind: doFind,
    onFindKey: onFindKey,
    doReplaceOne: doReplaceOne,
    doReplaceAll: doReplaceAll,
    formatEditorTab: formatCode
  });

  // 暴露给 check.js 调用
  window.EditorEnhance = {
    init: init,
    snapshot: snapshot,
    refreshAll: refreshAll,
    focusEditor: function () { var ed = editor(); if (ed) ed.focus(); },
    setValue: function (val) { var ed = editor(); if (ed) { ed.value = val; refreshAll(); snapshot(); } },
    getAi: function () { return ai; }
  };

  // check.js 以 defer 加载且先于本文件，DOMContentLoaded 时它已完成首次模板填充
  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', function () { setTimeout(init, 0); });
  } else {
    setTimeout(init, 0);
  }
})();
