/* assistant-widget.js — 代码助手通用前端组件（训练页 + 测试页共用）
 *
 * 挂载点（页面里放好 DOM 即可，组件自动发现）：
 *   - 工具栏容器 [data-ai-bar]（包含 .ai-btn 按钮、输入框、可选 [data-ai-attach-wrap]），带 data-ai-page="test|train"
 *   - 回复面板 [data-ai-panel]（包含 [data-ai-title]、[data-ai-answer]、[data-ai-stats]、应用/复制按钮）
 *   - 状态徽标 [data-ai-badge]
 *
 * 特性（v1.3.0）：
 *   - 强制流式：POST /api/assistant/chat 返回 SSE，逐段把增量文本写入回复区
 *   - 指标显示：TTFT / 总耗时 / 输入·输出 tokens / 速度 / 上下文长度 / 最大输出
 *   - Agent 模式：显示工具调用步骤（由后端返回 agent 事件）
 *   - 多模态：管理员开启且模型支持时，出现「🖼 附图」按钮，可随提问发送图片
 *
 * 公开 API（window.AssistantWidget）：
 *   refreshStatus()          拉取 /api/assistant/status 并启用/禁用按钮
 *   action(action, page)     发起一次请求（explain/fix/complete/optimize/suggest_params/custom）
 *   closePanel(page) / applyAnswer(page) / copyAnswer(page)
 *
 * 页面扩展点（可选钩子，写在 window 上）：
 *   window.AiGetContext(page)  返回 {framework, code, question, error}
 *   window.AiApplyCode(code)   「应用到编辑器/输入框」时的回调（train 页可填到描述框）
 */
(function () {
  'use strict';

  var state = {
    configured: false,
    model: '',
    agentMode: false,
    multimodal: false,
    contextLength: 0,
    maxTokens: 0,
    busy: false,
    answers: {},     // page -> 最近一次答复文本
    images: {},      // page -> [{name, dataUrl}]
  };

  var MAX_IMAGES = 2;
  var MAX_IMAGE_SIDE = 1280;

  function $(sel, root) { return (root || document).querySelector(sel); }
  function $all(sel, root) { return Array.prototype.slice.call((root || document).querySelectorAll(sel)); }

  function escHtml(s) {
    return String(s == null ? '' : s).replace(/[&<>"']/g, function (c) {
      return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c];
    });
  }

  function fmtK(n) {
    n = Number(n) || 0;
    if (!n) return '—';
    if (n >= 1048576 && n % 1048576 === 0) return (n / 1048576) + 'M';
    if (n >= 1048576) return (n / 1048576).toFixed(1) + 'M';
    var k = n / 1024;
    return (Math.round(k * 10) / 10) + 'K';
  }

  function getPageScope(page) {
    page = page || 'test';
    return document.querySelector('[data-ai-page="' + page + '"]');
  }

  function pageOf(el) {
    var host = el && el.closest ? el.closest('[data-ai-page]') : null;
    if (host && host.dataset.aiPage) return host.dataset.aiPage;
    var bar = el && el.closest ? el.closest('[data-ai-bar]') : null;
    if (bar && bar.dataset.aiPage) return bar.dataset.aiPage;
    return 'test';
  }

  function eachBar(cb) {
    $all('[data-ai-bar]').forEach(function (bar) {
      cb(bar, bar.dataset.aiPage || 'test');
    });
  }

  function setEnabled(configured, info) {
    info = info || {};
    state.configured = !!configured;
    state.model = info.model || '';
    state.agentMode = !!info.agent_mode;
    state.multimodal = !!info.multimodal;
    state.contextLength = info.context_length || 0;
    state.maxTokens = info.max_tokens || 0;
    eachBar(function (bar) {
      bar.dataset.configured = configured ? '1' : '0';
      $all('.ai-btn', bar).forEach(function (b) { b.disabled = !configured; });
      var q = $('.ai-question', bar);
      if (q) { q.disabled = !configured; q.title = configured ? '' : '管理员未启用代码助手或未完成配置'; }
      var attach = $('[data-ai-attach-wrap]', bar);
      if (attach) attach.style.display = (configured && state.multimodal) ? '' : 'none';
    });
    var badgeText = configured
      ? '🤖 AI 助手' + (state.model ? ' · ' + state.model : '') + (state.agentMode ? ' · Agent' : '')
      : '🤖 AI 助手（未启用）';
    $all('[data-ai-badge]').forEach(function (badge) {
      badge.textContent = badgeText;
      badge.title = configured ? '管理员已开启（强制流式）' : '请联系管理员在管理面板 → 🤖 代码助手 中配置';
    });
  }

  async function refreshStatus() {
    try {
      var res = await fetch('/api/assistant/status');
      if (!res.ok) { setEnabled(false, {}); return; }
      var d = await res.json();
      if (d.status === 'success') setEnabled(!!d.configured, d);
      else setEnabled(false, {});
    } catch (e) { setEnabled(false, {}); }
  }

  function panelFor(page) {
    page = page || 'test';
    return document.querySelector('[data-ai-panel][data-ai-page="' + page + '"]');
  }

  function openPanel(page, title, text, model, showStats) {
    var panel = panelFor(page);
    if (!panel) return;
    panel.style.display = 'block';
    var t = $('[data-ai-title]', panel); if (t) t.textContent = title || '🤖 AI 回复';
    var m = $('[data-ai-model]', panel); if (m) m.textContent = model ? '模型: ' + model : '';
    var a = $('[data-ai-answer]', panel); if (a) a.textContent = text || '';
    var s = $('[data-ai-stats]', panel); if (s && !showStats) s.innerHTML = '';
    if (!text) panel.classList.add('loading');
    else panel.classList.remove('loading');
    try { panel.scrollIntoView({ behavior: 'smooth', block: 'nearest' }); } catch (e) {}
  }

  function closePanel(page) {
    var panel = panelFor(page);
    if (panel) panel.style.display = 'none';
  }

  function collectContext(page) {
    page = page || 'test';
    if (typeof window.AiGetContext === 'function') {
      try { return window.AiGetContext(page) || {}; } catch (e) {}
    }
    return {};
  }

  function setBusy(busy) {
    state.busy = busy;
    eachBar(function (bar) {
      $all('.ai-btn', bar).forEach(function (b) { b.disabled = busy || !state.configured; });
    });
  }

  // ==================== 多模态附图 ====================

  function updateImageChip(page) {
    var scope = getPageScope(page) || document;
    var imgs = state.images[page] || [];
    var nameEl = $('[data-ai-attach-name]', scope);
    var clearBtn = $('[data-ai-attach-clear]', scope);
    if (nameEl) nameEl.textContent = imgs.length ? ('已附图 ' + imgs.length + ' 张：' + imgs.map(function (i) { return i.name; }).join('、')) : '';
    if (clearBtn) clearBtn.style.display = imgs.length ? '' : 'none';
  }

  function readAndDownscale(file, maxSide) {
    return new Promise(function (resolve, reject) {
      var reader = new FileReader();
      reader.onerror = function () { reject(new Error('读取图片失败')); };
      reader.onload = function () {
        var img = new Image();
        img.onerror = function () { reject(new Error('不是有效的图片')); };
        img.onload = function () {
          var w = img.naturalWidth || img.width;
          var h = img.naturalHeight || img.height;
          var scale = Math.min(1, maxSide / Math.max(w, h));
          var cw = Math.max(1, Math.round(w * scale));
          var ch = Math.max(1, Math.round(h * scale));
          var canvas = document.createElement('canvas');
          canvas.width = cw;
          canvas.height = ch;
          var ctx = canvas.getContext('2d');
          // 透明 PNG 转 JPEG 时垫白底，避免变黑
          ctx.fillStyle = '#ffffff';
          ctx.fillRect(0, 0, cw, ch);
          ctx.drawImage(img, 0, 0, cw, ch);
          try {
            resolve(canvas.toDataURL('image/jpeg', 0.85));
          } catch (e) { reject(e); }
        };
        img.src = reader.result;
      };
      reader.readAsDataURL(file);
    });
  }

  function handleImageFiles(page, files) {
    if (!files || !files.length) return;
    var arr = Array.prototype.slice.call(files).slice(0, MAX_IMAGES);
    var jobs = arr.map(function (f) {
      if (!/^image\//.test(f.type)) return Promise.reject(new Error('仅支持图片文件'));
      if (f.size > 8 * 1024 * 1024) return Promise.reject(new Error('单张图片不能超过 8MB'));
      return readAndDownscale(f, MAX_IMAGE_SIDE).then(function (dataUrl) {
        return { name: f.name || '图片', dataUrl: dataUrl };
      });
    });
    Promise.all(jobs).then(function (list) {
      state.images[page] = list;
      updateImageChip(page);
    }).catch(function (err) {
      state.images[page] = [];
      updateImageChip(page);
      var scope = getPageScope(page) || document;
      var nameEl = $('[data-ai-attach-name]', scope);
      if (nameEl) nameEl.textContent = '⚠ ' + (err && err.message ? err.message : '图片处理失败');
    });
  }

  // ==================== 统计信息 ====================

  function renderStats(panel, stats, trace) {
    var el = panel && $('[data-ai-stats]', panel);
    if (!el) return;
    var lines = [];
    if (trace && trace.length) {
      lines.push(trace.map(function (t) {
        return '🔧 Agent 第 ' + t.step + ' 步：' + escHtml(t.tool) + ' → ' +
          (t.ok ? '通过' : '失败') + '（' + escHtml(t.summary || '') + '）';
      }).join('<br>'));
    }
    if (stats) {
      var parts = [];
      if (stats.ttft_ms) parts.push('TTFT ' + stats.ttft_ms + ' ms');
      if (stats.duration_ms) parts.push('总耗时 ' + (stats.duration_ms / 1000).toFixed(2) + ' s');
      if (stats.prompt_tokens) parts.push('输入 ' + stats.prompt_tokens + ' tok');
      if (stats.completion_tokens) parts.push('输出 ' + stats.completion_tokens + ' tok');
      if (stats.tokens_per_second) parts.push(stats.tokens_per_second + ' tok/s');
      if (stats.context_length) parts.push('上下文 ' + fmtK(stats.context_length));
      if (stats.max_tokens) parts.push('最大输出 ' + fmtK(stats.max_tokens));
      if (stats.agent_mode) parts.push('Agent ' + (stats.agent_steps || 0) + ' 步');
      if (stats.multimodal) parts.push('多模态');
      if (stats.truncated) parts.push('⚠ 已按上下文截断');
      if (parts.length) {
        lines.push('<span class="ai-stats-line">⚡ ' + escHtml(parts.join(' · ')) + '</span>');
      }
    }
    el.innerHTML = lines.join('<br>');
  }

  // ==================== 发起请求（强制流式） ====================

  async function action(action, page) {
    page = page || 'test';
    if (!state.configured) {
      openPanel(page, '🤖 AI 助手未启用', '请联系管理员在「管理面板 → 🤖 代码助手」中启用并配置 API 地址、模型与 API Key。', '');
      return;
    }
    if (state.busy) return;

    var ctx = collectContext(page);
    var images = (state.images[page] || []).map(function (i) { return i.dataUrl; });
    var payload = {
      action: action,
      page: page,
      framework: ctx.framework || 'image',
      code: ctx.code || '',
      question: ctx.question || '',
      error: ctx.error || '',
      images: images
    };
    if (action === 'custom' && !(payload.question || '').trim()) {
      var scope = getPageScope(page) || document;
      var q = $('.ai-question', scope); if (q) q.focus();
      return;
    }

    setBusy(true);
    var titles = {
      explain: '💡 代码解释', fix: '✅ 修复结果', complete: '✨ 补全结果',
      optimize: '⚡ 优化结果', suggest_params: '🎯 训练参数建议', custom: '💬 回答'
    };
    var title = titles[action] || 'AI 回复';
    openPanel(page, '⏳ ' + title + '（流式生成中…）', '', '');

    var panel = panelFor(page);
    var answerEl = panel && $('[data-ai-answer]', panel);
    var raw = '';
    var trace = [];
    var finalStats = null;
    var gotDone = false;

    function onEvent(ev) {
      if (!ev || !ev.type) return;
      if (ev.type === 'meta') {
        var modelTxt = (ev.model || '') +
          (ev.agent_mode ? ' · Agent' : '') +
          (ev.multimodal ? ' · 多模态' : '');
        var mEl = panel && $('[data-ai-model]', panel);
        if (mEl) mEl.textContent = modelTxt ? '模型: ' + modelTxt : '';
      } else if (ev.type === 'agent') {
        trace.push(ev);
        renderStats(panel, null, trace);
      } else if (ev.type === 'delta') {
        raw += ev.text || '';
        if (answerEl) {
          answerEl.textContent = raw;
          answerEl.scrollTop = answerEl.scrollHeight;
        }
        if (panel) panel.classList.remove('loading');
      } else if (ev.type === 'done') {
        gotDone = true;
        finalStats = ev.stats || null;
        if (ev.agent_trace && ev.agent_trace.length) trace = ev.agent_trace;
        var finalText = ev.answer != null ? ev.answer : raw;
        raw = finalText || '';
        if (answerEl) answerEl.textContent = raw;
        state.answers[page] = raw;
        openPanel(page, title, raw, '', true);
        renderStats(panel, finalStats, trace);
        var applyBtn = panel && $('[data-ai-apply]', panel);
        // 只有「解释」和「自由提问」不显示应用按钮；
        // 生成类结果（修复/补全/优化/参数建议）都可以应用到编辑器或描述框
        var showApply = (action !== 'explain' && action !== 'custom');
        if (applyBtn) applyBtn.style.display = showApply ? '' : 'none';
      } else if (ev.type === 'error') {
        if (panel) {
          var tEl = $('[data-ai-title]', panel);
          if (tEl) tEl.textContent = '❌ ' + (ev.message || '请求失败');
          panel.classList.remove('loading');
          panel.style.display = 'block';
        }
        if (answerEl) answerEl.textContent = '';
        if (ev.stats) renderStats(panel, ev.stats, trace);
      }
    }

    try {
      var res = await fetch('/api/assistant/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      });
      var ctype = res.headers.get('content-type') || '';
      if (!res.ok || ctype.indexOf('text/event-stream') === -1) {
        var d = {};
        try { d = await res.json(); } catch (e) {}
        openPanel(page, '❌ ' + (d.message || ('请求失败（HTTP ' + res.status + '）')), '', '');
        return;
      }
      var reader = res.body.getReader();
      var decoder = new TextDecoder('utf-8');
      var buffer = '';
      while (true) {
        var chunk = await reader.read();
        if (chunk.done) break;
        buffer += decoder.decode(chunk.value, { stream: true });
        var idx;
        while ((idx = buffer.indexOf('\n\n')) !== -1) {
          var frame = buffer.slice(0, idx);
          buffer = buffer.slice(idx + 2);
          var lines = frame.split('\n');
          for (var i = 0; i < lines.length; i++) {
            var line = lines[i].trim();
            if (line.indexOf('data:') !== 0) continue;
            var ev = null;
            try { ev = JSON.parse(line.slice(5).trim()); } catch (e) { continue; }
            onEvent(ev);
          }
        }
      }
      if (!gotDone && !raw) {
        openPanel(page, '❌ 响应中断：模型服务未返回内容', '', '');
      }
    } catch (err) {
      openPanel(page, '❌ 请求失败：' + (err && err.message ? err.message : err), '', '');
    } finally {
      if (panel) panel.classList.remove('loading');
      setBusy(false);
    }
  }

  function applyAnswer(page) {
    page = page || 'test';
    var text = state.answers[page];
    if (!text) return;
    if (typeof window.AiApplyCode === 'function') {
      try { window.AiApplyCode(text, page); } catch (e) {}
    }
    closePanel(page);
  }

  function copyAnswer(page) {
    page = page || 'test';
    var text = state.answers[page];
    if (!text) return;
    var scope = getPageScope(page) || document;
    var btn = $('[data-ai-copy]', scope);
    var done = function () {
      if (btn) { btn.textContent = '已复制'; setTimeout(function () { btn.textContent = '📋 复制'; }, 1200); }
    };
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(text).then(done).catch(done);
    } else { done(); }
  }

  window.AssistantWidget = {
    refreshStatus: refreshStatus,
    action: action,
    closePanel: closePanel,
    applyAnswer: applyAnswer,
    copyAnswer: copyAnswer,
    isConfigured: function () { return state.configured; }
  };

  // 暴露内联 onclick 用的全局入口
  window.aiAction = function (a) { action(a, (this && this.dataset && this.dataset.page) || window.__AI_PAGE__ || 'test'); };
  window.aiClosePanel = closePanel;
  window.aiApplyAnswer = applyAnswer;
  window.aiCopyAnswer = copyAnswer;

  // 自动绑定：按钮 data-ai-action、输入框回车、附图选择/清除
  function bind() {
    $all('[data-ai-action]').forEach(function (b) {
      if (b.dataset.aiBound) return;
      b.dataset.aiBound = '1';
      b.addEventListener('click', function () {
        var bar = b.closest('[data-ai-bar]');
        action(b.dataset.aiAction, b.dataset.aiPage || (bar && bar.dataset.aiPage) || 'test');
      });
    });
    $all('.ai-question').forEach(function (q) {
      if (q.dataset.aiBound) return;
      q.dataset.aiBound = '1';
      q.addEventListener('keydown', function (e) {
        if (e.key === 'Enter') {
          e.preventDefault();
          var bar = q.closest('[data-ai-bar]');
          action('custom', (bar && bar.dataset.aiPage) || 'test');
        }
      });
    });
    $all('[data-ai-image]').forEach(function (inp) {
      if (inp.dataset.aiBound) return;
      inp.dataset.aiBound = '1';
      inp.addEventListener('change', function () {
        handleImageFiles(pageOf(inp), inp.files);
      });
    });
    $all('[data-ai-attach-clear]').forEach(function (b) {
      if (b.dataset.aiBound) return;
      b.dataset.aiBound = '1';
      b.addEventListener('click', function () {
        var page = pageOf(b);
        state.images[page] = [];
        var scope = getPageScope(page) || document;
        var inp = $('[data-ai-image]', scope);
        if (inp) inp.value = '';
        updateImageChip(page);
      });
    });
    // 面板里的关闭 / 应用 / 复制按钮
    $all('[data-ai-close]').forEach(function (b) {
      if (b.dataset.aiBound) return;
      b.dataset.aiBound = '1';
      b.addEventListener('click', function () {
        var panel = b.closest('[data-ai-panel]');
        closePanel(panel ? panel.dataset.aiPage : 'test');
      });
    });
    $all('[data-ai-apply]').forEach(function (b) {
      if (b.dataset.aiBound) return;
      b.dataset.aiBound = '1';
      b.addEventListener('click', function () {
        var panel = b.closest('[data-ai-panel]');
        applyAnswer(panel ? panel.dataset.aiPage : 'test');
      });
    });
    $all('[data-ai-copy]').forEach(function (b) {
      if (b.dataset.aiBound) return;
      b.dataset.aiBound = '1';
      b.addEventListener('click', function () {
        var panel = b.closest('[data-ai-panel]');
        copyAnswer(panel ? panel.dataset.aiPage : 'test');
      });
    });
    refreshStatus();
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', function () { setTimeout(bind, 0); });
  } else {
    setTimeout(bind, 0);
  }
})();
