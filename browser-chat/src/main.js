// UI thread: chat rendering + worker orchestration.
const $ = (id) => document.getElementById(id);

const els = {
  chat: $('chat'),
  boot: $('boot'),
  loadBtn: $('loadBtn'),
  bootHint: $('bootHint'),
  progressWrap: $('progressWrap'),
  progressFill: $('progressFill'),
  progressLabel: $('progressLabel'),
  composer: $('composer'),
  input: $('input'),
  send: $('send'),
  stop: $('stop'),
  reset: $('resetBtn'),
  statusText: $('statusText'),
  dot: $('dot'),
  device: $('deviceBadge'),
  caps: $('caps'),
};

// Pre-flight: catch the environments that silently fail, and tell the user what
// to do instead of leaving them on a broken page. Returns {blockers, warnings}.
function checkCapabilities() {
  const blockers = [];
  const warnings = [];
  const ua = navigator.userAgent || '';

  if (typeof WebAssembly !== 'object') {
    blockers.push('Your browser doesn’t support WebAssembly. Open this in an up-to-date Chrome, Edge, Firefox, or Safari.');
  }
  if (typeof Worker === 'undefined') {
    blockers.push('Your browser blocks Web Workers. Try a different browser.');
  }
  if (!window.isSecureContext) {
    warnings.push('This page isn’t on HTTPS — some browsers limit features. Use the https:// link.');
  }

  // In-app browsers (links opened inside Instagram/FB/WhatsApp/X/etc.) are the
  // #1 cause of "it doesn't work": restricted WebViews, tight memory, no caching.
  const inApp = /(FBAN|FBAV|FB_IAB|Instagram|Line\/|MicroMessenger|WhatsApp|Twitter|GSA\/|; wv\))/i.test(ua);
  if (inApp) {
    warnings.push('You’re in an in-app browser. Tap the ••• / Share menu → “Open in Browser” (Chrome/Safari) — it’s much more reliable here.');
  }

  if (navigator.deviceMemory && navigator.deviceMemory <= 2) {
    warnings.push('Your device reports low memory; loading a 125 MB model may be slow or unstable. A laptop/desktop works best.');
  }

  return { blockers, warnings };
}

function renderCaps() {
  const { blockers, warnings } = checkCapabilities();
  const notes = [
    ...blockers.map((t) => `<div class="note bad">⛔ ${t}</div>`),
    ...warnings.map((t) => `<div class="note warn">⚠️ ${t}</div>`),
  ].join('');
  if (els.caps) els.caps.innerHTML = notes;
  if (blockers.length) {
    els.loadBtn.disabled = true;
    els.loadBtn.textContent = 'Unsupported browser';
  }
  return blockers.length === 0;
}

let worker = null;
let ready = false;
let busy = false;
let messages = []; // {role:'user'|'assistant', content}
let curBubble = null; // DOM node for the streaming assistant bubble

function setStatus(text, state) {
  els.statusText.textContent = text;
  els.dot.className = 'dot' + (state ? ' ' + state : '');
}

function fileProgressLabel(p) {
  // transformers.js progress events: {status, file, progress, loaded, total}
  if (p.status === 'progress' && p.total) {
    const pct = Math.round((p.loaded / p.total) * 100);
    const mb = (p.total / 1e6).toFixed(0);
    return { pct, label: `downloading ${p.file?.split('/').pop() || 'model'} · ${pct}% of ${mb}MB` };
  }
  if (p.status === 'done') return { pct: 100, label: `cached: ${p.file?.split('/').pop() || ''}` };
  if (p.status === 'initiate') return { pct: 0, label: `fetching ${p.file?.split('/').pop() || 'files'}…` };
  return null;
}

function startWorker() {
  worker = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
  worker.addEventListener('message', onWorkerMessage);
}

function onWorkerMessage(e) {
  const m = e.data;
  switch (m.type) {
    case 'progress': {
      const info = fileProgressLabel(m.data);
      if (info) {
        els.progressWrap.hidden = false;
        els.progressFill.style.width = info.pct + '%';
        els.progressLabel.textContent = info.label;
      }
      break;
    }
    case 'ready': {
      ready = true;
      els.boot.remove();
      els.composer.hidden = false;
      els.send.disabled = false;
      els.device.textContent = m.isolated ? 'WASM · multi-thread ⚡' : 'WASM · single-thread';
      setStatus('ready', 'ok');
      els.input.focus();
      greet();
      break;
    }
    case 'token': {
      appendToBubble(m.text);
      break;
    }
    case 'done': {
      finishBubble(m.text);
      break;
    }
    case 'error': {
      setStatus('error', 'err');
      if (busy) {
        // error mid-generation
        if (curBubble) finishBubble('\n\n[error: ' + m.message + ']');
        else endTurn();
      } else {
        // error during load: stay on the boot card, give actionable guidance
        els.progressWrap.hidden = true;
        els.loadBtn.disabled = false;
        els.loadBtn.textContent = 'Retry';
        els.caps.innerHTML =
          '<div class="note bad">⛔ Couldn’t load the model.</div>' +
          '<div class="note warn">Check your connection (it’s a 125 MB download), then Retry. ' +
          'If you’re in an app’s in-app browser, open this in Chrome/Safari instead.</div>' +
          '<div class="note warn" style="opacity:.6">details: ' + m.message + '</div>';
      }
      break;
    }
  }
}

function addBubble(role, text = '') {
  const wrap = document.createElement('div');
  wrap.className = 'msg ' + role;
  const b = document.createElement('div');
  b.className = 'bubble';
  b.textContent = text;
  wrap.appendChild(b);
  els.chat.appendChild(wrap);
  els.chat.scrollTop = els.chat.scrollHeight;
  return b;
}

function appendToBubble(text) {
  if (!curBubble) {
    curBubble = addBubble('assistant');
    curBubble.classList.add('typing');
  }
  curBubble.textContent += text;
  els.chat.scrollTop = els.chat.scrollHeight;
}

function finishBubble(fullText) {
  // Commit the assistant turn to history exactly once.
  const text = (curBubble?.textContent || fullText || '').trim();
  if (curBubble) {
    if (curBubble.textContent.trim() === '' && fullText) curBubble.textContent = fullText;
    curBubble.classList.remove('typing');
  }
  if (text) messages.push({ role: 'assistant', content: text });
  curBubble = null;
  endTurn();
}

function greet() {
  addBubble('assistant', 'bol. kya scene hai?');
}

function endTurn() {
  busy = false;
  els.send.disabled = false;
  els.stop.hidden = true;
  els.input.disabled = false;
  setStatus('ready', 'ok');
}

function send() {
  const text = els.input.value.trim();
  if (!text || !ready || busy) return;
  busy = true;
  els.input.value = '';
  autoGrow();
  addBubble('user', text);
  messages.push({ role: 'user', content: text });

  els.send.disabled = true;
  els.input.disabled = true;
  els.stop.hidden = false;
  setStatus('thinking…', 'busy');

  // streaming assistant bubble with a caret
  curBubble = addBubble('assistant');
  curBubble.classList.add('typing');

  worker.postMessage({
    type: 'generate',
    messages,
    options: { temperature: 0.8, topP: 0.9, repetitionPenalty: 1.3, maxNewTokens: 200 },
  });
}

function autoGrow() {
  els.input.style.height = 'auto';
  els.input.style.height = Math.min(els.input.scrollHeight, 160) + 'px';
}

// --- wire up ---------------------------------------------------------------
els.loadBtn.addEventListener('click', () => {
  els.loadBtn.disabled = true;
  els.bootHint.textContent = 'loading… first time downloads ~125MB, then it’s cached.';
  setStatus('loading model…', 'busy');
  startWorker();
  worker.postMessage({ type: 'load' });
});

els.composer.addEventListener('submit', (e) => {
  e.preventDefault();
  send();
});

els.input.addEventListener('input', autoGrow);
els.input.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    send();
  }
});

els.stop.addEventListener('click', () => {
  worker?.postMessage({ type: 'stop' });
});

els.reset.addEventListener('click', () => {
  messages = [];
  els.chat.querySelectorAll('.msg').forEach((n) => n.remove());
  if (ready) greet();
});

renderCaps();
setStatus('idle');
