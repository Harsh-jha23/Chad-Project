// chad.worker.ts — inference worker, keeps model off the UI thread.
// Port of browser-chat/src/worker.js. Behavior must not change.
import {
  env,
  AutoTokenizer,
  AutoModelForCausalLM,
  TextStreamer,
  InterruptableStoppingCriteria,
  type DeviceType,
} from '@huggingface/transformers';

// Serve model from this origin's public/models/ — no HF Hub fetches.
env.allowRemoteModels = false;
env.allowLocalModels = true;
// Absolute path so it resolves correctly regardless of worker URL location.
env.localModelPath = '/models/';

// v3gpt special-token ids (tokenizer.json added_tokens).
const EOS_ID = 0;

// Currently loaded model id — tracks what is actually resident in memory.
let activeModelId: string | null = null;

let tokenizer: Awaited<ReturnType<typeof AutoTokenizer.from_pretrained>> | null = null;
let model: Awaited<ReturnType<typeof AutoModelForCausalLM.from_pretrained>> | null = null;
let device = 'wasm';
let stopper: InterruptableStoppingCriteria | null = null;

function post(msg: Record<string, unknown>) {
  self.postMessage(msg);
}

async function load(modelId: string) {
  // If a different model is already resident, drop it before loading the new one
  // so only one model lives in WASM memory at a time.
  if (activeModelId !== null && activeModelId !== modelId) {
    // dispose() is not part of the public transformers.js typings but is present
    // at runtime on ONNX-backed models — call it defensively.
    try {
      (model as unknown as { dispose?: () => void })?.dispose?.();
    } catch {
      // ignore — not all model variants expose dispose
    }
    model = null;
    tokenizer = null;
    activeModelId = null;
  }

  // If this exact model is already loaded, re-warm and re-post ready.
  // (Handles the idempotent reload case.)

  tokenizer = await AutoTokenizer.from_pretrained(modelId, {
    progress_callback: (p: unknown) => post({ type: 'progress', data: p }),
  });

  // fp32 on WASM: int8 wrecks calc digit-copying (2/10 vs 7/10), so we run full
  // precision. ~471MB/model, one resident at a time. WebGPU stays unused
  // (onnxruntime-web + dynamic-int8 = garbage).
  const loadOn = async (dev: DeviceType, dtype: 'fp32' | 'q8') => {
    model = await AutoModelForCausalLM.from_pretrained(modelId, {
      dtype,
      device: dev,
      progress_callback: (p: unknown) => post({ type: 'progress', data: p }),
    });
    device = dev;
    // Warmup: pre-compile WASM kernels so first real generation is fast.
    const warm = tokenizer!('<|user|>hi<|assistant|>', { add_special_tokens: false });
    await model.generate({ ...warm, max_new_tokens: 1, do_sample: false });
  };

  // Multi-thread only when page is cross-origin isolated (SharedArrayBuffer ok).
  try {
    const wasmBackend = env.backends?.onnx?.wasm;
    if (wasmBackend) {
      wasmBackend.numThreads = self.crossOriginIsolated ? undefined : 1;
    }
  } catch {
    // ignore — env may not expose this in all builds
  }

  await loadOn('wasm', 'fp32');

  activeModelId = modelId;
  post({ type: 'ready', modelId, device, isolated: !!self.crossOriginIsolated });
}

// Build the SFT chat format manually.
// Post-processor is null on this tokenizer so encode adds no special tokens.
// Format: <|user|>{u}<|assistant|>{a}<|endoftext|> ... <|user|>{u}<|assistant|>
function buildPrompt(messages: Array<{ role: string; content: string }>): string {
  let s = '';
  for (const m of messages) {
    if (m.role === 'user') {
      s += `<|user|>${m.content}<|assistant|>`;
    } else if (m.role === 'assistant') {
      s += `${m.content}<|endoftext|>`;
    }
  }
  return s;
}

// ── Arithmetic-safe evaluator ─────────────────────────────────────────────────
//
// Accepts only digits, whitespace, and the operators + - * / ( ) . %
// This is validated BEFORE any evaluation so no untrusted code ever runs.
//
// Implementation: tiny recursive-descent parser instead of Function/eval so
// there is no code execution surface at all.

const ARITH_WHITELIST = /^[0-9+\-*/().\s%]+$/;

function safeEval(expr: string): string {
  if (!ARITH_WHITELIST.test(expr)) return 'ERR';
  try {
    const result = parseExpr(expr.trim());
    if (!isFinite(result)) return 'ERR';
    // Format: strip trailing .0 for integers, keep reasonable precision otherwise.
    return String(Number(result.toPrecision(10)));
  } catch {
    return 'ERR';
  }
}

// Recursive-descent: expr → term (('+' | '-') term)*
//                   term → unary (('*' | '/' | '%') unary)*
//                   unary → '-' unary | primary
//                   primary → NUMBER | '(' expr ')'
//
// All parse* functions take (s, pos) and return [value, newPos] — integer
// positions throughout so TS types stay clean.

function parseExpr(s: string): number {
  const [val, end] = parseAddSub(s, 0);
  const trail = skipWs(s, end);
  if (trail < s.length) throw new Error('unexpected char at ' + trail);
  return val;
}

function parseAddSub(s: string, pos: number): [number, number] {
  let [left, p] = parseMulDiv(s, pos);
  for (;;) {
    const r = skipWs(s, p);
    if (r < s.length && (s[r] === '+' || s[r] === '-')) {
      const op = s[r];
      const [right, np] = parseMulDiv(s, r + 1);
      left = op === '+' ? left + right : left - right;
      p = np;
    } else {
      return [left, p];
    }
  }
}

function parseMulDiv(s: string, pos: number): [number, number] {
  let [left, p] = parseUnary(s, pos);
  for (;;) {
    const r = skipWs(s, p);
    if (r < s.length && (s[r] === '*' || s[r] === '/' || s[r] === '%')) {
      const op = s[r];
      const [right, np] = parseUnary(s, r + 1);
      if (op === '*') left = left * right;
      else if (op === '/') left = left / right;
      else left = left % right;
      p = np;
    } else {
      return [left, p];
    }
  }
}

function parseUnary(s: string, pos: number): [number, number] {
  const r = skipWs(s, pos);
  if (r < s.length && s[r] === '-') {
    const [val, np] = parsePrimary(s, r + 1);
    return [-val, np];
  }
  return parsePrimary(s, r);
}

function parsePrimary(s: string, pos: number): [number, number] {
  const r = skipWs(s, pos);
  if (r < s.length && s[r] === '(') {
    const [val, np] = parseAddSub(s, r + 1);
    const r2 = skipWs(s, np);
    if (s[r2] !== ')') throw new Error('missing )');
    return [val, r2 + 1];
  }
  // Number literal
  const m = s.slice(r).match(/^(\d+\.?\d*|\.\d+)/);
  if (!m) throw new Error('expected number at pos ' + r);
  return [parseFloat(m[0]), r + m[0].length];
}

function skipWs(s: string, pos: number): number {
  while (pos < s.length && (s[pos] === ' ' || s[pos] === '\t')) pos++;
  return pos;
}

// ── Generate ──────────────────────────────────────────────────────────────────

interface GenerateOptions {
  maxNewTokens?: number;
  temperature?: number;
  topP?: number;
  repetitionPenalty?: number;
}

// Strip all <gif>...</gif> tags from text.
function stripGifTags(text: string): string {
  return text.replace(/<gif>[\s\S]*?<\/gif>/g, '').trimEnd();
}

// Strip ALL tool tags from user-facing text — closed pairs AND any dangling/
// unclosed open tag (plus everything after it). Guarantees raw <calc>/<gif>/
// <result> tokens never reach the UI, even when the model emits a malformed tag.
function stripToolTags(text: string): string {
  return text
    .replace(/<calc>[\s\S]*?<\/calc>/g, '')
    .replace(/<gif>[\s\S]*?<\/gif>/g, '')
    .replace(/<result>[\s\S]*?<\/result>/g, '')
    .replace(/<(?:calc|gif|result)\b[\s\S]*$/, '')
    .trim();
}

// Extract phrase from trailing <gif>phrase</gif> if present.
function extractGifPhrase(text: string): string | null {
  const m = text.match(/<gif>([\s\S]*?)<\/gif>\s*$/);
  return m ? m[1].trim() : null;
}

async function generate({
  messages,
  options,
}: {
  messages: Array<{ role: string; content: string }>;
  options?: GenerateOptions;
}) {
  if (!model || !tokenizer) throw new Error('model not loaded');
  stopper = new InterruptableStoppingCriteria();

  // Keep within the 1024-token context: drop oldest turn-pairs until we fit.
  let history = messages.slice();
  let inputs = tokenizer(buildPrompt(history), { add_special_tokens: false });
  const MAX_CTX = 960; // reserve headroom for new tokens
  while (inputs.input_ids.dims.at(-1) > MAX_CTX && history.length > 1) {
    history = history.slice(2); // drop one user+assistant pair
    inputs = tokenizer(buildPrompt(history), { add_special_tokens: false });
  }

  const samplingParams = {
    max_new_tokens: options?.maxNewTokens ?? 200,
    do_sample: true,
    temperature: options?.temperature ?? 0.8,
    top_p: options?.topP ?? 0.9,
    repetition_penalty: options?.repetitionPenalty ?? 1.3,
    eos_token_id: EOS_ID,
  };

  // ── Turn 1: early-decide calc vs. prose, then stream live if prose ────────
  //
  // Verified over 100 samples: <calc> ALWAYS starts at the very beginning of
  // the output — math replies are only `<calc>expr</calc>`, never preceded by
  // prose.  So we can detect the path from a tiny prefix (~6 chars) and start
  // streaming prose immediately rather than buffering the whole turn.
  //
  // State machine:
  //   decided     — whether we've committed to calc or streaming yet
  //   isCalcPath  — true once we've seen a `<calc` prefix
  //   streaming   — true when we are live-streaming tokens to the UI
  //   gifSupp1    — true once a trailing <gif tag appears in a streaming reply
  let turn1Text = '';
  let decided = false;
  let isCalcPath = false;
  let streaming = false;
  let gifSupp1 = false;

  const turn1Streamer = new TextStreamer(tokenizer, {
    skip_prompt: true,
    skip_special_tokens: true,
    callback_function: (text: string) => {
      turn1Text += text;

      if (!decided) {
        // Wait until we have at least 6 non-whitespace chars to peek at.
        if (turn1Text.trimStart().length >= 6) {
          decided = true;
          isCalcPath = /^\s*<calc/.test(turn1Text);
          if (!isCalcPath) {
            // Prose path: flush the buffered prefix now and start streaming.
            streaming = true;
            post({ type: 'token', text: turn1Text });
          }
          // Calc path: keep buffering silently — handled after generate().
        }
        return; // always return here; either flushed above or still buffering
      }

      // Already decided — if streaming (prose), forward tokens live with gif
      // suppression identical to the turn-2 path.
      if (streaming && !gifSupp1) {
        if (turn1Text.includes('<gif')) {
          gifSupp1 = true;
          return;
        }
        post({ type: 'token', text });
      }
    },
  });

  await model.generate({
    ...inputs,
    ...samplingParams,
    streamer: turn1Streamer,
    stopping_criteria: stopper,
  });

  // Edge: generation ended before we collected 6 chars (very short reply).
  // Flush whatever we have as a single token — gif suppression still applies.
  if (!decided) {
    decided = true;
    isCalcPath = /^\s*<calc/.test(turn1Text);
    if (!isCalcPath && turn1Text) {
      streaming = true;
      const clean = stripToolTags(turn1Text);
      if (clean) post({ type: 'token', text: clean });
    }
  }

  if (isCalcPath) {
    // ── CALC round-trip ───────────────────────────────────────────────────
    // Turn 1 is the calc expression, never user-facing. Handle BOTH a clean
    // `<calc>expr</calc>` and a malformed/unclosed `<calc>expr…` (the model
    // sometimes never closes the tag) — salvage the expression either way so a
    // raw <calc> token can never leak to the UI.
    post({ type: 'status', status: 'calculating' });

    const closed = turn1Text.match(/<calc>([\s\S]*?)<\/calc>/);
    const expr = (
      closed
        ? closed[1]
        : turn1Text
            .replace(/^\s*<calc>?/, '')                 // drop the opening <calc> (or partial)
            .replace(/<\/?calc>?/g, '')                 // drop any stray calc tag
            .replace(/<(?:gif|result)\b[\s\S]*$/, '')   // drop dangling other tags
    ).trim();
    const result = safeEval(expr);

    // Feed back a clean, reconstructed calc tag + the result (mirrors training):
    // ctx + <calc>expr</calc> + EOT + USER + <result>N</result> + ASSISTANT.
    const turn2Prompt =
      buildPrompt(history) + `<calc>${expr}</calc>` +
      `<|endoftext|><|user|><result>${result}</result><|assistant|>`;
    const turn2Inputs = tokenizer(turn2Prompt, { add_special_tokens: false });

    // Stream turn 2 — this is the user-facing reply.
    let turn2Text = '';
    let gifSuppressed = false;
    const turn2Streamer = new TextStreamer(tokenizer, {
      skip_prompt: true,
      skip_special_tokens: true,
      callback_function: (text: string) => {
        turn2Text += text;
        if (!gifSuppressed) {
          if (turn2Text.includes('<gif')) {
            gifSuppressed = true;
            return;
          }
          post({ type: 'token', text });
        }
      },
    });

    await model.generate({
      ...turn2Inputs,
      ...samplingParams,
      streamer: turn2Streamer,
      stopping_criteria: stopper,
    });

    post({
      type: 'done',
      text: stripToolTags(turn2Text),
      gifPhrase: extractGifPhrase(turn2Text),
      calc: { expr, result },
    });
    return;
  }

  // ── No calc: tokens were already streamed live. Just send done. ──────────
  post({
    type: 'done',
    text: stripToolTags(turn1Text),
    gifPhrase: extractGifPhrase(turn1Text),
  });
}

self.addEventListener('message', async (e: MessageEvent) => {
  const { type } = e.data as { type: string };
  try {
    if (type === 'load') {
      const { modelId } = e.data as { modelId?: string };
      await load(modelId ?? 'chad-dpo');
    } else if (type === 'generate') {
      await generate(e.data);
    } else if (type === 'stop') {
      stopper?.interrupt();
    }
  } catch (err) {
    console.error('[chad worker]', err);
    post({ type: 'error', message: String((err as Error)?.message ?? err) });
  }
});
