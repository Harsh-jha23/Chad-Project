// Inference worker — keeps the model + token generation off the UI thread.
import {
  env,
  AutoTokenizer,
  AutoModelForCausalLM,
  TextStreamer,
  InterruptableStoppingCriteria,
} from '@huggingface/transformers';

// Serve model from this same origin (public/models/chad-v2/...). No HF Hub.
env.allowRemoteModels = false;
env.allowLocalModels = true;
// Vite serves `public/` at the site root. Use an ABSOLUTE path so it resolves
// the same from the worker URL (/assets/worker.js) — a relative path would
// resolve against /assets/ and 404. Files: /models/chad-v2/...
env.localModelPath = '/models/';

const MODEL_ID = 'chad-v2';

// v3gpt special-token ids (artifacts/tokenizer.json added_tokens).
const EOS_ID = 0;

let tokenizer = null;
let model = null;
let device = 'wasm';
let stopper = null;

function post(msg) {
  self.postMessage(msg);
}

async function load() {
  tokenizer = await AutoTokenizer.from_pretrained(MODEL_ID, {
    progress_callback: (p) => post({ type: 'progress', data: p }),
  });

  // Device/dtype: WASM + int8 is the verified-correct path and runs everywhere.
  // (WebGPU + dynamic-int8 in onnxruntime-web produces garbage, so we don't use
  // it; a WebGPU "turbo" path needs a WebGPU-safe quant — tracked separately.)
  const loadOn = async (dev, dtype) => {
    model = await AutoModelForCausalLM.from_pretrained(MODEL_ID, {
      dtype,
      device: dev,
      progress_callback: (p) => post({ type: 'progress', data: p }),
    });
    device = dev;
    // Warmup: prove the device runs the ops and pre-compile kernels.
    const warm = tokenizer('<|user|>hi<|assistant|>', { add_special_tokens: false });
    await model.generate({ ...warm, max_new_tokens: 1, do_sample: false });
  };

  // Multi-threaded only if the page is cross-origin isolated; else 1 thread.
  try {
    env.backends.onnx.wasm.numThreads = self.crossOriginIsolated ? undefined : 1;
  } catch {}
  await loadOn('wasm', 'q8');

  post({ type: 'ready', device, isolated: !!self.crossOriginIsolated });
}

// Build the SFT prompt format manually:
//   <|user|>{u}<|assistant|>{a}<|endoftext|> ... <|user|>{u}<|assistant|>
// The added tokens are encoded as single ids by the tokenizer.
function buildPrompt(messages) {
  let s = '';
  for (let i = 0; i < messages.length; i++) {
    const m = messages[i];
    if (m.role === 'user') {
      s += `<|user|>${m.content}<|assistant|>`;
    } else if (m.role === 'assistant') {
      s += `${m.content}<|endoftext|>`;
    }
  }
  return s;
}

async function generate({ messages, options }) {
  if (!model || !tokenizer) throw new Error('model not loaded');
  stopper = new InterruptableStoppingCriteria();

  // Keep within the 1024-token context: drop oldest turns until it fits.
  let history = messages.slice();
  let inputs = tokenizer(buildPrompt(history), { add_special_tokens: false });
  const MAX_CTX = 960; // leave room for new tokens
  while (inputs.input_ids.dims.at(-1) > MAX_CTX && history.length > 1) {
    history = history.slice(2); // drop one user+assistant pair
    inputs = tokenizer(buildPrompt(history), { add_special_tokens: false });
  }

  let full = '';
  const streamer = new TextStreamer(tokenizer, {
    skip_prompt: true,
    skip_special_tokens: true,
    callback_function: (text) => {
      full += text;
      post({ type: 'token', text });
    },
  });

  await model.generate({
    ...inputs,
    max_new_tokens: options?.maxNewTokens ?? 200,
    do_sample: true,
    temperature: options?.temperature ?? 0.8,
    top_p: options?.topP ?? 0.9,
    repetition_penalty: options?.repetitionPenalty ?? 1.3,
    eos_token_id: EOS_ID,
    streamer,
    stopping_criteria: stopper,
  });

  post({ type: 'done', text: full });
}

self.addEventListener('message', async (e) => {
  const { type } = e.data;
  try {
    if (type === 'load') {
      await load();
    } else if (type === 'generate') {
      await generate(e.data);
    } else if (type === 'stop') {
      stopper?.interrupt();
    }
  } catch (err) {
    console.error('[chad worker]', err);
    post({ type: 'error', message: String(err?.message || err) });
  }
});
