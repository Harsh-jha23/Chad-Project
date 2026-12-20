/**
 * useChad — React hook that manages the chad inference worker lifecycle.
 *
 * Usage:
 *   const { status, device, isolated, activeModelId, load, switchModel, generate, stop } = useChad();
 *
 * Typical flow:
 *   1. Call `load(modelId, onProgress?)` once — status transitions: idle → loading → ready.
 *   2. Call `generate(messages, opts?, cb?)` — streams tokens via cb.onToken,
 *      resolves with { text, gifPhrase, calc? } when done.
 *   3. Call `switchModel(modelId, onProgress?)` to hot-swap to a different checkpoint
 *      while keeping the conversation intact — status → loading → ready.
 *   4. Call `stop()` at any time during generation to interrupt.
 *
 * The worker is instantiated lazily on first `load()` and lives for the
 * component lifetime (torn down on unmount).
 */
'use client';

import { useCallback, useEffect, useRef, useState } from 'react';

// ── Types ─────────────────────────────────────────────────────────────────────

export type ChadStatus = 'idle' | 'loading' | 'ready' | 'generating' | 'error';

export interface ChadMessage {
  role: 'user' | 'assistant';
  content: string;
}

export interface GenerateOptions {
  /** Max tokens to generate (default: 200). */
  maxNewTokens?: number;
  /** Sampling temperature (default: 0.8). */
  temperature?: number;
  /** Nucleus sampling p (default: 0.9). */
  topP?: number;
  /** Repetition penalty (default: 1.3). */
  repetitionPenalty?: number;
}

/** Callbacks for streaming generation events (all optional). */
export interface GenerateCallbacks {
  /** Called with each clean user-facing token chunk as it arrives. */
  onToken?: (token: string) => void;
  /** Called when status changes: 'generating' at start, 'calculating' during calc round-trip. */
  onStatus?: (status: 'generating' | 'calculating') => void;
  /** Called once if the reply contains a gif tag, with the search phrase. */
  onGif?: (phrase: string) => void;
}

/** Result returned by generate(). */
export interface GenerateResult {
  /** Full clean response text (gif tags stripped). */
  text: string;
  /** Gif search phrase extracted from <gif>phrase</gif>, or null. */
  gifPhrase: string | null;
  /** Populated when the model triggered a calc round-trip. */
  calc?: {
    expr: string;
    result: string;
  };
}

export interface ProgressData {
  status?: string;
  name?: string;
  file?: string;
  progress?: number;
  loaded?: number;
  total?: number;
}

export interface ChadState {
  /** Current worker state. */
  status: ChadStatus;
  /** Compute device reported by the worker after load (e.g. 'wasm'). */
  device: string | null;
  /** Whether the page is cross-origin isolated (multi-thread WASM). */
  isolated: boolean | null;
  /** Last error message, if status === 'error'. */
  error: string | null;
  /** The model id that is currently resident and answering queries. */
  activeModelId: string | null;
}

export interface UseChadReturn extends ChadState {
  /**
   * Load the model. Safe to call multiple times — ignored if already loaded
   * (with the same modelId). Pass DEFAULT_MODEL_ID on the initial boot.
   * @param modelId     Which checkpoint to load (maps to /models/<modelId>/).
   * @param onProgress  Optional callback for download/init progress events.
   */
  load: (modelId: string, onProgress?: (data: ProgressData) => void) => Promise<void>;

  /**
   * Hot-swap to a different checkpoint while keeping the conversation intact.
   * Drops the current model, downloads/loads the new one, re-warms, then
   * resolves. Status transitions: loading → ready.
   * @param modelId     Which checkpoint to switch to.
   * @param onProgress  Optional progress callback for the new model's download.
   */
  switchModel: (modelId: string, onProgress?: (data: ProgressData) => void) => Promise<void>;

  /**
   * Generate a response for the given conversation.
   * Rejects if the model is not yet loaded.
   *
   * @param messages   Full conversation history (alternating user/assistant).
   * @param opts       Sampling overrides.
   * @param cb         Optional streaming callbacks: onToken, onStatus, onGif.
   *                   For backward compatibility, cb may also be an (token: string) => void
   *                   function — treated as onToken only.
   * @returns          { text, gifPhrase, calc? }
   */
  generate: (
    messages: ChadMessage[],
    opts?: GenerateOptions,
    cb?: GenerateCallbacks | ((token: string) => void),
  ) => Promise<GenerateResult>;

  /**
   * Interrupt an in-progress generation. No-op if idle.
   */
  stop: () => void;
}

// ── Worker message shapes ─────────────────────────────────────────────────────

type WorkerMessage =
  | { type: 'progress'; data: ProgressData }
  | { type: 'ready'; modelId: string; device: string; isolated: boolean }
  | { type: 'token'; text: string }
  | { type: 'status'; status: 'generating' | 'calculating' }
  | { type: 'gif'; phrase: string }
  | { type: 'done'; text: string; gifPhrase: string | null; calc?: { expr: string; result: string } }
  | { type: 'error'; message: string };

// ── Hook ──────────────────────────────────────────────────────────────────────

export function useChad(): UseChadReturn {
  const workerRef = useRef<Worker | null>(null);
  const [state, setState] = useState<ChadState>({
    status: 'idle',
    device: null,
    isolated: null,
    error: null,
    activeModelId: null,
  });

  // Pending promise resolvers — only one load or generate is in-flight at once.
  const pendingLoadRef = useRef<{
    resolve: () => void;
    reject: (err: Error) => void;
    onProgress?: (data: ProgressData) => void;
  } | null>(null);

  const pendingGenRef = useRef<{
    resolve: (result: GenerateResult) => void;
    reject: (err: Error) => void;
    cb?: GenerateCallbacks;
  } | null>(null);

  // Spin up the worker if not yet created.
  const ensureWorker = useCallback(() => {
    if (workerRef.current) return workerRef.current;
    const w = new Worker(
      new URL('../worker/chad.worker.ts', import.meta.url),
      { type: 'module' },
    );
    w.addEventListener('message', (e: MessageEvent<WorkerMessage>) => {
      const msg = e.data;
      switch (msg.type) {
        case 'progress':
          pendingLoadRef.current?.onProgress?.(msg.data);
          break;

        case 'ready':
          setState({
            status: 'ready',
            device: msg.device,
            isolated: msg.isolated,
            error: null,
            activeModelId: msg.modelId,
          });
          pendingLoadRef.current?.resolve();
          pendingLoadRef.current = null;
          break;

        case 'token':
          pendingGenRef.current?.cb?.onToken?.(msg.text);
          break;

        case 'status':
          pendingGenRef.current?.cb?.onStatus?.(msg.status);
          break;

        case 'gif':
          pendingGenRef.current?.cb?.onGif?.(msg.phrase);
          break;

        case 'done':
          setState((s) => ({ ...s, status: 'ready' }));
          pendingGenRef.current?.resolve({
            text: msg.text,
            gifPhrase: msg.gifPhrase,
            calc: msg.calc,
          });
          pendingGenRef.current = null;
          break;

        case 'error': {
          const err = new Error(msg.message);
          setState((s) => ({ ...s, status: 'error', error: msg.message }));
          pendingLoadRef.current?.reject(err);
          pendingLoadRef.current = null;
          pendingGenRef.current?.reject(err);
          pendingGenRef.current = null;
          break;
        }
      }
    });
    workerRef.current = w;
    return w;
  }, []);

  // Tear down worker on unmount.
  useEffect(() => {
    return () => {
      workerRef.current?.terminate();
      workerRef.current = null;
    };
  }, []);

  const load = useCallback(
    (modelId: string, onProgress?: (data: ProgressData) => void): Promise<void> => {
      // Idempotent: if already loaded with the same model, resolve immediately.
      if (state.status === 'ready' && state.activeModelId === modelId) return Promise.resolve();
      // If already loading, don't send a second message — just queue a waiter.
      if (pendingLoadRef.current) {
        return new Promise<void>((resolve, reject) => {
          const prev = pendingLoadRef.current!;
          pendingLoadRef.current = {
            resolve: () => { prev.resolve(); resolve(); },
            reject: (e) => { prev.reject(e); reject(e); },
            onProgress: onProgress ?? prev.onProgress,
          };
        });
      }

      return new Promise<void>((resolve, reject) => {
        pendingLoadRef.current = { resolve, reject, onProgress };
        setState((s) => ({ ...s, status: 'loading', error: null }));
        ensureWorker().postMessage({ type: 'load', modelId });
      });
    },
    [state.status, state.activeModelId, ensureWorker],
  );

  // switchModel — hot-swap to a different checkpoint.
  // Forces a reload even if status is already 'ready', since the target model
  // may differ from the one currently resident in the worker.
  const switchModel = useCallback(
    (modelId: string, onProgress?: (data: ProgressData) => void): Promise<void> => {
      // If already on this model and ready, no-op.
      if (state.status === 'ready' && state.activeModelId === modelId) return Promise.resolve();
      // If a load is already in-flight, chain onto it.
      if (pendingLoadRef.current) {
        return new Promise<void>((resolve, reject) => {
          const prev = pendingLoadRef.current!;
          pendingLoadRef.current = {
            resolve: () => { prev.resolve(); resolve(); },
            reject: (e) => { prev.reject(e); reject(e); },
            onProgress: onProgress ?? prev.onProgress,
          };
        });
      }

      return new Promise<void>((resolve, reject) => {
        pendingLoadRef.current = { resolve, reject, onProgress };
        setState((s) => ({ ...s, status: 'loading', error: null }));
        ensureWorker().postMessage({ type: 'load', modelId });
      });
    },
    [state.status, state.activeModelId, ensureWorker],
  );

  const generate = useCallback(
    (
      messages: ChadMessage[],
      opts?: GenerateOptions,
      cb?: GenerateCallbacks | ((token: string) => void),
    ): Promise<GenerateResult> => {
      if (!workerRef.current || state.status !== 'ready') {
        return Promise.reject(new Error('chad: model not loaded — call load() first'));
      }

      // Backward-compat: if cb is a bare function, wrap it as GenerateCallbacks.
      const callbacks: GenerateCallbacks | undefined =
        typeof cb === 'function' ? { onToken: cb } : cb;

      return new Promise<GenerateResult>((resolve, reject) => {
        pendingGenRef.current = { resolve, reject, cb: callbacks };
        setState((s) => ({ ...s, status: 'generating' }));
        // Emit 'generating' status so the UI can show it immediately.
        callbacks?.onStatus?.('generating');
        workerRef.current!.postMessage({ type: 'generate', messages, options: opts });
      });
    },
    [state.status],
  );

  const stop = useCallback(() => {
    workerRef.current?.postMessage({ type: 'stop' });
  }, []);

  return { ...state, load, switchModel, generate, stop };
}
