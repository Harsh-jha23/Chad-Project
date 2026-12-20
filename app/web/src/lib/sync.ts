/**
 * sync.ts — Durable outbox for offline-first analytics.
 *
 * Queues ops in localStorage (`chad_outbox`) and drains them when reachable.
 * All functions are SSR-safe: every localStorage/window access is guarded by
 * `typeof window !== 'undefined'`.
 *
 * API:
 *   enqueue(op)      — persist an op and trigger a flush
 *   flush()          — drain FIFO; stops on first network failure
 *   pendingCount()   — number of ops still in the outbox
 *   onChange(cb)     — subscribe to outbox changes; returns an unsubscribe fn
 */

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

export type OpType = 'visit' | 'event' | 'message' | 'rating';

export interface OutboxOp {
  opId: string;
  type: OpType;
  path: string;       // e.g. '/api/message'
  payload: Record<string, unknown>;
  attempts: number;
  ts: number;         // ms since epoch, for debugging
}

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

const STORAGE_KEY = 'chad_outbox';
const MAX_QUEUE   = 200;   // drop oldest when exceeded
const MAX_ATTEMPTS = 5;    // drop op after this many failed attempts
const FLUSH_INTERVAL_MS = 30_000;

function getBaseUrl(): string {
  return process.env.NEXT_PUBLIC_API_URL ?? 'http://localhost:8080';
}

// ---------------------------------------------------------------------------
// Persistence helpers
// ---------------------------------------------------------------------------

function readQueue(): OutboxOp[] {
  if (typeof window === 'undefined') return [];
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return [];
    return JSON.parse(raw) as OutboxOp[];
  } catch {
    return [];
  }
}

function writeQueue(queue: OutboxOp[]): void {
  if (typeof window === 'undefined') return;
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(queue));
  } catch {
    // Storage quota exceeded — nothing we can do
    console.warn('[sync] localStorage write failed (quota?)');
  }
}

// ---------------------------------------------------------------------------
// Change subscribers
// ---------------------------------------------------------------------------

type ChangeListener = (count: number) => void;
const _listeners = new Set<ChangeListener>();

function notify(): void {
  const count = pendingCount();
  _listeners.forEach((fn) => fn(count));
}

export function onChange(cb: ChangeListener): () => void {
  _listeners.add(cb);
  return () => _listeners.delete(cb);
}

// ---------------------------------------------------------------------------
// pendingCount
// ---------------------------------------------------------------------------

export function pendingCount(): number {
  return readQueue().length;
}

// ---------------------------------------------------------------------------
// enqueue
// ---------------------------------------------------------------------------

export function enqueue(op: Omit<OutboxOp, 'opId' | 'attempts' | 'ts'>): void {
  if (typeof window === 'undefined') return;

  const queue = readQueue();

  const entry: OutboxOp = {
    ...op,
    opId: crypto.randomUUID(),
    attempts: 0,
    ts: Date.now(),
  };

  // Enforce max queue size — drop oldest to make room
  const trimmed = queue.length >= MAX_QUEUE ? queue.slice(queue.length - MAX_QUEUE + 1) : queue;
  if (trimmed.length < queue.length) {
    console.warn('[sync] outbox full — dropped oldest op');
  }

  trimmed.push(entry);
  writeQueue(trimmed);
  notify();

  // Kick off a flush immediately (non-blocking)
  flush();
}

// ---------------------------------------------------------------------------
// flush — drains FIFO; stops at first network error (back-pressure)
// ---------------------------------------------------------------------------

let _flushing = false;

export async function flush(): Promise<void> {
  if (typeof window === 'undefined') return;
  if (_flushing) return;
  _flushing = true;

  try {
    while (true) {
      const queue = readQueue();
      if (queue.length === 0) break;

      const op = queue[0];

      // Skip if attempts exceeded — drop and continue
      if (op.attempts >= MAX_ATTEMPTS) {
        console.warn('[sync] dropping op after max attempts:', op.opId, op.type);
        writeQueue(queue.slice(1));
        notify();
        continue;
      }

      try {
        const res = await fetch(`${getBaseUrl()}${op.path}`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(op.payload),
        });

        if (res.ok) {
          // Success — remove from queue
          writeQueue(readQueue().filter((o) => o.opId !== op.opId));
          notify();
        } else if (res.status >= 400 && res.status < 500) {
          // Client error (bad payload etc.) — drop so we don't retry forever
          console.warn('[sync] dropping op due to 4xx:', op.opId, res.status);
          writeQueue(readQueue().filter((o) => o.opId !== op.opId));
          notify();
        } else {
          // Server error — increment attempts and stop flushing (back-pressure)
          const updated = readQueue().map((o) =>
            o.opId === op.opId ? { ...o, attempts: o.attempts + 1 } : o,
          );
          writeQueue(updated);
          notify();
          break;
        }
      } catch {
        // Network failure — increment attempts and stop (retry after interval)
        const updated = readQueue().map((o) =>
          o.opId === op.opId ? { ...o, attempts: o.attempts + 1 } : o,
        );
        writeQueue(updated);
        notify();
        break;
      }
    }
  } finally {
    _flushing = false;
  }
}

// ---------------------------------------------------------------------------
// Bootstrap (call once on app load — SSR-safe)
// ---------------------------------------------------------------------------

let _bootstrapped = false;

export function bootstrapSync(): void {
  if (typeof window === 'undefined') return;
  if (_bootstrapped) return;
  _bootstrapped = true;

  // Flush on load
  flush();

  // Flush when the network comes back online
  window.addEventListener('online', () => flush());

  // Periodic flush every ~30s
  setInterval(() => flush(), FLUSH_INTERVAL_MS);
}
