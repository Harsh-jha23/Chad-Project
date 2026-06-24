/**
 * analytics.ts — Chad frontend analytics client (offline-first)
 *
 * Fire-and-forget: every function catches its own errors and never throws.
 * The UI must never block on analytics. Backend downtime = silent no-op.
 *
 * IDs are generated client-side so retries through the outbox are safe:
 *   sessionId  — crypto.randomUUID(), persisted in localStorage (stable across reloads)
 *   messageId  — crypto.randomUUID() per assistant turn, returned SYNCHRONOUSLY
 *   eventId    — crypto.randomUUID() per event
 *
 * All requests are routed through sync.enqueue() rather than direct fetch.
 *
 * Intended call sites:
 *   - App load         → initSession()
 *   - Download starts  → logEvent('download_start')
 *   - Download done    → logEvent('download_complete', { durationMs })
 *   - Each chat turn   → const messageId = logMessage(payload)   ← SYNCHRONOUS
 *   - Star click       → logRating(messageId, rating)
 *   - Tab close        → logEvent('session_end')  [called via beforeunload]
 *   - First message    → logEvent('first_message')
 *   - Any error        → logEvent('error', { message })
 */

import FingerprintJS from '@fingerprintjs/fingerprintjs';

import { enqueue, bootstrapSync } from './sync';

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

export interface UTMParams {
  source: string | null;
  medium: string | null;
  campaign: string | null;
}

export interface VisitPayload {
  visitorId: string;
  fingerprint?: string;
  screen: { w: number; h: number; dpr: number };
  language: string;
  timezone: string;
  hardwareConcurrency: number;
  deviceMemory: number | null;
  referrer: string;
  utm: UTMParams;
}

export interface SessionState {
  visitorId: string;
  sessionId: string;
}

export type EventType =
  | 'download_start'
  | 'download_complete'
  | 'first_message'
  | 'error'
  | 'session_end';

export interface MessagePayload {
  turnIndex: number;
  prompt: string;
  response: string;
  modelVersion: string;
  params: {
    temperature: number;
    top_p: number;
    repetition_penalty: number;
    max_new_tokens: number;
  };
  latencyMs: number;
  tokPerSec: number;
  /** GIF phrase extracted from the model reply, if any. */
  gifPhrase?: string | null;
  /** Arithmetic expression evaluated during the calc round-trip. */
  calcExpr?: string | null;
  /** Result of the calc evaluation (stringified number or "ERR"). */
  calcResult?: string | null;
}

// ---------------------------------------------------------------------------
// Module state (in-memory; ids backed by localStorage)
// ---------------------------------------------------------------------------

const SESSION_ID_KEY = 'chad_session_id';
const VISITOR_ID_KEY = 'chad_visitor_id';

// In-memory session state — populated by initSession()
let _session: SessionState | null = null;

// ---------------------------------------------------------------------------
// Client-id helpers
// ---------------------------------------------------------------------------

/** Retrieve or create a stable sessionId in localStorage. */
function getOrCreateSessionId(): string {
  if (typeof window === 'undefined') return '';
  const stored = localStorage.getItem(SESSION_ID_KEY);
  if (stored) return stored;
  const id = crypto.randomUUID();
  localStorage.setItem(SESSION_ID_KEY, id);
  return id;
}

// ---------------------------------------------------------------------------
// Visitor ID (fingerprintjs, cached in localStorage)
// ---------------------------------------------------------------------------

export async function getVisitorId(): Promise<string> {
  if (typeof window === 'undefined') return '';

  const cached = localStorage.getItem(VISITOR_ID_KEY);
  if (cached) return cached;

  try {
    const fp = await FingerprintJS.load();
    const result = await fp.get();
    const id = result.visitorId;
    localStorage.setItem(VISITOR_ID_KEY, id);
    return id;
  } catch {
    // Fallback: stable random id
    const fallback = crypto.randomUUID();
    localStorage.setItem(VISITOR_ID_KEY, fallback);
    return fallback;
  }
}

// ---------------------------------------------------------------------------
// UTM parsing
// ---------------------------------------------------------------------------

function parseUTM(search: string): UTMParams {
  const params = new URLSearchParams(search);
  return {
    source: params.get('utm_source'),
    medium: params.get('utm_medium'),
    campaign: params.get('utm_campaign'),
  };
}

// ---------------------------------------------------------------------------
// initSession — call once on app load
// Idempotent: subsequent calls within the same browser session are no-ops.
// ---------------------------------------------------------------------------

let _initPromise: Promise<void> | null = null;

export async function initSession(): Promise<void> {
  if (typeof window === 'undefined') return;

  // Already initialised
  if (_session) return;

  // De-duplicate concurrent calls (React StrictMode double-invocation, etc.)
  if (_initPromise) return _initPromise;

  _initPromise = (async () => {
    try {
      bootstrapSync();

      const visitorId = await getVisitorId();
      const sessionId = getOrCreateSessionId();

      _session = { visitorId, sessionId };

      const payload: VisitPayload & { sessionId: string } = {
        visitorId,
        sessionId,
        screen: {
          w: window.screen.width,
          h: window.screen.height,
          dpr: window.devicePixelRatio ?? 1,
        },
        language: navigator.language,
        timezone: Intl.DateTimeFormat().resolvedOptions().timeZone,
        hardwareConcurrency: navigator.hardwareConcurrency ?? 1,
        deviceMemory: (navigator as unknown as { deviceMemory?: number }).deviceMemory ?? null,
        referrer: document.referrer,
        utm: parseUTM(location.search),
      };

      enqueue({ type: 'visit', path: '/api/visit', payload: payload as unknown as Record<string, unknown> });
    } catch (err) {
      console.warn('[analytics] initSession failed silently:', err);
    }
  })();

  return _initPromise;
}

// ---------------------------------------------------------------------------
// logEvent — fire-and-forget; uses sendBeacon for session_end
// ---------------------------------------------------------------------------

export function logEvent(type: EventType, data?: Record<string, unknown>): void {
  if (typeof window === 'undefined') return;
  if (!_session) return; // session not initialised yet — drop event

  const eventId = crypto.randomUUID();

  const payload = {
    eventId,
    visitorId: _session.visitorId,
    sessionId: _session.sessionId,
    type,
    data: data ?? null,
  };

  if (type === 'session_end') {
    // sendBeacon survives page unload; skip the outbox for this one
    try {
      const body = JSON.stringify(payload);
      navigator.sendBeacon(
        `${process.env.NEXT_PUBLIC_API_URL ?? 'http://localhost:8080'}/api/event`,
        new Blob([body], { type: 'application/json' }),
      );
    } catch {
      // sendBeacon not available — best-effort fetch (may not complete on unload)
      fetch(`${process.env.NEXT_PUBLIC_API_URL ?? 'http://localhost:8080'}/api/event`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
        keepalive: true,
      }).catch(() => {});
    }
    return;
  }

  enqueue({ type: 'event', path: '/api/event', payload });
}

// ---------------------------------------------------------------------------
// logMessage — call after each completed assistant turn.
// Returns the client messageId SYNCHRONOUSLY so the caller can store it on
// the bubble immediately — no await needed, no blocking the UI.
// ---------------------------------------------------------------------------

export function logMessage(messagePayload: MessagePayload): string {
  const messageId = crypto.randomUUID();

  if (typeof window === 'undefined') return messageId;
  if (!_session) return messageId;

  const payload = {
    messageId,
    visitorId: _session.visitorId,
    sessionId: _session.sessionId,
    ...messagePayload,
  };

  enqueue({ type: 'message', path: '/api/message', payload });

  return messageId;
}

// ---------------------------------------------------------------------------
// logRating — call when user clicks a star on a message bubble
// ---------------------------------------------------------------------------

export function logRating(messageId: string, rating: 1 | 2 | 3 | 4 | 5): void {
  if (typeof window === 'undefined') return;
  if (!messageId) return;

  enqueue({
    type: 'rating',
    path: '/api/rating',
    payload: { messageId, rating },
  });
}
