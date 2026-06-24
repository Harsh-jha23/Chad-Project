/**
 * conversations.ts — IndexedDB-backed multi-conversation store.
 *
 * Each conversation has: id, title, messages[], createdAt, updatedAt.
 * Title = first user message truncated to ~40 chars; fallback "New chat".
 *
 * On first run, migrates the legacy single-key localStorage['chad_chat_history']
 * into a conversation (then clears the old key).
 *
 * All functions are SSR-safe: guarded by typeof window / indexedDB checks.
 *
 * API:
 *   list()            — all conversations, newest first
 *   get(id)           — one conversation by id, or null
 *   upsert(convo)     — create or update; resolves the saved Conversation
 *   remove(id)        — delete by id
 *   createNew()       — new empty conversation, persisted immediately
 */

import type { Message } from '@/components/chat/ChatMessage';

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

export interface Conversation {
  id: string;
  title: string;
  messages: Message[];
  createdAt: number;  // ms epoch
  updatedAt: number;
}

// ---------------------------------------------------------------------------
// DB constants
// ---------------------------------------------------------------------------

const DB_NAME    = 'chad_conversations';
const DB_VERSION = 1;
const STORE      = 'conversations';

// Legacy localStorage key — migrated once then cleared.
const LEGACY_KEY = 'chad_chat_history';

// ---------------------------------------------------------------------------
// DB open (singleton promise)
// ---------------------------------------------------------------------------

let _dbPromise: Promise<IDBDatabase> | null = null;

function openDB(): Promise<IDBDatabase> {
  if (typeof window === 'undefined' || !('indexedDB' in window)) {
    return Promise.reject(new Error('IndexedDB not available'));
  }
  if (_dbPromise) return _dbPromise;

  _dbPromise = new Promise<IDBDatabase>((resolve, reject) => {
    const req = indexedDB.open(DB_NAME, DB_VERSION);

    req.onupgradeneeded = (e) => {
      const db = (e.target as IDBOpenDBRequest).result;
      if (!db.objectStoreNames.contains(STORE)) {
        // Primary key = id; index on updatedAt for sorted listing
        const store = db.createObjectStore(STORE, { keyPath: 'id' });
        store.createIndex('by_updatedAt', 'updatedAt', { unique: false });
      }
    };

    req.onsuccess = (e) => resolve((e.target as IDBOpenDBRequest).result);
    req.onerror   = () => reject(req.error);
  });

  return _dbPromise;
}

// ---------------------------------------------------------------------------
// Low-level helpers
// ---------------------------------------------------------------------------

function idbGet(db: IDBDatabase, id: string): Promise<Conversation | null> {
  return new Promise((resolve, reject) => {
    const tx  = db.transaction(STORE, 'readonly');
    const req = tx.objectStore(STORE).get(id);
    req.onsuccess = () => resolve((req.result as Conversation) ?? null);
    req.onerror   = () => reject(req.error);
  });
}

function idbPut(db: IDBDatabase, convo: Conversation): Promise<void> {
  return new Promise((resolve, reject) => {
    const tx  = db.transaction(STORE, 'readwrite');
    const req = tx.objectStore(STORE).put(convo);
    req.onsuccess = () => resolve();
    req.onerror   = () => reject(req.error);
  });
}

function idbDelete(db: IDBDatabase, id: string): Promise<void> {
  return new Promise((resolve, reject) => {
    const tx  = db.transaction(STORE, 'readwrite');
    const req = tx.objectStore(STORE).delete(id);
    req.onsuccess = () => resolve();
    req.onerror   = () => reject(req.error);
  });
}

function idbGetAll(db: IDBDatabase): Promise<Conversation[]> {
  return new Promise((resolve, reject) => {
    const tx    = db.transaction(STORE, 'readonly');
    const store = tx.objectStore(STORE);
    const index = store.index('by_updatedAt');
    // IDBKeyRange.lowerBound(0) fetches all; direction 'prev' = newest first
    const req   = index.openCursor(IDBKeyRange.lowerBound(0), 'prev');
    const rows: Conversation[] = [];
    req.onsuccess = () => {
      const cursor = req.result;
      if (cursor) {
        rows.push(cursor.value as Conversation);
        cursor.continue();
      } else {
        resolve(rows);
      }
    };
    req.onerror = () => reject(req.error);
  });
}

// ---------------------------------------------------------------------------
// Title derivation
// ---------------------------------------------------------------------------

function deriveTitle(messages: Message[]): string {
  const first = messages.find((m) => m.role === 'user');
  if (!first?.content?.trim()) return 'New chat';
  const text = first.content.trim().replace(/\s+/g, ' ');
  return text.length > 40 ? text.slice(0, 40).trimEnd() + '…' : text;
}

// ---------------------------------------------------------------------------
// Migration: legacy single chat → one conversation
// ---------------------------------------------------------------------------

async function migrateLegacy(db: IDBDatabase): Promise<void> {
  if (typeof window === 'undefined') return;
  try {
    const raw = localStorage.getItem(LEGACY_KEY);
    if (!raw) return;
    const messages = JSON.parse(raw) as Message[];
    if (!Array.isArray(messages) || messages.length === 0) {
      localStorage.removeItem(LEGACY_KEY);
      return;
    }
    const now = Date.now();
    const convo: Conversation = {
      id:        crypto.randomUUID(),
      title:     deriveTitle(messages),
      messages,
      createdAt: now,
      updatedAt: now,
    };
    await idbPut(db, convo);
    localStorage.removeItem(LEGACY_KEY);
  } catch {
    // Best-effort migration — never throw
    localStorage.removeItem(LEGACY_KEY);
  }
}

// Track whether we've run migration in this session
let _migrated = false;

async function getDB(): Promise<IDBDatabase> {
  const db = await openDB();
  if (!_migrated) {
    _migrated = true;
    await migrateLegacy(db);
  }
  return db;
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/** Return all conversations, newest (highest updatedAt) first. */
export async function list(): Promise<Conversation[]> {
  try {
    const db = await getDB();
    return await idbGetAll(db);
  } catch {
    return [];
  }
}

/** Return a single conversation by id, or null if not found. */
export async function get(id: string): Promise<Conversation | null> {
  try {
    const db = await getDB();
    return await idbGet(db, id);
  } catch {
    return null;
  }
}

/**
 * Create or replace a conversation.
 * Title is re-derived from messages on every upsert.
 */
export async function upsert(convo: Omit<Conversation, 'title'> & { title?: string }): Promise<Conversation> {
  const now = Date.now();
  const full: Conversation = {
    ...convo,
    title: convo.title ?? deriveTitle(convo.messages),
    updatedAt: now,
    createdAt: convo.createdAt ?? now,
  };
  try {
    const db = await getDB();
    await idbPut(db, full);
  } catch {
    // Best-effort — caller shouldn't crash
  }
  return full;
}

/** Delete a conversation by id. */
export async function remove(id: string): Promise<void> {
  try {
    const db = await getDB();
    await idbDelete(db, id);
  } catch {
    // Best-effort
  }
}

/** Create and persist a new empty conversation; return it. */
export async function createNew(): Promise<Conversation> {
  const now  = Date.now();
  const convo: Conversation = {
    id:        crypto.randomUUID(),
    title:     'New chat',
    messages:  [],
    createdAt: now,
    updatedAt: now,
  };
  try {
    const db = await getDB();
    await idbPut(db, convo);
  } catch {
    // Best-effort
  }
  return convo;
}
