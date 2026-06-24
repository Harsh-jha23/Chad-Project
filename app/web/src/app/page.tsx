/**
 * Chat page — ChatGPT-style layout: fixed left sidebar + main chat column.
 *
 * Flow:
 *   idle    → BootCard (hero + "Load chad" button)
 *   loading → BootCard with real progress bar
 *   ready   → sidebar + main column (greeting or message list + composer)
 *   error   → BootCard with error state + retry
 *
 * Sidebar: wordmark, new-chat, search, recents (IndexedDB), delete.
 * Main column:
 *   - no/empty chat → centered greeting above composer
 *   - active chat   → message list + composer pinned at bottom
 *
 * Conversation store: IndexedDB via src/lib/conversations.ts.
 * On first run, migrates legacy localStorage['chad_chat_history'] into a
 * conversation (the old key is cleared by conversations.ts automatically).
 *
 * GIF toggle: persisted in localStorage['chad_gif_enabled'] (default ON).
 * When OFF — gifPhrase from the worker is ignored; GifPlayer never renders;
 * /api/gif is never fetched.
 *
 * Analytics wired:
 *   mount           → initSession()
 *   "Load chad"     → logEvent('download_start')
 *   model ready     → logEvent('download_complete', { durationMs })
 *   completed turn  → logMessage(payload) — SYNCHRONOUS; returns messageId
 *   star click      → logRating(messageId, rating)
 *   page unload     → logEvent('session_end') via beforeunload
 */
'use client';

import { useCallback, useEffect, useRef, useState } from 'react';
import { Menu } from 'lucide-react';

import { useChad, type ProgressData } from '@/hooks/useChad';
import { initSession, logEvent, logMessage, logRating } from '@/lib/analytics';
import { pendingCount, onChange as onSyncChange } from '@/lib/sync';
import * as ConvoStore from '@/lib/conversations';
import type { Conversation } from '@/lib/conversations';
import { MODELS, DEFAULT_MODEL_ID } from '@/lib/models';
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select';

import { BootCard } from '@/components/chat/BootCard';
import { ChatComposer } from '@/components/chat/ChatComposer';
import { ChatMessage, type Message } from '@/components/chat/ChatMessage';
import { ChatSidebar } from '@/components/chat/ChatSidebar';
import { ScrollArea } from '@/components/ui/scroll-area';
import { Button } from '@/components/ui/button';
import { Badge } from '@/components/ui/badge';

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

const GIF_KEY = 'chad_gif_enabled';

const GREETING: Message = {
  id: 'greet',
  role: 'assistant',
  content: 'kya scene hai? bol.',
};

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

function localId(): string {
  return crypto.randomUUID();
}

function loadGifEnabled(): boolean {
  if (typeof window === 'undefined') return true;
  try {
    const v = localStorage.getItem(GIF_KEY);
    return v === null ? true : JSON.parse(v) === true;
  } catch {
    return true;
  }
}

// ---------------------------------------------------------------------------
// Page
// ---------------------------------------------------------------------------

export default function ChatPage() {
  const chad = useChad();

  // ── Conversation state ──────────────────────────────────────────────────
  const [conversations, setConversations] = useState<Conversation[]>([]);
  const [activeId, setActiveId]           = useState<string | null>(null);
  const [messages, setMessages]           = useState<Message[]>([]);

  // ── Misc UI state ────────────────────────────────────────────────────────
  const [lastProgress, setLastProgress]   = useState<ProgressData | null>(null);
  const [firstMessage, setFirstMessage]   = useState(true);
  const [sidebarOpen, setSidebarOpen]     = useState(false);
  // pendingModelId — the model the user selected; cleared once it goes 'ready'.
  // Drives the selector value while a switch is in-flight so the picker doesn't
  // snap back to the previously-resident model during the download.
  const [pendingModelId, setPendingModelId] = useState<string | null>(null);
  const [gifEnabled, setGifEnabled]       = useState<boolean>(true); // hydrated in effect

  // ── Offline / outbox badge ────────────────────────────────────────────────
  const [isOnline, setIsOnline]     = useState<boolean>(true);
  const [outboxCount, setOutboxCount] = useState<number>(0);

  const bottomRef          = useRef<HTMLDivElement>(null);
  const downloadStartRef   = useRef<number | null>(null);
  const turnIndexRef       = useRef(0);
  // Track the active conversation id in a ref so callbacks don't capture stale state
  const activeIdRef        = useRef<string | null>(null);

  // Keep ref in sync
  useEffect(() => {
    activeIdRef.current = activeId;
  }, [activeId]);

  // ── Analytics init ────────────────────────────────────────────────────────
  useEffect(() => {
    initSession();
    const handleUnload = () => logEvent('session_end');
    window.addEventListener('beforeunload', handleUnload);
    return () => window.removeEventListener('beforeunload', handleUnload);
  }, []);

  // ── Hydrate GIF toggle + online status after mount (SSR-safe) ─────────────
  useEffect(() => {
    setGifEnabled(loadGifEnabled());
    setIsOnline(navigator.onLine);
  }, []);

  // ── Load conversation list from IndexedDB ─────────────────────────────────
  useEffect(() => {
    ConvoStore.list().then((convos) => {
      setConversations(convos);
      // Auto-select the most recent conversation if one exists
      if (convos.length > 0 && !activeId) {
        const latest = convos[0];
        setActiveId(latest.id);
        setMessages(latest.messages.length > 0 ? latest.messages : [{ ...GREETING }]);
      }
    });
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // ── Online/offline detection ──────────────────────────────────────────────
  useEffect(() => {
    const on  = () => setIsOnline(true);
    const off = () => setIsOnline(false);
    window.addEventListener('online',  on);
    window.addEventListener('offline', off);
    return () => { window.removeEventListener('online', on); window.removeEventListener('offline', off); };
  }, []);

  // ── Outbox count subscription ─────────────────────────────────────────────
  useEffect(() => {
    setOutboxCount(pendingCount());
    return onSyncChange((count) => setOutboxCount(count));
  }, []);

  // ── Auto-scroll to bottom whenever messages change ────────────────────────
  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages]);

  // ── Persist messages to IndexedDB whenever they change ───────────────────
  useEffect(() => {
    const id = activeIdRef.current;
    if (!id || messages.length === 0) return;
    // Skip persisting the lone greeting on an otherwise empty new chat
    const isJustGreeting = messages.length === 1 && messages[0].id === 'greet';
    if (isJustGreeting) return;

    const now = Date.now();
    ConvoStore.upsert({ id, messages, createdAt: now, updatedAt: now }).then((saved) => {
      setConversations((prev) => {
        const without = prev.filter((c) => c.id !== saved.id);
        return [saved, ...without]; // move to top
      });
    });
  }, [messages]);

  // ── Load the model ────────────────────────────────────────────────────────
  const handleLoad = useCallback(() => {
    logEvent('download_start');
    downloadStartRef.current = Date.now();

    chad
      .load(DEFAULT_MODEL_ID, (progress) => setLastProgress(progress))
      .then(() => {
        const durationMs = downloadStartRef.current
          ? Date.now() - downloadStartRef.current
          : undefined;
        logEvent('download_complete', durationMs != null ? { durationMs } : undefined);

        // If no active conversation, show the greeting empty state
        if (!activeIdRef.current) {
          setMessages([{ ...GREETING }]);
        }
      })
      .catch(() => {
        // error state reflected in chad.error
      });
  }, [chad]);

  // ── Switch model checkpoint ───────────────────────────────────────────────
  // Keeps the current conversation intact — the whole point of the A/B switcher.
  const handleSwitchModel = useCallback(
    (modelId: string) => {
      if (modelId === chad.activeModelId) return;
      setPendingModelId(modelId);
      chad
        .switchModel(modelId, (progress) => setLastProgress(progress))
        .then(() => setPendingModelId(null))
        .catch(() => setPendingModelId(null));
    },
    [chad],
  );

  // ── Select a conversation from the sidebar ────────────────────────────────
  const handleSelect = useCallback((id: string) => {
    setActiveId(id);
    ConvoStore.get(id).then((convo) => {
      if (convo) {
        setMessages(convo.messages.length > 0 ? convo.messages : [{ ...GREETING }]);
      }
    });
    setFirstMessage(true);
    turnIndexRef.current = 0;
  }, []);

  // ── New chat ──────────────────────────────────────────────────────────────
  const handleNew = useCallback(async () => {
    const convo = await ConvoStore.createNew();
    setConversations((prev) => [convo, ...prev]);
    setActiveId(convo.id);
    setMessages([{ ...GREETING }]);
    setFirstMessage(true);
    turnIndexRef.current = 0;
  }, []);

  // ── Delete a conversation ────────────────────────────────────────────────
  const handleDelete = useCallback(async (id: string) => {
    await ConvoStore.remove(id);
    setConversations((prev) => prev.filter((c) => c.id !== id));
    if (activeIdRef.current === id) {
      // Switch to the next conversation or start fresh
      setConversations((prev) => {
        const remaining = prev.filter((c) => c.id !== id);
        if (remaining.length > 0) {
          const next = remaining[0];
          setActiveId(next.id);
          ConvoStore.get(next.id).then((convo) => {
            setMessages(convo?.messages.length ? convo.messages : [{ ...GREETING }]);
          });
        } else {
          setActiveId(null);
          setMessages([{ ...GREETING }]);
        }
        return remaining;
      });
    }
  }, []);

  // ── Send a message ────────────────────────────────────────────────────────
  const handleSend = useCallback(
    async (text: string) => {
      if (chad.status !== 'ready') return;

      // Ensure there's an active conversation to write into
      let convoId = activeIdRef.current;
      if (!convoId) {
        const convo = await ConvoStore.createNew();
        setConversations((prev) => [convo, ...prev]);
        setActiveId(convo.id);
        convoId = convo.id;
      }

      // Log first_message event once
      if (firstMessage) {
        logEvent('first_message');
        setFirstMessage(false);
      }

      const userMsg: Message      = { id: localId(), role: 'user', content: text };
      const asstId                = localId();
      const asstPlaceholder: Message = {
        id: asstId,
        role: 'assistant',
        content: '',
        streaming: true,
      };

      setMessages((prev) => {
        // Drop the greeting message once the user sends the first real message
        const base = prev.filter((m) => m.id !== 'greet');
        return [...base, userMsg, asstPlaceholder];
      });

      const startMs  = Date.now();
      let tokenCount = 0;

      // Capture gif-enabled at send time so it can't flip mid-generation
      const gifEnabledAtSend = gifEnabled;

      try {
        // Build history from existing messages (skip empty placeholders + greeting)
        const history = messages
          .filter((m) => m.id !== 'greet' && m.content.trim() !== '')
          .map((m) => ({ role: m.role, content: m.content }));

        const fullHistory = [...history, { role: 'user' as const, content: text }];

        const result = await chad.generate(
          fullHistory,
          { temperature: 0.8, topP: 0.9, repetitionPenalty: 1.3, maxNewTokens: 200 },
          {
            onToken: (token: string) => {
              tokenCount++;
              setMessages((prev) =>
                prev.map((m) =>
                  m.id === asstId ? { ...m, content: m.content + token } : m,
                ),
              );
            },
            onStatus: (s: 'generating' | 'calculating') => {
              setMessages((prev) =>
                prev.map((m) =>
                  m.id === asstId
                    ? { ...m, calcStatus: s === 'calculating' ? 'calculating' : null }
                    : m,
                ),
              );
            },
            onGif: (phrase: string) => {
              // Only attach gifPhrase when GIF is enabled — this gates the fetch in GifPlayer
              if (!gifEnabledAtSend) return;
              setMessages((prev) =>
                prev.map((m) =>
                  m.id === asstId ? { ...m, gifPhrase: phrase } : m,
                ),
              );
            },
          },
        );

        const responseText =
          typeof result === 'string' ? result : (result as { text: string }).text;
        const gifPhrase =
          typeof result === 'string'
            ? null
            : ((result as { gifPhrase?: string | null }).gifPhrase ?? null);
        const calcData =
          typeof result === 'string'
            ? null
            : ((result as { calc?: { expr: string; result: string } | null }).calc ?? null);

        const latencyMs = Date.now() - startMs;
        const tokPerSec = tokenCount > 0 ? (tokenCount / latencyMs) * 1000 : 0;
        const turnIndex = turnIndexRef.current++;

        const messageId = logMessage({
          turnIndex,
          prompt: text,
          response: responseText.trim(),
          modelVersion: chad.activeModelId ?? DEFAULT_MODEL_ID,
          params: {
            temperature: 0.8,
            top_p: 0.9,
            repetition_penalty: 1.3,
            max_new_tokens: 200,
          },
          latencyMs,
          tokPerSec,
          gifPhrase:  gifEnabledAtSend ? (gifPhrase ?? undefined) : undefined,
          calcExpr:   calcData?.expr ?? undefined,
          calcResult: calcData?.result ?? undefined,
        });

        // Finalise the assistant bubble — gate gifPhrase by toggle
        setMessages((prev) =>
          prev.map((m) =>
            m.id === asstId
              ? {
                  ...m,
                  content: responseText.trim(),
                  streaming: false,
                  messageId,
                  gifPhrase: gifEnabledAtSend
                    ? (gifPhrase ?? m.gifPhrase ?? null)
                    : null,
                  calcStatus: null,
                }
              : m,
          ),
        );
      } catch {
        setMessages((prev) =>
          prev.map((m) =>
            m.id === asstId
              ? { ...m, content: '[error — try again]', streaming: false }
              : m,
          ),
        );
      }
    },
    [chad, messages, firstMessage, gifEnabled],
  );

  // ── Stop generation ───────────────────────────────────────────────────────
  const handleStop = useCallback(() => { chad.stop(); }, [chad]);

  // ── Rating handler ────────────────────────────────────────────────────────
  const handleRate = useCallback(
    (messageId: string, rating: 1 | 2 | 3 | 4 | 5) => { logRating(messageId, rating); },
    [],
  );

  // ── GIF toggle ────────────────────────────────────────────────────────────
  const handleGifToggle = useCallback((enabled: boolean) => {
    setGifEnabled(enabled);
  }, []);

  // ── Device label ──────────────────────────────────────────────────────────
  const deviceLabel =
    chad.isolated === true
      ? 'WASM · multi-thread ⚡'
      : chad.isolated === false
        ? 'WASM · single-thread'
        : 'WASM';

  // ── Offline / sync badges ─────────────────────────────────────────────────
  const showOfflineBadge = !isOnline;
  const showSyncBadge    = isOnline && outboxCount > 0;

  // ── Boot / loading / error screen ────────────────────────────────────────
  // Show the boot screen on first load (no model resident yet).
  // During a model *switch* (status=loading but activeModelId already set),
  // stay in the chat UI — conversation is preserved; the header selector
  // shows disabled + the selector value reflects what is being loaded.
  const isModelSwitching = chad.status === 'loading' && chad.activeModelId !== null;
  // Disable the selector while a load/switch is in-flight or generation is running.
  const selectorDisabled =
    chad.status === 'loading' ||
    chad.status === 'generating' ||
    chad.status === 'idle' ||
    chad.status === 'error';
  const showBoot =
    !isModelSwitching &&
    (chad.status === 'idle' ||
     chad.status === 'loading' ||
     chad.status === 'error');

  if (showBoot) {
    return (
      <main className="min-h-screen flex items-center justify-center p-4 bg-[#1c1c1e]">
        {(showOfflineBadge || showSyncBadge) && (
          <div className="fixed top-3 right-3 z-50">
            {showOfflineBadge && <Badge variant="destructive">offline — will sync</Badge>}
            {showSyncBadge    && <Badge variant="outline">{outboxCount} syncing…</Badge>}
          </div>
        )}
        <BootCard
          onLoad={handleLoad}
          loading={chad.status === 'loading'}
          progress={lastProgress}
          error={chad.error}
        />
      </main>
    );
  }

  // ── Full chat UI ──────────────────────────────────────────────────────────
  // True empty state: no messages or only the greeting
  const isEmptyChat =
    messages.length === 0 ||
    (messages.length === 1 && messages[0].id === 'greet');

  return (
    <div className="flex h-screen overflow-hidden bg-[#1c1c1e]">
      {/* Sidebar */}
      <ChatSidebar
        conversations={conversations}
        activeId={activeId}
        onSelect={handleSelect}
        onNew={handleNew}
        onDelete={handleDelete}
        mobileOpen={sidebarOpen}
        onMobileClose={() => setSidebarOpen(false)}
      />

      {/* Main column */}
      <main className="flex flex-col flex-1 min-w-0 h-screen bg-[#1c1c1e]">
        {/* ── Header ────────────────────────────────────────────────────── */}
        <header className="flex items-center justify-between px-4 py-2.5 shrink-0 md:py-2">
          {/* Hamburger on mobile */}
          <Button
            variant="ghost"
            size="icon"
            className="md:hidden size-8 text-[#9b9ba0] hover:text-[#ececec] hover:bg-[rgba(255,255,255,0.055)]"
            onClick={() => setSidebarOpen(true)}
            aria-label="Open sidebar"
          >
            <Menu size={16} />
          </Button>

          {/* On mobile, show "chad" wordmark in header */}
          <span className="md:hidden text-[15px] font-semibold text-[#ececec]">chad</span>

          {/* Right: model selector + badges (both mobile + desktop) */}
          <div className="flex items-center gap-2 ml-auto">
            {/* Model selector — visible once the model is ready or loading */}
            {(chad.status === 'ready' || chad.status === 'loading') && (
              <Select
                value={pendingModelId ?? chad.activeModelId ?? DEFAULT_MODEL_ID}
                onValueChange={handleSwitchModel}
                disabled={selectorDisabled}
              >
                <SelectTrigger
                  size="sm"
                  className="h-7 text-[11px] bg-[#2b2b2e] border-[rgba(255,255,255,0.08)] text-[#9b9ba0] hover:text-[#ececec] hover:border-[rgba(255,255,255,0.15)] transition-colors min-w-[140px]"
                  aria-label="Select model"
                >
                  <SelectValue />
                </SelectTrigger>
                <SelectContent className="bg-[#2b2b2e] border-[rgba(255,255,255,0.08)] text-[#ececec]">
                  {MODELS.map((m) => (
                    <SelectItem
                      key={m.id}
                      value={m.id}
                      className="text-[12px] focus:bg-[rgba(255,255,255,0.08)] focus:text-[#ececec]"
                    >
                      {m.label}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            )}

            {/* Loading indicator shown during a model switch */}
            {isModelSwitching && (
              <span className="text-[11px] text-[#76767c] whitespace-nowrap">
                loading…
              </span>
            )}

            {showOfflineBadge && (
              <Badge variant="destructive" className="text-[10px] h-4 px-1.5">
                offline — will sync
              </Badge>
            )}
            {showSyncBadge && (
              <Badge variant="outline" className="text-[10px] h-4 px-1.5">
                {outboxCount} syncing…
              </Badge>
            )}
          </div>
        </header>

        {/* ── Empty state: greeting + composer TOGETHER centered ─────────── */}
        {isEmptyChat ? (
          <div className="flex-1 flex flex-col items-center justify-center px-4">
            <div className="flex flex-col items-center w-full max-w-[680px] gap-7">
              <p className="text-[26px] font-medium tracking-[-0.01em] text-[#ececec]">
                kya scene hai? bol.
              </p>
              <ChatComposer
                onSend={handleSend}
                onStop={handleStop}
                generating={chad.status === 'generating' || isModelSwitching}
                deviceLabel={deviceLabel}
                gifEnabled={gifEnabled}
                onGifToggle={handleGifToggle}
              />
              <p className="text-[11px] text-[#76767c]">
                Chats are logged to improve the model.
              </p>
            </div>
          </div>
        ) : (
          /* ── Active chat: scrollable messages + composer pinned bottom ── */
          <>
            <ScrollArea className="flex-1 min-h-0">
              <div className="max-w-[768px] mx-auto px-4 py-6 space-y-6">
                {messages
                  .filter((m) => m.id !== 'greet')
                  .map((msg) => (
                    <ChatMessage key={msg.id} message={msg} onRate={handleRate} />
                  ))}
                <div ref={bottomRef} />
              </div>
            </ScrollArea>

            {/* Composer — sticky at bottom of the centered column */}
            <div className="shrink-0 sticky bottom-0 bg-[#1c1c1e] pb-4">
              <div className="max-w-[768px] mx-auto px-4">
                <ChatComposer
                  onSend={handleSend}
                  onStop={handleStop}
                  generating={chad.status === 'generating' || isModelSwitching}
                  deviceLabel={deviceLabel}
                  gifEnabled={gifEnabled}
                  onGifToggle={handleGifToggle}
                />
                <p className="mt-2 text-center text-[11px] text-[#76767c]">
                  Chats are logged to improve the model.
                </p>
              </div>
            </div>
          </>
        )}
      </main>
    </div>
  );
}
