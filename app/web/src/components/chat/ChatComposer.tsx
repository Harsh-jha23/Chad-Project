/**
 * ChatComposer — one rounded-[26px] pill with textarea + circular send/stop,
 * plus a slim controls row below the pill (GIF toggle + device label).
 *
 * Enter sends; Shift+Enter inserts newline.
 * GIF toggle is persisted in localStorage['chad_gif_enabled'].
 */
'use client';

import { useRef, useEffect, type KeyboardEvent } from 'react';
import { Send, Square } from 'lucide-react';
import { Switch } from '@/components/ui/switch';
import { Label } from '@/components/ui/label';
import { cn } from '@/lib/utils';

const GIF_KEY = 'chad_gif_enabled';

interface ChatComposerProps {
  onSend: (text: string) => void;
  onStop: () => void;
  generating: boolean;
  /** WASM device label — shown in the slim row below the pill */
  deviceLabel: string;
  /** Called whenever the GIF toggle changes, so the parent can gate fetches */
  onGifToggle?: (enabled: boolean) => void;
  /** Controlled GIF-enabled state (from parent for SSR-safe hydration) */
  gifEnabled: boolean;
}

export function ChatComposer({
  onSend,
  onStop,
  generating,
  deviceLabel,
  onGifToggle,
  gifEnabled,
}: ChatComposerProps) {
  const ref = useRef<HTMLTextAreaElement>(null);

  // Auto-focus once the chat is ready
  useEffect(() => {
    if (!generating) ref.current?.focus();
  }, [generating]);

  function handleKeyDown(e: KeyboardEvent<HTMLTextAreaElement>) {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      submit();
    }
  }

  function submit() {
    const text = ref.current?.value.trim() ?? '';
    if (!text || generating) return;
    ref.current!.value = '';
    // Reset auto-height
    ref.current!.style.height = 'auto';
    onSend(text);
  }

  function autoGrow() {
    const el = ref.current;
    if (!el) return;
    el.style.height = 'auto';
    el.style.height = Math.min(el.scrollHeight, 200) + 'px';
  }

  function handleGifToggle(checked: boolean) {
    try {
      localStorage.setItem(GIF_KEY, JSON.stringify(checked));
    } catch {
      // quota — best-effort
    }
    onGifToggle?.(checked);
  }

  return (
    <div className="w-full">
      {/* ── ONE rounded pill ─────────────────────────────────────────────── */}
      <div
        className={cn(
          'rounded-[26px] bg-[#2b2b2e] border border-[rgba(255,255,255,0.08)]',
          'px-2.5 py-2 flex items-end gap-2',
          'shadow-[0_2px_12px_rgba(0,0,0,0.3)]',
          'w-full',
        )}
      >
        <textarea
          ref={ref}
          placeholder="kuch bhi puchh…"
          disabled={generating}
          onKeyDown={handleKeyDown}
          onInput={autoGrow}
          rows={1}
          className={cn(
            'flex-1 bg-transparent border-0 outline-none resize-none',
            'text-[15px] leading-6 text-[#ececec] placeholder:text-[#76767c]',
            'py-1.5 px-2 max-h-[200px]',
            'focus:outline-none',
          )}
        />

        {/* Circular send / stop button */}
        {generating ? (
          <button
            type="button"
            onClick={onStop}
            aria-label="Stop generation"
            className={cn(
              'shrink-0 size-8 rounded-full',
              'bg-[#ececec] text-[#1c1c1e]',
              'grid place-items-center',
              'hover:bg-[rgba(255,255,255,0.7)] transition-colors',
              'focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[rgba(255,255,255,0.3)]',
            )}
          >
            <Square size={12} strokeWidth={2.5} />
          </button>
        ) : (
          <button
            type="button"
            onClick={submit}
            aria-label="Send message"
            className={cn(
              'shrink-0 size-8 rounded-full',
              'bg-[#ececec] text-[#1c1c1e]',
              'grid place-items-center',
              'hover:bg-[#e8b84b] transition-colors',
              'focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[rgba(255,255,255,0.3)]',
            )}
          >
            <Send size={13} strokeWidth={2.5} />
          </button>
        )}
      </div>

      {/* ── Slim controls row BELOW the pill ─────────────────────────────── */}
      <div className="mt-2 px-1 flex items-center justify-between text-[11px] text-[#76767c]">
        {/* GIF toggle — tiny switch + label */}
        <div className="flex items-center gap-1.5">
          <Switch
            id="gif-toggle"
            size="sm"
            checked={gifEnabled}
            onCheckedChange={handleGifToggle}
            aria-label="Toggle GIF responses"
          />
          <Label
            htmlFor="gif-toggle"
            className="text-[11px] text-[#76767c] cursor-pointer select-none"
          >
            GIF
          </Label>
        </div>
        {/* Device label — right side */}
        <span>{deviceLabel}</span>
      </div>
    </div>
  );
}
