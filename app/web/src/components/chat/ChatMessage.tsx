/**
 * ChatMessage — renders a single user or assistant message.
 *
 * User: right-aligned subtle rounded bubble (bg-[#2b2b2e]).
 * Assistant: plain text on canvas, no bubble, no avatar.
 *
 * Star rating shown for completed assistant replies with a messageId.
 * GifPlayer shown under completed assistant replies that have a gifPhrase.
 * calcStatus triggers a transient "🧮 calculating…" indicator during the
 * calc round-trip (status === 'calculating').
 */
'use client';

import { Skeleton } from '@/components/ui/skeleton';
import { StarRating } from './StarRating';
import { GifPlayer } from './GifPlayer';
import { cn } from '@/lib/utils';

export interface Message {
  id: string;             // local uuid for React key
  role: 'user' | 'assistant';
  content: string;        // grows in real-time while streaming
  streaming?: boolean;    // true while tokens are arriving
  messageId?: string | null; // backend id returned by logMessage; null means logging failed
  gifPhrase?: string | null; // phrase to search for a GIF; set when generation completes
  /** Transient status emitted by the worker during the calc round-trip. */
  calcStatus?: 'calculating' | null;
}

interface ChatMessageProps {
  message: Message;
  onRate: (messageId: string, rating: 1 | 2 | 3 | 4 | 5) => void;
}

export function ChatMessage({ message, onRate }: ChatMessageProps) {
  const isUser = message.role === 'user';

  if (isUser) {
    return (
      <div className="flex justify-end">
        <div
          className={cn(
            'bg-[#2b2b2e] text-[#ececec] rounded-3xl px-4 py-2.5 max-w-[75%]',
            'text-[15px] leading-7 whitespace-pre-wrap break-words',
          )}
        >
          {message.content}
        </div>
      </div>
    );
  }

  // Assistant — plain text on canvas, no bubble
  return (
    <div className="flex flex-col items-start gap-1.5">
      {/* Message text or transient indicators */}
      <div className="text-[15px] leading-7 text-[#ececec] w-full">
        {message.streaming && message.content === '' && message.calcStatus !== 'calculating' ? (
          /* Typing indicator — three skeleton dots */
          <div className="flex items-center gap-1 py-1">
            <Skeleton className="size-1.5 rounded-full animate-bounce [animation-delay:0ms]" />
            <Skeleton className="size-1.5 rounded-full animate-bounce [animation-delay:150ms]" />
            <Skeleton className="size-1.5 rounded-full animate-bounce [animation-delay:300ms]" />
          </div>
        ) : message.calcStatus === 'calculating' ? (
          /* Calculating indicator — shown during the calc round-trip */
          <div className="flex items-center gap-1.5 py-1 text-[#9b9ba0] text-[13px]">
            <span>🧮</span>
            <span>calculating…</span>
          </div>
        ) : (
          <span className="whitespace-pre-wrap break-words">{message.content}</span>
        )}
      </div>

      {/* GIF — shown under completed assistant replies that have a gifPhrase */}
      {!message.streaming && message.gifPhrase && (
        <div className="rounded-2xl overflow-hidden max-w-[260px]">
          <GifPlayer phrase={message.gifPhrase} />
        </div>
      )}

      {/* Star rating — smaller/muted, only for finished assistant replies */}
      {!message.streaming && message.content && (
        <StarRating
          onRate={(rating) => {
            if (message.messageId) {
              onRate(message.messageId, rating);
            }
          }}
        />
      )}
    </div>
  );
}
