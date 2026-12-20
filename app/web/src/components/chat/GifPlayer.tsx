/**
 * GifPlayer — fetches /api/gif?q=<phrase> and renders an autoplay looping
 * video under the assistant bubble.
 *
 * - While fetching: tiny spinner.
 * - On null url (no match / error): renders nothing.
 * - On success: <video> rounded, max-width 240px, autoPlay loop muted playsInline.
 * - Never blocks or delays the text reply.
 */
'use client';

import { useEffect, useState } from 'react';

interface GifData {
  url: string | null;
  width?: number;
  height?: number;
  title?: string;
}

interface GifPlayerProps {
  phrase: string;
}

export function GifPlayer({ phrase }: GifPlayerProps) {
  const [state, setState] = useState<'loading' | 'ready' | 'empty'>('loading');
  const [gif, setGif] = useState<GifData | null>(null);

  useEffect(() => {
    if (!phrase) {
      setState('empty');
      return;
    }

    let cancelled = false;

    (async () => {
      try {
        const res = await fetch(`/api/gif?q=${encodeURIComponent(phrase)}`);
        if (cancelled) return;
        const data = (await res.json()) as GifData;
        if (cancelled) return;
        if (!data.url) {
          setState('empty');
        } else {
          setGif(data);
          setState('ready');
        }
      } catch {
        if (!cancelled) setState('empty');
      }
    })();

    return () => {
      cancelled = true;
    };
  }, [phrase]);

  if (state === 'loading') {
    return (
      <div className="mt-2 flex items-center justify-start">
        {/* Three-dot spinner matching the typing indicator style */}
        <div className="flex items-center gap-1 px-1 py-0.5">
          <span className="size-1.5 rounded-full bg-muted-foreground/40 animate-bounce [animation-delay:0ms]" />
          <span className="size-1.5 rounded-full bg-muted-foreground/40 animate-bounce [animation-delay:150ms]" />
          <span className="size-1.5 rounded-full bg-muted-foreground/40 animate-bounce [animation-delay:300ms]" />
        </div>
      </div>
    );
  }

  if (state === 'empty' || !gif?.url) {
    return null;
  }

  return (
    <div className="mt-2">
      {/* eslint-disable-next-line jsx-a11y/media-has-caption */}
      <video
        src={gif.url}
        autoPlay
        loop
        muted
        playsInline
        width={gif.width}
        height={gif.height}
        aria-label={gif.title ?? phrase}
        className="rounded-xl object-cover"
        style={{ maxWidth: '240px', display: 'block' }}
      />
    </div>
  );
}
