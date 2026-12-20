/**
 * BootCard — minimal load screen: wordmark, one description line,
 * slim "Load chad" button, and a progress bar while loading.
 *
 * Drop the big bordered card + bullet list from the old design.
 * Keep all props/behavior.
 */
'use client';

import { Progress } from '@/components/ui/progress';
import type { ProgressData } from '@/hooks/useChad';

interface BootCardProps {
  onLoad: () => void;
  loading: boolean;
  progress: ProgressData | null;
  error: string | null;
}

/** Derives a 0-100 percentage + human label from a transformers.js progress event. */
function describeProgress(p: ProgressData): { pct: number; label: string } {
  if (p.status === 'progress' && p.total && p.loaded != null) {
    const pct = Math.round((p.loaded / p.total) * 100);
    const mb = (p.total / 1e6).toFixed(0);
    const filename = p.file?.split('/').pop() ?? 'model';
    return { pct, label: `Downloading ${filename} · ${pct}% of ${mb} MB` };
  }
  if (p.status === 'done') {
    return { pct: 100, label: `Cached: ${p.file?.split('/').pop() ?? ''}` };
  }
  if (p.status === 'initiate') {
    return { pct: 0, label: `Fetching ${p.file?.split('/').pop() ?? 'files'}…` };
  }
  return { pct: 0, label: 'Loading…' };
}

export function BootCard({ onLoad, loading, progress, error }: BootCardProps) {
  const prog = progress ? describeProgress(progress) : null;

  return (
    <div className="flex flex-col items-center gap-6 px-4 w-full max-w-sm text-center">
      {/* Wordmark */}
      <span className="text-[26px] font-medium tracking-[-0.01em] text-[#ececec]">
        chad
      </span>

      {/* One-line description */}
      <p className="text-[15px] leading-7 text-[#9b9ba0]">
        A 100M Hinglish model that runs in your browser.
      </p>

      {/* Error state */}
      {error && (
        <div className="w-full rounded-lg border border-red-500/30 bg-red-500/10 px-3 py-2 text-sm text-red-400 text-left">
          <p className="font-medium">Could not load the model.</p>
          <p className="mt-0.5 text-xs opacity-80">
            Check your connection, then try again. If you&apos;re in an in-app
            browser (Instagram, WhatsApp), open this in Chrome or Safari.
          </p>
        </div>
      )}

      {/* Load button */}
      <button
        type="button"
        onClick={onLoad}
        disabled={loading}
        className="rounded-full px-5 h-10 bg-[#ececec] text-[#1c1c1e] text-[14px] font-medium disabled:opacity-50 transition-opacity hover:opacity-90 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[rgba(255,255,255,0.4)]"
      >
        {loading ? 'Loading…' : error ? 'Retry' : 'Load chad'}
      </button>

      {/* Progress bar — visible while loading */}
      {loading && (
        <div className="w-full space-y-1.5">
          <Progress value={prog?.pct ?? 0} className="h-1" />
          <p className="text-[11px] text-[#76767c] truncate">
            {prog?.label ?? 'Initialising…'}
          </p>
        </div>
      )}
    </div>
  );
}
