/**
 * StarRating — 5-star interactive rating row.
 *
 * Minimal and non-invasive: appears under completed assistant replies.
 * Calls onRate(n) once; after that the chosen star is locked in.
 *
 * Adapted from origin-ui comp-118 (star button) pattern, using the
 * lucide-react StarIcon already present in the project.
 */
'use client';

import { useState } from 'react';
import { Star } from 'lucide-react';
import { cn } from '@/lib/utils';

interface StarRatingProps {
  onRate: (rating: 1 | 2 | 3 | 4 | 5) => void;
}

export function StarRating({ onRate }: StarRatingProps) {
  const [hovered, setHovered] = useState<number>(0);
  const [chosen, setChosen] = useState<number>(0);

  function handleClick(n: number) {
    if (chosen) return; // locked after first rating
    setChosen(n);
    onRate(n as 1 | 2 | 3 | 4 | 5);
  }

  const filled = chosen || hovered;

  return (
    <div
      className="flex items-center gap-0.5"
      onMouseLeave={() => !chosen && setHovered(0)}
      aria-label="Rate this response"
    >
      {[1, 2, 3, 4, 5].map((n) => (
        <button
          key={n}
          type="button"
          disabled={!!chosen}
          aria-label={`${n} star`}
          onMouseEnter={() => !chosen && setHovered(n)}
          onClick={() => handleClick(n)}
          className={cn(
            'p-0.5 transition-colors disabled:cursor-default',
            n <= filled
              ? 'text-amber-400'
              : 'text-muted-foreground/30 hover:text-muted-foreground/60',
          )}
        >
          <Star
            size={13}
            className={cn(
              'transition-all',
              n <= filled ? 'fill-amber-400' : 'fill-transparent',
            )}
          />
        </button>
      ))}
      {chosen > 0 && (
        <span className="ml-1 text-[11px] text-muted-foreground/60">thanks</span>
      )}
    </div>
  );
}
