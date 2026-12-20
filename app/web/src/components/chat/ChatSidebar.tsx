/**
 * ChatSidebar — fixed left sidebar: wordmark, new-chat nav row, search inline
 * input, recents list (click to open, hover trash to delete), footer.
 *
 * On mobile (< md) it's hidden by default; a hamburger button in the main
 * column header toggles it open as an overlay.
 *
 * Reuses: ScrollArea from /components/ui. No big bordered buttons —
 * everything is compact nav rows matching the ChatGPT aesthetic.
 */
'use client';

import { useState, useRef, useEffect } from 'react';
import { Plus, Search, Trash2, X } from 'lucide-react';
import { ScrollArea } from '@/components/ui/scroll-area';
import { cn } from '@/lib/utils';
import type { Conversation } from '@/lib/conversations';

interface ChatSidebarProps {
  conversations: Conversation[];
  activeId: string | null;
  onSelect: (id: string) => void;
  onNew: () => void;
  onDelete: (id: string) => void;
  /** Whether the sidebar is open on mobile */
  mobileOpen: boolean;
  onMobileClose: () => void;
}

export function ChatSidebar({
  conversations,
  activeId,
  onSelect,
  onNew,
  onDelete,
  mobileOpen,
  onMobileClose,
}: ChatSidebarProps) {
  const [query, setQuery] = useState('');
  const [hoveredId, setHoveredId] = useState<string | null>(null);
  const searchRef = useRef<HTMLInputElement>(null);

  // Close sidebar on Escape when mobile overlay is open
  useEffect(() => {
    function onKey(e: KeyboardEvent) {
      if (e.key === 'Escape' && mobileOpen) onMobileClose();
    }
    document.addEventListener('keydown', onKey);
    return () => document.removeEventListener('keydown', onKey);
  }, [mobileOpen, onMobileClose]);

  const filtered = query.trim()
    ? conversations.filter((c) =>
        c.title.toLowerCase().includes(query.trim().toLowerCase()),
      )
    : conversations;

  function handleSelect(id: string) {
    onSelect(id);
    onMobileClose(); // close overlay on mobile after selection
  }

  function handleDelete(e: React.MouseEvent, id: string) {
    e.stopPropagation(); // don't trigger row select
    onDelete(id);
  }

  const sidebarContent = (
    <aside
      className={cn(
        'flex flex-col h-full shrink-0',
        'w-[260px] bg-[#141416] border-r border-[rgba(255,255,255,0.08)]',
        'px-2 py-2',
      )}
    >
      {/* ── Wordmark ─────────────────────────────── */}
      <div className="flex items-center justify-between px-2 py-2 shrink-0">
        <span className="text-[15px] font-semibold text-[#ececec]">chad</span>
        {/* Mobile close button */}
        <button
          type="button"
          className="md:hidden p-1 rounded-md text-[#9b9ba0] hover:text-[#ececec] hover:bg-[rgba(255,255,255,0.055)] transition-colors"
          onClick={onMobileClose}
          aria-label="Close sidebar"
        >
          <X size={14} />
        </button>
      </div>

      {/* ── New chat nav row ──────────────────────── */}
      <button
        type="button"
        onClick={() => { onNew(); onMobileClose(); }}
        className={cn(
          'h-9 rounded-lg px-2 flex items-center gap-2',
          'text-[14px] text-[#ececec]',
          'hover:bg-[rgba(255,255,255,0.055)] transition-colors',
          'focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[rgba(255,255,255,0.3)]',
          'shrink-0 w-full text-left',
        )}
      >
        <Plus size={15} strokeWidth={2} />
        New chat
      </button>

      {/* ── Search chats — inline input that looks like a nav row ──────────── */}
      <div className="relative h-9 flex items-center shrink-0">
        <Search
          size={14}
          className="absolute left-2 text-[#9b9ba0] pointer-events-none"
        />
        <input
          ref={searchRef}
          type="text"
          placeholder="Search chats"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          className={cn(
            'w-full h-9 rounded-lg pl-7 pr-2',
            'bg-transparent border-0 outline-none',
            'text-[14px] text-[#ececec] placeholder:text-[#76767c]',
            'hover:bg-[rgba(255,255,255,0.055)] focus:bg-[rgba(255,255,255,0.055)]',
            'transition-colors',
          )}
        />
      </div>

      {/* ── Recents label ─────────────────────────── */}
      <p className="px-2 mt-3 mb-1 text-[11px] uppercase tracking-wider text-[#76767c] shrink-0">
        Recents
      </p>

      {/* ── Recents list ─────────────────────────── */}
      <ScrollArea className="flex-1 min-h-0">
        {filtered.length === 0 ? (
          <p className="px-2 py-2 text-[13px] text-[#76767c]">
            {query ? 'No results' : 'No chats yet'}
          </p>
        ) : (
          <div className="pb-2">
            {filtered.map((convo) => {
              const isActive = activeId === convo.id;
              return (
                <div
                  key={convo.id}
                  role="button"
                  tabIndex={0}
                  onClick={() => handleSelect(convo.id)}
                  onKeyDown={(e) => e.key === 'Enter' && handleSelect(convo.id)}
                  onMouseEnter={() => setHoveredId(convo.id)}
                  onMouseLeave={() => setHoveredId(null)}
                  className={cn(
                    'relative h-8 rounded-lg px-2 flex items-center cursor-pointer select-none',
                    'text-[13px] transition-colors',
                    'focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[rgba(255,255,255,0.3)]',
                    isActive
                      ? 'bg-[rgba(255,255,255,0.09)] text-[#ececec]'
                      : 'text-[#9b9ba0] hover:bg-[rgba(255,255,255,0.055)]',
                  )}
                >
                  {/* 2px accent bar on active item */}
                  {isActive && (
                    <span
                      className="absolute left-0 top-1 bottom-1 w-[2px] rounded-full bg-[#e8b84b]"
                      aria-hidden="true"
                    />
                  )}
                  <span className="flex-1 truncate leading-none pl-1">
                    {convo.title}
                  </span>
                  {/* Trash — visible on hover only, right-aligned */}
                  {hoveredId === convo.id && (
                    <button
                      type="button"
                      onClick={(e) => handleDelete(e, convo.id)}
                      aria-label="Delete conversation"
                      className="shrink-0 p-0.5 rounded text-[#76767c] hover:text-[#9b9ba0] transition-colors"
                    >
                      <Trash2 size={12} />
                    </button>
                  )}
                </div>
              );
            })}
          </div>
        )}
      </ScrollArea>

      {/* ── Footer ───────────────────────────────── */}
      <p className="px-2 py-2 text-[11px] text-[#76767c] shrink-0">
        100% on-device
      </p>
    </aside>
  );

  return (
    <>
      {/* Desktop: always visible */}
      <div className="hidden md:flex h-screen sticky top-0">
        {sidebarContent}
      </div>

      {/* Mobile: overlay */}
      {mobileOpen && (
        <>
          {/* Backdrop */}
          <div
            className="fixed inset-0 z-40 bg-black/50 md:hidden"
            onClick={onMobileClose}
            aria-hidden="true"
          />
          {/* Drawer */}
          <div className="fixed inset-y-0 left-0 z-50 md:hidden flex h-screen">
            {sidebarContent}
          </div>
        </>
      )}
    </>
  );
}
