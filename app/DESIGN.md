# chad — UI design spec (ChatGPT-faithful dark)

The current UI is bloated/boxy. This spec makes it match ChatGPT's refined,
minimal dark aesthetic. **Visual/layout refactor only — change NO functionality
or wiring.** Every value below is intentional; implement them exactly.

## Color tokens (dark)
| token | value | use |
|---|---|---|
| canvas (main) | `#1c1c1e` | main chat column bg |
| sidebar | `#141416` | sidebar bg (slightly darker than canvas) |
| surface | `#2b2b2e` | composer pill + user message bubble |
| hover | `rgba(255,255,255,0.055)` | sidebar row hover |
| active | `rgba(255,255,255,0.09)` | active sidebar row |
| text | `#ececec` | primary text |
| muted | `#9b9ba0` | secondary text, recents |
| faint | `#76767c` | labels, captions, device text |
| border | `rgba(255,255,255,0.08)` | hairline borders |
| accent | `#e8b84b` | chad's ONE signature — use sparingly: a 2px left bar on the active recent, and the send-button on hover. Nothing else. |

Apply these to the chat surfaces (explicit `bg-[#...]` / arbitrary classes are
fine to avoid touching global library tokens). Keep contrast LOW and calm.

## Typography
- Body font: **Inter** (via `next/font/google`) if a clean sans isn't already set. Apply app-wide.
- Greeting (empty state): `text-[26px] font-medium tracking-[-0.01em] text-[#ececec]`. NOT bold, NOT huge. No subtitle under it (delete the "Hinglish AI · 100% on-device" subtext).
- Messages: `text-[15px] leading-7`.
- Sidebar wordmark: `text-[15px] font-semibold`.
- Sidebar nav rows: `text-[14px]`. Recents rows: `text-[13px]`. Labels: `text-[11px] uppercase tracking-wider`.

## Sidebar  (width `260px`, bg sidebar, `border-r border-[border]`)
- Padding `px-2 py-2`. Compact, dense.
- Wordmark "chad" at top: `px-2 py-2 text-[15px] font-semibold`.
- Nav rows ("New chat" with Plus icon; "Search chats" with Search icon): each a
  row `h-9 rounded-lg px-2 flex items-center gap-2 text-[14px] text-[#ececec] hover:bg-[hover]`.
  NOT big bordered buttons. "Search chats" is a borderless inline input that
  *looks* like a nav row (transparent bg, magnifier icon, muted placeholder) and
  filters recents as you type.
- "Recents" label: `text-[11px] uppercase tracking-wider text-[faint] px-2 mt-3 mb-1`.
- Recents list (scroll): each item `h-8 rounded-lg px-2 flex items-center text-[13px] text-[muted] hover:bg-[hover] truncate`. Active item: `bg-[active] text-[#ececec]` with a `2px` left accent bar. Delete (trash) icon appears on hover only, right-aligned, faint.
- Footer (bottom): one tiny muted line `text-[11px] text-[faint] px-2 py-2`: "100% on-device". No fake account.
- Mobile (<md): sidebar slides over (drawer), hamburger toggles it. Keep existing toggle logic.

## Main column  (bg canvas)
- DELETE the top-left "ready" status text entirely.
- **Empty state** (no messages / just greeting): a single vertically+horizontally centered group (`flex flex-col items-center justify-center h-full`), max width `680px`: the greeting, then directly below it (gap ~28px) the composer. They sit TOGETHER in the center — composer is NOT pinned to the bottom in the empty state.
- **Active chat**: messages in a centered column `max-w-[768px] mx-auto px-4`, scrollable; the composer pinned at the bottom inside the same centered column (`sticky bottom-0`), with `pb-4` and a canvas-colored backdrop.

## Messages (match ChatGPT — drop avatars)
- User message: right-aligned, `bg-[surface] text-[#ececec] rounded-3xl px-4 py-2.5 max-w-[75%]`.
- Assistant message: left-aligned, **NO bubble, NO avatar** — just `text-[15px] leading-7 text-[#ececec]` on the canvas, full width of the column.
- Typing/streaming: a subtle 3-dot or a slim caret; the calc "🧮 calculating…" indicator stays (small, muted, under/in the assistant area).
- 5-star row: keep, but smaller and muted, left-aligned under the assistant text, low-contrast until hover.
- GifPlayer: unchanged behavior, rendered under the assistant message, `rounded-2xl max-w-[260px]`.

## Composer (the centerpiece — ONE rounded pill)
- Outer: `rounded-[26px] bg-[surface] border border-[border] px-2.5 py-2 flex items-end gap-2 shadow-[0_2px_12px_rgba(0,0,0,0.3)]`. Full width of its column (max ~`720px`).
- Textarea: `flex-1 bg-transparent border-0 outline-none resize-none text-[15px] leading-6 placeholder:text-[faint] py-1.5 px-2 max-h-[200px]` (auto-grow). Placeholder "kuch bhi puchh…".
- Send button: a `32px` circle, `rounded-full bg-[#ececec] text-[#1c1c1e] grid place-items-center`, hover `bg-[accent]`. While generating → Stop (square icon, same circle, subtle).
- NO floating badge/toggle pills above the composer. Instead, a SLIM controls row BELOW the pill (`mt-2 px-1 flex items-center justify-between text-[11px] text-[faint]`): left = a small GIF toggle (tiny `Switch` + "GIF" label); right = tiny device text "WASM · multi-thread ⚡". Subtle, low-contrast.
- Disclosure line: keep "Chats are logged to improve the model." as `text-[11px] text-[faint]` centered, very subtle.

## BootCard (load screen)
- Centered, minimal: the greeting-style wordmark + one line ("A 100M Hinglish model that runs in your browser."), a slim `Load chad` button (`rounded-full px-5 h-10 bg-[#ececec] text-[#1c1c1e] text-[14px] font-medium`), and the slim progress bar below while loading. Drop the big bordered card + bullet list; keep it to ~3 elements, calm and centered.

## Quality floor
Responsive to mobile, visible keyboard focus rings (subtle), `prefers-reduced-motion`
respected, dark only. Calm and precise — spend the boldness only on the accent bar
+ send hover. Everything else quiet.
