"""Clean the WhatsApp export into one processed JSONL and print a data report.

    .venv/bin/python scripts/prepare_whatsapp.py
    .venv/bin/python scripts/prepare_whatsapp.py --self "Your Name"   # override auto-detect

Output: data/processed/whatsapp.jsonl — one conversation per line:
    {"name", "is_group", "messages": [{"sender", "text", "is_me"}, ...]}

The printed report is aggregate counts only; no message content is shown.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from v3gpt.data.whatsapp import detect_self, load_conversations

DEFAULT_ROOT = Path("data/WhatsappData")
DEFAULT_OUT = Path("data/processed/whatsapp.jsonl")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument(
        "--self", dest="self_name", default=None,
        help="override the auto-detected 'you' sender name",
    )
    args = parser.parse_args()

    conversations = [c for c in load_conversations(args.root) if c.messages]
    me = args.self_name or detect_self(conversations)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for conv in conversations:
            record = {
                "name": conv.name,
                "is_group": conv.is_group,
                "messages": [
                    {"sender": m.sender, "text": m.text, "is_me": m.sender == me}
                    for m in conv.messages
                ],
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    # -- aggregate report (no message content) --------------------------------
    total_msgs = sum(len(c.messages) for c in conversations)
    my_msgs = sum(1 for c in conversations for m in c.messages if m.sender == me)
    total_chars = sum(len(m.text) for c in conversations for m in c.messages)
    my_chars = sum(len(m.text) for c in conversations for m in c.messages if m.sender == me)
    groups = sum(1 for c in conversations if c.is_group)

    def pct(part: int, whole: int) -> str:
        return f"{100 * part / whole:.1f}%" if whole else "0%"

    print(f"detected 'you'      : {me!r}")
    print(f"conversations       : {len(conversations)}  ({groups} group, {len(conversations) - groups} 1-on-1)")
    print(f"messages (cleaned)  : {total_msgs:,}")
    print(f"  - yours           : {my_msgs:,} ({pct(my_msgs, total_msgs)})")
    print(f"  - others          : {total_msgs - my_msgs:,}")
    print(f"text characters     : {total_chars:,}  (yours: {my_chars:,}, {pct(my_chars, total_chars)})")
    print(f"avg message length  : {total_chars / total_msgs:.0f} chars" if total_msgs else "")
    print(f"rough token estimate: ~{total_chars // 4:,} tokens (≈ chars/4; exact after tokenizer)")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
