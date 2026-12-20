"""Tests for the WhatsApp parser, using synthetic chats only (no real data).

The ‎ characters below are real LEFT-TO-RIGHT MARKs — exactly the invisible
noise WhatsApp injects — so we verify they get stripped.
"""

from pathlib import Path

from v3gpt.data.whatsapp import (
    Conversation,
    Message,
    detect_self,
    load_conversations,
    parse_chat,
)

SAMPLE = (
    "[12/03/26, 9:15:01 AM] Arjun: hey\n"
    "[12/03/26, 9:15:05 AM] Rahul: yo whats up\n"
    "[12/03/26, 9:16:00 AM] Arjun: nothing much\n"
    "just chilling\n"                                              # multi-line continuation
    "[12/03/26, 9:17:00 AM] Rahul: ‎<attached: 0001-PHOTO.jpg>\n"  # media only -> dropped
    "[12/03/26, 9:18:00 AM] Arjun: nice pic\n"
    "‎<attached: 0002-PHOTO.jpg>\n"                          # caption kept, media dropped
    "[12/03/26, 9:19:00 AM] Rahul: image omitted\n"              # placeholder -> dropped
    "[12/03/26, 9:20:00 AM] Arjun: This message was deleted.\n"  # deleted -> dropped
    "[12/03/26, 9:21:00 AM] Rahul: lol ‎<This message was edited>\n"  # edited marker stripped
    "[12/03/26, 9:22:00 AM] Arjun created this group\n"          # system event -> dropped
    "[12/03/26, 9:23:00 AM] Arjun: still here?\n"
)


def test_parses_expected_messages():
    msgs = parse_chat(SAMPLE)
    assert msgs == [
        Message("Arjun", "hey"),
        Message("Rahul", "yo whats up"),
        Message("Arjun", "nothing much\njust chilling"),
        Message("Arjun", "nice pic"),
        Message("Rahul", "lol"),
        Message("Arjun", "still here?"),
    ]


def test_strips_invisible_marks():
    msgs = parse_chat("[1/1/26, 1:00:00 AM] A: ‎hello‏ world\n")
    assert msgs == [Message("A", "hello world")]


def test_system_event_does_not_swallow_next_message():
    # The group-event line must end cleanly and not merge into what follows.
    text = (
        "[1/1/26, 1:00:00 AM] A: first\n"
        "[1/1/26, 1:01:00 AM] B created this group\n"
        "[1/1/26, 1:02:00 AM] A: second\n"
    )
    assert parse_chat(text) == [Message("A", "first"), Message("A", "second")]


def test_group_vs_one_on_one():
    one_on_one = Conversation("x", [Message("A", "hi"), Message("B", "yo")])
    group = Conversation("y", [Message("A", "hi"), Message("B", "yo"), Message("C", "hey")])
    assert one_on_one.is_group is False
    assert group.is_group is True


def test_detect_self_picks_sender_in_most_chats():
    convs = [
        Conversation("c1", [Message("Arjun", "a"), Message("Papa", "b")]),
        Conversation("c2", [Message("Arjun", "a"), Message("Jija", "b")]),
        Conversation("c3", [Message("Arjun", "a"), Message("Dar", "b")]),
    ]
    assert detect_self(convs) == "Arjun"  # only sender present in every chat


def test_load_conversations_handles_folders_and_loose_files(tmp_path: Path):
    folder = tmp_path / "WhatsApp Chat - Papa"
    folder.mkdir()
    (folder / "_chat.txt").write_text("[1/1/26, 1:00:00 AM] Papa: beta khana khaya?\n", encoding="utf-8")
    (tmp_path / "_chat 2.txt").write_text("[1/1/26, 2:00:00 AM] Arjun: haan\n", encoding="utf-8")

    convs = load_conversations(tmp_path)
    names = {c.name for c in convs}
    assert names == {"Papa", "_chat 2"}
    assert sum(len(c.messages) for c in convs) == 2
