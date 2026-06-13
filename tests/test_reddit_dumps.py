import json

import zstandard

from v3gpt.data.reddit_dumps import iter_comments, read_lines_zst


def _make_dump(path, comments):
    """Write a tiny ndjson.zst dump like the Pushshift per-subreddit files."""
    payload = "\n".join(json.dumps(c) for c in comments).encode() + b"\n"
    path.write_bytes(zstandard.ZstdCompressor().compress(payload))


def test_read_lines_zst_roundtrip(tmp_path):
    p = tmp_path / "x_comments.zst"
    _make_dump(p, [{"body": "a"}, {"body": "b"}, {"body": "c"}])
    assert [json.loads(l)["body"] for l in read_lines_zst(p)] == ["a", "b", "c"]


def test_iter_comments_cleans_and_filters(tmp_path):
    p = tmp_path / "india_comments.zst"
    _make_dump(p, [
        {"body": "bhai ye toh next level scene hai", "author": "someuser"},  # keep
        {"body": "[removed]", "author": "x"},                                # drop: placeholder
        {"body": "यह पूरा देवनागरी वाक्य है भाई", "author": "y"},             # drop: devanagari
        {"body": "ok", "author": "z"},                                       # drop: too short
        {"body": "nice post man", "author": "helpful_bot"},                  # drop: bot author
        {"body": "check [this](https://x.com) out bro", "author": "u"},      # keep, link cleaned
    ])
    bodies = list(iter_comments(p))
    assert "bhai ye toh next level scene hai" in bodies
    assert "check this out bro" in bodies
    assert len(bodies) == 2
