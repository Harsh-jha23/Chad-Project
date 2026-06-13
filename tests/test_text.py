from v3gpt.data.reddit import clean_comment
from v3gpt.data.text import (
    clean_pretrain_doc,
    deep_clean,
    devanagari_ratio,
    is_boilerplate,
    is_latin,
    is_romanized,
    normalize,
    strip_quote_lines,
    strip_social,
)


def test_normalize_collapses_whitespace_and_invisibles():
    assert normalize("  hello​   world \n bro ") == "hello world bro"


def test_normalize_handles_non_strings():
    assert normalize(None) == ""
    assert normalize(123) == ""


def test_devanagari_ratio_and_romanized():
    assert devanagari_ratio("hello world") == 0.0
    assert devanagari_ratio("क्या हाल है") == 1.0
    assert is_romanized("yeh kya scene hai")          # roman -> kept
    assert not is_romanized("यह क्या सीन है")          # devanagari -> dropped


def test_strip_social_removes_handles_urls_hashes():
    assert strip_social("@user lol https://x.com/y #funny bro") == "lol funny bro"


def test_clean_comment_strips_markdown_and_entities():
    assert clean_comment("check [this](https://x.com) out &amp; enjoy") == "check this out & enjoy"


def test_clean_comment_drops_placeholders():
    assert clean_comment("[removed]") == ""
    assert clean_comment("[deleted]") == ""
    assert clean_comment("   ") == ""


def test_deep_clean_strips_underscore_image_tag_but_keeps_code():
    assert deep_clean("nice photo bro ___ IMAGE ___") == "nice photo bro"
    assert deep_clean("the ______ IMAGE ______ is gone") == "the is gone"
    assert "__init__" in deep_clean("override the __init__ method")  # real code kept


def test_deep_clean_strips_placeholders_entities_citations():
    assert deep_clean("call me <|phonenumber|> or <|email|>") == "call me or"
    assert deep_clean("score &#32;is&#32; great") == "score is great"
    assert deep_clean("fact[1] needs a source [citation needed]") == "fact needs a source"
    assert deep_clean("ping u/savevideobot now") == "ping now"


def test_is_latin():
    assert is_latin("yeh kya scene hai bhai")           # romanized Hinglish
    assert is_latin("what a disgrace honestly")         # english
    assert not is_latin("ഇത് മലയാളം ആണ് സുഹൃത്തെ")      # malayalam
    assert not is_latin("இது தமிழ் நண்பரே")             # tamil
    assert not is_latin("это по-русски брат")           # russian


def test_is_boilerplate():
    assert is_boilerplate("Your post has been removed because your account doesn't meet the minimum account age")
    assert is_boilerplate("I am a bot, and this action was performed automatically")
    assert is_boilerplate("DM me your Telegram ID so I can add you")
    assert not is_boilerplate("bhai ye movie removed kar di kya theatre se")  # 'removed' but real


def test_strip_quote_lines():
    assert strip_quote_lines("> quoted text\nmy actual reply") == "my actual reply"


def test_clean_pretrain_doc_keeps_good_drops_junk():
    assert clean_pretrain_doc("bhai ye toh next level scene hai fr 💀") is not None
    assert clean_pretrain_doc("ok") is None                                  # too short
    assert clean_pretrain_doc("இது தமிழ் நண்பரே வணக்கம்") is None             # non-latin
    assert clean_pretrain_doc("Your post was removed for violation of rule 3") is None  # boilerplate
    assert clean_pretrain_doc("12345 !!! ### 67890 @@@") is None             # mostly symbols
