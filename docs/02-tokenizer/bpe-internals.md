# 02 · Tokenizer — Byte-level BPE internals

How byte-level BPE actually works, mapped onto **this** tokenizer. All numbers verified against
`artifacts/tokenizer.json` and `notebooks/06_tokenizer.ipynb`.

The full vocab decomposes exactly:

```
32000 total
   =     5  special tokens   (ids 0–4:   <|endoftext|> <|pad|> <|user|> <|assistant|> <|system|>)
   +   256  base byte tokens (ids 5–260: the full byte alphabet)
   + 31739  learned merges   (ids 261–31999)
```

Verified: `5 + 256 + 31739 = 32000`, and `model.merges` has exactly **31,739** entries.

---

## Pipeline shape

The tokenizer is a 4-stage pipeline (this is literally the structure stored in `tokenizer.json`):

```
normalizer:     null                                  (no normalization — bytes are kept raw)
pre_tokenizer:  Sequence[ Digits(individual_digits),  (1) split every digit into its own piece
                          ByteLevel(add_prefix_space=false) ]  (2) bytes → unicode, regex split
model:          BPE(unk_token=null, byte_fallback=false, fuse_unk=false)   (apply learned merges)
decoder:        ByteLevel                              (reverse the byte↔unicode mapping)
post_processor: null                                  (no auto-added BOS/EOS; we add ids by hand)
```

---

## (a) Byte-level pre-tokenization

### Step 1 — digit splitting (runs first)

`pre_tokenizers.Digits(individual_digits=True)` chops any run of digits into one piece per digit
**before** anything else sees them. So `"15000"` becomes five separate pieces `1 5 0 0 0`. Because
this happens pre-merge, the BPE trainer can never form a merge that spans two digits — hence **zero**
multi-digit tokens in the final vocab, and `2024` always encodes to `['2','0','2','4']`.

### Step 2 — byte-level mapping + regex split

`pre_tokenizers.ByteLevel(add_prefix_space=False)` does two things (GPT-2 style):

1. **Regex pre-split** (`use_regex=true`): the GPT-2 contraction/word/number/punctuation regex
   splits text into "words" so merges stay within token-ish chunks (and `Ġ` marks a leading space).
   `add_prefix_space=False` means no synthetic leading space is prepended to the first word.

2. **Byte → unicode remap.** Each raw byte `0x00–0xFF` is mapped to a *printable* Unicode codepoint
   so the BPE model (which works on unicode strings) can operate over bytes without control-char
   issues. This is why the vocab looks odd:
   - `Ġ` = the byte for **space** (`0x20`) remapped.
   - `ĠðŁĴĢ` = the leading-space + the 4 UTF-8 bytes of the emoji `💀` (`F0 9F 92 80`), each remapped.

   The **256 base byte tokens** (ids 5–260) are exactly these 256 remapped byte symbols, seeded via
   `initial_alphabet=ByteLevel.alphabet()`. Examples at the low end: id 5=`!`, id 6=`"`, … and the
   high "weird" ones like id 256=`Ŀ`, id 260=`Ń` are remapped non-printable/high bytes.

Because **every byte is already a token**, no input can ever fail to encode. This is the structural
guarantee behind "zero OOV" — there is no `<unk>` and no `byte_fallback` needed (`byte_fallback=false`).

---

## (b) The merge-learning algorithm (training)

BPE training is greedy frequency-driven pair merging. Conceptually:

```python
# 0. seed: every word is a sequence of single-byte tokens (the 256-symbol alphabet)
# 1. count every adjacent pair across the whole sampled corpus
# 2. merge the single most frequent pair into one new token
# 3. record that pair as a merge rule, add the new token to the vocab
# 4. repeat until vocab reaches the target (32000), respecting min_frequency
while vocab_size < 32000:
    pair = argmax_over_corpus(count_of_adjacent_pairs)   # e.g. ('Ġ','t')
    if count(pair) < min_frequency:                      # min_frequency = 2
        break
    new_token = pair[0] + pair[1]                        # 'Ġt'
    merges.append(pair)                                  # ordered merge rule
    vocab[new_token] = next_id
```

Trainer config (from the notebook):

```python
trainer = trainers.BpeTrainer(
    vocab_size=32000,
    special_tokens=["<|endoftext|>","<|pad|>","<|user|>","<|assistant|>","<|system|>"],
    initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),  # all 256 bytes seeded → zero OOV
    show_progress=True,
    min_frequency=2,
)
tokenizer.train_from_iterator(sample_texts(3_000_000_000), trainer=trainer)
```

The merges are **ordered** — id and apply-order both follow learning order. The first learned
merges in this tokenizer are the highest-frequency English/Hinglish digraphs:

| merge id-order | pair | meaning |
|---|---|---|
| 1 | `('Ġ','t')` → `Ġt` | space+t |
| 2 | `('Ġ','a')` → `Ġa` | space+a |
| 3 | `('i','n')` → `in` | |
| 4 | `('h','e')` → `he` | |
| 5 | `('Ġ','s')` → `Ġs` | space+s |

…down to the last (rarest) merges like `('Ġreal','ization')`, `('Ġcar','ic')`, `('uss','i')`.

### Training corpus sampling

Training does **not** read the whole corpus. `sample_texts(MAX_TRAIN_CHARS)` with
`MAX_TRAIN_CHARS = 3_000_000_000` pulls **~3 GB** of text, taking a roughly equal slice from
**each of the 46 shards** (`per_shard = max_chars // 46`) so Reddit and HF sources are fairly
represented rather than biased toward the first shards. Result: 32,000 vocab learned in **159 s**.

---

## (c) How many merge rules

```
merges = vocab_size − num_base_bytes − num_special
       = 32000      − 256             − 5
       = 31739
```

Confirmed: `len(model.merges) == 31739`. These occupy ids **261–31999**.

---

## (d) Why byte-level guarantees zero out-of-vocab

- The initial alphabet is the **complete set of 256 byte values**, all present as tokens before any
  merge is learned.
- Encoding always *starts* by turning text into bytes (UTF-8) and mapping each byte to its symbol —
  and each of those 256 symbols is in the vocab.
- Merges only ever *combine* existing tokens into a longer one; they never remove the base bytes.
- Therefore any byte sequence (any string, any language, any emoji, any binary garbage) decomposes
  into pieces that are all in-vocab. There is **literally no input** that produces an unknown token.

This is why the model config sets `unk_token=None`, `fuse_unk=false`, `byte_fallback=false` — none of
the OOV-handling machinery is needed.

---

## Encode flow (string → ids)

1. **Digits split** — every digit becomes its own piece.
2. **Regex pre-split** — GPT-2 regex chops into word-ish chunks; spaces become `Ġ`.
3. **Byte remap** — each chunk's bytes map to the 256-symbol alphabet.
4. **Apply merges greedily** — within each chunk, repeatedly apply the highest-priority applicable
   merge (lowest merge id wins) until no merge applies. The remaining tokens' ids are the output.

Example (from the notebook):

```
"bhai kya scene hai bc 💀 lowkey based ngl"
 → ['bhai','Ġkya','Ġscene','Ġhai','Ġbc','ĠðŁĴĢ','Ġlowkey','Ġbased','Ġngl']   (9 tokens)

"JEE 2024 me mera rank 15000 aaya tha bhai"
 → ['JEE','Ġ','2','0','2','4','Ġme','Ġmera','Ġrank','Ġ','1','5','0','0','0','Ġaaya','Ġtha','Ġbhai']  (18)
```

Note the digit-split: `2024` and `15000` are never single tokens.

---

## Decode flow (ids → string)

1. Look up each id → its byte-symbol string in the vocab.
2. Concatenate.
3. `decoders.ByteLevel()` reverses the byte↔unicode remap (turns `Ġ` back into space, reassembles
   the emoji bytes) and UTF-8-decodes to the final string.

Round-trip is **lossless** — verified PASS for Hinglish, emoji, and numbers in the notebook's quality
checklist. Special tokens (ids 0–4) are not byte sequences; they decode to their literal marker strings
(or are skipped, depending on `skip_special_tokens`).
