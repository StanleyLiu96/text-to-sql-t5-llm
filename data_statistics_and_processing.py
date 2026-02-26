# data_statistics_and_processing.py
#
# Purpose:
#   Print basic data statistics for the text-to-SQL dataset using the T5 tokenizer.
#   We produce two sets of stats:
#     Part 1 (RAW):     No special tokens at all (no BOS/EOS, no padding).
#     Part 2 (PREPROC): Add BOS/EOS and include PAD by padding sequences to the
#                       maximum length within each split (train/dev).
#
# What we print for each split (train, dev):
#   - Number of examples
#   - Mean sentence length                   (NL side)
#   - Mean SQL query length                  (SQL side)
#   - Vocabulary size (natural language)     (unique token ids observed on NL side)
#   - Vocabulary size (SQL)                  (unique token ids observed on SQL side)
#
# Notes:
#   • “Use the T5 tokenizer to report the statistics”: we always tokenize with
#     transformers.T5TokenizerFast("google-t5/t5-small").
#   • RAW part sets add_special_tokens=False and does NO padding; lengths are just
#     the number of subword ids produced by the tokenizer.
#   • PREPROC part:
#       - For NL: we append EOS (tokenizer.eos_token_id) and then pad to the
#         max NL length (within the split). PAD token contributes to vocabulary.
#       - For SQL: we prepend BOS (<extra_id_0>), append EOS, then pad to max SQL length.
#       - We report the *padded* mean lengths (as requested, since padding is part of “processing”).
#         For clarity, we also print the unpadded mean in parentheses.
#
# Run:
#   $ python data_statistics_and_processing.py
#
# Output:
#   Prints two sections: === RAW (no specials) === and === PRE-PROCESSED (BOS/EOS + PAD) ===
#   for both train and dev splits.

import os
import numpy as np
from typing import List, Tuple, Set
from transformers import T5TokenizerFast

# ---- Config ----
DATA_DIR = "data"
TOKENIZER_NAME = "google-t5/t5-small"

# Helper: safe mean on a 1-D numpy array (returns 0.0 if empty)
def mean1d(arr: np.ndarray) -> float:
    return float(arr.mean()) if arr.size else 0.0

def read_lines(path: str) -> List[str]:
    """Read a plain text file into a list of raw lines (stripped of trailing newlines)."""
    with open(path, "r", encoding="utf-8") as f:
        return [ln.rstrip("\n") for ln in f]

def tokenize_no_specials(tok: T5TokenizerFast, texts: List[str]) -> List[List[int]]:
    """
    Tokenize a list of strings into lists of token ids with NO special tokens.
    We set add_special_tokens=False so that no BOS/EOS/PAD is injected.
    """
    ids = []
    for s in texts:
        # Allow empty lines to become [] (length 0) — we still count them as examples.
        if s is None:
            s = ""
        toks = tok.encode(s, add_special_tokens=False)
        ids.append(toks)
    return ids

def lengths_and_vocab(seqs: List[List[int]]) -> Tuple[np.ndarray, Set[int]]:
    """
    Given a list of token-id sequences, return:
      - lengths: numpy array of per-sequence lengths
      - vocab:   set of unique token ids observed across all sequences
    """
    lens = np.array([len(x) for x in seqs], dtype=np.int32)
    vocab = set()
    for x in seqs:
        for t in x:
            vocab.add(t)
    return lens, vocab

def pad_to_max(seqs: List[List[int]], pad_id: int) -> Tuple[List[List[int]], int]:
    """
    Pad all sequences in 'seqs' to the maximum length found within 'seqs' using pad_id.
    Returns (padded_sequences, max_len_used).
    """
    if not seqs:
        return [], 0
    max_len = max(len(x) for x in seqs)
    padded = [x + [pad_id] * (max_len - len(x)) for x in seqs]
    return padded, max_len

def add_bos_eos_and_pad_for_nl(
    tok: T5TokenizerFast, nl_seqs_no_spec: List[List[int]]
) -> Tuple[List[List[int]], int, set]:
    """
    PRE-PROCESS NL:
      - Append EOS (</s>) to each NL sequence.
      - Pad all NL sequences to the maximum length within the split.
      - Return (padded_sequences, padded_len, vocab_set_including_PAD_and_EOS).
    """
    eos = tok.eos_token_id
    pad = tok.pad_token_id
    if eos is None:
        # Extremely unlikely for T5; if missing, skip EOS.
        nl_with_eos = [seq[:] for seq in nl_seqs_no_spec]
    else:
        nl_with_eos = [seq + [eos] for seq in nl_seqs_no_spec]

    # Collect vocab (include EOS if used)
    vocab = set()
    for seq in nl_with_eos:
        for t in seq:
            vocab.add(t)
    # Add PAD to vocab because we will pad
    if pad is not None:
        vocab.add(pad)

    # Pad to max length (within the split)
    padded, maxlen = pad_to_max(nl_with_eos, pad_id=pad if pad is not None else 0)
    return padded, maxlen, vocab

def add_bos_eos_and_pad_for_sql(
    tok: T5TokenizerFast, sql_seqs_no_spec: List[List[int]]
) -> Tuple[List[List[int]], int, set]:
    """
    PRE-PROCESS SQL:
      - Prepend BOS-like token: use <extra_id_0> from T5 as a start token for decoder inputs.
      - Append EOS (</s>) at the end.
      - Pad all SQL sequences to the maximum length within the split.
      - Return (padded_sequences, padded_len, vocab_set_including_BOS/EOS/PAD).
    """
    pad = tok.pad_token_id
    eos = tok.eos_token_id
    bos_id = tok.convert_tokens_to_ids("<extra_id_0>")
    if bos_id is None:
        # Fallback if extra ids not present (rare for T5); use PAD as BOS.
        bos_id = pad if pad is not None else 0

    sql_with_marks = []
    vocab = set()
    for seq in sql_seqs_no_spec:
        new_seq = [bos_id] + list(seq)  # prepend BOS-like id
        if eos is not None:
            new_seq.append(eos)        # append EOS
            vocab.add(eos)
        sql_with_marks.append(new_seq)
        for t in new_seq:
            vocab.add(t)
    if pad is not None:
        vocab.add(pad)

    padded, maxlen = pad_to_max(sql_with_marks, pad_id=pad if pad is not None else 0)
    return padded, maxlen, vocab

def print_block(title: str, n_examples: int, nl_len_mean: float, sql_len_mean: float,
                nl_vocab_sz: int, sql_vocab_sz: int):
    """Pretty-printer for one split’s statistics."""
    print(f"\n{title}")
    print(f"  Number of examples              : {n_examples}")
    print(f"  Mean sentence length (NL)       : {nl_len_mean:.2f} tokens")
    print(f"  Mean SQL query length (SQL)     : {sql_len_mean:.2f} tokens")
    print(f"  Vocabulary size (natural lang.) : {nl_vocab_sz}")
    print(f"  Vocabulary size (SQL)           : {sql_vocab_sz}")

def main():
    tok = T5TokenizerFast.from_pretrained(TOKENIZER_NAME)

    for split in ["train", "dev"]:
        nl_path = os.path.join(DATA_DIR, f"{split}.nl")
        sql_path = os.path.join(DATA_DIR, f"{split}.sql")
        if not (os.path.exists(nl_path) and os.path.exists(sql_path)):
            print(f"[WARN] Missing {split} files; expected {nl_path} and {sql_path}")
            continue

        nl_texts = read_lines(nl_path)
        sql_texts = read_lines(sql_path)
        n_examples = len(nl_texts)

        # -----------------------
        # Part 1: RAW (no specials)
        # -----------------------
        nl_ids_raw  = tokenize_no_specials(tok, nl_texts)   # no BOS/EOS, no PAD
        sql_ids_raw = tokenize_no_specials(tok, sql_texts)  # no BOS/EOS, no PAD

        nl_len_raw,  nl_vocab_raw  = lengths_and_vocab(nl_ids_raw)
        sql_len_raw, sql_vocab_raw = lengths_and_vocab(sql_ids_raw)

        print_block(
            title=f"=== {split.upper()} • RAW (no specials) ===",
            n_examples=n_examples,
            nl_len_mean=mean1d(nl_len_raw),
            sql_len_mean=mean1d(sql_len_raw),
            nl_vocab_sz=len(nl_vocab_raw),
            sql_vocab_sz=len(sql_vocab_raw),
        )

        # ---------------------------------------------
        # Part 2: PRE-PROCESSED (BOS/EOS + PAD included)
        # ---------------------------------------------
        # For NL: append EOS, then pad to max length within this split (PAD counts)
        nl_prep_unpadded = [seq + ([tok.eos_token_id] if tok.eos_token_id is not None else []) for seq in nl_ids_raw]
        nl_unpadded_lens = np.array([len(s) for s in nl_prep_unpadded], dtype=np.int32)
        nl_padded, nl_maxlen, nl_vocab_prep = add_bos_eos_and_pad_for_nl(tok, nl_ids_raw)
        nl_padded_lens = np.array([len(s) for s in nl_padded], dtype=np.int32)  # all == nl_maxlen

        # For SQL: prepend BOS (<extra_id_0>), append EOS, then pad to max length within this split
        sql_prep_unpadded = []
        bos_id = tok.convert_tokens_to_ids("<extra_id_0>") or (tok.pad_token_id or 0)
        for seq in sql_ids_raw:
            new_seq = [bos_id] + list(seq) + ([tok.eos_token_id] if tok.eos_token_id is not None else [])
            sql_prep_unpadded.append(new_seq)
        sql_unpadded_lens = np.array([len(s) for s in sql_prep_unpadded], dtype=np.int32)

        sql_padded, sql_maxlen, sql_vocab_prep = add_bos_eos_and_pad_for_sql(tok, sql_ids_raw)
        sql_padded_lens = np.array([len(s) for s in sql_padded], dtype=np.int32)  # all == sql_maxlen

        # Report padded means (what the model actually sees after padding), and include
        # the unpadded mean in parentheses for intuition.
        print(f"\n=== {split.upper()} • PRE-PROCESSED (BOS/EOS + PAD) ===")
        print(f"  Number of examples                            : {n_examples}")
        print(f"  Mean sentence length (NL, padded)             : {mean1d(nl_padded_lens):.2f} tokens "
              f"(unpadded mean {mean1d(nl_unpadded_lens):.2f}, max {nl_maxlen})")
        print(f"  Mean SQL query length (SQL, padded)           : {mean1d(sql_padded_lens):.2f} tokens "
              f"(unpadded mean {mean1d(sql_unpadded_lens):.2f}, max {sql_maxlen})")
        print(f"  Vocabulary size (natural lang., incl PAD/EOS) : {len(nl_vocab_punny := nl_vocab_prep)}")
        print(f"  Vocabulary size (SQL, incl BOS/EOS/PAD)       : {len(sql_vocab_prep)}")

if __name__ == "__main__":
    main()
