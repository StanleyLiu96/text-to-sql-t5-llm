# analyze_token_lengths.py
# ---------------------------------------------------------------------
# Purpose:
#   Measure how many T5 tokens your dataset lines use (NL inputs and SQL targets),
#   summarize stats (mean/median/percentiles/max), and save both a TSV
#   with per-example lengths and histograms as PNGs.
#   Use these results to choose safe truncation/generation lengths.
# ---------------------------------------------------------------------

import os, csv
import numpy as np
import matplotlib.pyplot as plt
from transformers import T5TokenizerFast

# Hugging Face tokenizer checkpoint to use for counting tokens
TOK = "google-t5/t5-small"
# Where dataset files live: expects data/{train,dev}.nl and data/{train,dev}.sql
DATA_DIR = "data"
# Where to write analysis outputs (TSV and PNGs)
OUT_DIR = "analysis"

# Small helper: percentile with NaN guard on empty arrays
def pct(arr, p): return float(np.percentile(arr, p)) if len(arr) else float('nan')

def lengths(lines, tok, add_special_tokens=False, append_eos=False):
    """
    Convert each text line to T5 token IDs and return an array of lengths.

    Args:
      lines: list of strings (one example per line).
      tok:   a T5 tokenizer.
      add_special_tokens:
        - If True, let the tokenizer add its default special tokens (e.g., </s>).
        - Typically True for encoder inputs (NL).
      append_eos:
        - If True, manually append the tokenizer's EOS token ID to the sequence.
        - Typically True for decoder targets (SQL) to mirror training.
    Returns:
      np.array[int32] with one length per input line.
    """
    L = []
    eos = tok.eos_token_id  # usually 1 for T5 (</s>)
    for s in lines:
        s = s.strip()
        if not s:
            # Treat empty lines as length 0 to keep indexing aligned
            L.append(0)
            continue
        # Tokenize without truncation so we can see the "true" length
        ids = tok.encode(s, add_special_tokens=add_special_tokens, truncation=False)
        # Optionally add EOS ourselves (used for SQL targets to match training)
        if append_eos and eos is not None:
            ids = ids + [eos]
        L.append(len(ids))
    return np.array(L, dtype=np.int32)

def read_lines(path):
    """
    Read a UTF-8 text file as a list of lines (including trailing newline stripped later).
    """
    with open(path, "r", encoding="utf-8") as f:
        return f.readlines()

def summarize(name, arr):
    """
    Print simple descriptive statistics for a length array:
      count, mean, median, p90, p95, p98, max
    """
    print(f"[{name}] count={len(arr)} "
          f"mean={arr.mean():.1f} median={pct(arr,50):.1f} "
          f"p90={pct(arr,90):.1f} p95={pct(arr,95):.1f} p98={pct(arr,98):.1f} max={arr.max() if len(arr) else 'NA'}")

def save_tsv(basename, nl_len, sql_len=None):
    """
    Save per-example token lengths to analysis/{basename}_lengths.tsv

    Columns:
      index   nl_len   [sql_len]
    """
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, f"{basename}_lengths.tsv")
    with open(path, "w", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        header = ["index","nl_len"]
        if sql_len is not None: header.append("sql_len")
        w.writerow(header)
        for i in range(len(nl_len)):
            row = [i, int(nl_len[i])]
            if sql_len is not None: row.append(int(sql_len[i]))
            w.writerow(row)
    print(f"[WRITE] {path}")

def save_hist(basename, arr, title, xlabel):
    """
    Save a histogram PNG of the provided length array to:
      analysis/{basename}_{xlabel}_hist.png
    """
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, f"{basename}_{xlabel}_hist.png")
    plt.figure()
    plt.hist(arr, bins=30)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("count")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"[PLOT]  {path}")

def main():
    # Build the T5 tokenizer once; reused for all splits/files
    tok = T5TokenizerFast.from_pretrained(TOK)

    # Do the same analysis for train and dev splits
    for split in ["train","dev"]:
        # Read natural language inputs and SQL targets
        nl = read_lines(os.path.join(DATA_DIR, f"{split}.nl"))
        sql = read_lines(os.path.join(DATA_DIR, f"{split}.sql"))

        # Encoder-side NL: let tokenizer add its default special tokens (e.g., </s>)
        nl_len  = lengths(nl, tok, add_special_tokens=True,  append_eos=False)  # encoder sees </s>
        # Decoder-side SQL targets: don't add special tokens automatically; append EOS manually
        sql_len = lengths(sql, tok, add_special_tokens=False, append_eos=True)   # we append EOS manually

        # Print summary stats to stdout for quick inspection
        summarize(f"{split} NL", nl_len)
        summarize(f"{split} SQL+EOS", sql_len)

        # Write per-example table and plots under analysis/
        base = f"{split}"
        save_tsv(base, nl_len, sql_len)
        save_hist(base, nl_len,      f"{split} NL token lengths",      "nl_len")
        save_hist(base, sql_len,     f"{split} SQL(+EOS) token lengths","sql_len")

if __name__ == "__main__":
    main()
