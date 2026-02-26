# peek_first_ids.py
# Print the token IDs for the FIRST example:
#   1) enc_ids = tokenizer.encode(nl, add_special_tokens=True)
#   2) tgt_ids = tokenizer.encode(sql, add_special_tokens=False)

import os
from transformers import T5TokenizerFast

TOK_NAME = "google-t5/t5-small"
DATA_DIR = "data"   # adjust if your data folder is elsewhere

def read_first_line(path):
    with open(path, "r", encoding="utf-8") as f:
        line = f.readline()
    return line.strip()

def main():
    tokenizer = T5TokenizerFast.from_pretrained(TOK_NAME)

    # --- Load the first NL and SQL lines (train split) ---
    nl_path = os.path.join(DATA_DIR, "train.nl")
    sql_path = os.path.join(DATA_DIR, "train.sql")

    nl = read_first_line(nl_path)
    sql = read_first_line(sql_path)

    # --- Encode exactly like your two snippets ---
    enc_ids = tokenizer.encode(
        nl,
        add_special_tokens=True,   # T5 will append </s> to the encoder sequence
        # truncation=True,
        # max_length=MAX_INPUT_LEN,
    )

    tgt_ids = tokenizer.encode(
        sql,
        add_special_tokens=True,  # we control EOS manually elsewhere
        # truncation=True,
        # max_length=MAX_TARGET_LEN - 1,
    )


    bos_id = tokenizer.convert_tokens_to_ids("<extra_id_0>")

    bos_tgt_ids = [bos_id] + tgt_ids[:-1]

    # --- Print results ---
    print("NL (first row):")
    print(nl)
    print("\nenc_ids (add_special_tokens=True):")
    print(enc_ids)
    print(f"len(enc_ids) = {len(enc_ids)}")

    print("\nSQL (first row):")
    print(sql)
    print("\ntgt_ids (add_special_tokens=False):")
    print(tgt_ids)
    print(f"len(tgt_ids) = {len(tgt_ids)}")

    print("bos_id: ", bos_id)

    print("bos_tgt_ids: ", bos_tgt_ids)

if __name__ == "__main__":
    main()
