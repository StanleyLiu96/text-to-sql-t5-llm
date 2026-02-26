import os, random, re, string
from collections import Counter
from tqdm import tqdm
import pickle

from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence

import nltk
nltk.download('punkt')
from transformers import T5TokenizerFast
import torch


# ----------------------------
# Constants used across file
# ----------------------------
PAD_IDX = 0
DEFAULT_MODEL = "google-t5/t5-small"
MAX_INPUT_LEN = 512            # Reasonable cap for NL inputs
MAX_TARGET_LEN = 512           # Reasonable cap for SQL targets
# TASK_PREFIX = "translate to SQL: "  # Helpful task hint for T5 (improves convergence)

class T5Dataset(Dataset):
    """
    A small dataset class that prepares examples for T5 (encoder-decoder).

    • On train/dev: returns tokenized encoder inputs + decoder inputs/targets.
    • On test: returns only encoder inputs (no targets available).

    We do tokenization here (inside the dataset) so that the collate function
    can simply "pad and stack" the variable-length tensors into fixed-size
    batches.
    """

    def __init__(self, data_folder, split):
        '''
        Skeleton for the class for performing data processing for the T5 model.

        Some tips for implementation:
            * You should be using the 'google-t5/t5-small' tokenizer checkpoint to tokenize both
              the encoder and decoder output. 
            * You want to provide the decoder some beginning of sentence token. Any extra-id on the
              T5Tokenizer should serve that purpose.
            * Class behavior should be different on the test set.
        
        Args:
            data_folder (str): path to the data directory (expects files like train.nl, train.sql)
            split (str): one of {"train", "dev", "test"}

        Notes:
            * Use the T5 tokenizer for BOTH encoder (NL) and decoder (SQL).
            * T5 does not really have a standard BOS token; we will provide a custom
              "start" token to the decoder. Any <extra_id_x> token works.
              We use <extra_id_0> as the decoder's very first token.
            * Behavior differs for test: no targets are loaded or returned.
        '''
        # TODO
        self.split = split
        self.data_folder = data_folder

        # Initialize tokenizer once and reuse it for all samples
        self.tokenizer = T5TokenizerFast.from_pretrained(DEFAULT_MODEL)

        # Choose a "BOS-like" token for decoder starts. T5 provides <extra_id_0..99>.
        self.bos_id = self.tokenizer.convert_tokens_to_ids("<extra_id_0>")
        # if self.bos_id is None:
        #     # Very unlikely fallback: if extra ids are missing, use pad as start.
        #     self.bos_id = self.tokenizer.pad_token_id

        # Containers for tokenized sequences (each entry will be a 1D LongTensor, UNpadded)
        self.encoder_ids = []              # list[Tensor] — input ids for the encoder
        self.decoder_inputs = []           # list[Tensor] — input ids for the decoder (starts with BOS-like id)
        self.decoder_targets = []          # list[Tensor] — target ids (tokens to predict)
        self.initial_decoder_inputs = []   # list[Tensor] — shape [1], first token for generation

        # Actually read the text files and tokenize examples.
        self.process_data(self.data_folder, self.split, self.tokenizer)

    def process_data(self, data_folder, split, tokenizer):
        """
        Read .nl (and .sql for non-test splits), then tokenize.

        Tokenization strategy for the decoder (teacher forcing):
            decoder_inputs  = [BOS] + target_without_eos
            decoder_targets = target_with_eos

        So at each time step t:
            • model sees decoder_inputs[t]
            • model should predict decoder_targets[t]

        This is the standard "shifted right" setup for seq2seq training.
        """
        # TODO
        # Load natural language inputs
        nl_path = os.path.join(data_folder, f"{split}.nl")
        nl_lines = load_lines(nl_path)  # -> List[str]

        # Load SQL targets if we are NOT on the test split
        if split != "test":
            sql_path = os.path.join(data_folder, f"{split}.sql")
            sql_lines = load_lines(sql_path)
            assert len(nl_lines) == len(sql_lines), "Mismatch between NL and SQL line counts."

        for i, nl in enumerate(nl_lines):
            # 1) ENCODER INPUTS: tokenize the NL with a helpful prefix
            enc_ids = tokenizer.encode(
                nl,
                add_special_tokens=True,     # include special tokens like </s>
                # truncation=True,
                # max_length=MAX_INPUT_LEN
            )

            # 2) DECODER INPUTS/TARGETS: only for train/dev
            if split != "test":
                sql = sql_lines[i]

                # Tokenize SQL; we'll append EOS manually so we set add_special_tokens=False
                tgt_ids = tokenizer.encode(
                    sql,
                    add_special_tokens=True,
                    # # truncation=True,
                    # max_length=MAX_TARGET_LEN - 1  # leave room to append EOS
                )

                # T5 usually has eos_token_id = 1 (</s>)
                # eos_id = tokenizer.eos_token_id
                # tgt_with_eos = tgt_ids + [eos_id]

                # Decoder inputs start with our BOS-like token, then the target ids
                dec_in = [self.bos_id] + tgt_ids[:-1]
                dec_tg = tgt_ids

                # Convert to 1D tensors
                self.decoder_inputs.append(torch.tensor(dec_in, dtype=torch.long))
                self.decoder_targets.append(torch.tensor(dec_tg, dtype=torch.long))
            # For test, do nothing w.r.t. decoder sequences.

            # 3) Save encoder ids and the single-token initial decoder input
            self.encoder_ids.append(torch.tensor(enc_ids, dtype=torch.long))
            self.initial_decoder_inputs.append(torch.tensor([self.bos_id], dtype=torch.long))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]
    
    def __len__(self):
        # TODO
        # One sample per NL line
        return len(self.encoder_ids)

    def __getitem__(self, idx):
        """
        Returns a dict of UNPADDED tensors for easier collation:
            - 'encoder_ids'               : LongTensor [T_enc]
            - 'decoder_inputs'            : LongTensor [T_dec]       (train/dev only)
            - 'decoder_targets'           : LongTensor [T_dec]       (train/dev only)
            - 'initial_decoder_inputs'    : LongTensor [1]           (always present)
        """
        # TODO
        item = {
            "encoder_ids": self.encoder_ids[idx],
            "initial_decoder_inputs": self.initial_decoder_inputs[idx],
        }
        if self.split != "test":
            item["decoder_inputs"] = self.decoder_inputs[idx]
            item["decoder_targets"] = self.decoder_targets[idx]
        return item

def normal_collate_fn(batch):
    '''
    Collation function to perform dynamic padding for training and evaluation with the
    development or validation set.

    Inputs:
        * batch (List[Any]): batch is a list of length batch_size, where each index contains what
                             the dataset __getitem__ function returns.

    Returns: To be compatible with the provided training loop, you should be returning
        * encoder_ids: The input ids of shape BxT to be fed into the T5 encoder.
        * encoder_mask: Mask of shape BxT associated with padding tokens in the encoder input
        * decoder_inputs: Decoder input ids of shape BxT' to be fed into T5 decoder.
        * decoder_targets: The target tokens with which to train the decoder (the tokens following each decoder input)
        * initial_decoder_inputs: The very first input token to be decoder (only to be used in evaluation)
    Shapes:
        * encoder_ids           : LongTensor (B, T_enc)
        * encoder_mask          : LongTensor (B, T_enc) — 1 for real tokens, 0 for PAD
        * decoder_inputs        : LongTensor (B, T_dec)
        * decoder_targets       : LongTensor (B, T_dec) — PADDED WITH PAD_IDX=0 (important!)
        * initial_decoder_inputs: LongTensor (B, 1)      — the first token to feed the decoder
    '''
    # TODO
    # return [], [], [], [], []
    # Pull out the lists of variable-length 1D tensors
    enc_list = [b["encoder_ids"] for b in batch]
    dec_in_list = [b["decoder_inputs"] for b in batch]
    dec_tg_list = [b["decoder_targets"] for b in batch]
    init_dec_list = [b["initial_decoder_inputs"] for b in batch]

    # Pad to the max length in the batch; left-aligned; pad value = PAD_IDX (0)
    encoder_ids = pad_sequence(enc_list, batch_first=True, padding_value=PAD_IDX)         # (B, T_enc)
    decoder_inputs = pad_sequence(dec_in_list, batch_first=True, padding_value=PAD_IDX)   # (B, T_dec)
    decoder_targets = pad_sequence(dec_tg_list, batch_first=True, padding_value=PAD_IDX)  # (B, T_dec)
    initial_decoder_inputs = pad_sequence(init_dec_list, batch_first=True, padding_value=PAD_IDX)  # (B, 1)

    # Build encoder attention mask: 1 for real tokens, 0 for PAD
    encoder_mask = (encoder_ids != PAD_IDX).long()

    return encoder_ids, encoder_mask, decoder_inputs, decoder_targets, initial_decoder_inputs

def test_collate_fn(batch):
    '''
    Collation function to perform dynamic padding for inference on the test set.

    Inputs:
        * batch (List[Any]): batch is a list of length batch_size, where each index contains what
                             the dataset __getitem__ function returns.

    Recommended returns: 
        * encoder_ids: The input ids of shape BxT to be fed into the T5 encoder.
        * encoder_mask: Mask of shape BxT associated with padding tokens in the encoder input
        * initial_decoder_inputs: The very first input token to be decoder (only to be used in evaluation)
    '''
    # TODO
    # return [], [], []
    enc_list = [b["encoder_ids"] for b in batch]
    init_dec_list = [b["initial_decoder_inputs"] for b in batch]

    encoder_ids = pad_sequence(enc_list, batch_first=True, padding_value=PAD_IDX)
    encoder_mask = (encoder_ids != PAD_IDX).long()
    initial_decoder_inputs = pad_sequence(init_dec_list, batch_first=True, padding_value=PAD_IDX)

    return encoder_ids, encoder_mask, initial_decoder_inputs

def get_dataloader(batch_size, split):
    data_folder = 'data'
    dset = T5Dataset(data_folder, split)
    shuffle = split == "train"
    collate_fn = normal_collate_fn if split != "test" else test_collate_fn

    dataloader = DataLoader(dset, batch_size=batch_size, shuffle=shuffle, collate_fn=collate_fn)
    return dataloader

def load_t5_data(batch_size, test_batch_size):
    train_loader = get_dataloader(batch_size, "train")
    dev_loader = get_dataloader(test_batch_size, "dev")
    test_loader = get_dataloader(test_batch_size, "test")
    
    return train_loader, dev_loader, test_loader


def load_lines(path):
    with open(path, 'r') as f:
        lines = f.readlines()
        lines = [line.strip() for line in lines]
    return lines

def load_prompting_data(data_folder):
    """
    Utility for Part 3 (prompting). Just loads raw strings.
    Returns:
        train_x, train_y, dev_x, dev_y, test_x  -- lists of strings
    """
    # TODO
    train_x = load_lines(os.path.join(data_folder, "train.nl"))
    train_y = load_lines(os.path.join(data_folder, "train.sql"))
    dev_x = load_lines(os.path.join(data_folder, "dev.nl"))
    dev_y = load_lines(os.path.join(data_folder, "dev.sql"))
    test_x = load_lines(os.path.join(data_folder, "test.nl"))
    return train_x, train_y, dev_x, dev_y, test_x