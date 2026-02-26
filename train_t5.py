import os
import argparse
from tqdm import tqdm

import torch
import torch.nn as nn
import numpy as np
import wandb

from t5_utils import initialize_model, initialize_optimizer_and_scheduler, save_model, load_model_from_checkpoint, setup_wandb
from transformers import GenerationConfig, T5TokenizerFast
from load_data import load_t5_data
from utils import compute_metrics, save_queries_and_records, set_random_seeds

# Global constants
DEVICE = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
# Print what we're using
print(f"Using device: {DEVICE}")
if DEVICE.type == "cuda":
    print(f"CUDA device: {torch.cuda.get_device_name(0)}")
    print(f"CUDA device index: {torch.cuda.current_device()}")
PAD_IDX = 0
EOS_IDX = 1
TOKNIZER_NAME = "google-t5/t5-small"  # tokenizer name for decoding generated ids

def get_args():
    '''
    Arguments for training. You may choose to change or extend these as you see fit.
    '''
    parser = argparse.ArgumentParser(description='T5 training loop')

    # Model hyperparameters
    parser.add_argument('--finetune', action='store_true', help="Whether to finetune T5 or not")
    
    # Training hyperparameters
    parser.add_argument('--optimizer_type', type=str, default="AdamW", choices=["AdamW"],
                        help="What optimizer to use")
    parser.add_argument('--learning_rate', type=float, default=1e-1)
    parser.add_argument('--weight_decay', type=float, default=0)

    parser.add_argument('--scheduler_type', type=str, default="cosine", choices=["none", "cosine", "linear"],
                        help="Whether to use a LR scheduler and what type to use if so")
    parser.add_argument('--num_warmup_epochs', type=int, default=0,
                        help="How many epochs to warm up the learning rate for if using a scheduler")
    parser.add_argument('--max_n_epochs', type=int, default=0,
                        help="How many epochs to train the model for")
    parser.add_argument('--patience_epochs', type=int, default=0,
                        help="If validation performance stops improving, how many epochs should we wait before stopping?")

    parser.add_argument('--use_wandb', action='store_true',
                        help="If set, we will use wandb to keep track of experiments")
    parser.add_argument('--experiment_name', type=str, default='experiment',
                        help="How should we name this experiment?")

    # Data hyperparameters
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--test_batch_size', type=int, default=16)

    # (Optional) decoding knobs for eval/test
    # parser.add_argument('--gen_max_new_tokens', type=int, default=128,
    parser.add_argument('--gen_max_new_tokens', type=int, default=512, help='Max new tokens to generate for SQL')
    parser.add_argument('--gen_num_beams', type=int, default=1, help='Beam size for beam search decoding (>=1). Use 1 for greedy.')

    args = parser.parse_args()
    return args

def train(args, model, train_loader, dev_loader, optimizer, scheduler):
    """
    High-level training loop across epochs:
      1) Train for one epoch (teacher forcing CE loss).
      2) Evaluate: (a) average CE loss on dev and (b) generate SQL & compute Record F1/EM/SQL EM/error rate.
      3) Save 'latest.pt' every epoch; save 'best.pt' when Record F1 improves.
      4) Early stop if no improvement for `patience_epochs`.
    """
    best_f1 = -1
    epochs_since_improvement = 0

    # NOTE: this was used before definition in the starter; we define it up front
    experiment_name = args.experiment_name

    model_type = 'ft' if args.finetune else 'scr'
    checkpoint_dir = os.path.join('checkpoints', f'{model_type}_experiments', args.experiment_name)

    # Ground-truth paths for dev evaluation
    gt_sql_path = os.path.join(f'data/dev.sql')
    gt_record_path = os.path.join(f'records/ground_truth_dev.pkl')

    # Where we save dev predictions each epoch (will be overwritten each time)
    model_sql_path = os.path.join(f'results/t5_{model_type}_{experiment_name}_dev.sql')
    model_record_path = os.path.join(f'records/t5_{model_type}_{experiment_name}_dev.pkl')

    for epoch in range(args.max_n_epochs):
        tr_loss = train_epoch(args, model, train_loader, optimizer, scheduler)
        print(f"Epoch {epoch}: Average train loss was {tr_loss}")

        eval_loss, record_f1, record_em, sql_em, error_rate = eval_epoch(args, model, dev_loader,
                                                                         gt_sql_path, model_sql_path,
                                                                         gt_record_path, model_record_path)
        print(f"Epoch {epoch}: Dev loss: {eval_loss}, Record F1: {record_f1}, Record EM: {record_em}, SQL EM: {sql_em}")
        print(f"Epoch {epoch}: {error_rate*100:.2f}% of the generated outputs led to SQL errors")

        if args.use_wandb:
            result_dict = {
                'train/loss' : tr_loss,
                'dev/loss' : eval_loss,
                'dev/record_f1' : record_f1,
                'dev/record_em' : record_em,
                'dev/sql_em' : sql_em,
                'dev/error_rate' : error_rate,
            }
            wandb.log(result_dict, step=epoch)

        # Track best F1
        if record_f1 > best_f1:
            best_f1 = record_f1
            epochs_since_improvement = 0
        else:
            epochs_since_improvement += 1

        # Save checkpoints: always save "latest"; save "best" when improved
        save_model(checkpoint_dir, model, best=False)
        if epochs_since_improvement == 0:
            save_model(checkpoint_dir, model, best=True)

        # Early stop if no improvement long enough
        if epochs_since_improvement >= args.patience_epochs:
            break

def train_epoch(args, model, train_loader, optimizer, scheduler):
    """
    One full pass over the training set with teacher forcing:
      - Forward pass with (encoder_input, encoder_mask, decoder_input)
      - Compute CE loss vs. decoder_targets masking PAD tokens
      - Backprop + optimizer step (+ optional scheduler step)
    Return the *token-averaged* loss for interpretability across different batch lengths.
    """
    model.train()
    total_loss = 0
    total_tokens = 0
    criterion = nn.CrossEntropyLoss()

    for encoder_input, encoder_mask, decoder_input, decoder_targets, _ in tqdm(train_loader):
        optimizer.zero_grad()
        
        # Move to device
        encoder_input = encoder_input.to(DEVICE)
        encoder_mask = encoder_mask.to(DEVICE)
        decoder_input = decoder_input.to(DEVICE)
        decoder_targets = decoder_targets.to(DEVICE)

        # T5 returns logits over vocab for each decoder time step
        logits = model(
            input_ids=encoder_input,
            attention_mask=encoder_mask,
            decoder_input_ids=decoder_input,
        )['logits']

        # Compute CE only on non-pad positions
        non_pad = decoder_targets != PAD_IDX
        loss = criterion(logits[non_pad], decoder_targets[non_pad])
        loss.backward()
        optimizer.step()
        if scheduler is not None: 
            scheduler.step()

        # Track token-normalized loss
        with torch.no_grad():
            num_tokens = torch.sum(non_pad).item()
            total_loss += loss.item() * num_tokens
            total_tokens += num_tokens

    return total_loss / total_tokens
        
@torch.no_grad()
def eval_epoch(args, model, dev_loader, gt_sql_pth, model_sql_path, gt_record_path, model_record_path):
    '''
    You must implement the evaluation loop to be using during training. We recommend keeping track
    of the model loss on the SQL queries, the metrics compute_metrics returns (save_queries_and_records should be helpful)
    and the model's syntax error rate. 

    To compute non-loss metrics, you will need to perform generation with the model. Greedy decoding or beam search
    should both provide good results. If you find that this component of evaluation takes too long with your compute,
    we found the cross-entropy loss (in the evaluation set) to be well (albeit imperfectly) correlated with F1 performance.

    Evaluation loop used during training. We report:
      (1) average CE loss on dev,
      (2) Record F1 / Record EM / SQL EM / SQL error rate.

    Steps:
      • Pass through dev once to compute CE loss with teacher forcing (like train but no grad).
      • Also generate SQL for each dev example using beam search or greedy decoding.
      • Save generated SQL + their DB records.
      • Compute metrics by comparing against ground-truth SQL/records.
    '''
    # TODO
    model.eval()
    criterion = nn.CrossEntropyLoss()

    # Tokenizer is only needed for decoding generated token ids into SQL strings
    tokenizer = T5TokenizerFast.from_pretrained(TOKNIZER_NAME)

    total_loss = 0.0
    total_tokens = 0
    all_pred_sql = []

    # Configure decoding parameters (simple, fast defaults)
    gen_cfg = GenerationConfig(
        max_new_tokens=args.gen_max_new_tokens,
        num_beams=args.gen_num_beams,
        early_stopping=True,
        eos_token_id=1,   # EOS
        pad_token_id=0    # PAD
    )

    for batch in tqdm(dev_loader):
        # Unpack what load_data.normal_collate_fn returns:
        #   encoder_ids, encoder_mask, decoder_inputs, decoder_targets, initial_decoder_inputs
        encoder_input, encoder_mask, decoder_input, decoder_targets, initial_decoder_inputs = batch

        # Move to device
        encoder_input = encoder_input.to(DEVICE)
        encoder_mask = encoder_mask.to(DEVICE)
        decoder_input = decoder_input.to(DEVICE)
        decoder_targets = decoder_targets.to(DEVICE)
        initial_decoder_inputs = initial_decoder_inputs.to(DEVICE)

        # --------------------------
        # (A) CE loss under teacher forcing
        # --------------------------
        logits = model(
            input_ids=encoder_input,
            attention_mask=encoder_mask,
            decoder_input_ids=decoder_input,
        )['logits']  # (B, T_dec, V)

        non_pad = decoder_targets != PAD_IDX
        loss = criterion(logits[non_pad], decoder_targets[non_pad])

        num_tokens = torch.sum(non_pad).item()
        total_loss += loss.item() * num_tokens
        total_tokens += num_tokens

        # --------------------------
        # (B) Sequence generation
        # --------------------------
        # We explicitly pass the first decoder token (<extra_id_0>) via decoder_input_ids
        # so generation starts consistently with our training setup.
        generated_ids = model.generate(
            input_ids=encoder_input,
            attention_mask=encoder_mask,
            decoder_input_ids=initial_decoder_inputs,   # shape (B, 1)
            generation_config=gen_cfg
        )
        # Decode each sequence to a Python string SQL
        batch_sql = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
        batch_sql = [s.strip() for s in batch_sql]
        all_pred_sql.extend(batch_sql)

    # Average token-normalized loss
    avg_loss = total_loss / max(total_tokens, 1)

    # Save predicted SQL and corresponding records (DB execution happens inside helper)
    # The helper will:
    #   - write SQL lines to model_sql_path
    #   - execute each SQL on the provided DB and pickle the resulting records to model_record_path
    save_queries_and_records(all_pred_sql, model_sql_path, model_record_path)

    # Compute metrics against ground-truth SQL / ground-truth records
    # gt_arg = gt_record_path if os.path.exists(gt_record_path) else None
    
    sql_em, record_em, record_f1, error_msgs = compute_metrics(
        gt_sql_pth, model_sql_path, gt_record_path, model_record_path
    )

    # Compute error rate locally from error messages list
    error_rate = (sum(1 for m in error_msgs if isinstance(m, str) and m.strip()) /
                max(1, len(error_msgs)))

    return avg_loss, record_f1, record_em, sql_em, error_rate
        
@torch.no_grad()
def test_inference(args, model, test_loader, model_sql_path, model_record_path):
    '''
    You must implement inference to compute your model's generated SQL queries and its associated 
    database records. Implementation should be very similar to eval_epoch.

    Inference on the test set (no ground-truth):
    1. Generate SQL for each test example.
    2. Save SQL lines to `model_sql_path`.
    3. Execute each SQL on the DB and save records to `model_record_path`.
    This mirrors the generation path in eval_epoch without computing loss or metrics.
    '''
    model.eval()
    tokenizer = T5TokenizerFast.from_pretrained(TOKNIZER_NAME)

    gen_cfg = GenerationConfig(
        max_new_tokens=args.gen_max_new_tokens,
        num_beams=args.gen_num_beams,
        early_stopping=True,
        eos_token_id=1,   # EOS
        pad_token_id=0    # PAD
    )

    all_pred_sql = []

    for batch in tqdm(test_loader):
        # Unpack what load_data.test_collate_fn returns:
        #   encoder_ids, encoder_mask, initial_decoder_inputs
        encoder_input, encoder_mask, initial_decoder_inputs = batch

        encoder_input = encoder_input.to(DEVICE)
        encoder_mask = encoder_mask.to(DEVICE)
        initial_decoder_inputs = initial_decoder_inputs.to(DEVICE)

        generated_ids = model.generate(
            input_ids=encoder_input,
            attention_mask=encoder_mask,
            decoder_input_ids=initial_decoder_inputs,   # (B, 1) starting token (<extra_id_0>)
            generation_config=gen_cfg
        )
        batch_sql = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
        batch_sql = [s.strip() for s in batch_sql]
        all_pred_sql.extend(batch_sql)

    # Persist queries and their executed records
    save_queries_and_records(all_pred_sql, model_sql_path, model_record_path)

def main():
    # Get key arguments
    args = get_args()
    set_random_seeds(42)
    if args.use_wandb:
        # Recommended: Using wandb (or tensorboard) for result logging can make experimentation easier
        setup_wandb(args)

    # Load the data and the model
    train_loader, dev_loader, test_loader = load_t5_data(args.batch_size, args.test_batch_size)
    model = initialize_model(args)
    optimizer, scheduler = initialize_optimizer_and_scheduler(args, model, len(train_loader))

    # Train 
    train(args, model, train_loader, dev_loader, optimizer, scheduler)

    # Evaluate
    model = load_model_from_checkpoint(args, best=True)
    model.eval()
    
    # Dev set
    experiment_name = args.experiment_name
    model_type = 'ft' if args.finetune else 'scr'
    gt_sql_path = os.path.join(f'data/dev.sql')
    gt_record_path = os.path.join(f'records/ground_truth_dev.pkl')
    model_sql_path = os.path.join(f'results/t5_{model_type}_{experiment_name}_dev.sql')
    model_record_path = os.path.join(f'records/t5_{model_type}_{experiment_name}_dev.pkl')
    dev_loss, dev_record_f1, dev_record_em, dev_sql_em, dev_error_rate = eval_epoch(args, model, dev_loader,
                                                                                    gt_sql_path, model_sql_path,
                                                                                    gt_record_path, model_record_path)
    print(f"Dev set results: Loss: {dev_loss}, Record F1: {dev_record_f1}, Record EM: {dev_record_em}, SQL EM: {dev_sql_em}")
    print(f"Dev set results: {dev_error_rate*100:.2f}% of the generated outputs led to SQL errors")

    # Test set
    model_sql_path = os.path.join(f'results/t5_{model_type}_{experiment_name}_test.sql')
    model_record_path = os.path.join(f'records/t5_{model_type}_{experiment_name}_test.pkl')
    test_inference(args, model, test_loader, model_sql_path, model_record_path)

if __name__ == "__main__":
    main()
