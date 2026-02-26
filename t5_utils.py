import os

import torch

import transformers
from transformers import T5ForConditionalGeneration, T5Config
from transformers.pytorch_utils import ALL_LAYERNORM_LAYERS
import wandb

# Device helper (used by train_t5.py too)
DEVICE = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
# Token-ID conventions for T5
PAD_IDX = 0
EOS_IDX = 1
# Print what we're using
print(f"Using device: {DEVICE}")
if DEVICE.type == "cuda":
    print(f"CUDA device: {torch.cuda.get_device_name(0)}")
    print(f"CUDA device index: {torch.cuda.current_device()}")

# Weights & Biases (optional)
def setup_wandb(args):
    # Implement this if you wish to use wandb in your experiments
    """
    Initialize Weights & Biases logging (only if user passes --use_wandb).
    We keep this minimal so it's safe to call even if you don't use W&B.
    """
    project = "cse5525-a3-text2sql"
    wandb.init(project=project, name=args.experiment_name, config=vars(args))

# Model initialization
def initialize_model(args):
    '''
    Helper function to initialize the model. You should be either finetuning
    the pretrained model associated with the 'google-t5/t5-small' checkpoint
    or training a T5 model initialized with the 'google-t5/t5-small' config
    from scratch.

    Create a T5 seq2seq model according to the training mode:
      • Fine-tuning (args.finetune == True): load pretrained weights from 'google-t5/t5-small'.
      • From scratch (args.finetune == False): random init with the SAME architecture
        as t5-small by loading its config, then constructing a new model with that config.
    Finally, move model to DEVICE and return it.

    This matches how train_t5.py expects to call us before training.
    '''
    model_name = "google-t5/t5-small"

    if args.finetune:
        # --- Fine-tune: start from pretrained weights
        model = T5ForConditionalGeneration.from_pretrained(model_name)
    else:
        # --- From scratch: same architecture, random weights
        cfg = T5Config.from_pretrained(model_name)
        model = T5ForConditionalGeneration(cfg)

    model.config.pad_token_id = 0       # PAD = 0
    model.config.eos_token_id = 1       # EOS = 1
    model.config.decoder_start_token_id = 0  # T5 starts decoding from PAD(=0)

    # Move to GPU/CPU as available
    model = model.to(DEVICE)
    return model

# Checkpoint helpers
def mkdir(dirpath):
    if not os.path.exists(dirpath):
        try:
            os.makedirs(dirpath)
        except FileExistsError:
            pass

def _checkpoint_paths(base_dir):
    """
    Helper to standardize filenames. train_t5.py calls save_model(...) every epoch
    and then later load_model_from_checkpoint(args, best=True) to evaluate the best model.  【Contract】
    """
    best_path = os.path.join(base_dir, "best.pt")
    latest_path = os.path.join(base_dir, "latest.pt")
    return best_path, latest_path

def save_model(checkpoint_dir, model, best):
    # Save model checkpoint to be able to load the model later
    """
    - We only save state_dict (small & fast).
    - Two slots: latest.pt (every epoch), best.pt (when F1 improves).
    train_t5.py calls this twice per epoch (latest + maybe best). Where used: contentReference[oaicite:3]{index=3}
    """
    mkdir(checkpoint_dir)
    best_path, latest_path = _checkpoint_paths(checkpoint_dir)

    # State dict is enough; the architecture is recreated on load via initialize_model(args).
    payload = model.state_dict()
    torch.save(payload, best_path if best else latest_path)

def load_model_from_checkpoint(args, best):
    # Load model from a checkpoint
    """
    Recreate the model with the SAME init mode (finetune vs scratch) and load weights.
    train_t5.py computes `checkpoint_dir = checkpoints/{ft|scr}_experiments/{experiment_name}`
    and then calls us with best=True to evaluate the best checkpoint.  【Where used】:contentReference[oaicite:4]{index=4} :contentReference[oaicite:5]{index=5}
    """
    model_type = 'ft' if args.finetune else 'scr'
    checkpoint_dir = os.path.join('checkpoints', f'{model_type}_experiments', args.experiment_name)
    best_path, latest_path = _checkpoint_paths(checkpoint_dir)
    ckpt_path = best_path if best else latest_path

    # Rebuild architecture in the same mode as training
    model = initialize_model(args)

    # Load weights (strict=True so we catch any mismatch)
    state = torch.load(ckpt_path, map_location=DEVICE)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model

# Optimizer / Scheduler (already mostly complete in starter)
def initialize_optimizer_and_scheduler(args, model, epoch_length):
    optimizer = initialize_optimizer(args, model)
    scheduler = initialize_scheduler(args, optimizer, epoch_length)
    return optimizer, scheduler

def initialize_optimizer(args, model):
    """
    Standard AdamW with weight decay applied to all params EXCEPT biases and LayerNorms.
    """
    decay_parameters = get_parameter_names(model, ALL_LAYERNORM_LAYERS)
    decay_parameters = [name for name in decay_parameters if "bias" not in name]
    optimizer_grouped_parameters = [
        {
            "params": [
                p for n, p in model.named_parameters() if (n in decay_parameters and p.requires_grad)
            ],
            "weight_decay": args.weight_decay,
        },
        {
            "params": [
                p for n, p in model.named_parameters() if (n not in decay_parameters and p.requires_grad)
            ],
            "weight_decay": 0.0,
        },
    ]

    if args.optimizer_type == "AdamW":
        optimizer = torch.optim.AdamW(
            optimizer_grouped_parameters, lr=args.learning_rate, eps=1e-8, betas=(0.9, 0.999)
        )
    else:
        pass

    return optimizer
        
def initialize_scheduler(args, optimizer, epoch_length):
    num_training_steps = epoch_length * args.max_n_epochs
    num_warmup_steps = epoch_length * args.num_warmup_epochs

    if args.scheduler_type == "none":
        return None
    elif args.scheduler_type == "cosine":
        return transformers.get_cosine_schedule_with_warmup(optimizer, num_warmup_steps, num_training_steps)
    elif args.scheduler_type == "linear":
        return transformers.get_linear_schedule_with_warmup(optimizer, num_warmup_steps, num_training_steps)
    else:
        raise NotImplementedError

def get_parameter_names(model, forbidden_layer_types):
    """
    Utility copied from HF Trainer style: gather all param names, excluding those
    belonging to 'forbidden' module classes (e.g., LayerNorm) so we can separate
    weight decay and no-decay parameter groups.
    """
    result = []
    for name, child in model.named_children():
        result += [
            f"{name}.{n}"
            for n in get_parameter_names(child, forbidden_layer_types)
            if not isinstance(child, tuple(forbidden_layer_types))
        ]
    # Add model specific parameters (defined with nn.Parameter) since they are not in any child.
    result += list(model._parameters.keys())
    return result

