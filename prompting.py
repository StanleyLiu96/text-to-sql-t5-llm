import os, argparse, random
from tqdm import tqdm

import torch
from transformers import GemmaTokenizerFast, GemmaForCausalLM
from transformers import GemmaTokenizer, AutoModelForCausalLM
from transformers import BitsAndBytesConfig

from utils import set_random_seeds, compute_metrics, save_queries_and_records, compute_records
from prompting_utils import read_schema, extract_sql_query, save_logs
from load_data import load_prompting_data

DEVICE = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu') # you can add mps
# Print what we're using
print(f"Using device: {DEVICE}")
if DEVICE.type == "cuda":
    print(f"CUDA device: {torch.cuda.get_device_name(0)}")
    print(f"CUDA device index: {torch.cuda.current_device()}")

MAX_NEW_TOKENS = 512
FEWSHOT = []   # list of (question, sql) tuples; we will use the FIRST k deterministically


def get_args():
    '''
    Arguments for prompting. You may choose to change or extend these as you see fit.
    '''
    parser = argparse.ArgumentParser(
        description='Text-to-SQL experiments with prompting.')

    parser.add_argument('-s', '--shot', type=int, default=3,
                        help='Number of examples for k-shot learning (0 for zero-shot)')
    parser.add_argument('-p', '--ptype', type=int, default=0,
                        help='Prompt type')
    parser.add_argument('-m', '--model', type=str, default='codegemma',
                        help='Model to use for prompting: gemma (gemma-1.1-2b-it) or codegemma (codegemma-7b-it)')
    parser.add_argument('-q', '--quantization', action='store_true',
                        help='Use a quantized version of the model (e.g. 4bits)')

    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed to help reproducibility')
    parser.add_argument('--experiment_name', type=str, default='experiment',
                        help="How should we name this experiment?")
    args = parser.parse_args()
    return args


def create_prompt(sentence, k, ptype, schema=None):
    '''
    Function for creating a prompt for zero or few-shot prompting.

    Add/modify the arguments as needed.

    Inputs:
        * sentence (str): A text string
        * k (int): Number of examples in k-shot prompting

    ptype controls schema usage:
        0: minimal, no schema (baseline ablation)
        1: include schema (recommended)
        2: include schema + a couple of plain tips (optional ablation)
        if k > 0, prepend the FIRST k (Q, SQL) examples from FEWSHOT (deterministic)
        end with "SQL:" so the model outputs ONLY the SQL
    '''
    # TODO
    lines = []

    # --- header/instruction ---
    if ptype == 0: # no schema
        lines.append("You are an assistant that writes SQLite SQL queries.")
        lines.append("Output ONLY the SQL query; do not add explanations.")
    elif ptype == 1: # schema
        lines.append("You are an assistant that writes SQLite SQL queries.")
        lines.append("Output ONLY the SQL query; do not add explanations.")
        lines.append("Use the following schema.")
    elif ptype == 2: # schema + plain tips
        lines.append("You are an assistant that writes SQLite SQL queries.")
        lines.append("Output ONLY the SQL query; do not add explanations.")
        lines.append("Use the following guidelines and schema.")
        lines.append("GUIDELINES:")
        lines.append("1. Use standard SQL clauses: SELECT, FROM, WHERE.")
        lines.append("2. Use table aliases consistently (e.g., flight f).")
        lines.append("3. Include all necessary JOIN conditions with explicit ON.")
        lines.append("4. Put string literals in single quotes (e.g., 'DENVER').")
        lines.append("5. Use sensible formats for time/date if needed (HHMM / YYYY-MM-DD).")
    else:
        # fallback like ptype 0
        lines.append("Translate the following instruction into a SQLite SQL query.")
        lines.append("Output ONLY the SQL query; do not add explanations.")

    lines.append("")  # blank line

    # --- schema (ptype 1 and 2) ---
    if ptype in (1, 2) and schema:
        lines.append("SCHEMA:")
        lines.append(schema.replace("\n", "").strip())
        lines.append("")

    # --- few-shot examples using real (train_x, train_y) pairs ---
    if k > 0 and FEWSHOT:
        lines.append(f"{k} EXAMPLES:")
        for i, (q_i, sql_i) in enumerate(FEWSHOT[:k], start=1):
            lines.append(f"Q {i}: {q_i}")
            lines.append(f"SQL {i}: {sql_i}")
            lines.append("")

    # --- target question ---
    lines.append("Write ONLY the SQL query for the question below.")
    lines.append("Do not write explanations, notes, or placeholders.")
    lines.append(f"Question: {sentence}")
    lines.append("SQL:")

    return "\n".join(lines)


def exp_kshot(tokenizer, model, inputs, k, ptype):
    '''
    k-shot prompting experiments using the provided model and tokenizer. 
    This function generates SQL queries from text prompts and evaluates their accuracy.

    Add/modify the arguments and code as needed.

    Inputs:
        * tokenizer
        * model
        * inputs (List[str]): A list of text strings
        * k (int): Number of examples in k-shot prompting
    '''
    raw_outputs = []
    extracted_queries = []
    schema = read_schema('data/flight_database.schema') if ptype in (1, 2) else None

    for i, sentence in tqdm(enumerate(inputs)):
        prompt = create_prompt(sentence, k, ptype, schema=schema) # Looking at the prompt may also help
        # print("!!!\nprompt in exp_kshot: ", prompt)
        forced_prefix = "SELECT"
        full_prompt = prompt + forced_prefix
        # print("!!!full_prompt: ", prompt)
        input_ids = tokenizer(full_prompt, return_tensors="pt").to(DEVICE)
        outputs = model.generate(
            **input_ids,
            max_new_tokens=MAX_NEW_TOKENS,
            min_new_tokens=5,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
            # --- Sampling (NOT used for grading; leave commented to remember the option) ---
            # do_sample=True,
            # temperature=0.7,   # >1 = more random, <1 = more conservative
            # top_p=0.95,        # nucleus sampling: keep smallest token set with prob mass ≥ 0.95

            # --- Beam search (deterministic; often better than greedy; slower) ---
            # num_beams=4,
            # early_stopping=True,
        )

        # 1) slice OFF the prompt tokens
        prompt_len = input_ids["input_ids"].size(1)
        new_tokens = outputs[0, prompt_len:]

        # response = tokenizer.decode(outputs[0]) # How does the response look like? You may need to parse it
        # response = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        response = tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
        # print("!!!response:\n", response)
        raw_outputs.append(response)

        # Extract the SQL query
        extracted_query = extract_sql_query(response)
        # print("\n!!!!!!!!!!!!!!!!!!:", extracted_query, sep="")
        extracted_queries.append(extracted_query)
    return raw_outputs, extracted_queries


def eval_outputs(eval_x, eval_y, gt_sql_pth, model_sql_path, gt_record_path, model_record_path):
    '''
    Evaluate the outputs of the model by computing the metrics.

    Add/modify the arguments and code as needed.

    Contract from template:
      eval_x : the NL inputs (not used here for scoring, but kept for API compatibility)
      eval_y : the MODEL-PREDICTED SQL strings (this is what we evaluate)
      gt_sql_pth : path to gold/dev SQL file (data/dev.sql)
      model_sql_path : where to save predicted SQL (.sql)
      gt_record_path : path to gold/dev records pickle (records/ground_truth_dev.pkl)
      model_record_path : where to save predicted records pickle (.pkl)

    Steps:
      1) Save predicted SQL (eval_y) to model_sql_path and compute their DB records
         → this also writes model_record_path
      2) Compute metrics vs gold SQL/records
      3) Compute a simple SQL error rate from error messages
    '''
    # TODO
    # Step 1: save predicted SQL queries to disk and compute their DB records.
    # This writes both files: model_sql_path (.sql) and model_record_path (.pkl).
    save_queries_and_records(eval_y, model_sql_path, model_record_path)

    # Step 2: compute metrics against ground-truth SQL/records.
    # utils.compute_metrics returns (sql_em, record_em, record_f1, error_msgs).
    sql_em, record_em, record_f1, model_error_msgs = compute_metrics(
        gt_sql_pth, model_sql_path, gt_record_path, model_record_path)

    # Step 3: compute a simple error rate = fraction of non-empty error messages.
    error_count = sum(1 for msg in model_error_msgs if isinstance(msg , str) and msg .strip())
    total = len(model_error_msgs) if isinstance(model_error_msgs, list) else 0
    error_rate = (error_count / total) if total > 0 else 0.0

    # Return exactly what the caller expects.
    return sql_em, record_em, record_f1, model_error_msgs, error_rate


def initialize_model_and_tokenizer(model_name, to_quantize=False):
    '''
    Args:
        * model_name (str): Model name ("gemma" or "codegemma").
        * to_quantize (bool): Use a quantized version of the model (e.g. 4bits)
    
    To access to the model on HuggingFace, you need to log in and review the 
    conditions and access the model's content.
    '''
    if model_name == "gemma":
        model_id = "google/gemma-1.1-2b-it"
        tokenizer = GemmaTokenizerFast.from_pretrained(model_id)
        # Native weights exported in bfloat16 precision, but you can use a different precision if needed
        model = GemmaForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16, 
        ).to(DEVICE)
    elif model_name == "codegemma":
        model_id = "google/codegemma-7b-it"
        tokenizer = GemmaTokenizer.from_pretrained(model_id)
        if to_quantize:
            nf4_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4", # 4-bit quantization
            )
            model = AutoModelForCausalLM.from_pretrained(model_id,
                                                        torch_dtype=torch.bfloat16,
                                                        config=nf4_config).to(DEVICE)
        else:
            model = AutoModelForCausalLM.from_pretrained(model_id,
                                                        torch_dtype=torch.bfloat16).to(DEVICE)
    return tokenizer, model


def main():
    '''
    Note: this code serves as a basic template for the prompting task. You can but 
    are not required to use this pipeline.
    You can design your own pipeline, and you can also modify the code below.
    '''
    args = get_args()
    shot = args.shot
    ptype = args.ptype
    model_name = args.model
    to_quantize = args.quantization
    experiment_name = args.experiment_name

    set_random_seeds(args.seed)

    data_folder = 'data'
    train_x, train_y, dev_x, dev_y, test_x = load_prompting_data(data_folder)

    global FEWSHOT
    FEWSHOT = list(zip(train_x, train_y))

    # Model and tokenizer
    tokenizer, model = initialize_model_and_tokenizer(model_name, to_quantize)

    for eval_split in ["dev"]:
        eval_x, eval_y = (dev_x, dev_y) if eval_split == "dev" else (test_x, None)

        raw_outputs, extracted_queries = exp_kshot(tokenizer, model, eval_x, shot, ptype)

        # You can add any post-processing if needed
        # You can compute the records with `compute_records``

        # gt_query_records = f"records/{eval_split}_gt_records.pkl"
        gt_sql_path = os.path.join(f'data/{eval_split}.sql')
        gt_record_path = 'records/ground_truth_dev.pkl'
        model_sql_path = os.path.join(f'results/gemma_{experiment_name}_dev.sql')
        model_record_path = os.path.join(f'records/gemma_{experiment_name}_dev.pkl')

        sql_em, record_em, record_f1, model_error_msgs, error_rate = eval_outputs(
            eval_x, extracted_queries,
            gt_sql_pth=gt_sql_path,
            model_sql_path=model_sql_path,
            gt_record_path=gt_record_path,
            model_record_path=model_record_path
        )
        print(f"{eval_split} set results: ")
        print(f"Record F1: {record_f1}, Record EM: {record_em}, SQL EM: {sql_em}")
        print(f"{eval_split} set results: {error_rate*100:.2f}% of the generated outputs led to SQL errors")

        # Save results
        # You can for instance use the `save_queries_and_records` function

        # Save logs, if needed
        # log_path = "" # to specify
        # save_logs(log_path, sql_em, record_em, record_f1, model_error_msgs)


if __name__ == "__main__":
    main()