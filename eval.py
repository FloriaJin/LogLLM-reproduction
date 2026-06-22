import argparse
import os
import re
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from model import LogLLM
from customDataset import CustomDataset, CustomCollator
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from utils import set_seed, get_device

ROOT_DIR = Path(__file__).parent


def parse_args():
    """Expose the previously hard-coded settings as CLI flags.

    The paper's Section 4 ("Using Our Code to Reproduce the Results") shipped
    with absolute paths like ``/mnt/public/gw/...`` baked into the source, so a
    fresh checkout could not run without editing the file. Argparse with
    repo-relative defaults makes reproduction work out of the box.
    """
    p = argparse.ArgumentParser(description="Evaluate LogLLM on a log dataset.")
    p.add_argument('--dataset_name', default='Liberty',
                   help="One of: HDFS_v1, BGL, Liberty, Thunderbird")
    p.add_argument('--data_path', default=None,
                   help="Path to test.csv (default: ./data/{dataset_name}/test.csv)")
    p.add_argument('--bert_path', default=os.environ.get('BERT_PATH', 'bert-base-uncased'),
                   help="Local path or HF id of the BERT encoder")
    p.add_argument('--llama_path', default=os.environ.get('LLAMA_PATH', 'meta-llama/Meta-Llama-3-8B'),
                   help="Local path or HF id of the Llama model")
    p.add_argument('--ft_path', default=None,
                   help="Fine-tuned adapter dir (default: ./ft_model_{dataset_name})")
    p.add_argument('--device', default='cuda:0', help="e.g. cuda:0 or cpu")
    p.add_argument('--batch_size', type=int, default=32)
    p.add_argument('--max_content_len', type=int, default=100)
    p.add_argument('--max_seq_len', type=int, default=128)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--no_quantize', action='store_true',
                   help="Disable 4-bit quantization (needed when not on CUDA)")
    args = p.parse_args()
    if args.data_path is None:
        args.data_path = str(ROOT_DIR / 'data' / args.dataset_name / 'test.csv')
    if args.ft_path is None:
        args.ft_path = str(ROOT_DIR / f'ft_model_{args.dataset_name}')
    return args


def parse_prediction(text: str):
    """Map a free-text Llama answer to a binary label robustly.

    The original code used ``re.search(r'normal|anomalous')`` and took the first
    match. That has two problems:
      1. 'normal' is a substring of 'ab*normal*', so an "abnormal" answer was
         silently classified as NORMAL.
      2. With ``normal|anomalous`` the left-most occurrence wins regardless of
         meaning.
    Here we (a) check the 'anomal' stem first (covers 'anomalous'/'anomaly')
    and (b) match 'normal' only as a whole word. Returns 1 (anomalous),
    0 (normal), or None (unparseable).
    """
    t = text.lower()
    if re.search(r'anomal', t):
        return 1
    if re.search(r'\bnormal\b', t):
        return 0
    return None


def evalModel(model, dataloader, device):
    model.eval()

    preds = []
    n_unparseable = 0

    with torch.no_grad():
        for bathc_i in tqdm(dataloader):
            inputs = bathc_i['inputs']
            seq_positions = bathc_i['seq_positions']

            inputs = inputs.to(device)

            outputs_ids = model(inputs, seq_positions)
            outputs = model.Llama_tokenizer.batch_decode(outputs_ids)

            for text in outputs:
                label = parse_prediction(text)
                if label is None:
                    print(f'error :{text}')
                    n_unparseable += 1
                    label = 0  # unparseable -> normal, matching original behaviour
                preds.append(label)

    preds = np.array(preds, dtype=int)
    gt = dataloader.dataset.get_label()

    precision = precision_score(gt, preds, average="binary", pos_label=1)
    recall = recall_score(gt, preds, average="binary", pos_label=1)
    f = f1_score(gt, preds, average="binary", pos_label=1)
    acc = accuracy_score(gt, preds)

    num_anomalous = (gt == 1).sum()
    num_normal = (gt == 0).sum()

    print(f'Number of anomalous seqs: {num_anomalous}; number of normal seqs: {num_normal}')

    pred_num_anomalous = (preds == 1).sum()
    pred_num_normal = (preds == 0).sum()

    print(f'Number of detected anomalous seqs: {pred_num_anomalous}; number of detected normal seqs: {pred_num_normal}')
    print(f'Number of unparseable model answers: {n_unparseable}')
    print(f'precision: {precision}, recall: {recall}, f1: {f}, acc: {acc}')


if __name__ == '__main__':
    args = parse_args()
    set_seed(args.seed)
    device = get_device(args.device)

    print(
        f'dataset_name: {args.dataset_name}\n'
        f'data_path: {args.data_path}\n'
        f'batch_size: {args.batch_size}\n'
        f'max_content_len: {args.max_content_len}\n'
        f'max_seq_len: {args.max_seq_len}\n'
        f'seed: {args.seed}\n'
        f'device: {device}')

    dataset = CustomDataset(args.data_path)
    model = LogLLM(args.bert_path, args.llama_path, ft_path=args.ft_path, is_train_mode=False,
                   device=device, max_content_len=args.max_content_len, max_seq_len=args.max_seq_len,
                   quantize=not args.no_quantize)

    tokenizer = model.Bert_tokenizer
    collator = CustomCollator(tokenizer, max_seq_len=args.max_seq_len, max_content_len=args.max_content_len)
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        collate_fn=collator,
        num_workers=4,
        shuffle=False,
        drop_last=False
    )

    evalModel(model, dataloader, device)
