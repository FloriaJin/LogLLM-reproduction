import argparse
import os
from pathlib import Path
import numpy as np
import torch
from tqdm import tqdm
from torch import nn
from model import LogLLM
from torch.utils.data import DataLoader
from customDataset import CustomDataset, CustomCollator, BalancedSampler
from torch import optim
from utils import set_seed, get_device

ROOT_DIR = Path(__file__).parent


def parse_args():
    """CLI flags for what used to be hard-coded module globals.

    Two motivations grounded in the paper:
      * Reproducibility: Section 4 is "Using Our Code to Reproduce the Results",
        but paths were absolute (``/mnt/public/gw/...``) and no seed was set.
      * Hyperparameter exposure: the paper's ablation shows the minority
        oversampling ratio beta (here ``min_less_portion``) matters
        ("when beta is between 10% and 80%, the variation in F1 is no more than
        0.07"). Exposing it as a flag makes that ablation one-line to run.
    """
    p = argparse.ArgumentParser(description="Train (fine-tune) LogLLM.")
    p.add_argument('--dataset_name', default='Liberty',
                   help="One of: HDFS_v1, BGL, Liberty, Thunderbird")
    p.add_argument('--data_path', default=None,
                   help="Path to train.csv (default: ./data/{dataset_name}/train.csv)")
    p.add_argument('--bert_path', default=os.environ.get('BERT_PATH', 'bert-base-uncased'))
    p.add_argument('--llama_path', default=os.environ.get('LLAMA_PATH', 'meta-llama/Meta-Llama-3-8B'))
    p.add_argument('--ft_path', default=None,
                   help="Where to save adapters (default: ./ft_model_{dataset_name})")
    p.add_argument('--device', default='cuda:0', help="e.g. cuda:0 or cpu")

    # training schedule (4 stages, as in the paper)
    p.add_argument('--n_epochs_1', type=int, default=1)
    p.add_argument('--n_epochs_2_1', type=int, default=1)
    p.add_argument('--n_epochs_2_2', type=int, default=1)
    p.add_argument('--n_epochs_3', type=int, default=2)
    p.add_argument('--batch_size', type=int, default=16)
    p.add_argument('--micro_batch_size', type=int, default=4)
    p.add_argument('--lr_1', type=float, default=5e-4)
    p.add_argument('--lr_2_1', type=float, default=5e-4)
    p.add_argument('--lr_2_2', type=float, default=5e-5)
    p.add_argument('--lr_3', type=float, default=5e-5)
    p.add_argument('--max_content_len', type=int, default=100)
    p.add_argument('--max_seq_len', type=int, default=128)
    p.add_argument('--min_less_portion', type=float, default=0.3,
                   help="beta: target minority-class ratio for BalancedSampler")
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--no_quantize', action='store_true',
                   help="Disable 4-bit quantization (needed when not on CUDA)")

    args = p.parse_args()
    if args.data_path is None:
        args.data_path = str(ROOT_DIR / 'data' / args.dataset_name / 'train.csv')
    if args.ft_path is None:
        args.ft_path = str(ROOT_DIR / f'ft_model_{args.dataset_name}')
    return args


def print_number_of_trainable_model_parameters(model):
    params = set()
    trainable_model_params = 0
    all_model_params = 0
    for _, param in model.named_parameters():
        all_model_params += param.numel()
        if param.requires_grad:
            params.add(param)
            trainable_model_params += param.numel()
    print(f"all params num: {all_model_params}, trainable param num: {trainable_model_params}")
    return params


def trainModel(model, dataloader, gradient_accumulation_steps, n_epochs, lr, device):
    criterion = nn.CrossEntropyLoss(reduction='mean')

    trainable_model_params = print_number_of_trainable_model_parameters(model)
    optimizer = torch.optim.AdamW(trainable_model_params, lr=lr)
    scheduler = optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.7)

    normal_tokens = model.Llama_tokenizer('The sequence is normal.')['input_ids']
    anomalous_tokens = model.Llama_tokenizer('The sequence is anomalous.')['input_ids']
    special_normal_tokens = set(normal_tokens) - set(anomalous_tokens)
    special_anomalous_tokens = set(anomalous_tokens) - set(normal_tokens)

    total_steps = n_epochs * len(dataloader)
    scheduler_step = max(int(total_steps / 10), 1)

    print(f'scheduler_step: {scheduler_step}')

    steps = 0
    for epoch in range(int(n_epochs)):
        total_acc, total_acc_count, total_count, train_loss = 0, 0, 0, 0

        pbar = tqdm(dataloader, desc='Epoch {}/{}'.format(epoch, n_epochs))
        for i_th, bathc_i in enumerate(pbar):
            steps += 1

            inputs = bathc_i['inputs']
            seq_positions = bathc_i['seq_positions']
            labels = bathc_i['labels']

            inputs = inputs.to(device)

            outputs, targets = model.train_helper(inputs, seq_positions, labels)

            loss = criterion(outputs, targets)
            loss = loss / gradient_accumulation_steps

            loss.backward()

            if ((i_th + 1) % gradient_accumulation_steps == 0) or ((i_th + 1) == len(dataloader)):
                # optimizer the net
                optimizer.step()  # 更新网络参数
                optimizer.zero_grad()  # reset grdient # 清空过往梯度

            acc_mask = torch.zeros_like(targets, device=device).bool()
            for token in special_normal_tokens.union(special_anomalous_tokens):
                acc_mask[targets == token] = True

            total_acc += (outputs.argmax(1)[acc_mask] == targets[acc_mask]).sum().item()
            total_acc_count += acc_mask.sum()

            train_loss += loss.item() * gradient_accumulation_steps * targets.size(0)

            total_count += targets.size(0)

            if steps % scheduler_step == 0:
                scheduler.step()
            pbar.set_postfix(lr=scheduler.get_last_lr()[0], loss=loss.item() * gradient_accumulation_steps)

            if steps % 10000 == 0:   # every 10000 steps, print loss and acc
                train_loss_epoch = train_loss / total_count
                train_acc_epoch = total_acc / total_acc_count
                print(f"[Epoch {epoch + 1:{len(str(n_epochs))}}/{n_epochs}] "
                      f"[loss: {train_loss_epoch:3f}]"
                      f"[acc: {train_acc_epoch:3f}]")

                total_acc, total_acc_count, total_count, train_loss = 0, 0, 0, 0

        if total_count > 0:
            train_loss_epoch = train_loss / total_count
            train_acc_epoch = total_acc / total_acc_count
            print(f"[Epoch {epoch + 1:{len(str(n_epochs))}}/{n_epochs}] "
                  f"[loss: {train_loss_epoch:3f}]"
                  f"[acc: {train_acc_epoch:3f}]")


if __name__ == '__main__':
    args = parse_args()
    set_seed(args.seed)
    device = get_device(args.device)
    gradient_accumulation_steps = args.batch_size // args.micro_batch_size

    print(f'n_epochs_1: {args.n_epochs_1}\n'
          f'n_epochs_2_1: {args.n_epochs_2_1}\n'
          f'n_epochs_2_2: {args.n_epochs_2_2}\n'
          f'n_epochs_3: {args.n_epochs_3}\n'
          f'dataset_name: {args.dataset_name}\n'
          f'data_path: {args.data_path}\n'
          f'batch_size: {args.batch_size}\n'
          f'micro_batch_size: {args.micro_batch_size}\n'
          f'lr_1: {args.lr_1}\n'
          f'lr_2_1: {args.lr_2_1}\n'
          f'lr_2_2: {args.lr_2_2}\n'
          f'lr_3: {args.lr_3}\n'
          f'max_content_len: {args.max_content_len}\n'
          f'max_seq_len: {args.max_seq_len}\n'
          f'min_less_portion: {args.min_less_portion}\n'
          f'seed: {args.seed}\n'
          f'device: {device}')

    dataset = CustomDataset(args.data_path, drop_duplicates=False)

    model = LogLLM(args.bert_path, args.llama_path, device=device,
                   max_content_len=args.max_content_len, max_seq_len=args.max_seq_len,
                   quantize=not args.no_quantize)

    tokenizer = model.Bert_tokenizer
    collator = CustomCollator(tokenizer, max_seq_len=args.max_seq_len, max_content_len=args.max_content_len)

    dataloader_max_samples = DataLoader(
        dataset,
        batch_size=args.micro_batch_size,
        num_workers=4,
        sampler=BalancedSampler(dataset, target_ratio=args.min_less_portion, max_samples=1000),
        collate_fn=collator,
        drop_last=True
    )
    # phase 1
    print("*" * 10 + "Start training Llama" + "*" * 10)
    model.set_train_only_Llama()
    trainModel(model, dataloader_max_samples, gradient_accumulation_steps, args.n_epochs_1, args.lr_1, device)
    del dataloader_max_samples

    dataloader = DataLoader(
        dataset,
        batch_size=args.micro_batch_size,
        num_workers=4,
        sampler=BalancedSampler(dataset, target_ratio=args.min_less_portion),
        collate_fn=collator,
        drop_last=True
    )
    # phase 2-1
    print("*" * 10 + "Start training projector" + "*" * 10)
    model.set_train_only_projector()
    trainModel(model, dataloader, gradient_accumulation_steps, args.n_epochs_2_1, args.lr_2_1, device)
    # phase 2-2
    print("*" * 10 + "Start training projector and Bert" + "*" * 10)
    model.set_train_projectorAndBert()
    trainModel(model, dataloader, gradient_accumulation_steps, args.n_epochs_2_2, args.lr_2_2, device)
    # phase 3
    model.set_finetuning_all()
    print("*" * 10 + "Start training entire model" + "*" * 10)
    trainModel(model, dataloader, gradient_accumulation_steps, args.n_epochs_3, args.lr_3, device)

    model.save_ft_model(args.ft_path)
