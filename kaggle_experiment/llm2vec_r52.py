"""LLM2Vec (BehnamGhader et al., COLM 2024) evaluation on R52 (TextGCN split).

Uses the official unmodified McGill-NLP/LLM2Vec-Mistral-7B-Instruct-v2-mntp-supervised
checkpoint (7B, public/ungated) on the exact same R52 TextGCN split used by LLMEmbed.

Evaluates:
1. Official MTEB/LLM2Vec Linear Classifier (LogisticRegression on full train -> test).
2. Controlled 3-seed MLP Classifier (100 epochs, seeds 42/43/44, 10% stratified val).
"""
import argparse
import json
from pathlib import Path
import random
import time
from urllib.request import urlopen

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

TEXTGCN_COMMIT = '962223652e9bb164ac2d83cd09fc7b8845ce860b'
BASE_MODEL = 'McGill-NLP/LLM2Vec-Mistral-7B-Instruct-v2-mntp'
PEFT_MODEL = 'McGill-NLP/LLM2Vec-Mistral-7B-Instruct-v2-mntp-supervised'
INSTRUCTIONS = {
    'r52': 'Classify the Reuters news topic of the following document:',
    'r8': 'Classify the Reuters news topic of the following document:',
    'ohsumed': 'Classify the medical abstract topic of the following document:',
}


def load_textgcn_dataset(dataset: str, download_dir: Path):
    base = f'https://raw.githubusercontent.com/yao8839836/text_gcn/{TEXTGCN_COMMIT}/data/'
    stem = 'ohsumed' if dataset == 'ohsumed' else dataset.upper()
    parts = []
    for filename in (f'{stem}.txt', f'corpus/{stem}.txt'):
        target = download_dir / filename
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            with urlopen(base + filename, timeout=120) as resp:
                target.write_bytes(resp.read())
        parts.append(target.read_text(encoding='utf-8').splitlines())
    metadata, texts = parts
    splits = {'train': [], 'test': []}
    for meta, text in zip(metadata, texts):
        _, split, label = meta.split('\t')
        key = 'train' if split in ('train', 'training') else 'test'
        splits[key].append((text, label))
    label_names = sorted({y for _, y in splits['train']})
    label_to_id = {name: i for i, name in enumerate(label_names)}
    train_texts = [t for t, _ in splits['train']]
    train_labels = np.array([label_to_id[y] for _, y in splits['train']], dtype=np.int64)
    test_texts = [t for t, _ in splits['test']]
    test_labels = np.array([label_to_id[y] for _, y in splits['test']], dtype=np.int64)
    return train_texts, train_labels, test_texts, test_labels, label_names


def split_train_val(labels: np.ndarray, fraction: float = 0.1, seed: int = 42):
    rng = np.random.default_rng(seed)
    train_idx, val_idx = [], []
    for c in np.unique(labels):
        idx = np.flatnonzero(labels == c)
        rng.shuffle(idx)
        n_val = min(len(idx) - 1, max(1, round(len(idx) * fraction)))
        val_idx.extend(idx[:n_val].tolist())
        train_idx.extend(idx[n_val:].tolist())
    return np.array(sorted(train_idx)), np.array(sorted(val_idx))


def compute_metrics(y_true, y_pred, train_labels, classes: int):
    counts = np.bincount(train_labels, minlength=classes)
    per_class = f1_score(y_true, y_pred, labels=list(range(classes)), average=None, zero_division=0)
    buckets = {
        'rare_macro_f1': [c for c in range(classes) if 0 < counts[c] < 10],
        'medium_macro_f1': [c for c in range(classes) if 10 <= counts[c] < 50],
        'frequent_macro_f1': [c for c in range(classes) if counts[c] >= 50],
    }
    res = {
        'accuracy': float(accuracy_score(y_true, y_pred)),
        'macro_f1': float(f1_score(y_true, y_pred, labels=list(range(classes)), average='macro', zero_division=0)),
        'micro_f1': float(f1_score(y_true, y_pred, labels=list(range(classes)), average='micro', zero_division=0)),
    }
    for name, idxs in buckets.items():
        res[name] = float(np.mean([per_class[c] for c in idxs])) if idxs else None
    return res


def enable_bidirectional_attention(model):
    """Enable bidirectional self-attention (exact LLM2Vec modification on MistralModel)."""
    for module in model.modules():
        if hasattr(module, 'is_causal'):
            module.is_causal = False
    if hasattr(model, 'config'):
        model.config.is_causal = False
    if hasattr(model, '_update_causal_mask'):
        def _bidirectional_mask(attention_mask, input_tensor, *args, **kwargs):
            if attention_mask is None:
                return None
            if attention_mask.dim() == 4:
                return attention_mask
            dtype = input_tensor.dtype
            min_val = torch.finfo(dtype).min
            # [batch, 1, 1, seq_len]: 0 for real tokens, min_val for padding (bidirectional)
            inverted = (1.0 - attention_mask[:, None, None, :].to(dtype)) * min_val
            return inverted
        model._update_causal_mask = _bidirectional_mask


def extract_llm2vec_embeddings(texts, instruction: str, batch_size: int = 16, max_length: int = 512):
    from transformers import AutoTokenizer, MistralModel
    from peft import PeftModel

    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    base = MistralModel.from_pretrained(
        BASE_MODEL,
        torch_dtype=dtype,
        device_map='auto' if torch.cuda.is_available() else 'cpu',
        attn_implementation='sdpa',
    )
    enable_bidirectional_attention(base)
    model = PeftModel.from_pretrained(base, PEFT_MODEL).merge_and_unload()
    enable_bidirectional_attention(model)
    model.eval()
    device = next(model.parameters()).device
    prefix = f'{instruction}\n'
    all_vecs = []
    with torch.inference_mode():
        for i in range(0, len(texts), batch_size):
            batch_texts = [prefix + t for t in texts[i:i + batch_size]]
            enc = tokenizer(batch_texts, padding=True, truncation=True, max_length=max_length, return_tensors='pt').to(device)
            # Pass 4D bidirectional mask directly so it works across transformers 4.x and 5.x
            attn_2d = enc['attention_mask']
            min_val = torch.finfo(dtype).min
            attn_4d = (1.0 - attn_2d[:, None, None, :].to(dtype)) * min_val
            try:
                out = model(input_ids=enc['input_ids'], attention_mask=attn_4d).last_hidden_state
            except Exception:
                out = model(input_ids=enc['input_ids'], attention_mask=attn_2d).last_hidden_state
            mask = attn_2d.unsqueeze(-1).float()
            pooled = (out.float() * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
            pooled = nn.functional.normalize(pooled, p=2, dim=-1)
            all_vecs.append(pooled.cpu().numpy())
            if (i // batch_size) % 50 == 0:
                print(f'Encoded {min(i + batch_size, len(texts))}/{len(texts)}', flush=True)
    reps = np.concatenate(all_vecs, axis=0)
    del model, base
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return reps


def train_mlp_seed(x_train, y_train, x_val, y_val, x_test, y_test, classes, epochs, seed, lr=1e-4):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dim = x_train.shape[1]
    model = nn.Sequential(
        nn.Dropout(0.2),
        nn.Linear(dim, 1024),
        nn.GELU(),
        nn.LayerNorm(1024),
        nn.Dropout(0.2),
        nn.Linear(1024, 256),
        nn.GELU(),
        nn.LayerNorm(256),
        nn.Dropout(0.2),
        nn.Linear(256, classes),
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train)),
        batch_size=256,
        shuffle=True,
    )
    x_val_t = torch.from_numpy(x_val).to(device)
    x_test_t = torch.from_numpy(x_test).to(device)

    best_val, best_epoch, best_state = -1.0, 0, None
    for epoch in range(1, epochs + 1):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(xb), yb)
            loss.backward()
            optimizer.step()
        scheduler.step()
        model.eval()
        with torch.inference_mode():
            val_preds = model(x_val_t).argmax(-1).cpu().numpy()
        val_acc = accuracy_score(y_val, val_preds)
        if val_acc > best_val:
            best_val, best_epoch = val_acc, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    with torch.inference_mode():
        test_preds = model(x_test_t).argmax(-1).cpu().numpy()
    metrics = compute_metrics(y_test, test_preds, y_train, classes)
    metrics['seed'] = seed
    metrics['best_epoch'] = best_epoch
    metrics['val_accuracy'] = float(best_val)
    return metrics


def main():
    p = argparse.ArgumentParser(description='Official LLM2Vec (COLM 2024) benchmark on TextGCN datasets.')
    p.add_argument('--dataset', choices=['r52', 'r8', 'ohsumed'], default='r52')
    p.add_argument('--output', type=Path, default=Path('runs/llm2vec_r52'))
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--max-length', type=int, default=512)
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--seeds', nargs='+', type=int, default=[42, 43, 44])
    args = p.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    train_texts, train_labels, test_texts, test_labels, label_names = load_textgcn_dataset(args.dataset, args.output / 'data')
    classes = len(label_names)
    print(f'Loaded {args.dataset.upper()}: train={len(train_texts)}, test={len(test_texts)}, classes={classes}')

    cache_train = args.output / f'llm2vec_{args.dataset}_train.npy'
    cache_test = args.output / f'llm2vec_{args.dataset}_test.npy'
    t0 = time.perf_counter()
    if cache_train.exists() and cache_test.exists():
        x_train_full = np.load(cache_train)
        x_test = np.load(cache_test)
        extract_sec = 0.0
    else:
        all_reps = extract_llm2vec_embeddings(
            train_texts + test_texts, INSTRUCTIONS[args.dataset], args.batch_size, args.max_length,
        )
        x_train_full = all_reps[:len(train_texts)]
        x_test = all_reps[len(train_texts):]
        np.save(cache_train, x_train_full)
        np.save(cache_test, x_test)
        extract_sec = time.perf_counter() - t0
    print(f'Embeddings shape: train={x_train_full.shape}, test={x_test.shape} ({extract_sec:.1f}s)')

    # 1. Official MTEB/LLM2Vec Linear Classifier (LogisticRegression on full train -> test)
    clf = LogisticRegression(max_iter=1000, C=1.0, random_state=42)
    clf.fit(x_train_full, train_labels)
    lr_preds = clf.predict(x_test)
    lr_metrics = compute_metrics(test_labels, lr_preds, train_labels, classes)
    print(f'[LLM2Vec + LogisticRegression] Acc={lr_metrics["accuracy"]*100:.2f}% | '
          f'Macro-F1={lr_metrics["macro_f1"]*100:.2f}% | Rare-F1={lr_metrics["rare_macro_f1"]*100:.2f}%')

    # 2. Controlled 3-seed MLP Classifier (same 10% val split seed 42, 100 epochs, seeds 42/43/44)
    tr_idx, val_idx = split_train_val(train_labels, fraction=0.1, seed=42)
    mlp_runs = []
    for seed in args.seeds:
        m = train_mlp_seed(
            x_train_full[tr_idx], train_labels[tr_idx],
            x_train_full[val_idx], train_labels[val_idx],
            x_test, test_labels, classes, args.epochs, seed,
        )
        mlp_runs.append(m)
        print(f'[LLM2Vec + MLP seed={seed}] Acc={m["accuracy"]*100:.2f}% | '
              f'Macro-F1={m["macro_f1"]*100:.2f}% | Rare-F1={m["rare_macro_f1"]*100:.2f}%')

    summary = {
        'paper': 'LLM2Vec: Large Language Models Are Secretly Powerful Text Encoders (BehnamGhader et al., COLM 2024)',
        'base_model': BASE_MODEL,
        'peft_model': PEFT_MODEL,
        'dataset': args.dataset,
        'classes': classes,
        'extraction_seconds': extract_sec,
        'logistic_regression': lr_metrics,
        'mlp_controlled_runs': mlp_runs,
        'mlp_controlled_mean': {
            k: float(np.mean([r[k] for r in mlp_runs]))
            for k in ('accuracy', 'macro_f1', 'micro_f1', 'rare_macro_f1', 'medium_macro_f1', 'frequent_macro_f1')
        },
        'mlp_controlled_std': {
            k: float(np.std([r[k] for r in mlp_runs], ddof=1)) if len(mlp_runs) > 1 else 0.0
            for k in ('accuracy', 'macro_f1', 'micro_f1', 'rare_macro_f1', 'medium_macro_f1', 'frequent_macro_f1')
        },
    }
    out_json = args.output / f'llm2vec_{args.dataset}_results.json'
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'Saved results to {out_json}')


if __name__ == '__main__':
    main()
