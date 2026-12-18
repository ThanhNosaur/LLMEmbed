"""LLM2Vec (BehnamGhader et al., COLM 2024) evaluation across LLMEmbed benchmarks.

Supports: r52, r8, sst2, mr (IMDb 40k/10k split), agnews.
Weights: Mistral-7B-Instruct-v0.2 + MNTP LoRA + supervised LoRA, merged in that order as in the
authors' model card (FP16 here, BF16 there: T4 has no native BF16). Prompting, truncation and pooling follow llm2vec/llm2vec.py.

Classifiers on the frozen embeddings:
1. LogisticRegression, same settings as the authors' examples/classification.py.
2. llmembed_head: the classifier and training loop of LLMEmbed (Adam, lr 1e-4, batch 1024, 100 epochs,
   no validation, last epoch), so both methods are trained identically.
"""
import argparse
import gc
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
BASE_MODEL = 'mistralai/Mistral-7B-Instruct-v0.2'
MNTP_MODEL = 'McGill-NLP/LLM2Vec-Mistral-7B-Instruct-v2-mntp'
PEFT_MODEL = 'McGill-NLP/LLM2Vec-Mistral-7B-Instruct-v2-mntp-supervised'
INSTRUCTIONS = {
    'r52': 'Classify the Reuters news topic of the following document:',
    'r8': 'Classify the Reuters news topic of the following document:',
    'sst2': 'Classify the sentiment of the following movie review snippet as positive or negative:',
    'mr': 'Classify the sentiment of the following movie review as positive or negative:',
    'agnews': 'Classify the topic of the following news article:',
}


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


def load_dataset_split(dataset: str, download_dir: Path):
    if dataset in ('r52', 'r8'):
        base = f'https://raw.githubusercontent.com/yao8839836/text_gcn/{TEXTGCN_COMMIT}/data/'
        stem = dataset.upper()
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

    from datasets import load_dataset
    if dataset == 'sst2':
        ds = load_dataset('stanfordnlp/sst2')
        train_texts = list(ds['train']['sentence'])
        train_labels = np.array(ds['train']['label'], dtype=np.int64)
        test_texts = list(ds['validation']['sentence'])
        test_labels = np.array(ds['validation']['label'], dtype=np.int64)
        return train_texts, train_labels, test_texts, test_labels, ['negative', 'positive']
    if dataset == 'mr':
        ds = load_dataset('stanfordnlp/imdb')
        all_texts = list(ds['train']['text']) + list(ds['test']['text'])
        all_labels = np.array(list(ds['train']['label']) + list(ds['test']['label']), dtype=np.int64)
        tr_idx, te_idx = split_train_val(all_labels, fraction=0.2, seed=42)
        train_texts = [all_texts[i] for i in tr_idx]
        train_labels = all_labels[tr_idx]
        test_texts = [all_texts[i] for i in te_idx]
        test_labels = all_labels[te_idx]
        return train_texts, train_labels, test_texts, test_labels, ['negative', 'positive']
    if dataset == 'agnews':
        ds = load_dataset('fancyzhx/ag_news')
        train_texts = list(ds['train']['text'])
        train_labels = np.array(ds['train']['label'], dtype=np.int64)
        test_texts = list(ds['test']['text'])
        test_labels = np.array(ds['test']['label'], dtype=np.int64)
        return train_texts, train_labels, test_texts, test_labels, ['World', 'Sports', 'Business', 'Sci/Tech']
    raise ValueError(f'Unsupported dataset: {dataset}')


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


def fmt_pct(val):
    return f'{val * 100:.2f}%' if val is not None else 'N/A'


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
            return (1.0 - attention_mask[:, None, None, :].to(dtype)) * min_val
        model._update_causal_mask = _bidirectional_mask


def load_llm2vec(dtype, device_map):
    """Base + MNTP + supervised.

    MNTP must be merged before the supervised adapter is loaded. Loading the MNTP repository with
    MistralModel.from_pretrained and then calling PeftModel.from_pretrained overwrites the MNTP adapter,
    because both are named "default".
    """
    from transformers import MistralModel
    from peft import PeftModel
    model = MistralModel.from_pretrained(BASE_MODEL, torch_dtype=dtype, device_map=device_map, attn_implementation='sdpa')
    for adapter in (MNTP_MODEL, PEFT_MODEL):
        model = PeftModel.from_pretrained(model, adapter)
        lora_b = [p for n, p in model.named_parameters() if 'lora_B' in n]
        # A LoRA that was not loaded stays at its initial value, where every lora_B is zero.
        if not lora_b or not all(p.any() for p in lora_b):
            raise RuntimeError(f'{adapter} was not loaded correctly.')
        print(f'Merging {adapter}: {len(lora_b)} LoRA layers', flush=True)
        model = model.merge_and_unload()
    enable_bidirectional_attention(model)
    return model.eval()


def tokenize(tokenizer, texts, instruction, max_length, doc_max_length):
    """Same prompt and pooling mask as LLM2Vec: instruction tokens are read but not pooled."""
    docs = []
    for text in texts:
        words = text.split()
        n = len(tokenizer(text, add_special_tokens=False, truncation=True, max_length=max_length)['input_ids'])
        while n > doc_max_length:
            words = words[:int(len(words) * (doc_max_length / n))]
            text = ' '.join(words)
            n = len(tokenizer(text, add_special_tokens=False, truncation=True, max_length=max_length)['input_ids'])
        docs.append(f'{text.rstrip()} [/INST]')
    enc = tokenizer([f'[INST] {instruction.strip()} {d}' for d in docs], padding=True, truncation=True,
                    max_length=max_length, return_tensors='pt')
    pool = torch.zeros_like(enc['attention_mask'])
    for i, d in enumerate(docs):
        n = len(tokenizer(d, add_special_tokens=False, truncation=True, max_length=max_length)['input_ids'])
        pool[i, -n:] = 1  # padding is on the left
    return enc['input_ids'], enc['attention_mask'], pool


def extract_llm2vec_embeddings(texts, instruction: str, batch_size: int = 16, max_length: int = 512,
                               doc_max_length: int = 400):
    from transformers import AutoTokenizer
    gpu = torch.cuda.is_available()
    dtype = torch.float16 if gpu else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(MNTP_MODEL)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = 'left'
    model = load_llm2vec(dtype, 'auto' if gpu else 'cpu')
    device = model.get_input_embeddings().weight.device
    order = np.argsort([-len(t) for t in texts])
    reps, i, step = None, 0, 0
    with torch.inference_mode():
        while i < len(order):
            idx = order[i:i + batch_size]
            try:
                ids, attention, pool = (x.to(device) for x in tokenize(
                    tokenizer, [texts[j] for j in idx], instruction, max_length, doc_max_length))
                mask = (1.0 - attention[:, None, None, :].to(dtype)) * torch.finfo(dtype).min
                hidden = model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state.float()
                pool = pool.to(hidden.device).unsqueeze(-1)
                vectors = ((hidden * pool).sum(1) / pool.sum(1)).cpu().numpy()
            except torch.cuda.OutOfMemoryError:
                gc.collect()
                torch.cuda.empty_cache()
                if batch_size == 1:
                    raise
                batch_size = max(1, batch_size // 2)
                print(f'CUDA OOM -> reducing batch_size to {batch_size}', flush=True)
                continue
            if not np.isfinite(vectors).all():
                raise FloatingPointError('Non-finite embeddings.')
            if reps is None:
                reps = np.empty((len(texts), vectors.shape[1]), dtype=np.float32)
            reps[idx] = vectors
            i += len(idx)
            step += 1
            if step % 100 == 0 or i >= len(order):
                print(f'Encoded {i}/{len(order)} (bs={batch_size})', flush=True)
    del model
    gc.collect()
    if gpu:
        torch.cuda.empty_cache()
    return reps


def train_llmembed_head(x_train, y_train, x_test, y_test, classes, epochs, seed):
    """fc1-fc3 of LLMEmbed's DownstreamModel with its training loop (softmax before CrossEntropyLoss included)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = nn.Sequential(nn.Linear(x_train.shape[1], 1024), nn.ReLU(), nn.Dropout(0.5),
                          nn.Linear(1024, 256), nn.ReLU(), nn.Dropout(0.5),
                          nn.Linear(256, classes), nn.Softmax(dim=1)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), 1e-4)
    loader = DataLoader(TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train)), batch_size=1024, shuffle=True)
    for _ in range(epochs):
        model.train()
        for xb, yb in loader:
            optimizer.zero_grad()
            nn.functional.cross_entropy(model(xb.to(device)), yb.to(device)).backward()
            optimizer.step()
    model.eval()
    with torch.inference_mode():
        pred = model(torch.from_numpy(x_test).to(device)).argmax(-1).cpu().numpy()
    return dict(compute_metrics(y_test, pred, y_train, classes), seed=seed)


def agg_metric(runs, key, fn):
    vals = [r[key] for r in runs if r[key] is not None]
    if not vals:
        return None
    if fn == 'mean':
        return float(np.mean(vals))
    return float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0


def main():
    p = argparse.ArgumentParser(description='Official LLM2Vec (COLM 2024) benchmark.')
    p.add_argument('--dataset', choices=list(INSTRUCTIONS.keys()), default='r52')
    p.add_argument('--output', type=Path, default=Path('runs/llm2vec_r52'))
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--max-length', type=int, default=512)
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--seeds', nargs='+', type=int, default=[42, 43, 44])
    p.add_argument('--save-embeddings', action='store_true', help='Save .npy embeddings to output dir')
    args = p.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    train_texts, train_labels, test_texts, test_labels, label_names = load_dataset_split(args.dataset, args.output / 'data')
    classes = len(label_names)
    print(f'Loaded {args.dataset.upper()}: train={len(train_texts)}, test={len(test_texts)}, classes={classes}', flush=True)

    cache_train = args.output / f'llm2vec_{args.dataset}_train.npy'
    cache_test = args.output / f'llm2vec_{args.dataset}_test.npy'
    t0 = time.perf_counter()
    if cache_train.exists() and cache_test.exists():
        x_train_full = np.load(cache_train).astype(np.float32)
        x_test = np.load(cache_test).astype(np.float32)
        extract_sec = 0.0
    else:
        all_reps = extract_llm2vec_embeddings(
            train_texts + test_texts, INSTRUCTIONS[args.dataset], args.batch_size, args.max_length,
        )
        x_train_full = all_reps[:len(train_texts)]
        x_test = all_reps[len(train_texts):]
        if args.save_embeddings:
            np.save(cache_train, x_train_full.astype(np.float16))
            np.save(cache_test, x_test.astype(np.float16))
        extract_sec = time.perf_counter() - t0
    print(f'Embeddings shape: train={x_train_full.shape}, test={x_test.shape} ({extract_sec:.1f}s)', flush=True)

    # 1. LogisticRegression on full train -> test
    clf = LogisticRegression(max_iter=100, random_state=42)
    clf.fit(x_train_full, train_labels)
    lr_preds = clf.predict(x_test)
    lr_metrics = compute_metrics(test_labels, lr_preds, train_labels, classes)
    print(f'[LLM2Vec + LogisticRegression] Acc={fmt_pct(lr_metrics["accuracy"])} | '
          f'Macro-F1={fmt_pct(lr_metrics["macro_f1"])} | Rare-F1={fmt_pct(lr_metrics["rare_macro_f1"])}', flush=True)

    # 2. LLMEmbed classifier and training loop
    head_runs = []
    for seed in args.seeds:
        head_runs.append(train_llmembed_head(x_train_full, train_labels, x_test, test_labels, classes, args.epochs, seed))
        print(f'[LLM2Vec + LLMEmbed head seed={seed}] Acc={fmt_pct(head_runs[-1]["accuracy"])} | '
              f'Macro-F1={fmt_pct(head_runs[-1]["macro_f1"])}', flush=True)

    metric_keys = ('accuracy', 'macro_f1', 'micro_f1', 'rare_macro_f1', 'medium_macro_f1', 'frequent_macro_f1')
    summary = {
        'paper': 'LLM2Vec: Large Language Models Are Secretly Powerful Text Encoders (BehnamGhader et al., COLM 2024)',
        'base_model': BASE_MODEL,
        'mntp_model': MNTP_MODEL,
        'peft_model': PEFT_MODEL,
        'dataset': args.dataset,
        'train_samples': len(train_texts),
        'test_samples': len(test_texts),
        'classes': classes,
        'max_length': args.max_length,
        'doc_max_length': 400,
        'precision': 'fp16',
        'extraction_seconds': extract_sec,
        'logistic_regression': lr_metrics,
        'llmembed_head_runs': head_runs,
        'llmembed_head_mean': {k: agg_metric(head_runs, k, 'mean') for k in metric_keys},
        'llmembed_head_std': {k: agg_metric(head_runs, k, 'std') for k in metric_keys},
    }
    out_json = args.output / f'llm2vec_{args.dataset}_results.json'
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'Saved results to {out_json}', flush=True)


if __name__ == '__main__':
    main()
