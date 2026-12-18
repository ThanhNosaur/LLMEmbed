"""Chạy LLMEmbed bằng chính code của tác giả trong LLMEmbed-ACL2024/.

Các hàm rep_extract, MyDataset, DownstreamModel, Train và Train_multi được nạp từ code gốc.
Script này chỉ lo: tải model và dữ liệu từ Hugging Face, giảm batch khi trích embedding cho vừa GPU T4,
chia dữ liệu cho nhiều GPU, lưu từng phần để chạy tiếp được, và ghi kết quả của từng seed.

Precision và độ dài cắt văn bản giống tác giả ở cả 5 tập. KV cache của LLaMA-2 được tắt để MR (3000 token) vừa GPU T4;
cache chỉ dùng khi sinh văn bản nên không làm đổi embedding.
"""
import argparse
import gc
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time
import types
from urllib.request import urlopen

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score

AUTHOR = Path(__file__).resolve().parents[1] / 'LLMEmbed-ACL2024'
TEXTGCN = 'https://raw.githubusercontent.com/yao8839836/text_gcn/962223652e9bb164ac2d83cd09fc7b8845ce860b/data/'
SIZES = {'sst2': (67349, 872, 2), 'mr': (40000, 10000, 2), 'agnews': (120000, 7600, 4),
         'r8': (5485, 2189, 8), 'r52': (6532, 2568, 52)}
# Độ dài tối đa (train, test) lấy từ code tác giả.
MAX_LEN = {'sst2': (128, 128), 'mr': (3000, 1500), 'agnews': (256, 256), 'r8': (1024, 1024), 'r52': (1024, 1024)}
# Batch khi trích embedding, không ảnh hưởng phương pháp.
STEP = {'sst2': 8, 'mr': 1, 'agnews': 4, 'r8': 1, 'r52': 1}
ENCODER_STEP = 32
SHARD = 256
SOURCES = ('llama2', 'bert', 'roberta')


def load_data(task):
    if task in ('r8', 'r52'):
        name = task.upper()
        meta, texts = (urlopen(TEXTGCN + f, timeout=120).read().decode('utf-8').splitlines()
                       for f in (f'{name}.txt', f'corpus/{name}.txt'))
        rows = {'train': ([], []), 'test': ([], [])}
        for line, text in zip(meta, texts, strict=True):
            _, split, label = line.split('\t')
            part = rows['train' if split in ('train', 'training') else 'test']
            part[0].append(text)
            part[1].append(label)
        ids = {y: i for i, y in enumerate(sorted(set(rows['train'][1])))}
        return {k: (x, [ids[v] for v in y]) for k, (x, y) in rows.items()}
    from datasets import load_dataset
    if task == 'mr':
        # Bài báo không công bố cách chia 40.000/10.000, nên chia lại IMDb theo lớp với seed 42.
        ds = load_dataset('stanfordnlp/imdb')
        texts = list(ds['train']['text']) + list(ds['test']['text'])
        labels = list(ds['train']['label']) + list(ds['test']['label'])
        rng, test = np.random.default_rng(42), set()
        for y in (0, 1):
            idx = np.flatnonzero(np.array(labels) == y)
            rng.shuffle(idx)
            test.update(idx[:round(len(idx) * 0.2)].tolist())
        return {k: ([texts[i] for i in keep], [labels[i] for i in keep]) for k, keep in
                (('train', [i for i in range(len(texts)) if i not in test]), ('test', sorted(test)))}
    name, field, test = ('stanfordnlp/sst2', 'sentence', 'validation') if task == 'sst2' else ('fancyzhx/ag_news', 'text', 'test')
    ds = load_dataset(name)
    return {k: (list(ds[s][field]), list(ds[s]['label'])) for k, s in (('train', 'train'), ('test', test))}


def author_extractor(source, models):
    """Nạp rep_extract của tác giả, chỉ đổi đường dẫn model và batch của encoder."""
    path = AUTHOR / f'{source}_embedding' / 'rep_extract.py'
    code = path.read_text(encoding='utf-8')
    old = {'llama2': '/home/linux/hf_model/llama2-7b-chat-hf', 'bert': '/home/linux/hf_model/bert-large-uncased',
           'roberta': '/home/linux/hf_model/roberta-large'}[source]
    edits = [(old, models[source])]
    if source == 'llama2':
        edits.append(('        "use_auth_token": None,\n', ''))  # tham số đã bị bỏ trong transformers mới
        # Bỏ output của batch trước ngay khi dùng xong, nếu không MR hết bộ nhớ T4 ở batch thứ hai.
        line = '        sents_reps.append(reps_batch_5L.cpu())\n'
        edits.append((line, line + '        del batch_outputs\n'))
    else:
        edits.append(('    step = 512\n', f'    step = {ENCODER_STEP}\n'))
    for a, b in edits:
        if code.count(a) != 1:
            raise RuntimeError(f'{path} khác bản gốc: không tìm thấy {a!r}')
        code = code.replace(a, b)
    module = types.ModuleType(f'author_{source}')
    exec(compile(code, str(path), 'exec'), module.__dict__)

    # Giữ model giữa các phần dữ liệu thay vì nạp lại mỗi lần gọi rep_extract.
    def cached(cls):
        cache = {}

        def from_pretrained(*args, **kwargs):
            if 'model' not in cache:
                cache['model'] = cls.from_pretrained(*args, **kwargs)
                cache['model'].config.use_cache = False
            return cache['model']
        return types.SimpleNamespace(from_pretrained=from_pretrained)

    if source == 'llama2':
        module.AutoModelForCausalLM = cached(module.AutoModelForCausalLM)
    else:
        name = 'BertModel' if source == 'bert' else 'RobertaModel'
        setattr(module, name, cached(getattr(module, name)))
    return module.rep_extract


def shards(data):
    return [(mode, start) for mode in ('train', 'test') for start in range(0, len(data[mode][0]), SHARD)]


def shard_file(source, task, mode, start, kind='sents'):
    return Path(f'{source}_embedding/{task}/dataset_tensor/{mode}{start:06d}_{kind}.pt')


def worker(args, index, count):
    data = json.loads(Path(f'data_{args.dataset}.json').read_text(encoding='utf-8'))
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    root = Path.cwd()
    for source in SOURCES:
        todo = [s for s in shards(data)[index::count] if not (root / shard_file(source, args.dataset, *s, 'labels')).exists()]
        if not todo:
            continue
        extract = author_extractor(source, args.models)
        (root / f'{source}_embedding').mkdir(exist_ok=True)
        for k, (mode, start) in enumerate(todo):
            if time.time() > args.deadline:
                print(f'GPU {index}: sắp hết giờ, dừng ở {source} {k}/{len(todo)}', flush=True)
                return
            texts, labels = (data[mode][j][start:start + SHARD] for j in (0, 1))
            os.chdir(root / f'{source}_embedding')  # code tác giả lưu theo đường dẫn tương đối
            extra = (MAX_LEN[args.dataset][mode == 'test'], STEP[args.dataset]) if source == 'llama2' else ()
            # rep_extract lưu file nhãn sau cùng, nên có file nhãn nghĩa là phần này đã xong.
            extract(args.dataset, f'{mode}{start:06d}', device, texts, labels, *extra)
            os.chdir(root)
            print(f'GPU {index}: {source} {k + 1}/{len(todo)}', flush=True)
        del extract
        gc.collect()  # module và rep_extract tham chiếu vòng, phải gom rác thì GPU mới trống cho model sau
        torch.cuda.empty_cache()


def merge(task, data):
    for source in SOURCES:
        for mode in ('train', 'test'):
            for kind in ('sents', 'labels'):
                parts = [shard_file(source, task, m, s, kind) for m, s in shards(data) if m == mode]
                whole = torch.cat([torch.load(p) for p in parts])
                assert len(whole) == len(data[mode][0])
                if kind == 'labels':
                    assert whole.tolist() == data[mode][1]
                torch.save(whole, parts[0].with_name(f'{mode}_{kind}.pt'))


def train(args, classes):
    """Vòng huấn luyện trong main.py của tác giả, thêm seed và lưu dự đoán."""
    sys.path.insert(0, str(AUTHOR))
    from DownstreamModel import DownstreamModel
    from MyDataset import MyDataset
    from model_op import Train
    from model_op_multi import Train_multi
    from torch.utils.data import DataLoader
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    paths = [f'{s}_embedding/{args.dataset}/dataset_tensor/' for s in SOURCES]
    train_data, test_data = MyDataset('train', *paths), MyDataset('test', *paths)
    y_train, y_test = train_data.labels.numpy(), test_data.labels.numpy()
    counts = np.bincount(y_train, minlength=classes)
    runs = []
    for seed in args.seeds:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        loader = DataLoader(train_data, batch_size=1024, shuffle=True, num_workers=args.workers, pin_memory=device != 'cpu')
        model = DownstreamModel(classes, args.sigma).to(device)
        loss_fn = torch.nn.CrossEntropyLoss().to(device)
        optimizer = torch.optim.Adam(model.parameters(), 1e-4)
        for epoch in range(args.epochs):
            print(f'seed {seed}, epoch {epoch + 1}', flush=True)
            (Train if classes == 2 else Train_multi)(loader, device, model, loss_fn, optimizer)
        model.eval()
        pred = []
        with torch.no_grad():
            for l, b, r, _ in DataLoader(test_data, batch_size=1024):
                pred.append(model(l.to(device).float(), b.to(device).float(), r.to(device).float()).argmax(1).cpu())
        pred = torch.cat(pred).numpy()
        f1 = f1_score(y_test, pred, labels=range(classes), average=None, zero_division=0)
        groups = dict(rare=counts < 10, medium=(counts >= 10) & (counts < 50), frequent=counts >= 50)
        runs.append(dict(seed=seed, accuracy=float(accuracy_score(y_test, pred)), macro_f1=float(f1.mean()),
                         **{f'{k}_macro_f1': float(f1[m].mean()) if m.any() else None for k, m in groups.items()}))
        print('KẾT QUẢ', runs[-1], flush=True)
    return runs


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dataset', choices=SIZES, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--resume', type=Path, nargs='+', help='một hoặc nhiều thư mục output trước đó, để dùng lại embedding')
    p.add_argument('--part', nargs=2, type=int, metavar=('I', 'N'), help='chỉ trích phần I trong N phần, không huấn luyện')
    p.add_argument('--hours', type=float, default=10.5, help='ngừng trích embedding sau số giờ này')
    p.add_argument('--seeds', nargs='+', type=int, default=[42, 43, 44])
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--sigma', type=float, default=0.1)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--llama', default='meta-llama/Llama-2-7b-chat-hf',
                   help='NousResearch/Llama-2-7b-chat-hf có cùng file trọng số (trùng SHA-256) và không cần token')
    p.add_argument('--bert', default='google-bert/bert-large-uncased')
    p.add_argument('--roberta', default='FacebookAI/roberta-large')
    p.add_argument('--worker', nargs=2, type=int, help=argparse.SUPPRESS)
    p.add_argument('--deadline', type=float, help=argparse.SUPPRESS)
    p.add_argument('--limit', type=int, help='chỉ dùng để thử code')
    args = p.parse_args()
    args.models = {'llama2': args.llama, 'bert': args.bert, 'roberta': args.roberta}
    if args.worker:
        return worker(args, *args.worker)

    args.deadline = time.time() + args.hours * 3600
    script = Path(__file__).resolve()
    for old in args.resume or []:
        shutil.copytree(old, args.output, dirs_exist_ok=True)
    args.output.mkdir(parents=True, exist_ok=True)
    os.chdir(args.output)
    data = load_data(args.dataset)
    classes = len(set(data['train'][1]))
    if (len(data['train'][0]), len(data['test'][0]), classes) != SIZES[args.dataset]:
        raise ValueError('Số mẫu không khớp với bài báo.')
    if args.limit:
        data = {k: (x[:args.limit], y[:args.limit]) for k, (x, y) in data.items()}
    Path(f'data_{args.dataset}.json').write_text(json.dumps(data), encoding='utf-8')

    count = max(1, torch.cuda.device_count())
    part, parts = args.part or (0, 1)
    jobs = [subprocess.Popen([sys.executable, '-u', str(script), '--dataset', args.dataset, '--output', '.',
                              '--worker', str(part * count + i), str(parts * count), '--deadline', str(args.deadline), '--llama', args.llama,
                              '--bert', args.bert, '--roberta', args.roberta],
                             env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(i),
                                      PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')) for i in range(count)]
    if any([j.wait() for j in jobs]):
        raise SystemExit('Trích embedding bị lỗi, xem log phía trên.')
    mine = [s for i in range(count) for s in shards(data)[part * count + i::parts * count]]
    missing = [s for source in SOURCES for s in mine if not shard_file(source, args.dataset, *s, 'labels').exists()]
    if missing:
        print(f'CHƯA XONG: còn {len(missing)} phần. Mở phiên mới, gắn output này làm input và chạy với --resume.')
        return
    if args.part:
        print(f'XONG phần {part}/{parts}. Gộp các phần bằng --resume để huấn luyện.')
        return
    merge(args.dataset, data)
    runs = train(args, classes)
    keys = [k for k in runs[0] if k != 'seed' and runs[0][k] is not None]
    result = dict(method='LLMEmbed', dataset=args.dataset, author_commit='996c2c9', models=args.models,
                  llama_precision='fp16', llama_max_length=dict(zip(('train', 'test'), MAX_LEN[args.dataset])), epochs=args.epochs, batch_size=1024,
                  optimizer='Adam', lr=1e-4, sigma=args.sigma, validation=None, limit=args.limit,
                  train_samples=len(data['train'][0]), test_samples=len(data['test'][0]), runs=runs,
                  mean={k: float(np.mean([r[k] for r in runs])) for k in keys},
                  std={k: float(np.std([r[k] for r in runs], ddof=1)) if len(runs) > 1 else None for k in keys})
    Path(f'llmembed_{args.dataset}_results.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    for source in SOURCES:
        shutil.rmtree(f'{source}_embedding')  # embedding rất nặng, không cần giữ sau khi có kết quả
    print(json.dumps(result['mean'], indent=2))


if __name__ == '__main__':
    main()
