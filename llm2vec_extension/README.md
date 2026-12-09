# Hướng Phát triển — Mở rộng So sánh với LLM2Vec (COLM 2024)

Thư mục này triển khai pipeline trích xuất đặc trưng một backbone hai chiều **LLM2Vec** (`McGill-NLP/LLM2Vec-Mistral-7B-Instruct-v2-mntp` + LoRA `...-supervised`, `4096`-d, Masked Mean Pooling + L2 Norm + Task Instruction) và đánh giá trên **đủ 5/5 bộ dữ liệu chuẩn** của bài báo gốc (`SST-2`, `MR`, `AGNews`, `R8`, `R52`).

## Cài đặt thư viện

```bash
pip install -r llm2vec_extension/requirements.txt
```

## Chạy thực nghiệm cho từng bộ dữ liệu (FP16, 100 epochs, 3 seeds)

```bash
# Chạy từng bộ dữ liệu: sst2 | mr | agnews | r8 | r52
python llm2vec_extension/run_llm2vec.py --dataset sst2   --precision fp16 --epochs 100 --seeds 42 43 44 --output-dir outputs/llm2vec_sst2
python llm2vec_extension/run_llm2vec.py --dataset mr     --precision fp16 --epochs 100 --seeds 42 43 44 --output-dir outputs/llm2vec_mr
python llm2vec_extension/run_llm2vec.py --dataset agnews --precision fp16 --epochs 100 --seeds 42 43 44 --output-dir outputs/llm2vec_agnews
python llm2vec_extension/run_llm2vec.py --dataset r8     --precision fp16 --epochs 100 --seeds 42 43 44 --output-dir outputs/llm2vec_r8
python llm2vec_extension/run_llm2vec.py --dataset r52    --precision fp16 --epochs 100 --seeds 42 43 44 --output-dir outputs/llm2vec_r52
```

Hoặc chạy trực tiếp trên Kaggle `GPU T4 x2` qua notebook [`llm2vec_r52.ipynb`](llm2vec_r52.ipynb).

## Minh chứng kết quả
Toàn bộ file JSON đầu ra trên đủ 5/5 bộ dữ liệu (`LR` + `MLP` 3 seeds, kèm Accuracy, Macro-F1 và nhóm tần suất lớp) được lưu tại [`../results/llm2vec_fp16/`](../results/llm2vec_fp16/).
