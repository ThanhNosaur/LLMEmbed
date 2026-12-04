# LLM2Vec Extension (BehnamGhader et al., COLM 2024)

Thực nghiệm mở rộng so sánh trực tiếp phương pháp **LLM2Vec** (*Large Language Models Are Secretly Powerful Text Encoders*, COLM 2024) với bài báo gốc **LLMEmbed** (ACL 2024) trên hai tập phân loại văn bản đa lớp: **`R52`** (52 lớp tài chính) và **`Ohsumed`** (23 lớp y khoa).

## Mô hình sử dụng (chính chủ McGill-NLP, công khai — không cần `HF_TOKEN`)
- **Base MNTP:** `McGill-NLP/LLM2Vec-Mistral-7B-Instruct-v2-mntp` (bật bidirectional self-attention `is_causal = False`).
- **Supervised Contrastive LoRA:** `McGill-NLP/LLM2Vec-Mistral-7B-Instruct-v2-mntp-supervised` (merge trọng số `merge_and_unload`).
- **Trích xuất:** Masked Mean Pooling + L2 Normalization (đóng băng hoàn toàn ở FP16, vector `4096` chiều).
- **Bộ phân loại đánh giá:**
  1. `LogisticRegression` (chuẩn MTEB Classification của bài báo LLM2Vec).
  2. `MLP` (`4096 -> 1024 -> 256 -> C`, 100 epochs, 3 seeds `42/43/44`, chọn checkpoint theo `val_accuracy`).

## Cách chạy

### 1. Trên Kaggle Notebook (`GPU T4 ×2`, `Internet: On`)
- Tải [`llm2vec_r52.ipynb`](llm2vec_r52.ipynb) (chạy trên `R52`) hoặc [`llm2vec_ohsumed.ipynb`](llm2vec_ohsumed.ipynb) (chạy trên `Ohsumed`) lên Kaggle và bấm **Run All**.

### 2. Qua dòng lệnh (CLI)
```bash
cd llm2vec_extension
pip install -r requirements.txt

# Chạy trên R52
python run_llm2vec.py --dataset r52 --output runs/llm2vec_r52 --epochs 100 --seeds 42 43 44

# Chạy trên Ohsumed
python run_llm2vec.py --dataset ohsumed --output runs/llm2vec_ohsumed --epochs 100 --seeds 42 43 44
```
