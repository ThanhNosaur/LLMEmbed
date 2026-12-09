# LLMEmbed (ACL 2024) — Tái hiện 5/5 Bộ Dữ liệu & Mở rộng với LLM2Vec (COLM 2024)

> **Đồ án môn học CS221 — Xử lý Ngôn ngữ Tự nhiên** · Trường Đại học Công nghệ Thông tin, ĐHQG-HCM (UIT – VNUHCM)  
> **Giảng viên hướng dẫn:** TS. Nguyễn Thị Quý  
> **GitHub nhóm:** [https://github.com/ThanhNosaur/LLMEmbed](https://github.com/ThanhNosaur/LLMEmbed)

Repository triển khai đầy đủ 2 phần chính của đồ án:
1. **Tái hiện bài báo gốc (`LLMEmbed`, Liu et al., ACL 2024):** Chạy lại mô hình tối ưu `#15` (`Cat+Co+Avg+Cat`, 3 backbone đóng băng `LLaMA-2-7B` + `BERT-large` + `RoBERTa-large`) trên **đủ 5/5 bộ dữ liệu chuẩn** (`SST-2`, `MR`, `AGNews`, `R8`, `R52`) ở chuẩn **FP16, 100 epochs**.
2. **Hướng phát triển — Mở rộng so sánh với `LLM2Vec` (BehnamGhader et al., COLM 2024):** Thay 3 backbone rời rạc bằng **1 Decoder LLM hai chiều duy nhất (`Mistral-7B` + MNTP + Supervised Contrastive)** trên cùng cả 5/5 bộ dữ liệu với cùng chuẩn **FP16, 100 epochs, 3 seeds `42/43/44`**, kèm phân tích chuyên sâu theo tần suất lớp (`Rare / Medium / Frequent`) trên tập đuôi dài `R52`.

### Thành viên Nhóm 4 (UIT – VNUHCM)

| MSSV | Họ và tên |
| :---: | :--- |
| `24521617` | Đặng Tuấn Thanh |
| `24520979` | Huỳnh Hữu Lộc |
| `24522030` | Đặng Hoàng Long Vũ |
| `24522008` | Đỗ Phú Vinh |

---

## 1. Tài nguyên & Tham chiếu (Links & References)

| Tài nguyên | Liên kết / Định danh |
| :--- | :--- |
| **Paper gốc (ACL 2024)** | [LLMEmbed: Rethinking Lightweight LLM's Genuine Function in Text Classification](https://aclanthology.org/2024.acl-long.433/) |
| **Paper mở rộng (COLM 2024)** | [LLM2Vec: Large Language Models Are Secretly Powerful Text Encoders](https://arxiv.org/abs/2404.05961) |
| **GitHub gốc tác giả LLMEmbed** | [https://github.com/ChunLiu-cs/LLMEmbed](https://github.com/ChunLiu-cs/LLMEmbed) (lưu nguyên bản tại `LLMEmbed-ACL2024/`) |
| **GitHub gốc tác giả LLM2Vec** | [https://github.com/McGill-NLP/llm2vec](https://github.com/McGill-NLP/llm2vec) |
| **GitHub của nhóm** | [https://github.com/ThanhNosaur/LLMEmbed](https://github.com/ThanhNosaur/LLMEmbed) |
| **Backbones LLMEmbed (3 mô hình)** | [`meta-llama/Llama-2-7b-hf`](https://huggingface.co/meta-llama/Llama-2-7b-hf), [`google-bert/bert-large-uncased`](https://huggingface.co/google-bert/bert-large-uncased), [`FacebookAI/roberta-large`](https://huggingface.co/FacebookAI/roberta-large) |
| **Backbone LLM2Vec (1 mô hình)** | [`McGill-NLP/LLM2Vec-Mistral-7B-Instruct-v2-mntp`](https://huggingface.co/McGill-NLP/LLM2Vec-Mistral-7B-Instruct-v2-mntp) + LoRA [`...-supervised`](https://huggingface.co/McGill-NLP/LLM2Vec-Mistral-7B-Instruct-v2-mntp-supervised) |
| **5 bộ dữ liệu chuẩn** | `SST-2` (67.3k/872, 2 lớp) · `MR/IMDb` (40k/10k, 2 lớp) · `AGNews` (120k/7.6k, 4 lớp) · `R8` (5.5k/2.2k, 8 lớp) · `R52` (6.5k/2.6k, 52 lớp) |
| **Thư viện chính** | `torch` (CUDA), `transformers`, `peft`, `llm2vec`, `accelerate`, `datasets`, `scikit-learn`, `numpy`, `matplotlib` |

---

## 2. Cấu trúc Repository

| Thành phần | Vai trò |
| :--- | :--- |
| [`LLMEmbed-ACL2024/`](LLMEmbed-ACL2024/) | Mã nguồn nguyên bản 100% của tác giả bài báo gốc (`llama2_embedding/`, `bert_embedding/`, `roberta_embedding/`, `DownstreamModel.py`, `main.py`, `model_op*.py`). |
| [`reproduction/`](reproduction/) | Notebook tự chứa chạy tái hiện `LLMEmbed #15` trên Kaggle `GPU T4 ×2` (`llmembed_reproduce_r52.ipynb`, `README.md`). |
| [`llm2vec_extension/`](llm2vec_extension/) | Mã nguồn hướng mở rộng `LLM2Vec`: `run_llm2vec.py` (hỗ trợ đủ 5 tập `sst2/mr/agnews/r8/r52`), `llm2vec_r52.ipynb`, `requirements.txt`, `README.md`. |
| [`results/`](results/) | Minh chứng kết quả chạy thật trên Kaggle (`llmembed_fp16/*.json,*.csv` và `llm2vec_fp16/llm2vec_*_results.json` cho đủ 5/5 tập). |
| [`slides/`](slides/) | Mã nguồn slide thuyết trình LaTeX Beamer chủ đề Madrid Blue (`Nhom4_LLMEmbed_Madrid_Blue/`, biểu đồ 300 DPI) và gói nén Overleaf (`Nhom4_LLMEmbed_Madrid_Blue_Overleaf.zip`). |
| [`README.md`](README.md) | Tài liệu tổng quan, sơ đồ pipeline, hướng dẫn tái lập từng bước và tổng hợp kết quả 5/5 bộ dữ liệu. |

---

## 3. Sơ đồ Pipeline

### 3.1. Pipeline Bài báo gốc — `LLMEmbed #15` (`Cat + Co + Avg + Cat`, 3 Backbones)

```mermaid
flowchart TD
    IN["Văn bản đầu vào (Raw Text)"]

    subgraph FROZEN["Trích xuất đặc trưng đóng băng (3 Backbones, FP16)"]
        L["LLaMA-2-7B: 5 tầng cuối (32..28) + Mean Pool -> 5 x 4096"]
        B["BERT-large: pooler_output -> 1024"]
        R["RoBERTa-large: token đầu <s> -> 1024"]
    end

    IN --> L
    IN --> B
    IN --> R

    subgraph FUSION["Hợp nhất tĩnh #15: Cat + Co + Avg + Cat (~25.89M params)"]
        C["Nén 5 tầng LLaMA: 5 x Linear(4096->1024) + ReLU + Dropout(0.5)"]
        S["Xếp chồng 7 vector: X (7 x 1024)"]
        CO["Co-occurrence Pooling: P = 2*sigmoid(sigma * X*X^T) - 1 -> 49 chiều"]
        AVG["Trung bình 5 tầng LLaMA gốc: a = Mean(L) -> 4096 chiều"]
        CAT["Ghép nối: Concat(P, a) -> 4145 chiều"]
    end

    L --> C
    L --> AVG
    C --> S
    B --> S
    R --> S
    S --> CO
    CO --> CAT
    AVG --> CAT

    subgraph HEAD["Bộ phân loại (Trainable Classifier Head)"]
        MLP["MLP: 4145 -> 1024 -> 256 -> C"]
        LOSS["Cross-Entropy Loss -> y_hat"]
    end

    CAT --> MLP --> LOSS
```

### 3.2. Pipeline Hướng Mở rộng — `LLM2Vec` (1 Backbone Hai chiều `Mistral-7B`)

```mermaid
flowchart LR
    IN["Văn bản + Task Instruction"] --> M["Mistral-7B (is_causal=False, MNTP + Supervised LoRA, FP16)"]
    M --> P["Masked Mean Pooling + L2 Norm -> 4096-d (không cần Fusion)"]
    P --> LR["Nhánh 1: Logistic Regression (chuẩn MTEB)"]
    P --> MLP["Nhánh 2: MLP Head (4096 -> 1024 -> 256 -> C, 100 ep, 3 seeds)"]
    LR --> OUT["Dự đoán + Accuracy / Macro-F1 / Rare-Med-Freq F1"]
    MLP --> OUT
```

---

## 4. Hướng dẫn Cài đặt & Chạy lại từng bước (Reproducibility)

### Yêu cầu môi trường
- **Python:** `3.10` – `3.11`
- **Phần cứng:** GPU NVIDIA ≥ `16 GB VRAM` (khuyến nghị Kaggle `GPU T4 × 2` hoặc 1× RTX 3090 / A100)
- **HuggingFace Token:** cần `HF_TOKEN` đã đăng ký quyền truy cập `meta-llama/Llama-2-7b-hf` khi chạy tái hiện `LLMEmbed`.

### Bước 1 — Clone repository, cài thư viện & kiểm tra GPU

```bash
git clone https://github.com/ThanhNosaur/LLMEmbed.git
cd LLMEmbed
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux / macOS:      source .venv/bin/activate

pip install --upgrade pip
pip install -r llm2vec_extension/requirements.txt

# Kiểm tra PyTorch đã nhận GPU CUDA
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

### Bước 2 — Chạy tái hiện bài báo gốc `LLMEmbed #15`

- **Cách A (Notebook tự chứa trên Kaggle `GPU T4 × 2` — khuyến nghị):**
  Tải [`reproduction/llmembed_reproduce_r52.ipynb`](reproduction/llmembed_reproduce_r52.ipynb) lên Kaggle, bật **Internet: On**, thêm Secret `HF_TOKEN`, bấm **Save & Run All**.
- **Cách B (Chạy trực tiếp từ mã nguồn gốc của tác giả trong `LLMEmbed-ACL2024/`):**
  ```bash
  cd LLMEmbed-ACL2024
  # 1. Trích xuất đặc trưng từ 3 backbone đóng băng (LLaMA-2-7B, BERT-large, RoBERTa-large)
  python llama2_embedding/rep_extract.py
  python bert_embedding/rep_extract.py
  python roberta_embedding/rep_extract.py
  # 2. Huấn luyện bộ phân loại hợp nhất #15 (100 epochs, batch_size=1024, lr=1e-4)
  python main.py
  ```
  *(Chi tiết đường dẫn dữ liệu gốc xem tại [`LLMEmbed-ACL2024/README.md`](LLMEmbed-ACL2024/README.md).)*

### Bước 3 — Chạy hướng mở rộng `LLM2Vec` trên đủ 5/5 bộ dữ liệu

```bash
for ds in sst2 mr agnews r8 r52; do
  python llm2vec_extension/run_llm2vec.py \
    --dataset "$ds" \
    --precision fp16 \
    --epochs 100 \
    --seeds 42 43 44 \
    --output-dir "outputs/llm2vec_${ds}"
done
```
*(Trên Kaggle, có thể mở trực tiếp [`llm2vec_extension/llm2vec_r52.ipynb`](llm2vec_extension/llm2vec_r52.ipynb) với `GPU T4 × 2`.)*

### Bước 4 — Biên dịch Slide báo cáo trên Overleaf

Tải [`slides/Nhom4_LLMEmbed_Madrid_Blue_Overleaf.zip`](slides/Nhom4_LLMEmbed_Madrid_Blue_Overleaf.zip) lên [Overleaf](https://www.overleaf.com/) → chọn trình biên dịch `pdfLaTeX`, file chính `main.tex`, chế độ `Normal` → bấm **Recompile**.

---

## 5. Định dạng Dữ liệu Đầu vào & Đầu ra (Input / Output Format)

### Input Format & Task Instruction (`LLM2Vec`)
Các bộ dữ liệu được tải tự động qua HuggingFace `datasets` (`glue/sst2`, `imdb` chia 40k/10k seed 42 cho `MR`, `ag_news`) hoặc định dạng TextGCN chuẩn (`R8`, `R52`). Khi mã hóa với `LLM2Vec`, mỗi văn bản được gắn *instruction* theo đúng miền tác vụ:

| Dataset | Số mẫu (Train / Test) | Số lớp | Task Instruction trong `LLM2Vec` |
| :--- | :---: | :---: | :--- |
| **SST-2** | 67,349 / 872 | 2 | `Classify the sentiment of the given movie review as positive or negative:` |
| **MR** | 40,000 / 10,000 | 2 | `Classify the sentiment of the given movie review as positive or negative:` |
| **AGNews** | 120,000 / 7,600 | 4 | `Classify the given news article into one of the four topics (World, Sports, Business, Sci/Tech):` |
| **R8** | 5,485 / 2,189 | 8 | `Classify the given Reuters news article into its financial topic:` |
| **R52** | 6,532 / 2,568 | 52 | `Classify the given Reuters news article into its topic category:` |

### Output Format (lưu minh chứng tại `results/`)
- **Tái hiện `LLMEmbed #15` (`results/llmembed_fp16/`):** file `.csv` / `.json` ghi rõ `dataset`, `protocol`, `precision` (`fp16`), `epochs` (`100`), `seeds` (`42, 43, 44`), `accuracy_mean`, `accuracy_std`, `macro_f1_mean`, `best_epoch` và chi tiết từng seed.
- **Mở rộng `LLM2Vec` (`results/llm2vec_fp16/llm2vec_<dataset>_results.json`):** gồm cấu hình model, thời gian trích xuất, kết quả `logreg` (chuẩn MTEB) và `mlp_summary` (trung bình ± độ lệch chuẩn trên 3 seeds `42/43/44` cho `accuracy`, `macro_f1`, `rare_macro_f1`, `medium_macro_f1`, `frequent_macro_f1`).

---

## 6. Kết quả Thực nghiệm Chính (Đủ 5/5 Bộ Dữ liệu, FP16, 100 Epochs)

### 6.1. Tổng hợp Accuracy (%) — `LLMEmbed #15` vs `LLM2Vec`

| Bộ dữ liệu | Paper Table 2 (A100 FP16) | LLMEmbed `#15` (Tái hiện FP16) | LLM2Vec + LR (MTEB) | LLM2Vec + MLP (3 seeds) | Minh chứng |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **SST-2** (2 lớp) | 95.76% | 93.92% *(author)* | 95.18% | **95.49% ± 0.07%** | [JSON](results/llm2vec_fp16/llm2vec_sst2_results.json) |
| **MR** (40k/10k) | 95.49% | **95.95% ± 0.22%** | 95.35% | 95.46% ± 0.05% | [LLMEmbed](results/llmembed_fp16/mr_fp16_controlled.json) · [LLM2Vec](results/llm2vec_fp16/llm2vec_mr_results.json) |
| **AGNews** (4 lớp) | 95.83% | **94.81% ± 0.02%** | 93.24% | 94.46% ± 0.11% | [LLMEmbed](results/llmembed_fp16/agnews_fp16_ablation.csv) · [LLM2Vec](results/llm2vec_fp16/llm2vec_agnews_results.json) |
| **R8** (8 lớp) | 98.22% | 97.32% ± 0.03% | **97.85%** | 97.73% ± 0.13% | [LLMEmbed](results/llmembed_fp16/r8_fp16_ablation.csv) · [LLM2Vec](results/llm2vec_fp16/llm2vec_r8_results.json) |
| **R52** (52 lớp) | 95.68% | 93.22% ± 0.04% | 90.62% | **95.73% ± 0.06%** | [LLM2Vec](results/llm2vec_fp16/llm2vec_r52_results.json) |
| **Trung bình 5 tập** | **96.20%** | **95.04%** *(Δ = −1.16 pp)* | 94.45% | **95.77%** *(+0.73 pp vs tái hiện)* | — |

![So sánh 5 bộ dữ liệu](slides/Nhom4_LLMEmbed_Madrid_Blue/figures/chart_5datasets_overview.png)

### 6.2. Phân tích Chuyên sâu trên Tập Đuôi dài `R52` (52 lớp)

| Phương pháp trên `R52` (FP16, 100 epochs) | Accuracy | Macro-F1 | Rare F1 (`<10`) | Medium F1 (`10–49`) | Frequent F1 (`>=50`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `LLM2Vec` + LogisticRegression (MTEB) | 90.62% | 38.43% | 0.00% | 40.02% | 86.01% |
| `LLMEmbed #15` (tái hiện, 3 backbones) | 93.22% ± 0.04% | 49.85% | 0.00% | 68.54% | 90.34% |
| **`LLM2Vec + MLP` (1 backbone Mistral-7B)** | **95.73% ± 0.06%** | **76.64%** | **48.25%** | **90.99%** | **92.94%** |

![Phân tích chi tiết R52](slides/Nhom4_LLMEmbed_Madrid_Blue/figures/chart_llm2vec_r52.png)

### 6.3. Phân tích Nguyên nhân (WHY)
1. **Tái hiện bám sát bài báo gốc trên đủ 5/5 tập (FP16, 100 epochs):** Trung bình 5 tập đạt **95.04%** (chỉ lệch **−1.16 pp** so với A100 của tác giả); riêng `MR` đạt **95.95% ± 0.22%** (vượt mốc 95.49% của bài báo gốc `+0.46 pp`).
2. **Vì sao `LLM2Vec + MLP` vượt trội chỉ với 1 backbone thay vì 3?**
   - **Bidirectional Attention (`is_causal=False`) + MNTP + Supervised Contrastive Learning** giúp một mình `Mistral-7B` gom cụm ngữ nghĩa sắc nét theo cả hai chiều trái–phải mà không cần ghép thêm `BERT` + `RoBERTa` và ~25.89M tham số Fusion.
   - Trên dữ liệu mất cân bằng nặng như **`R52`** (18/52 lớp có ≤ 10 mẫu), `LLM2Vec + MLP` vượt `LLMEmbed #15` **+2.51 pp Accuracy**, **+26.79 pp Macro-F1**, và kéo **Rare F1** từ **0.00% → 48.25%**.
3. **2 lỗi cài đặt phát hiện trong mã nguồn gốc (`LLMEmbed-ACL2024/`):**
   - **Double-Softmax:** `DownstreamModel.py` đặt `nn.Softmax(dim=1)` trước `nn.CrossEntropyLoss()` trong `main.py`, làm bão hòa gradient.
   - **Unmasked Mean Pooling:** `llama2_embedding/rep_extract.py` lấy trung bình cả token `<pad>` khi pad cứng `max_length = 1024`, làm loãng đặc trưng ngữ nghĩa.

---

## 7. Tài liệu Tham khảo (References)

1. **Liu, C., Zhang, H., Zhao, K., Ju, X., & Yang, L. (2024).** *LLMEmbed: Rethinking Lightweight LLM's Genuine Function in Text Classification.* Proceedings of ACL 2024, Vol. 1, pp. 7994–8004.
2. **BehnamGhader, P., Adlakha, V., Mosbach, M., Bahdanau, D., Chapados, N., & Reddy, S. (2024).** *LLM2Vec: Large Language Models Are Secretly Powerful Text Encoders.* Conference on Language Modeling (COLM 2024).
3. **Sun, X., Li, X., Li, J., Wu, F., Guo, S., Zhang, T., & Wang, G. (2023).** *Text Classification via Large Language Models (CARP).* Findings of EMNLP 2023, pp. 8990–9005.
4. **Touvron, H., et al. (2023).** *Llama 2: Open Foundation and Fine-Tuned Chat Models.* arXiv:2307.09288.
5. **Jiang, A. Q., et al. (2023).** *Mistral 7B.* arXiv:2310.06825.
6. **Devlin, J., et al. (2019).** *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding.* NAACL-HLT 2019.
7. **Liu, Y., et al. (2019).** *RoBERTa: A Robustly Optimized BERT Pretraining Approach.* arXiv:1907.11692.
