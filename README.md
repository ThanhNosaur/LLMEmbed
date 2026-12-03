# LLMEmbed: Tái lập Baseline Gốc, So sánh LLM2Vec & Chạy trên Dữ liệu Mới

Repository này lưu trữ **mã nguồn gốc 100% của bài báo LLMEmbed (Liu et al., ACL 2024)** cùng các kịch bản thực nghiệm gọn nhẹ trên Kaggle:

1. **Mã nguồn gốc 100% của tác giả ([`LLMEmbed-ACL2024/`](LLMEmbed-ACL2024/))**: giữ nguyên toàn bộ code gốc để chạy lại baseline theo đúng cài đặt của bài báo.
2. **Thử nghiệm 1 bài báo khác nguyên bản trên cùng tập `R52` ([`kaggle_experiment/llm2vec_r52.ipynb`](kaggle_experiment/llm2vec_r52.ipynb))**: chạy nguyên bản **LLM2Vec** (BehnamGhader et al., *COLM 2024*, `McGill-NLP/LLM2Vec-Mistral-7B-Instruct-v2-mntp-supervised`, công khai không cần `HF_TOKEN`) trên đúng split TextGCN của **`R52`** để so sánh trực tiếp với LLMEmbed.
3. **Chạy lại 100% bài gốc trên dữ liệu mới ([`kaggle_experiment/llmembed_author_ohsumed.ipynb`](kaggle_experiment/llmembed_author_ohsumed.ipynb))**: chạy nguyên cấu hình gốc `exp0` (`#15 Cat+Co+Avg+Cat`, `Llama-2-7b-chat-hf`, `--protocol author`, FP16, 100 epochs) trên tập dữ liệu y khoa **`Ohsumed`** (`23` lớp — không có trong bài báo gốc ACL 2024).
4. **Cải tiến trực tiếp trên `R52` ([`kaggle_experiment/llmembed_plusplus.ipynb`](kaggle_experiment/llmembed_plusplus.ipynb))**: tích hợp **AG-CMF + Logit Adjustment ($\tau = 1.0$, Menon et al., ICLR 2021)** trên cùng bộ embedding FP16 của **`R52`**.

---

## Kết quả So sánh trên `R52` (FP16, 100 epochs, 3 seeds `42/43/44`)

| Cấu hình | Bài báo nguồn | Accuracy | Macro-F1 | Rare F1 (`<10`) | Medium F1 (`10–49`) | Frequent F1 (`>=50`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **LLM2Vec + LogisticRegression** | BehnamGhader et al., COLM 2024 *(chuẩn MTEB)* | 90.62% | 38.43% | 0.00% | 40.02% | 86.01% |
| **Baseline gốc `#15`** (`LLMEmbed`) | Liu et al., ACL 2024 *(cùng split FP16)* | 93.22% ± 0.04% | 49.85% | 0.00% | 68.54% | 90.34% |
| **LLM2Vec + MLP (3 seeds)** | BehnamGhader et al., COLM 2024 *(`Mistral-7B`)* | 95.73% ± 0.06% | 76.64% | 48.25% | **90.99%** | **92.94%** |
| **Cải tiến: `AG-CMF + Logit Adjustment (τ=1)`** | LLMEmbed++ + Menon et al., ICLR 2021 | **96.04% ± 0.13%** | **80.24%** | **61.09%** | 89.17% | 92.60% |

- **Đối chiếu bài báo gốc (LLMEmbed, ACL 2024, Table 2, `#15` trên A100 FP16):** `95.68%` Accuracy trên `R52`.
  - **LLM2Vec + MLP (COLM 2024)** đạt **`95.73%`** (`+2.51 pp` so với tái lập `#15`, `+0.05 pp` so với Table 2 bài gốc) chỉ với 1 backbone `Mistral-7B` hai chiều.
  - **`AG-CMF + Logit Adjustment (τ=1)`** đạt cao nhất toàn bảng với **`96.04%` Accuracy** (`+2.82 pp` so với `#15`, `+0.31 pp` so với `LLM2Vec + MLP`), **`80.24%` Macro-F1** (`+3.60 pp` so với `LLM2Vec + MLP`) và **`61.09%` Rare F1** (`+12.84 pp` so với `LLM2Vec + MLP`).

### Mở rộng trên Dữ liệu Mới: `Ohsumed` (23 lớp y khoa — không có trong bài báo gốc, FP16, 100 epochs)

| Cấu hình | Bài báo nguồn | Accuracy | Macro-F1 | Rare F1 (`<10`) | Medium F1 (`10–49`) | Frequent F1 (`>=50`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **LLMEmbed 100% gốc (`exp0`, `author`, seed 42)** | Liu et al., ACL 2024 *(đúng công thức gốc)* | 43.26% | 12.65% | 0.00% | 0.00% | 18.18% |
| **LLM2Vec + LogisticRegression** | BehnamGhader et al., COLM 2024 *(chuẩn MTEB)* | 68.02% | 48.56% | 0.00% | 19.89% | 62.35% |
| **Baseline `#15` (`controlled`, 3 seeds)** | Liu et al., ACL 2024 *(bỏ double-softmax)* | 69.83% ± 0.56% | 58.08% | 0.00% | 48.37% | 66.48% |
| **Cải tiến: `AG-CMF + CE`** (`LLMEmbed++`, 3 seeds) | LLMEmbed++ *(cùng split FP16)* | 72.58% ± 0.59% | **65.70%** | **9.89%** | **62.69%** | 70.83% |
| **LLM2Vec + MLP (3 seeds)** | BehnamGhader et al., COLM 2024 *(`Mistral-7B`)* | **73.07% ± 0.14%** | 65.18% | 0.00% | 61.89% | **71.06%** |

- Trên tập y khoa mới **`Ohsumed`**, chạy 100% đúng mã gốc (`--protocol author`) chỉ đạt **`43.26%` Acc / `12.65%` Macro-F1** do `DownstreamModel.py` gốc đặt `Softmax` ngay trước `CrossEntropyLoss` (gây triệt tiêu gradient trên bài toán 23 lớp lệch phân bố) kết hợp mean pooling gồm padding `1024` token. Khi sửa giao thức `controlled`, `#15` tăng lên **`69.83%`**, **`AG-CMF`** đạt **`72.58%` Acc / `65.70%` Macro-F1** (bắt được lớp hiếm `9.89%`), và **LLM2Vec + MLP (COLM 2024)** đạt cao nhất về Accuracy với **`73.07%`**.

---

## Sơ đồ Pipeline

### 1. Bài báo gốc — LLMEmbed (Liu et al., ACL 2024, `#15`)

```mermaid
flowchart TD
    IN["Văn bản đầu vào (Raw Text, đơn đoạn)"]

    subgraph FROZEN["Trích xuất đặc trưng đóng băng (Frozen Backbones)"]
        L["LLaMA-2-7B: 5 tầng cuối liên tiếp (32, 31, 30, 29, 28) + Mean Pool -> 5 x 4096"]
        B["BERT-large: pooler_output -> 1024"]
        R["RoBERTa-large: token đầu -> 1024"]
    end

    IN --> L
    IN --> B
    IN --> R

    subgraph FUSION["Hợp nhất tĩnh #15: Cat + Co + Avg + Cat (25.89M params)"]
        C["Nén 5 tầng LLaMA: 5 x Linear(4096->1024) + ReLU + Dropout(0.5)"]
        S["Xếp chồng 7 vector: X (7 x 1024)"]
        CO["Tương quan tĩnh: P = 2*sigmoid(sigma * X*X^T) - 1 -> 49 chiều"]
        AVG["Trung bình 5 tầng LLaMA gốc: a = Mean(L) -> 4096 chiều"]
        CAT["Ghép nối tĩnh: Concat(P, a) -> 4145 chiều"]
    end

    L --> C
    L --> AVG
    C --> S
    B --> S
    R --> S
    S --> CO
    CO --> CAT
    AVG --> CAT

    subgraph HEAD["Phân loại & Huấn luyện tiêu chuẩn"]
        MLP["MLP: 4145 -> 1024 -> 256 -> C (52 lớp)"]
        LOSS["Cross-Entropy Loss chuẩn"]
        OUT["Dự đoán lớp y_hat"]
    end

    CAT --> MLP --> LOSS
    MLP --> OUT
```

### 2. Bài báo đối chiếu — LLM2Vec (BehnamGhader et al., COLM 2024)

```mermaid
flowchart TD
    IN3["Văn bản đầu vào + Task Instruction"]

    subgraph CONVERT["Biến đổi Decoder LLM thành Text Encoder (chính chủ McGill-NLP)"]
        BI["1. Bật Bidirectional Attention (is_causal = False) trên Mistral-7B-Instruct-v2"]
        MNTP["2. Base MNTP: McGill-NLP/LLM2Vec-Mistral-7B-Instruct-v2-mntp"]
        SUP["3. Merge LoRA Supervised Contrastive: ...-mntp-supervised"]
    end

    IN3 --> BI --> MNTP --> SUP

    subgraph POOL3["Trích xuất Vector Biểu diễn (Frozen FP16)"]
        HID["Last Hidden State (max_length = 512) -> seq_len x 4096"]
        MEAN["Masked Mean Pooling theo token -> 4096 chiều"]
        NORM["L2 Normalization -> Vector câu e (4096 chiều)"]
    end

    SUP --> HID --> MEAN --> NORM

    subgraph CLF3["Phân loại trên R52 (52 lớp)"]
        LR["Nhánh A (Chuẩn MTEB): LogisticRegression -> 90.62% Acc / 38.43% Macro-F1"]
        MLP3["Nhánh B (Controlled 3 seeds): MLP 4096 -> 1024 -> 256 -> 52 -> 95.73% Acc / 76.64% Macro-F1"]
    end

    NORM --> LR
    NORM --> MLP3
```

### 3. Bản cải tiến — LLMEmbed++ (`AG-CMF + Logit Adjustment τ=1`)

```mermaid
flowchart TD
    IN["Văn bản đầu vào + Task Prompt + Chia đoạn trượt (256 tokens, overlap 32)"]

    subgraph FROZEN2["Trích xuất đặc trưng đóng băng FP16 (Frozen Backbones)"]
        L2["LLaMA-2-7B: 5 tầng cách quãng (32, 28, 24, 20, 16) + Anchor/Cosine Pool -> chunks x 5 x 4096"]
        B2["BERT-large (theo từng đoạn) -> chunks x 1024"]
        R2["RoBERTa-large (theo từng đoạn) -> chunks x 1024"]
    end

    IN --> L2
    IN --> B2
    IN --> R2

    subgraph CHUNK["Gộp đoạn học được (Learned ChunkPool)"]
        PL["ChunkPool LLaMA (vị trí tương đối + attention) -> 5 x 4096"]
        PB["ChunkPool BERT -> 1024"]
        PR["ChunkPool RoBERTa -> 1024"]
    end

    L2 --> PL
    B2 --> PB
    R2 --> PR

    subgraph AGCMF["Hợp nhất thích nghi AG-CMF (29.02M params)"]
        PROJ["7 phép chiếu riêng: Linear -> GELU -> LayerNorm -> X (7 x 1024)"]
        MHA["Multi-Head Self-Attention (8 heads) + Residual + LayerNorm"]
        GATE["Adaptive Softmax Gate -> pooled (1024 chiều)"]
        HAD["Tương tác Hadamard: tanh(2*sigma * Mean_LLM * Mean_Enc) -> 1024 chiều"]
        CAT2["Ghép nối: Concat(pooled, interaction) -> 2048 chiều"]
    end

    PL --> PROJ
    PB --> PROJ
    PR --> PROJ
    PROJ --> MHA
    MHA --> GATE
    MHA --> HAD
    GATE --> CAT2
    HAD --> CAT2

    subgraph LAHEAD["Phân loại & Logit Adjustment (Menon et al., ICLR 2021)"]
        MLP2["MLP: 2048 -> 512 -> C (52 lớp) -> logits"]
        LALOSS["Train: CrossEntropy(logits + tau*log(pi), y) với tau = 1.0"]
        OUT2["Inference: argmax(logits) -> y_hat"]
    end

    CAT2 --> MLP2
    MLP2 --> LALOSS
    MLP2 --> OUT2
```

---

## Cấu trúc Thư mục

```text
LLMEmbed/
├── README.md                                  # Tài liệu tổng quan dự án
├── LLMEmbed - Rethinking Lightweight ...pdf   # Bài báo gốc LLMEmbed (ACL 2024)
├── LLMEmbed-ACL2024/                          # Mã nguồn gốc 100% của nhóm tác giả (ACL 2024)
└── kaggle_experiment/                         # Mã nguồn & notebook chạy trên Kaggle
    ├── README.md                              # Hướng dẫn chạy trên Kaggle & CLI
    ├── requirements.txt                       # Thư viện phụ thuộc
    ├── llm2vec_r52.py                         # Script chạy nguyên bản LLM2Vec (COLM 2024) trên R52 / Ohsumed
    ├── llm2vec_r52.ipynb                      # Notebook Kaggle chạy LLM2Vec trên R52 (không cần HF_TOKEN)
    ├── llm2vec_ohsumed.ipynb                  # Notebook Kaggle chạy LLM2Vec trên dữ liệu mới Ohsumed
    ├── llmembed_author_ohsumed.ipynb          # Notebook Kaggle chạy 100% LLMEmbed gốc trên Ohsumed
    ├── llmembed_plusplus.ipynb                # Notebook Kaggle chạy AG-CMF + Logit Adjustment
    ├── make_plusplus_notebook.py              # Script đóng gói notebook độc lập
    ├── llmembed/                              # Package Python (data, features, models, train, report, run)
    └── tests/test_experiments.py              # Unit tests
```

---

## Hướng dẫn Chạy Nhanh trên Kaggle (`GPU T4 ×2`, `Internet: On`)

1. **Chạy nguyên bản LLM2Vec (COLM 2024) trên `R52`:** tải [`kaggle_experiment/llm2vec_r52.ipynb`](kaggle_experiment/llm2vec_r52.ipynb) lên Kaggle và nhấn **Run All** *(không cần `HF_TOKEN`)*.
2. **Chạy lại 100% bài gốc LLMEmbed trên dữ liệu mới `Ohsumed`:** tải [`kaggle_experiment/llmembed_author_ohsumed.ipynb`](kaggle_experiment/llmembed_author_ohsumed.ipynb) lên Kaggle, thêm `HF_TOKEN` trong **Kaggle Secrets** và nhấn **Run All**.
3. **Chạy lại Baseline theo đúng code gốc của tác giả (`LLMEmbed-ACL2024/`):** xem hướng dẫn tại [`LLMEmbed-ACL2024/README.md`](LLMEmbed-ACL2024/README.md).

---

## Tài liệu Tham khảo

1. **Liu, C., et al. (2024).** *LLMEmbed: Rethinking Lightweight LLM's Genuine Function in Text Classification.* ACL 2024. [PDF](https://aclanthology.org/2024.acl-long.433.pdf)
2. **BehnamGhader, P., et al. (2024).** *LLM2Vec: Large Language Models Are Secretly Powerful Text Encoders.* COLM 2024. [arXiv:2404.05961](https://arxiv.org/abs/2404.05961)
3. **Menon, A. K., et al. (2021).** *Long-Tail Learning via Logit Adjustment.* ICLR 2021. [arXiv:2007.07314](https://arxiv.org/abs/2007.07314)
