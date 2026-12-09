# Tái hiện Bài báo gốc — LLMEmbed (`#15: Cat+Co+Avg+Cat`)

Thư mục này cung cấp notebook tự chứa để tái hiện **LLMEmbed (Liu et al., ACL 2024)** trên Kaggle GPU (`Tesla T4 × 2`, `FP16`, `100 epochs`, `3 seeds 42/43/44`).

## Cách chạy trên Kaggle

1. Tải [`llmembed_reproduce_r52.ipynb`](llmembed_reproduce_r52.ipynb) lên Kaggle Notebooks.
2. Cấu hình:
   - **Accelerator:** `GPU T4 x2`
   - **Internet:** `On`
   - **Secrets:** thêm `HF_TOKEN` (tài khoản HuggingFace đã được cấp quyền `meta-llama/Llama-2-7b-hf`).
3. Bấm **Save & Run All**.

## Giao thức thực nghiệm
- **Kiến trúc:** giữ nguyên 100% chiến lược hợp nhất tối ưu `#15` (`Cat + Co + Avg + Cat`, $\sigma = 0.1$, ~25.89M tham số) với 3 backbone đóng băng `LLaMA-2-7B` (5 tầng cuối `32..28`) + `BERT-large` + `RoBERTa-large`.
- **Siêu tham số:** `FP16`, `100 epochs`, `batch_size = 1024`, `lr = 1e-4`, `AdamW(weight_decay=0.01)`, `CosineAnnealingLR`, tách 10% validation phân tầng (`seed = 42`), báo cáo trung bình ± độ lệch chuẩn trên 3 seeds `42/43/44`.
- **Minh chứng kết quả:** xem tại [`../results/llmembed_fp16/`](../results/llmembed_fp16/).
