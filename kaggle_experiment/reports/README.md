# Kết quả Thực nghiệm (`R52` — FP16, 100 epochs, seeds `42/43/44`)

Thư mục này chỉ lưu kết quả cho **2 đối tượng so sánh chính** trên cùng bộ embedding FP16 của **`R52`** (52 lớp, TextGCN split):
1. **Baseline gốc `#15`** ([`r52_full_fp16_controls_v2/run_manifest.json`](r52_full_fp16_controls_v2/run_manifest.json))
2. **1 thực nghiệm cải tiến duy nhất: `AG-CMF + Logit Adjustment (τ=1)`** ([`r52_full_fp16_la_v1/run_manifest.json`](r52_full_fp16_la_v1/run_manifest.json))

| Cấu hình | Tham số | Accuracy | Macro-F1 | Rare F1 (`<10`) | Medium F1 (`10–49`) | Frequent F1 (`>=50`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Baseline gốc `#15`** (`exp3`) | 25.89M | 93.22% ± 0.04% | 49.85% | 0.00% | 68.54% | 90.34% |
| **`AG-CMF + Logit Adjustment (τ=1)`** (`exp4_la`) | 29.02M | **96.04% ± 0.13%** | **80.24%** | **61.09%** | **89.17%** | **92.60%** |

> *Ghi chú:* Các file `metrics.csv` / `ablation.csv` trong hai thư mục trên vẫn giữ nguyên vẹn bản ghi đầy đủ (bao gồm các đối chứng phụ trên cùng cache FP16) để đảm bảo tính kiểm chứng. Toàn bộ các lượt chạy đa tập dữ liệu trước đó vẫn được lưu trong lịch sử git (`fc5063c`, `f83d2b7`).
