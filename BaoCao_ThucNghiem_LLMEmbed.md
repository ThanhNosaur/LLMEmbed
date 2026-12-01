# Báo cáo Thực nghiệm LLMEmbed++ (`R52` FP16)

**Báo cáo thực nghiệm trọng tâm · Lưu hành nội bộ nhóm**

Tên tiếng Anh dự kiến: *When Does Adaptive Embedding Fusion Help? An Empirical Study of Frozen Models for Imbalanced Text Classification*

## Tóm tắt

Báo cáo tập trung vào thực nghiệm mạnh nhất của **LLMEmbed++** trên bộ dữ liệu phân loại văn bản mất cân bằng mạnh **R52** (52 lớp, theo split TextGCN), sử dụng cùng 100% bộ đặc trưng **FP16** trích xuất từ các mô hình đóng băng (`LLaMA-2-7B`, `BERT-large`, `RoBERTa-large`). Kết hợp đầu hợp nhất thích nghi **AG-CMF** (`Adaptive Gated Cross-Model Fusion`) với **Logit Adjustment (`τ=1`)** đạt **96,04% ± 0,13% Accuracy**, **80,24% Macro-F1** và **61,09% Rare F1** (nhóm lớp `<10` mẫu train) qua 3 seed (`42/43/44`), vượt `Baseline #15` cùng cache tới **+2,82 điểm % Accuracy**, **+30,39 điểm % Macro-F1** và **+61,09 điểm % Rare F1** (từ `0,00%` lên `61,09%`), đồng thời vượt mốc tham chiếu **95,68%** của bài báo gốc LLMEmbed (ACL 2024, Table 2).

> **Lưu ý lưu trữ:** Repository chỉ giữ lại hai thư mục kết quả trực tiếp phục vụ thực nghiệm tốt nhất trên `R52` FP16 (`r52_full_fp16_controls_v2` và `r52_full_fp16_la_v1`). Toàn bộ các lượt chạy đa tập dữ liệu trước đó (`SST-2`, `MR`, `AGNews`, `R8`, `Ohsumed`, NF4) vẫn được lưu nguyên vẹn trong lịch sử git (`fc5063c`, `f83d2b7`).

---

## 1. Thiết kế thực nghiệm có kiểm soát

- **Dữ liệu:** `R52` (TextGCN split: `6.532` mẫu train nguồn, `2.568` mẫu test, `52` lớp). Giao thức `controlled` tách ~10% dữ liệu train có phân tầng theo nhãn làm tập validation nội bộ để chọn checkpoint theo `val_accuracy`.
- **Đặc trưng đóng băng (FP16, dùng chung 100% cho cả 7 cấu hình):**
  - `LLaMA-2-7B` (FP16, 5 tầng cách quãng `16, 20, 24, 28, 32`) + `BERT-large` (FP16) + `RoBERTa-large` (FP16).
  - Prompt theo tác vụ (CoT-style prompt), chia đoạn chồng lấp (`overlapping chunking`) và lưu cache `float16` memmap cố định.
- **Huấn luyện:** 100 epoch, 3 seed (`42, 43, 44`) trên cùng split và cùng cache embedding.
- **Nhóm tần suất lớp** (chốt trước theo số mẫu train): `Rare (<10)`, `Medium (10–49)`, `Frequent (>=50)`.

### Các cấu hình đối chứng

| Cấu hình | Mô tả | Số tham số |
|---|---|---:|
| `exp4_ctrl_avgcat` | Đầu hợp nhất `Avg+Cat` (Table 1 #11 trong LLMEmbed) + Cross-Entropy | 6,96M |
| `exp3` | Đầu hợp nhất gốc `#15` (`Cat+Co+Avg+Cat`) + Cross-Entropy | 25,89M |
| `exp4_ctrl_weighted` | Đầu hợp nhất gốc `#15` + Class-Weighted Cross-Entropy | 25,89M |
| `exp4_ctrl_mlp` | Matched MLP (khớp số tham số với AG-CMF) + Cross-Entropy | 29,02M |
| `exp4` | **AG-CMF** (Projection + Cross-Model Self-Attention + Gating + Hadamard) + Cross-Entropy | 29,02M |
| `exp4_ctrl_mlp_la` | Matched MLP + **Logit Adjustment (`τ=1`)** | 29,02M |
| **`exp4_la`** | **AG-CMF + Logit Adjustment (`τ=1`)** | **29,02M** |

---

## 2. Kết quả trên `R52` (FP16, 100 epochs, seeds `42/43/44`)

Nguồn số liệu: [r52_full_fp16_controls_v2/run_manifest.json](kaggle_experiment/reports/r52_full_fp16_controls_v2/run_manifest.json) và [r52_full_fp16_la_v1/run_manifest.json](kaggle_experiment/reports/r52_full_fp16_la_v1/run_manifest.json).

| Cấu hình | Tham số | Accuracy (%) | Macro-F1 (%) | Rare F1 (`<10`) | Medium F1 (`10–49`) | Frequent F1 (`>=50`) |
|---|---:|---:|---:|---:|---:|---:|
| `exp4_ctrl_avgcat` (Table 1 #11 `Avg+Cat`) | 6,96M | 91,91 ± 0,08 | 42,54 | 0,00 | 52,75 | 87,62 |
| `exp3` (Baseline #15) | 25,89M | 93,22 ± 0,04 | 49,85 | 0,00 | 68,54 | 90,34 |
| `exp4_ctrl_weighted` (#15 + Weighted Loss) | 25,89M | 91,43 ± 0,38 | 74,09 | 54,35 | 83,41 | 86,61 |
| `exp4_ctrl_mlp` (Matched MLP + CE) | 29,02M | 95,56 ± 0,04 | 72,77 | 39,09 | 89,59 | 92,47 |
| `exp4` (AG-CMF + CE) | 29,02M | 95,81 ± 0,21 | 76,94 | 50,72 | **90,43** | 91,53 |
| `exp4_ctrl_mlp_la` (Matched MLP + LA τ=1) | 29,02M | 95,99 ± 0,17 | 79,08 | 58,27 | 88,54 | **92,96** |
| **`exp4_la` (AG-CMF + LA τ=1)** | 29,02M | **96,04 ± 0,13** | **80,24** | **61,09** | 89,17 | 92,60 |

---

## 3. Phân tích chính

1. **Nút thắt lớp hiếm ở các đầu trộn tĩnh:** Trên cùng bộ embedding FP16, cả `Avg+Cat` (#11) và `Baseline #15` đều sụp hoàn toàn ở nhóm lớp hiếm (`Rare F1 = 0,00%`). Dùng `Class-Weighted Loss` cứu được lớp hiếm (`54,35%`) nhưng đánh đổi nặng `Accuracy` (`93,22%` → `91,43%`, giảm `-1,79` điểm %).
2. **Tách bạch đóng góp 2×2 (`{AG-CMF, Matched MLP} × {CE, LA τ=1}`):**
   - Dưới hàm mất mát `CE` tiêu chuẩn, `AG-CMF` vượt `Matched MLP` cùng số tham số (`29,02M`) ở cả `Accuracy` (`+0,25` điểm %), `Macro-F1` (`+4,17` điểm %) và `Rare F1` (`+11,63` điểm %).
   - Khi kết hợp **Logit Adjustment (`τ=1`)**, cả hai kiến trúc đều cải thiện rõ rệt, và **`AG-CMF + LA`** tiếp tục dẫn đầu với **`96,04%` Accuracy**, **`80,24%` Macro-F1** (`+1,16` điểm % so với `Matched MLP + LA`) và **`61,09%` Rare F1** (`+2,82` điểm % so với `Matched MLP + LA`).
3. **Đối chiếu bài báo gốc:** Trong [LLMEmbed (ACL 2024, Table 2)](https://aclanthology.org/2024.acl-long.433.pdf), cấu hình tốt nhất `#15` (trên A100 FP16) đạt **`95,68%`** Accuracy trên R52. `AG-CMF + LA (τ=1)` đạt **`96,04%`** (`+0,36` điểm %; lưu ý khác phần cứng, giao thức validation và split tiền xử lý nên hai con số mang tính đối chiếu tham khảo).

---

## 4. Nguồn số liệu & mã nguồn

- Báo cáo tổng hợp & manifest: [kaggle_experiment/reports/README.md](kaggle_experiment/reports/README.md)
- Kết quả đối chứng CE/Weighted: [r52_full_fp16_controls_v2/run_manifest.json](kaggle_experiment/reports/r52_full_fp16_controls_v2/run_manifest.json)
- Kết quả Logit Adjustment (`τ=1`): [r52_full_fp16_la_v1/run_manifest.json](kaggle_experiment/reports/r52_full_fp16_la_v1/run_manifest.json)
- Mã nguồn cốt lõi: [run.py](kaggle_experiment/llmembed/run.py), [models.py](kaggle_experiment/llmembed/models.py), [train.py](kaggle_experiment/llmembed/train.py)
