# Báo cáo Thực nghiệm: Tái lập LLMEmbed (ACL 2024) & Tích hợp Logit Adjustment (ICLR 2021)

## Tóm tắt

Báo cáo trình bày hai nội dung trọng tâm trên bộ dữ liệu phân loại đa lớp mất cân bằng mạnh **`R52`** (52 lớp, TextGCN split, độ chính xác **FP16**):
1. **Tái lập bài báo gốc LLMEmbed (Liu et al., ACL 2024):** chạy lại các đầu hợp nhất đặc trưng gốc `#11 (Avg+Cat)` và `#15 (Cat+Co+Avg+Cat)` trên đặc trưng đóng băng từ `LLaMA-2-7B`, `BERT-large` và `RoBERTa-large`.
2. **Thử nghiệm tích hợp 1 phương pháp mới từ bài báo liên quan:** áp dụng nguyên bản **Logit Adjustment ($\tau = 1.0$)** từ **Menon et al. (ICLR 2021)** (*"Long-Tail Learning via Logit Adjustment"*) kết hợp đầu hợp nhất thích nghi **AG-CMF** (và đối chứng 2×2 với **Matched MLP** cùng số tham số `29,02M`) trên **cùng 100% cache embedding FP16**.

Kết quả cho thấy **`AG-CMF + Logit Adjustment (τ=1)`** đạt **96,04% ± 0,13% Accuracy**, **80,24% Macro-F1** và **61,09% Rare F1** (nhóm lớp `<10` mẫu train) qua 3 seed (`42/43/44`), vượt `Baseline #15` cùng cache **+2,82 điểm % Accuracy**, **+30,39 điểm % Macro-F1**, kéo **Rare F1 từ 0,00% lên 61,09%**, đồng thời vượt mốc tham chiếu **95,68%** của bài báo gốc LLMEmbed (ACL 2024, Table 2).

---

## 1. Thiết kế thực nghiệm có kiểm soát

- **Dữ liệu:** `R52` (TextGCN split: `6.532` mẫu train nguồn, `2.568` mẫu test, `52` lớp, trong đó có `18` lớp cực hiếm `<10` mẫu train). Giao thức `controlled` tách ~10% tập train phân tầng theo nhãn làm validation nội bộ để chọn checkpoint theo `val_accuracy`.
- **Đặc trưng đóng băng (FP16, dùng chung 100% cho cả 7 cấu hình):** `LLaMA-2-7B` (FP16, 5 tầng `16, 20, 24, 28, 32`) + `BERT-large` (FP16) + `RoBERTa-large` (FP16), lưu cache `float16` memmap cố định.
- **Huấn luyện:** 100 epoch, 3 seed (`42, 43, 44`), giữ nguyên toàn bộ siêu tham số huấn luyện giữa các cấu hình.
- **Nhóm tần suất lớp** (chốt trước theo số mẫu train): `Rare (<10)`, `Medium (10–49)`, `Frequent (>=50)`.

---

## 2. Phương pháp tích hợp từ bài báo liên quan: Logit Adjustment (Menon et al., ICLR 2021)

Trong bài toán phân loại đa lớp mất cân bằng như `R52`, hàm mất mát `Cross-Entropy` chuẩn có xu hướng thiên vị các lớp nhiều mẫu, khiến các đầu hợp nhất tĩnh của LLMEmbed gốc (`#11`, `#15`) sụp hoàn toàn ở nhóm lớp hiếm (`Rare F1 = 0,00%`).

Chúng tôi tích hợp **nguyên bản** phương pháp **training-time Logit Adjustment** (Menon et al., ICLR 2021) với siêu tham số mặc định $\tau = 1.0$ (không tinh chỉnh $\tau$):

$$\mathcal{L}_{\text{LA}}(y, f(x)) = \text{CrossEntropy}\!\left(f(x) + \tau \log \pi,\, y\right), \quad \pi_c = \frac{N_c}{N}$$

- $\pi_c$ là tần suất tương đối của lớp $c$ trên tập huấn luyện ([`train.py`](kaggle_experiment/llmembed/train.py#L73-L77)).
- Trong lúc huấn luyện, cộng trực tiếp $\tau \log \pi$ vào logits trước `CrossEntropyLoss` ([`train.py`](kaggle_experiment/llmembed/train.py#L183-L184)).
- Trong lúc đánh giá/suy luận (`val`/`test`), dùng thẳng `argmax(logits)` chuẩn, không thay đổi quy tắc dự đoán.

Để tách bạch tác động của **kiến trúc đầu trộn** và **hàm mất mát Logit Adjustment**, chúng tôi thiết kế đối chứng 2×2 trên cùng cache FP16: `{Matched MLP, AG-CMF} × {CE, LA (τ=1)}` (cùng `29,02M` tham số), đồng thời so với 2 đầu gốc của LLMEmbed (`#11`, `#15`) và `#15 + Class-Weighted Loss`.

---

## 3. Kết quả thực nghiệm trên `R52` (FP16, 100 epochs, seeds `42/43/44`)

Nguồn số liệu: [r52_full_fp16_controls_v2/run_manifest.json](kaggle_experiment/reports/r52_full_fp16_controls_v2/run_manifest.json) và [r52_full_fp16_la_v1/run_manifest.json](kaggle_experiment/reports/r52_full_fp16_la_v1/run_manifest.json).

| Nhóm | Cấu hình | Tham số | Accuracy (%) | Macro-F1 (%) | Rare F1 (`<10`) | Medium F1 (`10–49`) | Frequent F1 (`>=50`) |
|---|---|---:|---:|---:|---:|---:|---:|
| Tái lập LLMEmbed | `exp4_ctrl_avgcat` (Table 1 #11 `Avg+Cat`) | 6,96M | 91,91 ± 0,08 | 42,54 | 0,00 | 52,75 | 87,62 |
| Tái lập LLMEmbed | `exp3` (Baseline gốc `#15`) | 25,89M | 93,22 ± 0,04 | 49,85 | 0,00 | 68,54 | 90,34 |
| Đối chứng loss | `exp4_ctrl_weighted` (`#15` + Weighted Loss) | 25,89M | 91,43 ± 0,38 | 74,09 | 54,35 | 83,41 | 86,61 |
| Đối chứng kiến trúc | `exp4_ctrl_mlp` (Matched MLP + CE) | 29,02M | 95,56 ± 0,04 | 72,77 | 39,09 | 89,59 | 92,47 |
| Đối chứng kiến trúc | `exp4` (AG-CMF + CE) | 29,02M | 95,81 ± 0,21 | 76,94 | 50,72 | **90,43** | 91,53 |
| + Logit Adjustment | `exp4_ctrl_mlp_la` (Matched MLP + LA `τ=1`) | 29,02M | 95,99 ± 0,17 | 79,08 | 58,27 | 88,54 | **92,96** |
| **+ Logit Adjustment** | **`exp4_la` (AG-CMF + LA `τ=1`)** | **29,02M** | **96,04 ± 0,13** | **80,24** | **61,09** | 89,17 | 92,60 |

---

## 4. Phân tích kết quả

1. **Hạn chế của LLMEmbed gốc trên dữ liệu lệch phân bố:** Trên cùng bộ embedding FP16, cả `Avg+Cat` (#11) và `Baseline #15` đều đạt `Rare F1 = 0,00%`. Dùng `Class-Weighted Loss` truyền thống cứu được lớp hiếm (`54,35%`) nhưng làm tụt `Accuracy` từ `93,22%` xuống `91,43%` (`-1,79` điểm %).
2. **Hiệu quả rõ rệt của Logit Adjustment (ICLR 2021):** Áp dụng nguyên bản `LA (τ=1)` cải thiện mạnh cả hai kiến trúc mà không đánh đổi `Accuracy`:
   - `Matched MLP`: `95,56%` → `95,99%` Acc (`+0,43` điểm %), `72,77%` → `79,08%` Macro-F1 (`+6,31` điểm %), `39,09%` → `58,27%` Rare F1 (`+19,18` điểm %).
   - `AG-CMF`: `95,81%` → **`96,04%`** Acc (`+0,23` điểm %), `76,94%` → **`80,24%`** Macro-F1 (`+3,30` điểm %), `50,72%` → **`61,09%`** Rare F1 (`+10,37` điểm %).
3. **Giá trị bổ trợ của `AG-CMF` so với `Matched MLP` cùng tham số (`29,02M`):** Ngay cả khi cùng áp dụng `LA (τ=1)`, `AG-CMF + LA` vẫn vượt `Matched MLP + LA` thêm **`+1,16` điểm % Macro-F1** và **`+2,82` điểm % Rare F1**.
4. **Đối chiếu bài báo gốc:** Trong [LLMEmbed (ACL 2024, Table 2)](https://aclanthology.org/2024.acl-long.433.pdf), cấu hình tốt nhất `#15` (trên A100 FP16) đạt **`95,68%`** Accuracy trên R52. Cấu hình **`AG-CMF + LA (τ=1)`** đạt **`96,04%`** (`+0,36` điểm %; lưu ý khác phần cứng/giao thức nên hai con số dùng để tham khảo đối chiếu).

---

## 5. Tài liệu tham khảo & nguồn mã nguồn

1. **Liu, C., et al. (2024).** *LLMEmbed: Rethinking Lightweight LLM's Genuine Function in Text Classification.* ACL 2024. [PDF](https://aclanthology.org/2024.acl-long.433.pdf)
2. **Menon, A. K., Jayasumana, S., Rawat, A. S., Jain, H., Veit, A., & Kumar, S. (2021).** *Long-Tail Learning via Logit Adjustment.* ICLR 2021. [arXiv:2007.07314](https://arxiv.org/abs/2007.07314)
3. **Số liệu & mã nguồn trong repo:** [kaggle_experiment/reports/README.md](kaggle_experiment/reports/README.md), [run.py](kaggle_experiment/llmembed/run.py), [models.py](kaggle_experiment/llmembed/models.py), [train.py](kaggle_experiment/llmembed/train.py).
