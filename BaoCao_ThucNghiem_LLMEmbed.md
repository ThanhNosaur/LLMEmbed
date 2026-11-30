# Khi nào hợp nhất embedding thích nghi có ích?

**Bản nháp báo cáo thực nghiệm LLMEmbed++ · 19/11/2026 · Lưu hành nội bộ nhóm**

Tên tiếng Anh dự kiến: *When Does Adaptive Embedding Fusion Help? An Empirical Study of Frozen Models for Text Classification*

## Tóm tắt

Nhóm khảo sát cách chọn tầng ẩn, trích xuất embedding bằng prompt, chia đoạn và hợp nhất đặc trưng từ các mô hình đóng băng. Báo cáo tổng hợp **105 lượt chạy** theo giao thức có kiểm soát trên Kaggle, gồm 5 bộ dữ liệu, 7 cấu hình và 3 seed. Phát hiện nổi bật nằm ở **R52**. Khi dùng cùng đặc trưng trích xuất, thay bộ hợp nhất cơ sở bằng bộ hợp nhất thích nghi làm accuracy tăng từ **89,82% lên 95,61%** và macro-F1 tăng từ **31,74% lên 74,41%**. Hiệu quả nhỏ hơn trên R8 và accuracy giảm trên SST-2, IMDb và AGNews. Kết quả R52 là cơ sở để kiểm tra tiếp khả năng nhận diện các lớp ít mẫu.

## 1. Thiết kế thực nghiệm

### Dữ liệu và giao thức

| Bộ dữ liệu | Train nguồn | Tập đánh giá | Nguồn và cách chia |
|---|---:|---:|---|
| SST-2 | 67.349 | 872 | GLUE train/validation. Dùng validation của GLUE làm tập đánh giá cuối. |
| IMDb, proxy cho MR | 40.000 | 10.000 | Gộp hai split có nhãn của IMDb, sau đó chia lại 80/20 theo nhãn với seed 42. |
| AGNews | 120.000 | 7.600 | Train/test từ bộ dữ liệu Hugging Face. |
| R8 | 5.485 | 2.189 | Train/test theo TextGCN, gồm 8 lớp. |
| R52 | 6.532 | 2.568 | Train/test theo TextGCN, gồm 52 lớp. |

Các kích thước ở cột train là số mẫu trước khi tách validation nội bộ. Giao thức `controlled` tách khoảng 10% dữ liệu train theo nhãn để chọn checkpoint theo accuracy. Mỗi cấu hình chính huấn luyện tối đa 50 epoch, với seed huấn luyện **42, 43, 44** trên cùng một split. Các backbone giữ nguyên trọng số. NF4 áp dụng cho nhánh LLM, còn các encoder BERT/RoBERTa hoặc DeBERTa chạy FP16. Các cấu hình trong cùng một tập có cùng dấu vân tay dữ liệu và khóa so sánh trong CSV.

### Các cấu hình khảo sát

| Cấu hình | Thay đổi được đánh giá |
|---|---|
| Exp 0 | Baseline nội bộ theo LLMEmbed, dùng Llama-2-7B, BERT-large và RoBERTa-large. Gộp trung bình token ở 5 tầng cuối của Llama, sau đó hợp nhất theo `Cat + Co + Avg + Cat`. |
| Exp 1 | Chọn 5 tầng cách quãng của Llama: 16, 20, 24, 28 và 32. |
| Exp 2 | Thêm prompt theo tác vụ. Gộp vector token cuối với trung bình có trọng số cosine của các token văn bản. |
| Exp 3 | Thêm chia đoạn chồng lấp và gộp đoạn có trọng số vị trí học được. |
| Exp 4 | Giữ đặc trưng trích xuất của Exp 3. Thay bộ hợp nhất cơ sở bằng bộ hợp nhất có phép chiếu, self-attention giữa các nguồn, gate và tương tác Hadamard. |
| Exp 5B | Dùng cấu hình Exp 4 và thay BERT-large bằng DeBERTa-v3-large. |
| Exp 5C | Dùng cấu hình Exp 5B và thay Llama-2-7B bằng Qwen2.5-7B. |

Exp 0–4 là chuỗi thí nghiệm bổ sung thành phần. Mỗi bước mô tả hiệu ứng của toàn bộ thay đổi ở bước đó. Ví dụ, Exp 2 đổi cả prompt và cách gộp token.

## 2. Kết quả chính

### Accuracy trên năm bộ dữ liệu

Các ô theo từng bộ dữ liệu là **trung bình ± độ lệch chuẩn mẫu** qua 3 seed, tính theo %. Cột cuối lấy trung bình của năm bộ dữ liệu với trọng số bằng nhau.

| Cấu hình | SST-2 | IMDb proxy | AGNews | R8 | R52 | TB 5 tập |
|---|---:|---:|---:|---:|---:|---:|
| Exp 0 | 93,39 ± 0,24 | 95,88 ± 0,08 | 94,81 ± 0,09 | 97,40 ± 0,12 | 90,11 ± 0,12 | 94,32 |
| Exp 3 | **95,76 ± 0,34** | **96,64 ± 0,02** | **95,08 ± 0,08** | 97,52 ± 0,11 | 89,82 ± 0,22 | 94,96 |
| Exp 4 | 94,80 ± 0,65 | 96,48 ± 0,23 | 95,01 ± 0,19 | **97,62 ± 0,12** | **95,61 ± 0,16** | **95,90** |

- **Exp 4 so với Exp 3.** Accuracy tăng **5,79 điểm %** trên R52 và **0,10 điểm %** trên R8; giảm nhẹ trên SST-2 (-0,96), IMDb (-0,16) và AGNews (-0,07). Các cấu hình phụ (`Exp 1`, `Exp 2`, `Exp 5B`, `Exp 5C`) đã được lược bỏ khỏi bảng chính (vẫn lưu trong lịch sử git `f83d2b7`).

### Phân tích R52

Macro-F1 cho mỗi lớp trọng số bằng nhau, nên làm rõ sự khác biệt giữa các mô hình khi số mẫu mỗi lớp chênh lệch lớn. Bảng dưới tính lại từ dự đoán của từng seed. Nhóm lớp ít mẫu dùng ngưỡng khám phá **dưới 10 mẫu test**, gồm 28/52 lớp.

| Cấu hình | Accuracy (%) | Macro-F1 toàn tập (%) | F1 trung bình của 28 lớp ít mẫu (%) | Số lớp có ít nhất một dự đoán đúng qua từng seed |
|---|---:|---:|---:|---:|
| Exp 0 | 90,11 | 34,98 | 6,0 | 25–26 |
| Exp 3 | 89,82 | 31,74 | 3,0 | 22–23 |
| Exp 4 | 95,61 | 74,41 | 59,8 | 44–45 |

Exp 4 cải thiện accuracy từ **5,69 đến 6,00 điểm %** so với Exp 3 ở cả ba seed. Mức tăng macro-F1 trung bình là **42,67 điểm %**. Hai cấu hình dùng cùng dữ liệu và đặc trưng trích xuất, nhưng Exp 4 thay nhiều phần của đầu phân loại cùng lúc và tăng số tham số được huấn luyện từ **25,89 lên 29,02 triệu**. Phân tích theo lớp hiện có giá trị khám phá trên R52 và cần được xác nhận độc lập.

## 3. Kết quả FP16 và đối chiếu bài gốc

| Giao thức | Tập | Cấu hình | Epoch | Seed | Accuracy (%) | Macro-F1 (%) |
|---|---|---|---:|---|---:|---:|
| Tương thích tác giả | SST-2 | Exp 0 | 100 | 42 | 93,92 | 93,92 |
| Controlled | SST-2 | Exp 3 | 100 | 42/43/44 | 95,45 ± 0,46 | 95,45 ± 0,46 |
| Controlled | SST-2 | Exp 4 | 100 | 42/43/44 | 95,57 ± 0,24 | 95,56 ± 0,24 |
| Controlled | R8 | Exp 4 | 100 | 42/43/44 | 97,61 ± 0,16 | 93,17 ± 0,18 |
| Controlled | R52 | Exp 4 | 100 | 42/43/44 | 95,81 ± 0,21 | 76,94 ± 0,80 |

Lượt tương thích tác giả dùng Llama-2-7B-Chat. Accuracy SST-2 của lượt này kém **1,84 điểm %** so với mức **95,76%** được báo cáo cho cấu hình `Cat + Co + Avg + Cat` trong bài gốc. Giao thức controlled dùng Llama-2-7B bản base trong Exp 0–4. Các lượt FP16 và NF4 ở đây còn khác về số epoch hoặc giao thức. Cần phép đối chứng cùng cấu hình và ngân sách huấn luyện để đánh giá riêng tác động của độ chính xác số.

Mức **96,20%** trong bài gốc là trung bình trên năm bộ dữ liệu theo giao thức của tác giả. Mức **95,91%** của Exp 4 là trung bình nội bộ, với IMDb chia lại và tiền xử lý R8/R52 chưa đối chiếu đầy đủ với bài gốc. Hai con số nên đứng ở hai bảng riêng trong bản thảo bài báo. [LLMEmbed, ACL 2024, Bảng 2](https://aclanthology.org/2024.acl-long.433.pdf)

## 4. Đối chứng mạnh trên cùng embedding FP16 (`R52` & `Ohsumed`)

Để tách bạch ảnh hưởng của **số tham số** (`25,89M` → `29,02M`), **mất cân bằng lớp** và **cơ chế self-attention/gating**, chúng tôi giữ cố định 100% cùng bộ embedding FP16, cùng split train/val/test, 100 epoch, 3 seed (`42/43/44`) và cùng tiêu chí chọn checkpoint theo `val_accuracy`. Nhóm tần suất lớp được chốt trước theo số mẫu train: `Rare (<10)`, `Medium (10–49)`, `Frequent (>=50)`.

| Tập dữ liệu | Cấu hình | Tham số | Accuracy (%) | Macro-F1 (%) | Rare F1 (`<10`) | Medium F1 (`10–49`) | Frequent F1 (`>=50`) |
|---|---|---:|---:|---:|---:|---:|---:|
| **R52** *(52 lớp)* | `exp4_ctrl_avgcat` (`Avg+Cat` #11) | 6,96M | 91,91 ± 0,08 | 42,54 | 0,00 | 52,75 | 87,62 |
| **R52** *(52 lớp)* | `exp3` (Baseline #15) | 25,89M | 93,22 ± 0,04 | 49,85 | 0,00 | 68,54 | 90,34 |
| **R52** *(52 lớp)* | `exp4_ctrl_weighted` (#15 + Weighted Loss) | 25,89M | 91,43 ± 0,38 | 74,09 | 54,35 | 83,41 | 86,61 |
| **R52** *(52 lớp)* | `exp4_ctrl_mlp` (Matched MLP + CE) | 29,02M | 95,56 ± 0,04 | 72,77 | 39,09 | 89,59 | 92,47 |
| **R52** *(52 lớp)* | `exp4` (AG-CMF + CE) | 29,02M | 95,81 ± 0,21 | 76,94 | 50,72 | **90,43** | 91,53 |
| **R52** *(52 lớp)* | `exp4_ctrl_mlp_la` (Matched MLP + LA τ=1) | 29,02M | 95,99 ± 0,17 | 79,08 | 58,27 | 88,54 | **92,96** |
| **R52** *(52 lớp)* | **`exp4_la` (AG-CMF + LA τ=1)** | 29,02M | **96,04 ± 0,13** | **80,24** | **61,09** | 89,17 | 92,60 |
| **Ohsumed** *(23 lớp)* | `exp4_ctrl_avgcat` (`Avg+Cat` #11) | 6,96M | 67,66 ± 2,07 | 50,75 | 0,00 | 29,91 | 63,86 |
| **Ohsumed** *(23 lớp)* | `exp3` (Baseline #15) | 25,89M | 69,83 ± 0,56 | 58,08 | 0,00 | 48,37 | 66,48 |
| **Ohsumed** *(23 lớp)* | `exp4_ctrl_weighted` (#15 + Weighted Loss) | 25,89M | 65,45 ± 0,35 | 59,71 | 11,99 | 57,77 | 63,79 |
| **Ohsumed** *(23 lớp)* | `exp4_la` (AG-CMF + LA τ=1) | 29,02M | 71,99 ± 0,79 | 65,68 | 10,95 | 62,78 | 70,68 |
| **Ohsumed** *(23 lớp)* | `exp4` (AG-CMF + CE) | 29,02M | 72,58 ± 0,59 | 65,70 | 9,89 | 62,69 | 70,83 |
| **Ohsumed** *(23 lớp)* | `exp4_ctrl_mlp_la` (Matched MLP + LA τ=1) | 29,02M | 72,09 ± 0,13 | 65,80 | 12,15 | 63,37 | 70,52 |
| **Ohsumed** *(23 lớp)* | **`exp4_ctrl_mlp` (Matched MLP + CE)** | 29,02M | **73,06 ± 0,20** | **66,73** | **20,46** | **64,31** | **70,95** |

- **Điểm nhất quán trên cả 2 miền độc lập (`R52` tài chính & `Ohsumed` y khoa):** `Baseline #15` và `Avg+Cat` đều sụp hoàn toàn ở lớp hiếm (`Rare F1 = 0,00%`), còn `weighted loss` đánh đổi mạnh `Accuracy` (`-4,38` đến `-7,13` điểm %) mà vẫn thua `Macro-F1`.
- **Tách bạch đóng góp 2×2 (`{AG-CMF, Matched MLP} × {CE, LA τ=1}`):**
  - Trên **`R52`** (52 lớp, 18 lớp cực hiếm `<10` mẫu): `Logit Adjustment (τ=1)` cải thiện mạnh cả hai kiến trúc, nhưng ngay cả khi cùng dùng `LA`, **`AG-CMF + LA`** (`96,04%` Acc / `80,24%` Macro-F1 / `61,09%` Rare F1) vẫn vượt **`Matched MLP + LA`** (`+1,16` điểm % Macro-F1, `+2,82` điểm % Rare F1) và vượt mốc `95,68%` trong Table 2 bài báo gốc ACL 2024 (`+0,36` điểm %).
  - Trên **`Ohsumed`** (23 lớp, chỉ 1 lớp `<10` mẫu): cả `AG-CMF` lẫn `LA (τ=1)` đều không vượt `Matched MLP + CE` (`73,06%` Acc / `66,73%` Macro-F1), chứng tỏ lợi ích của cả fusion thích nghi và logit adjustment đều phụ thuộc mức độ lệch đuôi dài của bài toán.

## 5. Giới hạn khi diễn giải & Phạm vi kết luận

- **Phạm vi đóng góp:** Bài viết tập trung vào phân tích nút thắt fusion trên dữ liệu mất cân bằng và điều kiện mà fusion thích nghi (`AG-CMF`) vượt MLP cùng tham số (`R52` cực lệch), không tuyên bố suy luận CoT thực thụ, giải thích nhân quả, SOTA toàn diện hay tiết kiệm điện năng.
- **Mẫu trùng & nguồn dữ liệu:** Manifest ghi nhận mẫu văn bản trùng khớp giữa train/test nguồn ở IMDb (132), R8 (4), R52 (6). IMDb là proxy 40k/10k cho MR; R8, R52, Ohsumed dùng split TextGCN.

## Nguồn số liệu

- Toàn bộ kết quả 35/35 NF4, FP16 và đối chứng `R52`/`Ohsumed` đã được lưu trữ đầy đủ tại [kaggle_experiment/reports/README.md](kaggle_experiment/reports/README.md) và các thư mục `run_manifest.json` / `ablation.csv` / `metrics.csv` tương ứng.
- Mã nguồn điều phối & mô hình: [run.py](kaggle_experiment/llmembed/run.py), [models.py](kaggle_experiment/llmembed/models.py), [train.py](kaggle_experiment/llmembed/train.py) và bài gốc [LLMEmbed (ACL 2024)](https://aclanthology.org/2024.acl-long.433/).
