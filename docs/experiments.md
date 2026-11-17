# Lịch sử thử nghiệm

Tất cả điểm public do ban tổ chức chấm trên 1000 câu public (14 cửa hàng `dev_001` đến `dev_014`). Public chỉ được
dùng để **chấm điểm cả file**, không đọc đáp án và không chỉnh theo từng câu (luật 6). File kết quả nằm trong
`result/` (gitignored).

## Diễn biến điểm public

| Ngày | Bản | Thay đổi chính | PA |
|---|---|---|---|
| 04/11 | public_v4 | LLM trả lời gần hết (Q4 trên laptop) | 0.077 |
| 04/11 | direct only | chỉ giữ đáp án của thư viện | 0.151 |
| 04/11 | direct v5 | chuẩn hoá ngày, bảng viết tắt, sửa chính tả | 0.410 |
| 04/11 | + rewrite | LLM viết lại câu hỏi cho thư viện | 0.469 |
| 06/11 | v10 / v11 | audit profile, profile đọc từ README, quy đổi đơn vị | 0.537 / 0.544 |
| 08/11 | v11 + code n=8 | code path BF16 trên 5090, ngưỡng ≥ 50% | 0.591 |
| 08/11 | v12_B | thư viện lô/hạn dùng, code path ngưỡng ≥ 75% | 0.633 |
| 09/11 | v16 / v16b | thinking khi phiếu bị chia; tắt các route ngành mới | 0.658 / 0.678 |
| 10/11 | v17b | kiểm chéo rewrite bằng code path, thêm vòng thinking | 0.687 |
| 11/11 | run1 (image) | chạy y như máy chấm, cache rỗng: profile LLM soạn kém hơn | 0.630 |
| 12/11 | runA / B / C | sửa profile, cờ capability, bank BF16 từ train | 0.693 / 0.696 / 0.714 |
| 13/11 | runD / E / F / H | sửa tràn context, ví dụ khó, K=5, dòng rule cạnh câu hỏi | 0.721 / 0.724 / 0.726 / 0.732 |
| 14/11 | runI, pool_IE (**v4**) | gộp lượt 3-shot và 5-shot ở ngưỡng 0.67 | 0.728, **0.735** |
| 16/11 | runV5, pool_V5E (**v5**) | bank thêm 328 ví dụ synthetic, sửa luật unanswerable | 0.733, **0.739** |

Từ run1 trở đi, mọi lần chạy đều theo đúng điều kiện máy chấm: `scripts/pod_image.sh`, cache rỗng, code và weights
giống image. Các bản trước đó dùng profile đã cache trên laptop nên điểm cao hơn thực tế.

## Phân rã theo tầng (v4, 855 câu trả lời)

Đo bằng cách nộp các file chỉ giữ đáp án của một tầng:

| Tầng | Trả lời | Đúng / sai (ước tính) | Chính xác |
|---|---|---|---|
| Thư viện tất định | 525 | ~505 / 20 | 96% |
| Rewrite, cờ unanswerable, corrected | 119 | ~108 / 11 | 91% |
| Code path | 211 | ~182 / 29 | 86% |
| Abstain | 145 | — | — |

Kể cả không sai câu nào, trần điểm của cấu hình này chỉ khoảng 0.795. Muốn lên cao hơn thì phải trả lời được các câu
đang bỏ qua.

## Có lợi

- **Thư viện tất định trước LLM:** có lợi nhất. Đáp án LLM trả lời tràn lan chỉ đúng khoảng 45% (0.077), còn thư viện
  đúng 91–96% trên cửa hàng chưa gặp.
- **Ngưỡng đồng thuận 75%:** đáp án đồng thuận 50–74% đúng khoảng 1/3 (gây lỗ), 75–89% đúng khoảng 2/3 (có lời).
  Hạ ngưỡng gộp phiếu xuống 0.5 cũng làm giảm điểm (0.729).
- **Thinking khi phiếu bị chia:** +0,008 (v16 so với v16_nothink).
- **Kiểm chéo rewrite bằng code path:** loại các đáp án rewrite bị code path phản bác.
- **Few-shot bank sinh bằng chính model BF16 trên train:** +0,018 (runC so với runB).
- **Profile đọc từ README:** 26/30 cửa hàng train, 7/14 public, không tốn lần gọi LLM nào.
- **Gộp hai lượt:** khoảng +0,004 đến +0,007.

## Không có lợi hoặc có hại

- **Route ngành mới viết từ rulebook mà không có câu train để kiểm** (điện thoại, sửa xe): đúng dưới một nửa, đã tắt
  (`INDUSTRY_ROUTES`).
- **Code path "nghiêng về thư viện"** (helper trong prompt): ít câu đúng hơn, đã revert.
- **Cột alias tên đầy đủ** (biệt danh nhân viên sang họ tên): lợi ròng 0–2 câu, có đáp án mới sai, đã revert (còn ở
  nhánh `alias-columns`).
- **Đổi đáp án 0 thành unanswerable:** trên train, đáp án 0 của LLM chỉ đúng là unanswerable khoảng một nửa.
- **FEWSHOT_K=5 cho một lượt:** ngang K=3 (0.724 so với 0.721). Chỉ có ích khi làm lượt 2 để gộp.

## Few-shot synthetic (v5)

- `scripts/synth_shops.py` sinh 16 cửa hàng thuộc 4 loại hình không có trong train: tiệm nail, điện máy trả góp, giặt
  sấy, phòng gym.
  - Dữ liệu ngẫu nhiên, trình bày lộn xộn: dòng tiêu đề, sheet theo tháng, tiền dạng `270k`, ngày nhiều định dạng.
  - Câu hỏi sinh từ template, có thêm nhiễu viết tắt và bỏ dấu. Đáp án tính bằng code.
- `bank_from_train.py` chạy code path trên các cửa hàng này và chỉ giữ chương trình ra đúng đáp án: được 328 ví dụ.
- **Kết quả:** một lượt tăng từ 0.728 lên 0.733, gộp hai lượt tăng từ 0.735 lên 0.739. Mức tăng nằm gần mức nhiễu.
- **Bài học:** dùng synthetic làm few-shot chỉ có lợi nhỏ. Hướng có thể tạo bước nhảy là dùng synthetic để
  fine-tune (LoRA SFT với rejection sampling). Lần này chưa làm.

## Train

- Train quá dễ để hiệu chỉnh. Lượt diễn tập cửa hàng chưa gặp (runG: profile do LLM soạn, giấu ví dụ của chính cửa
  hàng) đạt PA 0.9887 trên 3000 câu train, trong khi public chỉ khoảng 0.73.
- Vì vậy các quyết định cuối được đo bằng điểm public của cả file, kèm bản train có thêm nhiễu
  (`scripts/make_noisy.py`).

## Tái lập

- R1: chạy lại code v4 trên 402 câu public. 354 câu cùng được trả lời ở cả hai lần cho đáp án giống hệt nhau, chỉ lệch
  7 câu bỏ qua, tức |ΔPA| tối đa 0,017 (ngưỡng của ban tổ chức là 0,03).
- Một lượt trên 1×5090 mất khoảng 12,5 giây mỗi câu. Ước tính máy chấm (2×5090, khoảng 500 câu, 2 lượt) mất khoảng
  1,5–2 giờ trên ngân sách 6 giờ.
