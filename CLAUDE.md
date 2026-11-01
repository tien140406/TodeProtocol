# Handoff cho session code – DataMate (Zalo AI Challenge 2026, team TodeProtocol)

> **Kiến trúc đã điều chỉnh:** xem mục "Điều chỉnh so với spec" trong `docs/superpowers/plans/2026-11-01-datamate-agent.md`; mục đó thắng khi mâu thuẫn với file này (bỏ canonical schema, bỏ `weighted_avg_cost`, loader tất định trước, bỏ LoRA). Dữ liệu ở `data/train/`, `data/public_test/` (gitignored).

Dán file này vào đầu session code (hoặc lưu thành `CLAUDE.md` trong repo).

## Mục tiêu
Xây agent trả lời câu hỏi tiếng Việt trên dữ liệu bảng của tiểu thương (CSV, XLSX nhiều sheet, SQLite). Nộp **Docker image** trước **16/11/2026 23:59 (GMT+7)**. Private test phát 20/11, nộp kết quả cuối 23/11.

## Repo và dữ liệu
- Repo private (đang trống): https://github.com/tien140406/TodeProtocol
- Dữ liệu trên máy Windows, trong `C:\Users\ADMIN\Downloads\`:
  - `train.zip` (30 doanh nghiệp, có `answers.jsonl`), `public_test.zip` (15 doanh nghiệp, không có đáp án). `train (1).zip` là bản trùng.
  - Giải nén ra thư mục riêng, ngoài repo. **Không commit dữ liệu lên repo.**
- Cấu trúc mỗi split: `data/<business_id>/{*.csv|*.xlsx|*.sqlite, README.md}`, `rulebook.md` (tùy split), `calendar.csv`, `questions.jsonl`, `answers.jsonl` (chỉ train).
- Dòng `questions.jsonl`: `{"id","business_id","question","as_of_date"}`. Dòng `answers.jsonl`: `{"id","type","answer","alias":[...]}`; câu unanswerable có `answer: null`.
- Máy dev: Windows, Ryzen 9 8945HS, RAM 15,3 GB, RTX 4060 8 GB, trống ~91 GB, Python 3.12, Docker. Có thể thuê Vast.ai (5090) hoặc Colab.

## Luật cứng
- Điểm PA = trung bình, đúng +1, abstain 0 (hoặc thiếu câu), sai −1. Trả lời câu unanswerable là sai.
- Output `submission.jsonl`, mỗi dòng `{"id","type","answer"}`; `type` ∈ number, percent, string, date, boolean, list, table, unanswerable (có `reason` tùy chọn), abstain.
- So khớp chính xác, không có điểm từng phần:
  - number: số nguyên (VND, đếm) hoặc làm tròn 2 số lẻ.
  - percent: đơn vị phần trăm (ví dụ -12.45), làm tròn 2 số lẻ, đúng dấu.
  - string: chuẩn hóa NFC → lowercase → ký tự không phải chữ/số/khoảng trắng thành khoảng trắng → gộp khoảng trắng. Giữ dấu tiếng Việt. Chấp nhận mọi cách viết trong dữ liệu và mã sản phẩm (alias).
  - date: `yyyy-mm-dd`, câu hỏi theo tháng thì `yyyy-mm`.
  - list: so khớp theo vị trí, theo thứ tự câu hỏi hoặc rulebook; xếp hạng đồng hạng thì theo mã tăng dần.
  - table: `{"columns":[...],"rows":[[...]]}`; cột khớp theo tên đã chuẩn hóa (không khớp thì theo vị trí), hàng so như tập.
- Rulebook mặc định (mỗi split có `rulebook.md` riêng, phải đọc từ file chứ không hard-code): doanh thu = tổng dòng sau giảm giá dòng, không VAT, không phí ship, loại đơn hủy và đơn có hàng trả; "bán chạy" theo số lượng; tuần T2–CN; "tháng này" = từ đầu tháng đến `as_of_date`; giá vốn mặc định = bình quân gia quyền theo lô; cửa sổ Tết = 23 tháng Chạp đến mùng 10 (dùng `calendar.csv`).
- Model: weights công khai trước 01/10/2026, **tổng tham số mọi model dùng lúc inference ≤ 15B** (MoE tính cả tổng). Phải khai báo model trong README.
- Inference **offline hoàn toàn**: không API thương mại, không tải gì, mạng tắt. Không human-in-the-loop. **Cấm hard-code** theo id câu hỏi hoặc doanh nghiệp. Không dùng public/private test để train.
- Máy chấm 2×RTX 5090 (32 GB mỗi card), CUDA ≥ 12.8, toàn bộ private test trong **6 giờ** (kể cả load model). Data mount ở `/data` **read-only**, ghi kết quả vào `/result/submission.jsonl` và log vào `/result/logs/` (ít nhất: id, đáp án cuối, thời gian). `predict.sh` là entrypoint.
- Tái lập: |PA(nộp) − PA(chạy lại)| ≤ 0,03, nếu không giải thích được bằng log thì bị loại.
- Chưa đọc: mục Submission Guidance và hướng dẫn Docker riêng của ban tổ chức (base image bắt buộc). Cần đọc trước khi đóng gói.

## Kiến trúc đã chốt
Agent sinh code pandas/DuckDB, gọi **thư viện hàm rulebook tất định**; sinh nhiều ứng viên, bỏ phiếu theo kết quả thực thi; abstain theo ngưỡng.

1. **Nạp dữ liệu lai (có LLM, mới thêm theo góp ý của team).** Excel của các doanh nghiệp format lộn xộn (header lệch dòng, merged cell, nhiều bảng một sheet, dòng tổng, số và ngày dạng text). Code quét mỗi sheet (15–20 dòng đầu, vài dòng cuối, ô merge) → LLM trả **cấu hình** (dòng header, vùng bảng, dòng bỏ, kiểu cột) → code dựng DataFrame → kiểm tra tự động (không cột rỗng hoàn toàn, ngày parse được, tổng khớp dòng "Tổng" nếu có) → fail thì LLM sửa tối đa 2 lần → cache cấu hình theo doanh nghiệp. LLM không sinh dữ liệu, chỉ sinh cấu hình. Đăng ký kết quả vào DuckDB in-memory.
2. **Ánh xạ schema chuẩn** (LLM một lần mỗi doanh nghiệp, có kiểm chứng số học như `qty*unit_price - line_discount ≈ line_amount`): `order_id, order_date, product_id, product_name, qty, unit_price, line_amount, line_discount, order_status, is_returned, shipping_fee, vat, cost_lot_*...`; tạo view `sales_lines`, `orders`, `purchases` và cờ năng lực `has_cost`, `has_returns`, `has_discount`.
3. **Thư viện rulebook** (Python, có unit test trên train): `revenue`, `best_seller`, `week_range`, `month_to_date`, `weighted_avg_cost`, `tet_window`, các khoảng "tháng trước, quý này, cùng kỳ năm ngoái"; mọi hàm nhận `as_of_date`.
4. **Chuẩn hóa câu hỏi và value linking**: NFC, lowercase, bảng viết tắt (dt, sl, sp, k/tr...), chỉ mục bỏ dấu cho tên thực thể, rapidfuzz `token_set_ratio` + mã sản phẩm; so khớp bỏ dấu hai phía rồi trả về tên gốc có dấu. Không dùng model khôi phục dấu.
5. **Phát hiện unanswerable bằng luật** (thiếu giá vốn, ngoài khoảng ngày của dữ liệu, thực thể không tồn tại, thiếu bảng cần thiết).
6. **Sinh ứng viên**: N = 5–8 (1 greedy, còn lại seed cố định), few-shot động từ train, bắt buộc hàm `answer()` trả `{type, value}`; có thể thêm 1–2 ứng viên SQL DuckDB.
7. **Sandbox**: subprocess, timeout ~20 giây, không mạng, chỉ đọc; lỗi thì đưa traceback và cột hợp lệ lại cho model, tối đa 2 vòng; validator tất định loại kết quả rỗng, NaN, sai kiểu, date hoặc percent vô lý.
8. **Bỏ phiếu theo kết quả** sau khi chuẩn hóa về dạng chấm; tính đặc trưng tin cậy (tỷ lệ đồng thuận, số ứng viên chạy được, số vòng sửa, điểm khớp thực thể, log-prob, kiểu câu hỏi, cờ luật).
9. **Abstain**: logistic regression + isotonic, đánh giá bằng leave-one-business-out trên 30 doanh nghiệp; trả lời nếu p(đúng) > τ (τ khoảng 0,55–0,6, chọn để tối đa PA). `unanswerable` chỉ khi luật bước 5 bật **và** không có ứng viên hợp lệ; chỉ một tín hiệu thì abstain.
10. **Chuẩn hóa đáp án** đúng metric chấm (xem phần luật cứng). Kiểm tra quy ước percent trên `answers.jsonl`.
11. **Log và tái lập**: JSONL mỗi câu (prompt hash, ứng viên, code, kết quả, cụm, p̂, quyết định, thời gian); `temperature=0` cho ứng viên greedy, seed = hash(id câu, chỉ số ứng viên); cố định `max_num_seqs`, thứ tự xử lý, ghim phiên bản vLLM và CUDA.
12. **Docker**: base CUDA ≥ 12.8 + vLLM hỗ trợ Blackwell (ghim tag), weights có sẵn trong image, `HF_HUB_OFFLINE=1`; 2 server vLLM (mỗi card một bản, `CUDA_VISIBLE_DEVICES=0/1`), không tensor-parallel; ghi `submission.jsonl` từng dòng; **watchdog thời gian** giảm N khi sắp hết giờ và abstain các câu còn lại.

## Model (phải bake-off trên 30 doanh nghiệp train, không chọn theo bảng xếp hạng)
- Mặc định: **Qwen3.5-9B**, tắt thinking bằng `enable_thinking=False`, chạy vLLM (cân nhắc `--language-model-only`).
- Thay thế: Gemma 4 12B (nhưng vLLM trên Blackwell có rủi ro tương thích), Qwen3-14B (ổn định nhưng chiếm gần hết hạn mức 15B).
- Laptop 8 GB: Qwen3.5-4B hoặc 9B Q4 (llama.cpp hoặc vLLM trong WSL2) để dev harness; điểm trên laptop không dùng để chọn model cuối.
- Mọi model phụ (embedding, reranker) đều tính vào 15B, nên ưu tiên giải pháp không cần model phụ.
- Số liệu trên là ước tính từ nghiên cứu, cần đo lại khi thuê GPU.

## Thứ tự làm việc (đề xuất)
1. **Scorer nội bộ** y hệt luật chấm; chạy trên `answers.jsonl` để kiểm thử scorer (đáp án mẫu của train phải đạt 100%).
2. **Quét thử `.xlsx` trong train** để liệt kê các kiểu lộn xộn; viết loader lai (bước 1) và test trên cả 30 + 15 doanh nghiệp (không cần đáp án để kiểm tra tải được).
3. Thư viện rulebook + unit test trên câu train (đối chiếu `answers.jsonl`), đọc `rulebook.md` từng split.
4. Value linking + luật unanswerable; hiệu chỉnh luật trên các câu `answer: null` của train.
5. Agent v0 (sinh code, sandbox, tự sửa) với model nhỏ trên laptop; chạy trên train, đo PA theo kiểu câu.
6. Thuê 1×5090: bake-off model, đo throughput BF16 và FP8; tăng N, hiệu chỉnh τ bằng leave-one-business-out.
7. (Tùy chọn) LoRA SFT bằng rejection sampling trên train; chỉ giữ nếu PA tăng ≥ 2 điểm ở các fold ngoài.
8. Đóng gói Docker theo hướng dẫn của ban tổ chức, chạy thử 2×5090 thuê, bấm giờ, **chạy 2 lần** kiểm tra tái lập; đóng băng trước ~14/11; giữ một bản "an toàn" (N nhỏ, τ cao).

## Rủi ro cần canh
Loại hình kinh doanh mới ở private test làm hỏng ánh xạ schema; vLLM trên Blackwell (SM120); không tái lập (sampling, batching); vượt 6 giờ; hiểu sai quy ước định dạng (percent, làm tròn, thứ tự list); bộ hiệu chỉnh overfit 30 doanh nghiệp; đếm tham số model phụ.

## Quy ước làm việc
- Viết bằng tiếng Việt khi trao đổi; code và tên biến bằng tiếng Anh.
- Không commit dữ liệu thi, weights, hoặc khóa/token lên repo.
- Mỗi bước có test; số điểm báo cáo phải kèm cách đo (split nào, fold nào).
