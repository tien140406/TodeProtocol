# Kiến trúc DataMate

Một câu hỏi đi qua các tầng dưới đây theo thứ tự. Tầng đầu tiên trả lời được thì dừng. Tầng càng sớm thì càng tất
định và càng chính xác. Mã nguồn: `datamate/run.py::solve`.

```
câu hỏi ─► (rulebook có rule mới?) ──có──► code path
              │không
              ▼
           thư viện tất định (direct) ──trả lời──► xong                      ~96% đúng trên public
              │không
              ▼
           sửa chính tả + thư viện (corrected) ──trả lời──► xong
              │không
              ▼
           cờ unanswerable ──bật──► unanswerable
              │không
              ▼
           rewrite (LLM chọn template cho thư viện) ──► kiểm chéo bằng code path ──► xong   ~91%
              │không
              ▼
           code path (LLM sinh hàm pandas, bỏ phiếu) ──≥75% đồng thuận──► đáp án             ~86%
                                                      └─ còn lại ──► abstain
```

## 1. Nạp dữ liệu (`loader.py`, `cleaners.py`, `profile.py`, `readme_profile.py`, `audit.py`)

- Mỗi file CSV, mỗi sheet XLSX, mỗi bảng SQLite được nạp tất định: dò dòng header, bỏ dòng tiêu đề và dòng tổng,
  đọc số kiểu `270.000đ` hay `270k`, đọc ngày nhiều định dạng. Kết quả được cache theo hash nội dung file và hash
  của `cleaners.py` ở `DATAMATE_CACHE`.
- **Profile cửa hàng** gán vai trò cho cột: đơn, ngày, mặt hàng, số lượng, thành tiền, trạng thái, khách, nhân viên,
  thanh toán.
  - Ưu tiên đọc từ `README.md` của cửa hàng, nếu mô tả cột thuộc bộ từ vựng học từ 30 README của train.
  - Nếu không đọc được từ README, LLM soạn 5 bản nháp, bỏ phiếu chọn một bản, rồi `audit.py` kiểm tra bản đó trên
    dữ liệu thật.
- `Sales` (`sales.py`) dựng các bảng chuẩn hoá từ profile. Hàm `Sales.at(as_of)` cắt dữ liệu tại ngày hỏi.

## 2. Thư viện tất định (`direct.py`, `sales.py`, `debt.py`, `imports.py`, `stock.py`, `lots.py`, `periods.py`)

- Mã hoá các quy tắc trong rulebook:
  - Doanh thu sau giảm giá dòng, không gồm VAT và phí ship, loại đơn huỷ và đơn có hàng trả.
  - "Bán chạy" tính theo số lượng.
  - Tuần tính từ thứ Hai đến Chủ nhật. "Tháng này" tính từ ngày 1 đến `as_of_date`.
  - Cửa sổ Tết lấy từ `calendar.csv`.
  - Ngoài ra: công nợ, nhập hàng, tồn kho, lô và hạn dùng, quy đổi đơn vị.
- `direct.route` nhận câu hỏi đã chuẩn hoá (bỏ dấu, mở rộng viết tắt) và chỉ trả lời khi hiểu **toàn bộ** câu.
- **Rule mới:** nếu rulebook của split có một rule trùng từ khoá với câu hỏi mà thư viện chưa được viết cho (so với
  `fewshot/rulebook_train.md`), câu hỏi bỏ qua thư viện và đi thẳng vào code path để model đọc rulebook
  (`rules.py::library_may_answer`).

## 3. Sửa chính tả (`corrector.py`)

Model seq2seq 0,4B chỉ thay những từ không có trong tiếng Việt và không có trong dữ liệu cửa hàng (ví dụ `mik` →
`mình`), rồi đưa câu hỏi qua thư viện lần nữa. Đáp án chỉ được giữ khi kiểu đáp án khớp với kiểu dự đoán từ câu hỏi.

## 4. Luật unanswerable (`unanswerable.py`)

- `unanswerable_flags`: kỳ hỏi nằm ngoài khoảng ngày có dữ liệu, thực thể không tồn tại.
- `capability_flags`: cửa hàng không ghi loại thông tin được hỏi (công nợ, nhập hàng, tồn kho, lô), xét theo những gì
  thư viện đọc được. Nếu tên bảng hoặc tên sheet cho thấy có sổ tương ứng thì không bật cờ (`_has_book`).
- Có cờ và thư viện không trả lời được thì đáp án là `unanswerable`. Trên train, quy tắc này đúng 48/48 câu.
- Trong code path, cờ chỉ thành `unanswerable` khi các ứng viên cũng nói vậy (`vote.decide`).

## 5. Rewrite (`rewrite.py`)

LLM chọn một template và điền các tham số mà thư viện hiểu. Đáp án của thư viện được giữ, trừ khi code path đồng
thuận ≥ 75% ở một đáp án khác (kiểm chéo).

## 6. Code path (`agent.py`, `prompt.py`, `sandbox.py`, `vote.py`, `run.py::code_path`)

- **Prompt** gồm:
  - schema các bảng, vài dòng mẫu (bảng ≤ 12 dòng được in toàn bộ);
  - rulebook, trong đó các dòng có thuật ngữ xuất hiện trong câu hỏi được nhắc lại ngay cạnh câu hỏi;
  - thực thể khớp được trong dữ liệu (`linking.py`, rapidfuzz trên tên đã bỏ dấu);
  - 3 ví dụ mẫu chọn từ few-shot bank theo độ giống câu hỏi (`fewshot.py`).
- **Ứng viên:**
  - Model viết hàm `answer(tables, periods, as_of)` trả về `{type, value}`.
  - 8 ứng viên thường: 1 greedy và 7 ứng viên lấy mẫu ở temperature 0.7, seed = crc32(id, chỉ số).
  - Khi phiếu bị chia, thêm 8 ứng viên có suy luận (thinking), rồi tối đa 3 vòng, mỗi vòng thêm 4 ứng viên.
- **Sandbox:** chạy trong subprocess (pool zygote), timeout 20 giây, chỉ đọc dữ liệu. Code lỗi được đưa traceback
  để sửa, tối đa 2 vòng (`repair.py`).
- **Bỏ phiếu:**
  - Đáp án chuẩn hoá về dạng chấm (`answer_format.py`), gom cụm, cụm lớn nhất thắng.
  - Chỉ trả lời khi cụm thắng chiếm ≥ 75% và đáp án hợp lý (`vote.implausible` loại số 0, bảng rỗng, tỷ lệ vô lý, số
    đếm lẻ). Trường hợp khác thì abstain.

## 7. Hai lượt và gộp phiếu (`predict.sh`, `pool.py`)

- Lượt 1 dùng 3 ví dụ mẫu và ghi `submission.jsonl`.
- Nếu thời gian còn lại nhiều hơn một nửa thời gian lượt 1, chạy lượt 2 với 5 ví dụ mẫu.
- Với câu đi code path ở cả hai lượt, các ứng viên của hai lượt được gộp và bỏ phiếu lại ở ngưỡng 0.67.
- Lượt 2 hoặc bước gộp lỗi thì đáp án lượt 1 được giữ.

## 8. Thời gian và tái lập

- Mỗi GPU chạy một server vLLM (không dùng tensor parallel), mỗi server tối đa 64 sequence, context 49152,
  `gpu-memory-utilization 0.88`, backend `TRITON_ATTN`. Các cửa hàng được chia đều cho hai server.
- Watchdog giảm số ứng viên khi ngân sách 6 giờ sắp hết, ngừng nhận câu mới 10 phút trước hạn, và trừ thêm 15 phút
  an toàn.
- Seed cố định theo id câu và chỉ số ứng viên, `PYTHONHASHSEED=0`. Hai lần chạy trên cùng 402 câu: các câu cùng được
  trả lời ở cả hai lần cho đáp án giống hệt nhau, chỉ lệch 7 câu bỏ qua, tức |ΔPA| ≤ 0,017.
- Log mỗi câu ở `/result/logs/<id>.json`: route, ứng viên, code, kết quả, phiếu, thời gian, nội dung suy luận.

## Tham số chính

| Biến | Mặc định | Ý nghĩa |
|---|---|---|
| `DATAMATE_FEWSHOT_K` | 3 (lượt 2: 5) | số ví dụ mẫu mỗi prompt |
| `DATAMATE_AGREE_MIN` | 0.75 | ngưỡng đồng thuận để trả lời |
| `DATAMATE_THINK` / `_THINK_MORE` / `_THINK_ROUNDS` | 8 / 4 / 3 | ứng viên có suy luận khi phiếu bị chia |
| `DATAMATE_POOL_AGREE` | 0.67 | ngưỡng khi gộp hai lượt |
| `DATAMATE_PASSES` | 2 | 1 thì tắt lượt 2 |
| `DATAMATE_PROMPT_CHARS` | 95000 | quá ngưỡng thì bớt dần ví dụ mẫu |
