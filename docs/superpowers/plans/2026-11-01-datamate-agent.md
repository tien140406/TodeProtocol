> **Lịch sử:** kế hoạch ban đầu (01/11/2026). Kiến trúc cuối cùng khác nhiều chỗ: xem `docs/architecture.md` và `docs/experiments.md`.

# DataMate Agent Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Docker image chạy offline trên 2×RTX 5090, đọc `/data`, trả lời câu hỏi tiếng Việt trên dữ liệu bảng của tiểu thương, ghi `/result/submission.jsonl` tối đa PA trong 6 giờ.

**Architecture:** Loader tất định làm sạch mọi file (CSV/XLSX/SQLite) thành bảng pandas có kiểu, kèm README của shop. LLM (≤15B, vLLM) đọc rulebook của split + README + schema bảng, sinh hàm `answer()` bằng pandas gọi thư viện thời gian tất định; chạy N ứng viên trong sandbox, bỏ phiếu theo kết quả, abstain theo xác suất đã hiệu chỉnh.

**Tech Stack:** Python 3.12, uv, pandas, openpyxl, duckdb, rapidfuzz, pytest, openai client → vLLM OpenAI-compatible server (llama.cpp server trên laptop).

**Spec:** `CLAUDE.md` (bản sao `handoff_code_session.md`). Kế hoạch này sửa spec ở các điểm ghi trong mục "Điều chỉnh so với spec".

## Kết quả khảo sát dữ liệu (01/11/2026)

- Train: 30 shop, 3000 câu. Public test: 15 shop, 1000 câu. Dữ liệu nằm trong repo tại `data/train/` và `data/public_test/` (bị `.gitignore`, không commit).
- Kiểu đáp án train: number 1884 (63%), percent 578 (19%), list 193, date 145, string 88, **unanswerable 70 (2,3%)**, boolean 23, table 19. 167 đáp án có `alias` (mã SP/KH).
- **Public test có ngành mới không có trong train**: mẹ và bé (`dev_013`), sửa xe (`dev_012`, không có mã phiếu, việc ghi chung một ô), điện thoại (`dev_014`, thu máy cũ, trả góp). Private test gần như chắc chắn có thêm ngành mới → canonical schema cố định sẽ vỡ.
- `rulebook.md` khác nhau giữa split (public dài hơn ~30%, thêm luật "khách sộp", "giờ cao điểm", luật ngành mới). Kích thước ~24 KB (~8–10k token).
- **Mỗi README mô tả nghĩa từng cột** và ghi "Dữ liệu có đến hết dd/mm/yyyy" → schema linking và luật unanswerable "ngoài khoảng ngày" lấy trực tiếp từ README.
- Kiểu lộn xộn đã thấy: header 2 dòng (dòng nhóm "Hàng/Tiền/Đơn" trên dòng tên cột), dòng đầu trống, dòng cuối "Cộng …", "Ghi chú: …"; tiền `'53.500đ'`, `'86k'`, `'115,000.0000'`, `-53.500đ`; ngày `'01/02/2025'`, serial Excel `46054`, `datetime`, `'1 thg 7 2025'`; số lượng `'1 cây'`; tên khách lẻ `'kl'`, `'khách lẻ'`, `'Khách lẻ'`; mỗi tháng một sheet, nhiều file theo năm/tháng. Chưa thấy merged cell.
- Câu hỏi viết không dấu, viết tắt, gõ telex lỗi (`"toongr"`, `"dduwowcj"`, `"bnhiu"`, `"z"`, `"ta"`).

## Điều chỉnh so với spec (đề xuất, cần team duyệt)

1. **Bỏ canonical schema + view `sales_lines` cố định (spec bước 2).** Ngành mới ở private test sẽ không khớp. Thay bằng: README + schema bảng đã làm sạch + vài dòng mẫu đưa thẳng vào prompt.
2. **Loader tất định trước, LLM chỉ là fallback (spec bước 1).** Heuristic tìm header + parser tiền/ngày phủ được mọi kiểu đã thấy; chỉ gọi LLM sinh cấu hình khi kiểm tra tự động fail. Giảm rủi ro tái lập.
3. **Giá vốn/lãi gộp**: rulebook train và public ghi "giá vốn ghi trên dòng bán, không tự tính lại từ lô" → không viết hàm `weighted_avg_cost` (spec bước 3).
4. **Thư viện rulebook chỉ gồm phần thời gian** (`datamate/periods.py`) vì đó là phần tất định dùng chung mọi ngành; phần doanh thu/xếp hạng phụ thuộc cột từng shop nên để LLM viết theo rulebook trong prompt.
5. **Rulebook đưa nguyên văn vào system prompt** (prefix caching của vLLM), không cắt theo mục.
6. **Bỏ LoRA (spec bước 7)**: còn 15 ngày đến hạn nộp Docker.

## Global Constraints

- Hạn nộp Docker image: **16/11/2026 23:59 GMT+7**. Đóng băng code: **14/11/2026**.
- Tổng tham số mọi model lúc inference **≤ 15B**; weights công khai trước 01/10/2026; khai báo trong README.
- Inference offline hoàn toàn: `HF_HUB_OFFLINE=1`, không gọi mạng; không hard-code theo id câu hỏi hay `business_id`.
- Đọc `/data` read-only; ghi `/result/submission.jsonl` và `/result/logs/` (mỗi câu: id, đáp án cuối, thời gian); entrypoint `predict.sh`.
- 2×RTX 5090 32 GB, CUDA ≥ 12.8, toàn bộ trong **6 giờ** kể cả load model.
- Tái lập: |PA nộp − PA chạy lại| ≤ 0,03.
- Rulebook đọc từ `<split>/rulebook.md`, không hard-code.
- Không commit dữ liệu thi, weights, token. Không dùng public test để train/few-shot.
- Code, tên biến tiếng Anh; trao đổi tiếng Việt. Mọi số PA báo cáo kèm split/fold.
- Đường dẫn dữ liệu đọc từ env `DATAMATE_DATA` (mặc định `/data`), kết quả từ `DATAMATE_RESULT` (mặc định `/result`).

## Review Focus

1. **Bản ghi sau `as_of_date`** (file chứa dữ liệu "tương lai"): câu theo hôm nay phải bỏ chúng, nhưng trạng thái huỷ/trả lấy theo đơn. → test trong Task 6 (prompt few-shot) và Task 4 (periods không bao giờ trả `end > as_of`).
2. **Cùng cột tiền có nhiều định dạng** (`'115,000.0000'` dấu phẩy nghìn vs `'53.500đ'` dấu chấm nghìn vs `'86k'`): parse sai một kiểu là sai cả shop. → test trong Task 2.
3. **Một câu làm crash/treo** (sandbox timeout, server LLM chết): phải ghi `abstain` cho câu đó và chạy tiếp. → test trong Task 7.
4. **Hết giờ**: watchdog giảm N rồi abstain phần còn lại, submission luôn đủ id. → test trong Task 9.
5. **Đáp án đúng giá trị sai format** (percent dạng 0.124, tiền là float, list một phần tử trả string). → test trong Task 1 và Task 7.

## Skill dùng cho từng task

| Task | Skill |
|---|---|
| Mọi task | `superpowers:test-driven-development`, `superpowers:verification-before-completion`, `python-testing-patterns` |
| 2, 3 | `pandas-pro`, `anthropic-skills:xlsx` (khi một file Excel parse lỗi) |
| 6 | `huggingface-skills:huggingface-local-models` (llama.cpp trên laptop) |
| 6–8 | `superpowers:systematic-debugging` (phân tích câu sai), `llm-evaluation` |
| 8 | `huggingface-skills:hf-mem` (VRAM theo model/precision), `autoresearch-ai-plugin:autoresearch-ml` (vòng tinh chỉnh prompt/N/τ theo PA) |
| 10 | `huggingface-skills:hf-cli` (tải weights), `docker-skills:docker-build-strategies` |

Không thiếu skill nào đáng cài thêm: tìm `vllm`, `text to sql`, `docker gpu` chỉ ra skill cho Azure/Jetson/Redshift, không khớp.

## File Structure

```
pyproject.toml              # uv project, Python 3.12
.gitignore                  # data/, weights/, *.zip, .venv, result/
CLAUDE.md                   # spec (handoff)
datamate/
  scorer.py                 # metric chấm nội bộ + CLI
  cleaners.py               # parse_money / parse_date / parse_qty / normalize_text
  loader.py                 # load_business(dir) -> Business
  periods.py                # khoảng thời gian theo rulebook (dùng trong code LLM sinh)
  linking.py                # chuẩn hoá câu hỏi, khớp thực thể bỏ dấu
  unanswerable.py           # luật unanswerable
  llm.py                    # client vLLM, seed, temperature
  prompt.py                 # dựng system/user prompt, few-shot
  sandbox.py                # chạy code ứng viên trong subprocess
  answer_format.py          # ép kết quả về đúng format chấm
  vote.py                   # gom cụm, đặc trưng tin cậy
  calibrate.py              # LR + isotonic, leave-one-business-out
  run.py                    # pipeline chính -> submission + logs
predict.sh
Dockerfile
tests/                      # pytest, mỗi module một file
scripts/
  scan_split.py             # tải thử mọi shop, in báo cáo
  eval_train.py             # chạy agent trên train, PA theo type/shop
  build_fewshot.py          # rejection sampling -> fewshot bank
```

---

### Task 0: Khởi tạo repo + đọc hướng dẫn nộp bài (chặn Task 10)

**Files:** Create `pyproject.toml`, `.gitignore`, `datamate/__init__.py`, `tests/__init__.py`

- [ ] `uv init --package --python 3.12`; deps: `pandas openpyxl duckdb rapidfuzz openai`; dev: `pytest`.
- [ ] `.gitignore` đã có (`data/ weights/ result/ *.zip .venv/ __pycache__/`); thêm `fewshot/*.pkl calibrator.pkl` nếu cần. Dữ liệu thi nằm ở `data/` nhưng không bao giờ được commit.
- [ ] Run `uv run pytest` → "no tests ran", exit 5.
- [ ] **Người**: đọc mục Submission Guidance + hướng dẫn Docker của BTC, ghi base image bắt buộc và cách gọi `predict.sh` vào `docs/submission.md`.
- [ ] Commit `chore: init project`.

### Task 1: Scorer nội bộ

**Files:** Create `datamate/scorer.py`, `tests/test_scorer.py`

**Interfaces:**
- Produces: `normalize_string(s: str) -> str`; `score_one(pred: dict | None, gold: dict) -> int` (+1/0/−1); `score_file(sub_path, answers_path, questions_path=None) -> dict` trả `{"pa": float, "by_type": {type: {"n","correct","wrong","abstain"}}, "by_business": {...}}`; CLI `python -m datamate.scorer SUB ANSWERS [QUESTIONS]`.

- [ ] **Test:**
```python
def test_normalize_string():
    assert normalize_string("  Sting DÂU-330ml! ") == "sting dâu 330ml"
def test_number_exact():
    assert score_one({"type":"number","answer":4820000}, {"type":"number","answer":4820000,"alias":[]}) == 1
    assert score_one({"type":"number","answer":"4820000"}, {"type":"number","answer":4820000,"alias":[]}) == -1
def test_percent_two_decimals():
    assert score_one({"type":"percent","answer":-10.69}, {"type":"percent","answer":-10.69,"alias":[]}) == 1
    assert score_one({"type":"percent","answer":-0.1069}, {"type":"percent","answer":-10.69,"alias":[]}) == -1
def test_string_alias():
    g = {"type":"string","answer":"Blackmores Bio C 1000mg hộp 31 viên","alias":["SP0080"]}
    assert score_one({"type":"string","answer":"sp0080"}, g) == 1
    assert score_one({"type":"string","answer":["SP0080"]}, g) == -1
def test_list_positional_alias():
    g = {"type":"list","answer":["Cà phê sữa (M)","Cà phê đen (M)"],"alias":[["SP0003"],["SP0001"]]}
    assert score_one({"type":"list","answer":["SP0003","cà phê đen (m)"]}, g) == 1
    assert score_one({"type":"list","answer":["Cà phê đen (M)","Cà phê sữa (M)"]}, g) == -1
def test_table_rows_as_set_and_alias():
    g = {"type":"table","answer":{"columns":["khach_hang","so_tien_no"],"rows":[["Đỗ Đức An",404500],["La Dương Thu",92000]]},"alias":[["KH0124"],["KH0187"]]}
    p = {"type":"table","answer":{"columns":["khach_hang","so_tien_no"],"rows":[["La Dương Thu",92000],["KH0124",404500]]}}
    assert score_one(p, g) == 1
def test_unanswerable_and_abstain():
    gu = {"type":"unanswerable","answer":None,"alias":[]}
    assert score_one({"type":"unanswerable","reason":"x"}, gu) == 1
    assert score_one({"type":"number","answer":0}, gu) == -1
    assert score_one({"type":"abstain"}, gu) == 0
    assert score_one(None, gu) == 0
def test_gold_scores_100(train_split):  # fixture: skip nếu không có DATAMATE_TRAIN
    assert score_file(train_split/"answers.jsonl", train_split/"answers.jsonl")["pa"] == 1.0
```
- [ ] Run `uv run pytest tests/test_scorer.py -v` → FAIL (import error).
- [ ] Implement. Quy tắc: kiểu pred phải trùng kiểu gold; number/percent so `abs(a-b) < 1e-6` và phải là JSON number (không phải bool/str); string so `normalize_string` với gold + mọi alias; list so theo vị trí, phần tử i khớp gold[i] hoặc alias[i]; table: map cột theo tên chuẩn hoá, không khớp thì theo vị trí, rows so như multiset, ô đầu dùng alias của dòng gold tương ứng; date so chuỗi. Gold `unanswerable` trong `answers.jsonl` có `answer: null` → khi so gold với chính nó, coi pred `type=="unanswerable"` là đúng. Fixture `train_split` đọc env `DATAMATE_TRAIN`.
- [ ] Run với `DATAMATE_TRAIN=data/train` → PASS cả `test_gold_scores_100`.
- [ ] Commit `feat: internal scorer`.

### Task 2: Cleaners (parse tiền, ngày, số lượng)

**Files:** Create `datamate/cleaners.py`, `tests/test_cleaners.py`

**Interfaces:**
- Produces: `parse_number(x) -> float | None`; `parse_date(x, default_year: int | None = None, allow_serial: bool = False) -> datetime.date | None` (số serial Excel chỉ nhận khi `allow_serial=True`); `parse_datetime(x) -> datetime.datetime | None`; `strip_accents(s) -> str`; `norm_key(s) -> str` (NFC, lowercase, bỏ dấu, gộp khoảng trắng).

- [ ] **Test:**
```python
@pytest.mark.parametrize("raw,exp", [
    ("53.500đ", 53500), ("-53.500đ", -53500), ("86k", 86000), ("1,2tr", 1200000),
    ("115,000.0000", 115000), ("275.513.100đ", 275513100), (120000, 120000),
    ("1 cây", 1), ("18.6", 18.6), ("", None), (None, None), ("abc", None)])
def test_parse_number(raw, exp): assert parse_number(raw) == exp
@pytest.mark.parametrize("raw,exp", [
    ("01/02/2025", date(2025,2,1)),
    (datetime(2026,2,1,8,47), date(2026,2,1)), ("1 thg 7 2025", date(2025,7,1)),
    ("2025-07-01", date(2025,7,1))])
def test_parse_date(raw, exp): assert parse_date(raw) == exp
def test_serial_only_when_allowed():
    assert parse_date(46054) is None
    assert parse_date(46054, allow_serial=True) == date(2026,2,1)
def test_parse_date_no_year(): assert parse_date("05/03", default_year=2025) == date(2025,3,5)
def test_norm_key(): assert norm_key("  Nước Tinh  Khiết ") == "nuoc tinh khiet"
```
- [ ] Run → FAIL.
- [ ] Implement. Quy tắc tách nghìn/thập phân: nếu có cả `,` và `.` thì ký tự xuất hiện sau cùng là thập phân; nếu chỉ một loại và mọi nhóm sau nó dài đúng 3 chữ số → phân cách nghìn; hậu tố `k`=1e3, `tr`/`triệu`=1e6; bỏ `đ`, `vnd`, chữ đơn vị đứng sau số (`'1 cây'`). Ngày: ưu tiên `dd/mm/yyyy` (dữ liệu VN), serial Excel 20000–80000, `"d thg m yyyy"`.
- [ ] Run → PASS. Commit `feat: value cleaners`.

### Task 3: Loader + quét toàn bộ split

**Files:** Create `datamate/loader.py`, `scripts/scan_split.py`, `tests/test_loader.py`

**Interfaces:**
- Consumes: Task 2.
- Produces:
```python
@dataclass
class Table:
    name: str            # "<file_stem>" hoặc "<file_stem>__<sheet>" nếu sheet khác header
    df: pd.DataFrame     # đã ép kiểu; thêm cột "_source" = "file|sheet"
    raw_columns: list[str]
@dataclass
class Business:
    business_id: str
    readme: str
    tables: dict[str, Table]
    data_end: date | None   # từ dòng "Dữ liệu có đến hết dd/mm/yyyy" trong README
    data_start: date | None # ngày nhỏ nhất của cột ngày trong bảng có cột ngày và nhiều dòng nhất (sổ bán); không lấy mọi bảng vì cột ngày sinh/ngày đăng ký khách kéo về quá sớm
def load_business(path: Path) -> Business
def schema_summary(b: Business, n_rows: int = 3) -> str   # text cho prompt: tên bảng, cột, dtype, min/max ngày, vài giá trị mẫu
```

- [ ] **Test** (fixture xlsx/csv tạo bằng openpyxl trong `tmp_path`, không dùng dữ liệu thi):
```python
def test_two_row_header_and_footer(tmp_path):
    # dòng 1: "Hàng",None,"Tiền" ; dòng 2: tên cột thật ; 2 dòng dữ liệu ; "Cộng" ; "Ghi chú: ..."
    b = load_business(make_shop(tmp_path, ...))
    df = b.tables["SoBanHang"].df
    assert list(df.columns[:3]) == ["Hàng","so_luong","Unit"] and len(df) == 2
    assert df["Trị giá"].tolist() == [75000, 86000]
def test_monthly_sheets_concat(tmp_path):   # 2 sheet cùng header -> 1 bảng, có cột _source
def test_monthly_files_concat(tmp_path):    # BanHang_T1_2025.xlsx + BanHang_T2_2025.xlsx -> 1 bảng "BanHang"
def test_date_without_year_uses_sheet_year(tmp_path):  # sheet "T7-2025", ô "05/07"
def test_sqlite_tables(tmp_path):            # mỗi bảng sqlite -> Table
def test_data_end_from_readme(tmp_path):     # "- Dữ liệu có đến hết 31/08/2026." -> date(2026,8,31)
def test_data_start_from_largest_dated_table(tmp_path):
    # SoBanHang (3 dòng): 05/03/2025..01/04/2025 ; KhachHang (1 dòng): "Ngày sinh" 01/01/1990 -> b.data_start == date(2025,3,5)
def test_int_price_column_stays_numeric(tmp_path):
    # cột "Giá lẻ" = [25000, 45000, 55000] (int, nằm trong dải serial Excel) -> dtype số, không phải ngày
    assert pd.api.types.is_numeric_dtype(b.tables["SoBanHang"].df["Giá lẻ"])
```
- [ ] Run → FAIL.
- [ ] Implement. Header = dòng trong 20 dòng đầu có nhiều ô chuỗi không rỗng nhất mà các tên cột khớp tên cột trong README (ưu tiên) ; bỏ dòng dữ liệu có ô đầu bắt đầu bằng `Cộng|Tổng|Ghi chú` hoặc toàn rỗng; ép kiểu theo thứ tự: (a) cột có tên hoặc mô tả README chứa `ngày|date|giờ|thời gian|hạn` → ngày (`allow_serial=True`) nếu ≥ 90% parse được; (b) cột khác → số nếu ≥ 90% parse được; (c) còn lại giữ chuỗi. Không bao giờ thử ngày cho cột không qua (a). Gộp các sheet/file có cùng tập cột (tên file bỏ hậu tố `_\d+`, `_T\d+_\d{4}`, `_Thang\d+_\d{4}`, `_\d{4}`). **Không** forward-fill ô trống theo nhóm ở loader — để prompt nhắc luật §8 (cột nào là cấp đơn khác nhau theo shop).
- [ ] Run → PASS.
- [ ] `scripts/scan_split.py SPLIT_DIR`: tải mọi shop, in mỗi bảng: số dòng, cột, % ô parse lỗi theo cột, min/max ngày. Run trên train và public_test → **0 exception**, mọi cột ngày có min/max hợp lý (2023–2027). Cột nào lỗi > 10% thì thêm case vào Task 2 và sửa.
- [ ] Chỉ khi heuristic fail ở shop nào: thêm fallback LLM sinh `{"header_row", "skip_rows", "dtypes"}` (spec bước 1), cache theo hash file. Nếu scan sạch thì **không** làm.
- [ ] Commit `feat: deterministic loader`.

### Task 4: Thư viện thời gian theo rulebook

**Files:** Create `datamate/periods.py`, `tests/test_periods.py`

**Interfaces:**
- Produces (mọi hàm trả `(start: date, end: date)` gồm cả hai đầu; không bao giờ trả `end > as_of` với kỳ tương đối):
`day(d)`, `yesterday(as_of)`, `last_n_days(as_of, n)`, `this_week(as_of)`, `last_week(as_of)`, `month(y, m)`, `this_month(as_of)`, `prev_month_same_days(as_of)`, `month_no_year(m, as_of) -> int` (năm), `quarter(y, q)`, `quarter_no_year(q, as_of) -> int`, `ytd(as_of)`, `tet(lunar_year, calendar: pd.DataFrame)`, `before_tet(lunar_year, calendar)`, `shift_year(period)`, `clip_to_data(period, data_start, data_end) -> period | None` (None = hoàn toàn ngoài dữ liệu → unanswerable).

- [ ] **Test** (giá trị theo rulebook §2):
```python
def test_this_month(): assert this_month(date(2026,9,20)) == (date(2026,9,1), date(2026,9,20))
def test_prev_month_same_days_clamps(): assert prev_month_same_days(date(2026,3,31)) == (date(2026,2,1), date(2026,2,28))
def test_this_week_monday(): assert this_week(date(2026,11,1)) == (date(2026,10,26), date(2026,11,1))  # 1/11/2026 là CN
def test_last_week(): assert last_week(date(2026,11,1)) == (date(2026,10,19), date(2026,10,25))
def test_last_n_days(): assert last_n_days(date(2025,10,25), 7) == (date(2025,10,19), date(2025,10,25))
def test_month_no_year(): assert month_no_year(10, date(2026,5,16)) == 2025 and month_no_year(5, date(2026,5,16)) == 2026
def test_tet_uses_calendar(train_calendar): s, e = tet(2025, train_calendar); assert (s, e) == (date(2025,1,22), date(2025,2,7))  # đã đối chiếu calendar.csv train
def test_clip_outside(): assert clip_to_data((date(2024,1,1),date(2024,1,31)), date(2025,2,1), date(2026,4,30)) is None
```
- [ ] Run → FAIL; implement; run → PASS. Commit `feat: rulebook periods`.

### Task 5: Chuẩn hoá câu hỏi, value linking, luật unanswerable

**Files:** Create `datamate/linking.py`, `datamate/unanswerable.py`, `tests/test_linking.py`, `tests/test_unanswerable.py`

**Interfaces:**
- Consumes: `norm_key`, `Business`, `periods.clip_to_data`.
- Produces: `normalize_question(q: str) -> str` (NFC, lowercase, mở viết tắt: `dthu→doanh thu, sl→số lượng, sp→sản phẩm, bn/bnhiu/bao nhiu→bao nhiêu, đc/dc→được, trc→trước, k/tr` trong số tiền); `link_entities(q: str, b: Business, top_k=5) -> list[EntityHit]` với `EntityHit(table, column, value, score)` — rapidfuzz `token_set_ratio` trên `norm_key` của các cột chuỗi có ≤ 5000 giá trị khác nhau, ngưỡng 85; `unanswerable_flags(q: str, as_of: date, b: Business) -> list[str]` (`"period_outside_data"`, `"no_entity_match"`, …).

- [ ] **Test:** `normalize_question("toongr dthu hôm qua là bn") ` chứa `"doanh thu"` và `"bao nhiêu"`; telex lỗi phổ biến (`toongr→tổng`, `dduwowcj→được`) qua bảng sửa nhỏ; `link_entities("gia ban clarityne 10mg ngay 14/06", shop_fixture)` trả đúng tên gốc có dấu ở hit đầu; `unanswerable_flags` bật `period_outside_data` cho "tháng 2/2025" khi dữ liệu bắt đầu 03/2025.
- [ ] Hiệu chỉnh trên train: script nhỏ đếm, trên 70 câu `unanswerable` và 2930 câu còn lại, tỷ lệ mỗi flag bật. Mục tiêu `period_outside_data`: precision ≥ 0,95. Ghi kết quả vào commit message.
- [ ] Commit `feat: question normalization, linking, unanswerable rules`.

### Task 6: Agent v0 — prompt, LLM client, sandbox, format

**Files:** Create `datamate/llm.py`, `datamate/prompt.py`, `datamate/sandbox.py`, `datamate/answer_format.py`, tests tương ứng.

**Interfaces:**
- `candidate_seed(qid: str, i: int) -> int` trong `datamate/llm.py`.
- `LLM(base_url: str, model: str).generate(messages, n: int, seed: int, temperature: float) -> list[str]` (OpenAI-compatible; ứng viên 0 `temperature=0`, còn lại `0.7`, seed = `zlib.crc32(f"{qid}:{i}".encode())` — không dùng `hash()` vì bị ngẫu nhiên hoá theo process).
- `build_messages(question, as_of, b: Business, rulebook: str, fewshots: list[dict], hits, flags) -> list[dict]`. System prompt cố định thứ tự: vai trò → rulebook nguyên văn → hợp đồng code. User: README + `schema_summary` + hits + flags + few-shot + câu hỏi. Hợp đồng: viết `def answer(tables, periods, as_of) -> dict` trả `{"type": ..., "value": ...}`; `tables` là `dict[str, DataFrame]`; được phép trả `{"type":"unanswerable","reason":...}`.
- `run_candidate(code: str, business_dir: Path, as_of: date, timeout=20) -> SandboxResult(ok, value, type, error, seconds)`. Subprocess `python -I` chạy runner nạp bảng từ cache pickle của `load_business` (tạo một lần mỗi shop), không có biến môi trường mạng; lỗi trả traceback cắt 2000 ký tự.
- `format_answer(type: str, value) -> dict | None`: ép về format chấm (number: tiền → `int(round)` nửa lên; percent `round(x, 2)`; date ISO; list luôn là list; table `{"columns","rows"}` ô số là number). Trả `None` nếu không hợp lệ (NaN, rỗng, percent |x| > 10000, date ngoài 2000–2100).

- [ ] Test `test_seed_stable_across_processes`: chạy `candidate_seed("q_x", 3)` trong 2 subprocess `python -I` → cùng giá trị.
- [ ] Tests: `format_answer("percent", -10.6899) == {"type":"percent","answer":-10.69}`; `format_answer("list","Cà phê sữa") == {"type":"list","answer":["Cà phê sữa"]}`; `format_answer("number", float("nan")) is None`; sandbox: code `while True: pass` → `ok=False, error contains "timeout"` trong ≤ 25 s; code ném lỗi → traceback; code đúng → value.
- [ ] Vòng sửa lỗi: lỗi thực thi → gửi lại traceback + danh sách cột, tối đa 2 vòng.
- [ ] Server dev trên laptop: llama.cpp `llama-server` với Qwen3.5-4B (hoặc 9B Q4) GGUF, `--parallel 4`, bật `enable_thinking=False` qua chat template.
- [ ] `scripts/eval_train.py --split ... --sample 300 --seed 0 --n 1`: chạy greedy trên 300 câu mẫu phân tầng theo shop, ghi submission tạm, gọi `score_file`. **Báo cáo: PA + accuracy theo type, ghi rõ "train, 300 câu mẫu seed 0, model X, N=1".**
- [ ] Commit `feat: agent v0`.

### Task 7: Bỏ phiếu, few-shot bank, pipeline `run.py`

**Files:** Create `datamate/vote.py`, `datamate/run.py`, `scripts/build_fewshot.py`, tests.

**Interfaces:**
- `cluster(results: list[dict | None]) -> list[Cluster]` gom theo đáp án đã `format_answer` (so bằng `score_one` giữa các ứng viên); `features(clusters, n_total, n_repairs, hits, flags, qtype_guess) -> dict[str, float]`.
- `build_fewshot.py`: chạy agent N=8 trên **train**, giữ code có kết quả khớp gold (`score_one == 1`), lưu `fewshot/bank.jsonl` `{question_norm, code, type}`. Truy xuất k=3 ví dụ gần nhất bằng rapidfuzz trên `normalize_question`, **loại ví dụ cùng `business_id`** khi đánh giá trên train (tránh rò rỉ).
- `run.py main(data_dir, result_dir, budget_seconds)`: đọc `questions.jsonl`, rulebook, calendar của split; xử lý theo thứ tự `(business_id, id)` cố định; mỗi câu bọc `try/except` → lỗi thì `abstain`; ghi `submission.jsonl` từng dòng (flush) và `logs/<id>.json` (prompt hash, ứng viên, code, kết quả, cụm, p̂, quyết định, giây); cuối cùng bổ sung `abstain` cho id còn thiếu.
- [ ] Tests: `run.py` trên split giả 3 câu với `LLM` giả (trả code cố định, một câu ném exception) → submission có đủ 3 dòng, câu lỗi là `abstain`; `cluster` gộp `12.4` và `12.40`.
- [ ] Commit `feat: voting, fewshot bank, pipeline`.

### Task 8: Thuê 1×5090 — bake-off model + hiệu chỉnh abstain

**Files:** Create `datamate/calibrate.py`, `docs/bakeoff.md`, `tests/test_calibrate.py`

- [ ] vLLM bản hỗ trợ SM120 (ghim tag), so **Qwen3.5-9B / Qwen3-14B / Gemma 4 12B** ở BF16 và FP8: PA greedy N=1 trên **600 câu train cố định** (phân tầng 20 câu/shop, seed 0; 6 lần chạy × 3000 câu không vừa 2 ngày), giây/câu ở N=8 với `max_num_seqs` cố định. Ghi bảng vào `docs/bakeoff.md`.
- [ ] Chạy model đã chọn ở N cuối cùng trên **đủ 3000 câu train** (đầu vào cho calibrate).
- [ ] Ước lượng ngân sách: private ~1000–2000 câu, 2 GPU, 6 giờ → chọn N lớn nhất sao cho tổng thời gian ước tính ≤ 4,5 giờ (dư 25%).
- [ ] `calibrate.py`: `fit(features, correct, groups) -> Calibrator` (LogisticRegression + IsotonicRegression, leave-one-business-out 30 fold); `choose_tau(p, correct) -> float` tối đa PA trên dự đoán out-of-fold. Lưu `calibrator.pkl` (cần thêm dep `scikit-learn`). Test: dữ liệu giả tách được → τ trong (0,1), PA out-of-fold ≥ PA "trả lời hết".
- [ ] Quyết định unanswerable: chỉ khi flag luật bật **và** không cụm nào hợp lệ, hoặc đa số ứng viên tự trả `unanswerable` **và** có flag; một tín hiệu → abstain.
- [ ] Báo cáo: PA out-of-fold (LOBO, train 3000 câu) trước/sau abstain. Commit `feat: calibration`.

### Task 9: Watchdog thời gian

**Files:** Modify `datamate/run.py`; Test `tests/test_run.py`

- [ ] `Budget(total_s, n_questions)`: trước mỗi câu tính `remaining / questions_left`; nếu < ngưỡng giây/câu ở N hiện tại thì giảm N (8→4→2→1); nếu thời gian còn < 10 phút thì abstain toàn bộ phần còn lại.
- [ ] Test với đồng hồ giả: budget 100 s, 10 câu, mỗi câu tốn 30 s → N giảm, câu cuối abstain, submission đủ 10 dòng.
- [ ] Commit `feat: time watchdog`.

### Task 10: Docker + chạy thử 2×5090 + tái lập

**Files:** Create `Dockerfile`, `predict.sh`, cập nhật `README.md` (khai báo model, tổng tham số)

- [ ] Base image theo `docs/submission.md` (Task 0); weights copy vào image; `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`.
- [ ] `predict.sh`: khởi 2 server vLLM (`CUDA_VISIBLE_DEVICES=0` và `1`, cổng 8000/8001, không TP), chờ healthcheck, chạy `python -m datamate.run` chia câu theo shop cho 2 server (phân chia tất định), ghi `/result`.
- [ ] Chạy `docker run --network none -v public_test:/data:ro -v out:/result` trên máy thuê 2×5090: hoàn tất, bấm giờ toàn bộ public test, ước lượng cho private.
- [ ] Chạy lại lần 2 trên **train** (có đáp án): |PA1 − PA2| ≤ 0,01 (chặt hơn ngưỡng 0,03 để dư). Nếu lệch, thử theo thứ tự và chạy lại sau mỗi bước: (1) cố định `max_num_seqs` và thứ tự gửi request; (2) tắt chunked prefill; (3) chỉ khi vẫn lệch mới tắt prefix caching — khi đó **đo lại thời gian** toàn bộ vì rulebook ~10k token sẽ bị tính lại cho mọi ứng viên, giảm N nếu vượt 4,5 giờ.
- [ ] Tag 2 bản: `safe` (N=2, τ cao) và `main`. Đóng băng 14/11. Nộp trước 16/11 23:59.

## Lịch (15 ngày)

| Ngày | Việc |
|---|---|
| 01–02/11 | Task 0–3 (scorer, cleaners, loader, scan sạch 45 shop) |
| 03/11 | Task 4–5 |
| 04–06/11 | Task 6 trên laptop, phân tích lỗi theo type |
| 07–08/11 | Task 7, few-shot bank (cần GPU tốt hơn laptop → có thể thuê sớm) |
| 09–10/11 | Task 8 trên 1×5090 |
| 11/11 | Task 9 |
| 12–13/11 | Task 10 trên 2×5090 |
| 14/11 | Đóng băng |
| 15–16/11 | Dự phòng, nộp |
