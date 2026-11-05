from datamate.scorer import normalize_string, score_file, score_one


def test_normalize_string():
    assert normalize_string("  Sting DÂU-330ml! ") == "sting dâu 330ml"


def test_number_exact():
    g = {"type": "number", "answer": 4820000, "alias": []}
    assert score_one({"type": "number", "answer": 4820000}, g) == 1
    assert score_one({"type": "number", "answer": 4820000.0000001}, g) == 1
    assert score_one({"type": "number", "answer": "4820000"}, g) == -1
    assert score_one({"type": "number", "answer": 4820001}, g) == -1


def test_percent_two_decimals():
    g = {"type": "percent", "answer": -10.69, "alias": []}
    assert score_one({"type": "percent", "answer": -10.69}, g) == 1
    assert score_one({"type": "percent", "answer": -0.1069}, g) == -1
    assert score_one({"type": "number", "answer": -10.69}, g) == -1


def test_string_alias():
    g = {"type": "string", "answer": "Blackmores Bio C 1000mg hộp 31 viên", "alias": ["SP0080"]}
    assert score_one({"type": "string", "answer": "blackmores bio c 1000mg  HỘP 31 viên."}, g) == 1
    assert score_one({"type": "string", "answer": "sp0080"}, g) == 1
    assert score_one({"type": "string", "answer": "Blackmores Bio C 1000mg hop 31 vien"}, g) == -1
    assert score_one({"type": "string", "answer": ["SP0080"]}, g) == -1


def test_list_positional_alias():
    g = {"type": "list", "answer": ["Cà phê sữa (M)", "Cà phê đen (M)"], "alias": [["SP0003"], ["SP0001"]]}
    assert score_one({"type": "list", "answer": ["SP0003", "cà phê đen (m)"]}, g) == 1
    assert score_one({"type": "list", "answer": ["Cà phê đen (M)", "Cà phê sữa (M)"]}, g) == -1
    assert score_one({"type": "list", "answer": ["Cà phê sữa (M)"]}, g) == -1


def test_list_of_numbers():
    g = {"type": "list", "answer": [287435200, 346554700], "alias": []}
    assert score_one({"type": "list", "answer": [287435200, 346554700]}, g) == 1
    assert score_one({"type": "list", "answer": [287435200, 1]}, g) == -1


def test_date_and_boolean():
    assert score_one({"type": "date", "answer": "2025-05-10"}, {"type": "date", "answer": "2025-05-10", "alias": []}) == 1
    assert score_one({"type": "date", "answer": "10/05/2025"}, {"type": "date", "answer": "2025-05-10", "alias": []}) == -1
    assert score_one({"type": "boolean", "answer": True}, {"type": "boolean", "answer": True, "alias": []}) == 1
    assert score_one({"type": "boolean", "answer": 1}, {"type": "boolean", "answer": True, "alias": []}) == -1


def test_table_rows_as_set_and_alias():
    g = {"type": "table",
         "answer": {"columns": ["khach_hang", "so_tien_no"], "rows": [["Đỗ Đức An", 404500], ["La Dương Thu", 92000]]},
         "alias": [["KH0124"], ["KH0187"]]}
    p = {"type": "table", "answer": {"columns": ["khach_hang", "so_tien_no"], "rows": [["La Dương Thu", 92000], ["KH0124", 404500]]}}
    assert score_one(p, g) == 1


def test_table_columns_by_name_then_position():
    g = {"type": "table", "answer": {"columns": ["khach_hang", "so_tien_no"], "rows": [["An", 1]]}, "alias": [[]]}
    swapped = {"type": "table", "answer": {"columns": ["so_tien_no", "khach_hang"], "rows": [[1, "An"]]}}
    renamed = {"type": "table", "answer": {"columns": ["ten", "no"], "rows": [["An", 1]]}}
    wrong = {"type": "table", "answer": {"columns": ["khach_hang", "so_tien_no"], "rows": [["An", 2]]}}
    extra = {"type": "table", "answer": {"columns": ["khach_hang", "so_tien_no"], "rows": [["An", 1], ["B", 2]]}}
    assert score_one(swapped, g) == 1
    assert score_one(renamed, g) == 1
    assert score_one(wrong, g) == -1
    assert score_one(extra, g) == -1


def test_unanswerable_and_abstain():
    gu = {"type": "unanswerable", "answer": None, "alias": []}
    assert score_one({"type": "unanswerable", "reason": "x"}, gu) == 1
    assert score_one({"type": "number", "answer": 0}, gu) == -1
    assert score_one({"type": "abstain"}, gu) == 0
    assert score_one(None, gu) == 0
    g = {"type": "number", "answer": 5, "alias": []}
    assert score_one({"type": "unanswerable"}, g) == -1
    assert score_one({"type": "unanswerable", "reason": 3}, gu) == 0  # reason không phải chuỗi: dòng không đọc được


def test_score_file_breakdown(tmp_path):
    ans = tmp_path / "a.jsonl"
    sub = tmp_path / "s.jsonl"
    ans.write_text('{"id":"1","type":"number","answer":1,"alias":[]}\n{"id":"2","type":"number","answer":2,"alias":[]}\n'
                   '{"id":"3","type":"string","answer":"x","alias":[]}\n', encoding="utf-8")
    sub.write_text('{"id":"1","type":"number","answer":1}\n{"id":"2","type":"number","answer":3}\n', encoding="utf-8")
    r = score_file(sub, ans)
    assert abs(r["pa"] - 0.0) < 1e-9
    assert r["by_type"]["number"] == {"n": 2, "correct": 1, "wrong": 1, "abstain": 0}
    assert r["by_type"]["string"]["abstain"] == 1


def test_gold_scores_100(train_split):
    assert score_file(train_split / "answers.jsonl", train_split / "answers.jsonl")["pa"] == 1.0
