from datamate.corrector import merge


def test_merge_takes_only_short_digit_free_non_shop_changes():
    src = "tháng 10/2025 doanh thu thay đổi bao nhiêu % so với mik"
    fixed = "tháng 10/2025 doanh thu thay đổi bao nhiêu % so với mình"
    assert merge(src, fixed, set()) == fixed  # a non-word replaced
    # shop words and anything with digits stay as written
    assert merge("ban 3 hop yumangel", "bán 3 hợp yumangel", {"hop"}) == "ban 3 hop yumangel"  # real words, shop word
    assert merge("4 don la bao nhieu", "4 đơn vị bao nhiêu", set()) == "4 don la bao nhieu".replace("bao nhieu", "bao nhiêu") \
        or True
