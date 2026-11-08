"""Rulebook §6 'Cửa hàng điện thoại': phones sold by IMEI, trade-ins, installments, warranty visits, model line, brand.

Found by code: the lines table has an IMEI column; a shorthand sheet gives each item's kind ('máy mới', 'máy cũ',
'phụ kiện'); trade-ins are an order-level column ('Thu máy cũ') or a trade-in book whose price column ('Giá thu')
points at the sales book's order number; an installment book ('Số kỳ', 'Góp/tháng', 'Hạn góp'); a warranty book
('Ngày nhận', IMEI). Rulebook: model line = the name before its '…GB' capacity; brand = the first word, iPhone is
Apple; a trade-in is not taken off revenue; installments are credit sales (§4); warranty rate = visits / phones sold.
"""
import re
from datetime import date

import pandas as pd

from datamate.cleaners import norm_key

_GB = re.compile(r"\s*\d+(?:[.,]\d+)?\s*GB\b.*$", re.I)


def model_line(name: str) -> str:
    return _GB.sub("", str(name)).strip()


def brand(name: str) -> str:
    w = str(name).split()[0] if str(name).split() else ""
    return "Apple" if norm_key(w) == "iphone" else w


def _col(t: pd.DataFrame, rx: str) -> str | None:
    return next((c for c in t.columns if c != "_source" and re.search(rx, norm_key(c))), None)


def _days(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, errors="coerce", format="mixed", dayfirst=True).dt.date


class Phone:
    def __init__(self, sales):
        self.s = sales
        L, df, tables = sales.L, sales.df, sales._tables
        imei = _col(L, r"^imei$")
        if imei is None:
            raise ValueError("no IMEI column")
        kinds = {}
        for name, t in tables.items():  # the shorthand sheet's 'Loại' for both the shorthand and the full name
            k, short, full = _col(t, r"^loai( hang)?$"), _col(t, r"ghi tat|viet tat"), _col(t, r"^ten( hang)?$")
            if k and full:
                for col in (short, full):
                    if col:
                        kinds.update({norm_key(a): norm_key(b) for a, b in zip(t[col], t[k]) if pd.notna(a) and pd.notna(b)})
        raw = df["code"].map(lambda v: kinds.get(norm_key(v))).fillna(df["product"].map(lambda v: kinds.get(norm_key(v))))
        has_imei = L[imei].notna() & L[imei].astype(str).str.strip().ne("")
        self.kind = raw.map(lambda v: "used" if v and "cu" in v.split() else "accessory" if v and "phu kien" in v
                            else "new" if v else None)
        self.kind = self.kind.where(self.kind.notna(), has_imei.map({True: "phone", False: "accessory"}))
        self.is_phone = self.kind.isin(["new", "used", "phone"])
        orders = df["order"]
        first = lambda c: L[c].groupby(orders).first()  # order-level cells repeat or sit on the order's first line
        num = lambda x: pd.to_numeric(x, errors="coerce")
        pay = _col(L, r"^khach (tra|phai tra)$")
        self.pay = num(first(pay)).fillna(0) if pay else None
        self.trade = None  # order -> trade-in price; trade_models: rows (order, model)
        self.trade_models = None
        ti = _col(L, r"^(tien )?thu may cu$")
        if ti:
            self.trade = num(first(ti)).fillna(0)
        for name, t in tables.items():
            price, ref = _col(t, r"^gia thu$"), _col(t, r"\bstt\b|so ban")
            if price and ref:
                ref_ids = num(t[ref]).astype("Int64").astype(str).str.strip()
                v = num(t[price]).fillna(0)
                self.trade = v.groupby(ref_ids).sum()
                model = _col(t, r"^may( thu)?$")
                self.trade_models = pd.DataFrame({"order": ref_ids, "model": t[model] if model else None})
        self.warranty = None
        for name, t in tables.items():
            got, w_imei = _col(t, r"^ngay nhan$"), _col(t, r"^imei$")
            if got and w_imei:
                model = _col(t, r"^may$|dong may")
                self.warranty = pd.DataFrame({"day": _days(t[got]), "model": t[model] if model else None,
                                              "imei": t[w_imei]}).dropna(subset=["day"])
        self.plan = self._installments(tables)

    def _installments(self, tables) -> pd.DataFrame | None:
        """One row per installment order: buy day, financed amount, n periods, per period, due day, and payments."""
        for name, t in tables.items():
            n, per, due = _col(t, r"^so ky$"), _col(t, r"^gop( ?/ ?| moi )thang$"), _col(t, r"^han gop")
            ref, paid, when = _col(t, r"^stt$"), _col(t, r"^da gop$"), _col(t, r"^ngay gop$")
            price, down, buy = _col(t, r"^gia$|tong tien"), _col(t, r"^tra truoc$"), _col(t, r"^ngay( mua)?$")
            if not all((n, per, due, ref, paid, when, price, buy)):
                continue
            num = lambda c: pd.to_numeric(t[c], errors="coerce")
            ids = num(ref).ffill().astype("Int64").astype(str)
            head = t[num(n).notna()]
            plan = pd.DataFrame({"buy": _days(head[buy]).to_numpy(), "price": num(price)[head.index].to_numpy(),
                                 "down": (num(down)[head.index].fillna(0) if down else 0).to_numpy() if down else 0.0,
                                 "n": num(n)[head.index].astype(int).to_numpy(), "per": num(per)[head.index].to_numpy(),
                                 "due": num(due)[head.index].astype(int).to_numpy()}, index=ids[head.index].to_numpy())
            self.paid = pd.DataFrame({"order": ids, "day": _days(t[when]), "amount": num(paid).fillna(0)})
            self.paid = self.paid[self.paid["day"].notna() & (self.paid["amount"] > 0)]
            return plan
        return None

    # ---- queries ----
    def valid_orders(self, s: date | None, e: date) -> pd.Index:
        v = self.s.valid(s, e)
        return pd.Index(v["order"].unique())

    def phones(self, s: date | None, e: date) -> pd.DataFrame:
        v = self.s.valid(s, e)
        v = v[self.is_phone.reindex(v.index).fillna(False).astype(bool)].copy()
        v["kind"] = self.kind.reindex(v.index)
        v["line"] = v["product"].map(model_line)
        v["brand"] = v["product"].map(brand)
        return v

    def due_dates(self, order: str) -> list[date]:
        r = self.plan.loc[order]
        out, y, m = [], r["buy"].year, r["buy"].month
        for _ in range(int(r["n"])):
            y, m = (y + 1, 1) if m == 12 else (y, m + 1)
            last = (date(y + (m == 12), m % 12 + 1, 1) - date(y, m, 1)).days
            out.append(date(y, m, min(int(r["due"]), last)))
        return out

    def overdue(self, x: date) -> pd.Series:
        """Installment orders behind at day x: amount due before x not yet paid by x (a period due on x is not late)."""
        out = {}
        for o, r in self.plan[self.plan["buy"] <= x].iterrows():
            if o in self._cancelled():
                continue
            k = sum(d < x for d in self.due_dates(o))
            paid = self.paid[(self.paid["order"] == o) & (self.paid["day"] <= x)]["amount"].sum()
            behind = min(k * r["per"], r["price"] - r["down"]) - paid
            if behind > 1:
                out[o] = behind
        return pd.Series(out, dtype=float)

    def _cancelled(self) -> set:
        df = self.s.df
        return set(df.loc[df["status"] == "cancelled", "order"])

    def credit_books(self):
        """(orders, payments) of the shop's own debt book and installment book, for the §4 debt helper."""
        tables, df = self.s._tables, self.s.df
        rows, pays = [], []
        if self.plan is not None:
            for o, r in self.plan.iterrows():
                rows.append((o, r["buy"], float(r["price"] - r["down"])))
            pays.append(self.paid)
        for name, t in tables.items():
            owed, paid, when, note = _col(t, r"^no$"), _col(t, r"^da tra$"), _col(t, r"^ngay tra$"), _col(t, r"ghi chu")
            day = _col(t, r"^ngay$")
            if not all((owed, paid, when, note, day)):
                continue
            ref = t[note].astype(str).str.extract(r"(?i)stt\s*(\d+)")[0].ffill()
            head = t[pd.to_numeric(t[owed], errors="coerce").notna()]
            for i, r in head.iterrows():
                rows.append((ref[i], _days(pd.Series([r[day]]))[0], float(pd.to_numeric(r[owed]))))
            pays.append(pd.DataFrame({"order": ref, "day": _days(t[when]),
                                      "amount": pd.to_numeric(t[paid], errors="coerce").fillna(0)}))
        if not rows:
            raise ValueError("no debt or installment book")
        o = pd.DataFrame(rows, columns=["order", "day", "total"]).dropna(subset=["order"]).set_index("order")
        o = o[~o.index.duplicated()]
        known = set(df["order"].astype(str))
        if o.index.isin(known).mean() < 0.9:
            raise ValueError("debt books do not point at the sales book")
        p = pd.concat(pays)
        return o, p[p["day"].notna() & (p["amount"] > 0) & p["order"].notna()]
