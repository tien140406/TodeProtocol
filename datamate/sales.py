"""Business rules of rulebook §1-§3 and §8 over one shop's sales, driven by a per-shop profile.

The profile (JSON) says which table/column plays each role; see tests/test_sales.py for the shape.
All functions take an inclusive date range; records after as_of never count.
"""
import copy
import re
import functools
from datetime import date, datetime
from decimal import ROUND_HALF_UP, Decimal

import pandas as pd

from datamate.cleaners import norm_key, parse_number

CATEGORIES = ("cancelled", "returned", "shipping", "completed")


def _half_up(x: float, places: int = 0) -> float:
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP))


def _money(x: float) -> int:
    return int(_half_up(x))


def _loose(x) -> str:
    return re.sub(r"[\W_]+", "", norm_key(x)) if pd.notna(x) else ""


def _is_text(s: pd.Series) -> bool:
    return s.dtype == object or pd.api.types.is_string_dtype(s)


def _best_join(cat: pd.DataFrame, sides: dict) -> tuple[float, str | None, str | None]:
    """(share of known line keys found, catalog column, line side) for the best-matching text column."""
    best = (0.0, None, None)
    for c in cat.columns:
        if c == "_source" or not _is_text(cat[c]):
            continue
        vals = set(cat[c].dropna().map(_loose)) - {""}
        unique_key = len(vals) >= 3 and cat[c].nunique() >= 0.9 * cat[c].notna().sum()
        for side, k in sides.items():
            known = k[k != ""]  # walk-in lines have no customer: they cannot match anything
            cover = known.isin(vals).mean() if len(known) else 0.0
            if cover < 0.5 and unique_key:  # a partial catalog (drug list): its keys must all be sold items
                cover = len(vals & set(known)) / len(vals)
            if cover > best[0]:
                best = (cover, c, side)
    return best


def _as_date(x):
    if isinstance(x, str):
        return date.fromisoformat(x[:10])
    if isinstance(x, (pd.Timestamp, datetime)):
        return x.date()
    return x


def _period(pos: int = 0):
    """Let model code pass a period as written in the prompt: f((s, e)), f(s, e), f(day), Timestamps or ISO strings."""
    def deco(f):
        @functools.wraps(f)
        def w(self, *a, **kw):
            a = list(a)
            if len(a) > pos and isinstance(a[pos], (tuple, list)) and len(a[pos]) == 2:
                nxt = a[pos + 1] if len(a) > pos + 1 else None
                if isinstance(nxt, (tuple, list)) and len(nxt) == 2:  # s = periods.month(..); e = periods.month(..)
                    a[pos:pos + 2] = [a[pos][0], nxt[1]]
                else:
                    a[pos:pos + 1] = list(a[pos])
            elif len(a) == pos + 1 and "e" not in kw:
                a.append(a[pos])  # a single day
            a[pos:pos + 2] = [_as_date(x) for x in a[pos:pos + 2]]
            return f(self, *a, **kw)
        return w
    return deco


class Sales:
    def __init__(self, tables: dict[str, pd.DataFrame], profile: dict, as_of: date):
        lp = profile["lines"]
        L = tables[lp["table"]]
        if lp.get("product") and lp.get("product") == lp.get("product_code"):  # one column given both roles: a code only,
            profile = {**profile, "lines": {**lp, "product_code": None}}       # so the catalog still supplies names
            lp = profile["lines"]
        code = lp.get("product_code")
        if code and lp.get("product") and code in L.columns and L[code].notna().sum() >= 20                 and L[code].nunique() > 0.9 * L[code].notna().sum():
            # a serial (IMEI) rather than an item code: items are told apart by their name
            profile = {**profile, "lines": {**lp, "product_code": None}}
            lp = profile["lines"]
        self.p, self.as_of = profile, as_of
        self._shared = {}  # lazily built helpers (debt) shared with the as_of views from at()
        if lp.get("order_id"):  # §8: identical lines of one order count once; without orders every row is a sale
            oid = lp["order_id"]
            if L[oid].isna().any() and not lp.get("product"):  # order table: id-less rows are totals ('Cộng ngày')
                L = L[L[oid].notna()]
            elif L[oid].isna().any():  # flat sheet: continuation lines leave the order id blank (§8)
                L = L[L[lp["product"]].notna()]  # a line without a product is a subtotal row
                L = L.assign(**{oid: L[oid].groupby(L["_source"]).ffill() if "_source" in L else L[oid].ffill()})
            L = L.drop_duplicates(subset=[c for c in L.columns if c != "_source"])
        if profile.get("non_goods") and lp.get("product"):  # the README says these lines are no goods
            rx = re.compile("|".join(f"(?:{x})" for x in profile["non_goods"]), re.I)
            L = L[~L[lp["product"]].astype(str).map(lambda v: bool(rx.fullmatch(v)))]
        if lp.get("qty") and lp.get("product"):
            blank = L[lp["product"]].notna() & pd.to_numeric(L[lp["qty"]], errors="coerce").isna()
            if 0 < blank.mean() < 0.5:  # a named line without a quantity is no goods ('Voucher', 'Phí ship', 'Dùng 200 điểm'):
                L = L[~blank]           # §1 revenue takes neither order discounts nor delivery fees
        self.L = L
        order = L[lp["order_id"]].astype(str).str.strip() if lp.get("order_id") else L.index.astype(str).to_series(index=L.index)
        item = lp.get("product") or lp.get("product_code")  # only a code column: the code is the item
        df = pd.DataFrame({"order": order, "product": L[item] if item else None,
                           "qty": pd.to_numeric(L[lp["qty"]], errors="coerce").fillna(0) if lp.get("qty") else 0,
                           "amount": pd.to_numeric(L[lp["amount"]], errors="coerce").fillna(0)}, index=L.index)
        df["code"] = L[lp["product_code"]] if lp.get("product_code") else df["product"]
        self.has_lines = bool(item)
        if self.has_lines and not (lp.get("product") and lp.get("product_code")):
            names = self._names_for_codes(df["product"], tables, lp["table"])
            if names is not None:  # lines only carry product codes: show names, keep codes (§9 ties, aliases)
                df["product"] = df["code"].map(names).fillna(df["code"])
            full = self._full_names(df["product"], tables, lp["table"])
            if full is not None:  # lines carry the shop's shorthand ('IP16PM 256 đen'): full names, shorthand as code
                df["code"] = df["product"]
                df["product"] = df["product"].map(lambda v: full.get(norm_key(v), v) if pd.notna(v) else v)
        if self.has_lines:  # one item, one name: 'GOFEN 400 HỘP...' and 'Gofen 400 hộp...' become the commonest spelling
            key = (df["code"] if lp.get("product_code") else df["product"]).map(_loose)
            canon = df.assign(_k=key).dropna(subset=["product"]).groupby("_k")["product"].agg(lambda x: x.mode().iloc[0])
            df["product"] = key.map(canon).where(df["product"].notna())
            if not lp.get("product_code") and (df["code"] == df["product"]).mean() < 1:
                df["code"] = df["code"].where(df["code"].astype(str).str.fullmatch(r"[A-Za-z]{1,5}[-_]?\d{2,}"),
                                              df["product"])  # keep real codes, names follow their canonical form
        self.df = df
        self._tables, self._lines_table = tables, lp["table"]
        df["date"] = pd.to_datetime(self._order_field(profile["date"]["table"], profile["date"]["column"]), errors="coerce")
        df["day"] = df["date"].dt.date
        for role, key in (("customer", "name"), ("staff", "name"), ("payment", "column")):
            spec = profile.get(role)
            df[role] = self._order_field(spec["table"], spec[key]) if spec else None
        for role, names in (("staff", r"^(nguoi ban|nhan vien|ma nv|ma nhan vien|nv ban|thu ngan)$"),
                            ("channel", r"^(kenh ban|kenh ban hang|kenh|nguon don|nguon|channel|ban qua|loai ban|hinh thuc ban)$")):
            if role == "staff" and df["staff"].notna().any():
                continue
            found = self._order_column(names)  # not in the profile: an order-level column named for it
            df[role] = self._order_field(*found) if found else None
        if df["staff"].notna().any():  # 'A.Đức', 'a Đức', 'Đức' are one person (the roster's 'Lương Chi Đức')
            df["staff"] = self._canonical_staff(df["staff"])
        if not profile.get("customer"):  # profile left the buyer out: a lines-table column called 'Khách' (names, phones)
            kc = next((c for c in L.columns if re.fullmatch(r"khach|khach hang|ten khach|ten khach hang", norm_key(c))
                       and _is_text(L[c])), None)
            if kc:
                from datamate.readme_profile import WALK_IN
                vals = L[kc].dropna().astype(str).unique()
                profile = self.p = {**profile, "customer": {"table": lp["table"], "name": kc,
                                    "walk_in": [v for v in vals if re.match(WALK_IN, norm_key(v))]}}
                df["customer"] = self._order_field(lp["table"], kc)
        from datamate.readme_profile import WALK_IN
        names = df["customer"].dropna().unique()
        walk = {norm_key(w) for w in (profile.get("customer") or {}).get("walk_in") or [] if w} \
            | {norm_key(x) for x in names if re.match(WALK_IN, norm_key(x))}  # 'kl' / 'Khách lẻ' even if the profile forgot
        df["walk_in"] = df["customer"].map({x: not str(x).strip() or norm_key(x) in walk for x in names}).astype(object).fillna(True).astype(bool)
        df.loc[df["walk_in"], "customer"] = None  # walk-in buyers are no customer (§1, §3): never ranked or counted
        cs = profile.get("customer") or {}
        code_col = next((c for c in self._tables[cs["table"]].columns if c != cs.get("name")
                         and re.search(r"^ma (kh|khach)|^customer id$|^id khach", norm_key(c).replace("_", " "))), None)             if cs.get("table") in self._tables else None
        # §3: with customer codes each code is one customer (same names, different codes: two customers)
        df["customer_id"] = (self._order_field(cs["table"], code_col).where(df["customer"].notna()) if code_col
                             else None)
        if df["customer"].notna().any():  # §3: names that differ only in spelling are one customer (most common spelling)
            k = df["customer"].map(_loose)
            canon = df.assign(_k=k).dropna(subset=["customer"]).groupby("_k")["customer"].agg(lambda x: x.mode().iloc[0])
            df["customer"] = k.map(canon).where(df["customer"].notna())
        if not code_col:
            df["customer_id"] = df["customer"]
            names = self._names_for_codes(df["customer"], tables, cs.get("table")) if cs else None
            if names is not None:  # orders carry customer codes only: show the customer table's names
                df["customer"] = df["customer_id"].map(names).fillna(df["customer_id"])
        df["status"] = self._status()
        df["bad"] = df["order"].isin(self._excluded_orders())
        df.loc[df["bad"] & (df["status"] != "cancelled"), "status"] = "returned"  # negative lines, returns table
        df["base_qty"] = self._base_qty(L)
        df["unit"] = L[lp["unit"]] if lp.get("unit") else None
        df["hour"] = self._created_hour()

    @property
    def debt(self):
        """Rulebook §4 helper (datamate.debt.Debt), or None when the shop's debt cannot be read safely."""
        cache = self.__dict__.setdefault("_shared", {})  # copies made by at() share it (dict is not copied)
        if "debt" not in cache:
            from datamate.debt import Debt
            try:
                cache["debt"] = Debt(self)
            except (ValueError, KeyError):
                cache["debt"] = None
            from datamate import direct
            if cache["debt"] is None and direct.INDUSTRY_ROUTES and self.phone is not None:  # §6 phones: the debt book plus the installment book
                from datamate.debt import BookDebt
                try:
                    cache["debt"] = BookDebt(self, *self.phone.credit_books())
                except (ValueError, KeyError, TypeError):
                    pass
        return cache["debt"]

    @property
    def phone(self):
        """Rulebook §6 phone-shop helper (datamate.phone.Phone), or None when the lines carry no IMEI."""
        cache = self.__dict__.setdefault("_shared", {})
        if "phone" not in cache:
            from datamate.phone import Phone
            try:
                cache["phone"] = Phone(self)
            except (ValueError, KeyError, TypeError):
                cache["phone"] = None
        return cache["phone"]

    @property
    def imports(self):
        """Rulebook §5 purchases helper (datamate.imports.Imports), or None when no purchase tables are found."""
        cache = self.__dict__.setdefault("_shared", {})
        if "imports" not in cache:
            from datamate.imports import Imports
            try:
                cache["imports"] = Imports(self)
            except (ValueError, KeyError, TypeError):
                cache["imports"] = None
        return cache["imports"]

    @property
    def stock(self):
        """Rulebook §5 stock helper (datamate.stock.Stock), or None when the shop keeps no stock snapshot."""
        cache = self.__dict__.setdefault("_shared", {})
        if "stock" not in cache:
            from datamate.stock import Stock
            try:
                cache["stock"] = Stock(self)
            except (ValueError, KeyError, TypeError):
                cache["stock"] = None
        return cache["stock"]

    @property
    def repair(self):
        """Rulebook §6 repair-book helper (datamate.repair.Repair), or None when the shop keeps no repair book."""
        cache = self.__dict__.setdefault("_shared", {})
        if "repair" not in cache:
            from datamate.repair import Repair
            try:
                cache["repair"] = Repair(self)
            except (ValueError, KeyError, TypeError):
                cache["repair"] = None
        return cache["repair"]

    @property
    def lots(self):
        """Rulebook §5 lots / expiry helper (datamate.lots.Lots), or None when the shop keeps no lot records."""
        cache = self.__dict__.setdefault("_shared", {})
        if "lots" not in cache:
            from datamate.lots import Lots
            try:
                cache["lots"] = Lots(self)
            except (ValueError, KeyError, TypeError):
                cache["lots"] = None
        return cache["lots"]

    def at(self, as_of: date) -> "Sales":
        """Same shop seen on another day: construction does not depend on as_of, only the queries do."""
        c = copy.copy(self)
        c.as_of = as_of
        return c

    # ---- construction helpers ----
    _CREATED = (r"(thoi gian|gio) (tao|lap)( don)?$", r"^gio( tao don| ban)?$", r"^thoi diem", r"^thoi gian$")

    def _created_hour(self) -> pd.Series | None:
        """Hour the order was created (rulebook: shifts go by creation time), from the first time-of-day column found."""
        tables = [self._lines_table] + ([self.p["orders"]["table"]] if self.p.get("orders") else [])
        for rx in self._CREATED:
            for tb in tables:
                for c in self._tables[tb].columns:
                    if not re.search(rx, norm_key(re.sub(r"(?<=[a-z])(?=[A-Z])", " ", str(c))).replace("_", " ")):
                        continue
                    ts = pd.to_datetime(self._order_field(tb, c), errors="coerce")
                    ok = ts.dropna()
                    if len(ok) and ((ok.dt.hour > 0) | (ok.dt.minute > 0)).mean() > 0.5:
                        return ts.dt.hour
        return None

    @staticmethod
    def _names_for_codes(products: pd.Series, tables: dict, own: str) -> dict | None:
        """{code: name} from a product table when the lines' product column holds codes like 'SP0012'."""
        vals = products.dropna().astype(str).str.strip()
        if vals.empty or vals.str.fullmatch(r"[A-Za-z]{1,5}[-_]?\d{2,}").mean() < 0.9:
            return None
        codes = set(vals.unique())
        for name, t in tables.items():
            if name == own:
                continue
            text = [c for c in t.columns if c != "_source" and (t[c].dtype == object or pd.api.types.is_string_dtype(t[c]))]
            key = next((c for c in text if t[c].astype(str).str.strip().isin(codes).mean() >= 0.9
                        and pd.Series(list(codes)).isin(set(t[c].astype(str).str.strip())).mean() >= 0.9), None)
            if key is None:
                continue
            cands = [c for c in text if c != key and c != "_source" and t[c].nunique() >= 0.9 * t[key].nunique()]
            if cands:  # the name column: called a name ('Tên', 'TenGoi', 'KH (tên)'), else the longest unique text
                named = [c for c in cands if re.search(r"\bten\b|\bname\b|tengoi|ten goi|ho ten",
                                                       norm_key(re.sub(r"(?<=[a-z])(?=[A-Z])", " ", str(c))))
                         and not re.search(r"cong ty|cty|cua hang|chi nhanh", norm_key(str(c)))]
                nm = (named or [max(cands, key=lambda c: t[c].astype(str).str.len().mean())])[0]
                return dict(zip(t[key].astype(str).str.strip(), t[nm]))
        return None

    @staticmethod
    def _full_names(products: pd.Series, tables: dict, own: str) -> dict | None:
        """{shorthand (folded): full name} from a shorthand table ('Ghi tắt' -> 'Tên hàng') covering most line items."""
        vals = set(products.dropna().astype(str).map(norm_key))
        for name, t in tables.items():
            if name == own:
                continue
            short = next((c for c in t.columns if re.search(r"ghi tat|viet tat|ten tat|ky hieu", norm_key(c))), None)
            full = next((c for c in t.columns if c != short and re.search(r"\bten\b|ten hang|ten day du", norm_key(c))), None)
            if short and full:
                m = {norm_key(a): str(b).strip() for a, b in zip(t[short], t[full]) if pd.notna(a) and pd.notna(b)}
                if vals and len(vals & set(m)) >= 0.5 * len(vals):
                    return m
        return None

    def _order_column(self, name_rx: str) -> tuple[str, str] | None:
        """(table, column) on the lines or orders table whose name matches, with few distinct values."""
        tables = [self._lines_table] + ([self.p["orders"]["table"]] if self.p.get("orders") else [])
        for tb in tables:
            for c in self._tables[tb].columns:
                n = norm_key(re.sub(r"(?<=[a-z])(?=[A-Z])", " ", str(c))).replace("_", " ").strip()
                if re.search(name_rx, n) and self._tables[tb][c].nunique() <= 50:
                    return tb, c
        return None

    def _order_field(self, table: str, col: str) -> pd.Series:
        if table == self._lines_table:  # flat sheet: blank cells repeat the order's first line (§8)
            return self.L[col].groupby(self.df["order"]).transform("first")
        o = self._tables[table]
        key = self.p["orders"]["order_id"]
        m = o.drop_duplicates(key).set_index(o.drop_duplicates(key)[key].astype(str).str.strip())[col]
        return self.df["order"].map(m)

    def _status(self) -> pd.Series:
        st = self.p.get("status")
        if not st:
            return pd.Series("completed", index=self.df.index)
        lookup = {norm_key(v): cat for cat in CATEGORIES for v in st.get(cat, [])}
        raw = self._order_field(st["table"], st["column"])
        cat = {v: lookup.get(norm_key(v), "completed") for v in raw.dropna().unique()}  # map distinct values once
        return raw.map(cat).fillna("completed")

    def _excluded_orders(self) -> set:
        df = self.df
        bad = set(df.loc[df["status"].isin(["cancelled", "returned"]), "order"])
        ret = self.p.get("returns") or {}
        if ret.get("negative_qty"):  # a returned line (negative qty) makes the whole order a returned order (§1)
            bad |= set(df.loc[df["qty"] < 0, "order"])
        if ret.get("table"):
            t = self._tables[ret["table"]]
            if ret.get("qty"):  # a table of every line with a 'returned qty' column: only rows with qty > 0 are returns
                t = t[pd.to_numeric(t[ret["qty"]], errors="coerce").fillna(0) > 0]
            bad |= set(t[ret["order_id"]].astype(str).str.strip())
        return bad

    _HONORIFIC = re.compile(r"^(?:a|anh|chi|c|em|e|co|chu|bac|ong|ba|thay)\s*[.\s]\s*", re.I)

    def _canonical_staff(self, staff: pd.Series) -> pd.Series:
        """Staff written with and without an honorific are one person: the roster's full name when one roster name
        ends with it, else the commonest spelling. Codes ('NV01') are left alone."""
        key = staff.map(lambda v: norm_key(self._HONORIFIC.sub("", norm_key(v))) if pd.notna(v) else None)
        roster = {}
        for name, t in self._tables.items():
            if name == self._lines_table:
                continue
            col = next((c for c in t.columns if re.fullmatch(r"(ho ten|ho va ten|ten|ten nhan vien|ten tho|nhan vien)",
                                                               norm_key(c))), None)
            if col:
                for full in t[col].dropna().astype(str):
                    roster.setdefault(norm_key(full).split()[-1], []).append(full.strip())
        names = {}
        for k in key.dropna().unique():
            full = roster.get(k.split()[-1]) if k else None
            if full and len(full) == 1 and len(k.split()) == 1:
                names[k] = full[0]
            else:
                names[k] = staff[key == k].mode().iloc[0]
        return key.map(names).where(staff.notna())

    def _base_qty(self, L: pd.DataFrame) -> pd.Series:
        lp, df = self.p["lines"], self.df
        if not lp.get("qty"):
            return df["qty"]
        if lp.get("base_qty"):
            return pd.to_numeric(L[lp["base_qty"]], errors="coerce").fillna(df["qty"])
        u, extra = self.p.get("units"), self.p.get("readme_units") or []
        if not (u or extra) or not lp.get("unit"):
            return df["qty"]
        factor = {(norm_key(a), norm_key(b)): f for a, b, f in extra}  # README conversions; the table wins below
        t = self._tables[u["table"]] if u else None
        for a, b, f in (zip(t[u["product"]], t[u["unit"]], t[u["factor"]]) if u else []):
            m = re.fullmatch(r"\s*([\d.,]+)\s*(.+?)\s*=\s*([\d.,]+)\s*(.+?)\s*", str(f))
            if m:  # base unit in the unit column, '1 thùng = 6 bịch' in the factor column
                factor[(norm_key(a), norm_key(m[2]))] = parse_number(m[3]) / (parse_number(m[1]) or 1)
                factor[(norm_key(a), norm_key(b))] = 1
            elif parse_number(f) is not None:
                factor[(norm_key(a), norm_key(b))] = parse_number(f)
        keys = [(norm_key(a), norm_key(b)) for a, b in zip(df["product"], L[lp["unit"]])]  # strings: NaN-safe
        return df["qty"] * pd.Series([factor.get(k, 1) for k in keys], index=df.index, dtype=float)

    # ---- queries ----
    def _in(self, s: date | None, e: date) -> pd.Series:
        d = self.df["day"]
        m = d.notna() & (d <= min(e, self.as_of))
        return m & (d >= s) if s else m

    @_period()
    def valid(self, s: date | None, e: date, product: str | None = None, catalog: str | None = None) -> pd.DataFrame:
        """Lines of orders that count as revenue (§1): not cancelled, not returned, ordered in the period.
        product: keep one item (name or code, spelling-insensitive); catalog: add that table's columns per line."""
        v = self.df[self._in(s, e) & ~self.df["bad"]]
        if product is not None:
            v = v[self.match(v["product"], product) | self.match(v["code"], product)]
        return self.with_catalog(v, catalog) if catalog else v

    @staticmethod
    def items(lines: pd.DataFrame) -> pd.DataFrame:
        """Lines that are goods: fee lines ('Phí phục vụ', 'Phí giao hàng') count in revenue but are no item (rulebook)."""
        return lines[~lines["product"].map(lambda x: pd.notna(x) and norm_key(x).startswith("phi "))]

    @staticmethod
    def match(series: pd.Series, value) -> pd.Series:
        """Mask of cells equal to value ignoring case, accents, spaces and punctuation ('PEPSI 330 ml' = 'Pepsi 330ml')."""
        key = _loose(value)
        return series.map(lambda x: _loose(x) == key if pd.notna(x) else False).astype(bool)

    def with_catalog(self, lines: pd.DataFrame, table: str, keys=("code", "product")) -> pd.DataFrame:
        """Join lines to a product table (groups, active ingredients...) on whichever column matches code or name;
        keys=("customer",) joins a customer table (customer groups). Goes through one bridge table when needed
        (lines carry names, the drug list only SKUs: names -> product list -> SKU -> drug list)."""
        cat = self._tables[table].drop(columns="_source", errors="ignore")
        sides = {k: lines[k].map(_loose) for k in keys}
        cover, col, side = _best_join(cat, sides)
        if cover < 0.5:
            for name, br in self._tables.items():
                if name in (table, self._lines_table) or len(br) > 20000:
                    continue
                c_br, c_col, c_side = _best_join(br, sides)
                if c_br < 0.5:
                    continue
                key = br[c_col].map(_loose)
                bridged = {f"{name}.{d}": sides[c_side].map(dict(zip(key, br[d].map(_loose)))).fillna("")
                           for d in br.columns if d not in (c_col, "_source") and _is_text(br[d])}
                cover, col, side = max((cover, col, side), _best_join(cat, bridged), key=lambda x: x[0])
                sides.update(bridged)
        if cover < 0.5:
            raise ValueError(f"không nối được bảng '{table}' với mã/tên hàng của dòng bán; tự nối theo cột phù hợp")
        cat = cat.assign(_k=cat[col].map(_loose)).drop_duplicates("_k")
        return lines.assign(_k=sides[side]).merge(cat, on="_k", how="left").drop(columns="_k").set_axis(lines.index)

    @_period()
    def orders(self, s: date | None, e: date) -> pd.DataFrame:
        """One row per order placed in the period, any status, with its line total."""
        d = self.df[self._in(s, e)]
        first = d.drop_duplicates("order").set_index("order")
        cols = ["date", "day", "customer", "walk_in", "staff", "payment", "channel", "status"]
        return first[cols].assign(amount=d.groupby("order")["amount"].sum()).reset_index()

    @_period()
    def revenue(self, s, e) -> int:
        return _money(self.valid(s, e)["amount"].sum())

    @_period()
    def order_count(self, s, e) -> int:
        return int(self.valid(s, e)["order"].nunique())

    @_period()
    def avg_order_value(self, s, e) -> int | None:
        n = self.order_count(s, e)
        return _money(self.revenue(s, e) / n) if n else None

    @_period()
    def qty(self, s, e, product: str | None = None) -> float:
        q = self.valid(s, e, product=product)["base_qty"].sum()
        return int(q) if float(q).is_integer() else float(q)

    @_period()
    def best_sellers(self, s, e, k: int = 1) -> list[str]:
        if not self.has_lines:
            return []
        v = self.items(self.valid(s, e))
        key = v["code"].map(lambda c: norm_key(c).replace(" ", "")).rename("key")  # 'Pepsi 330ml' = 'Pepsi 330 ml'
        g = v.groupby(key).agg(qty=("base_qty", "sum"), code=("code", "first"),
                               product=("product", lambda x: x.mode().iloc[0]))
        g = g.sort_values(["qty", "code"], ascending=[False, True])  # §9 ties: code ascending
        return g["product"].head(k).tolist()

    @_period()
    def cancel_rate(self, s, e) -> float | None:
        o = self.df[self._in(s, e)].drop_duplicates("order")  # every order placed in the period, any status
        return _half_up((o["status"] == "cancelled").mean() * 100, 2) if len(o) else None

    @_period()
    def cancelled_count(self, s, e) -> int:
        o = self.df[self._in(s, e)]
        return int(o.loc[o["status"] == "cancelled", "order"].nunique())

    def growth(self, cur: tuple, prev: tuple) -> float | None:
        r0 = self.revenue(*prev)
        return _half_up((self.revenue(*cur) - r0) / r0 * 100, 2) if r0 else None

    _PRICE = ("don gia", "don gia ban", "gia ban", "gia ban le", "gia san pham", "gia don vi", "gia 1 dv", "gia le",
              "gia niem yet", "gia", "price", "don gia d")

    def unit_price(self, day: date, product: str) -> float | None:
        """Rulebook: price on the lines of `product` in orders placed on `day`, per base unit, before line discount,
        any order status. None when the shop has no unit price column or the lines disagree."""
        if "price_col" not in self._shared:
            by = {re.sub(r"[^a-z0-9 ]", "", norm_key(re.sub(r"(?<=[a-z])(?=[A-Z])", " ", str(c))).replace("_", " ")).strip(): c
                  for c in self.L.columns if pd.api.types.is_numeric_dtype(self.L[c])}
            self._shared["price_col"] = next((by[n] for n in self._PRICE if n in by), None)
        col = self._shared["price_col"]
        if col is None:
            return None
        d = self.df[(self.df["day"] == day) & (self.match(self.df["product"], product) | self.match(self.df["code"], product))]
        d = d[d["qty"] > 0]
        if d.empty:
            return None
        per_base = pd.to_numeric(self.L.loc[d.index, col], errors="coerce") * d["qty"] / d["base_qty"]
        vals = per_base.dropna().round(2).unique()
        return float(vals[0]) if len(vals) == 1 else None

    def _line_cost(self) -> pd.Series | None:
        """Cost per sold unit recorded on each sale line ('Giá vốn', 'Giá vốn lúc bán'), or None."""
        if "cost_col" not in self._shared:
            self._shared["cost_col"] = next((c for c in self.L.columns if pd.api.types.is_numeric_dtype(self.L[c])
                                             and re.fullmatch(r"gia von( luc ban| hang)?", norm_key(
                                                 re.sub(r"(?<=[a-z])(?=[A-Z])", " ", str(c))).replace("_", " ").strip())),
                                            None)
        col = self._shared["cost_col"]
        return None if col is None else pd.to_numeric(self.L[col], errors="coerce")

    @_period()
    def gross_profit(self, s, e, by_product: bool = False):
        """Rulebook §5: revenue (§1) minus qty x the cost on each sale line; None without a line cost column."""
        cost = self._line_cost()
        if cost is None:
            return None
        v = self.valid(s, e)
        margin = v["amount"] - v["qty"] * cost.reindex(v.index).fillna(0)
        if not by_product:
            return float(margin.sum())
        items = self.items(v)
        key = items["code"].map(lambda c: norm_key(c).replace(" ", ""))  # spellings of one item together
        names = items.groupby(key)["product"].agg(lambda x: x.mode().iloc[0])
        g = margin.loc[items.index].groupby(key).sum()
        return g.set_axis(names.reindex(g.index).to_numpy())

    def expenses(self, s, e) -> float | None:
        """Everything in the shop's expense book dated in the period (rulebook: net profit takes all of it)."""
        for name, t in self._tables.items():
            if not re.search(r"chi phi|so chi|chi tieu|expense", norm_key(re.sub(r"(?<=[a-z])(?=[A-Z])", " ", name))):
                continue
            when = next((c for c in t.columns if pd.api.types.is_datetime64_any_dtype(t[c])), None)
            amount = next((c for c in t.columns if pd.api.types.is_numeric_dtype(t[c])
                           and re.search(r"tien|gia tri|chi|amount", norm_key(str(c)))), None)
            if when and amount:
                d = t[when].dt.date
                return float(pd.to_numeric(t.loc[(d >= s) & (d <= e), amount], errors="coerce").sum())
        return None

    def base_units(self) -> dict:
        """{product: base unit} from lines sold in the base unit (qty == base qty); products never sold so are absent."""
        d = self.df[self.df["unit"].notna() & (self.df["qty"] == self.df["base_qty"]) & (self.df["qty"] > 0)]
        if len(d):
            return {p: u.mode().iloc[0] for p, u in d.groupby("product")["unit"]}
        if not self.df["unit"].isna().all():
            return {}
        if "catalog_units" not in self._shared:  # same catalog for every as_of view
            self._shared["catalog_units"] = self._catalog_units()
        return self._shared["catalog_units"]

    def _catalog_units(self) -> dict:
        """Lines without a unit column: {product: base unit} from a catalog listing (nearly) every product sold."""
        prods = set(self.df["product"].dropna())
        code_of = self.df.dropna(subset=["product"]).drop_duplicates("product").set_index("product")["code"].astype(str)
        for name, t in self._tables.items():
            if name == self._lines_table:
                continue
            ucol = next((c for c in t.columns if re.fullmatch(r"(don vi co ban|dvt co ban|dv co ban|don vi tinh|dvt|don vi)",
                                                            norm_key(c).replace("_", " ").replace(".", ""))), None)
            if not ucol:
                continue
            for k in t.columns:
                if k in (ucol, "_source"):
                    continue
                unit = dict(zip(t[k].astype(str).str.strip(), t[ucol]))
                by_name = {p: unit.get(str(p).strip()) for p in prods}
                by_code = {p: unit.get(code_of.get(p, "")) for p in prods}
                for m in (by_name, by_code):
                    if sum(pd.notna(u) for u in m.values()) >= 0.9 * len(prods):
                        return {p: u for p, u in m.items() if pd.notna(u)}
        return {}

    @_period(1)
    def revenue_by(self, kind: str, s, e) -> dict:
        v = self.valid(s, e)
        if kind == "day":
            key = v["day"]
        elif kind == "month":
            key = v["date"].dt.strftime("%Y-%m")
        else:
            key = v[kind]
        if kind == "customer":  # walk-in orders belong to no customer (§1, §3)
            v, key = v[~v["walk_in"]], key[~v["walk_in"]]
        return {k: _money(x) for k, x in v.groupby(key)["amount"].sum().items()}

    @_period()
    def top_day(self, s, e) -> date | None:
        r = self.revenue_by("day", s, e)
        return min(r, key=lambda d: (-r[d], d)) if r else None
