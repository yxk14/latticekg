"""Serialize LatticeKG uncertain intervals as EDTF strings (ISO 8601-2:2019, Extended Date/Time Format).

Why: Biolink's `temporal_interval_qualifier` has range `time type` (a plain string), so a Biolink/KGX
edge cannot carry earliest/latest bounds or certainty levels. EDTF is the ISO standard for uncertain and
imprecise dates, so it is the natural lossless carrier for the lattice in KGX exports.

Endpoint encoding (level -> EDTF):
  E  exact day                    2019-08-15
  G  calendar month               2019-08
  G  calendar quarter             2019-35          (EDTF level 2 sub-year groupings: 33..36 = Q1..Q4)
  G  calendar year                2019
  G  any other day range          [2019-08-03..2019-10-15]   (EDTF level 2 'one of a set')
  R  half-open range              [2020-02-10..]   or  [..2020-02-10]
  U  unknown                      (empty)          e.g. '2019-08/'  = end unknown
  open-ended (still in force)     ..               e.g. '2021-06-01/..'
Interval = start '/' end. A fact with both endpoints unknown gets no qualifier (None).
Round trip is exact for E, G and U; an R bound with both sides finite comes back as G, and the anchor of a
relative bound (which fact it is relative to) lives in the RDF graph, not in the string.
"""
from __future__ import annotations
import re
from calendar import monthrange
from datetime import date, timedelta
from lattice import Bound, Level, DAY0, NEG_INF, POS_INF


def _day(n: int) -> date:
    return DAY0 + timedelta(days=n)


def _num(x: date) -> int:
    return (x - DAY0).days


def endpoint(b: Bound) -> str:
    if b.level == Level.U or (b.lo <= NEG_INF and b.hi >= POS_INF):
        return ""
    if b.level == Level.E:
        return _day(b.lo).isoformat()
    lo_inf, hi_inf = b.lo <= NEG_INF, b.hi >= POS_INF
    if lo_inf or hi_inf:
        return f"[..{_day(b.hi).isoformat()}]" if lo_inf else f"[{_day(b.lo).isoformat()}..]"
    a, z = _day(b.lo), _day(b.hi)
    if b.level == Level.G and a.day == 1:
        if a.year == z.year and a.month == z.month and z.day == monthrange(z.year, z.month)[1]:
            return f"{a.year:04d}-{a.month:02d}"
        if a.year == z.year and a.month == 1 and (z.month, z.day) == (12, 31):
            return f"{a.year:04d}"
        if a.year == z.year and a.month in (1, 4, 7, 10) and z.month == a.month + 2 and z.day == monthrange(z.year, z.month)[1]:
            return f"{a.year:04d}-{33 + (a.month - 1) // 3}"
    return f"[{a.isoformat()}..{z.isoformat()}]"


def interval(start: Bound, end: Bound, open_ended: bool = False) -> str | None:
    s, e = endpoint(start), (".." if open_ended else endpoint(end))
    if s == "" and e == "":
        return None
    return f"{s}/{e}"


_DAY = r"\d{4}-\d{2}-\d{2}"
PATTERN = re.compile(rf"^(|{_DAY}|\d{{4}}|\d{{4}}-(0[1-9]|1[0-2]|3[3-6])|\[({_DAY})?\.\.({_DAY})?\])/(|\.\.|{_DAY}|\d{{4}}|\d{{4}}-(0[1-9]|1[0-2]|3[3-6])|\[({_DAY})?\.\.({_DAY})?\])$")


def parse_endpoint(s: str) -> Bound:
    if s in ("", ".."):
        return Bound(Level.U)
    if re.fullmatch(_DAY, s):
        n = _num(date.fromisoformat(s)); return Bound(Level.E, n, n)
    if re.fullmatch(r"\d{4}", s):
        y = int(s); return Bound(Level.G, _num(date(y, 1, 1)), _num(date(y, 12, 31)))
    m = re.fullmatch(r"(\d{4})-(\d{2})", s)
    if m:
        y, k = int(m.group(1)), int(m.group(2))
        if 33 <= k <= 36:
            m0 = 1 + 3 * (k - 33); m1 = m0 + 2
            return Bound(Level.G, _num(date(y, m0, 1)), _num(date(y, m1, monthrange(y, m1)[1])))
        return Bound(Level.G, _num(date(y, k, 1)), _num(date(y, k, monthrange(y, k)[1])))
    m = re.fullmatch(rf"\[({_DAY})?\.\.({_DAY})?\]", s)
    if m:
        lo = _num(date.fromisoformat(m.group(1))) if m.group(1) else NEG_INF
        hi = _num(date.fromisoformat(m.group(2))) if m.group(2) else POS_INF
        return Bound(Level.G if (m.group(1) and m.group(2)) else Level.R, lo, hi)
    raise ValueError(f"not a LatticeKG EDTF endpoint: {s!r}")


def parse_interval(s: str) -> tuple[Bound, Bound, bool]:
    if not PATTERN.match(s):
        raise ValueError(f"not a LatticeKG EDTF interval: {s!r}")
    a, b = s.split("/")
    return parse_endpoint(a), parse_endpoint(b), b == ".."


if __name__ == "__main__":
    from lattice import d
    cases = [(Bound(Level.E, d("2019-08-15"), d("2019-08-15")), Bound(Level.U), False),
             (Bound(Level.G, d("2019-08-01"), d("2019-08-31")), Bound(Level.U), False),
             (Bound(Level.G, d("2019-10-01"), d("2019-12-31")), Bound(Level.G, d("2019-10-01"), d("2019-12-31")), False),
             (Bound(Level.G, d("2019-01-01"), d("2019-12-31")), Bound(Level.U), False),
             (Bound(Level.G, d("2019-08-03"), d("2019-10-15")), Bound(Level.U), False),
             (Bound(Level.R, d("2020-02-10"), POS_INF), Bound(Level.U), False),
             (Bound(Level.E, d("2021-06-01"), d("2021-06-01")), Bound(Level.U), True),
             (Bound(Level.U), Bound(Level.E, d("2006-01-01"), d("2006-01-01")), False)]
    ok = True
    for s, e, op in cases:
        txt = interval(s, e, op); s2, e2, op2 = parse_interval(txt)
        good = (s2, e2 if not op else Bound(Level.U), op2) == (s, e if not op else Bound(Level.U), op)
        ok &= good
        print(f"{txt:40s} round trip {'ok' if good else 'FAILED'}")
    print("EDTF ROUND TRIP PASSED" if ok else "EDTF ROUND TRIP FAILED")
    raise SystemExit(0 if ok else 1)
