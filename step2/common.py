"""Shared paths, config, and FAERS partial-date -> lattice-bound conversion."""
import json, re, os, datetime as dt
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CFG = json.load(open(ROOT / os.environ.get("LKG_CONFIG", "config.json")))
DATA = ROOT / os.environ.get("LKG_DATA", "data")
RAW, PROC = DATA / "raw", DATA / "processed"
RES = ROOT / os.environ.get("LKG_RESULTS", "results")
for p in (RAW, PROC, RES):
    p.mkdir(parents=True, exist_ok=True)

DAY0 = dt.date(2000, 1, 1)
LEVELS = {"E": 0, "G": 1, "R": 2, "U": 3}


def day(d: dt.date) -> int:
    return (d - DAY0).days


def to_date(n: int) -> str:
    return (DAY0 + dt.timedelta(days=int(n))).isoformat()


def iso_day(s: str) -> int:
    return day(dt.date.fromisoformat(s))


def parse_partial(s):
    """FAERS date string (YYYY, YYYYMM or YYYYMMDD) -> (lo, hi, level, granularity) in days.
    Returns None when missing or implausible. This is where real FAERS data meets the lattice:
    an 8-digit date is Exact, a 6- or 4-digit date is Granular (month / year)."""
    s = str(s or "").strip().split(".")[0]
    if not re.fullmatch(r"\d{4}(\d{2}(\d{2})?)?", s):
        return None
    y = int(s[:4])
    if y < 1950 or y > 2030:
        return None
    try:
        if len(s) == 8:
            d = dt.date(y, int(s[4:6]), int(s[6:8])); n = day(d)
            return (n, n, "E", "day")
        if len(s) == 6:
            m = int(s[4:6])
            a = dt.date(y, m, 1); b = dt.date(y + (m == 12), m % 12 + 1, 1) - dt.timedelta(days=1)
            return (day(a), day(b), "G", "month")
        return (day(dt.date(y, 1, 1)), day(dt.date(y, 12, 31)), "G", "year")
    except ValueError:
        return None


def quarter_range(n: int):
    d = DAY0 + dt.timedelta(days=int(n)); q = (d.month - 1) // 3
    a = dt.date(d.year, 3 * q + 1, 1)
    b = dt.date(d.year + (q == 3), (3 * q + 3) % 12 + 1, 1) - dt.timedelta(days=1)
    return day(a), day(b)


def month_range(n: int):
    d = DAY0 + dt.timedelta(days=int(n)); a = dt.date(d.year, d.month, 1)
    b = dt.date(d.year + (d.month == 12), d.month % 12 + 1, 1) - dt.timedelta(days=1)
    return day(a), day(b)


def year_range(n: int):
    d = DAY0 + dt.timedelta(days=int(n))
    return day(dt.date(d.year, 1, 1)), day(dt.date(d.year, 12, 31))


def quarter_key(s: str):
    """'2016Q1' -> (2016, 1)"""
    m = re.fullmatch(r"(\d{4})[qQ]([1-4])", s.strip())
    return (int(m.group(1)), int(m.group(2)))


def log(*a):
    print("[latticekg]", *a, flush=True)
