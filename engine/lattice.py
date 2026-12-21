"""LatticeKG core: time-certainty lattice, three-valued comparison, as-of cut, sampling.

Time is measured in integer days since 2015-01-01 (DAY0). A bound is a closed range
[lo, hi] of days plus a certainty level; None for lo/hi means unbounded.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from datetime import date, timedelta
from enum import IntEnum
import random

DAY0 = date(2015, 1, 1)
NEG_INF, POS_INF = -10**9, 10**9


def d(s: str) -> int:
    """'2020-02-10' -> day number."""
    y, m, dd = map(int, s.split("-"))
    return (date(y, m, dd) - DAY0).days


def show(n: int) -> str:
    if n <= NEG_INF:
        return "-inf"
    if n >= POS_INF:
        return "+inf"
    return (DAY0 + timedelta(days=n)).isoformat()


class Level(IntEnum):
    U = 0  # unknown
    R = 1  # relative (only an order to another event)
    G = 2  # granular (within a calendar unit)
    E = 3  # exact


class TV(IntEnum):
    """Three-valued verdict."""
    FALSE = 0
    POSSIBLE = 1
    TRUE = 2


@dataclass(frozen=True)
class Bound:
    level: Level
    lo: int = NEG_INF
    hi: int = POS_INF

    def __post_init__(self):
        if self.level == Level.E and self.lo != self.hi:
            raise ValueError("exact bound needs lo == hi")

    @property
    def empty(self) -> bool:
        return self.lo > self.hi

    def width(self) -> int:
        return self.hi - self.lo

    # ----- lattice operations on bounds -----
    @staticmethod
    def from_range(lo: int, hi: int) -> "Bound":
        """Level implied by the shape of a range: equal ends -> E, both finite -> G,
        one side open -> R (half-bounded, e.g. 'after D started'), both open -> U.
        lo > hi is allowed and denotes a conflict (empty range)."""
        if lo == hi:
            return Bound(Level.E, lo, hi)
        if lo > NEG_INF and hi < POS_INF:
            return Bound(Level.G, lo, hi)
        if lo > NEG_INF or hi < POS_INF:
            return Bound(Level.R, lo, hi)
        return Bound(Level.U, lo, hi)

    def join(self, other: "Bound") -> "Bound":
        """Merge two sources (more knowledge): intersect the ranges. Empty result = conflict."""
        return Bound.from_range(max(self.lo, other.lo), min(self.hi, other.hi))

    def meet(self, other: "Bound") -> "Bound":
        """Common knowledge of two descriptions (less knowledge): hull of the ranges."""
        return Bound.from_range(min(self.lo, other.lo), max(self.hi, other.hi))

    def refines(self, other: "Bound") -> bool:
        """self is at least as informative as other (range inclusion)."""
        return other.lo <= self.lo and self.hi <= other.hi


def is_conflict(b: Bound) -> bool:
    return b.lo > b.hi


@dataclass
class Fact:
    fid: str
    pred: str
    subj: str
    obj: str
    start: Bound
    end: Bound
    recorded: int
    conf: float = 1.0
    kl: str = "knowledge_assertion"
    note: str = ""

    def position(self) -> str:
        return f"({self.start.level.name},{self.end.level.name})"


# ---------- three-valued comparisons (Proposition 2) ----------
def before(a: Bound, b: Bound) -> TV:
    """Is the time point described by a strictly before the one described by b?"""
    if a.hi < b.lo:
        return TV.TRUE
    if a.lo >= b.hi:
        return TV.FALSE
    return TV.POSSIBLE


def holds_at(f: Fact, t: int, cap: int | None = None) -> TV:
    """Does fact f's validity interval contain time t?
    An open end (still in force, nothing in the snapshot supersedes it) is known to last at
    least until the query time `cap`, so t <= cap counts as covered."""
    s = TV.TRUE if f.start.hi <= t else (TV.FALSE if f.start.lo > t else TV.POSSIBLE)
    if f.end.hi >= POS_INF and cap is not None and t <= cap:
        e = TV.TRUE
    else:
        e = TV.TRUE if f.end.lo >= t else (TV.FALSE if f.end.hi < t else TV.POSSIBLE)
    return TV(min(s, e))


# ---------- as-of cut (Proposition 1) ----------
def as_of(facts: list[Fact], tq: int) -> list[Fact]:
    return [f for f in facts if f.recorded <= tq]


# ---------- possible-world sampling ----------
def sample_point(b: Bound, rng: random.Random, lo_cap: int, hi_cap: int) -> int:
    lo = b.lo if b.lo > NEG_INF else lo_cap
    hi = b.hi if b.hi < POS_INF else hi_cap
    return rng.randint(lo, hi)


def p_before_uniform(a: Bound, b: Bound) -> float:
    """Exact P(a < b) for independent uniform integer days (used to check the sampler)."""
    tot = good = 0
    for x in range(a.lo, a.hi + 1):
        n_b = b.hi - b.lo + 1
        tot += n_b
        good += max(0, b.hi - max(b.lo, x + 1) + 1)
    return good / tot
