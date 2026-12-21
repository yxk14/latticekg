"""SVG renderers for real FAERS cases as LatticeKG graphs (no plotting libraries needed).

render_case(c)  -> two-panel SVG: (a) the case as a graph, (b) the same facts on the valid-time axis,
                   with report versions on the recorded-time lane underneath
render_drug(d)  -> one drug's neighbourhood: its most-reported reactions, edge width ~ number of cases,
                   and for each edge the share of onsets known exactly / to a calendar unit / only relatively
render_schema(m)-> the exported graph's schema with real node and edge counts (from kg_metrics.json)
All take plain dicts (results/case_examples.json, results/kg_metrics.json), so the report can be rebuilt
from the JSON alone.
"""
from datetime import date, timedelta
from html import escape

C = dict(E="#2563eb", G="#d97706", R="#7c3aed", U="#9ca3af", case="#111827", drug="#059669", pt="#dc2626",
         rep="#64748b", ink="#111827", mute="#6b7280", line="#cbd5e1", bg="#ffffff")
LEVEL = {"E": "exact day", "G": "calendar unit", "R": "relative bound", "U": "unknown"}


def _t(x, y, s, size=10, anchor="start", color=None, weight=None, italic=False):
    w = f' font-weight="{weight}"' if weight else ""
    it = ' font-style="italic"' if italic else ""
    return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" text-anchor="{anchor}" fill="{color or C["ink"]}"{w}{it}>{escape(str(s))}</text>'


def _short(s, n=26):
    s = str(s)
    return s if len(s) <= n else s[: n - 1] + "…"


def _node(x, y, label, sub, color, w=118, h=34):
    n = max(12, int(w / 6.2))
    return (f'<rect x="{x - w / 2:.1f}" y="{y - h / 2:.1f}" width="{w}" height="{h}" rx="7" fill="#fff" stroke="{color}" stroke-width="1.6"/>'
            + _t(x, y - 2, _short(label, n), 9.5, "middle", color, "700")
            + (_t(x, y + 10, _short(sub, int(n * 1.25)), 8, "middle", C["mute"]) if sub else ""))


def _edge(x1, y1, x2, y2, label=None, color=None, dash=False, lx=None, ly=None, width=1.3):
    d = ' stroke-dasharray="4 3"' if dash else ""
    s = f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{color or C["line"]}" stroke-width="{width}"{d} marker-end="url(#arr)"/>'
    if label:
        s += _t(lx if lx is not None else (x1 + x2) / 2, ly if ly is not None else (y1 + y2) / 2 - 3, label, 7.6, "middle", C["mute"])
    return s


DEFS = ('<defs><marker id="arr" markerWidth="7" markerHeight="7" refX="6" refY="3.5" orient="auto">'
        '<path d="M0,0 L7,3.5 L0,7 z" fill="#94a3b8"/></marker></defs>')


def render_case(c, title=None):
    W, H = 760, 330
    s = [f'<svg viewBox="0 0 {W} {H}" width="{W}" xmlns="http://www.w3.org/2000/svg" font-family="Inter,Helvetica,Arial,sans-serif">', DEFS,
         f'<rect width="{W}" height="{H}" fill="{C["bg"]}"/>']
    if title:
        s.append(_t(10, 16, title, 11, weight="700"))
    # ---------- (a) graph ----------
    s.append(_t(10, 34, "(a) the case as a graph", 9, color=C["mute"], italic=True))
    cx, cy = 190, 180
    s.append(_node(cx, cy, f"Case {c['caseid']}", "biolink:Case", C["case"]))
    dx, dy = 190, 70
    sub = " · ".join(x for x in [f"RXNORM:{c['rxcui']}" if c.get("rxcui") else "", f"ATC:{c['atc']}" if c.get("atc") else ""] if x)
    s.append(_node(dx, dy, c["drug"], sub or "biolink:Drug", C["drug"], w=176))
    st = c.get("start")
    s.append(_edge(cx, cy - 17, dx, dy + 17, f"TreatmentEpisode {st['edtf'] if st else ''}", C["drug"], lx=cx + 6, ly=(cy + dy) / 2 + 3))
    pts = c["pts"][:4]
    ys = [70 + i * (190 / max(len(pts) - 1, 1)) for i in range(len(pts))] if len(pts) > 1 else [130]
    for (p, y) in zip(pts, ys):
        s.append(_node(380, y, p["name"], "MedDRA PT", C["pt"], w=126))
        s.append(_edge(dx + 88, dy, 380 - 63, y, None, C["pt"]))
        s.append(_t(380 + 63, y + 26, f"has_adverse_event · {c['onset']['edtf'] or '(no onset date)'} · rec. {p.get('first_recorded', '')}", 7.4, "end",
                       C["pt"] if p.get("first_recorded") and p["first_recorded"] != c["versions"][0]["fda"] else C["mute"]))
    vs = c["versions"]
    vy = [130 + i * 46 for i in range(len(vs))]
    for v, y in zip(vs, vy):
        s.append(_node(56, y + 40, f"report v{v['version']}", f"received {v['fda']}", C["rep"], w=108))
        s.append(_edge(56 + 54, y + 40, cx - 59, cy + (8 if y > 150 else -4), None, C["rep"], dash=True))
    if c.get("fatal_first"):
        s.append(_node(cx, 290, "death", "outcome", C["pt"], w=90))
        s.append(_edge(cx, cy + 17, cx, 290 - 17, f"FatalOutcome  rec. {c['fatal_first']}", C["pt"], lx=cx + 8, ly=245))
    # ---------- (b) timeline ----------
    x0, x1 = 575, 725
    s.append(_t(470, 34, "(b) valid time (top) and recorded time (bottom)", 9, color=C["mute"], italic=True))
    days = [c["onset"]["lo"], c["onset"]["hi"], c["init"]] + [v["fda_n"] for v in vs]
    if st:
        days += [st["lo"], st["hi"]]
    if c.get("fatal_first_n"):
        days.append(c["fatal_first_n"])
    days = [d for d in days if d is not None]
    lo, hi = min(days) - 10, max(days) + 10
    X = lambda d: x0 + (d - lo) / max(hi - lo, 1) * (x1 - x0)
    s.append(f'<line x1="{x0}" y1="270" x2="{x1}" y2="270" stroke="{C["ink"]}"/>')
    base = date(2000, 1, 1)
    for k in range(5):
        d = lo + k * (hi - lo) / 4
        s.append(f'<line x1="{X(d):.1f}" y1="270" x2="{X(d):.1f}" y2="274" stroke="{C["ink"]}"/>')
        s.append(_t(X(d), 284, (base + timedelta(days=int(d))).strftime("%Y-%m"), 7.5, "middle", C["mute"]))
    lanes = [("therapy start", st, 70), ("reaction onset", c["onset"], 120)]
    for name, b, y in lanes:
        s.append(_t(x0 - 6, y + 4, name, 8.5, "end"))
        if not b or b.get("lo") is None and b.get("hi") is None:
            s.append(_t(x0 + 4, y + 4, "not recorded", 8, color=C["mute"], italic=True)); continue
        col = C[b["level"]]
        a = X(b["lo"]) if b.get("lo") is not None else x0
        z = X(b["hi"]) if b.get("hi") is not None else x1
        if b["level"] == "E" or abs(z - a) < 3:
            s.append(f'<circle cx="{a:.1f}" cy="{y}" r="5" fill="{col}"/>')
        else:
            s.append(f'<rect x="{a:.1f}" y="{y - 6}" width="{max(z - a, 3):.1f}" height="12" rx="3" fill="{col}" fill-opacity="0.25" stroke="{col}"/>')
        s.append(_t(min(a, x1 - 60), y - 10, f"{LEVEL[b['level']]}: {b.get('edtf') or ''}", 7.6, color=col))
    if c.get("fatal_first_n"):
        y = 170; s.append(_t(x0 - 6, y + 4, "death (valid time)", 8.5, "end"))
        a = X(c["onset"]["lo"]) if c["onset"].get("lo") is not None else x0; z = X(c["fatal_first_n"])
        s.append(f'<rect x="{a:.1f}" y="{y - 6}" width="{max(z - a, 3):.1f}" height="12" rx="3" fill="{C["R"]}" fill-opacity="0.18" stroke="{C["R"]}" stroke-dasharray="3 2"/>')
        s.append(_t(a, y - 10, "relative: after onset, before reported", 7.6, color=C["R"]))
    s.append(_t(x0 - 6, 236, "reports received", 8.5, "end"))
    for v in vs:
        xv = X(v["fda_n"])
        s.append(f'<line x1="{xv:.1f}" y1="226" x2="{xv:.1f}" y2="246" stroke="{C["rep"]}" stroke-width="2"/>')
        s.append(_t(xv, 222, f"v{v['version']}" + (" (fatal)" if v["fatal"] else ""), 7.6, "middle", C["pt"] if v["fatal"] else C["rep"]))
    s.append(_t(470, 306, "Shaded bar = the range the date must lie in; its color is the certainty level.", 7.6, color=C["mute"]))
    s.append("</svg>")
    return "".join(s)


def render_drug(d):
    W, H = 760, 420
    s = [f'<svg viewBox="0 0 {W} {H}" width="{W}" xmlns="http://www.w3.org/2000/svg" font-family="Inter,Helvetica,Arial,sans-serif">', DEFS,
         f'<rect width="{W}" height="{H}" fill="{C["bg"]}"/>']
    import math
    cx, cy, R = 285, 210, 150
    sub = " · ".join(x for x in [f"RXNORM:{d['rxcui']}" if d.get("rxcui") else "", f"ATC:{d['atc']}" if d.get("atc") else ""] if x)
    top = d["reactions"][:10]; mx = max(r["cases"] for r in top)
    for i, r in enumerate(top):
        a = -math.pi / 2 + 2 * math.pi * i / len(top)
        x, y = cx + 1.3 * R * math.cos(a), cy + 1.18 * R * math.sin(a)
        w = 1 + 7 * r["cases"] / mx
        s.append(f'<line x1="{cx}" y1="{cy}" x2="{x:.1f}" y2="{y:.1f}" stroke="#94a3b8" stroke-width="{w:.1f}" stroke-opacity="0.7"/>')
        # level mix bar at the middle of the edge
        mxp, myp = cx + 0.92 * R * math.cos(a), cy + 0.72 * R * math.sin(a) - 9; bx = mxp - 22
        off = 0
        for lv in ("E", "G", "R"):
            f = r["level_share"].get(lv, 0)
            if f > 0:
                s.append(f'<rect x="{bx + off:.1f}" y="{myp - 4:.1f}" width="{44 * f:.1f}" height="8" fill="{C[lv]}"/>'); off += 44 * f
        s.append(f'<rect x="{bx:.1f}" y="{myp - 4:.1f}" width="44" height="8" fill="none" stroke="#fff" stroke-width="0.8"/>')
        s.append(_node(x, y, r["name"], f"{r['cases']:,} cases", C["pt"], w=132, h=32))
    s.append(_node(cx, cy, d["drug"], sub, C["drug"], w=150, h=40))
    lx = 560
    s.append(_t(lx, 40, _short(d["drug"], 34), 10, weight="700"))
    s.append(_t(lx, 56, f"{d['cases']:,} cases · {d['edges']:,} adverse-event edges", 8.5, color=C["mute"]))
    s.append(_t(lx, 70, "10 most-reported reactions shown", 8.5, color=C["mute"]))
    s.append(_t(lx, 84, "edge width = number of cases", 8.5))
    s.append(_t(lx, 104, "bar on each edge = how the onset is known:", 8.5))
    for k, lv in enumerate(("E", "G", "R")):
        s.append(f'<rect x="{lx}" y="{114 + 18 * k}" width="12" height="10" fill="{C[lv]}"/>')
        s.append(_t(lx + 18, 123 + 18 * k, {"E": "exact day", "G": "month / year", "R": "no date: relative bound only"}[lv], 8.5))
    s.append(_t(lx, 186, "Every edge also carries:", 8.5, weight="700"))
    for k, line in enumerate(["temporal_interval_qualifier (EDTF)", "recorded time (first FDA receipt)",
                              "knowledge_level = observation", "agent_type = manual_agent", "source = infores:faers"]):
        s.append(_t(lx + 6, 202 + 14 * k, "· " + line, 8.2, color=C["mute"]))
    lv = d["level_share"]
    s.append(_t(lx, 290, "All edges of this drug:", 8.5, weight="700"))
    off = 0
    for k in ("E", "G", "R"):
        f = lv.get(k, 0)
        s.append(f'<rect x="{lx + off:.1f}" y="298" width="{200 * f:.1f}" height="14" fill="{C[k]}"/>')
        if f > 0.08:
            s.append(_t(lx + off + 100 * f, 309, f"{100 * f:.0f}%", 8, "middle", "#fff", "700"))
        off += 200 * f
    s.append("</svg>")
    return "".join(s)


def render_schema(m):
    W, H = 760, 250
    sc = m["scale"]; pos = m["time"]["lattice_position_share"]
    s = [f'<svg viewBox="0 0 {W} {H}" width="{W}" xmlns="http://www.w3.org/2000/svg" font-family="Inter,Helvetica,Arial,sans-serif">', DEFS,
         f'<rect width="{W}" height="{H}" fill="{C["bg"]}"/>']
    s.append(_node(110, 70, "Drug", f"{sc['nodes:drug']:,} nodes", C["drug"], w=140, h=38))
    s.append(_node(470, 70, "PhenotypicFeature", f"{sc['nodes:reaction']:,} reactions", C["pt"], w=160, h=38))
    s.append(_node(110, 190, "Case", f"{sc['nodes:case']:,} nodes", C["case"], w=140, h=38))
    s.append(_node(470, 190, "death", "outcome node", C["pt"], w=120, h=38))
    s.append(_edge(180, 70, 390, 70, None, C["drug"], width=3))
    s.append(_t(285, 58, f"has_adverse_event · {sc['edges:has_adverse_event']:,} edges", 9, "middle", weight="700"))
    s.append(_edge(180, 190, 410, 190, None, C["pt"], width=2))
    s.append(_t(295, 178, f"has_phenotype (fatal) · {sc['edges:fatal_outcome']:,} edges", 9, "middle", weight="700"))
    s.append(_edge(110, 172, 110, 90, None, C["rep"], dash=True))
    s.append(_t(118, 135, "provenance: lkg_case_id on every edge", 8, color=C["mute"]))
    lx = 590
    s.append(_t(lx, 40, "Onset known as (all edges)", 9, weight="700"))
    for k, (key, lab) in enumerate((("EU", "exact day"), ("GU", "month / year"), ("RU", "relative bound only"))):
        f = pos.get(key, 0); col = C[key[0]]
        s.append(f'<rect x="{lx}" y="{52 + 26 * k}" width="{150 * f:.1f}" height="14" fill="{col}"/>')
        s.append(_t(lx + 150 * f + 5, 63 + 26 * k, f"{100 * f:.0f}%", 8.5))
        s.append(_t(lx, 50 + 26 * k + 26 - 2, lab, 7.6, color=C["mute"]))
    s.append(_t(lx, 150, f"EDTF qualifier on {100 * m['time']['edges_with_EDTF_qualifier']:.0f}% of edges", 8.5))
    s.append(_t(lx, 166, f"invalid EDTF strings: {m['time']['EDTF_invalid']}", 8.5))
    il = m["interlinking"]
    s.append(_t(lx, 190, f"drugs with RxNorm id: {100 * il['drugs_with_RxNorm_id']:.0f}%", 8.5))
    s.append(_t(lx, 206, f"drugs with ATC class: {100 * il['drugs_with_ATC_class']:.0f}%", 8.5))
    s.append(_t(lx, 222, f"AE edges with RxNorm drug: {100 * il['adverse_event_edges_with_RxNorm_subject']:.1f}%", 8.5))
    s.append("</svg>")
    return "".join(s)
