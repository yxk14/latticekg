"""Stage S6: results/SUMMARY_step3.md from the JSON results of stages S1-S5."""
import json
from common3 import RES, log

REPS = ["text", "plain_kg", "graphiti_ingest", "graphiti_receipt", "latticekg"]
NAMES = {"text": "report text", "plain_kg": "ordinary KG", "graphiti_ingest": "Graphiti (loaded today)",
         "graphiti_receipt": "Graphiti (FDA receipt as created_at)", "latticekg": "LatticeKG"}


def load(n):
    try:
        return json.load(open(RES / n))
    except FileNotFoundError:
        return None


def cell(d, k="accuracy"):
    return "" if not d else f"{d[k]:.3f}"


if __name__ == "__main__":
    out = ["# LatticeKG Step 3 results (RTX 5090)\n"]
    S = load("items_stats.json")
    if S:
        out += ["## Question sets\n", "```", json.dumps(S, indent=1), "```", ""]
    E = load("llm_eval.json")
    if E:
        D = E["detail"]
        out += ["## Local LLMs answering from five representations of the same facts\n",
                "Accuracy (Brier in brackets; lower Brier is better). A = known as of t, B = onset within window, "
                "C = fatal as of t (balanced), N1/N2 = non-temporal controls.\n",
                "Accuracy scores the reported probability (p >= 0.5 means yes), so a 'possible' answer with p = 0.5 counts as a yes; "
                "'B exact' is the plain categorical accuracy where 'possible' is wrong whenever the hidden onset settles the question. "
                "The probability is reconciled with the stated answer at parsing time (see parse_answer in common3.py). "
                "The '+thinking' rows are a 200-items-per-set random subset with reasoning enabled.\n"]
        for m, reps in D.items():
            out += [f"### {m}\n", "| Representation | A | A traps | B | B exact | B open items | C | N1 | N2 | confidently wrong (A, B, C) | unparsed |",
                    "|---|---|---|---|---|---|---|---|---|---|---|"]
            for rep in REPS:
                s = reps.get(rep)
                if not s:
                    continue
                trap = s.get("A traps (reaction happened before t, reported after t)")
                cw = " / ".join(cell(s.get(k), "confidently_wrong") for k in ("A", "B", "C"))
                unp = max((s[k]["unparsed"] for k in ("A", "B", "C", "N1", "N2") if s.get(k)), default=0)
                b = s.get("B")
                out.append(f"| {NAMES[rep]} | {cell(s.get('A'))} | {cell(trap)} | {cell(b)}" + (f" ({b['brier']:.3f})" if b else "") +
                           f" | {cell(b, 'exact_accuracy') if b and 'exact_accuracy' in b else ''} | {cell(s.get('B items the lattice leaves open'))} | {cell(s.get('C'))} | {cell(s.get('N1'))} | {cell(s.get('N2'))} | {cw} | {unp:.3f} |")
            out.append("")
        out += ["### Headline: temporal sets vs non-temporal controls\n", "```", json.dumps(E["headline"], indent=1), "```", ""]
    BX = load("box_embed.json")
    if BX:
        out += ["## Box vs point embeddings for onset narrowing (Phase 2 preview)\n", f"Setup: {BX['setup']}\n",
                "| Method | coverage | width ratio | interval score | rare drugs | common drugs | empty joins |", "|---|---|---|---|---|---|---|"]
        f = lambda v: f"{v[0]:.3f} ± {v[1]:.3f}" if isinstance(v, list) else f"{v:.3f}"
        for k, v in BX.items():
            if isinstance(v, dict) and "all" in v:
                a = v["all"]
                out.append(f"| {k} | {f(a['coverage'])} | {f(a['width_ratio'])} | {f(a['interval_score'])} | "
                           f"{f(v['rare_drugs']['interval_score'])} | {f(v['common_drugs']['interval_score'])} | {f(v['empty_joins']) if 'empty_joins' in v else ''} |")
        out.append("")
    GR = load("graphiti_check.json")
    if GR:
        out += ["## Real Graphiti on real FAERS report versions\n", "```", json.dumps(GR, indent=1), "```", ""]
    NL = load("neo4j_latency.json")
    if NL:
        out += ["## As-of cut in Neo4j (LPG relationship properties)\n", "| Query | no index median / p95 ms | range index median / p95 ms |", "|---|---|---|"]
        for k in NL.get("no_index", {}):
            a, b = NL["no_index"][k], NL["with_range_index"].get(k, {})
            out.append(f"| {k} | {a['median_ms']} / {a['p95_ms']} | {b.get('median_ms')} / {b.get('p95_ms')} |")
        out += ["", f"Edges loaded: {NL.get('edges_loaded'):,}; load time {NL.get('load_minutes')} min.", ""]
    (RES / "SUMMARY_step3.md").write_text("\n".join(out)); log("results/SUMMARY_step3.md written")
