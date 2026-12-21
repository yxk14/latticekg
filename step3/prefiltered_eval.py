"""Two extra baseline representations for the oracle-retrieval LLM experiment (sets A and C only).

  graphiti_receipt_filtered  the graphiti_receipt rendering (created_at = FDA receipt), keeping only edges whose
                             created_at is <= the question's as-of date t: the pre-filter LatticeKG applies.
  report_text_filtered       the report-text rendering, keeping only report versions received by the FDA <= t.

Both are derived line by line from the contexts already stored in work/items.jsonl (one line per edge / per report
version), so the facts are exactly those of step 3. Questions, paraphrases, prompts (SYSTEM), models, decoding
(temperature 0) and parsing are those of llm_eval.py. Answers go through the same sqlite cache (work/llm_cache.sqlite).

Usage: python3 prefiltered_eval.py [--models a,b] [--score-only] [--check-only]
Writes work/answers_prefiltered.jsonl, results/baselines_prefiltered.csv (+ .json) and copies the CSV to
../results/step3/baselines_prefiltered.csv.
"""
import json, re, csv, time, argparse, shutil
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
import numpy as np
from common3 import CFG, WORK, RES, ROOT, LLM, parse_answer, wait_for_server, log, save_json
import build_items
from build_items import LEGEND
from llm_eval import SYSTEM, start_server, stop_server, prompt, REPS as OLD_REPS, load_items

NEW_REPS = ["graphiti_receipt_filtered", "report_text_filtered"]
ALL_REPS = OLD_REPS + NEW_REPS
SETS = ("A", "C")
LEGEND["graphiti_receipt_filtered"] = (LEGEND["graphiti_receipt"] + " When a question asks 'as of' a date, only edges whose "
                                       "created_at is on or before that date are shown.")
LEGEND["report_text_filtered"] = (LEGEND["text"] + " When a question asks 'as of' a date, only report versions received by "
                                  "the FDA on or before that date are shown.")
RX_TEXT = re.compile(r"received by FDA (\d{4}-\d{2}-\d{2})")
RX_GR = re.compile(r"created_at: (\d{4}-\d{2}-\d{2})T")
N_BOOT, BOOT_SEED = 1000, 0


# ------------------------------------------------------------------ the two renderings
def filtered_contexts(it):
    """Add the two pre-filtered renderings to an A or C item, derived from its stored contexts."""
    t = it["fields"]["t"]
    keep_t = [l for l in it["contexts"]["text"].split("\n") if (m := RX_TEXT.search(l)) and m.group(1) <= t]
    keep_g = [l for l in it["contexts"]["graphiti_receipt"].split("\n") if (m := RX_GR.search(l)) and m.group(1) <= t]
    it["contexts"]["report_text_filtered"] = "\n".join(keep_t) if keep_t else f"(no report versions received by FDA on or before {t})"
    it["contexts"]["graphiti_receipt_filtered"] = "\n".join(keep_g) if keep_g else f"(no edges with created_at on or before {t})"
    return it


def check(items):
    """The pre-filter alone should settle A and C: after the cut, the facts contain an R edge / a death iff gold = yes.
    Also every stored line must carry a parseable date. Returns the mismatch counts (expected 0) and logs them."""
    bad = defaultdict(int)
    for it in items:
        R = it["fields"].get("R"); t = it["fields"]["t"]
        for key, rx in (("text", RX_TEXT), ("graphiti_receipt", RX_GR)):
            lines = it["contexts"][key].split("\n")
            if lines != ["(no facts)"] and any(not rx.search(l) for l in lines):
                bad[f"{key}: line without a date"] += 1
        g = it["contexts"]["graphiti_receipt_filtered"]; x = it["contexts"]["report_text_filtered"]
        if it["set"] == "A":
            yes_g = f"-[has_adverse_event" in g and f"-> ({R})" in g
            yes_x = x.startswith("FAERS report")
        else:
            yes_g = "-> (death)" in g
            yes_x = "Outcome: death" in x
        if yes_g != (it["gold"] == "yes"):
            bad[f"{it['set']}: graphiti_receipt_filtered disagrees with gold"] += 1
        if yes_x != (it["gold"] == "yes"):
            bad[f"{it['set']}: report_text_filtered disagrees with gold"] += 1
    log("consistency check (counts should be 0):", dict(bad) or "all consistent")
    return dict(bad)


# ------------------------------------------------------------------ asking
def run_model(m, items):
    name = m["name"]
    served = wait_for_server(CFG["llm"]["base_url"])
    llm = LLM(CFG["llm"]["base_url"], name, max_tokens=m.get("max_tokens", CFG["llm"]["max_tokens"]), extra=m.get("extra", {}))
    jobs = [(it, rep) for it in items for rep in NEW_REPS]
    out, t0 = [], time.time()

    def one(job):
        it, rep = job; raw = llm.ask(SYSTEM, prompt(it, rep)); a, p = parse_answer(raw)
        return dict(model=name, id=it["id"], set=it["set"], rep=rep, answer=a, p=p, raw=raw[-600:])

    with ThreadPoolExecutor(CFG["llm"]["concurrency"]) as ex:
        for i, r in enumerate(ex.map(one, jobs)):
            out.append(r)
            if (i + 1) % 500 == 0:
                log(f"{name}: {i + 1}/{len(jobs)} answers, {(i + 1) / (time.time() - t0):.1f}/s")
    with open(WORK / "answers_prefiltered.jsonl", "a") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    log(f"{name}: done, {len(jobs)} answers in {(time.time() - t0) / 60:.1f} min")


def latest_answers(path, models, reps):
    """Latest answer per (model, id, rep), as llm_eval.py does; thinking rows excluded."""
    if not path.exists():
        return []
    rows = [json.loads(l) for l in open(path)]
    seen, keep = set(), []
    for r in reversed(rows):
        if r["model"] not in models or r["rep"] not in reps or r["set"] not in SETS:
            continue
        k = (r["model"], r["id"], r["rep"])
        if k not in seen:
            seen.add(k); keep.append(r)
    return keep


# ------------------------------------------------------------------ scoring
def boot_ci(v, rng, n=N_BOOT):
    v = np.asarray(v, float)
    if len(v) == 0:
        return (None, None)
    idx = rng.integers(0, len(v), size=(n, len(v)))
    means = v[idx].mean(axis=1)
    return (round(float(np.percentile(means, 2.5)), 4), round(float(np.percentile(means, 97.5)), 4))


def score(items, answers):
    gold = {it["id"]: it for it in items}
    G = defaultdict(list)
    for a in answers:
        G[(a["model"], a["rep"], a["set"])].append(a)
    rows = []
    for (m, rep, s), rs in sorted(G.items()):
        rng = np.random.default_rng(BOOT_SEED)
        ex, cw, pa, po, un, trap, tpl = [], [], [], [], [], [], []
        for r in rs:
            g = gold[r["id"]]; y = g["gold"] == "yes"; a, p = r["answer"], r["p"]
            if p is None:
                p = 1.0 if a == "yes" else 0.0 if a == "no" else 0.5
            ex.append(a == g["gold"])                                     # exact: 'possible' is wrong on A/C
            cw.append(a in ("yes", "no") and (a == "yes") != y)
            pa.append((p >= 0.5) == y if a != "possible" or r["p"] is not None else False)   # as in SUMMARY_step3
            po.append(a == "possible"); un.append(a is None); trap.append(bool(g.get("trap"))); tpl.append(g["template"])
        ex, cw, pa, trap, tpl = map(np.array, (ex, cw, pa, trap, tpl))
        f = lambda v: round(float(np.mean(v)), 4) if len(v) else None
        acc_ci = boot_ci(ex, rng); cw_ci = boot_ci(cw, rng)
        trap_ci = boot_ci(ex[trap], rng) if s == "A" else (None, None)
        by_tpl = [f(ex[tpl == k]) for k in range(3) if (tpl == k).any()]
        rows.append(dict(model=m, representation=rep, set=s, accuracy=f(ex), accuracy_ci_lo=acc_ci[0], accuracy_ci_hi=acc_ci[1],
                         trap_accuracy=f(ex[trap]) if s == "A" else None, trap_accuracy_ci_lo=trap_ci[0], trap_accuracy_ci_hi=trap_ci[1],
                         confidently_wrong=f(cw), confidently_wrong_ci_lo=cw_ci[0], confidently_wrong_ci_hi=cw_ci[1],
                         n=len(rs), n_traps=int(trap.sum()) if s == "A" else None,
                         prob_accuracy_as_in_summary_step3=f(pa), said_possible=f(po), unparsed=f(un),
                         wording_spread=round(max(by_tpl) - min(by_tpl), 4) if len(by_tpl) > 1 else None,
                         wording_accuracies="/".join(f"{v:.3f}" for v in by_tpl),
                         source="new (this run)" if rep in NEW_REPS else "step 3 (recomputed from work/answers.jsonl)"))
    return rows


def engine_rows(items):
    return [dict(model="LatticeKG engine (no LLM)", id=it["id"], set=it["set"], rep="latticekg", answer=it["gold"],
                 p=1.0 if it["gold"] == "yes" else 0.0) for it in items]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--models", default=""); ap.add_argument("--score-only", action="store_true")
    ap.add_argument("--check-only", action="store_true"); a = ap.parse_args()
    (ROOT / "logs").mkdir(exist_ok=True)
    items = [filtered_contexts(it) for it in load_items() if it["set"] in SETS]
    log(f"{len(items)} items: " + ", ".join(f"{s}={sum(1 for i in items if i['set'] == s)}" for s in SETS)
        + f", A traps={sum(1 for i in items if i.get('trap'))}")
    chk = check(items)
    with open(WORK / "items_prefiltered.jsonl", "w") as f:        # the derived contexts, for inspection
        for it in items:
            f.write(json.dumps(it, default=int) + "\n")
    if a.check_only:
        raise SystemExit(0)
    if not a.score_only:
        want = set(a.models.split(",")) if a.models else None
        for m in CFG["llm"]["models"]:
            if want and m["name"] not in want:
                continue
            p = start_server(m)
            try:
                run_model(m, items)
            except Exception as e:
                log(f"model {m['name']} failed: {e} (see logs/vllm_{m['name']}.log); continuing with the next model")
            finally:
                stop_server(p)
    models = {m["name"] for m in CFG["llm"]["models"]}
    old = latest_answers(WORK / "answers.jsonl", models, set(OLD_REPS))
    new = latest_answers(WORK / "answers_prefiltered.jsonl", models, set(NEW_REPS))
    rows = score(items, old + new + engine_rows(items))
    order = {r: i for i, r in enumerate(ALL_REPS)}
    rows.sort(key=lambda r: (r["model"] != "LatticeKG engine (no LLM)", r["model"], order[r["representation"]], r["set"]))
    cols = list(rows[0].keys())
    out = RES / "baselines_prefiltered.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)
    save_json(dict(consistency_check=chk, legends={k: LEGEND[k] for k in NEW_REPS}, rows=rows), "baselines_prefiltered.json")
    pkg = ROOT.parent / "results" / "step3"; pkg.mkdir(parents=True, exist_ok=True); shutil.copy(out, pkg / out.name)
    log(f"wrote {out} and {pkg / out.name}")
    for r in rows:
        log(f"{r['model']:<26} {r['representation']:<26} {r['set']} acc={r['accuracy']} trap={r['trap_accuracy']} cw={r['confidently_wrong']} n={r['n']}")
