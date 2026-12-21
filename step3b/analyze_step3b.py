"""Step 3b post-hoc analysis (no LLM calls): oracle (step 3) vs real retrieval on the SAME 1,000 items,
accuracy split by retriever recall, trap accuracy per k, and 20 raw answers per model for hand reading.

Writes results/oracle_vs_retrieval.json, results/oracle_vs_retrieval.md, results/raw_answer_samples.md.
Usage: ../step3/.venv/bin/python analyze_step3b.py
"""
import json, random
from pathlib import Path
from collections import defaultdict
import numpy as np

HERE = Path(__file__).resolve().parent
WORK, RES = HERE / "work", HERE / "results"
S3 = HERE.parent / "step3" / "work"
REPS = ["text", "plain_kg", "graphiti_receipt", "latticekg"]
NAMES = {"text": "report text", "plain_kg": "ordinary KG", "graphiti_receipt": "Graphiti (receipt as created_at)", "latticekg": "LatticeKG"}

items = {r["id"]: r for r in (json.loads(l) for l in open(WORK / "items_retrieval.jsonl"))}
ks = sorted({int(k) for r in items.values() for k in r["contexts"]})
ret = {}
for l in open(WORK / "answers_retrieval.jsonl"):
    a = json.loads(l); ret[(a["model"], a["id"], a["k"], a["rep"])] = a            # last write wins
ora = {}
for l in open(S3 / "answers.jsonl"):
    a = json.loads(l)
    if a["id"] in items and a["rep"] in REPS:
        ora[(a["model"], a["id"], a["rep"])] = a
models = sorted({m for m, *_ in ret})


def acc(pairs):
    return round(float(np.mean([a == g for a, g in pairs])), 4) if pairs else None


def subset(name):
    if name == "A":
        return [i for i, r in items.items() if r["set"] == "A"]
    if name == "A traps":
        return [i for i, r in items.items() if r["set"] == "A" and r["trap"]]
    if name == "A non-traps":
        return [i for i, r in items.items() if r["set"] == "A" and not r["trap"]]
    return [i for i, r in items.items() if r["set"] == "C"]


SUBS = ["A", "A traps", "A non-traps", "C"]
out = {"models": models, "k": ks, "n": {s: len(subset(s)) for s in SUBS}}
lines = ["# Step 3b: oracle retrieval (step 3) vs real retrieval, same items\n",
         f"Items: {out['n']} (subset of step 3's A and C sets). Exact accuracy (categorical answer == gold).\n"]
for m in models:
    out[m] = {}
    lines += [f"\n## {m}\n", "| Representation | subset | oracle (step 3) | " + " | ".join(f"k={k}" for k in ks) + " |",
              "|---|---|---|" + "---|" * len(ks)]
    for rep in REPS:
        out[m][rep] = {}
        for s in SUBS:
            ids = subset(s)
            o = acc([(ora[(m, i, rep)]["answer"], items[i]["gold"]) for i in ids if (m, i, rep) in ora])
            row = {"oracle": o}
            for k in ks:
                row[f"k={k}"] = acc([(ret[(m, i, k, rep)]["answer"], items[i]["gold"]) for i in ids if (m, i, k, rep) in ret])
            out[m][rep][s] = row
            lines.append(f"| {NAMES[rep]} | {s} | {o} | " + " | ".join(str(row[f'k={k}']) for k in ks) + " |")

# text accuracy split by whether the retriever found the needed report(s)
lines += ["\n## Report text: accuracy when the needed report was / was not in the top k\n",
          "A: needed = the earliest-received report of the drug-reaction pair. C: needed = every version of the case.\n",
          "| Model | subset | k | recall | acc if found (n) | acc if missed (n) |", "|---|---|---|---|---|---|"]
out["text_by_recall"] = {}
for m in models:
    for s in ["A", "A traps", "A non-traps", "C"]:
        for k in ks:
            f, mi = [], []
            for i in subset(s):
                r = items[i]; h = r["recall"].get(str(k))
                if h is None or (m, i, k, "text") not in ret:
                    continue
                (f if h else mi).append((ret[(m, i, k, "text")]["answer"], r["gold"]))
            rec = round(len(f) / max(1, len(f) + len(mi)), 3)
            out["text_by_recall"][f"{m}|{s}|k={k}"] = dict(recall=rec, acc_found=acc(f), n_found=len(f), acc_missed=acc(mi), n_missed=len(mi))
            lines.append(f"| {m} | {s} | {k} | {rec} | {acc(f)} ({len(f)}) | {acc(mi)} ({len(mi)}) |")

# what the wrong answers look like on A traps (gold is always "no")
lines += ["\n## A traps (gold = no): distribution of answers\n", "| Model | Representation | k | yes | no | possible | unparsed |", "|---|---|---|---|---|---|---|"]
out["trap_answers"] = {}
for m in models:
    for rep in REPS:
        for k in ks:
            c = defaultdict(int)
            for i in subset("A traps"):
                if (m, i, k, rep) in ret:
                    c[ret[(m, i, k, rep)]["answer"] or "unparsed"] += 1
            out["trap_answers"][f"{m}|{rep}|k={k}"] = dict(c)
            lines.append(f"| {m} | {NAMES[rep]} | {k} | {c['yes']} | {c['no']} | {c['possible']} | {c['unparsed']} |")

# does the earliest report (for A) or the fatal version (for C) survive in the text top k, and does it matter?
json.dump(out, open(RES / "oracle_vs_retrieval.json", "w"), indent=1)
(RES / "oracle_vs_retrieval.md").write_text("\n".join(lines) + "\n")

# 20 raw answers per model, spread over sets, reps and k, half of them wrong
rng = random.Random(0); samp = ["# Raw answer samples (20 per model, half wrong where possible)\n"]
for m in models:
    allk = [key for key in ret if key[0] == m]
    wrong = [key for key in allk if ret[key]["answer"] != items[key[1]]["gold"]]
    right = [key for key in allk if ret[key]["answer"] == items[key[1]]["gold"]]
    pick = rng.sample(wrong, min(10, len(wrong))) + rng.sample(right, min(10, len(right)))
    samp.append(f"\n## {m}\n")
    for key in pick:
        a = ret[key]; it = items[key[1]]
        samp.append(f"### {key[1]} ({it['set']}{', trap' if it['trap'] else ''}), {NAMES[key[3]]}, k={key[2]}, gold={it['gold']}, "
                    f"engine={it['engine']}, answer={a['answer']}, text recall@k={it['recall'].get(str(key[2]))}\n")
        samp.append(f"Q: {it['question']}\n")
        samp.append("```\n" + a["raw"].strip()[-400:] + "\n```\n")
(RES / "raw_answer_samples.md").write_text("\n".join(samp))
print("wrote", RES / "oracle_vs_retrieval.md", RES / "raw_answer_samples.md")
