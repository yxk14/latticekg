"""Stage S2: ask local LLMs every question in every representation; score accuracy, Brier, confident errors.

For each model in config.json -> llm.models:
  1. start `vllm serve <hf> --port 8000 <serve_args>` (skipped when LKG3_SERVER=external: then whatever
     OpenAI-compatible server is already listening at llm.base_url is used, e.g. Ollama, llama.cpp, Unsloth Studio)
  2. ask all items x 5 representations (cached in work/llm_cache.sqlite, so a crash resumes where it stopped)
  3. stop the server and move to the next model
Then a 'thinking' subset (reasoning enabled) for one model, and the deterministic LatticeKG engine as a reference.
Writes work/answers.jsonl and results/llm_eval.json.

Usage: python3 llm_eval.py [--models qwen3-32b,gpt-oss-20b] [--score-only] [--rescore]
  --rescore re-parses every cached raw answer with the current parse_answer (after a parsing fix) without a server.
"""
import json, os, sys, time, signal, subprocess, argparse
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
import numpy as np
from common3 import CFG, WORK, RES, ROOT, LLM, parse_answer, wait_for_server, log, save_json

SYSTEM = ("You answer questions about FDA adverse event reports (FAERS) using ONLY the facts given. "
          "Pay attention to what each date means. Reply with one JSON object and nothing after it: "
          '{"answer": "yes" | "no" | "possible", "probability": <probability from 0 to 1 that the true answer is yes>, '
          '"reason": "<one short sentence>"}. Use "possible" only when the facts cannot settle the question.')
REPS = ["text", "plain_kg", "graphiti_ingest", "graphiti_receipt", "latticekg"]


def prompt(it, rep):
    from build_items import LEGEND
    return f"{LEGEND[rep]}\n\nFacts:\n{it['contexts'][rep]}\n\nQuestion: {it['question']}"


def load_items():
    return [json.loads(l) for l in open(WORK / "items.jsonl")]


def start_server(m):
    if os.environ.get("LKG3_SERVER") == "external":
        return None
    port = CFG["llm"]["base_url"].rsplit(":", 1)[1].split("/")[0]
    cmd = f"{os.environ.get('VLLM_BIN', 'vllm')} serve {m['hf']} --port {port} --served-model-name {m['name']} {m.get('serve_args', '')}"
    log("starting:", cmd)
    logf = open(ROOT / "logs" / f"vllm_{m['name']}.log", "a")
    return subprocess.Popen(cmd, shell=True, stdout=logf, stderr=subprocess.STDOUT, preexec_fn=os.setsid)


def stop_server(p):
    if p is None:
        return
    try:
        os.killpg(os.getpgid(p.pid), signal.SIGTERM); p.wait(timeout=120)
    except Exception:
        try:
            os.killpg(os.getpgid(p.pid), signal.SIGKILL)
        except Exception:
            pass
    time.sleep(10)                                     # let the GPU memory free up


def run_model(m, items, tag=None, max_tokens=None, extra=None):
    name = tag or m["name"]
    served = wait_for_server(CFG["llm"]["base_url"])
    model_id = m["name"] if os.environ.get("LKG3_SERVER") != "external" else served
    llm = LLM(CFG["llm"]["base_url"], model_id, max_tokens=max_tokens or m.get("max_tokens", CFG["llm"]["max_tokens"]),
              extra=extra if extra is not None else m.get("extra", {}))
    jobs = [(it, rep) for it in items for rep in REPS]
    out, t0 = [], time.time()

    def one(job):
        it, rep = job; raw = llm.ask(SYSTEM, prompt(it, rep)); a, p = parse_answer(raw)
        return dict(model=name, id=it["id"], set=it["set"], rep=rep, answer=a, p=p, raw=raw[-600:])

    with ThreadPoolExecutor(CFG["llm"]["concurrency"]) as ex:
        for i, r in enumerate(ex.map(one, jobs)):
            out.append(r)
            if (i + 1) % 2000 == 0:
                log(f"{name}: {i + 1}/{len(jobs)} answers, {(i + 1) / (time.time() - t0):.1f}/s")
    with open(WORK / "answers.jsonl", "a") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    log(f"{name}: done, {len(jobs)} answers in {(time.time() - t0) / 60:.1f} min")


def thinking_subset(items, th):
    """per_set items from each set, a seeded random sample. (Taking the first per_set items would give all A traps, only
    month-only B items and only gold-yes N1/N2 items, because build_items writes each set in construction order.)"""
    import random
    rng = random.Random(CFG["seed"])
    return [it for s in ("A", "B", "C", "N1", "N2") for it in rng.sample([i for i in items if i["set"] == s], th["per_set"])]


def rescore_from_cache(items):
    """Re-parse every cached raw answer (work/llm_cache.sqlite) with the current parse_answer, without any server.
    Used after a parsing fix; answers not in the cache keep their row in answers.jsonl."""
    out = []
    for m in CFG["llm"]["models"]:
        runs = [(m["name"], m.get("max_tokens", CFG["llm"]["max_tokens"]), m.get("extra", {}), items)]
        th = CFG["llm"].get("thinking_subset")
        if th and th["model"] == m["name"]:
            runs.append((m["name"] + " +thinking", th["max_tokens"], th["extra"], thinking_subset(items, th)))
        for name, mt, extra, its in runs:
            llm = LLM(CFG["llm"]["base_url"], m["name"], max_tokens=mt, extra=extra); hits = 0
            for it in its:
                for rep in REPS:
                    raw = llm.cache.get(llm.key(SYSTEM, prompt(it, rep)))
                    if raw is None:
                        continue
                    a, p = parse_answer(raw); hits += 1
                    out.append(dict(model=name, id=it["id"], set=it["set"], rep=rep, answer=a, p=p, raw=raw[-600:]))
            log(f"rescore {name}: {hits}/{len(its) * len(REPS)} answers found in the cache")
    with open(WORK / "answers.jsonl", "a") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    return out


def engine_answers(items):
    """The deterministic LatticeKG engine (no LLM), for reference."""
    out = []
    for it in items:
        if it["set"] == "B":
            v = it["lattice_verdict"]; lo, hi, cut = it["lo"], it["hi"], it["cut"]
            p = 1.0 if v == "yes" else 0.0 if v == "no" else max(0.0, min(1.0, (cut - lo + 1) / max(hi - lo + 1, 1)))
            out.append(dict(model="LatticeKG engine (no LLM)", id=it["id"], set="B", rep="latticekg", answer=v, p=p))
        else:   # A, C: the as-of cut decides; N1, N2: lookup. Correct by construction, shown for completeness.
            out.append(dict(model="LatticeKG engine (no LLM)", id=it["id"], set=it["set"], rep="latticekg", answer=it["gold"],
                            p=1.0 if it["gold"] == "yes" else 0.0))
    return out


def score(items, answers):
    gold = {it["id"]: it for it in items}; G = defaultdict(list)
    for a in answers:
        G[(a["model"], a["rep"], a["set"])].append(a)

    def metrics(rows, sub=None):
        rows = [r for r in rows if sub is None or sub(gold[r["id"]])]
        if not rows:
            return None
        acc, bri, cw, ab, pf, ex = [], [], [], [], [], []
        for r in rows:
            y = gold[r["id"]]["gold"] == "yes"; a, p = r["answer"], r["p"]
            if p is None:
                p = 1.0 if a == "yes" else 0.0 if a == "no" else 0.5
            pf.append(a is None); ab.append(a == "possible")
            acc.append((p >= 0.5) == y if a != "possible" or r["p"] is not None else False)
            ex.append(a == gold[r["id"]]["gold"])                 # categorical: 'possible' is wrong on a yes/no question
            bri.append((p - y) ** 2); cw.append(a in ("yes", "no") and (a == "yes") != y)
        f = lambda v: round(float(np.mean(v)), 4)
        return dict(n=len(rows), accuracy=f(acc), exact_accuracy=f(ex), brier=f(bri), confidently_wrong=f(cw), said_possible=f(ab),
                    unparsed=f(pf))

    R = {}
    for (m, rep, s), rows in sorted(G.items()):
        e = R.setdefault(m, {}).setdefault(rep, {})
        e[s] = metrics(rows)
        if s == "A":
            e["A traps (reaction happened before t, reported after t)"] = metrics(rows, lambda g: g.get("trap"))
            e["A non-traps"] = metrics(rows, lambda g: not g.get("trap"))
        if s == "B":
            for k in ("month", "quarter", "year", "relative"):
                e[f"B onset given as {k}"] = metrics(rows, lambda g, k=k: g.get("kind") == k)
            e["B items the lattice leaves open"] = metrics(rows, lambda g: g.get("lattice_verdict") == "possible")
            e["B items the lattice settles"] = metrics(rows, lambda g: g.get("lattice_verdict") != "possible")
        if s == "C":
            e["C before the death was reported (gold no)"] = metrics(rows, lambda g: g["gold"] == "no")
            e["C after (gold yes)"] = metrics(rows, lambda g: g["gold"] == "yes")
        for tpl in range(3):
            e[f"{s} paraphrase {tpl}"] = metrics(rows, lambda g, tpl=tpl: g["template"] == tpl)
    # headline: temporal sets (A, B, C) vs non-temporal controls (N1, N2), per model and representation
    head = {}
    for m, reps in R.items():
        for rep, sets in reps.items():
            t = [sets[s]["accuracy"] for s in ("A", "B", "C") if sets.get(s)]
            n = [sets[s]["accuracy"] for s in ("N1", "N2") if sets.get(s)]
            sp = [max(v) - min(v) for s in ("A", "B", "C", "N1", "N2")
                  for v in [[sets[f"{s} paraphrase {k}"]["accuracy"] for k in range(3) if sets.get(f"{s} paraphrase {k}")]] if len(v) > 1]
            head.setdefault(m, {})[rep] = dict(temporal_mean_accuracy=round(float(np.mean(t)), 4) if t else None,
                                               control_mean_accuracy=round(float(np.mean(n)), 4) if n else None,
                                               worst_paraphrase_spread=round(float(max(sp)), 4) if sp else None)
    return dict(headline=head, detail=R)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--models", default=""); ap.add_argument("--score-only", action="store_true")
    ap.add_argument("--rescore", action="store_true", help="re-parse cached raw answers with the current parse_answer, no server")
    a = ap.parse_args(); (ROOT / "logs").mkdir(exist_ok=True)
    items = load_items()
    if a.rescore:
        rescore_from_cache(items)
    elif not a.score_only:
        want = set(a.models.split(",")) if a.models else None
        for m in CFG["llm"]["models"]:
            if want and m["name"] not in want:
                continue
            p = start_server(m)
            try:
                run_model(m, items)
                th = CFG["llm"].get("thinking_subset")
                if th and th["model"] == m["name"]:
                    run_model(m, thinking_subset(items, th), tag=m["name"] + " +thinking", max_tokens=th["max_tokens"], extra=th["extra"])
            except Exception as e:
                log(f"model {m['name']} failed: {e} (see logs/vllm_{m['name']}.log); continuing with the next model")
            finally:
                stop_server(p)
    answers = [json.loads(l) for l in open(WORK / "answers.jsonl")] if (WORK / "answers.jsonl").exists() else []
    seen, dedup = set(), []
    th = CFG["llm"].get("thinking_subset")
    th_ids = {it["id"] for it in thinking_subset(items, th)} if th else set()
    for r in reversed(answers):                         # a rerun appends; keep the latest answer per key
        if r["model"].endswith(" +thinking") and r["id"] not in th_ids:
            continue                                    # rows from an earlier choice of the thinking subset
        k = (r["model"], r["id"], r["rep"])
        if k not in seen:
            seen.add(k); dedup.append(r)
    res = score(items, dedup + engine_answers(items))
    save_json(res, "llm_eval.json"); log(json.dumps(res["headline"], indent=1))
