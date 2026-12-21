"""Step 3b: the LLM comparison with REAL retrieval instead of oracle facts.

Step 3 gave every model exactly the right three reports. Here each question goes through a retriever over the
whole FAERS corpus of the drug in question, so the model sees k reports or edges (k = 5, 20, 50), including
distractors: other cases, later report versions, reports received after the question date.

Same A and C questions as step 3 (read from ../step3/work/items.jsonl), so oracle and retrieval results line up.

  text RAG           dense retrieval (bge-small) over one text chunk per report version, filtered to the drug
                     (a metadata filter, as any production RAG would use); top k by cosine similarity
  ordinary KG        graph lookup of the matching edges (A: drug-reaction edges; C: the case's edges),
                     k of them, one date per edge, no recorded time
  Graphiti, receipt  same edges, created_at = FDA receipt, k of them by similarity (Graphiti search has no
                     time filter); the strongest graph baseline from step 3
  LatticeKG          same edges, as-of cut on recorded_at INSIDE the query, then k earliest-recorded edges
  LatticeKG engine   the deterministic answer from the cut graph, no LLM

Writes results/retrieval_eval.json and work/answers_retrieval.jsonl. Resumable (LLM cache).
Usage: python3 retrieval_eval.py [--models qwen3-32b,gpt-oss-20b] [--score-only]
"""
import sys, json, os, time, argparse, hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "step3"))
from common3 import CFG as CFG3, PROC, LLM, parse_answer, wait_for_server, to_date, log, SMOKE   # noqa: E402
from build_items import LEGEND, text_block, fact_lines, raw_date                                  # noqa: E402
import llm_eval                                                                                     # noqa: E402

CFG = json.load(open(HERE / ("config_smoke.json" if SMOKE else "config.json")))
WORK = HERE / ("work_smoke" if SMOKE else "work"); RES = HERE / ("results_smoke" if SMOKE else "results")
STEP3_WORK = HERE.parent / "step3" / ("work_smoke" if SMOKE else "work")
for p in (WORK, RES, HERE / "logs"):
    p.mkdir(parents=True, exist_ok=True)
REPS = ["text", "plain_kg", "graphiti_receipt", "latticekg"]


# ------------------------------------------------------------------ corpus
def as_v(x):
    on = x.onset if isinstance(x.onset, tuple) else None; st = x.start if isinstance(x.start, tuple) else None
    pts = [str(p) for p in (x.pts if isinstance(x.pts, (list, tuple, np.ndarray)) else [])]
    d = dict(pid=int(x.primaryid), caseid=int(x.caseid), version=int(x.version), rec=int(x.fda), drug=str(x.drug),
             start=st[0] if st else None, pts=pts, fatal=bool(x.fatal))
    if on:
        d.update(on_lo=on[0], on_hi=on[1], on_level=on[2], on_kind=on[3], onset_raw=raw_date(on[0], on[1], on[3]))
    return d


class Embedder:
    def __init__(self):
        name = CFG["embedder"]
        if name == "hash":                                   # smoke test only: no model download
            self.m = None
        else:
            from sentence_transformers import SentenceTransformer
            import torch
            self.m = SentenceTransformer(name, device="cuda" if torch.cuda.is_available() else "cpu")
            if self.m.device.type == "cuda":
                self.m.half()

    def __call__(self, texts):
        if self.m is None:
            v = np.zeros((len(texts), 512), np.float32)
            for i, t in enumerate(texts):
                for w in t.lower().replace(",", " ").replace(".", " ").split():
                    v[i, int(hashlib.md5(w.encode()).hexdigest()[:6], 16) % 512] += 1
            return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)
        return self.m.encode(texts, batch_size=1024, normalize_embeddings=True, convert_to_numpy=True,
                             show_progress_bar=False).astype(np.float16)


def drug_corpus(rep, drug, emb):
    """All report versions of one drug, as text chunks, with cached embeddings."""
    f = WORK / "corpus" / f"{hashlib.md5(drug.encode()).hexdigest()}.npz"
    sub = rep[rep.drug == drug].sort_values(["caseid", "version"])
    vers = [as_v(x) for x in sub.itertuples()]
    texts = [text_block([v])[0] for v in vers]
    if f.exists():
        z = np.load(f); E = z["E"]
        if len(E) == len(vers):
            return vers, E, texts
    f.parent.mkdir(exist_ok=True)
    E = emb(texts); np.savez(f, E=E)
    return vers, E, texts


# ------------------------------------------------------------------ graph facts
def edge_facts(v, pt=None):
    """Edges stated by one report version (only the reaction pt if given)."""
    case = f"case {v['caseid']}"; F = []
    F.append(dict(s=case, r="treated_with", o=v["drug"], lo=v.get("start"), hi=v.get("start"), level="E", kind="day",
                  rec=v["rec"], pid=v["pid"], version=v["version"]))
    for p in ([pt] if pt else v["pts"]):
        F.append(dict(s=case, r="has_adverse_event", o=p, lo=v.get("on_lo"), hi=v.get("on_hi"), level=v.get("on_level", "G"),
                      kind=v.get("on_kind", "month"), rec=v["rec"], pid=v["pid"], version=v["version"]))
    if v["fatal"]:
        F.append(dict(s=case, r="has_outcome", o="death", lo=None, hi=None, level="R", kind="relative", rec=v["rec"],
                      pid=v["pid"], version=v["version"]))
    return F


def build_contexts(it, vers, E, texts_low, emb, ks):
    """Returns {k: {rep: context string}} and the engine answer.
    Text retrieval is hybrid, as in production RAG: dense cosine + a keyword bonus for exact matches of the
    reaction term (A) or the case id (C), which dense embeddings handle poorly."""
    q = emb([it["question"]])[0].astype(np.float32)
    sims = (E.astype(np.float32) @ q)
    kw = it["fields"]["R"].lower() if it["set"] == "A" else f"case {int(it['fields']['C'])},"
    sims = sims + CFG.get("keyword_bonus", 0.5) * np.array([kw in t for t in texts_low], np.float32)   # texts_low: lower-cased once per drug
    order = np.argsort(-sims)
    out = {}
    if it["set"] == "A":
        D, R, t = it["fields"]["D"], it["fields"]["R"], it["t"]
        match = [v for v in vers if R in v["pts"]]
        first = {}                                            # version that first listed R, per case
        for v in sorted(match, key=lambda v: v["rec"]):
            first.setdefault(v["caseid"], v)
        cases = list(first.values())
        engine = "yes" if any(v["rec"] <= t for v in cases) else "no"
        sim_case = {v["pid"]: float(s) for v, s in zip(vers, sims)}
        by_sim = sorted(cases, key=lambda v: -sim_case.get(v["pid"], 0))
        cut = sorted([v for v in cases if v["rec"] <= t], key=lambda v: v["rec"])
        for k in ks:
            text_v = [vers[i] for i in order[:k]]
            g = sum((edge_facts(v, R) for v in by_sim[:k]), [])
            lk = sum((edge_facts(v, R) for v in cut[:k]), [])
            out[k] = dict(text="\n".join(text_block(text_v)) or "(no reports retrieved)",
                          plain_kg="\n".join(fact_lines(g, "plain_kg")) or "(no matching edges)",
                          graphiti_receipt="\n".join(fact_lines(g, "graphiti_receipt")) or "(no matching edges)",
                          latticekg="\n".join(fact_lines(lk, "latticekg", t)) if lk else f"(no facts recorded on or before {to_date(t)})")
    else:                                                     # C: case-level
        C, t = int(it["fields"]["C"]), it["t"]
        cv = [v for v in vers if v["caseid"] == C]
        engine = "yes" if any(v["fatal"] and v["rec"] <= t for v in cv) else "no"
        g = sum((edge_facts(v) for v in cv), [])
        for k in ks:
            text_v = [vers[i] for i in order[:k]]
            out[k] = dict(text="\n".join(text_block(text_v)) or "(no reports retrieved)",
                          plain_kg="\n".join(fact_lines(g, "plain_kg")),
                          graphiti_receipt="\n".join(fact_lines(g, "graphiti_receipt")),
                          latticekg="\n".join(fact_lines(g, "latticekg", t)))
        # recall diagnostics for the text retriever: did top-k contain the case's versions?
    hit = {}
    if it["set"] == "C":
        idx = {v["pid"]: i for i, v in enumerate(vers)}
        need = [idx[v["pid"]] for v in vers if v["caseid"] == int(it["fields"]["C"])]
        rank = {int(i): r for r, i in enumerate(order)}
        hit = {k: all(rank[i] < k for i in need) for k in ks}
    else:
        D, R, t = it["fields"]["D"], it["fields"]["R"], it["t"]
        firsts = sorted([v for v in vers if R in v["pts"]], key=lambda v: v["rec"])
        if firsts:
            rank = {int(i): r for r, i in enumerate(order)}; idx = {v["pid"]: i for i, v in enumerate(vers)}
            hit = {k: rank[idx[firsts[0]["pid"]]] < k for k in ks}
    return out, engine, hit


def prepare():
    items = [json.loads(l) for l in open(STEP3_WORK / "items.jsonl")]
    rng = np.random.RandomState(0); pick = []
    for s, n in CFG["n_items"].items():
        pool = [i for i in items if i["set"] == s]
        if s == "A":
            tr = [i for i in pool if i.get("trap")]; nt = [i for i in pool if not i.get("trap")]
            pick += [tr[j] for j in rng.permutation(len(tr))[: n // 2]] + [nt[j] for j in rng.permutation(len(nt))[: n - n // 2]]
        else:
            pick += [pool[j] for j in rng.permutation(len(pool))[:n]]
    rep = pd.read_pickle(PROC / "benchmark.pkl")["reports"]
    rep["caseid"] = rep.caseid.astype("int64"); rep["drug"] = rep.drug.astype(str)
    # A case can change its primary suspect drug between report versions (2 of the 400 C cases do), so a case-level
    # question searches the report versions of EVERY drug the case was filed under; otherwise the corpus misses
    # versions (and the engine misses the fatal version). A questions name the drug, so their corpus is that drug.
    cids = [int(it["fields"]["C"]) for it in pick if it["set"] == "C"]
    case_drugs = rep[rep.caseid.isin(cids)].groupby("caseid").drug.agg(lambda s: tuple(sorted(set(map(str, s)))))
    emb = Embedder(); ks = CFG["k"]; rows = []
    by_drug = defaultdict(list)
    for it in pick:
        d = (str(it["fields"]["D"]),) if it["set"] == "A" else tuple(case_drugs.get(int(it["fields"]["C"]), ()))
        by_drug[d].append(it)
    multi = sum(1 for d in by_drug if len(d) > 1)
    log(f"{len(by_drug)} drug corpora, {multi} case questions span more than one primary suspect drug")
    t0 = time.time()
    for n, (ds, its) in enumerate(by_drug.items()):
        parts = [drug_corpus(rep, d, emb) for d in ds]
        vers = sum((p[0] for p in parts), []); E = np.concatenate([p[1] for p in parts]); texts = sum((p[2] for p in parts), [])
        texts_low = [t.lower() for t in texts]; del texts
        for it in its:
            ctx, engine, hit = build_contexts(it, vers, E, texts_low, emb, ks)
            rows.append(dict(id=it["id"], set=it["set"], gold=it["gold"], trap=it.get("trap", False), question=it["question"],
                             template=it.get("template", 0), engine=engine, recall=hit, contexts=ctx, corpus_size=len(vers)))
        if (n + 1) % 10 == 0:
            log(f"retrieval: {n + 1}/{len(by_drug)} drugs, {time.time() - t0:.0f}s")
    with open(WORK / "items_retrieval.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, default=int) + "\n")
    log(f"{len(rows)} items prepared")
    if emb.m is not None:                                  # free the embedder's GPU memory before vLLM starts in a child
        import gc, torch                                   # process: after embedding ~10M chunks the caching allocator
        emb.m = None; gc.collect(); torch.cuda.empty_cache()   # held ~11 GB and vLLM refused to start (0.92 utilisation)


def ask_all(models):
    rows = [json.loads(l) for l in open(WORK / "items_retrieval.jsonl")]
    for m in [m for m in CFG3["llm"]["models"] if m["name"] in models]:
        p = llm_eval.start_server(m)
        try:
            served = wait_for_server(CFG3["llm"]["base_url"])
            mid = m["name"] if os.environ.get("LKG3_SERVER") != "external" else served
            llm = LLM(CFG3["llm"]["base_url"], mid, max_tokens=m.get("max_tokens", CFG3["llm"]["max_tokens"]), extra=m.get("extra", {}),
                      cache_name="llm_cache_retrieval.sqlite")
            jobs = [(r, k, rep) for r in rows for k in map(str, CFG["k"]) for rep in REPS]

            def one(j):
                r, k, rep = j
                raw = llm.ask(llm_eval.SYSTEM, f"{LEGEND[rep]}\n\nFacts:\n{r['contexts'][k][rep]}\n\nQuestion: {r['question']}")
                a, pr = parse_answer(raw)
                return dict(model=m["name"], id=r["id"], k=int(k), rep=rep, answer=a, p=pr, raw=raw[-400:])
            t0 = time.time(); out = []
            with ThreadPoolExecutor(CFG3["llm"]["concurrency"]) as ex:
                for i, a in enumerate(ex.map(one, jobs)):
                    out.append(a)
                    if (i + 1) % 2000 == 0:
                        log(f"{m['name']}: {i + 1}/{len(jobs)} ({(i + 1) / (time.time() - t0):.1f}/s)")
            with open(WORK / "answers_retrieval.jsonl", "a") as f:
                for a in out:
                    f.write(json.dumps(a) + "\n")
        except Exception as e:
            log(f"model {m['name']} failed: {e}")
        finally:
            llm_eval.stop_server(p)


def score():
    rows = {r["id"]: r for r in (json.loads(l) for l in open(WORK / "items_retrieval.jsonl"))}
    ans = {}
    if (WORK / "answers_retrieval.jsonl").exists():
        for l in open(WORK / "answers_retrieval.jsonl"):
            a = json.loads(l); ans[(a["model"], a["id"], a["k"], a["rep"])] = a
    G = defaultdict(list)
    for (m, i, k, rep), a in ans.items():
        G[(m, rep, k, rows[i]["set"])].append(a)
        if rows[i]["trap"]:
            G[(m, rep, k, "A traps")].append(a)
    for r in rows.values():
        for k in CFG["k"]:
            a = dict(id=r["id"], answer=r["engine"], p=None)
            G[("LatticeKG engine (no LLM)", "latticekg", k, r["set"])].append(a)
            if r["trap"]:
                G[("LatticeKG engine (no LLM)", "latticekg", k, "A traps")].append(a)

    def met(L):
        g = [rows[a["id"]]["gold"] for a in L]; x = [a["answer"] for a in L]
        f = lambda v: round(float(np.mean(v)), 4)
        return dict(n=len(L), exact_accuracy=f([a == b for a, b in zip(x, g)]),
                    confidently_wrong=f([a in ("yes", "no") and a != b for a, b in zip(x, g)]),
                    said_possible=f([a == "possible" for a in x]), unparsed=f([a is None for a in x]))
    R = {}
    for (m, rep, k, s), L in sorted(G.items(), key=lambda z: str(z[0])):
        R.setdefault(m, {}).setdefault(rep, {}).setdefault(f"k={k}", {})[s] = met(L)
    rec = defaultdict(list)
    for r in rows.values():
        for k, h in r["recall"].items():
            rec[(r["set"], k)].append(h)
    R["text retriever recall (needed reports in top k)"] = {f"{s} k={k}": round(float(np.mean(v)), 4) for (s, k), v in sorted(rec.items())}
    R["corpus size per question (report versions of the drug), median"] = float(np.median([r["corpus_size"] for r in rows.values()]))
    json.dump(R, open(RES / "retrieval_eval.json", "w"), indent=1)
    lines = ["# Step 3b: LLMs with real retrieval\n", f"Text-retriever recall: {R['text retriever recall (needed reports in top k)']}\n",
             f"Median corpus per question: {R['corpus size per question (report versions of the drug), median']:,.0f} report versions\n",
             "| Model | Representation | k | A | A traps | C | confidently wrong A / C | possible A / C |", "|---|---|---|---|---|---|---|---|"]
    for m, reps in R.items():
        if not isinstance(reps, dict) or m.startswith("text retriever"):
            continue
        for rep, ks in reps.items():
            for k, s in ks.items():
                a, t, c = s.get("A", {}), s.get("A traps", {}), s.get("C", {})
                lines.append(f"| {m} | {rep} | {k[2:]} | {a.get('exact_accuracy', '')} | {t.get('exact_accuracy', '')} | {c.get('exact_accuracy', '')} | "
                             f"{a.get('confidently_wrong', '')} / {c.get('confidently_wrong', '')} | {a.get('said_possible', '')} / {c.get('said_possible', '')} |")
    (RES / "SUMMARY_step3b.md").write_text("\n".join(lines)); log("results/SUMMARY_step3b.md written")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--models", default=",".join(CFG["models"]))
    ap.add_argument("--score-only", action="store_true"); ap.add_argument("--skip-prepare", action="store_true")
    a = ap.parse_args()
    if not a.score_only:
        if not (a.skip_prepare and (WORK / "items_retrieval.jsonl").exists()):
            prepare()
        ask_all(a.models.split(","))
    score()
