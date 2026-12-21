"""Stage S5 (optional): is the as-of cut cheap in a real graph database?

Loads the step-2 KGX export (drug -has_adverse_event-> reaction, one edge per case) into Neo4j as LPG
relationship properties (start_lo, start_hi, start_level, recorded_at, case_id: the storage form of report §4.3)
and times four query shapes on random drugs, reactions and dates:
  plain        does any edge D -> R exist? (an ordinary KG, no time)
  as_of        ... recorded on or before t            (the as-of cut)
  as_of_onset  ... recorded by t AND onset certainly before t2 / possibly before t2 (three-valued)
  neighbour    top reactions of D as of t             (a 1-hop traversal under the cut)
with and without a range index on recorded_at. Writes results/neo4j_latency.json.
Needs Neo4j 5 (bash start_neo4j.sh) and the KGX export (step2 stage 8).
"""
import gzip, csv, sys, time, random, json
import numpy as np
from common3 import CFG, EXPORT, ROOT, log, save_json

sys.path.insert(0, str(ROOT.parent / "engine"))
import edtf                                               # noqa: E402

G, L = CFG["graphiti"], CFG["neo4j_latency"]


def edges():
    with gzip.open(EXPORT / "kgx_edges.tsv.gz", "rt") as f:
        for i, r in enumerate(csv.DictReader(f, delimiter="\t")):
            if L["max_edges"] and i >= L["max_edges"]:
                break
            try:
                s, _, _ = edtf.parse_interval(r["temporal_interval_qualifier"] or "")
                lo, hi, lvl = s.lo, s.hi, s.level.name
            except Exception:
                lo, hi, lvl = None, None, "U"
            rec = edtf.parse_endpoint(r["lkg_recorded_at"]).lo if r["lkg_recorded_at"] else None
            yield dict(s=r["subject"], o=r["object"], lo=lo if lvl != "U" else None, hi=hi if lvl != "U" else None, lvl=lvl,
                       rec=rec, case=r["lkg_case_id"], edtf=r["temporal_interval_qualifier"])


def timed(sess, q, params, n):
    ts = []
    for p in params[:n]:
        t0 = time.perf_counter(); sess.run(q, **p).consume(); ts.append((time.perf_counter() - t0) * 1000)
    return dict(median_ms=round(float(np.median(ts)), 2), p95_ms=round(float(np.percentile(ts, 95)), 2))


if __name__ == "__main__":
    from neo4j import GraphDatabase
    drv = GraphDatabase.driver(G["neo4j_uri"], auth=(G["neo4j_user"], G["neo4j_password"]))
    with drv.session() as s:
        s.run("MATCH (n:LkgDrug) DETACH DELETE n").consume(); s.run("MATCH (n:LkgPT) DETACH DELETE n").consume()
        s.run("CREATE CONSTRAINT lkgd IF NOT EXISTS FOR (n:LkgDrug) REQUIRE n.id IS UNIQUE").consume()
        s.run("CREATE CONSTRAINT lkgp IF NOT EXISTS FOR (n:LkgPT) REQUIRE n.id IS UNIQUE").consume()
        s.run("DROP INDEX lkg_rec IF EXISTS").consume()
        t0 = time.time(); batch, n, pairs, recs = [], 0, [], []
        q = ("UNWIND $rows AS r MERGE (d:LkgDrug {id: r.s}) MERGE (p:LkgPT {id: r.o}) "
             "CREATE (d)-[:HAS_ADVERSE_EVENT {start_lo: r.lo, start_hi: r.hi, start_level: r.lvl, recorded_at: r.rec, case_id: r.case, edtf: r.edtf}]->(p)")
        for e in edges():
            batch.append(e); n += 1
            if len(pairs) < 50000 and random.random() < 0.01:
                pairs.append((e["s"], e["o"])); recs.append(e["rec"])
            if len(batch) == 20000:
                s.run(q, rows=batch).consume(); batch = []
                if n % 1000000 == 0:
                    log(f"loaded {n:,} edges, {n / (time.time() - t0):,.0f}/s")
        if batch:
            s.run(q, rows=batch).consume()
        load_s = time.time() - t0; log(f"loaded {n:,} edges in {load_s / 60:.1f} min")
        R = random.Random(0); recs = [r for r in recs if r is not None]
        params = []
        for _ in range(L["n_queries"]):
            d, o = R.choice(pairs); t = R.choice(recs)
            params.append(dict(d=d, o=o, t=t, t2=t - R.randint(0, 365)))
        Q = {"plain": "MATCH (d:LkgDrug {id:$d})-[e:HAS_ADVERSE_EVENT]->(p:LkgPT {id:$o}) RETURN count(e) > 0",
             "as_of": "MATCH (d:LkgDrug {id:$d})-[e:HAS_ADVERSE_EVENT]->(p:LkgPT {id:$o}) WHERE e.recorded_at <= $t RETURN count(e) > 0",
             "as_of_onset": "MATCH (d:LkgDrug {id:$d})-[e:HAS_ADVERSE_EVENT]->(p:LkgPT {id:$o}) WHERE e.recorded_at <= $t "
                            "RETURN sum(CASE WHEN e.start_hi <= $t2 THEN 1 ELSE 0 END) AS definite, "
                            "sum(CASE WHEN e.start_lo <= $t2 THEN 1 ELSE 0 END) AS possible",
             "neighbour": "MATCH (d:LkgDrug {id:$d})-[e:HAS_ADVERSE_EVENT]->(p:LkgPT) WHERE e.recorded_at <= $t "
                          "RETURN p.id, count(*) AS c ORDER BY c DESC LIMIT 20"}
        for k in Q:                                                    # warm up
            timed(s, Q[k], params, 20)
        res = {"edges_loaded": n, "load_minutes": round(load_s / 60, 1), "queries_per_shape": L["n_queries"], "no_index": {}, "with_range_index": {}}
        for k, q_ in Q.items():
            res["no_index"][k] = timed(s, q_, params, L["n_queries"])
        s.run("CREATE RANGE INDEX lkg_rec IF NOT EXISTS FOR ()-[e:HAS_ADVERSE_EVENT]-() ON (e.recorded_at)").consume()
        s.run("CALL db.awaitIndexes(3600)").consume()
        for k in Q:
            timed(s, Q[k], params, 20)
        for k, q_ in Q.items():
            res["with_range_index"][k] = timed(s, q_, params, L["n_queries"])
    drv.close()
    res["note"] = "Overhead of the as-of cut = as_of minus plain. Times are per query, warm cache, single client."
    save_json(res, "neo4j_latency.json"); log(json.dumps(res, indent=1))
