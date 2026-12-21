"""Stage S4 (optional): load real FAERS report versions into the REAL Graphiti and see what it stores.

The LLM-baseline stage simulates Graphiti's data model. This stage checks the simulation against Graphiti itself
on a small sample of real cases (config graphiti.n_cases): each report version becomes one Graphiti episode,
ingested in FDA-receipt order with reference_time = FDA receipt date (the most favourable loading). Then:
  1. what valid_at Graphiti's LLM extraction assigns to partial onset dates ("May 2017", "2019"),
  2. what created_at it stores (loading time or the reference time),
  3. whether the death in a follow-up version invalidates or expires anything,
  4. a few as-of questions answered from Graphiti search results by the same local LLM.
Needs: Neo4j 5 at graphiti.neo4j_uri (bash start_neo4j.sh), the LLM server (started here), pip graphiti-core.
Writes results/graphiti_check.json and work/graphiti_edges.jsonl. Failures are logged, not fatal.
"""
import asyncio, json, os, random, datetime as dt
import pandas as pd
from common3 import CFG, PROC, RES, WORK, ROOT, LLM, parse_answer, wait_for_server, to_date, log, save_json
from build_items import as_version, text_block

G = CFG["graphiti"]; BASE = CFG["llm"]["base_url"]


def pick_cases(n):
    B = pd.read_pickle(PROC / "benchmark.pkl"); rep = B["reports"]
    C = pd.read_pickle(PROC / "qa_items_C.pkl")                     # cases whose death arrived in a follow-up
    part = rep[rep.onset.map(lambda o: isinstance(o, tuple) and o[2] == "G")].caseid.unique()
    cases = list(C.caseid.sample(min(len(C), n // 2), random_state=0)) + list(pd.Series(part).sample(min(len(part), n - n // 2), random_state=0))
    by_case = {cid: [as_version(x) for x in g.sort_values("version").itertuples()] for cid, g in rep[rep.caseid.isin(cases)].groupby("caseid")}
    return by_case, C.set_index("caseid")


class STEmbedder:
    """Local sentence-transformers embedder with Graphiti's EmbedderClient interface."""

    def __init__(self, name):
        from sentence_transformers import SentenceTransformer
        self.m = SentenceTransformer(name, device="cuda" if __import__("torch").cuda.is_available() else "cpu")

    async def create(self, input_data):
        x = input_data if isinstance(input_data, str) else input_data[0] if isinstance(input_data, list) and input_data and isinstance(input_data[0], str) else str(input_data)
        return self.m.encode(x).tolist()

    async def create_batch(self, input_data_list):
        return [v.tolist() for v in self.m.encode(list(input_data_list))]


async def main():
    from graphiti_core import Graphiti
    from graphiti_core.nodes import EpisodeType
    from graphiti_core.llm_client.config import LLMConfig
    from graphiti_core.llm_client.openai_generic_client import OpenAIGenericClient
    from graphiti_core.cross_encoder.openai_reranker_client import OpenAIRerankerClient
    from graphiti_core.embedder.client import EmbedderClient

    class Emb(STEmbedder, EmbedderClient):
        pass

    served = wait_for_server(BASE)
    cfg = LLMConfig(api_key="local", model=served, small_model=served, base_url=BASE)
    class CappedClient(OpenAIGenericClient):
        """graphiti-core 0.30 passes max_tokens=16,384 explicitly from its extraction code, more than the served
        context (12,288). Every call ends in _generate_response, so the cap is applied there; 4,096 is plenty for its JSON."""

        async def _generate_response(self, messages, response_model=None, max_tokens=None, model_size=None, **kw):
            max_tokens = min(max_tokens or 4096, 4096)
            return await super()._generate_response(messages, response_model, max_tokens=max_tokens, model_size=model_size, **kw)

    llm = CappedClient(config=cfg, max_tokens=4096)
    from openai import AsyncOpenAI
    g = Graphiti(G["neo4j_uri"], G["neo4j_user"], G["neo4j_password"], llm_client=llm, embedder=Emb(G["embed_hf"]),
                 cross_encoder=OpenAIRerankerClient(client=AsyncOpenAI(base_url=BASE, api_key="local"), config=cfg))
    await g.build_indices_and_constraints()
    by_case, Cidx = pick_cases(G["n_cases"]); load_start = dt.datetime.now(dt.timezone.utc)
    eps, fails = [], 0
    versions = sorted((v for vs in by_case.values() for v in vs), key=lambda v: v["rec"])
    for v in versions:
        ref = dt.datetime.fromisoformat(to_date(v["rec"])).replace(tzinfo=dt.timezone.utc)
        try:
            await g.add_episode(name=f"FAERS {v['pid']}", episode_body=text_block([v])[0], source=EpisodeType.text,
                                source_description="FAERS adverse event report", reference_time=ref, group_id=f"case{v['caseid']}")
            eps.append(v["pid"])
        except Exception as e:
            fails += 1; log(f"episode {v['pid']} failed: {e}")
    log(f"ingested {len(eps)} episodes, {fails} failures")

    rows = []
    er = await g.driver.execute_query(
        "MATCH (a)-[e:RELATES_TO]->(b) RETURN a.name AS s, e.name AS r, b.name AS o, e.fact AS fact, "
        "e.valid_at AS valid_at, e.invalid_at AS invalid_at, e.created_at AS created_at, e.expired_at AS expired_at, "
        "e.reference_time AS reference_time, e.group_id AS gid")
    for x in er.records:
        rows.append({k: (str(x[k]) if x[k] is not None else None) for k in x.keys()})
    with open(WORK / "graphiti_edges.jsonl", "w") as f:
        for x in rows:
            f.write(json.dumps(x) + "\n")

    # 1-3: what Graphiti stored
    onset_edges, in_range, first_day = 0, 0, 0
    partial = {f"case{v['caseid']}": v for vs in by_case.values() for v in vs if v.get("on_level") == "G"}
    for x in rows:
        v = partial.get(x["gid"])
        if v and x["valid_at"] and any(p.lower() in (x["fact"] or "").lower() for p in v["pts"]):
            onset_edges += 1; d = x["valid_at"][:10]
            in_range += to_date(v["on_lo"]) <= d <= to_date(v["on_hi"]); first_day += d == to_date(v["on_lo"])
    created = [x["created_at"] for x in rows if x["created_at"]]
    after_load = sum(1 for c in created if c[:19] >= load_start.isoformat()[:19])
    res = dict(cases=len(by_case), episodes=len(eps), episode_failures=fails, edges=len(rows),
               edges_with_valid_at=sum(1 for x in rows if x["valid_at"]), edges_invalidated=sum(1 for x in rows if x["invalid_at"]),
               edges_expired=sum(1 for x in rows if x["expired_at"]),
               created_at_equals_loading_time_share=round(after_load / max(len(created), 1), 4),
               reaction_edges_from_partial_dates=onset_edges,
               of_which_valid_at_inside_reported_range=in_range, of_which_valid_at_is_first_day=first_day,
               note="valid_at is one datetime by schema, so a month-only onset is always stored as a single day")

    # 4: as-of fatal questions answered from Graphiti search results
    ask = LLM(BASE, served, cache_name="graphiti_qa.sqlite", extra={"chat_template_kwargs": {"enable_thinking": False}})
    qa = []
    for cid in [c for c in by_case if c in Cidx.index]:
        x = Cidx.loc[cid]
        for t, gold in ((int(x.t), "no"), (int(x.first_fatal) + 30, "yes")):
            q = f"As of {to_date(t)}, had case {cid} been reported to the FDA as fatal?"
            try:
                hits = await g.search(f"case {cid} death fatal outcome", group_ids=[f"case{cid}"], num_results=10)
                facts = "\n".join(f"- {h.fact} (valid_at: {h.valid_at}, invalid_at: {h.invalid_at}, created_at: {h.created_at})" for h in hits)
            except Exception as e:
                facts = f"(search failed: {e})"
            raw = ask.ask("Answer from the facts only. Reply with JSON {\"answer\": \"yes\"|\"no\"|\"possible\", \"probability\": p}.",
                          f"Facts from a Graphiti temporal knowledge graph:\n{facts}\n\nQuestion: {q}")
            a, p = parse_answer(raw); qa.append(dict(caseid=int(cid), t=to_date(t), gold=gold, answer=a))
    if qa:
        D = pd.DataFrame(qa)
        res["as_of_fatal_questions"] = dict(n=len(D), accuracy=round(float((D.answer == D.gold).mean()), 4),
                                            accuracy_before_death_reported=round(float((D[D.gold == "no"].answer == "no").mean()), 4),
                                            accuracy_after=round(float((D[D.gold == "yes"].answer == "yes").mean()), 4))
    await g.close()
    save_json(res, "graphiti_check.json"); log(json.dumps(res, indent=1))


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(ROOT))
    from llm_eval import start_server, stop_server
    m = next(m for m in CFG["llm"]["models"] if m["name"] == CFG["llm"]["models"][0]["name"])
    # Graphiti's own prompts cannot pass chat_template_kwargs, so Qwen3 thinking is switched off server-side for this stage
    m = dict(m, serve_args=m.get("serve_args", "") + " --default-chat-template-kwargs '{\"enable_thinking\": false}'")
    p = start_server(m)
    try:
        asyncio.run(main())
    except Exception as e:
        log(f"graphiti check failed: {e}"); save_json({"error": str(e)}, "graphiti_check.json")
    finally:
        stop_server(p)
