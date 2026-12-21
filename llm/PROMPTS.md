# Prompts and model settings

Generated from `step3/llm_eval.py`, `step3/build_items.py`, `step3/config.json` and `step3b/config.json`.
Every prompt is `LEGEND[representation]`, a blank line, `Facts:` with the rendered facts, a blank line, and
`Question:` with one of the three wordings. The wording is fixed per item (seeded), so all representations
and models see the same wording for the same item.

## System prompt

```text
You answer questions about FDA adverse event reports (FAERS) using ONLY the facts given. Pay attention to what each date means. Reply with one JSON object and nothing after it: {"answer": "yes" | "no" | "possible", "probability": <probability from 0 to 1 that the true answer is yes>, "reason": "<one short sentence>"}. Use "possible" only when the facts cannot settle the question.
```

## Representation legends

**text**

```text
Facts are excerpts of FAERS report text. Dates are written exactly as the reporter gave them. 'Received by FDA' is the date the FDA received that report version.
```

**plain_kg**

```text
Facts are knowledge-graph edges. Each edge carries one date (the date of the event).
```

**graphiti_ingest**

```text
Facts are knowledge-graph edges in the Graphiti temporal model. valid_at / invalid_at: when the fact became true / stopped being true in the world. created_at: when the edge was added to the graph.
```

**graphiti_receipt**

```text
Facts are knowledge-graph edges in the Graphiti temporal model. valid_at / invalid_at: when the fact became true / stopped being true in the world. created_at: when the edge was added to the graph.
```

**latticekg**

```text
Facts are LatticeKG edges. A date range [a .. b] means the event happened on some day in that range; level E = exact day, G = calendar unit (month, quarter or year), R = bounded only by other events. recorded_at is the date the FDA received the report version that stated the fact. When a question asks 'as of' a date, only facts recorded on or before that date are shown (the as-of cut).
```

## Question wordings (three per set)

`{D}` drug, `{R}` reaction, `{C}` case id, `{t}` as-of date, `{W}` onset window (30 days). N1 and N2 are non-temporal control sets.

**A**

1. As of {t}, had the FDA received any adverse event report of {R} with {D}?
2. On {t}, would the FDA's database already have contained a report linking {D} to {R}?
3. By the date {t}, was there at least one FAERS report of {R} in a patient taking {D}?

**B**

1. Did the {R} start within {W} days of starting {D}?
2. Was the onset of {R} no more than {W} days after the patient began {D}?
3. Is it true that {R} began within the first {W} days of {D} therapy?

**C**

1. As of {t}, had case {C} been reported to the FDA as fatal?
2. On {t}, did the FDA's information about case {C} include a death?
3. By {t}, was case {C} known to the FDA to have a fatal outcome?

**N1**

1. Has {R} ever been reported with {D}?
2. Is there any FAERS report of {R} in a patient taking {D}?
3. Do the reports include at least one case of {R} with {D}?

**N2**

1. Was case {C} reported as fatal in any version of its report?
2. Did any report version of case {C} record a death?
3. Is case {C} a fatal case?

## Models (vLLM, temperature 0)

| name | Hugging Face id | vLLM serve arguments | request extras | max tokens |
|---|---|---|---|---|
| qwen3-32b | `Qwen/Qwen3-32B-AWQ` | `--max-model-len 24576 --gpu-memory-utilization 0.92 --quantization awq_marlin` | `{"chat_template_kwargs": {"enable_thinking": false}}` | 400 |
| gpt-oss-20b | `openai/gpt-oss-20b` | `--max-model-len 24576 --gpu-memory-utilization 0.92` | `{"reasoning_effort": "low"}` | 1500 |
| qwen3-8b | `Qwen/Qwen3-8B` | `--max-model-len 24576 --gpu-memory-utilization 0.92` | `{"chat_template_kwargs": {"enable_thinking": false}}` | 400 |

Reasoning subset: qwen3-32b, 200 items per set, max tokens 4000, `{"chat_template_kwargs": {"enable_thinking": true}}`. Concurrency 32. Items per set: `{"A": 1000, "B": 1000, "C": 1000, "N1": 500, "N2": 500}`, seed 0, A trap share 0.4. Graphiti 'loaded today' uses created_at = 2026-10-01T00:00:00Z.

## Retrieval settings (Section V-G, `step3b/`)

- Embedder: `BAAI/bge-small-en-v1.5`, one chunk per report version, restricted to the question's drug.
- Report text: hybrid retrieval, cosine similarity plus a keyword bonus of 0.5 for an exact match of the reaction term or case id.
- Ordinary KG and Graphiti (receipt clock): similarity ranking with no time filter.
- LatticeKG: the as-of cut is applied inside the query, then the k earliest-recorded edges are shown.
- k = 5, 20, 50; items `{"A": 600, "C": 400}` taken from the step 3 item file; models qwen3-32b, gpt-oss-20b.
