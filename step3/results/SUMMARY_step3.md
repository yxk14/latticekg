# LatticeKG Step 3 results (RTX 5090)

## Question sets

```
{
 "A": {
  "n": 1000,
  "yes": 307
 },
 "B": {
  "n": 1000,
  "yes": 521
 },
 "C": {
  "n": 1000,
  "yes": 500
 },
 "N1": {
  "n": 500,
  "yes": 250
 },
 "N2": {
  "n": 500,
  "yes": 250
 },
 "A_traps": 400
}
```

## Local LLMs answering from five representations of the same facts

Accuracy (Brier in brackets; lower Brier is better). A = known as of t, B = onset within window, C = fatal as of t (balanced), N1/N2 = non-temporal controls.

Accuracy scores the reported probability (p >= 0.5 means yes), so a 'possible' answer with p = 0.5 counts as a yes; 'B exact' is the plain categorical accuracy where 'possible' is wrong whenever the hidden onset settles the question. The probability is reconciled with the stated answer at parsing time (see parse_answer in common3.py). The '+thinking' rows are a 200-items-per-set random subset with reasoning enabled.

### LatticeKG engine (no LLM)

| Representation | A | A traps | B | B exact | B open items | C | N1 | N2 | confidently wrong (A, B, C) | unparsed |
|---|---|---|---|---|---|---|---|---|---|---|
| LatticeKG | 1.000 | 1.000 | 0.846 (0.100) | 0.555 | 0.654 | 1.000 | 1.000 | 1.000 | 0.000 / 0.000 / 0.000 | 0.000 |

### gpt-oss-20b

| Representation | A | A traps | B | B exact | B open items | C | N1 | N2 | confidently wrong (A, B, C) | unparsed |
|---|---|---|---|---|---|---|---|---|---|---|
| report text | 0.962 | 0.922 | 0.736 (0.273) | 0.342 | 0.584 | 0.997 | 0.998 | 1.000 | 0.019 / 0.010 / 0.003 | 0.000 |
| ordinary KG | 0.566 | 0.258 | 0.505 (0.495) | 0.505 | 0.368 | 0.551 | 0.974 | 0.968 | 0.281 / 0.495 / 0.214 | 0.000 |
| Graphiti (loaded today) | 0.602 | 0.383 | 0.506 (0.493) | 0.500 | 0.373 | 0.507 | 0.994 | 0.978 | 0.371 / 0.489 / 0.425 | 0.000 |
| Graphiti (FDA receipt as created_at) | 0.841 | 0.608 | 0.507 (0.492) | 0.500 | 0.375 | 0.974 | 0.998 | 0.996 | 0.151 / 0.488 / 0.024 | 0.000 |
| LatticeKG | 1.000 | 1.000 | 0.789 (0.173) | 0.495 | 0.551 | 0.996 | 0.994 | 0.998 | 0.000 / 0.061 / 0.000 | 0.001 |

### qwen3-32b

| Representation | A | A traps | B | B exact | B open items | C | N1 | N2 | confidently wrong (A, B, C) | unparsed |
|---|---|---|---|---|---|---|---|---|---|---|
| report text | 0.878 | 0.885 | 0.722 (0.246) | 0.499 | 0.515 | 0.848 | 1.000 | 0.992 | 0.122 / 0.177 / 0.152 | 0.000 |
| ordinary KG | 0.669 | 0.525 | 0.495 (0.499) | 0.495 | 0.366 | 0.554 | 0.990 | 0.990 | 0.277 / 0.505 / 0.445 | 0.000 |
| Graphiti (loaded today) | 0.673 | 0.713 | 0.557 (0.401) | 0.483 | 0.454 | 0.504 | 0.998 | 0.986 | 0.323 / 0.368 / 0.496 | 0.000 |
| Graphiti (FDA receipt as created_at) | 0.825 | 0.705 | 0.530 (0.436) | 0.497 | 0.427 | 0.970 | 0.996 | 0.988 | 0.171 / 0.421 / 0.030 | 0.000 |
| LatticeKG | 0.990 | 1.000 | 0.706 (0.241) | 0.511 | 0.591 | 0.991 | 1.000 | 0.992 | 0.010 / 0.168 / 0.009 | 0.000 |

### qwen3-32b +thinking

| Representation | A | A traps | B | B exact | B open items | C | N1 | N2 | confidently wrong (A, B, C) | unparsed |
|---|---|---|---|---|---|---|---|---|---|---|
| report text | 1.000 | 1.000 | 0.790 (0.147) | 0.420 | 0.535 | 1.000 | 1.000 | 0.995 | 0.000 / 0.000 / 0.000 | 0.000 |
| ordinary KG | 0.565 | 0.187 | 0.530 (0.465) | 0.530 | 0.395 | 0.585 | 1.000 | 1.000 | 0.240 / 0.470 / 0.280 | 0.005 |
| Graphiti (loaded today) | 0.630 | 0.720 | 0.530 (0.461) | 0.525 | 0.395 | 0.430 | 0.995 | 0.990 | 0.365 / 0.470 / 0.570 | 0.000 |
| Graphiti (FDA receipt as created_at) | 0.955 | 0.893 | 0.530 (0.456) | 0.530 | 0.395 | 0.995 | 1.000 | 0.985 | 0.045 / 0.470 / 0.005 | 0.000 |
| LatticeKG | 1.000 | 1.000 | 0.770 (0.189) | 0.460 | 0.523 | 1.000 | 1.000 | 0.995 | 0.000 / 0.065 / 0.000 | 0.010 |

### qwen3-8b

| Representation | A | A traps | B | B exact | B open items | C | N1 | N2 | confidently wrong (A, B, C) | unparsed |
|---|---|---|---|---|---|---|---|---|---|---|
| report text | 0.858 | 0.770 | 0.717 (0.215) | 0.582 | 0.605 | 0.941 | 0.998 | 1.000 | 0.117 / 0.166 / 0.059 | 0.000 |
| ordinary KG | 0.648 | 0.443 | 0.624 (0.332) | 0.604 | 0.544 | 0.543 | 0.998 | 0.998 | 0.321 / 0.334 / 0.457 | 0.000 |
| Graphiti (loaded today) | 0.666 | 0.660 | 0.521 (0.249) | 0.011 | 0.566 | 0.513 | 0.994 | 1.000 | 0.327 / 0.003 / 0.483 | 0.000 |
| Graphiti (FDA receipt as created_at) | 0.821 | 0.647 | 0.521 (0.243) | 0.044 | 0.566 | 0.890 | 1.000 | 0.998 | 0.159 / 0.006 / 0.099 | 0.000 |
| LatticeKG | 0.998 | 1.000 | 0.575 (0.289) | 0.435 | 0.571 | 0.953 | 0.998 | 1.000 | 0.002 / 0.220 / 0.046 | 0.000 |

### Headline: temporal sets vs non-temporal controls

```
{
 "LatticeKG engine (no LLM)": {
  "latticekg": {
   "temporal_mean_accuracy": 0.9487,
   "control_mean_accuracy": 1.0,
   "worst_paraphrase_spread": 0.0402
  }
 },
 "gpt-oss-20b": {
  "graphiti_ingest": {
   "temporal_mean_accuracy": 0.5383,
   "control_mean_accuracy": 0.986,
   "worst_paraphrase_spread": 0.079
  },
  "graphiti_receipt": {
   "temporal_mean_accuracy": 0.774,
   "control_mean_accuracy": 0.997,
   "worst_paraphrase_spread": 0.0963
  },
  "latticekg": {
   "temporal_mean_accuracy": 0.9283,
   "control_mean_accuracy": 0.996,
   "worst_paraphrase_spread": 0.0664
  },
  "plain_kg": {
   "temporal_mean_accuracy": 0.5407,
   "control_mean_accuracy": 0.971,
   "worst_paraphrase_spread": 0.0848
  },
  "text": {
   "temporal_mean_accuracy": 0.8983,
   "control_mean_accuracy": 0.999,
   "worst_paraphrase_spread": 0.1155
  }
 },
 "qwen3-32b": {
  "graphiti_ingest": {
   "temporal_mean_accuracy": 0.578,
   "control_mean_accuracy": 0.992,
   "worst_paraphrase_spread": 0.0782
  },
  "graphiti_receipt": {
   "temporal_mean_accuracy": 0.775,
   "control_mean_accuracy": 0.992,
   "worst_paraphrase_spread": 0.0679
  },
  "latticekg": {
   "temporal_mean_accuracy": 0.8957,
   "control_mean_accuracy": 0.996,
   "worst_paraphrase_spread": 0.0282
  },
  "plain_kg": {
   "temporal_mean_accuracy": 0.5727,
   "control_mean_accuracy": 0.99,
   "worst_paraphrase_spread": 0.0748
  },
  "text": {
   "temporal_mean_accuracy": 0.816,
   "control_mean_accuracy": 0.996,
   "worst_paraphrase_spread": 0.1315
  }
 },
 "qwen3-32b +thinking": {
  "graphiti_ingest": {
   "temporal_mean_accuracy": 0.53,
   "control_mean_accuracy": 0.9925,
   "worst_paraphrase_spread": 0.1727
  },
  "graphiti_receipt": {
   "temporal_mean_accuracy": 0.8267,
   "control_mean_accuracy": 0.9925,
   "worst_paraphrase_spread": 0.1652
  },
  "latticekg": {
   "temporal_mean_accuracy": 0.9233,
   "control_mean_accuracy": 0.9975,
   "worst_paraphrase_spread": 0.0161
  },
  "plain_kg": {
   "temporal_mean_accuracy": 0.56,
   "control_mean_accuracy": 1.0,
   "worst_paraphrase_spread": 0.2052
  },
  "text": {
   "temporal_mean_accuracy": 0.93,
   "control_mean_accuracy": 0.9975,
   "worst_paraphrase_spread": 0.054
  }
 },
 "qwen3-8b": {
  "graphiti_ingest": {
   "temporal_mean_accuracy": 0.5667,
   "control_mean_accuracy": 0.997,
   "worst_paraphrase_spread": 0.0679
  },
  "graphiti_receipt": {
   "temporal_mean_accuracy": 0.744,
   "control_mean_accuracy": 0.999,
   "worst_paraphrase_spread": 0.1697
  },
  "latticekg": {
   "temporal_mean_accuracy": 0.842,
   "control_mean_accuracy": 0.999,
   "worst_paraphrase_spread": 0.147
  },
  "plain_kg": {
   "temporal_mean_accuracy": 0.605,
   "control_mean_accuracy": 0.998,
   "worst_paraphrase_spread": 0.0648
  },
  "text": {
   "temporal_mean_accuracy": 0.8387,
   "control_mean_accuracy": 0.999,
   "worst_paraphrase_spread": 0.1183
  }
 }
}
```

## Box vs point embeddings for onset narrowing (Phase 2 preview)

Setup: {'train': 868950, 'calib': 173876, 'test': 40471, 'device': 'cuda', 'alpha': 0.1, 'epochs': 30, 'dim': 32, 'seeds': [0, 1, 2]}

| Method | coverage | width ratio | interval score | rare drugs | common drugs | empty joins |
|---|---|---|---|---|---|---|
| lattice range alone | 0.991 | 0.877 | 0.985 | 0.999 | 0.982 |  |
| practitioner rule (step 2) | 0.961 | 0.764 | 0.929 | 0.971 | 0.919 |  |
| point embedding + calibrated band, joined with lattice | 0.971 ± 0.000 | 0.860 ± 0.000 | 1.113 ± 0.003 | 1.111 ± 0.002 | 1.114 ± 0.003 | 0.074 ± 0.000 |
| box embedding, joined with lattice | 0.937 ± 0.001 | 0.760 ± 0.001 | 1.323 ± 0.014 | 1.365 ± 0.049 | 1.313 ± 0.006 | 0.061 ± 0.001 |
| lattice-aware box (trained through the join) | 0.920 ± 0.031 | 0.789 ± 0.047 | 1.044 ± 0.074 | 1.044 ± 0.038 | 1.044 ± 0.082 | 0.033 ± 0.028 |

## Real Graphiti on real FAERS report versions

```
{
 "cases": 60,
 "episodes": 111,
 "episode_failures": 2,
 "edges": 814,
 "edges_with_valid_at": 520,
 "edges_invalidated": 26,
 "edges_expired": 26,
 "created_at_equals_loading_time_share": 1.0,
 "reaction_edges_from_partial_dates": 120,
 "of_which_valid_at_inside_reported_range": 83,
 "of_which_valid_at_is_first_day": 67,
 "note": "valid_at is one datetime by schema, so a month-only onset is always stored as a single day",
 "as_of_fatal_questions": {
  "n": 60,
  "accuracy": 0.6833,
  "accuracy_before_death_reported": 0.9667,
  "accuracy_after": 0.4
 }
}
```

## As-of cut in Neo4j (LPG relationship properties)

| Query | no index median / p95 ms | range index median / p95 ms |
|---|---|---|
| plain | 2.06 / 6.29 | 2.43 / 6.42 |
| as_of | 2.87 / 7.56 | 2.71 / 7.46 |
| as_of_onset | 2.88 / 7.76 | 2.78 / 7.66 |
| neighbour | 21.99 / 145.2 | 21.34 / 142.89 |

Edges loaded: 5,000,000; load time 2.2 min.
