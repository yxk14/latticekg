# Step 3b: oracle retrieval (step 3) vs real retrieval, same items

Items: {'A': 600, 'A traps': 300, 'A non-traps': 300, 'C': 400} (subset of step 3's A and C sets). Exact accuracy (categorical answer == gold).


## gpt-oss-20b

| Representation | subset | oracle (step 3) | k=5 | k=20 | k=50 |
|---|---|---|---|---|---|
| report text | A | 0.9517 | 0.9233 | 0.9417 | 0.9133 |
| report text | A traps | 0.92 | 0.9133 | 0.94 | 0.9 |
| report text | A non-traps | 0.9833 | 0.9333 | 0.9433 | 0.9267 |
| report text | C | 0.9975 | 0.99 | 0.9825 | 0.96 |
| ordinary KG | A | 0.4133 | 0.435 | 0.4117 | 0.385 |
| ordinary KG | A traps | 0.2333 | 0.29 | 0.2 | 0.1433 |
| ordinary KG | A non-traps | 0.5933 | 0.58 | 0.6233 | 0.6267 |
| ordinary KG | C | 0.3175 | 0.2925 | 0.2925 | 0.2925 |
| Graphiti (receipt as created_at) | A | 0.8 | 0.7933 | 0.7767 | 0.7617 |
| Graphiti (receipt as created_at) | A traps | 0.6033 | 0.64 | 0.58 | 0.5433 |
| Graphiti (receipt as created_at) | A non-traps | 0.9967 | 0.9467 | 0.9733 | 0.98 |
| Graphiti (receipt as created_at) | C | 0.98 | 0.985 | 0.985 | 0.985 |
| LatticeKG | A | 0.9417 | 0.9017 | 0.9017 | 0.9017 |
| LatticeKG | A traps | 0.9467 | 0.8833 | 0.8833 | 0.8833 |
| LatticeKG | A non-traps | 0.9367 | 0.92 | 0.92 | 0.92 |
| LatticeKG | C | 0.98 | 0.9825 | 0.9825 | 0.9825 |

## qwen3-32b

| Representation | subset | oracle (step 3) | k=5 | k=20 | k=50 |
|---|---|---|---|---|---|
| report text | A | 0.89 | 0.82 | 0.7967 | 0.76 |
| report text | A traps | 0.89 | 0.83 | 0.7833 | 0.77 |
| report text | A non-traps | 0.89 | 0.81 | 0.81 | 0.75 |
| report text | C | 0.855 | 0.7325 | 0.665 | 0.66 |
| ordinary KG | A | 0.6083 | 0.6067 | 0.5883 | 0.5783 |
| ordinary KG | A traps | 0.53 | 0.5467 | 0.4967 | 0.47 |
| ordinary KG | A non-traps | 0.6867 | 0.6667 | 0.68 | 0.6867 |
| ordinary KG | C | 0.5425 | 0.5425 | 0.54 | 0.54 |
| Graphiti (receipt as created_at) | A | 0.8017 | 0.8067 | 0.8033 | 0.7967 |
| Graphiti (receipt as created_at) | A traps | 0.7 | 0.7467 | 0.72 | 0.7067 |
| Graphiti (receipt as created_at) | A non-traps | 0.9033 | 0.8667 | 0.8867 | 0.8867 |
| Graphiti (receipt as created_at) | C | 0.96 | 0.96 | 0.96 | 0.96 |
| LatticeKG | A | 0.9883 | 0.9883 | 0.9883 | 0.9883 |
| LatticeKG | A traps | 1.0 | 1.0 | 1.0 | 1.0 |
| LatticeKG | A non-traps | 0.9767 | 0.9767 | 0.9767 | 0.9767 |
| LatticeKG | C | 0.99 | 0.99 | 0.99 | 0.99 |

## Report text: accuracy when the needed report was / was not in the top k

A: needed = the earliest-received report of the drug-reaction pair. C: needed = every version of the case.

| Model | subset | k | recall | acc if found (n) | acc if missed (n) |
|---|---|---|---|---|---|
| gpt-oss-20b | A | 5 | 0.685 | 0.9513 (411) | 0.8624 (189) |
| gpt-oss-20b | A | 20 | 0.863 | 0.944 (518) | 0.9268 (82) |
| gpt-oss-20b | A | 50 | 0.918 | 0.9129 (551) | 0.9184 (49) |
| gpt-oss-20b | A traps | 5 | 0.557 | 0.8982 (167) | 0.9323 (133) |
| gpt-oss-20b | A traps | 20 | 0.777 | 0.9313 (233) | 0.9701 (67) |
| gpt-oss-20b | A traps | 50 | 0.873 | 0.8893 (262) | 0.9737 (38) |
| gpt-oss-20b | A non-traps | 5 | 0.813 | 0.9877 (244) | 0.6964 (56) |
| gpt-oss-20b | A non-traps | 20 | 0.95 | 0.9544 (285) | 0.7333 (15) |
| gpt-oss-20b | A non-traps | 50 | 0.963 | 0.9343 (289) | 0.7273 (11) |
| gpt-oss-20b | C | 5 | 0.98 | 0.9898 (392) | 1.0 (8) |
| gpt-oss-20b | C | 20 | 1.0 | 0.9825 (400) | None (0) |
| gpt-oss-20b | C | 50 | 1.0 | 0.96 (400) | None (0) |
| qwen3-32b | A | 5 | 0.685 | 0.7981 (411) | 0.8677 (189) |
| qwen3-32b | A | 20 | 0.863 | 0.7741 (518) | 0.939 (82) |
| qwen3-32b | A | 50 | 0.918 | 0.7459 (551) | 0.9184 (49) |
| qwen3-32b | A traps | 5 | 0.557 | 0.7305 (167) | 0.9549 (133) |
| qwen3-32b | A traps | 20 | 0.777 | 0.721 (233) | 1.0 (67) |
| qwen3-32b | A traps | 50 | 0.873 | 0.7405 (262) | 0.9737 (38) |
| qwen3-32b | A non-traps | 5 | 0.813 | 0.8443 (244) | 0.6607 (56) |
| qwen3-32b | A non-traps | 20 | 0.95 | 0.8175 (285) | 0.6667 (15) |
| qwen3-32b | A non-traps | 50 | 0.963 | 0.7509 (289) | 0.7273 (11) |
| qwen3-32b | C | 5 | 0.98 | 0.7321 (392) | 0.75 (8) |
| qwen3-32b | C | 20 | 1.0 | 0.665 (400) | None (0) |
| qwen3-32b | C | 50 | 1.0 | 0.66 (400) | None (0) |

## A traps (gold = no): distribution of answers

| Model | Representation | k | yes | no | possible | unparsed |
|---|---|---|---|---|---|---|
| gpt-oss-20b | report text | 5 | 22 | 274 | 4 | 0 |
| gpt-oss-20b | report text | 20 | 14 | 282 | 4 | 0 |
| gpt-oss-20b | report text | 50 | 26 | 270 | 3 | 1 |
| gpt-oss-20b | ordinary KG | 5 | 163 | 87 | 50 | 0 |
| gpt-oss-20b | ordinary KG | 20 | 211 | 60 | 29 | 0 |
| gpt-oss-20b | ordinary KG | 50 | 235 | 43 | 22 | 0 |
| gpt-oss-20b | Graphiti (receipt as created_at) | 5 | 93 | 192 | 15 | 0 |
| gpt-oss-20b | Graphiti (receipt as created_at) | 20 | 121 | 174 | 5 | 0 |
| gpt-oss-20b | Graphiti (receipt as created_at) | 50 | 131 | 163 | 5 | 1 |
| gpt-oss-20b | LatticeKG | 5 | 0 | 265 | 35 | 0 |
| gpt-oss-20b | LatticeKG | 20 | 0 | 265 | 35 | 0 |
| gpt-oss-20b | LatticeKG | 50 | 0 | 265 | 35 | 0 |
| qwen3-32b | report text | 5 | 51 | 249 | 0 | 0 |
| qwen3-32b | report text | 20 | 65 | 235 | 0 | 0 |
| qwen3-32b | report text | 50 | 69 | 231 | 0 | 0 |
| qwen3-32b | ordinary KG | 5 | 128 | 164 | 8 | 0 |
| qwen3-32b | ordinary KG | 20 | 149 | 149 | 2 | 0 |
| qwen3-32b | ordinary KG | 50 | 157 | 141 | 2 | 0 |
| qwen3-32b | Graphiti (receipt as created_at) | 5 | 72 | 224 | 4 | 0 |
| qwen3-32b | Graphiti (receipt as created_at) | 20 | 80 | 216 | 4 | 0 |
| qwen3-32b | Graphiti (receipt as created_at) | 50 | 84 | 212 | 4 | 0 |
| qwen3-32b | LatticeKG | 5 | 0 | 300 | 0 | 0 |
| qwen3-32b | LatticeKG | 20 | 0 | 300 | 0 | 0 |
| qwen3-32b | LatticeKG | 50 | 0 | 300 | 0 | 0 |
