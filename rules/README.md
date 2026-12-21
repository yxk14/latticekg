# DatalogMTL rules

The programs are kept inline in `engine/meteor_check.py`, which builds the CORE and HULL datasets from uncertain
intervals, runs the unmodified MeTeoR reasoner twice, and checks Proposition 3 on random instances
(`results/meteor_check.json`). The `.dmtl` files here are copies of those programs for reading.

```bash
pip install meteor-reasoner==2.0.0
cd engine && python3 meteor_check.py
```
