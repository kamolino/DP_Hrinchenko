Common interval T = 3.3178 M interactions (warm-up included); dev = 200 tasks (seed 1302000); final = 300 tasks (seed 1402000).

| Variant | Seed | Env seeds | AUC_norm (dev) | Dev: start / after warm-up / last | Interactions to 80 % (dev) | Final success k/n | Wilson 95 % CI | Final pos. error median / P90 [cm] | Final angle error median / P90 [°] | Interactions | Training time [min] (without eval) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A6-scratch | 0 | 722000–722011 | 0.000 | 0.0 / 0.0 / 0.0 % | not reached | 0/300 (0.0 %) | 0.0–1.3 % | 7.03 / 13.22 | 88.5 / 161.7 | 3,317,760 | 30.3 (39.0 wall) |
| A6-scratch | 10000 | 732000–732011 | 0.000 | 0.0 / 0.0 / 0.0 % | not reached | 0/300 (0.0 %) | 0.0–1.3 % | 7.03 / 13.22 | 88.5 / 161.7 | 3,317,760 | 30.3 (38.9 wall) |
| A6-scratch | 20000 | 742000–742011 | 0.000 | 0.0 / 0.0 / 0.0 % | not reached | 0/300 (0.0 %) | 0.0–1.3 % | 7.03 / 13.22 | 88.5 / 161.7 | 3,317,760 | 29.6 (38.1 wall) |
| A6-transfer | 0 | 722000–722011 | 0.834 | 74.0 / 74.0 / 90.0 % | 1.31 M | 272/300 (90.7 %) | 86.8–93.5 % | 1.31 / 1.98 | 2.9 / 9.3 | 3,317,760 | 32.4 (35.4 wall) |
| A6-transfer | 10000 | 732000–732011 | 0.827 | 74.0 / 74.0 / 89.0 % | 1.31 M | 263/300 (87.7 %) | 83.5–90.9 % | 1.37 / 6.70 | 2.8 / 25.9 | 3,317,760 | 32.7 (35.6 wall) |
| A6-transfer | 20000 | 742000–742011 | 0.839 | 74.0 / 74.0 / 91.5 % | 1.31 M | 264/300 (88.0 %) | 83.8–91.2 % | 1.38 / 5.43 | 3.0 / 15.9 | 3,317,760 | 32.5 (35.4 wall) |

Paired by training seed (transfer − scratch):

| Seed | ΔAUC_norm | Δ final success [pp] | paired 95 % CI (Newcombe) | McNemar p |
|---|---|---|---|---|
| 0 | +0.834 | +90.7 | +86.6 … +93.5 | 2.64e-82 |
| 10000 | +0.827 | +87.7 | +83.3 … +90.9 | 1.35e-79 |
| 20000 | +0.839 | +88.0 | +83.6 … +91.2 | 6.75e-80 |

ΔAUC_norm over 3 seed pairs: mean +0.833, range +0.827 … +0.839, t-interval 95 % +0.818 … +0.849 (df = 2; only a few seeds, so the interval is wide).
Final success transfer − scratch (paired seed + task bootstrap): +88.8 pp [+85.0, +92.3].
