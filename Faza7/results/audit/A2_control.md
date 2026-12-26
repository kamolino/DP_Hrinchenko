Limit chosen on the dev set before the final control runs: scripted steps per attempt median 293, P95 293, max 293 (1350 attempts) → all-step limit per attempt = 1900 (global limit 9000 unchanged).

| Protocol (Stage 3, 4 repairs, 500 final scenes) | Variant | S (Wilson 95 %) | Steps mean / median | Policy steps mean | Attempts per scene | Scenes > 9000 |
|---|---|---|---|---|---|---|
| Phase 6: 1600 policy steps per attempt | direct | 234/500 (46.8 %; 42.5–51.2) | 4190 / 2251 | 2831 | 4.79 | 14 |
| Phase 6: 1600 policy steps per attempt | 12 cm | 423/500 (84.6 %; 81.2–87.5) | 2030 / 1586 | 840 | 4.21 | 2 |
| Phase 7 control: 1900 control steps per attempt | direct | 230/500 (46.0 %; 41.7–50.4) | 4249 / 2254 | 2885 | 4.80 | 19 |
| Phase 7 control: 1900 control steps per attempt | 12 cm | 424/500 (84.8 %; 81.4–87.7) | 2041 / 1586 | 851 | 4.21 | 1 |

Paired 12 cm − direct on the same scenes:

| Protocol | Δ S [pp] | Newcombe 95 % CI | McNemar p | only 12 cm / only direct |
|---|---|---|---|---|
| Phase 6: 1600 policy steps per attempt | +37.8 | +33.0 … +42.3 | 2.1e-45 | 201 / 12 |
| Phase 7 control: 1900 control steps per attempt | +38.8 | +34.0 … +43.3 | 3.6e-48 | 204 / 10 |
