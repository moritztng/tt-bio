
## m77_c10.json chip 10 git  B=8
plain cold 403.844 s / warm 28.044 s per B=8 batch; idle 37.9 W at 1350.0 MHz
fold arm: **3.5346 s/fold**, 125.4 W mean (p90 187.0, 51 % of samples over 130.0 W), AICLK med 1293.0, 443.24 J/fold, T max 63.4 C

| stage | s/fold | W mean | AICLK med | J/fold | throttle tax s/fold |
|---|---:|---:|---:|---:|---:|
| Pairformer.__call__ | 1.8009 | 124.9 | 1262 | 224.93 | 0.117 |
| AtomDiffusion.sample | 1.33 | 130.5 | 1293 | 173.57 | 0.056 |
| ConfidenceModule.forward | 0.154 | 92.7 | 1306 | 14.27 | 0.005 |
| MSA.__call__ | 0.1413 | 107.9 | 1268 | 15.24 | 0.009 |
| InputEmbedder.forward | 0.0448 | 89.0 | 1278.0 | 3.99 | 0.002 |
| host/other | None | 130.7 | 1234.0 | None |  |

synced op total 2547.9 ms/fold (sync-inflated; the fold arm's wall is the real one)

| # | op site | n/fold | ms/call | ms/fold | sustained W | AICLK | mJ/call | J/fold | throttle ms/fold | owner |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | `triatt_sdpa_tail.sdpa_tail:617 generic_op` | 560 | 0.8642 | 483.98 | 122.8 | 1231 | 101.27 | 56.7 | 42.66 | kl-sdpa2 |
| 2 | `trimul_tail._t1_launches:2707 generic_op` | 560 | 0.8129 | 455.25 | 136.0 | 1256 | 111.05 | 62.2 | 31.7 | kl-t1 (T1) |
| 3 | `trimul_tail.fused_tail_ln:1591 generic_op` | 560 | 0.5877 | 329.11 | 106.5 | 1337 | 56.93 | 31.9 | 3.17 | CLOSED kl-t2 (T2 z-gate FAIL) |
| 4 | `triatt_ln._launch:478 generic_op` | 560 | 0.4997 | 279.85 | 135.0 | 1175.0 | 67.37 | 37.7 | 36.28 | UNOWNED (triatt_ln, KLTRIATTLN shipped) |
| 5 | `pair_trans_pb.pair_trans_pb:513 generic_op` | 280 | 0.8461 | 236.9 | 132.6 | 1143 | 118.21 | 33.1 | 36.32 | UNOWNED |
| 6 | `bmm_res._matmul:447 generic_op` | 560 | 0.3399 | 190.37 | 131.0 | 1062.0 | 40.25 | 22.5 | 40.61 | kl-bres |
| 7 | `permute_back_pk.permute_back_pk:101 generic_op` | 560 | 0.1088 | 60.9 | 115.3 | 1350 | 7.18 | 4.0 | 0.0 | kl-tail |
| 8 | `tenstorrent._transition_linear:16246 linear` | 793.5 | 0.0555 | 44.02 | 81.2 | 1350 | 1.3 | 1.0 | 0.0 | kl-tail |

Ranked by J/fold (the power-cap currency):

| op site | J/fold | ms/fold | sustained W | AICLK | owner |
|---|---:|---:|---:|---:|---|
| `trimul_tail._t1_launches:2707 generic_op` | 62.2 | 455.25 | 136.0 | 1256 | kl-t1 (T1) |
| `triatt_sdpa_tail.sdpa_tail:617 generic_op` | 56.7 | 483.98 | 122.8 | 1231 | kl-sdpa2 |
| `triatt_ln._launch:478 generic_op` | 37.7 | 279.85 | 135.0 | 1175.0 | UNOWNED (triatt_ln, KLTRIATTLN shipped) |
| `pair_trans_pb.pair_trans_pb:513 generic_op` | 33.1 | 236.9 | 132.6 | 1143 | UNOWNED |
| `trimul_tail.fused_tail_ln:1591 generic_op` | 31.9 | 329.11 | 106.5 | 1337 | CLOSED kl-t2 (T2 z-gate FAIL) |
| `bmm_res._matmul:447 generic_op` | 22.5 | 190.37 | 131.0 | 1062.0 | kl-bres |
| `permute_back_pk.permute_back_pk:101 generic_op` | 4.0 | 60.9 | 115.3 | 1350 | kl-tail |
| `sdpa_generic.sdpa:1442 generic_op` | 1.2 | 36.81 | 64.2 | 1350.0 | kl-tail |

## m77_c11.json chip 11 git  B=8
plain cold 271.937 s / warm 28.386 s per B=8 batch; idle 38.9 W at 1350.0 MHz
fold arm: **3.5974 s/fold**, 123.5 W mean (p90 183.0, 54 % of samples over 130.0 W), AICLK med 1275, 444.27 J/fold, T max 58.0 C

| stage | s/fold | W mean | AICLK med | J/fold | throttle tax s/fold |
|---|---:|---:|---:|---:|---:|
| Pairformer.__call__ | 1.8476 | 120.3 | 1225.0 | 222.26 | 0.171 |
| AtomDiffusion.sample | 1.3431 | 129.0 | 1281.0 | 173.26 | 0.069 |
| ConfidenceModule.forward | 0.1543 | 88.6 | 1312.0 | 13.67 | 0.004 |
| MSA.__call__ | 0.1442 | 135.2 | 1225 | 19.5 | 0.013 |
| InputEmbedder.forward | 0.0445 | 81.8 | 1309.0 | 3.64 | 0.001 |
| host/other | None | 126.6 | 1206.0 | None |  |

synced op total 2544.8 ms/fold (sync-inflated; the fold arm's wall is the real one)

| # | op site | n/fold | ms/call | ms/fold | sustained W | AICLK | mJ/call | J/fold | throttle ms/fold | owner |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | `triatt_sdpa_tail.sdpa_tail:617 generic_op` | 560 | 0.869 | 486.65 | 136.3 | 1206 | 114.17 | 63.9 | 51.91 | kl-sdpa2 |
| 2 | `trimul_tail._t1_launches:2707 generic_op` | 560 | 0.8077 | 452.31 | 122.6 | 1218.0 | 100.63 | 56.4 | 44.23 | kl-t1 (T1) |
| 3 | `trimul_tail.fused_tail_ln:1591 generic_op` | 560 | 0.5875 | 329.02 | 110.7 | 1337 | 59.17 | 33.1 | 3.17 | CLOSED kl-t2 (T2 z-gate FAIL) |
| 4 | `triatt_ln._launch:478 generic_op` | 560 | 0.4997 | 279.82 | 125.5 | 1181 | 62.69 | 35.1 | 35.03 | UNOWNED (triatt_ln, KLTRIATTLN shipped) |
| 5 | `pair_trans_pb.pair_trans_pb:513 generic_op` | 280 | 0.8453 | 236.69 | 132.4 | 1025 | 131.39 | 36.8 | 56.98 | UNOWNED |
| 6 | `bmm_res._matmul:447 generic_op` | 560 | 0.3402 | 190.5 | 136.7 | 987 | 45.14 | 25.3 | 51.22 | kl-bres |
| 7 | `permute_back_pk.permute_back_pk:101 generic_op` | 560 | 0.1085 | 60.78 | 117.0 | 1350.0 | 7.32 | 4.1 | 0.0 | kl-tail |
| 8 | `tenstorrent._transition_linear:16246 linear` | 793.5 | 0.0551 | 43.73 | 81.5 | 1350.0 | 1.31 | 1.0 | 0.0 | kl-tail |

Ranked by J/fold (the power-cap currency):

| op site | J/fold | ms/fold | sustained W | AICLK | owner |
|---|---:|---:|---:|---:|---|
| `triatt_sdpa_tail.sdpa_tail:617 generic_op` | 63.9 | 486.65 | 136.3 | 1206 | kl-sdpa2 |
| `trimul_tail._t1_launches:2707 generic_op` | 56.4 | 452.31 | 122.6 | 1218.0 | kl-t1 (T1) |
| `pair_trans_pb.pair_trans_pb:513 generic_op` | 36.8 | 236.69 | 132.4 | 1025 | UNOWNED |
| `triatt_ln._launch:478 generic_op` | 35.1 | 279.82 | 125.5 | 1181 | UNOWNED (triatt_ln, KLTRIATTLN shipped) |
| `trimul_tail.fused_tail_ln:1591 generic_op` | 33.1 | 329.02 | 110.7 | 1337 | CLOSED kl-t2 (T2 z-gate FAIL) |
| `bmm_res._matmul:447 generic_op` | 25.3 | 190.5 | 136.7 | 987 | kl-bres |
| `permute_back_pk.permute_back_pk:101 generic_op` | 4.1 | 60.78 | 117.0 | 1350.0 | kl-tail |
| `sdpa_generic.sdpa:1442 generic_op` | 1.3 | 36.7 | 65.4 | 1350.0 | kl-tail |
