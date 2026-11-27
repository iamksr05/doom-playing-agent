# Selected policy and measured results

The submission is a learned router with two custom PPO policies. The published entrypoint loads all three sets of weights from one Git LFS file. The [release record](FINAL_RESULTS.json) identifies the exact bytes, source experts and evaluation logs.

| CPU benchmark | Previous submission | Selected router |
|---|---:|---:|
| Starter map, 20 repeated episodes | 7/20 (35.0%) | 18/20 (90.0%) |
| Expanded validation, 24 layouts | 423/480 (88.1%) | 435/480 (90.6%) |
| Reserved procedural test, 32 layouts | 553/640 (86.4%) | 608/640 (95.0%) |
| Earlier mixed test, 10 layouts | 195/200 (97.5%) | 190/200 (95.0%) |

Each pair uses the same maps, environment seeds 0–19 and policy seeds 1000–1019. The starter and expanded validation suites were reused during development. The 32 reserved layouts were generated before these training runs. The router was frozen before its validation and reserved tests. Test scores came from the standard game loop with fixed weights.

| Reserved-layout task | Previous exits | Router exits |
|---|---:|---:|
| Combat | 136/160 | 145/160 |
| Navigation | 148/160 | 157/160 |
| Key progression | 145/160 | 153/160 |
| Ordinary doors | 124/160 | 153/160 |

On the starter map the router recorded 18 exits, two timeouts, zero deaths and five kills. On the earlier mixed suite, key-progression exits fell from 37/40 to 31/40. The different layout families produce different results. Hidden-map performance and the official weighted score are unknown.

[Current episode logs](../../training/results/side_room/router/) · [Original MLP and earlier experiments](MIXED_BASELINE_REPORT.md)
