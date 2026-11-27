# Benchmark evidence for the selected router

The release achieved 435/480 expanded validation exits, 18/20 starter exits and 608/640 reserved test exits. [Release record](../FINAL_RESULTS.json) · [Measured gains and regressions](../RESULTS.md).

- [Training and selection settings](../../../training/results/side_room/protocol.json), [layout manifest](../../../training/results/side_room/manifest.json) and [comparison of six PPO checkpoints](../../../training/results/side_room/comparison.json).
- [Router protocol and expert hashes](../../../training/results/side_room/router/protocol.json), [368 labelled rollouts](../../../training/results/side_room/router/episodes.csv) and [router fit](../../../training/results/side_room/router/fit.json).
- [Starter episodes](../../../training/results/side_room/router/starter/episodes.csv), [expanded validation](../../../training/results/side_room/router/validation.json), [reserved baseline](../../../training/results/side_room/router/fresh_baseline.json), [reserved router](../../../training/results/side_room/router/fresh_candidate.json) and [promotion decision](../../../training/results/side_room/router/decision.json).

Reproduce the selected policy's benchmarks from the repository root, using fresh output paths:

```sh
python validate.py --device cpu
python -m training.eval_two_rooms --weights submission/weights/ppo_pilot.pt --out-dir /tmp/router-starter
python -m training.procedural.evaluate --weights submission/weights/ppo_pilot.pt --manifest training/expanded/manifest.json --split val --episodes 20 --out /tmp/router-validation.json
python -m training.procedural.evaluate --weights submission/weights/ppo_pilot.pt --manifest training/results/side_room/manifest.json --split test --episodes 20 --out /tmp/router-reserved.json
```

## Historical mixed-MLP benchmark

The previous MLP has 77,450 trainable parameters. Custom PPO trained for 1,024,000 decisions with seed 43. Validation selected the checkpoint at 921,600 decisions. The [training configuration](../../../training/results/mixed_1m_s43/summary.json) records the architecture, library versions, map hashes, reward coefficients and optimizer settings. The [episode log](../../../training/results/mixed_1m_s43/episodes.csv) records layouts, seeds, rewards and outcomes. The [update log](../../../training/results/mixed_1m_s43/updates.csv) records PPO losses, entropy, KL and throughput. [Checkpoint selection](../MIXED_BASELINE_RESULTS.json) identifies those historical weights by SHA-256.

Both local benchmarks used CPU inference, four game ticks per action, a 2,100-tick limit per episode, environment seeds 0–19 and corresponding policy seeds 1000–1019. Success means the engine reported an exit. Each layout received 20 episodes. That MLP achieved 7/20 exits on one starter layout, and 423/480 across 24 generated validation layouts. This validation set was reused during development. The organizers evaluate unseen maps with a separate weighted score covering exit, progression, exploration and combat. See the [official scoring description](../../EVALUATION.md).

- [Starter episode results](../../../training/results/final_two_rooms/episodes.csv) include kills, damage, timeouts and door events.
- [Generated validation episodes](expanded.json) include checkpoint and manifest hashes, seeds, exits, deaths, door and key events, kills, decisions and unique cells visited.
- [Generated layout manifest](../../../training/expanded/manifest.json) identifies splits and WAD hashes.
- [Selected agent trace](selected.csv) and [comparison trace](comparison.csv) record observations and actions before the first opening on identical starter episodes. The comparison weights are the procedural checkpoint at 614,400 decisions. In the 11 selected-agent episodes where the door never opened, a ray detected the door in all 11. Only one had a door within 64 map units on any of the three forward rays. These thresholds describe observed alignment, not the engine's exact activation condition.

To reproduce the historical baseline, use its original weights and fresh output paths:

```sh
python validate.py --device cpu
python -m training.eval_two_rooms --weights training/results/mixed_1m_s43/checkpoints/ckpt_921600.pt --out-dir /tmp/doom-starter-review
python -m training.procedural.evaluate --weights training/results/mixed_1m_s43/checkpoints/ckpt_921600.pt --manifest training/expanded/manifest.json --split val --episodes 20 --out /tmp/doom-expanded-review.json
python -m training.trace_doors training/results/mixed_1m_s43/checkpoints/ckpt_921600.pt /tmp/doom-selected-trace.csv
```

The trace columns count decisions: seen = any ray hit an ordinary door; near = any such hit within 64 units; facing_near = a near hit on ray 63, 0 or 1; facing_near_use = USE pressed during one of those decisions. opened_at is the first step with positive door clearance, or zero if never observed. Privileged engine state is read by the evaluator to measure outcomes. The submitted policy acts on official observations only.

A subsequent 32,768-decision PPO experiment rewarded facing a nearby unlocked door once per episode. It reached 9/20 starter exits and 420/480 expanded exits. The predeclared requirement was at least 423/480, so the original weights remain selected. [Protocol and raw evaluations](../../../training/results/alignment_pilot), [training manifest](../../../training/results/door_pilot/manifest.json).

The final bounded refinement trained three seeds for 65,536 decisions each and evaluated six checkpoints on 500 episodes each. A single halfway parameter blend was also evaluated on 500 episodes. No candidate met the predeclared promotion rule. Seed 48's final checkpoint improved aggregate exits to 432/480 and starter exits to 11/20, but progression fell from 108/120 to 101/120, exceeding the allowed loss of six exits. The selected submission therefore retains the original weights. See [protocol, training logs and every candidate evaluation](../../../training/results/last_hour). No fresh test was run because no candidate qualified.

The varied-door follow-up generated 96 new training layouts and 32 reserved test layouts with geometry exclusion against earlier manifests. It mixed the 96 layouts with 200 earlier training layouts and trained 65,536 decisions across 473 completed episodes. At 65,536 decisions, starter exits improved to 13/20 and expanded validation exits to 429/480. Progression fell from 108/120 to 101/120, so the candidate failed the predeclared per-task safeguard. The baseline remains selected and the fresh test layouts were not used for policy evaluation. [Full settings, maps and logs](../../../training/results/varied_door).

A single halfway blend of the selected model and varied-door checkpoint reached 430/480 existing validation exits and 9/20 starter exits. Validation progression was 101/120 versus baseline 108/120, failing the original task safeguard. An explicitly exploratory fresh comparison then froze that blend and evaluated both policies on the 32 reserved layouts, 20 seeds each. Baseline achieved 592/640 and the blend 615/640. Fresh per-task exits were combat 152 vs 156, navigation 160 vs 160, progression 160 vs 160, unlocked doors 120 vs 139. This supports better performance on this fresh suite while the earlier progression regression remains. The original submission is retained under the agreed gate. [Raw settings and all episodes](../../../training/results/varied_blend).
