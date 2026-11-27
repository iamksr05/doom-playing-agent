"""Bounded PPO refinement with validation gating before fresh-layout evaluation."""
import hashlib
import json
from pathlib import Path

from training.ppo import PPOConfig
from training.train_ppo import train
from training.procedural.evaluate import evaluate
from training.eval_two_rooms import run_eval

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'training/results/last_hour'
BASE = ROOT / 'submission/weights/ppo_pilot.pt'


def main():
    OUT.mkdir(exist_ok=False)
    protocol = dict(seeds=[46, 47, 48], decisions_each=65536, checkpoints=[32768, 65536],
                    rule='Require >7 starter exits, >=423 expanded exits, no task losing >6 exits. Rank expanded exits then starter exits. Freeze before fresh test.',
                    baseline_sha256=hashlib.sha256(BASE.read_bytes()).hexdigest())
    (OUT/'protocol.json').write_text(json.dumps(protocol, indent=2))
    baseline = json.loads((ROOT/'docs/project/benchmark/expanded.json').read_text())
    rows = []
    for seed in protocol['seeds']:
        run = OUT/f's{seed}'
        cfg = PPOConfig(total_decisions=65536, seed=seed, lr=3e-5,
                        door_alignment_reward=.2, unlocked_door_reward=.45,
                        key_reward=.25, door_passable_reward=.5, kill_reward=.3,
                        damage_penalty=.002, exploration_reward=.01)
        train(cfg, ROOT/'training/results/door_pilot/manifest.json', run, None,
              checkpoint_every=32768, init_weights=BASE)
        for step in protocol['checkpoints']:
            weights = run/f'checkpoints/ckpt_{step}.pt'
            official = run_eval(weights, run/f'official_{step}')
            result = evaluate(weights, ROOT/'training/expanded/manifest.json')
            (run/f'validation_{step}.json').write_text(json.dumps(result, indent=2))
            exits = sum(t['exit'] for t in result['tasks'].values())
            eligible = official['exits']>7 and exits>=423 and all(
                t['exit']>=baseline['tasks'][name]['exit']-6 for name,t in result['tasks'].items())
            row = dict(weights=str(weights.relative_to(ROOT)), exits=exits,
                       official=official['exits'], eligible=eligible)
            rows.append(row)
            print(row, flush=True)
    eligible = [r for r in rows if r['eligible']]
    winner = max(eligible, key=lambda r:(r['exits'],r['official'])) if eligible else None
    (OUT/'selection.json').write_text(json.dumps(dict(winner=winner, candidates=rows), indent=2))
    print('SELECTION COMPLETE', winner, flush=True)


if __name__ == '__main__':
    main()
