"""Fine-tune the procedural v2 checkpoint, checking both requested benchmarks."""
from pathlib import Path
import json
from training.train_ppo import train
from training.ppo import PPOConfig
from training.eval_two_rooms import run_eval
from training.procedural.evaluate import evaluate

def main():
    root = Path('training/results/dual_target')
    parent = Path('training/results/proc_1m_s42/checkpoints/ckpt_614400.pt')
    manifest = Path('training/results/varied_door/manifest.json')
    rows = []
    for seed in (50, 51):
        folder = root / f's{seed}'
        cfg = PPOConfig(total_decisions=65536, seed=seed, obs_version='v2', lr=3e-5,
                        key_reward=.25, door_passable_reward=.5, unlocked_door_reward=.3,
                        kill_reward=.3, damage_penalty=.002, exploration_reward=.01)
        train(cfg, manifest, folder, None, checkpoint_every=16384, init_weights=parent)
        for step in (16384,32768,49152,65536):
            weights = folder/f'checkpoints/ckpt_{step}.pt'
            official = run_eval(weights, folder/f'official_{step}')['exits']
            result = evaluate(weights, Path('training/expanded/manifest.json'))
            (folder/f'validation_{step}.json').write_text(json.dumps(result))
            exits = sum(t['exit'] for t in result['tasks'].values())
            rows.append(dict(weights=str(weights),starter=official,expanded=exits,
                             meets_targets=official>=16 and exits>=433))
            (root/'results.json').write_text(json.dumps(rows,indent=2))
            print(rows[-1],flush=True)
if __name__=='__main__':
    main()
