"""Generate new split-disjoint layouts, refine PPO, and gate promotion."""
import hashlib
import json
from pathlib import Path

from doom_env import make_env
from doom_env.wad import Lump, write_wad
from training.procedural import generate as gen
from training.procedural.evaluate import evaluate
from training.eval_two_rooms import run_eval
from training.ppo import PPOConfig
from training.train_ppo import train

ROOT = gen.ROOT
OUT = ROOT/'training/results/varied_door'
BASE = ROOT/'submission/weights/ppo_pilot.pt'


def save(path, data):
    path.write_text(json.dumps(data, indent=2))


def main():
    OUT.mkdir(exist_ok=False)
    save(OUT/'protocol.json', dict(seed=49, decisions=65536, checkpoint_every=32768,
         rule='Select on existing validation only: >=423 exits, >7 starter exits, each task at least baseline minus 6. Rank total exits then starter exits. Fresh test: require higher total exits and no task drop exceeding 5 percentage points. Otherwise retain baseline.',
         baseline_sha256=hashlib.sha256(BASE.read_bytes()).hexdigest()))
    seen = set()
    for manifest in (ROOT/'training').rglob('manifest.json'):
        for row in json.loads(manifest.read_text()).get('maps', []):
            if 'grid' in row:
                seen.add(gen.d4_canonical(row['grid']))
    folder = OUT/'maps'
    folder.mkdir()
    maps = []
    for split, count, base_seed in [('train', 24, 1200000), ('test', 8, 1600000)]:
        for index, task in enumerate(gen.TASK_WEIGHTS):
            accepted = 0
            for attempt in range(10000):
                seed = base_seed + index*20000 + attempt
                candidate = gen._generate_candidate(task, accepted % 2, seed)
                if candidate is None:
                    continue
                grid, angle, things, meta = candidate
                signature = gen.d4_canonical(grid)
                if signature in seen:
                    continue
                seen.add(signature)
                name = f'{split}_{task}_{accepted}'
                path = folder/(name+'.wad')
                text = gen.procedural_grid_to_udmf(grid, player_angle=angle, extra_things=things)
                write_wad(path, [Lump('MAP01', b''), Lump('TEXTMAP',text.encode()), Lump('ENDMAP',b'')])
                env = make_env(path, episode_ticks=2100, render_buffers=False)
                try:
                    obs, _ = env.reset(seed=0)
                    assert env.observation_space.contains(obs)
                finally:
                    env.close()
                row = dict(name=name, task=task, split=split, grid=grid, seed=seed,
                           map_name='MAP01', wad_path=str(path.relative_to(ROOT)), params=meta,
                           sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                           sampling_weight=gen.TASK_WEIGHTS[task]/count)
                for field in ['key_color', 'enemies', 'has_door']:
                    if field in meta:
                        row[field] = meta[field]
                maps.append(row)
                accepted += 1
                if accepted == count:
                    break
            assert accepted == count
    # Equal mass for new layouts and old task practice; preserve task balance.
    for row in json.loads((ROOT/'training/expanded/manifest.json').read_text())['maps']:
        if row['split']=='train':
            row['sampling_weight']=gen.TASK_WEIGHTS[row['task']]/50
            maps.append(row)
    manifest = OUT/'manifest.json'
    save(manifest, dict(maps=maps))
    cfg = PPOConfig(total_decisions=65536, seed=49, lr=3e-5, door_alignment_reward=.2,
                    unlocked_door_reward=.3, key_reward=.25, door_passable_reward=.5,
                    kill_reward=.3, damage_penalty=.002, exploration_reward=.01)
    train(cfg, manifest, OUT/'train', None, checkpoint_every=32768, init_weights=BASE)
    baseline = json.loads((ROOT/'docs/project/benchmark/expanded.json').read_text())
    rows = []
    for step in [32768, 65536]:
        weights = OUT/f'train/checkpoints/ckpt_{step}.pt'
        official = run_eval(weights, OUT/f'official_{step}')
        result = evaluate(weights, ROOT/'training/expanded/manifest.json')
        save(OUT/f'validation_{step}.json', result)
        exits = sum(t['exit'] for t in result['tasks'].values())
        eligible = official['exits']>7 and exits>=423 and all(
            t['exit']>=baseline['tasks'][name]['exit']-6 for name,t in result['tasks'].items())
        row = dict(weights=str(weights.relative_to(ROOT)), exits=exits,
                   official=official['exits'], eligible=eligible)
        rows.append(row)
        print(row, flush=True)
    eligible = [r for r in rows if r['eligible']]
    winner = max(eligible, key=lambda r:(r['exits'], r['official'])) if eligible else None
    save(OUT/'selection.json', dict(winner=winner, candidates=rows))
    if winner:
        results = {}
        for name, weights in [('baseline', BASE), ('candidate', ROOT/winner['weights'])]:
            result = evaluate(weights, manifest, split='test', episodes=20)
            save(OUT/f'fresh_{name}.json', result)
            results[name] = result
        a, b = results['baseline']['tasks'], results['candidate']['tasks']
        promote = sum(t['exit'] for t in b.values())>sum(t['exit'] for t in a.values()) and all(
            b[k]['exit_rate']>=a[k]['exit_rate']-.05 for k in a)
        save(OUT/'decision.json', dict(promote=promote, winner=winner))
    else:
        save(OUT/'decision.json', dict(promote=False, winner=None))
    print('COMPLETE', flush=True)


if __name__=='__main__':
    main()
