"""Fine-tune the 13/20 door policy on keys in rooms off the route to the exit."""
import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import torch
from doom_env import make_env
from doom_env.wad import Lump, write_wad
from submission.model import INPUT_DIM, INPUT_DIM_V2
from training.eval_two_rooms import run_eval
from training.ppo import PPOConfig
from training.procedural import generate as gen
from training.procedural.evaluate import evaluate
from training.train_ppo import train

ROOT = gen.ROOT
PARENT = ROOT / 'training/results/varied_door/train/checkpoints/ckpt_65536.pt'
# Immutable baseline, so a later promotion cannot change the comparison.
BASE = ROOT / 'training/results/mixed_1m_s43/checkpoints/ckpt_921600.pt'
VALIDATION = ROOT / 'training/expanded/manifest.json'
STEPS = (16384, 32768, 65536)


def save(path, data):
    path.write_text(json.dumps(data, indent=2) + '\n')


def shape(grid):
    cells = [(r,c) for r,row in enumerate(grid) for c,ch in enumerate(row) if ch != '#']
    rr, cc = zip(*cells)
    return gen.d4_canonical([row[min(cc):max(cc)+1] for row in grid[min(rr):max(rr)+1]])


def side_room(grid):
    """Require a key in a room whose connecting passage is off the player's exit route."""
    points = {ch:(r,c) for r,row in enumerate(grid) for c,ch in enumerate(row) if ch not in '#.'}
    key = next(ch for ch in points if ch in 'rby')
    start, goal, target = points['P'], points['E'], points[key]
    kr, kc = target
    # The key is in a room at least two cells wide, beyond a separate passage.
    if not any(all(grid[r][c] != '#' for r in (r0,r0+1) for c in (c0,c0+1))
               for r0 in (kr-1,kr) for c0 in (kc-1,kc)):
        return False
    locked = gen.bfs_distances(grid, start, {'#',key.upper()})
    if locked.get(target, 0) < 4 or goal in locked:
        return False
    for (r,c), distance in locked.items():
        if grid[r][c] != '.' or distance < 1 or not gen._door_properly_framed(grid,r,c):
            continue
        blocked = grid.copy()
        blocked[r] = grid[r][:c] + '#' + grid[r][c+1:]
        reachable = gen.bfs_distances(blocked,start)
        if goal in reachable and target not in reachable:
            return True
    return False


def create_manifest(out):
    prior = [ROOT/f'training/{name}/manifest.json' for name in
             ['expanded','mixed','mixed_v2','progression','curriculum','procedural','results/varied_door']]
    seen = {shape(m['grid']) for path in prior for m in json.loads(path.read_text())['maps'] if 'grid' in m}
    maps = []
    folder = out/'maps'
    folder.mkdir()
    for split, task, count, seed_base, targeted in [
        ('train','progression',48,2100000,True), ('train','unlocked_door',24,2200000,False),
        ('test','progression',4,2300000,True), ('test','progression',4,2400000,False),
        ('test','navigation',8,2500000,False), ('test','unlocked_door',8,2600000,False),
        ('test','combat',8,2700000,False)]:
        accepted = 0
        for seed in range(seed_base,seed_base+100000):
            candidate = gen._generate_candidate(task,1 if targeted else accepted%2,seed)
            if candidate is None:
                continue
            grid, angle, things, meta = candidate
            signature = shape(grid)
            if signature in seen or (targeted and not side_room(grid)):
                continue
            seen.add(signature)
            name = f'side_{split}_{task}_{seed}'
            path = folder/(name+'.wad')
            udmf = gen.procedural_grid_to_udmf(grid, player_angle=angle, extra_things=things)
            write_wad(path,[Lump('MAP01',b''),Lump('TEXTMAP',udmf.encode()),Lump('ENDMAP',b'')])
            env = make_env(path,'MAP01',episode_ticks=2100,render_buffers=False)
            try:
                obs,_ = env.reset(seed=0)
                assert env.observation_space.contains(obs)
            finally:
                env.close()
            row = dict(name=name, task=task, split=split, grid=grid, seed=seed, params=meta,
                       map_name='MAP01', wad_path=str(path.relative_to(ROOT)), side_room=targeted,
                       sha256=hashlib.sha256(path.read_bytes()).hexdigest(), player_angle=angle)
            row.update({k:meta[k] for k in ('key_color','has_door','enemies') if k in meta})
            if split=='train':
                row['sampling_weight']=(.3 if targeted else .12)/count
            maps.append(row)
            accepted += 1
            if accepted==count:
                break
        if accepted!=count:
            raise RuntimeError(f'Insufficient novel layouts for {task} in {split}: {accepted}')
    replay = [r for r in json.loads(prior[-1].read_text())['maps'] if r['split']=='train']
    counts = Counter(r['task'] for r in replay)
    shares = dict(progression=.15,unlocked_door=.11,navigation=.13,combat=.19)
    maps.extend(dict(r,sampling_weight=shares[r['task']]/counts[r['task']]) for r in replay)
    manifest = out/'manifest.json'
    save(manifest, dict(maps=maps))
    return manifest


def expand_inputs(path):
    ckpt = torch.load(PARENT,map_location='cpu',weights_only=True)
    layer = ckpt['model_state_dict']['backbone.0.weight']
    assert layer.shape[1] == INPUT_DIM
    ckpt['model_state_dict']['backbone.0.weight'] = torch.nn.functional.pad(layer,(0,INPUT_DIM_V2-INPUT_DIM))
    ckpt.update(input_dim=INPUT_DIM_V2,obs_version='v2')
    torch.save(ckpt,path)


def totals(result):
    return {k:v['exit'] for k,v in result['tasks'].items()}


def main(out):
    out.mkdir(parents=True,exist_ok=False)
    configs = [PPOConfig(total_decisions=65536,seed=53,lr=lr,obs_version=version,
                         key_reward=.55,door_passable_reward=.5,unlocked_door_reward=.35,
                         door_alignment_reward=.2,kill_reward=.3,damage_penalty=.002,exploration_reward=.01)
               for version,lr in [('v1',2e-5),('v2',4e-5)]]
    save(out/'protocol.json',dict(parent=str(PARENT.relative_to(ROOT)),
         parent_sha256=hashlib.sha256(PARENT.read_bytes()).hexdigest(),configs=[asdict(c) for c in configs],
         checkpoints=STEPS,rule='Require >=433/480 and >=16/20, with no task losing >6 exits vs submission. Rank total, then starter. Frozen winner must beat submission across fresh test and lose <=8/160 on each task.'))
    manifest = create_manifest(out)
    print('maps ready',flush=True)
    baseline = totals(json.loads((ROOT/'docs/project/benchmark/expanded.json').read_text()))
    rows = []
    for cfg in configs:
        folder = out/cfg.obs_version
        initial = PARENT
        if cfg.obs_version=='v2':
            initial = out/'widened_parent.pt'
            expand_inputs(initial)
        train(cfg,manifest,folder,None,checkpoint_every=16384,init_weights=initial)
        for step in STEPS:
            weight = folder/f'checkpoints/ckpt_{step}.pt'
            starter = run_eval(weight,folder/f'starter_{step}')
            validation = evaluate(weight,VALIDATION)
            assert starter['checkpoint_sha256']==validation['sha256'] and len(validation['episodes'])==480
            save(folder/f'validation_{step}.json',validation)
            tasks = totals(validation)
            total = sum(tasks.values())
            row = dict(weights=str(weight.relative_to(ROOT)),sha256=validation['sha256'],
                       starter=starter['exits'], validation=total,tasks=tasks,
                       eligible=starter['exits']>=16 and total>=433 and all(tasks[k]>=baseline[k]-6 for k in tasks))
            print(row,flush=True)
            rows.append(row)
            save(out/'comparison.json',rows)
    winner = max((r for r in rows if r['eligible']),key=lambda r:(r['validation'],r['starter']),default=None)
    save(out/'selection.json',dict(winner=winner))
    promote = False
    if winner:
        fresh = {}
        for name,path in [('baseline',BASE),('candidate',ROOT/winner['weights'])]:
            result = evaluate(path,manifest,split='test',episodes=20)
            save(out/f'fresh_{name}.json',result)
            fresh[name] = totals(result)
        a,b = fresh['baseline'],fresh['candidate']
        promote = sum(b.values())>sum(a.values()) and all(b[k]>=a[k]-8 for k in b)
    save(out/'decision.json',dict(promote=promote,winner=winner))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=ROOT/'training/results/side_room')
    main(parser.parse_args().out.resolve())
