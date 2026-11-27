"""Trace sensor observations and USE before the first door opening on two_rooms."""
import argparse
import csv
from pathlib import Path

import numpy as np

from doom_env import make_env
from doom_env.spaces import BUTTONS, RAY_RANGE, RAY_HIT_TYPES
from submission.agent import DoomAgent
from training.eval_two_rooms import ENV_SEEDS, POLICY_SEEDS, WAD_PATH, EPISODE_TICKS


def trace(weights, out):
    env = make_env(WAD_PATH, "MAP01", episode_ticks=EPISODE_TICKS)
    try:
        agent = DoomAgent(env.observation_space, env.action_space, 'cpu', weights_path=weights)
        with out.open('x', newline='') as stream:
            writer = None
            for seed, policy_seed in zip(ENV_SEEDS, POLICY_SEEDS):
                agent.seed = policy_seed
                agent.reset()
                obs, _ = env.reset(seed=seed)
                counts = dict(seen=0, near=0, facing_near=0, facing_near_use=0)
                opened = 0
                for step in range(1, EPISODE_TICKS // 4 + 1):
                    action = agent.act(obs)
                    if not opened:
                        door = obs['rays']['hit_type'] == RAY_HIT_TYPES.index('door')
                        near = door & (obs['rays']['distance'] * RAY_RANGE <= 64)
                        facing = near[[63, 0, 1]].any()
                        counts['seen'] += int(door.any())
                        counts['near'] += int(near.any())
                        counts['facing_near'] += int(facing)
                        counts['facing_near_use'] += int(facing and action[BUTTONS.index('USE')])
                    obs, _, term, trunc, info = env.step(action)
                    st = env.privileged_state()
                    clearance = st['sector_ceiling'] - st['sector_floor']
                    if not opened and np.any((st['door_lock'] >= 0) & (clearance > 0)):
                        opened = step
                    if term or trunc:
                        break
                row = dict(env_seed=seed, policy_seed=policy_seed, decisions=step,
                           exit=int(info.get('exit_reached', False)), opened_at=opened, **counts)
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=row.keys())
                    writer.writeheader()
                writer.writerow(row)
    finally:
        env.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('weights', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    trace(args.weights, args.out)
