"""Train a two-expert router from labelled trajectories on side-room practice maps."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from doom_env import make_env
from submission.agent import DoomAgent
from submission.model import ContextActorCritic, INPUT_DIM_V2, encode_observation_v2
from training.side_room_campaign import BASE, ROOT, VALIDATION, save, totals
from training.eval_two_rooms import run_eval
from training.procedural.evaluate import evaluate

RUN = ROOT/'training/results/side_room'


def main(run, out):
    sources = [run/'v1/checkpoints/ckpt_65536.pt',
               ROOT/'training/results/dual_target/broad/checkpoints/ckpt_16384.pt']
    out.mkdir(parents=True, exist_ok=False)
    manifest = run/'manifest.json'
    train_maps = [r for r in json.loads(manifest.read_text())['maps'] if r['split']=='train']
    save(out/'protocol.json',dict(seed=5401, sources=[str(p.relative_to(ROOT)) for p in sources],
         source_hashes=[hashlib.sha256(p.read_bytes()).hexdigest() for p in sources],
         training='One rollout per practice map, independent random collector expert; up to 24 equally spaced sensor histories per rollout. Balanced logistic regression predicts progression task.',
         gate='Frozen before evaluation. Require >=433/480 validation, >=16/20 starter, no validation task loss >6 vs submission. Then fresh total must improve with no fresh task loss >8/160.'))
    rng = np.random.default_rng(5401)
    torch.manual_seed(5401)
    torch.set_num_threads(1)
    checkpoints = [torch.load(p,weights_only=True,map_location='cpu') for p in sources]
    versions = [c['obs_version'] for c in checkpoints]
    template = checkpoints[0]
    model = ContextActorCritic(template['hidden_dim'], template['num_actions'], versions)
    for net, ckpt in zip(model.experts,checkpoints):
        net.load_state_dict(ckpt['model_state_dict'])
    features,labels,records = [],[],[]
    agents = None
    for index,row in enumerate(train_maps):
        path = ROOT/row['wad_path']
        assert hashlib.sha256(path.read_bytes()).hexdigest()==row['sha256']
        env = make_env(path,row['map_name'],episode_ticks=2100,render_buffers=False)
        try:
            if agents is None:
                agents = [DoomAgent(env.observation_space,env.action_space,'cpu',weights_path=p) for p in sources]
            collector = int(rng.integers(len(agents)))
            agent = agents[collector]
            seed = 540100 + index
            agent.seed = seed + 1000
            agent.reset()
            obs,_ = env.reset(seed=seed)
            state = model.initial_state(1,'cpu')
            episode = []
            while True:
                x = torch.from_numpy(encode_observation_v2(obs))[None]
                state = torch.maximum(state,model.evidence(x))
                episode.append(state[0])
                obs,_,term,trunc,info = env.step(agent.act(obs))
                if term or trunc:
                    break
            sample = np.linspace(0,len(episode)-1,min(24,len(episode)),dtype=int)
            features.extend(episode[i] for i in sample)
            labels.extend([int(row['task']=='progression')]*len(sample))
            records.append(dict(layout=row['name'],task=row['task'],env_seed=seed,policy_seed=agent.seed,
                                collector=collector,decisions=len(episode),exit=bool(info['exit_reached'])))
        finally:
            env.close()
    with (out/'episodes.csv').open('w',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    x,y = torch.stack(features),torch.tensor(labels)
    # Equal total weight per class. Positive L2 regularization bounds confidence on rare states.
    optimizer = torch.optim.LBFGS(model.router.parameters(),max_iter=100,line_search_fn='strong_wolfe')
    weights = len(y)/(2*y.bincount().float())
    def closure():
        optimizer.zero_grad()
        loss = torch.nn.functional.cross_entropy(model.router(x),y,weight=weights)
        loss = loss + .0002*model.router.weight.square().sum()
        loss.backward()
        return loss
    optimizer.step(closure)
    save(out/'fit.json',dict(examples=len(y),episodes=len(records),class_counts=y.bincount().tolist(),
                            training_accuracy=float((model.router(x).argmax(1)==y).float().mean())))
    payload = {k:template[k] for k in ('contract_version','num_actions','hidden_dim','vitals_scale')}
    payload.update(arch='context_moe',expert_versions=versions,obs_version='v2',input_dim=INPUT_DIM_V2,
                   model_state_dict=model.state_dict())
    weights_path = out/'candidate.pt'
    torch.save(payload,weights_path)
    starter = run_eval(weights_path,out/'starter')
    result = evaluate(weights_path,VALIDATION)
    save(out/'validation.json',result)
    b = totals(json.loads((ROOT/'docs/project/benchmark/expanded.json').read_text()))
    t = totals(result)
    eligible = starter['exits']>=16 and sum(t.values())>=433 and all(t[k]>=b[k]-6 for k in b)
    decision = dict(sha256=result['sha256'],starter=starter['exits'],validation=sum(t.values()),tasks=t,
                    eligible=eligible,promote=False)
    print(decision,flush=True)
    if eligible:
        counts = {}
        for name, path in [('baseline',BASE),('candidate',weights_path)]:
            fresh = evaluate(path,manifest,split='test',episodes=20)
            save(out/f'fresh_{name}.json',fresh)
            counts[name] = totals(fresh)
        a,c = counts['baseline'],counts['candidate']
        decision.update(fresh=counts,promote=sum(c.values())>sum(a.values()) and all(c[k]>=a[k]-8 for k in a))
    save(out/'decision.json',decision)
    print(decision,flush=True)

if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=RUN)
    parser.add_argument('--out', type=Path, default=RUN/'router')
    args = parser.parse_args()
    main(args.run.resolve(), args.out.resolve())
