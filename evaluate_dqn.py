#!/usr/bin/env python3
"""Evaluate a trained DQN on nominal and randomized contact conditions."""
import argparse, csv, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from slabstone.environment import SlabstoneInstallationEnv
from slabstone.config import SimulationConfig, DQNConfig
from slabstone.rl.agent import DQNAgent


def run_trials(agent, episodes, randomized, seed):
    env = SlabstoneInstallationEnv(SimulationConfig(seed=seed), seed=seed, randomize_springs=randomized)
    rows=[]
    for ep in range(episodes):
        state=env.reset(seed=seed+ep)
        total=0.0; success=False; steps=0
        for steps in range(1, env.config.max_adjustment_steps+1):
            action=agent.act(state, explore=False)
            state,reward,done,info=env.step(action)
            total += reward
            if done:
                success = info['status']=='success'
                break
        rows.append({'success':int(success),'steps':steps,'return':total})
    env.close()
    return rows

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--model', type=Path, default=ROOT/'models'/'dqn_slabstone.pt')
    p.add_argument('--episodes', type=int, default=100)
    p.add_argument('--output', type=Path, default=ROOT/'results'/'evaluation.csv')
    p.add_argument('--device', default=None)
    args=p.parse_args()
    if not args.model.exists():
        raise SystemExit(f'Model not found: {args.model}. Train a model first.')
    agent=DQNAgent(config=DQNConfig(), seed=7, device=args.device)
    agent.load(args.model)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    all_rows=[]
    for case,randomized in [('nominal',False),('randomized_spring_distribution',True)]:
        for row in run_trials(agent,args.episodes,randomized,1000):
            all_rows.append({'case':case,**row})
    with args.output.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['case','success','steps','return']);w.writeheader();w.writerows(all_rows)
    for case in sorted({r['case'] for r in all_rows}):
        rows=[r for r in all_rows if r['case']==case]
        print(f"{case}: success_rate={sum(r['success'] for r in rows)/len(rows):.3f}, "
              f"average_steps={sum(r['steps'] for r in rows)/len(rows):.2f}")
    print(f'Saved evaluation: {args.output}')

if __name__=='__main__': main()
