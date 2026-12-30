#!/usr/bin/env python3
"""Run one transparent nominal contact trajectory without an RL policy."""
import csv, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from slabstone.environment import SlabstoneInstallationEnv, ACTION_NAMES
from slabstone.config import SimulationConfig

env=SlabstoneInstallationEnv(SimulationConfig())
state=env.reset()
out=ROOT/'results'/'physics_demo.csv'
out.parent.mkdir(parents=True,exist_ok=True)
with out.open('w',newline='') as f:
    fields=['step','action','reward','status','left_fz_n','right_fz_n','left_tx_nm','right_tx_nm','left_ty_nm','right_ty_nm','translation_z_m']
    w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
    for step in range(1,31):
        action=1 # +Z: move the slab toward the wall
        state,reward,done,info=env.step(action)
        w.writerow({'step':step,'action':ACTION_NAMES[action],'reward':reward,'status':info['status'],
                    'left_fz_n':state[2],'right_fz_n':state[8],
                    'left_tx_nm':state[3],'right_tx_nm':state[9],
                    'left_ty_nm':state[4],'right_ty_nm':state[10],
                    'translation_z_m':info['translation_z_m']})
        print(f"step {step:02d}: FzL={state[2]:7.2f} N FzR={state[8]:7.2f} N status={info['status']}")
        if done: break
print(f'Wrote {out}')
