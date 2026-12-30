#!/usr/bin/env python3
"""Plot training reward/loss and the baseline contact-force trace."""
import argparse, csv
from pathlib import Path
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]

def read_csv(path):
    with Path(path).open(newline='') as f: return list(csv.DictReader(f))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--training-log',type=Path,default=ROOT/'results'/'training_log.csv')
    p.add_argument('--physics-log',type=Path,default=ROOT/'results'/'physics_demo.csv')
    p.add_argument('--out',type=Path,default=ROOT/'results'/'graphs')
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    if a.training_log.exists():
        rows=read_csv(a.training_log)
        eps=[int(r['episode']) for r in rows]
        rewards=[float(r['return']) for r in rows]
        losses=[float(r['mean_loss']) for r in rows]
        successes=[float(r['success']) for r in rows]
        fig,ax=plt.subplots();ax.plot(eps,rewards);ax.set(xlabel='Episode',ylabel='Episode return',title='DQN training return');ax.grid(True);fig.savefig(a.out/'training_return.png',dpi=160,bbox_inches='tight');plt.close(fig)
        fig,ax=plt.subplots();ax.plot(eps,losses);ax.set(xlabel='Episode',ylabel='Mean loss',title='DQN training loss');ax.grid(True);fig.savefig(a.out/'training_loss.png',dpi=160,bbox_inches='tight');plt.close(fig)
        window=min(100,len(successes));roll=[]
        for i in range(len(successes)):
            roll.append(sum(successes[max(0,i-window+1):i+1])/len(successes[max(0,i-window+1):i+1]))
        fig,ax=plt.subplots();ax.plot(eps,roll);ax.set(xlabel='Episode',ylabel=f'Success rate (rolling {window})',title='DQN rolling success rate',ylim=(-0.05,1.05));ax.grid(True);fig.savefig(a.out/'rolling_success.png',dpi=160,bbox_inches='tight');plt.close(fig)
    if a.physics_log.exists():
        rows=read_csv(a.physics_log)
        steps=[int(r['step']) for r in rows]
        left=[float(r['left_fz_n']) for r in rows]
        right=[float(r['right_fz_n']) for r in rows]
        fig,ax=plt.subplots();ax.plot(steps,left,label='Left sensor Fz');ax.plot(steps,right,label='Right sensor Fz');ax.axhline(-30,linestyle='--',label='Target −30 N');ax.set(xlabel='Adjustment step',ylabel='Fz (N)',title='Baseline spring-contact force response');ax.legend();ax.grid(True);fig.savefig(a.out/'physics_force_response.png',dpi=160,bbox_inches='tight');plt.close(fig)
    print('Plots saved to',a.out)

if __name__=='__main__':main()
