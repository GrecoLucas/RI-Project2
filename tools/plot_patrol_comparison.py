"""Plot comparison scores and a real Webots patrol trace."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'docs/stages/results/patrol-comparison'

def main():
    summary=json.loads((OUT/'summary.json').read_text())
    fig,ax=plt.subplots(figsize=(6,4))
    values=[summary[k]['summary']['success_rate']*100 for k in ['instant','gradual']]
    ax.bar(['Instantaneous turns','Gradual turns'],values,color=['#537ca6','#488c66'])
    for i,v in enumerate(values):ax.text(i,v+2,f'{v:g}%',ha='center')
    ax.set(ylim=(0,100),ylabel='Success (%)',title='Same model, 200 matched episodes per patrol')
    fig.tight_layout();fig.savefig(OUT/'comparison.png',dpi=150)
    data=json.loads((OUT/'preview.json').read_text())
    ep=max(data['episodes'],key=lambda ep:len(ep['robot']))
    t=np.arange(len(ep['robot']))*data['meta']['control_period_s']
    # S1's vertical patrol has frequent reversals in a compact trace.
    i=data['meta']['sentinels']['ids'].index(1)
    y=[step[i][1] for step in ep['sentinels']]
    speed=[step[i] for step in ep['sentinel_speeds']]
    angle=np.degrees(np.unwrap([step[i] for step in ep['sentinel_headings']]))
    fig,axes=plt.subplots(3,1,figsize=(9,6),sharex=True)
    for ax,v,label in zip(axes,[y,speed,angle],['Position y (m)','Speed (m/s)','Heading (degrees)']):
        ax.plot(t,v);ax.set_ylabel(label);ax.grid(alpha=.2)
        for k,state in enumerate(ep['sentinel_states']):
            if state[i] in ('stopped','turning'):
                ax.axvspan(t[k],t[k]+.064,color='#efa33b' if state[i]=='turning' else '#777777',alpha=.15,lw=0)
    axes[-1].set_xlabel('Simulation time (s)')
    fig.suptitle(f"Webots trace: S1, preview episode {ep['episode']} (orange: turning, grey: stopped)")
    fig.tight_layout();fig.savefig(OUT/'motion_trace.png',dpi=150)
    # During sampled turning/stopped states translation must be zero (apart from rounding).
    checked=0
    for e in data['episodes']:
        for k in range(1,len(e['sentinel_states'])):
            for i,state in enumerate(e['sentinel_states'][k]):
                if state in ('turning','stopped') and e['sentinel_states'][k-1][i] in ('turning','stopped'):
                    assert e['sentinels'][k][i]==e['sentinels'][k-1][i]
                    assert e['sentinel_speeds'][k][i]==0
                    checked+=1
    print('Verified stationary rotation/pause samples:',checked)

if __name__=='__main__':main()
