"""Archive and plot the completed encounter-start experiment."""
import csv
import json
from pathlib import Path
import shutil
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'docs/stages/results/encounter-experiment'

def main():
    data = json.loads((OUT/'summary.json').read_text())
    rows = data['validation']
    fig,ax=plt.subplots(figsize=(7,4))
    xs=[0,50,100,150,200,250,300,301.056]
    ax.plot(xs,[100*r['summary']['success_rate'] for r in rows],marker='o')
    ax.set(xlabel='Additional training steps (thousands)',ylabel='Full-task validation success (%)',
           ylim=(0,100),title='Local/full-start training: 100 validation episodes per checkpoint')
    ax.grid(alpha=.2);fig.tight_layout();fig.savefig(OUT/'validation.png',dpi=150)
    source=ROOT/'logs/stage2_encounter.monitor.csv'
    shutil.copyfile(source,OUT/'training.monitor.csv')
    with source.open() as f:
        next(f);training=list(csv.DictReader(f))
    groups={}
    for key in ['True','False']:
        group=[r for r in training if r['encounter_start']==key]
        groups[key]={'episodes':len(group),'success':sum(r['is_success']=='True' for r in group)}
    (OUT/'training_summary.json').write_text(json.dumps(groups,indent=2))
    selected=json.loads((OUT/'holdout_selected.json').read_text())
    reference=json.loads((OUT/'holdout_reference.json').read_text())
    a=selected['episodes'];b=reference['episodes']
    assert [(e['seed'],e['episode'],e['initial_sentinels']) for e in a] == [(e['seed'],e['episode'],e['initial_sentinels']) for e in b]
    paired={'gained':sum(x['outcome']=='success' and y['outcome']!='success' for x,y in zip(a,b)),
            'lost':sum(y['outcome']=='success' and x['outcome']!='success' for x,y in zip(a,b))}
    (OUT/'paired.json').write_text(json.dumps(paired,indent=2))
    print(json.dumps({'selection':data['selected'],'holdout_selected':data['holdout_selected'],
                      'holdout_reference':data['holdout_reference'],'training':groups,'paired':paired},indent=2))

if __name__ == '__main__':main()
