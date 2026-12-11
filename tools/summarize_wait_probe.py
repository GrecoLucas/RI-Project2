"""Rebuild the scripted-wait comparison and verify recorded stop commands."""
import gzip
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from wait_experiment import OUT


def main():
    data = {n: json.loads(gzip.decompress((OUT / f'{n}.json.gz').read_bytes())) for n in ['base','wait']}
    a,b = data['base']['episodes'],data['wait']['episodes']
    for e in b:
        zeros = sum(all(v == 0 for v in pair) for pair in e['wheel_commands_rad_s'])
        assert zeros >= e['wait_probe']['wait_steps']
        assert e['wait_probe']['wait_steps'] <= 250
    delta=np.array([int(y['outcome']=='success')-int(x['outcome']=='success') for x,y in zip(a,b)])
    ci=np.quantile(np.random.default_rng(50000).choice(delta,(10000,200)).mean(axis=1),[.025,.975])*100
    verification={'episodes_verified':len(b),'paired_difference_pp':float(delta.mean()*100),
                  'paired_bootstrap_95_pp':ci.tolist(), 'wait_limit_s':16}
    (OUT/'verification.json').write_text(json.dumps(verification,indent=2)+'\n')
    fig,ax=plt.subplots(figsize=(7,4))
    bottom=np.zeros(2)
    for outcome,color in [('success','#39834b'),('detected','#c4483c'),('timeout','#888')]:
        values=[data[n]['summary'][outcome]/2 for n in data]
        ax.bar(['Policy alone','Policy + scripted wait'],values,bottom=bottom,color=color,label=outcome)
        bottom+=values
    ax.set_ylabel('Episodes (%)');ax.set_title('200 fresh matched episodes per arm');ax.legend()
    fig.tight_layout();fig.savefig(OUT/'comparison.png',dpi=140)
    print(verification)


if __name__=='__main__':main()
