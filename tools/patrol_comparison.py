"""Compare instantaneous and gradual patrols with matched initial conditions."""
import hashlib
import json
from run_webots import ROOT, run

OUT = ROOT / 'docs/stages/results/patrol-comparison'
MODEL = 'models/stage2_final.zip'

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    results = {}
    for motion in ['instant', 'gradual']:
        path = OUT / (motion + '.json')
        if not path.exists():
            run('patrol_' + motion, ['--mode','eval','--stage','2','--model',MODEL,
                '--patrol-motion',motion,'--noise-scale','1','--episodes','50',
                '--eval-seeds','24000','25000','26000','27000','--results-file',str(path)])
        results[motion] = json.loads(path.read_text())
        assert results[motion]['meta']['model_sha256'] == hashlib.sha256((ROOT/MODEL).read_bytes()).hexdigest()
    a, b = results['instant']['episodes'], results['gradual']['episodes']
    assert [(e['seed'],e['episode'],e['initial_sentinels']) for e in a] == [(e['seed'],e['episode'],e['initial_sentinels']) for e in b]
    summary = {k:{key: data[key] for key in ['summary','by_seed','meta']} for k,data in results.items()}
    summary['paired'] = {'gained':sum(x['outcome']!='success' and y['outcome']=='success' for x,y in zip(a,b)),
                         'lost':sum(x['outcome']=='success' and y['outcome']!='success' for x,y in zip(a,b))}
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2))
    # Small simulator trace for visual inspection; kept out of the 200-episode score.
    run('patrol_preview',['--mode','eval','--stage','2','--model',MODEL,'--patrol-motion','gradual',
        '--noise-scale','1','--episodes','5','--eval-seeds','28000','--trajectory-file',str(OUT/'preview.json')])
    print('DONE',json.dumps({k:v['summary'] for k,v in results.items()}),flush=True)

if __name__ == '__main__':main()
