"""Continue PPO, validate periodic snapshots, select best without holdout feedback."""
import hashlib
import json
from pathlib import Path
import shutil
from run_webots import ROOT, run

OUT = ROOT / 'docs/stages/results/gradual-training'
BASE = 'models/stage2_final.zip'
PREFIX = 'stage2_gradual'

def evaluate(name, model, seeds, episodes):
    path = OUT / (name + '.json')
    if not path.exists():
        run('gradual_' + name, ['--mode','eval','--stage','2','--patrol-motion','gradual','--model',model,
            '--noise-scale','1','--episodes',str(episodes),'--eval-seeds',*map(str,seeds),
            '--results-file',str(path)])
    data = json.loads(path.read_text())
    assert data['meta']['model_sha256'] == hashlib.sha256((ROOT/model).read_bytes()).hexdigest()
    assert data['meta']['config']['sentinels']['slowdown_distance'] == 0.12
    assert data['meta']['config']['arena']['encounter_start_probability'] == 0
    return data

def rank(row):
    return row['summary']['success'], -row['summary']['timeout']

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    final = ROOT / f'models/{PREFIX}_final.zip'
    if not final.exists():
        run('gradual_train',['--mode','train','--stage','2','--patrol-motion','gradual','--model',BASE,
            '--timesteps','300000','--ent-coef','0.005','--train-seed','0',
            '--checkpoint-every','50000','--run-name',PREFIX])
    snapshots = sorted((ROOT/'models').glob(PREFIX + '_*_steps.zip'),
                       key=lambda p:int(p.stem.split('_')[-2]))
    candidates = [BASE] + [str(p.relative_to(ROOT)) for p in snapshots] + [str(final.relative_to(ROOT))]
    rows = []
    initial = None
    for i, model in enumerate(candidates):
        data = evaluate(f'validation_{i}',model,[29000,30000],50)
        starts = [ep['initial_sentinels'] for ep in data['episodes']]
        if initial is None: initial = starts
        assert starts == initial
        row = {'model':model,'summary':data['summary']}
        rows.append(row)
        # Strict improvement: ties retain the earlier checkpoint, including the baseline.
        best = max(rows,key=rank)
        shutil.copyfile(ROOT/best['model'],ROOT/f'models/{PREFIX}_best.zip')
        (OUT/'selection.json').write_text(json.dumps({'validation':rows,'selected':best},indent=2))
    best = max(rows,key=rank)
    selected = evaluate('holdout_selected',f'models/{PREFIX}_best.zip',[31000,32000,33000,34000],50)
    reference = evaluate('holdout_reference',BASE,[31000,32000,33000,34000],50)
    assert [ep['initial_sentinels'] for ep in selected['episodes']] == [ep['initial_sentinels'] for ep in reference['episodes']]
    (OUT/'summary.json').write_text(json.dumps({'validation':rows,'selected':best,
        'holdout_selected':selected['summary'],'holdout_reference':reference['summary']},indent=2))
    print('DONE',json.dumps({'selected':best,'test':selected['summary'],'reference':reference['summary']}),flush=True)

if __name__ == '__main__':
    main()
