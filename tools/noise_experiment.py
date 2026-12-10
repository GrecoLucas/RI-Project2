"""Validation-only noise selection, followed by untouched holdout evaluation."""
import json
from pathlib import Path
from run_webots import ROOT, run

OUT = ROOT / 'docs/stages/results/noise-experiment'
OUT.mkdir(parents=True, exist_ok=True)
MODELS = {'original': 'models/stage2_final.zip', 'vertical': 'models/stage2_vertical_final.zip'}

def trial(name, label, scale, seeds, episodes):
    path = OUT / (name + '.json')
    args = ['--mode', 'eval', '--stage', '2', '--model', MODELS[label], '--noise-scale', str(scale),
            '--episodes', str(episodes), '--eval-seeds', *map(str,seeds), '--results-file', str(path)]
    if not path.exists():
        run('noise_' + name, args)
    return json.loads(path.read_text())

rows = []
for label in MODELS:
    for scale in [0, .25, .5, .75, 1]:
        name = f'{label}_{int(scale*100)}'
        d = trial(name, label, scale, [6000,7000], 25)
        rows.append({'name':name, 'model':label, 'scale':scale, **d['summary']})
# Predeclared selection: most successes, then fewest timeouts; stable order breaks ties.
best = max(rows, key=lambda x:(x['success'], -x['timeout']))
(OUT/'selection.json').write_text(json.dumps({'validation':rows,'selected':best},indent=2))
selected = trial('holdout_selected',best['model'],best['scale'],[8000,9000,10000,11000],50)
reference = trial('holdout_reference','original',1,[8000,9000,10000,11000],50)
assert [e['initial_sentinels'] for e in selected['episodes']] == [e['initial_sentinels'] for e in reference['episodes']]
(OUT/'summary.json').write_text(json.dumps({'validation':rows,'selected':best,
    'holdout_selected':selected['summary'],'holdout_reference':reference['summary']},indent=2))
print('DONE',json.dumps({'selected':best,'test':selected['summary'],'reference':reference['summary']}),flush=True)
