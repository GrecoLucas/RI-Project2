"""Re-measure the wall contact of every stage-3 model from the robot position.

The first stage-3 report measured contact with the IR flag, which misses ~92% of it. This replays
the same validation and test episodes with the corrected metric, checks that every outcome is the
same as in the original run, and writes docs/stages/results/stage3-lidar/contact_recheck.json.

Needs Webots on PATH (see tools/run_webots.py).
"""
import json

from run_webots import ROOT, run
from stage3_lidar_experiment import HOLDOUT_SEEDS, INIT, OUT, VALIDATION_SEEDS

SNAPSHOTS = [f'models/stage3_lidar_{k * 50000}_steps.zip' for k in range(1, 9)]
RUNS = [(f'validation_{i}', m, VALIDATION_SEEDS)
        for i, m in enumerate([INIT, *SNAPSHOTS, 'models/stage3_lidar_final.zip'])]
RUNS += [('holdout_reference', INIT, HOLDOUT_SEEDS), ('holdout_50k', SNAPSHOTS[0], HOLDOUT_SEEDS)]


def main():
    rows = []
    for name, model, seeds in RUNS:
        path = ROOT / 'logs' / f'contact_{name}.json'
        run('contact_' + name, ['--mode', 'eval', '--stage', '3', '--patrol-motion', 'gradual', '--model', model,
                                '--noise-scale', '1', '--episodes', '50', '--eval-seeds', *map(str, seeds),
                                '--results-file', str(path)])
        new, old = json.loads(path.read_text()), json.loads((OUT / f'{name}.json').read_text())
        same = sum(a['outcome'] == b['outcome'] and a['steps'] == b['steps']
                   for a, b in zip(new['episodes'], old['episodes'], strict=True))
        s = new['summary']
        rows.append({'run': name, 'model': model, 'episodes': s['episodes'], 'success': s['success'],
                     'identical_episodes': same, 'ir_flag_mean_s': old['summary']['wall_contact_mean_s'],
                     'body_contact_mean_s': s['body_contact_mean_s'],
                     'body_contact_fraction': s['body_contact_fraction']})
        print(json.dumps(rows[-1]), flush=True)
    (OUT / 'contact_recheck.json').write_text(json.dumps(rows, indent=2) + '\n')


if __name__ == '__main__':
    main()
