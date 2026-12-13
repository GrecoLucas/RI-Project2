"""Stage 3: train with the virtual lidar + front-clearance reward, select a snapshot, test it.

Same protocol as tools/gradual_training.py:
  1. models/stage3_init.zip = models/stage2_gradual_best.zip with the lidar inputs at zero weight
     (tools/expand_model_obs.py), i.e. the best stage-2 brain, which ignores the lidar.
  2. Continue PPO on --stage 3 and save a snapshot every 50k steps.
  3. Validation (seeds 29000/30000, 50 episodes each): most successes, then fewest timeouts,
     then least wall contact -> models/stage3_lidar_best.zip. Ties keep the earlier snapshot.
  4. Holdout (seeds 31000-34000, 200 episodes) for the selected model AND stage3_init, on the
     same sentinel start points -> a fair before/after comparison.

Needs Webots on PATH (see tools/run_webots.py). Results: docs/stages/results/stage3-lidar/.
"""
import hashlib
import json
import shutil
import subprocess
import sys

from run_webots import ROOT, run

OUT = ROOT / 'docs/stages/results/stage3-lidar'
INIT = 'models/stage3_init.zip'
PREFIX = 'stage3_lidar'
VALIDATION_SEEDS = [29000, 30000]
HOLDOUT_SEEDS = [31000, 32000, 33000, 34000]


def evaluate(name, model, seeds, episodes, trajectories=False):
    path = OUT / (name + '.json')
    if not path.exists():
        args = ['--mode', 'eval', '--stage', '3', '--patrol-motion', 'gradual', '--model', model,
                '--noise-scale', '1', '--episodes', str(episodes), '--eval-seeds', *map(str, seeds),
                '--results-file', str(path)]
        if trajectories:
            args += ['--trajectory-file', str(OUT / (name + '_trajectories.json'))]
        run('stage3_' + name, args)
    data = json.loads(path.read_text())
    assert data['meta']['model_sha256'] == hashlib.sha256((ROOT / model).read_bytes()).hexdigest()
    assert data['meta']['config']['lidar']['enabled']
    return data


def rank(row):
    s = row['summary']
    # Results saved before the contact fix only have the old IR-based 'wall_contact_mean_s'.
    return s['success'], -s['timeout'], -s.get('body_contact_mean_s', s.get('wall_contact_mean_s'))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if not (ROOT / INIT).exists():
        subprocess.run([sys.executable, str(ROOT / 'tools/expand_model_obs.py')], check=True)
    final = ROOT / f'models/{PREFIX}_final.zip'
    if not final.exists():
        run('stage3_train', ['--mode', 'train', '--stage', '3', '--wall-penalty-mode', 'legacy', '--patrol-motion', 'gradual', '--model', INIT,
                             '--timesteps', '400000', '--ent-coef', '0.005', '--train-seed', '0',
                             '--checkpoint-every', '50000', '--run-name', PREFIX])
        monitor = ROOT / f'logs/{PREFIX}.monitor.csv'
        if monitor.exists():
            shutil.copyfile(monitor, OUT / 'training.monitor.csv')
    snapshots = sorted((ROOT / 'models').glob(PREFIX + '_*_steps.zip'),
                       key=lambda p: int(p.stem.split('_')[-2]))
    candidates = [INIT] + [str(p.relative_to(ROOT)) for p in snapshots] + [str(final.relative_to(ROOT))]
    rows, initial = [], None
    for i, model in enumerate(candidates):
        data = evaluate(f'validation_{i}', model, VALIDATION_SEEDS, 50)
        starts = [ep['initial_sentinels'] for ep in data['episodes']]
        if initial is None:
            initial = starts
        assert starts == initial
        rows.append({'model': model, 'summary': data['summary']})
        best = max(rows, key=rank)
        shutil.copyfile(ROOT / best['model'], ROOT / f'models/{PREFIX}_best.zip')
        (OUT / 'selection.json').write_text(json.dumps({'validation': rows, 'selected': best}, indent=2))
    best = max(rows, key=rank)
    selected = evaluate('holdout_selected', f'models/{PREFIX}_best.zip', HOLDOUT_SEEDS, 50, trajectories=True)
    reference = evaluate('holdout_reference', INIT, HOLDOUT_SEEDS, 50, trajectories=True)
    assert ([ep['initial_sentinels'] for ep in selected['episodes']]
            == [ep['initial_sentinels'] for ep in reference['episodes']])
    summary = {'validation': rows, 'selected': best,
               'holdout_selected': selected['summary'], 'holdout_reference': reference['summary']}
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=2))
    print('DONE', json.dumps({'selected': best['model'], 'test': selected['summary'],
                              'reference': reference['summary']}), flush=True)


if __name__ == '__main__':
    main()
