"""Paired critic audit, including failure overestimation and per-task regressions."""
import argparse
import json
from pathlib import Path
import numpy as np
from critic_diagnostics import value_metrics
from progress_io import read_json_retry, write_json_atomic


def report(root):
    root = Path(root)
    evaluation = read_json_retry(root/'evaluation.json')
    rows = []; pooled = []
    for episode in evaluation['episodes']:
        with np.load(root/episode['trace']) as trace:
            if not bool(trace['terminated']):
                continue
            target = trace['returns'].copy()
            before = trace['value_before'].copy(); after = trace['value_after'].copy()
        row = dict(repeat=episode['repeat'], case_index=episode['case_index'],
                   task=episode['case']['task'], success=episode['success'], reason=episode['reason'])
        row['critic'] = {}
        for name, pred in [('before', before), ('after', after)]:
            row['critic'][name] = dict(full=value_metrics(target, pred),
                final_20=value_metrics(target[-20:], pred[-20:]),
                negative_return_high_prediction_count=int(np.sum((target<0.) & (pred>10.))))
        row['mse_change'] = row['critic']['after']['full']['mse']-row['critic']['before']['full']['mse']
        rows.append(row)
        pooled.append(dict(task=row['task'], success=row['success'], target=target, before=before, after=after))
    groups = {}
    masks = dict(all=[True]*len(rows))
    for task in sorted({r['task'] for r in rows}):
        masks['task/'+task] = [r['task']==task for r in rows]
    for outcome in (True, False):
        masks['outcome/'+('success' if outcome else 'failure')] = [r['success']==outcome for r in rows]
    for name, mask in masks.items():
        selected = [r for r, keep in zip(rows, mask) if keep]
        samples = [r for r, keep in zip(pooled, mask) if keep]
        if not selected:
            continue
        targets = np.concatenate([r['target'] for r in samples])
        groups[name] = dict(episodes=len(selected),
            episode_mean_mse_change=float(np.mean([r['mse_change'] for r in selected])),
            before=value_metrics(targets, np.concatenate([r['before'] for r in samples])),
            after=value_metrics(targets, np.concatenate([r['after'] for r in samples])))
    result = dict(evaluation_complete=evaluation['complete'], evaluated_episodes=len(rows),
        actor_weights_identical=evaluation['actor_weights_identical'],
        shared_trajectory=True, episodes=rows, groups=groups, promote_candidate=False,
        limitation='Fixed repeated validation cases; not an unseen test. Different physical runs are not used as paired value targets.')
    write_json_atomic(root/'paired_audit.json', result)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    a = p.parse_args()
    print(json.dumps(report(a.root), indent=2))
