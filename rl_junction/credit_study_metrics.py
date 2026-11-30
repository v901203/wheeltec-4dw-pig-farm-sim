"""Prospective eligibility gate and paired same-range study statistics."""
from dataclasses import asdict
import math
import statistics
from rough_demo_common import Case, TASKS


ARMS = ('original', 'masked')
SEEDS = (11, 22, 33)
GATE = dict(repeats=3, cases_per_repeat=8, offset_margin_m=.005,
            time_ratio_limit=1.10, fsm_margin=.01, minimum_common_successes=20)


def validate_outcomes(rows):
    for row in rows:
        if row['reason']=='running':raise ValueError('Incomplete outcome')
        if any(not math.isfinite(float(row[k])) for k in
               ('exit_offset_m','motion_sim_seconds','reward','fsm_correction_fraction')):
            raise ValueError('Nonfinite outcome metric')
        if row['exit_offset_m']<0 or row['motion_sim_seconds']<=0:
            raise ValueError('Invalid physical metric')


def sealed_cases(training, validation, old_test):
    patterns = ((-.020, .055), (.030, -.075), (-.055, -.035), (.050, .090))
    rows = [asdict(Case(task, 59000000+4*j+i, 'test', 'credit_study_sealed_same_range',
        (-6.18, 0., 6.18)[(i+2*j)%3], lateral, yaw, .3))
        for j,(lateral,yaw) in enumerate(patterns) for i,task in enumerate(TASKS)]
    def signature(c):
        return (c['task'],c['junction_y'],round(c['lateral_m'],10),round(c['yaw_offset_rad'],10))
    previous = [*validation, *old_test, *(c for xs in training.values() for c in xs)]
    if {signature(c) for c in rows} & {signature(c) for c in previous}:
        raise ValueError('New sealed test overlaps development or old test geometry')
    if any(abs(c['lateral_m'])>.06 or abs(c['yaw_offset_rad'])>.1 for c in rows):
        raise ValueError('Generalization range must not be expanded')
    return rows


def eligibility(blocks, expected_cases):
    if len(expected_cases) != GATE['cases_per_repeat']:
        raise ValueError('Expected eight fixed validation cases')
    indexed = {}
    for block in blocks:
        key=(block['arm'],block['repeat'])
        if key in indexed or key[0] not in ARMS or key[1] not in range(GATE['repeats']):
            raise ValueError('Duplicate or invalid repeated block')
        rows=block['episodes']
        if len(rows)!=len(expected_cases) or [r['case'] for r in rows]!=expected_cases:
            raise ValueError('Missing/reordered validation cases')
        validate_outcomes(rows)
        indexed[key]=rows
    if set(indexed)!={(arm,rep) for arm in ARMS for rep in range(GATE['repeats'])}:
        raise ValueError('Eligibility requires all 48 outcomes, not a partial run')
    summary={}
    for arm in ARMS:
        rows=[row for rep in range(GATE['repeats']) for row in indexed[(arm,rep)]]
        good=[r for r in rows if r['success']]
        repeat_offsets=[statistics.mean(r['exit_offset_m'] for r in indexed[(arm,rep)] if r['success'])
                        for rep in range(GATE['repeats']) if any(r['success'] for r in indexed[(arm,rep)])]
        summary[arm]=dict(episodes=len(rows),successes=sum(r['success'] for r in rows),
            stationary_rate=statistics.mean(r['final_stationary'] for r in rows),
            successful_offset_m=statistics.mean(r['exit_offset_m'] for r in good) if good else None,
            repeat_offset_sample_std_m=statistics.stdev(repeat_offsets) if len(repeat_offsets)>1 else None,
            fsm_fraction=statistics.mean(r['fsm_correction_fraction'] for r in rows))
    pairs=[(a,b) for rep in range(GATE['repeats'])
           for a,b in zip(indexed[('original',rep)],indexed[('masked',rep)]) if a['success'] and b['success']]
    offset_delta=statistics.mean(b['exit_offset_m']-a['exit_offset_m'] for a,b in pairs) if pairs else None
    time_ratio=(sum(b['motion_sim_seconds'] for a,b in pairs)/sum(a['motion_sim_seconds'] for a,b in pairs)) if pairs else None
    checks=dict(success_not_lower=summary['masked']['successes']>=summary['original']['successes'],
        all_stops_confirmed=all(r['final_stationary'] for rows in indexed.values() for r in rows),
        enough_common_successes=len(pairs)>=GATE['minimum_common_successes'],
        offset_noninferior=offset_delta is not None and offset_delta<=GATE['offset_margin_m'],
        time_noninferior=time_ratio is not None and time_ratio<=GATE['time_ratio_limit'],
        fsm_noninferior=summary['masked']['fsm_fraction']<=summary['original']['fsm_fraction']+GATE['fsm_margin'])
    return dict(passed=all(checks.values()),checks=checks,summary=summary,
        common_success_pairs=len(pairs),paired_offset_delta_m=offset_delta,paired_time_ratio=time_ratio,
        interpretation='Eligibility/non-regression only; pilot models have different training budgets. Not proof of credit-mask causality, significance, convergence or generalization.')


def selection_score(data):
    good=[r for r in data['episodes'] if r['success']]
    return [sum(r['success'] for r in data['episodes'])/len(data['episodes']),
            sum(r['final_stationary'] for r in data['episodes'])/len(data['episodes']),
            -statistics.mean(r['exit_offset_m'] for r in good) if good else -1e9,
            -statistics.mean(r['motion_sim_seconds'] for r in good) if good else -1e9]


def final_summary(blocks):
    expected_keys={(arm,seed) for arm in ARMS for seed in SEEDS}
    if len(blocks)!=6 or {(b['arm'],b['seed']) for b in blocks}!=expected_keys:
        raise ValueError('Exactly six arm/seed test blocks required')
    expected_cases=[r['case'] for r in blocks[0]['episodes']]
    if len({c['seed'] for c in expected_cases})!=16:
        raise ValueError('Final test cases must be sixteen distinct cases')
    if any([r['case'] for r in b['episodes']]!=expected_cases for b in blocks):
        raise ValueError('Final test case plans differ across arms/seeds')
    for block in blocks:validate_outcomes(block['episodes'])
    summary={}
    for arm in ARMS:
        by_seed=[]
        for seed in SEEDS:
            found=[b for b in blocks if b['arm']==arm and b['seed']==seed]
            if len(found)!=1 or len(found[0]['episodes'])!=16:
                raise ValueError('Final result needs exactly sixteen cases per arm/seed')
            rows=found[0]['episodes'];good=[r for r in rows if r['success']]
            by_seed.append(dict(seed=seed,successes=sum(r['success'] for r in rows),episodes=len(rows),
                success_rate=statistics.mean(r['success'] for r in rows),
                stationary_rate=statistics.mean(r['final_stationary'] for r in rows),
                successful_offset_m=statistics.mean(r['exit_offset_m'] for r in good) if good else None,
                successful_sim_seconds=statistics.mean(r['motion_sim_seconds'] for r in good) if good else None,
                reward=statistics.mean(r['reward'] for r in rows),
                fsm_fraction=statistics.mean(r['fsm_correction_fraction'] for r in rows)))
        metrics={}
        for key in ('success_rate','stationary_rate','successful_offset_m','successful_sim_seconds','reward','fsm_fraction'):
            values=[s[key] for s in by_seed if s[key] is not None]
            metrics[key]=dict(mean=statistics.mean(values) if values else None,
                seed_sample_std=statistics.stdev(values) if len(values)>1 else None,n_seeds=len(values))
        summary[arm]=dict(by_seed=by_seed,metrics=metrics)
    return summary
