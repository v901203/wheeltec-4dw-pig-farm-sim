"""Prospective, split-disjoint case plans for an offset/yaw-only PPO pilot."""
from dataclasses import asdict
import math
import numpy as np
from rough_demo_common import Case,TASKS
from evaluate_residual_validation import validation_cases


def training_cases(seed, arm, count=512):
    if arm not in ('control','generalized'):raise ValueError('Unknown training arm')
    rng=np.random.default_rng(seed);rows=[]
    for i in range(count):
        block=i//4
        # All four tasks receive a 25% original-range maintenance mixture.
        expanded=arm=='generalized' and block%4!=0
        lateral,yaw=(.06,.1)
        if expanded:
            lateral,yaw=(.08,math.radians(8)) if i<24 else (.10,math.radians(10))
        rows.append(Case(TASKS[i%4],42000000+i,'train',
            'expanded_offset_yaw' if expanded else 'original_offset_yaw',
            (-6.18,0.,6.18)[i%3],float(rng.uniform(-lateral,lateral)),
            float(rng.uniform(-yaw,yaw)),.3))
    return rows


def novel_validation_cases():
    return [Case(task,43000000+4*j+i,'validation','pilot_new_validation',
        (-6.18,0.,6.18)[(i+j)%3], .065 if j==0 else -.085,
        math.radians(-6.5 if j==0 else 8.5),.3)
        for j in range(2) for i,task in enumerate(TASKS)]


def heldout_cases():
    patterns=[(.075,7.5),(-.075,-7.5),(.115,-11.5),(-.115,11.5)]
    return [Case(task,44000000+4*j+i,'test','pilot_heldout_'+('interpolation' if j<2 else 'extrapolation'),
        (-6.18,0.,6.18)[(i+j)%3],lateral,math.radians(yaw),.3)
        for j,(lateral,yaw) in enumerate(patterns) for i,task in enumerate(TASKS)]


def signature(case):
    return (case.task,case.junction_y,round(case.lateral_m,10),
            round(case.yaw_offset_rad,10),case.cruise_m_s)


def manifest(seed):
    groups=dict(control_train=training_cases(seed,'control'),
        generalized_train=training_cases(seed,'generalized'),
        familiar_validation=validation_cases(),new_validation=novel_validation_cases(),
        heldout_test=heldout_cases())
    test={signature(c) for c in groups['heldout_test']}
    validation={signature(c) for k in ('familiar_validation','new_validation') for c in groups[k]}
    train={signature(c) for k in ('control_train','generalized_train') for c in groups[k]}
    if test&validation or test&train or validation&train:
        raise ValueError('Geometrically overlapping splits')
    return dict(schema='ppo_offset_yaw_pilot_v1',seed=seed,
        scope='Offset/yaw only; friction, payload, terrain, reward, observation and guards unchanged',
        cases={k:[asdict(c) for c in v] for k,v in groups.items()},
        thesis_groups=dict(A='MLP+BC baseline',B='Transformer+BC',C='MLP+BC+PPO',D='optional Transformer+BC+PPO'),
        limitation='One PPO training seed, pilot only; test set is consumed once all training is finished. A separate future formal test set is required.')
