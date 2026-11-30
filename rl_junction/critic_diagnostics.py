"""Return/value diagnostics. Undefined EV is marked, never replaced with zero."""
import numpy as np


def value_metrics(target, prediction):
    target=np.asarray(target,dtype=np.float64);prediction=np.asarray(prediction,dtype=np.float64)
    if target.shape!=prediction.shape or target.ndim!=1 or not len(target):
        raise ValueError('Expected equally sized nonempty value/return vectors')
    if not np.isfinite(target).all() or not np.isfinite(prediction).all():
        raise ValueError('Nonfinite value/return data')
    error=prediction-target;variance=float(np.var(target))
    return dict(samples=len(target),return_mean=float(np.mean(target)),return_variance=variance,
        prediction_mean=float(np.mean(prediction)),prediction_variance=float(np.var(prediction)),
        bias=float(np.mean(error)),mae=float(np.mean(np.abs(error))),
        mse=float(np.mean(error**2)),error_variance=float(np.var(error)),
        explained_variance=None if variance<1e-10 else float(1-np.var(error)/variance),
        ev_defined=variance>=1e-10)


def grouped_metrics(target, prediction, tasks, phases):
    tasks=np.asarray(tasks);phases=np.asarray(phases)
    target=np.asarray(target);prediction=np.asarray(prediction)
    if not(target.shape==prediction.shape==tasks.shape==phases.shape):
        raise ValueError('Labels and targets must match')
    groups={'global':np.ones(len(target),bool)}
    groups.update({f'task/{k}':tasks==k for k in np.unique(tasks)})
    groups.update({f'phase/{k}':phases==k for k in np.unique(phases)})
    groups.update({f'task_phase/{t}/{p}':(tasks==t)&(phases==p)
                   for t,p in set(zip(tasks,phases))})
    return {key:value_metrics(target[mask],prediction[mask]) for key,mask in groups.items() if np.any(mask)}


def discounted_returns(rewards, gamma):
    result=np.empty(len(rewards),dtype=np.float64);value=0.
    for i in reversed(range(len(rewards))):
        value=float(rewards[i])+gamma*value;result[i]=value
    return result
