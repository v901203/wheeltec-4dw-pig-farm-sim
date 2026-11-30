#!/usr/bin/env python3
"""Bounded post-run audit/watch; never changes models, gates or launches training."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
from progress_io import write_json_atomic

TERMINAL = {'complete', 'completed', 'failed', 'error', 'stopped', 'cancelled', 'interrupted'}
METRICS = ('exit_offset_m', 'motion_sim_seconds', 'reward', 'projection_fraction',
           'blocked_fraction', 'fsm_correction_fraction')


def read(path):
    return json.loads(Path(path).read_text())


def finite_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def flatten(data):
    """Recognized evaluation schemas only. Do not scan raw segments and double count."""
    if isinstance(data.get('blocks'), list):
        return [(str(b.get('arm', 'evaluation')), b.get('repeat', i), e)
                for i, b in enumerate(data['blocks']) for e in b.get('episodes', [])]
    if isinstance(data.get('episodes'), list):
        return [('evaluation', 0, e) for e in data['episodes']]
    if isinstance(data.get('recheck'), list):
        return [(str(b.get('arm', 'evaluation')), b.get('repeat', i), e)
                for i, b in enumerate(data['recheck']) for e in b.get('episodes', [])]
    return []


def live_owner(run, state):
    pid = state.get('pid')
    if not isinstance(pid, int):
        return None
    try:
        proc = Path('/proc') / str(pid)
        stat = proc.joinpath('stat').read_text().rsplit(')', 1)[1].split()
        if stat[0] == 'Z':
            return False
        cmd = proc.joinpath('cmdline').read_bytes().replace(b'\0', b' ').decode()
        # A reused PID cannot make an old run look alive.
        return str(run) in cmd or str(run.relative_to(Path.cwd())) in cmd
    except (FileNotFoundError, ProcessLookupError):
        return False
    except (PermissionError, ValueError):
        return None


def audit(run):
    run = Path(run).resolve()
    issues = []; warnings = []; inputs = {}
    def source(name):
        p = run / name
        if not p.exists():
            return {}
        inputs[name] = hashlib.sha256(p.read_bytes()).hexdigest()
        try:
            return read(p)
        except (ValueError, OSError) as exc:
            issues.append(f'{name}: unreadable JSON: {exc}')
            return {}
    state = source('progress.json')
    results = source('results.json')
    evaluation = source('evaluation.json')
    protocol = source('protocol.json')
    eligibility = source('eligibility.json')
    status = state.get('status', '')
    completed = status in ('complete', 'completed') or results.get('complete') is True or evaluation.get('complete') is True
    failed = status in TERMINAL - {'complete', 'completed'}
    if status and not completed and not failed and live_owner(run, state) is False:
        issues.append('Run reports active but its owner is missing or no longer owns this run')
        failed = True
    rows = flatten(results) or flatten(evaluation) or flatten(state)
    if not rows and protocol.get('schema') == 'bounded_experiment_cycle_v1':
        for index, cycle_round in enumerate((results or state).get('rounds', [])):
            for name in cycle_round.get('evaluation_paths', []):
                path = Path(name).resolve()
                try:relative=path.relative_to(run)
                except ValueError:
                    issues.append('Cycle evaluation escapes run directory');continue
                data=source(str(relative))
                rows.extend((path.parent.name,index,e) for e in data.get('episodes', []))
    expected = state.get('total_episodes') or state.get('expected_recheck_cases')
    if expected is None and isinstance(evaluation.get('cases'), list):
        expected = len(evaluation['cases'])
    if completed and expected is not None and len(rows) != expected:
        issues.append(f'Expected {expected} evaluated episodes, found {len(rows)}')
    seen = set(); by_arm = defaultdict(list); table = []
    for arm, repeat, e in rows:
        case = e.get('case', {}); key = (arm, repeat, case.get('seed'), case.get('task'))
        if key in seen:
            issues.append(f'Duplicate episode key: {key}')
        seen.add(key)
        if not isinstance(e.get('success'), bool):
            issues.append(f'Missing boolean outcome: {key}')
        if not isinstance(e.get('final_stationary'), bool):
            issues.append(f'Missing physical stop outcome: {key}')
        elif not e['final_stationary']:
            issues.append(f'Final stop not confirmed: {key}')
        if e.get('reason') == 'running':
            issues.append(f'Unfinished episode reported: {key}')
        for metric in METRICS:
            if metric in e and not finite_number(e[metric]):
                issues.append(f'Nonfinite/non-numeric {metric}: {key}')
        if e.get('success') is True:
            for metric in ('exit_offset_m', 'motion_sim_seconds'):
                if not finite_number(e.get(metric)) or e[metric] < 0 or (metric == 'motion_sim_seconds' and e[metric] == 0):
                    issues.append(f'Invalid successful {metric}: {key}')
        by_arm[arm].append(e)
        table.append(dict(arm=arm, repeat=repeat, case_seed=case.get('seed'), task=case.get('task'),
                          success=e.get('success'), reason=e.get('reason'),
                          final_stationary=e.get('final_stationary'), **{k:e.get(k) for k in METRICS}))
    summaries = {}
    for arm, episodes in by_arm.items():
        valid = [e for e in episodes if e.get('success') is True]
        tasks = {}
        for task in sorted({e.get('case', {}).get('task', 'unknown') for e in episodes}):
            subset = [e for e in episodes if e.get('case', {}).get('task', 'unknown') == task]
            tasks[task] = dict(episodes=len(subset), successes=sum(e.get('success') is True for e in subset))
        metrics = {}
        for key in METRICS:
            # Failures remain in denominator; successful-only offset/time clearly labeled.
            source_rows = valid if key in ('exit_offset_m', 'motion_sim_seconds') else episodes
            values = [e[key] for e in source_rows if finite_number(e.get(key))]
            metrics[key] = dict(mean=statistics.mean(values) if values else None,
                                sample_std=statistics.stdev(values) if len(values)>1 else None,
                                n=len(values), successful_only=key in ('exit_offset_m', 'motion_sim_seconds'))
        summaries[arm] = dict(episodes=len(episodes), successes=len(valid), success_rate=len(valid)/len(episodes),
                              all_stops_confirmed=all(e.get('final_stationary') is True for e in episodes),
                              tasks=tasks, metrics=metrics)
    # Verify only declared input pins; never fabricate a missing contract.
    pins = protocol.get('pins', protocol.get('pinned_files', {}))
    if isinstance(pins, dict):
        for name, sha in pins.items():
            p = Path(name)
            if not p.is_absolute():
                p = run / p
            if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest() != sha:
                issues.append(f'Pinned input changed/missing: {name}')
    tb = list(run.rglob('events.out.tfevents.*')) if run.exists() else []
    training = bool(state.get('training_started')) or bool(state.get('completed_paired_training_steps'))
    if not tb:
        (issues if training else warnings).append('No TensorBoard event files under run; external logdirs must be checked separately')
    if completed and not rows:
        warnings.append('No supported episode evidence; checkpoints/training diagnostics need task-specific audit')
    if state.get('error'):
        issues.append(str(state['error']))
    if issues or failed:
        decision = 'repair_or_recover'; rationale = 'Integrity/infrastructure/stop issue: preserve artifacts and diagnose before another run.'
    elif eligibility.get('passed') is False or state.get('phase') == 'stopped_after_recheck':
        decision = 'stop_declared_gate'; rationale = 'A predeclared gate failed; do not silently relax it or continue gated training.'
    elif completed and protocol.get('schema') == 'bounded_experiment_cycle_v1':
        decision = 'stop_bounded_cycle'; rationale = state.get('terminal_reason') or 'Bounded cycle completed; no automatic extension.'
    elif not completed:
        decision = 'wait'; rationale = 'Run is not terminal; do not launch duplicate work.'
    elif rows:
        decision = 'diagnose_before_continue'; rationale = 'Complete evaluation requires paired comparison, repeatability and budget checks before continuation.'
    else:
        decision = 'validate_checkpoint'; rationale = 'Training completion is not evidence of policy improvement or convergence.'
    return dict(schema='robot_experiment_review_v1', run=str(run), reviewed_at=time.time(),
                run_status=status or ('complete' if completed else 'unknown'), complete=completed,
                expected_episodes=expected, observed_episodes=len(rows), issues=issues, warnings=warnings,
                decision=decision, rationale=rationale, auto_training_started=False,
                summaries=summaries, tensorboard_event_files=len(tb), source_sha256=inputs,
                limitations=['No convergence claim from sparse evaluation or same-batch critic fit.',
                             'Repeated physics trials are not independent training seeds.',
                             'Missing/unrecognized diagnostics require task-specific inspection.']), table


def publish(run, output):
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    report, rows = audit(run)
    write_json_atomic(output/'review.json', report)
    if rows:
        with (output/'episodes.csv').open('w') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    lines = [f"Run: {report['run']}", f"Decision: {report['decision']}", report['rationale'],
             f"Episodes: {report['observed_episodes']}/{report['expected_episodes']}"]
    for arm, v in report['summaries'].items():
        lines.append(f"{arm}: success {v['successes']}/{v['episodes']}; "
                     f"successful-only offset={v['metrics']['exit_offset_m']['mean']} m; "
                     f"time={v['metrics']['motion_sim_seconds']['mean']} s")
    lines += ['ISSUE: '+i for i in report['issues']] + ['NOTE: '+i for i in report['warnings']]
    lines += ['No training was automatically started.']
    (output/'review.txt').write_text('\n'.join(lines)+'\n')
    return report


def watch(run, output, max_seconds=21600, poll=10):
    if max_seconds<=0 or poll<=0:
        raise ValueError('Polling interval and time budget must be positive')
    deadline = time.monotonic()+max_seconds
    while True:
        # A watcher must not create a producer's fresh output directory first.
        # Wait for the producer's atomic status/evaluation publication.
        if not any((Path(run)/name).exists() for name in ('progress.json','results.json','evaluation.json')):
            if time.monotonic() < deadline:
                time.sleep(min(poll, max(0,deadline-time.monotonic())))
                continue
        report = publish(run, output)
        if report['decision'] != 'wait':
            return report
        if time.monotonic() >= deadline:
            report.update(decision='watch_timeout', rationale='Watcher budget ended; run was not killed and completed artifacts remain.')
            write_json_atomic(Path(output)/'review.json', report)
            (Path(output)/'review.txt').write_text(report['rationale']+'\n')
            return report
        time.sleep(min(poll, max(0,deadline-time.monotonic())))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['audit','watch','run'])
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--output', type=Path)
    p.add_argument('--max-hours', type=float, default=6)
    p.add_argument('--poll', type=float, default=10)
    argv=sys.argv[1:]
    split=argv.index('--') if '--' in argv else len(argv)
    command=argv[split+1:]
    a = p.parse_args(argv[:split]); out = a.output or a.run/'postrun_review'
    if a.mode=='run':
        if not command:
            p.error('run requires -- followed by an argv command')
        proc = subprocess.Popen(command)
        try:
            code = proc.wait(timeout=a.max_hours*3600)
        except subprocess.TimeoutExpired:
            # Do not kill detached Gazebo process groups or lose checkpoints.
            p.error('Wrapper time budget ended; inspect original process before retrying')
        report = publish(a.run,out)
        if code:
            report['issues'].append(f'Worker exit code {code}')
            report['decision']='repair_or_recover'
            write_json_atomic(out/'review.json',report)
            with (out/'review.txt').open('a') as f:f.write(f'Worker exit code {code}; decision=repair_or_recover\n')
    elif a.mode=='watch':
        report=watch(a.run,out,a.max_hours*3600,a.poll)
    else:
        report=publish(a.run,out)
    print(json.dumps({k:report[k] for k in ('run','decision','observed_episodes','issues')},ensure_ascii=False))


if __name__=='__main__':
    main()
