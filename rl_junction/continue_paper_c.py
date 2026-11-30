#!/usr/bin/env python3
"""Critic calibration then three fixed-budget C continuations; no formal test reuse."""
import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from torch.utils.tensorboard import SummaryWriter
from phase_junction_bc import digest, contract, ROOT
from progress_io import read_json_retry, write_json_atomic
from residual_scene import ExperimentScene, server_alive
from continue_sac_overnight import terminate, watch_failure
from continue_residual_training import recoverable_error
from run_paper_abcd import score


SEEDS = (11, 22, 33)


def boundary(folder, parent, target):
    candidates = [Path(parent).with_name('training.json')]
    candidates += list(folder.glob('checkpoints/step_*/training.json'))
    candidates += list(folder.glob('final/training.json'))
    valid = []
    for path in candidates:
        meta = read_json_retry(path); cp = path.with_name('residual_ppo.zip')
        if meta['steps'] <= target and digest(cp) == meta['model_sha256']:
            valid.append((meta['steps'], cp))
    if not valid:
        raise ValueError('No intact optimizer boundary')
    return max(valid, key=lambda row: row[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--original', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    a = parser.parse_args(); original = a.original.resolve(); output = a.output.resolve()
    if os.environ.get('ROS_DOMAIN_ID') != '47' or os.environ.get('IGN_PARTITION') != '4wd_env_47':
        parser.error('Requires isolated domain47 / partition4wd_env_47')
    lock = open('/tmp/4wd_residual_training47.lock', 'w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if not read_json_retry(original/'results.json')['complete']:
        raise ValueError('Original comparison is not complete')
    original_protocol = read_json_retry(original/'protocol.json')
    if json.loads(json.dumps(contract())) != original_protocol['runtime_contract']:
        raise ValueError('Original BC/runtime contract changed')
    source_root = Path(__file__).parent
    output.mkdir(parents=True, exist_ok=False)
    snapshot = output/'source_snapshot'; snapshot.mkdir()
    source_names = ['continue_paper_c.py', 'calibrate_paper_critic.py', 'calibrate_critic.py',
        'paper_abcd_train.py', 'paper_abcd_models.py', 'paper_abcd_env.py', 'paper_abcd_evaluate.py',
        'residual_phase_env.py', 'diagnostic_sac_env.py', 'fresh_critic.py', 'critic_diagnostics.py',
        'train_residual_diagnostics.py', 'train_residual_phase.py', 'residual_scene.py',
        'watch_paper_convergence.py', 'run_paper_abcd.py', 'sac_residual.py', 'progress_io.py',
        'continue_sac_overnight.py', 'continue_residual_training.py', 'residual_dynamics.py']
    sources = {n:digest(source_root/n) for n in source_names}
    for name in source_names:
        shutil.copy2(source_root/name, snapshot/name)
    for name in ('training_cases.json', 'validation_cases.json'):
        if digest(original/name) != original_protocol['case_file_sha256'][name]:
            raise ValueError('Original case manifest changed')
        shutil.copy2(original/name, output/name)
    models = {}
    calibration_inputs = {}
    for seed in SEEDS:
        parent = original/f'C_seed_{seed}_train_6144/final/residual_ppo.zip'
        bc = original/f'A_seed_{seed}_bc/model.pt'
        meta = read_json_retry(parent.with_name('training.json'))
        if (meta['steps'] != 6144 or not meta['complete'] or digest(parent) != meta['model_sha256']
                or digest(bc) != meta['paper_bc_sha256']):
            raise ValueError('Invalid continuation parent')
        models[str(seed)] = dict(parent=str(parent), parent_sha256=digest(parent), bc=str(bc), bc_sha256=digest(bc))
        stage = original/f'C_seed_{seed}_train_6144'
        for path in [stage/'rollout/transitions.jsonl', *sorted((stage/'critic_arrays').glob('*.npz'))]:
            calibration_inputs[str(path)] = digest(path)
    anchor = ROOT/'logs/residual_phase/20261117/bc/model.pt'
    protocol = dict(schema='paper_c_critic_continuation_v1', original=str(original), seeds=list(SEEDS),
        starting_steps=6144, additional_steps_per_seed=6144, target_steps_per_seed=12288,
        chunk_steps=2048, validation_interval=2048, calibration_epochs=80,
        calibration='Final training chunk only; whole-episode split; head-only then full critic; select only if held-out MC-return MSE improves >=10% and beats constant baseline; unchanged fallback',
        calibration_optimizer='Actor weights/moments unchanged; clear moments only for refitted critic parameters',
        limitations='Critic warm start plus more PPO data; not an equal-budget causal ablation against no calibration. Offline near-policy MC target differs from online GAE.',
        controlled='Same BC, training case plan/cursor, reward, residual bounds, safety, scene hashes and PPO hyperparameters; no expanded generalization',
        selection='Original best and latest6144 plus new8192/10240/12288 candidates; original eight validation cases only, same ranking. Prior192 test cases excluded.',
        formal_test='Not opened or executed in this continuation; any later final comparison needs a newly sealed test',
        recovery='Max three recoveries globally; optimizer boundaries only; discarded trajectories retained as separate attempt streams',
        models=models, anchor=str(anchor), anchor_sha256=digest(anchor), sources=sources,
        calibration_inputs=calibration_inputs,
        nominal_scene=read_json_retry(original/'progress.json')['simulation'],
        original_results_sha256=digest(original/'results.json'), runtime_contract=contract(),
        case_file_sha256={n:digest(output/n) for n in ('training_cases.json', 'validation_cases.json')})
    write_json_atomic(output/'protocol.json', protocol)
    for name in ('protocol.json', 'training_cases.json', 'validation_cases.json'):
        (output/name).chmod(0o444)
    state = dict(status='starting', pid=os.getpid(), started=time.time(), protocol_sha256=digest(output/'protocol.json'),
        calibration={}, latest={}, validation=[], recoveries=[], additional_steps={str(s):0 for s in SEEDS},
        production_model_changed=False, formal_test_opened=False)
    def save():
        write_json_atomic(output/'progress.json', state)
    save()
    writer = SummaryWriter(str(output/'tensorboard/experiment'))
    scene = ExperimentScene('logs/residual_phase/20261117')
    child = None; stopping = False
    deadline = time.monotonic()+18*3600
    def stop(*_):
        nonlocal stopping
        stopping = True
        if child is not None and child.poll() is None:
            child.terminate()
    signal.signal(signal.SIGTERM, stop); signal.signal(signal.SIGINT, stop)
    monitor_log = (output/'convergence_monitor.console.log').open('w')
    monitor = subprocess.Popen([sys.executable, '-u', str(source_root/'watch_paper_convergence.py'),
        '--experiment', str(output), '--output', str(output/'convergence_monitor')],
        stdout=monitor_log, stderr=subprocess.STDOUT)
    def frozen():
        if digest(output/'protocol.json') != state['protocol_sha256']:
            raise ValueError('Protocol changed')
        if any(digest(source_root/n) != sha for n,sha in sources.items()):
            raise ValueError('Experiment sources changed')
        if digest(original/'results.json') != protocol['original_results_sha256'] or contract() != protocol['runtime_contract']:
            raise ValueError('Original results/runtime changed')
        for item in models.values():
            if digest(item['parent']) != item['parent_sha256'] or digest(item['bc']) != item['bc_sha256']:
                raise ValueError('Frozen model changed')
        if any(digest(output/n) != sha for n,sha in protocol['case_file_sha256'].items()):
            raise ValueError('Case manifest changed')
        if any(digest(path) != sha for path,sha in calibration_inputs.items()):
            raise ValueError('Offline calibration source data changed')
    def run(name, script, args, physical=False, training_target=None):
        nonlocal child
        values = list(map(str, args))
        for attempt in range(3):
            if stopping:
                raise InterruptedError('Stop requested')
            frozen()
            if time.monotonic() > deadline:
                raise TimeoutError('18-hour experiment limit')
            if shutil.disk_usage(output).free < 6*1024**3:
                raise RuntimeError('Disk reserve reached')
            folder = output/(name if not attempt else name+f'_retry_{attempt}')
            state.update(status='running', stage=name, stage_output=str(folder), attempt=attempt); save()
            reason = None
            if physical:
                try:
                    state['simulation'] = scene.start('paper_c_continue_'+folder.name+'_'+str(time.time_ns()), seed=12345)
                except RuntimeError as exc:
                    if attempt == 2 or len(state['recoveries']) >= 3:
                        raise
                    state['recoveries'].append(dict(stage=name, attempt=attempt, reason=repr(exc), startup=True)); save()
                    continue
                if any(state['simulation'][key] != protocol['nominal_scene'][key]
                       for key in ('sha256', 'world_sha256')):
                    raise ValueError('Simulation geometry differs from original experiment')
                server = read_json_retry(scene.state); save()
            log = output/(folder.name+'.console.log')
            with log.open('w') as stream:
                child = subprocess.Popen([sys.executable, '-u', str(source_root/script), *values, '--output', str(folder)],
                    stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
                state['child_pid'] = child.pid; save()
                start = heartbeat = time.monotonic(); token = None
                while child.poll() is None:
                    paths = [folder/'progress.json', folder/'evaluation.json', folder/'rollout/transitions.jsonl']
                    current = tuple((p.stat().st_mtime_ns,p.stat().st_size) if p.exists() else None for p in paths)
                    if current != token:
                        heartbeat = time.monotonic(); token = current
                    if physical:
                        reason = watch_failure(False, server_alive(server), time.monotonic()-heartbeat,
                                               time.monotonic()-start, deadline-time.monotonic())
                    elif time.monotonic()-heartbeat > 600:
                        reason = 'offline_calibration_stalled'
                    if stopping:
                        reason = 'stop_requested'
                    if reason:
                        terminate(child); break
                    time.sleep(1)
                code = child.wait()
            if stopping:
                raise InterruptedError('Stop requested; optimizer boundaries retained')
            if reason is None and code == 0:
                return folder
            text = log.read_text()
            recoverable = physical and (reason is not None or recoverable_error(text))
            if not recoverable or len(state['recoveries']) >= 3 or attempt == 2:
                raise RuntimeError(f'{name} failed: {reason}; {text[-1800:]}')
            event = dict(stage=name, attempt=attempt, reason=reason, log=str(log))
            if training_target:
                old = values[values.index('--resume')+1]
                steps, checkpoint = boundary(folder, old, training_target)
                event.update(resume=str(checkpoint), steps=steps)
                if steps == training_target:
                    # Completed optimizer boundary survived the worker shutdown.
                    state['recoveries'].append(event); save()
                    return checkpoint.parent
                values[values.index('--resume')+1] = str(checkpoint)
                values[values.index('--steps')+1] = str(training_target-steps)
            state['recoveries'].append(event); save()
        raise AssertionError('Unreachable')
    def validate(seed, checkpoint, target):
        folder = run(f'C_seed_{seed}_validation_{target}', 'paper_abcd_evaluate.py',
            ['--anchor', anchor, '--bc', models[str(seed)]['bc'], '--ppo', checkpoint,
             '--cases', output/'validation_cases.json'], physical=True)
        data = read_json_retry(folder/'evaluation.json')
        if not data['complete'] or len(data['episodes']) != 8:
            raise ValueError('Incomplete validation')
        entry = dict(seed=seed, steps=target, checkpoint=str(checkpoint), evaluation=str(folder/'evaluation.json'),
                     summary=data['summary'], score=list(score(data)))
        state['validation'].append(entry)
        for k,v in data['summary'].items():
            writer.add_scalar(f'validation/C_seed_{seed}/{k}', v, target)
        writer.flush(); save()
    try:
        for seed in SEEDS:
            folder = run(f'critic_seed_{seed}', 'calibrate_paper_critic.py',
                ['--source', original/f'C_seed_{seed}_train_6144', '--seed', seed, '--epochs', 80])
            result = read_json_retry(folder/'results.json')
            if not result['complete']:
                raise ValueError('Incomplete calibration')
            state['calibration'][str(seed)] = result
            state['latest'][str(seed)] = result['exported_checkpoint']; save()
        # Anchor validation comes from unchanged actor at old6144 and old selected best.
        old_state = read_json_retry(original/'progress.json')
        for seed in SEEDS:
            selected = old_state['selected'][f'C_{seed}']
            choices = {selected, models[str(seed)]['parent']}
            for old in old_state['validation']:
                if old.get('group') == 'C' and old.get('seed') == seed and old.get('ppo') in choices:
                    data = read_json_retry(Path(old['folder'])/'evaluation.json')
                    state['validation'].append(dict(seed=seed, steps=data['steps'], checkpoint=old['ppo'],
                        evaluation=str(Path(old['folder'])/'evaluation.json'), summary=data['summary'],
                        score=list(score(data)), role='original_validation_reference'))
        save()
        # Round-robin chunks avoid completing only one seed if interrupted.
        for target in (8192, 10240, 12288):
            for seed in SEEDS:
                parent = Path(state['latest'][str(seed)])
                folder = run(f'C_seed_{seed}_train_{target}', 'paper_abcd_train.py',
                    ['ppo', '--anchor', anchor, '--bc', models[str(seed)]['bc'], '--architecture', 'mlp',
                     '--seed', seed, '--cases', output/'training_cases.json', '--steps', 2048, '--resume', parent],
                    physical=True, training_target=target)
                cp = folder/'residual_ppo.zip' if (folder/'residual_ppo.zip').exists() else folder/'final/residual_ppo.zip'
                if not cp.exists():
                    _,cp = boundary(folder, parent, target)
                meta = read_json_retry(cp.with_name('training.json'))
                if meta['steps'] != target or digest(cp) != meta['model_sha256']:
                    raise ValueError('Wrong continuation step count')
                state['latest'][str(seed)] = str(cp)
                state['additional_steps'][str(seed)] = target-6144; save()
                validate(seed, cp, target)
        state['selected'] = {str(seed):max([r for r in state['validation'] if r['seed']==seed], key=lambda r:r['score']) for seed in SEEDS}
        state.update(status='complete', finished=time.time()); save()
        write_json_atomic(output/'results.json', state)
        with (output/'validation.csv').open('w', newline='') as stream:
            keys = ['seed','steps','success','final_stationary','exit_offset_m','motion_sim_seconds','reward','fsm_correction_fraction']
            table = csv.DictWriter(stream, fieldnames=keys); table.writeheader()
            for row in state['validation']:
                table.writerow(dict(seed=row['seed'],steps=row['steps'],**{k:row['summary'][k] for k in keys[2:]}))
    except BaseException as exc:
        state.update(status='stopped' if isinstance(exc,InterruptedError) else 'failed', error=repr(exc), finished=time.time()); save()
        raise
    finally:
        if child is not None and child.poll() is None:
            terminate(child)
        writer.flush(); writer.close()
        try:
            monitor.wait(timeout=15)
        except subprocess.TimeoutExpired:
            monitor.terminate(); monitor.wait(timeout=10)
        monitor_log.close()
        try:
            subprocess.run(['ign', 'service', '-s', '/world/pig_pen_16units_world/control',
                '--reqtype', 'ignition.msgs.WorldControl', '--reptype', 'ignition.msgs.Boolean',
                '--timeout', '2000', '--req', 'pause: true'], capture_output=True, timeout=5)
        except Exception as exc:
            write_json_atomic(output/'pause_error.json', dict(error=repr(exc)))
        fcntl.flock(lock, fcntl.LOCK_UN); lock.close()


if __name__ == '__main__':
    main()
