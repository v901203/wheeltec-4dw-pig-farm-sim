#!/usr/bin/env python3
"""Report completed comparison stages only; retain paired case differences."""
import argparse
import csv
import json
from pathlib import Path
import statistics


def report(root):
    root=Path(root);state=json.loads((root/'progress.json').read_text())
    lines=['# Critic 與 rollout 長度對照實驗','',f"狀態：{state['status']}。以下只列已完成的階段。",'']
    baseline=state.get('baseline',{})
    rows=[]
    if len(baseline)==2:
        bc=json.loads(Path(baseline['bc']).read_text());ppo=json.loads(Path(baseline['ppo']).read_text())
        lines+=['## 凍結 BC 與 BC＋PPO','', '| 模式 | 成功率 | 出彎偏差 cm | 任務模擬秒 | 指令投影比例 |',
                '|---|---:|---:|---:|---:|']
        for d in (bc,ppo):
            s=d['summary'];lines.append(f"| {d['mode']} | {s['success']:.3f} | {100*s['exit_offset_m']:.3f} | {s['motion_sim_seconds']:.3f} | {s['projection_fraction']:.3f} |")
        by_case=lambda d:{(r['case']['task'],r['case']['seed']):r for r in d['episodes']}
        left,right=by_case(bc),by_case(ppo)
        if left.keys()!=right.keys():raise ValueError('Unmatched baseline cases')
        for key in left:
            rows.append(dict(comparison='parent_ppo_minus_bc',seed=key[1],task=key[0],
                offset_difference_m=right[key]['exit_offset_m']-left[key]['exit_offset_m'],
                time_difference_s=right[key]['motion_sim_seconds']-left[key]['motion_sim_seconds']))
    arms=state.get('arms',[])
    if arms:
        lines+=['','## 各獨立訓練種子','', '| 種子 | rollout | 成功率 | 出彎偏差 cm | 任務模擬秒 |',
                '|---|---:|---:|---:|---:|']
        groups={}
        for arm in arms:
            d=json.loads(Path(arm['evaluation']).read_text());s=d['summary']
            lines.append(f"| {arm['seed']} | {arm['rollout']} | {s['success']:.3f} | {100*s['exit_offset_m']:.3f} | {s['motion_sim_seconds']:.3f} |")
            groups.setdefault(arm['seed'],{})[arm['rollout']]=s
        differences=[dict(seed=seed,offset=values[256]['exit_offset_m']-values[64]['exit_offset_m'],
                          time=values[256]['motion_sim_seconds']-values[64]['motion_sim_seconds'])
                     for seed,values in groups.items() if len(values)==2]
        if differences:
            lines+=['',f"已完成 {len(differences)} 組配對；256−64 的平均偏差差值 {100*statistics.mean(r['offset'] for r in differences):.3f} cm，"
                         f"平均時間差 {statistics.mean(r['time'] for r in differences):.3f} s。負值代表 256 較低。"]
            if len(differences)>1:
                lines.append(f"配對偏差差值的跨種子標準差：{100*statistics.stdev(r['offset'] for r in differences):.3f} cm。")
        lines+=['','## 各實驗誤差較大的階段（訓練資料診斷）','',
                '| 種子 / rollout | 階段 | 樣本數 | 回報變異 | 更新前 EV | 更新前 MSE | 更新後 MSE |',
                '|---|---|---:|---:|---:|---:|---:|']
        for arm in arms:
            value=json.loads(Path(arm['training']).with_name('critic_summary.json').read_text())['metrics']
            keys=sorted((k for k in value['pre'] if k.startswith('phase/')),
                        key=lambda k:value['pre'][k]['mse'],reverse=True)[:3]
            for key in keys:
                before=value['pre'][key];after=value['post'][key]
                ev='未定義' if before['explained_variance'] is None else f"{before['explained_variance']:.3f}"
                lines.append(f"| {arm['seed']} / {arm['rollout']} | {key[6:]} | {before['samples']} | {before['return_variance']:.3f} | {ev} | {before['mse']:.3f} | {after['mse']:.3f} |")
    lines+=['','## 解讀限制','',
        '- 三個訓練種子與八個固定驗證案例僅是小型對照，不是收斂或泛化的證明。',
        '- 兩個 rollout 版本使用相同資料步數、相同父模型與 optimizer，更新頻率不同是本實驗的變因。',
        '- critic/pre 與 critic/post 使用同一批 GAE target；post 是訓練集擬合，不能當成未見資料預測能力。',
        '- 較長 rollout 會改變 target 與階段的混合分布；總 EV 上升可能只是回報變異變大，須同看分階段 MSE 與固定驗證。',
        '- critic_validation 使用完整終止回合的折扣報酬，不與 GAE target 混稱；BC 模式的 critic 是 PPO 的反事實診斷。',
        '- 回報變異近零時 explained variance 不記數值，另記 ev_defined；小樣本群組須同看 samples。',
        '- Gazebo 請求相同 WorldControl seed，仍不保證物理與渲染逐位元重現；未使用接觸感測器認證碰撞。']
    (root/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    if rows:
        with (root/'paired_baseline.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);report(p.parse_args().root)
