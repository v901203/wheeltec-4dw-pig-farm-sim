# 路口機器學習實驗

新的模型訓練一律記錄 TensorBoard；操作與 checkpoint 接續見 [TENSORBOARD.md](TENSORBOARD.md)。

目標是混合導航：長距離直線由傳統控制處理，模型從路口減速開始，
自主完成左轉、右轉或倒退穿越，進入正確走道後再交回直線控制。
目前主要開發 **連續路口控制模式**，尚未完成 Gazebo 閉迴路驗證與實車部署。

## 自動檢查與有上限的 AI 實驗迴圈

2026-11-30 新增的流程為：

**完成 → 本機完整性檢查 → Codex AI 分析 → 選擇一項修改或接續訓練 → 固定案例驗證 → 再決定**。

### 元件分工

| 元件 | 責任 |
| --- | --- |
| [robot-experiment-cycle Skill](../skills/robot-experiment-cycle/SKILL.md) | 分析原則、實驗規則、保留數據與停止條件；本身不會常駐執行 |
| [experiment_review.py](experiment_review.py) | 本機檢查完成次數、數值、停車狀態、來源雜湊與 TensorBoard，保存檢查報告 |
| 本機已登入的 Codex CLI | 透過 `codex exec` 啟動獨立唯讀 AI 任務，沿用既有模型設定，輸出 JSON 決策 |
| [wake_experiment_ai.py](wake_experiment_ai.py) | 實驗結束後只喚醒一次 AI，分析並提出建議，不執行建議 |
| [run_bounded_experiment_cycle.py](run_bounded_experiment_cycle.py) | 限制 AI 可選的動作、檢查門檻與預算、執行測試或短程訓練，再驗證結果 |

背景 Codex 讀取 Skill、實驗協定與紀錄取得上下文，**不會自動取得這個聊天的完整歷史**。
AI 不能直接執行修改或訓練；Python 控制程式會拒絕不在允許範圍或未通過門檻的決策。
使用背景 AI 前須取得該批本機資料送往 OpenAI 分析的授權；帳密、權重內容與封存測試資料不提供給 AI。
本機訓練程式可載入協定中已固定雜湊的模型權重。

### 目前可自動執行的範圍

這版是**既有 seed22 original8192 checkpoint** 的獨立開發流程，使用兩個固定右支線返回案例做診斷，
以及原有八個 validation 案例做訓練前後比較。輸入位置由 `default_plan()` 固定，需具備本機既有實驗檔案，
不能只複製腳本到空目錄就重現，也不能直接視為通用訓練器。
原本 ABCD 論文實驗及舊模型保留；此流程不開啟封存測試集、不自動部署實車。

| AI 動作 | 實際執行 |
| --- | --- |
| `stop` | 停止並保存理由 |
| `diagnostic_retest` | 兩個右支線返回案例，各重複三次；每回合重新建立相同種子的場景，維持原 reset 與安全設定 |
| `continue_ppo` | 從已確認的 optimizer boundary 接續 2,048 步，保留架構、獎勵與安全設定 |
| `enable_credit_mask` | 唯一已支援的模型修改：啟用既有 `CreditPolicy` 動作遮罩，再訓練 2,048 步；不改環境、獎勵或 BC |

不接受 AI 產生的任意 shell 指令或程式 patch。其他架構、獎勵或程式修改需要另建並測試動作，不能由自由文字直接執行。

### 執行上限與驗證門檻

- 最多 **兩輪動作**，每輪訓練 2,048 步，總計最多 4,096 個新 PPO 步；診斷也計入一輪。
- 整個流程最多兩小時，每次 AI 決策最多 15 分鐘，單個工作程序最多 40 分鐘；至少保留 6 GB 磁碟空間。
- 不自動重試基礎設施錯誤。訓練步數在啟動前先計入預算，失敗不會自動補跑整輪。
- 訓練前，相同 frozen 模型的每個診斷案例需至少三次重複，全部成功並確認停車；每案例出口偏差樣本標準差 ≤ 0.005 m、運動時間變異係數 ≤ 0.10。
- 每次訓練前後，對 parent 與 candidate 重新執行相同八個 validation 案例。必須全部成功並停穩、平均出口偏差改善至少 0.002 m、各任務平均偏差退步不超過 0.005 m、總運動時間比 ≤ 1.10、平均 FSM 接管比例增加 ≤ 0.01，才接受候選並允許下一輪決策。
- 重複性仍不穩定、驗證沒有改善或資料異常，就停止。候選與失敗資料保留；接受候選只供本次開發流程接續，不會取代實車或論文模型。

以上是預先固定的工程篩選條件，不是統計顯著性或收斂證明。物理重複不能當作獨立訓練種子；
不得為通過測試而放寬門檻。所有訓練都在第一個更新前接上 TensorBoard，另存 CSV／JSON／checkpoint，退出時 flush。

### 啟動與查看

僅在沒有其他 domain47 實驗執行時啟動。程式會取得 `/tmp/4wd_residual_training47.lock`，
使用 ROS domain47／Gazebo partition `4wd_env_47`，不會接管其他實驗或實車控制器。
每次指定新的輸出目錄；以下是會實際執行診斷、並可能訓練的受限流程：

```bash
cd /home/an/Desktop/4wd
source /opt/ros/humble/setup.bash
export ROS_DOMAIN_ID=47 IGN_PARTITION=4wd_env_47 GZ_PARTITION=4wd_env_47
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
run_dir="logs/residual_phase/$(date +%Y%m%d)/bounded_cycle_$(date +%H%M%S)"
/usr/bin/python3 rl_junction/run_bounded_experiment_cycle.py \
  --output "$run_dir" --allow-bounded-actions
```

前景執行時需保留終端。長時間背景執行應保留啟動 PID、console log，並避免電腦休眠；
本機實驗使用 `systemd-inhibit` 配合獨立程序啟動，不會因 Skill 已安裝就自動監看所有新實驗。
每個新實驗都要在啟動時接上對應流程。

只做本機檢查，不呼叫 AI：

```bash
/usr/bin/python3 rl_junction/experiment_review.py audit --run "$run_dir"
```

若只要在既有實驗完成後喚醒 AI 提出建議，使用以下入口；這個模式沒有後續執行權限：

```bash
/usr/bin/python3 rl_junction/wake_experiment_ai.py \
  --run "$run_dir" --allow-ai-analysis --max-wait-hours 2 --ai-timeout 900
```

查看該實驗的 TensorBoard（可在另一終端指定同一個 `run_dir`）：

```bash
/usr/bin/python3 -m tensorboard.main --logdir "$run_dir" --port 6018 --host 127.0.0.1
```

以上 `run_dir` 代表實際實驗目錄；若換終端需重新設定。現有 AI 提示詞的資料授權範圍綁定目前兩輪診斷，
新資料來源必須先明確指定授權範圍並調整流程，不能僅加上旗標就擴大資料讀取。

| 輸出 | 用途 |
| --- | --- |
| `protocol.json`、`source_snapshot/` | 固定案例、來源雜湊、動作範圍、門檻與預算 |
| `progress.json` | 當前階段、動作輪數、已計入的訓練步數與停止原因 |
| `round_N_ai/decision.json` | AI 選擇的固定動作、理由與引用證據 |
| `round_N_ai/events.jsonl`、`stderr.log` | Codex 執行及錯誤紀錄 |
| `round_N_repeatability.json` | 診斷結果與重複性門檻 |
| `round_N_validation_gate.json` | parent／candidate 比較及各項通過條件 |
| 各階段的 `rollout/`、`metrics/`、`final/` | 物理與控制紀錄、訓練數據及候選 checkpoint |
| `tensorboard/`、各階段的 TensorBoard event 檔 | 分開記錄流程、訓練與驗證；可用整個實驗目錄作 logdir |
| `results.json`、`summary.txt` | 流程結束狀態、每輪動作及原因 |
| `postrun_review/` | 另外接上 reviewer 時的本機完整性檢查報告 |
| `ai_review/analysis.json`、`analysis.txt` | 僅分析模式 `wake_experiment_ai.py` 的建議，不代表已執行 |

結果是本機檔案，不會直接推送回聊天視窗。門檻未過而正常停止是有效結果，不代表程序崩潰。

## 目前入口

新版右先左後巡邏的 **轉彎 BC＋直線 FSM** 起始實驗，見 [TURN_ONLY_BC.md](TURN_ONLY_BC.md)。它使用獨立模型契約與入口，與下列舊三任務的連續路口實驗分開。

多樣化示範的轉彎 BC 重訓與新舊模型同情境比較，見 [DIVERSE_TURN_BC.md](DIVERSE_TURN_BC.md)。

新增修正示範與完整轉彎雙動作 BC 的獨立對照，見 [FULL_JUNCTION_BC.md](FULL_JUNCTION_BC.md)；直線 FSM 與外部安全保留。

針對提前轉向、出彎偏離與近零速度卡點的階段條件版本，見 [PHASE_JUNCTION_BC.md](PHASE_JUNCTION_BC.md)；保留先前失敗版本與對照紀錄。

下一版完整路口模型的多樣化實體模擬示範，見 [ROUGH_DEMOS.md](ROUGH_DEMOS.md)；使用新的四任務、159 維觀測與雙動作資料，保留目前轉彎模型。

| 用途 | 程式／說明 |
| --- | --- |
| 新模式架構、操作、相容性限制 | [連續控制說明](CONTINUOUS_CONTROL.md) |
| 新模式離線 BC 轉換／短輪 PPO | `continuous_train.py` |
| 新模式模擬環境 | `continuous_env.py` |
| 新模式觀察轉換／模型版本檢查 | `continuous_common.py` |
| 從專案根目錄啟動短輪訓練 | `bash scripts/train_continuous_junction.sh` |
| 開啟原豬舍地圖的獨立訓練環境 | `bash scripts/launch_rl_junction.sh --gui` |
| TensorBoard 資料轉換與進度查看 | `view_training.py` |
| 定期驗證、最佳模型、分段保存 | `training_checkpoints.py` |

模型輸入不使用影像或世界座標；雷達、速度、任務與局部幾何提供觀察。
安全檢查和最終走道交接判斷保留。新模式取消路口內強制置中／轉彎的 FSM 關卡。

不要同時啟動多個控制器。切換實驗前，先停止舊訓練，讓其送零速度並退出。
初始 BC 驗證、訓練步數和導航成功率是不同指標；起始驗證期間 PPO 步數可能仍為 0。

## 仍保留的共用與比較程式

這些不是過期垃圾，尚有資料、測試或新模式依賴：

- `gazebo_env.py`、`tasks.py`、`prepare_scene.py`：Gazebo 通訊、地圖及計分幾何。
- `learning_common.py`、`policy_features.py`：歷史觀察與 MLP 支援。
- `fsm_teacher.py`、`junction_env.py`、`policy_context.py`：原始示範與新模式接手前的巡航／幾何取得。
- `collect_demos.py`、`dataset.py`、`train_bc.py`、`behavior_policy.py`：示範、資料檢查、BC／DAgger。
- `train.py`、`phase_training.py`、`evaluate.py`：原 FSM 分階段混合模式的比較基準。
- `geometry_recording.py`、`assess_geometry.py`：幾何診斷與原模式啟動門檻。
- `upgrade_demos.py`、`transfer_checkpoint.py`、`recovery.py`、`pipeline.py`：資料移轉、恢復示範與舊流程支援。
- `tests/`：學習模組測試。

新舊模式使用不同模型 contract，不能互相直接載入；BC 需明確轉換後才能用於新模式。

## 資料位置

| 目錄 | 用途 |
| --- | --- |
| `logs/rl_junction_continuous/` | 目前新模式 BC、驗證、PPO |
| `logs/rl_junction_ppo_improved/` | 已中斷的階段式改善實驗 |
| `logs/rl_junction_ppo_100k/` | 十萬步退化對照、曲線與最終模型 |
| `logs/rl_junction_geometry_work/` | 示範切分依賴、BC、早期 PPO 與幾何證據 |
| `logs/rl_junction_ppo_continuation/` | 接續 PPO 與幾何評估報告 |

歷史資料含來源雜湊與切分引用，尚未搬動或刪除，避免破壞重現與模型比較。

## 歷史紀錄

- [原分階段混合模式完整操作](docs/history/HYBRID_WORKFLOW.md)
- [十萬步退化診斷與階段式改善](docs/history/PPO_REGRESSION.md)
- [幾何修正與 PPO](docs/history/GEOMETRY_AND_PPO.md)
- [接續訓練與 TensorBoard](docs/history/PPO_CONTINUATION.md)
- [BC 改善](docs/history/BC_IMPROVEMENT.md)
- [恢復示範／DAgger](docs/history/RECOVERY_BC.md)
- [早期驗證](docs/history/VERIFICATION.md)、[v6 驗證](docs/history/V6_VERIFICATION.md)
- [此次整理內容](docs/CLEANUP.md)

- [停止後牆面恢復與左轉修正](PHASE_RECOVERY.md)

- [凍結 BC＋有界 residual PPO：示範、訓練與物理擾動比較](RESIDUAL_PHASE.md)
