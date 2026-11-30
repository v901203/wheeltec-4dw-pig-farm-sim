# TensorBoard 與接續訓練

使用者要求：之後所有訓練都記錄 TensorBoard。專案根目錄及本目錄的 AGENTS.md 已保留這個偏好。

## 查看目前資料

本機 `http://127.0.0.1:6006` 已提供這輪歷史匯入的資料；選擇名稱含 `historical_import/ppo_512` 的 run。來源為原 console、Monitor CSV 與 checkpoint，不是當時即時記錄。512 步只有三個完整回合；最後一批 optimizer 更新沒有原始 loss 日誌，未補造。

圖表與 CSV 在 `logs/residual_phase/20261117/training_curves/`。啟動自己的總覽可用 `python3 -m tensorboard.main --logdir logs --host 127.0.0.1 --port 6006 --load_fast=false`；同一 port 只啟動一個 server。

## 新的 BC

不改動舊訓練器的來源雜湊契約，改以 live mirror 入口啟動：

```bash
python3 rl_junction/train_with_tensorboard.py --script phase_junction_bc.py -- \
  --source logs/residual_phase/20261117/clean_base \
  --source logs/residual_phase/20261117/clean_fsm \
  --output logs/residual_phase/NEW_RUN/bc --epochs 400
```

每種子產生 `seed_N/tensorboard/`。按原 trainer 的 metrics 輸出頻率記錄 epoch、train／validation MSE；不虛構未輸出的 epoch 指標。此 wrapper 也支援用 pathlib 寫出的 metrics.csv。

## PPO 與接續

`train_residual_phase.py`、`train.py`、`continuous_train.py` 的新訓練會保留 TensorBoard、CSV 與 JSON。訓練入口未加 `--resume` 代表新建 PPO；BC 仍讀取指定權重。

接續 residual PPO 範例（以下是操作說明，尚未啟動新一輪長訓練）：

```bash
source /opt/ros/humble/setup.bash
export ROS_DOMAIN_ID=47 ROS_LOCALHOST_ONLY=1 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export IGN_PARTITION=4wd_env_47 GZ_PARTITION=4wd_env_47
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 rl_junction/train_residual_phase.py \
  --bc logs/residual_phase/20261117/bc/model.pt \
  --resume logs/residual_phase/20261117/ppo/residual_ppo.zip \
  --output logs/residual_phase/20261118/continued_01 \
  --steps 1024 --seed 18
```

需先備妥相同隔離 Gazebo 與橋接，且沒有其他速度發布器、不要按 GUI play。此指令會載入 PPO policy／value 與 optimizer 狀態，凍結同一個 BC，以新回合收集額外 1024 步，總步數由 512 累計到 1536。新 run 的 `metrics/` 會寫 TensorBoard；沿用全域步數，不覆寫舊 run。

物理模擬、回合歷史與隨機數從新回合開始，因此是模型與 optimizer 的接續，不是逐位元重播中斷當下。不同 BC、不同 residual 上限、metadata 不符或重用輸出目錄會拒絕。

下一輪模型仍應經獨立 validation 選擇與未見測試比較；目前接續入口不自動宣稱訓練已收斂，也不自動部署或取消安全檢查。

## 2026-11-19 數小時接續流程

使用者已允許數小時訓練。此次流程輸出於
`logs/residual_phase/20261119/continued_01/`，即時 TensorBoard：
`http://127.0.0.1:6007`（6006 保留舊的歷史匯入）。

`continue_residual_training.py` 先對原始 512 步模型建立八案例驗證基準，
再每 1024 步載入上一份 policy/value/optimizer 接續訓練並保留 checkpoint。
每增加 2048 步及工作結束時，以相同八個固定 validation 案例評估。
四種任務各兩例，無中途人工故障注入；驗證不更新梯度，不混入訓練回放，
亦不使用原本 paired_v2 的 test 案例挑選模型。

本輪軟時間預算四小時、額外步數上限 16384；在段落間檢查預算，
已開始的段落與最終驗證會安全完成，因此實際結束可能晚於四小時。
原 checkpoint、凍結 BC 及外部安全保護不變，訓練結束不會部署至實車。

進度檔 `progress.json` 提供 phase、child_pid、child_log、latest_checkpoint、
best_checkpoint 與驗證摘要。`latest_checkpoint` 是最近完成的訓練段落；
`best_checkpoint` 僅在驗證過的模型中依成功率、停穩率、出彎偏差排序。
當前尚未完成的段落發生意外中斷時，使用最近完成的 checkpoint。

TensorBoard 中訓練 `metrics/` 記錄 SB3 loss/reward 與實測安全護欄、
FSM 接管及回合成功率；驗證 `validation/*/tensorboard/` 獨立記錄。
驗證 reward 不參與更新；退出位置來自特權世界座標，僅供評估。

至少新增 8192 步且最近五次驗證成功率均 ≥90%、均停穩、無障礙阻擋，
同時出彎偏差的跨次範圍 <1 cm、FSM 接管率範圍 <2 個百分點時，
會標記 `validation_plateau_candidate` 並停止。本條件僅是小型固定驗證集的
平台期候選，不能當作泛化能力、碰撞安全或統計收斂的證明。

需要現有 domain47/partition4wd_env_47 物理世界與橋接；不要按 GUI Play。
停止時對 progress.json 的 supervisor pid 送 SIGTERM，會在當前段落完成後
保存並做最後驗證；勿對所有 Python 或 Gazebo 程序使用廣泛終止命令。

## 2026-11-19 逾時修復與繼續

`continued_01` 在約 2 小時 57 分鐘後發生 Gazebo control 服務逾時；
最後完整保存為 11776 步，失敗段落沒有完成的 optimizer 狀態不可補造。
診斷時原生 Gazebo 與 ROS 控制服務皆可正常回應，未發現中斷附近的
休眠／OOM／GPU 重置紀錄，因此未確認這次瞬時逾時的根因。

修復採恢復機制而非盲目重送物理步進：

- 每 128 步在 optimizer 更新完成後、下一個 rollout 開始前保存
  policy/value/optimizer。位置為各 chunk 的 `checkpoints/step_*/`。
  `complete=true` 表示保存點完整，`chunk_complete=false` 明示整段尚未完成。
- 只有已識別的通訊逾時／感測同步錯誤可觸發恢復。舊回合放棄，
  重建本實驗管理的 Gazebo 世界，再從最後有效保存點開始新回合。
- 每個工作最多重試兩次，整輪最多三次恢復；模型、BC 不符等錯誤直接停止。
  每次嘗試使用獨立目錄與日誌，失敗紀錄不覆寫。

`continued_02` 從 11776 步接續、略過前置基準驗證，直接開始訓練；
仍每新增 2048 步做八案例驗證。新一輪最多約四小時／新增 16384 步，
並保留平台期候選檢查。前輪最佳已驗證 10752 步模型仍保留，未部署。
TensorBoard 沿用 `http://127.0.0.1:6007`，新 runs 位於 `continued_02/`。
