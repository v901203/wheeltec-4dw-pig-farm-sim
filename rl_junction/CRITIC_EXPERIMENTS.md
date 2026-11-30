# Critic 診斷與獨立 rollout 對照

使用者於 2026-11-19 要求檢查回報變異、價值預測誤差，對照純 BC 與 BC＋PPO，
並獨立比較 64／256 步 rollout。既有模型與 reward 不修改。

## 實驗流程

入口 `run_critic_experiments.py` 使用 domain 47 的同一把獨占鎖，等待
原本 supervisor 完成當前 chunk 與最後驗證後，再接管物理世界。
全部工作串行；每個階段重建獨立物理場景，避免繼承輪胎、接觸及求解器狀態。

輸出：`logs/residual_phase/20261119/critic_experiments_01/`。
`progress.json` 提供等待／執行／完成／失敗狀態、子程序、已完成階段與檔案位置。
`RESULTS.md` 在基準及各組實驗完成後更新；僅報告完成的資料。

1. 相同八個固定 validation 案例，先對照凍結 BC 與原本 17920 步 PPO。
   純 BC 指 PPO 殘差為零；兩組仍有相同的 FSM 與外部安全保護。
2. 從相同 17920 步 policy/value/optimizer 出發，訓練種子 41、42、43，
   各比較 rollout=64 與 256，兩者均額外訓練 2048 步。
   batch_size、n_epochs、learning_rate、gamma、GAE、網路及 reward 都沿用父模型。
3. 每個實驗模型使用相同八個案例驗證。比較成功率、出彎偏差、時間、
   指令投影及 FSM 接管率，保存各案例配對差值。

種子控制 Python／NumPy／Torch／初始條件；另外透過 WorldControl 請求 Gazebo seed。
原生模擬器控制回應不等於物理與渲染逐位元可重現，三個種子亦不足以證明泛化收斂。
每種子以不同次序安排 64／256，降低執行順序影響。

## Critic 的兩種目標

`train_residual_diagnostics.py` 不改原本正式訓練入口。每次 PPO 更新記錄：

- 同一批 GAE bootstrapped return target 的 mean、variance。
- 更新前及更新後的 value prediction mean、variance。
- bias、MAE、MSE、error variance、explained variance、樣本數。
- global、task、phase、task×phase 四層分組。

數值在 `critic.jsonl`、`critic_arrays/update_*.npz` 與 TensorBoard。
NPZ 保存當時 observations／targets／更新前後 predictions／labels，方便重算。
`critic_summary.json` 保存跨更新合併統計；不是未見資料驗證。
近零 return variance 的 EV 標為未定義，不製造零值。

`evaluate_residual_comparison.py` 則在完整終止回合中計算實際折扣 reward sum，
不以 critic bootstrap，單獨記為 `critic_validation`。250 步截斷的回合不列入
此 critic 誤差統計，但仍列為任務驗證結果。BC 組使用的 PPO critic 只是
反事實診斷，不參與 BC 動作決策。

較長 rollout 會改變 return 與階段混合的分布；全體 EV 升高可能只是分母變大。
須同看分階段 MSE、bias、return variance 及固定 validation，不能只比較總 EV。

## TensorBoard

沿用 `http://127.0.0.1:6007`，runs 包含 `critic_experiments_01/`。

可搜尋：

```text
critic/pre/global/return_variance
critic/pre/global/mse
critic/post/global/mse
critic/pre/phase/TURN_LEFT/explained_variance
critic/pre/task_phase/RIGHT_ENTER/TURN_LEFT/mse
critic_validation/global/mse
comparison/
```

256 步版本的保存點只能在完成一次 optimizer 更新後產生，因此至少間隔
256 步；不會在半個 rollout 時把未更新資料誤稱為已學到的模型。
原本正式訓練的 64 步版本保留每 128 步保存的設定。

每個子工作最多一小時，已識別通訊錯誤最多重試一次、整輪最多三次。
訓練失敗的實驗臂放棄，從相同父模型、相同種子重做，保留失敗目錄。
未把部分失敗臂接續後與另一組宣稱為完全相同的 2048 步資料預算。

離線測試：

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m unittest discover \
  -s rl_junction/tests -p test_critic_diagnostics.py -v
```
