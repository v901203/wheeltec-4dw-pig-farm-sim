# 使用者的訓練紀錄要求

使用者於 2026-11-18 要求：之後所有模型訓練都必須使用 TensorBoard 記錄。

- 新的 BC、PPO、Transformer 等訓練，啟動前就接上即時 TensorBoard，另保留 CSV/JSON 與 checkpoint。
- 訓練與驗證分開，正確標示步數／epoch；結束或中斷時 flush。事後匯入舊日誌標為 historical_import，不補造缺失數值。
- 不為了加入紀錄破壞既有模型的來源雜湊契約。自訂 BC 可使用 `rl_junction/train_with_tensorboard.py`，PPO 使用包含 tensorboard 的 SB3 logger。
- 詳細路口訓練指引見 `rl_junction/AGENTS.md`。

# 實驗完成後的檢查與接續

- Gazebo 測試、模型訓練、結果查詢、修正與接續工作，使用專案技能 [robot-experiment-cycle](skills/robot-experiment-cycle/SKILL.md)。
- 新實驗啟動時接上 `rl_junction/experiment_review.py run` 或 `watch`，結束後產生 `postrun_review/`，不要等使用者再次問進度才檢查。
- 技能協助判讀與執行；一般監看腳本只產生報告。選配 `wake_experiment_ai.py` 在明確取得本機資料送 OpenAI 分析的授權後，可於完成時啟動一次唯讀 Codex 分析並保存 `ai_review/`；不會自動修改或訓練。無人值守的接續必須在啟動前寫入明確的門檻、步數／時間與恢復上限。
- 已授權範圍內繼續必要的診斷、最小修正與重測；保留失敗資料。門檻失敗或結果矛盾時先診斷，不放寬門檻、不自動延長訓練、不開啟封存測試集。

- 2026-11-30 使用者授權有上限的自動執行迴圈：`run_bounded_experiment_cycle.py`。最多兩輪，每次接續2,048步、總4,096步／兩小時；AI只能選固定動作目錄，獨立門檻決定可否訓練與保留候選。詳見技能。原本單次 `wake_experiment_ai.py` 仍然只有分析權限。
