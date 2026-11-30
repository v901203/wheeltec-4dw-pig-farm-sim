# 2026-11-19 隔夜接續訓練

使用者允許對照完成後繼續訓練，隔天收成果。預設截止為
2026-11-20 08:00（Asia/Taipei），接近截止時預留最後驗證與保存時間。
目前段落如遇延遲仍會先安全完成，不能保證準點到秒。

- 管理入口：`train_residual_overnight.py`。
- 輸出：`logs/residual_phase/20261119/overnight_01/`。
- 等待 `critic_experiments_01/progress.json` 為 complete，再取得 domain47 獨占鎖。
- 如果上游對照失敗，記錄錯誤並停止，不使用未完成結果默默挑模型。
- 對照三個種子的平均結果。只有 256 步 rollout 的成功率不下降、
  平均出彎偏差改善至少 0.5 cm、投影比例增加不超過 5 個百分點，才採 256；
  否則維持 64。此為保守的試驗選擇，不代表統計顯著或收斂。
- 從選定 rollout 的已驗證模型與原父模型之中，按成功率、停穩率與偏差挑初始 checkpoint。
- 每新增 1024 步完成一個段落，最多新增 32768 步；每 2048 步與最後收尾時做八案例驗證。
- 每段仍記錄 critic 更新前／後的分任務、分階段誤差與原始陣列，並保留 checkpoint。
- TensorBoard：`http://127.0.0.1:6007`，篩選 `overnight_01/`。
- `progress.json` 記錄狀態、最新模型、最佳已驗證模型、子程序、日誌及選擇依據。
  `RESULTS.md` 在開始接續後及結束時更新。
- 保留舊模型、凍結 BC、安全護欄；不部署到實車，不因 reward 平穩就宣稱收斂。
- 通訊故障最多每段重試一次、全輪最多三次；僅從有效 optimizer 保存點開始新回合。
  任一子工作最多一小時，磁碟保留至少 2 GiB。

此工作以 `systemd-inhibit --what=sleep --mode=block` 包裝，防止自動休眠；
不會阻止斷電、關機或使用者強制停止。工作結束後自動釋放防休眠鎖。

明早主要收取：對照實驗 RESULTS.md、隔夜 RESULTS.md、最佳模型所在資料夾
（residual_ppo.zip + training.json）、TensorBoard 事件及原始驗證 JSON。
八個固定案例仍屬 validation；未見條件與實車能力需另外驗證。
