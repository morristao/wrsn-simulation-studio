# 2026-12-14 本機功能驗證

時間：Asia/Taipei。來源為 `2978dc29dc9a7d6f83e9c3bfab24cb854598a931`
加本次驗證前已有的未提交研究／監控／部署程式，以及本次修正。
本紀錄是軟體功能驗證，不是演算法效果或多充電器驗證。

## 專案來源與 GitHub 對應

`git reflog --date=iso` 記錄 2026-10-16 從本機
`/Users/morristao/MyCode/LP-BTS` clone，起點為
`0a5bd7b3472aa62f78fdcd05679a48e9fc754cb8`，隨後建立
`research/multi-charger` 分支與獨立專案說明。
既有 `docs/PROVENANCE.json` 記錄使用 `git clone --no-hardlinks` 並移除 origin。
本次檢查時沒有 Git remote。

GitHub `morristao/LP-BTS` 的 main 正好是上述來源 commit；其 pushed_at 為
2026-09-29T17:05:56Z。`SUPER_WRSN`、`WRSN_MultiMC`、`WRSN` 的
pushed_at 分別為 2026-08-07、2026-04-18、2026-02-20，且內容結構不同。
本機 SUPER_MULTI_WRSN 的新增功能尚未出現在這些遠端中。
不能只因名稱包含 WRSN 就覆蓋另一個歷史專案。

## 修正

1. `lpbts/simulation_search.py`：低溫度抽樣直接計算 `N ** (1 / temperature)`，
   在 visits=[2048,1024,0]、temperature=0.01 時產生 overflow／NaN，
   `np_rng.choice` 拋出 ValueError。改用 `(N / max(N)) ** (1 / temperature)`，
   數學分布相同且權重不超過 1；全零 visits 使用均勻分布。
   同時拒絕非有限 temperature 與 Dirichlet concentration。
   回歸測試涵蓋低溫度、零 visits、非法 temperature。
   此修正屬明確啟用的實驗搜尋，不替換 frozen release 搜尋或物理。
2. `scripts/init_monitor_db.py`：修正完成訊息把 schema 4 誤報成 3；
   加入 CLI 參數解析，`--help` 現在正常顯示說明並退出，不會嘗試 migration。
3. 新增 GitHub Actions 工作流程，啟動完整 Compose 平台並執行測試、
   持久化／重建與 Kafka 重送檢查。工作流程尚未在 GitHub 執行。

## 已完成檢查

- Python 3.11.16、macOS 15.7.9 arm64、numpy 2.2.6、torch 2.8.0、
  networkx 2.8.8、aiohttp 3.14.5、psycopg 3.3.9、psycopg_pool 3.3.3、
  confluent-kafka 2.16.2；`pip check` 通過。
- 完整 `python -m pytest -q`：**80 passed in 17.93s，無 skipped**。
  使用真實 PostgreSQL 17 及 Kafka 4.1.2，測試建立獨立 schema／topic，
  不重置既有正式資料。涵蓋 checkpoint hashes、world fingerprint、
  observer 開關前後決策／能量一致、API、佇列鎖與交易回滾、
  兩個獨立 Worker、真實模擬子程序、設定 CRUD、WebSocket 與 Kafka 去重。
- 啟動 Kafka 後的前一輪曾有一項 PostgreSQL statement timeout，結果為
  79 passed／1 failed；該項單獨重跑通過，隨後上述完整 80 項通過。
  沒有放寬 timeout 或刪除測試。
- `node tests/test_platform_ui.cjs` 通過：不確定送件保留相同 key、
  確認接受後清除 key、回放 seek／play／live、人工復原控制。
- 34 個 Python CLI 入口的 `--help` 已檢查；migration 的問題已修正後重驗。
- `scripts/check_compose.py` 通過：NGINX → API → PostgreSQL → 獨立 Worker
  → 真實 250 感測器模擬 → 完成快照，且送件冪等。
- `scripts/check_kafka_events.py` 通過：job
  `16ede396-c9c2-4818-9ba0-60bf32f11ffc`，觀察到同事件兩次傳送，
  application consumer 提交重送 offset 後統計維持 7，不重算。
  首次執行曾 HTTP timeout，重跑成功；保留兩次建立的展示任務。
- Compose YAML 驗證、工作流程 YAML 解析、`git diff --check` 通過。
  `.env`、執行結果、環境與本機叢集資料仍被 Git 忽略。

## 實際模擬

命令從 repository root 執行，使用 frozen policy／critic；產物保留在 Git 忽略的
`results/verification_20261214/`。檔案 hashes 見
[JSON 清單](runtime_verification_20261214.json)。

```bash
.venv/bin/python scripts/evaluate.py --world-seeds 603 --horizon 200 \
  --out results/verification_20261214 --keep-traces
.venv/bin/python scripts/evaluate.py --world-seeds 603 --edge-budget 64 \
  --out results/verification_20261214/full_horizon --keep-traces
```

| 條件 | 完成 | 決策數 | fallback | 存活比例 | Alive-AUC |
|---|---|---:|---:|---:|---:|
| 250 sensors、200 s、預算 2048 | 是 | 1 | 0 | 1.0 | 1.0 |
| 250 sensors、30,000 s、預算 64 | 是，209.1 秒壁鐘時間 | 81 | 0 | 0.448 | 0.7805733333332889 |

第二項使用較小預算，只證明完整 horizon 的資料生成、搜尋與模擬可以跑完，
不能拿這個單 seed 結果替代論文設定或 confirmatory bank 結果。

另以 seed 603、30 sensors、horizon=30000、預算 2048 做額外診斷，
在 observer 設 180 秒壁鐘時間上限後主動停止，沒有終局結果。
最後一筆定期輸出為 sim_time=21705.890635674983、174 次決策、179.67 秒。
約 sim_time=21667 後，模擬時間推進明顯變慢；這是需要後續分析的模型／規劃行為，
未據此更動 release 物理或宣稱所有情境都不會停滯。
診斷原始程式保留於上述結果目錄的 `small_world_diagnostic.py`。

## 驗證邊界

- 尚未實作多充電器，不能宣稱 Multi Charger 系統已完成。
- 未重訓或修改 frozen checkpoints；沒有重跑完整論文評估銀行。
- 瀏覽器 access host 不可用；HTTP 與 Node DOM 測試不等同實際點擊／視覺驗收。
- Docker 初次重建遇到磁碟僅剩 159 MiB 與映像匯入 I/O 錯誤。
  既有映像成功啟動核心與 events profile，資料卷保留；映像重建結果另記於 JSON。
  docker-container builder 的 Worker 匯入遲未完成，已停止；改用另一個 builder
  後需重下載依賴，於使用者要求先確認來源時停止，不能宣稱最新版映像重建已驗證。
- 全部現有測試通過不代表所有輸入與部署情境都沒有 bug。
- GitHub 目的地需依獨立專案與上游的關係確認；本紀錄不代表已 push 或更新遠端 main。
