# SUPER_MULTI_WRSN

以 LP-BTS 為起點的 Multi Charger WRSN 研究專案。

## 目前狀態

2026-10-16 建立獨立 Git repository；release 預設仍是原版單充電器 LP-BTS。
已新增明確啟用的單車候選壓縮／漸進開放實驗，未取代 release 預設。
尚未實作或驗證多充電器功能，不能將現有輸出當成 Multi Charger 結果。

- 起始來源：本機 `../LP-BTS`。
- 來源 commit：`0a5bd7b3472aa62f78fdcd05679a48e9fc754cb8`。
- 保留來源 Git 歷史、LICENSE、原始 simulator、LP-BTS 方法與 frozen checkpoints。
- Git objects 獨立複製，沒有使用 shared object store 或 alternates。
- 工作分支：`research/multi-charger`。
- 沒有設定 remote，也沒有推送到外部服務。
- 原有 SUPER_WRSN、V2 與 LP-BTS 均保持原樣。

原始安裝、評估與訓練說明見 [LP-BTS upstream README](docs/LP_BTS_UPSTREAM_README.md)。

## 功能驗證與持續整合

2026-12-14 的本機完整測試為 **80 passed、無 skipped**，包含真實 PostgreSQL、
獨立 API／雙 Worker、WebSocket、Kafka 重送去重，以及 frozen checkpoint／單車相容性。
250 感測器、seed 603 的 30,000 秒功能測試已完成（搜尋預算 64，非論文設定）。
修正自我對弈低溫度抽樣溢位，以及 migration 版本訊息與 `--help`。
驗證條件、環境限制及未解決項目見 [本機驗證紀錄](docs/runtime_verification_20261214.md)。

一般測試可執行 `.venv/bin/python -m pytest -q` 與 `node tests/test_platform_ui.cjs`。
要涵蓋真實資料庫及 Kafka，需額外設定 `TEST_DATABASE_URL` 與
`TEST_KAFKA_BOOTSTRAP_SERVERS`，否則相關測試會略過。
GitHub Actions 工作流程會啟動完整 Compose 平台，再執行回歸與端到端檢查；
本機通過不代表 GitHub 上的工作流程已經執行。

## 後續開發順序

1. 驗證原版 release checks，建立固定單台案例作為 regression baseline。
2. 定義多台共同時間軸、重疊充電、能量守恆、同時事件順序及返航規則。
3. 建立各自規劃、固定分區與預約協調的比較基準。
4. 擴充全體 charger 狀態、模型特徵、搜尋環境與訓練流程。
5. 比較固定每台資源與固定總資源兩種實驗條件。

## 單車候選壓縮第一輪

已完成 A（原版）、B（覆蓋集合壓縮）、C（漸進開放）、D（兩者結合）共24個完整episodes，
以及18個相同狀態的72次串行重播。每次決策使用2048 edge tokens，沿用frozen模型與原版物理。

- [比較分析與結果](docs/experiments/candidate_round1_report.md)
- [固定seeds、參數與重現契約](docs/experiments/candidate_round1_protocol.md)
- [精簡數值摘要](docs/experiments/candidate_round1_summary.json)

這是每種部署3個seeds的開發性實驗，未重訓、未使用confirmatory bank、未實作多車。
原始資料與環境保留在Git忽略的`results/candidate_round1/`及`.venv/`；Git僅保留程式、契約、摘要與產物hash。
重現時pilot請另指定輸出目錄；正式批次從全新目錄以8個workers建立，詳見比較報告的重現說明。

## 每次決策固定候選的研究原型

新增明確啟用的root pool：決策開始時選最多32個位置，整次PUCT共用，
執行一個動作後再重新選集合。取消逐節點抽樣；接收者及充電物理仍由當前狀態計算。
2026-10-18已完成首次selector訓練：20個情境、60筆狀態、120 epochs，
以及8個held-out相同狀態的32次搜尋比較。搜尋更省時、更深，但老師位置召回仍低；
尚未驗證訓練後模型的完整閉迴路存活率，release預設未替換。
詳見[首次訓練報告](docs/experiments/selector_pilot_report.md)、
[固定協定與預處理說明](docs/experiments/selector_pilot_protocol.md)，
以及[前期設計與研究來源](docs/experiments/root_pool_design.md)。

### 固定32與逐節點top‑8對照

2026-10-18完成原版、root32、node8三方法比較及18次全新串行同狀態重播。三個開發seeds中，node8為0/6完整episode，全部觸發「24次真實決策僅前進不超過30模擬秒」的實驗停滯保護；因此沒有node8終局存活率或alive-AUC。root32完成4/6，uniform三個完整配對的存活率比原版低6.00個百分點，clustered僅1個完整配對，不能據此判定優劣。

node8的同狀態搜尋比原版更深，但uniform平均17.46秒/決策（原版21.58秒），clustered平均42.45秒（原版28.92秒）；縮小候選未穩定減少耗時。六個node8停滯窗口都反覆選同一位置，接收者已近滿電且計畫移動為0，顯示目前selector與重規劃行為需要先修正。以上是小型開發性結果；停滯門檻是觀察前測後加入的實驗保護，不能解讀成方法永遠無法完成。

- [完整比較報告](docs/experiments/node8_comparison_report.md)
- [比較協定](docs/experiments/node8_comparison_protocol.md)
- [數值摘要與來源產物hash](docs/experiments/node8_comparison_summary.json)／[產物清單](docs/experiments/node8_comparison_artifacts.json)
- 圖表及逐episode原始資料位於Git忽略的`results/node8_comparison_v2/`。

原版release仍是預設方法；此結果不支持將root32或node8替換為預設。

### node8 近滿電重複服務診斷

後續用uniform 701與clustered 900兩個原停滯案例，測試平均受電者電量≥99%且預估總補能低於1、5、10 J時排除候選。三個門檻都在兩例中推進越過原停滯時間；原版 prefix 最後24次都重選同一位置。5與10 J在兩例選出相同路線，沒有證據支持使用更高門檻。根節點紀錄確認排除位置包含即將重複選取的低收益位置。這是兩個短程案例，不代表終局存活或普遍改善；原版預設保持不變。

- [診斷方法與結果](docs/experiments/stagnation_diagnosis.md)
- [精簡數值摘要與artifact hashes](docs/experiments/stagnation_diagnosis_summary.json)
- 完整 traces 與可重現輸出保留在Git忽略的`results/stagnation_diagnosis_v2/`。

再用兩個未參與門檻挑選的新seed做配對短程驗證：原node8在uniform 703與clustered 903分別於1051秒、2502秒觸發「連續5次同動作、總推進≤5秒」診斷早停；5 J過濾版分別推進至1347秒與2877秒，沒有觸發重複迴圈。兩對在各自停止時存活比例相同。這仍不是完整episode或終局存活比較，過濾條件尚不應成為release預設。

- [新seed診斷摘要、初始狀態及結果hash](docs/experiments/stagnation_generalization_summary.json)
- 完整trace與references位於Git忽略的`results/stagnation_generalization/`。

## 本機 WebSocket 即時監控

新增可選的唯讀監控入口，顯示感測器、充電車、模擬時間與存活比例抽樣曲線；
支援自動重連及最終快照同步，沿用單充電器物理與 frozen LP-BTS。

```bash
.venv/bin/python -m pip install -r requirements-monitor.txt
.venv/bin/python scripts/monitor.py
```

開啟 http://127.0.0.1:8765 。Ctrl+C 關閉服務與模擬子程序。
此入口不寫入正式評估 JSON；正式結果仍使用 `scripts/evaluate.py`。
操作方式、架構設計、訊息契約與學習順序見 [WebSocket 監控說明](docs/websocket_monitor.md)。

## PostgreSQL 與設定 CRUD

監控頁現可選用 PostgreSQL 保存模擬設定，提供新增、列表／單筆查詢、修改、刪除，
以及版本衝突保護。透過 `--config-id` 載入下次執行的設定；不會改動執行中的模擬。
正式評估 JSON 與最新快照記憶體快取維持原本用途。

安裝、Docker Compose、migration、API、資料表與逐層概念解說，見
[PostgreSQL 設定管理學習指南](docs/postgresql_settings.md)。未設定 `DATABASE_URL` 時，
原有監控仍可執行，設定 API 回覆 503。

## 交易與獨立任務 Worker

從實際程式理解設計優缺點、現有保證與故障邊界，見
[任務平台架構檢視與學習路線](docs/architecture_review.md)。

新增可選的 PostgreSQL 任務佇列：API 提交任務後回覆 202，獨立 Worker 用
`FOR UPDATE SKIP LOCKED` 領取，不會重複領取同一筆已提交的任務。
支援冪等送件、狀態機、成功／失敗結果保存；沿用單車模擬，不改 release 預設。

```bash
.venv/bin/python scripts/init_monitor_db.py  # DATABASE_URL，升級至最新 schema
.venv/bin/python scripts/task_api.py         # 獨立終端機，127.0.0.1:8766
.venv/bin/python scripts/task_worker.py      # 可在兩個終端機各開一份
```

完整操作、ACID／交易／鎖／競爭條件／狀態機解說與故障復原邊界，見
[交易與 Worker 學習指南](docs/transaction_workers.md)。

## Docker Compose：前端、API、Worker、DB

首次複製 `.env.example` 為 `.env` 並設定本機密碼（已有 `.env` 請沿用），之後：

```bash
docker compose up -d --build --wait
```

開啟 http://127.0.0.1:8080 ，可保存設定、提交短程任務、查詢狀態與結果。
資料庫 migration 自動執行；PostgreSQL 使用具名 Volume，重建容器仍保留資料。
一般停止用 `docker compose down`，不要加會刪資料卷的 `-v`。
此入口已整合設定 CRUD、獨立 Worker 的抽樣地圖快照、播放回放、歷史結果及人工復原。
最新資料流、復原操作、Kafka profile 與映像拆分見 [整合平台操作](docs/platform_operations.md)。
原 WebSocket 入口保留為參考工具，使用任務平台不必另開。

完整架構、六個 Docker 核心概念、設定、故障邊界與重建驗證，見
[Docker Compose 學習指南](docs/docker_compose.md)。

## 本機 Kubernetes 部署

沿用前端、API、Worker、PostgreSQL，新增獨立 kind 教學部署：API 兩副本、Service、
ConfigMap／Secret、啟動與健康檢查、PostgreSQL PVC，並提供 Pod 補回及更新／回滾驗證。

```bash
python3 scripts/k8s_local.py up                 # 需要 Docker、kubectl、kind
python3 scripts/k8s_local.py port-forward       # 開啟 http://127.0.0.1:18080
```

完整啟動、核心概念、故障與資料保存邊界，以及實測流程見
[本機 Kubernetes 學習指南](docs/kubernetes_local.md)。

## Kafka 任務事件與獨立統計 Consumer

任務結束時，在同一 PostgreSQL 交易保存結果與 outbox；獨立 producer 送至 Kafka，
獨立 consumer 以唯一事件 ID 去重並更新成功／失敗統計，DB 提交後才提交 offset。
支援事件重送與消費程序重啟，任務中心可查待發布、待統計數量；schema 3 也補建歷史終態事件。

```bash
docker compose --profile events up -d --build --wait
curl http://127.0.0.1:8080/api/jobs/statistics
```

架構、七個 Kafka 核心概念、交易與故障設計、操作及測試見
[Kafka 任務事件學習指南](docs/kafka_task_events.md)。Kafka 部署目前採用本機 Compose。
