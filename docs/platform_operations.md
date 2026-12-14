# 整合任務平台：操作、復原與部署

2026-12-06，Asia/Taipei。沿用單車物理與 frozen checkpoints；平台只做模型推論，不線上訓練。

## 啟動與最新使用流程

已有 `.env` 時沿用；首次才參考 `.env.example` 設定本機密碼。

```bash
# 日常核心服務：前端、API、Worker、DB，加上一次性 migration。
docker compose up -d --build --wait
# 選配 Kafka、topic 初始化、事件 Producer、統計 Consumer。
docker compose --profile events up -d --build --wait
# 停止事件服務；保留 DB、任務處理與 Kafka volume。
docker compose --profile events stop event-producer statistics-consumer kafka
```

Profile 決定本次要啟動哪些服務，不會自動停止上一次已開的 Kafka。
原本的 Volume 名稱、DB 主版本與 `.env` 不變，升級 migration 至 4；啟動前請讓舊 Worker 完成工作，
並停止舊版 API／Worker／事件程序後再更新，避免舊程序因 schema 版本檢查退出。
一般停止用 `docker compose --profile events down`，不要加刪除資料卷的 `-v`。

開啟 <http://127.0.0.1:8080>：

1. 載入／新增／修改設定，或直接編輯表單；保存設定與提交任務是兩個操作。
2. 點「提交模擬任務」。API 提交 DB 後回 202，頁面選取新 job ID。
3. Worker 從 jobs 領取、提交 running，再啟動模擬；父程序最多每秒保存一筆收到的畫面，並保存終態快照。
4. 頁面每兩秒同步狀態與新增快照。地圖、感測器電量、車輛與抽樣曲線沿用原監控呈現。
5. 點歷史任務、拖曳滑桿或播放回放；「跟隨最新快照」回到即時模式。可下載抽樣回放 JSON。
6. 完成結果與 outbox 事件在同一 DB 交易提交。Kafka 啟用後 Producer 補送，Consumer 去重並更新統計。

DB 任務數與事件投影分開顯示：未開 Kafka 時，任務照常完成，待發布／待統計量會增加。
再次開啟 events profile 後補送；不是任務失敗，也不是已統計成功。
相同分頁的未確認送件 key 存在 sessionStorage；成功回應後清除，避免網路回覆遺失／重整造成重複送件。
歷史頁可分頁；網址 `#job=<UUID>` 可重新開啟該任務。

快照是展示抽樣，不是完整 replay log：IPC 可能合併畫面，DB 每個任務最多保留首筆與最近 299 筆。
長任務回放中間可能有大幅跳時；曲線不能用來計算正式 Alive-AUC。
升級前的任務沒有中間畫面，若有最終結果會顯示該快照。
回放儲存有每任務上限，任務總數仍需未來定義保留／清理政策。
舊 `scripts/monitor.py` 保留原 WebSocket 參考入口；整合平台不依賴它。

## 保守的人工復原

「只列出執行超過門檻」依 running 的 started_at 篩選，預設 900 秒。
這只代表值得檢查；長時間搜尋也可能正常，不能據此判定死亡。

1. 選取疑似卡住的任務，記下 job ID、worker_id 與開始時間。
2. 用容器 log 的 `Worker <UUID> started` 對照擁有者，例如：

```bash
docker compose logs --tail=200 worker
docker compose ps worker
# 對照上面確認的確切容器，只停止該容器：
docker stop <確認過的-worker-容器名稱>
docker inspect --format '{{.State.Status}}' <同一個容器名稱>
```

3. 確認對應容器已停止，且該任務不存在仍存活的模擬子程序。
   本機 Python 啟動的 Worker 要另外檢查 OS 程序與子程序；停止父程序不等於子程序必定停止。
   Kubernetes 則檢查所屬 Pod／容器及舊執行者是否確實停止；節點失聯時不可只因查不到 Pod 就認定運算停止。
4. 勾選「舊 Worker 與模擬子程序均已停止」，填原因，再按「標記為失敗」。
5. 點「以原設定重新送件」。建立新 ID，payload 沿用原快照，`retry_of` 指回舊任務。
   需要時再啟動 Worker；舊任務、畫面與復原原因保留。

確認欄位是操作者的聲明，API 無法替你證明遠端程序已停止，也不會發停止訊號。
沒有自動 lease、重試、寄信或郵件通知；「重新送件」是重送模擬任務。
這仍是本機教學服務，尚無管理員身分驗證，請勿直接公開網路埠。

API：

| 操作 | 端點與內容 |
|---|---|
| 疑似卡住列表 | `GET /api/jobs?stalled_after_seconds=900&limit=20&offset=0` |
| 增量畫面 | `GET /api/jobs/<id>/frames?after_seq=10&limit=300` |
| 標記失敗 | `POST /api/jobs/<id>/fail-stopped`，JSON 包含 `worker_id`、`confirmed_stopped:true`、`reason` |
| 重新送件 | `POST /api/jobs/<id>/retry`，必須提供 `Idempotency-Key`；只允許 failed |

失敗操作鎖住任務，核對 running 與預期擁有者，將稽核、failed 與終態事件一起提交。
相同復原內容可安全重送；若 Worker 已先完成，回 409，不覆寫成功結果。
重送任務也使用唯一冪等 key，避免遺失回應後建立兩個新工作；真正再次重跑使用新 key。
這是新的交易，不是撤銷已提交領取的 rollback。
統計以 job ID 計算每次任務嘗試：原任務 failed、新任務 succeeded 會各計一筆；
事件去重防止同一筆被重算，不會把這兩個不同任務合併成一次成功。

## 打包：輕量服務與模擬 Worker

| Docker target／Compose image | 角色與內容 |
|---|---|
| `service`／`wrsn-service:local` | API、migration、Producer、Consumer；aiohttp、psycopg、Kafka client，沒有 torch、numpy、研究模型與 simulator |
| `worker`／`wrsn-worker:local` | 額外安裝 PyTorch CPU、numpy、networkx，包含 simulator 與 frozen 模型，執行推論搜尋 |
| 前端映像 | NGINX 與 `monitor/platform.html`、`platform.js`、`viewer.js`、`settings.js`，與 Python API 共用資產來源 |

先建依賴層再 COPY 程式，改 Python／前端檔案不需要重新下載 PyTorch。
兩個後端 target 共用基底及輕量依賴層；不把神經網路另拆成網路服務，以免增加不必要的遠端呼叫。
API 只是沒安裝 torch；不是每個請求臨時安裝套件。Worker 在啟動模擬子程序後才載入模型。
共用 image layer 在本機可重用；以前共用大映像也不代表每個 API 都載入 PyTorch 到 RAM。
此次優化主要減少服務映像的下載、儲存與部署依賴，不宣稱演算法執行變快。

## Dockerfile、Compose、Kubernetes 的關係

```mermaid
flowchart LR
    D[Dockerfile] -->|build targets| I[service／worker／frontend images]
    I --> C[Compose：本機容器、網路、volume]
    I --> K[Kubernetes YAML：Deployment、Service、設定與儲存]
```

Dockerfile 是打包配方；Compose 是本機多服務執行描述。
Kubernetes 使用已建立的 image，YAML 描述期望狀態，不會取代 Dockerfile 的建置責任。
Kubernetes 部署時通常不使用 Compose 啟動同一組服務，但仍可用 Docker build／CI 建映像。

本機 kind 教材現在使用 `wrsn-service:k8s-v3`、`wrsn-worker:k8s-v3`、`wrsn-frontend:k8s-v3`。
API 與所有 migration init container 用 service；只有主 Worker 容器用 worker。

```bash
python3 scripts/k8s_local.py up --kind .k8s-local/bin/kind
python3 scripts/k8s_local.py port-forward
# 開啟 http://127.0.0.1:18080
```

目前 Kubernetes 部署前端、API、Worker、PostgreSQL；不包含 Kafka／Producer／Consumer，
所以該環境仍能執行與回放任務，事件暫存在該叢集自己的 DB outbox。
Compose 和 kind 各有自己的 DB／儲存，不會因同一份程式就共享任務或跨環境補送。
若要把事件組也搬入 Kubernetes，需另建它們的部署、broker 儲存／網路設定；不是刪掉 Dockerfile。

參考：[Compose profiles](https://docs.docker.com/compose/how-tos/profiles/)、
[Docker multi-stage build](https://docs.docker.com/build/building/multi-stage/)、
[Kubernetes images](https://kubernetes.io/docs/concepts/containers/images/)。

## 本次驗證與實際部署

- 來源：`2978dc29dc9a7d6f83e9c3bfab24cb854598a931` 加既有未提交工作目錄及本次變更。
- 獨立 Compose 專案驗證核心服務不含 Kafka、真實模擬、抽樣回放、人工復原、冪等重新送件，
  以及 force-recreate 後設定／結果／快照保存。測試容器與測試資料卷結束後已移除。
- 開啟 events profile 後，累積三個事件全數發布與投影；真實 Kafka 重送去重與完整 regression 共 **45 passed，無 skipped**。
- Node DOM 邏輯測試通過：遺失回應後沿用 key、確認成功後清除 key、滑桿／播放／最新模式、復原勾選與原因限制、重新選取任務清除確認。
- Docker service／worker／frontend 建置成功；service 內確認無 torch、numpy、lpbts，Worker 成功載入 torch 與模擬模組。
  Docker 回報 service 約 58.4 MB、Worker 約 299.3 MB；不把 layer 大小直接等同每個容器額外耗用的磁碟或 RAM。
- 本機既有 Compose 已升級至 schema 4 與拆分映像，保留三筆原任務內容，並完成新展示任務。
  升級前 DB 備份存於 Git 忽略的 `results/platform_validation/pre-upgrade.sql`，權限 0600。
  入口 <http://127.0.0.1:8080>，Kafka 組目前停止；其資料卷保留。
- Kubernetes manifest 已更新並通過 client dry-run；這次沒有套用至既有 kind 叢集。
- 瀏覽器 access host 不可用、原生控制未授權，因此沒有完成實際瀏覽器點擊與視覺驗收。
  HTTP 靜態資產、API、Node DOM 邏輯與後端流程已驗證，不將它們宣稱為瀏覽器測試。
- 測試與展示模擬使用 seed=603；整合展示 horizon=200、edge_budget=8、interval=0.01。
  這些短程結果只驗證平台功能，不是研究效能結論。

小型摘要、映像 ID 與來源檔案 hashes 見 [platform_verification.json](platform_verification.json)。
