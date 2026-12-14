# 操作指南

## 啟動與資料保存

首次複製 `.env.example` 為 `.env` 並設定密碼；已有檔案請沿用。
`docker compose up -d --build --wait` 啟動前端、API、Worker 與 PostgreSQL，並自動 migration。
入口為 http://127.0.0.1:8080 。

提交後任務依序為 queued → running → succeeded／failed。
保存設定與提交任務是分開操作；設定修改不會改變已建立的任務。
Worker 以 PostgreSQL `FOR UPDATE SKIP LOCKED` 領取任務，可啟動多份 Worker。
冪等 key 避免同一次不確定送件建立重複任務。

```bash
docker compose ps
docker compose logs --tail 100 api worker
docker compose down  # 保留具名資料卷
```

請勿使用 `down -v` 清除既有資料。備份可使用
`docker compose exec -T postgres pg_dump -U wrsn wrsn_monitor > backup.sql`；
備份包含任務資料，請自行存放於版本控制以外的安全位置。

容器目前只綁定本機 HTTP 埠，未加入帳號登入；若要公開部署，需另規劃認證與 HTTPS。

## 畫面與回放

選取歷史任務後可拖曳時間軸、播放或跟隨最新快照。
快照為抽樣，每個任務最多保留首筆及最近 299 筆；不是完整事件紀錄。
圖表僅供監控，不用來計算研究 Alive-AUC。
長時間搜尋時畫面會暫停在最近的事件邊界，並不必然代表 Worker 故障。

## 人工復原

1. 記錄可疑任務的 job ID 與 Worker ID，對照 Worker log。
2. 確認對應 Worker 容器／程序與模擬子程序均已停止。
3. 在頁面勾選停止確認、填寫原因，再標記失敗。
4. 使用「以原設定重新送件」建立新的任務；舊任務與復原原因仍保留。

系統不自動重送 running 任務，也不會因時間門檻就殺掉程序。
API 的停止確認欄位只是操作者聲明，不能證明遠端程序已停止。

## 選配 Kafka

```bash
docker compose --profile events up -d --build --wait
curl http://127.0.0.1:8080/api/jobs/statistics
```

事件 Producer 將 PostgreSQL outbox 送至 Kafka；Consumer 依事件 ID 去重並更新統計。
任務結果與 outbox 在同一交易提交，統計提交後才提交 Kafka offset。
未啟動事件服務時，任務仍可完成，事件會保留待送。

```bash
docker compose --profile events stop event-producer statistics-consumer kafka
```

API、Worker、events 分別使用 `wrsn-service:local`、`wrsn-worker:local`、
`wrsn-events:local`，前端為 `wrsn-frontend:local`。
此專案不附帶預建映像或安裝好的套件，Dockerfile 會安裝各角色所需依賴。

## 本機 Python 與測試

先依 README 安裝 `requirements-dev.txt`（Linux 先裝 CPU PyTorch）。
`DATABASE_URL` 可使用 PostgreSQL URL 或 libpq 連線字串。
`.env` 由 Compose 自動讀取；Python CLI 請在 shell 明確設定環境變數。

```bash
.venv/bin/python scripts/init_monitor_db.py
.venv/bin/python scripts/task_api.py
# 另一個終端機
.venv/bin/python scripts/task_worker.py
```

直接 Python 入口是 http://127.0.0.1:8766 。
`/health` 檢查程序，`/ready` 檢查資料庫與 schema。
另外保留 `scripts/monitor.py` 作為單次模擬的唯讀 WebSocket 開發工具，入口 8765；
日常任務平台使用上述 API／Worker。

對已啟動的平台執行以下檢查，會新增短程設定／展示任務，保留作為驗證證據：

```bash
.venv/bin/python scripts/check_compose.py
.venv/bin/python scripts/check_compose.py --recreate
# 需 DATABASE_URL 與 KAFKA_BOOTSTRAP_SERVERS
.venv/bin/python scripts/check_kafka_events.py
```

完整 pytest 需額外設定 `TEST_DATABASE_URL` 與 `TEST_KAFKA_BOOTSTRAP_SERVERS`。
測試用獨立 schema／topic，不清空既有資料。`--recreate` 會重建此 Compose 專案的容器並驗證資料保留。

## 模擬評估

```bash
.venv/bin/python scripts/evaluate.py --world-seeds 603 --horizon 200 --out results/smoke
```

正式單車參考仍使用 frozen LP-BTS 與原物理；此發布版不包含訓練流程、候選選擇實驗或 Kubernetes 教材。
