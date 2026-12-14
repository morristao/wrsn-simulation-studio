# 交易與獨立 Worker：實作及學習指南

本功能將耗時的單充電器 LP-BTS 模擬，改成可選的「HTTP 送件 → PostgreSQL 排隊 → 獨立 Worker 運算」流程。
原本的 `scripts/monitor.py`、WebSocket 與 release 評估入口維持各自用途。
這裡的多 Worker 是多個獨立模擬程序，並不表示已實作多充電器物理。

## 1. 先跑起來

安裝及 DB 設定沿用 [PostgreSQL 設定指南](postgresql_settings.md)。若尚未準備：

```bash
.venv/bin/python -m pip install -r requirements-monitor.txt
# 首次建立 .env，請依 .env.example 填寫密碼及 DATABASE_URL。
docker compose up -d postgres
set -a
source .env
set +a
.venv/bin/python scripts/init_monitor_db.py
```

目前 migration 為版本 4；會保留既有設定與任務，新增抽樣回放、人工復原稽核與重送關聯。
請先停下舊服務、執行 migration，再重新啟動使用新版程式的服務。
不會自動在 API 請求內修改 schema。

開三個終端機，各自載入相同的 `DATABASE_URL`：

```bash
# 終端機 A：只開 API；不會自行開始模擬
.venv/bin/python scripts/task_api.py --port 8766

# 終端機 B：Worker 1
.venv/bin/python scripts/task_worker.py

# 終端機 C：Worker 2
.venv/bin/python scripts/task_worker.py
```

先送一個很短的開發任務：

```bash
curl -i http://127.0.0.1:8766/api/jobs \
  -H 'Content-Type: application/json' \
  -H 'Idempotency-Key: demo-603-001' \
  -d '{"name":"交易練習","seed":603,"horizon":1,"edge_budget":8,"interval":0.01}'
```

成功回覆 `202 Accepted`、`Location: /api/jobs/<UUID>`，body 包含任務 id、設定副本與當時狀態。
接著查詢：

```bash
curl http://127.0.0.1:8766/api/jobs/<UUID>
curl 'http://127.0.0.1:8766/api/jobs?limit=20&offset=0'
```

`<UUID>` 請換成回覆中的 id。短任務完成後 `state` 為 `succeeded`，`result` 是最後的模擬快照，
包含 250 個感測器、充電器、終止時間與場景／checkpoint／物理指紋等 metadata。
失敗時 `state=failed` 並有 `error`。列表不帶完整結果，以控制回傳大小。

這個開發例子的 horizon=1、budget=8 僅供功能測試；release 預設 budget=2048，
不能把短測試當成正式研究結果。新入口沒有將結果寫入正式評估 JSON。

## 2. 架構與各層職責

```mermaid
flowchart LR
    C[用戶端] -->|POST /api/jobs| A[獨立 aiohttp API]
    A -->|交易 1：INSERT + COMMIT| D[(PostgreSQL monitor_jobs)]
    A -->|202 + job id| C
    W1[獨立 Worker 1] -->|交易 2：鎖定、領取、COMMIT| D
    W2[獨立 Worker 2] -->|跳過被鎖的工作| D
    W1 --> S1[spawn 單車模擬子程序]
    W2 --> S2[spawn 單車模擬子程序]
    S1 --> W1
    S2 --> W2
    W1 -->|交易 3：結果 + COMMIT| D
    W2 -->|交易 3：結果 + COMMIT| D
    C -->|GET 狀態／結果| A
```

API 與 Worker 透過 DB 溝通，不依賴同一個 Python 記憶體、同一個 event loop 或 HTTP 連線。
API 重啟後，已提交任務仍在 DB；沒有 Worker 時任務保持 queued。
啟動更多 Worker 就能同時跑更多不同的任務；每個 Worker 一次只處理一筆。

| 檔案 | 責任 |
| --- | --- |
| `monitor/jobs_api.py` | HTTP、JSON、輸入驗證、同源限制、狀態碼 |
| `monitor/jobs.py` | 建立、查詢、原子領取、按擁有者寫回結果 |
| `monitor/migrations/002_jobs.sql` | 欄位、約束、索引與狀態轉換 trigger |
| `monitor/job_worker.py` | 領取後執行、子程序清理、成功或失敗寫回 |
| `scripts/task_api.py` | 獨立 API 生命週期與 DB pool |
| `scripts/task_worker.py` | 獨立 Worker 生命週期、輪詢、SIGINT／SIGTERM |
| `monitor/worker.py` | 沿用既有單車模擬與快照產生器 |
| `tests/test_jobs.py` | 真實 PostgreSQL 的並行、回滾、HTTP 與程序測試 |

CPU 密集的搜尋在 spawn 子程序執行；Worker 的 asyncio loop 負責等待子程序。
DB connection 不會跨程序傳送。API 不匯入 torch 或開始模擬。

## 3. 「立即回應」具體保證什麼

API 必須先驗證輸入、取得 DB 連線、執行 INSERT 並成功提交，才回覆 202。
它不等待模擬完成，因此 HTTP 請求時間不隨模擬時間增加。
但它仍需等待 DB I/O；「立即」不是零延遲或固定毫秒的 SLA。

202 表示任務已持久接受，不表示已執行、更不表示成功。
Worker 可能在 API 回覆前就領走任務，所以 POST body 中的 queued 是建立時的快照；
後續狀態以 GET 為準。`/health` 僅代表 API 能回應，不表示 Worker 在線、DB 健康或排隊時間合理。

HTTP 可能發生「DB 已 commit，但回覆在網路上遺失」。因此支援 `Idempotency-Key`：

- 同一個 key ＋相同的正規化輸入，回傳同一筆任務，不重建。
- 同一個 key ＋不同輸入，回覆 409。
- 不帶 key，每次 POST 都是新任務，即使參數相同。

key 由呼叫端為一次邏輯送件產生；重試沿用，真正重跑換新 key。
DB 的 UNIQUE 約束負責處理同時送件，不能只靠 Python 先查「有沒有這個 key」。
紀錄未刪除期間 key 有效；這不是跨所有未來外部系統的去重保證。

## 4. Transaction、Commit、Rollback

Transaction（交易）是資料庫的一個工作單位。你可以把多個資料變更包成一組：
全部成功才 commit（提交）；任何一步失敗則 rollback（回滾）。

這個實作將生命週期切成三個短交易：

1. 送件：INSERT 任務，commit。
2. 領取：鎖定 queued 任務、改成 running、記錄 worker_id 與 started_at，commit。
3. 結束：檢查 running 及 worker_id，寫入成功結果或錯誤、finished_at，commit。

模擬運算在第 2 與第 3 個交易之間，不會持續持有 DB 鎖或佔用 DB connection。
如果把整個四十分鐘模擬包在交易裡，會長時間占用連線、持有鎖並增加資料庫維護成本。

Repository 使用 `async with pool.connection() as conn:`。正常離開區塊時 pool 提交交易；
例外離開時回滾，再將 connection 交還 pool。Python 的 `return` 也會先完成 context 的清理，
所以 `await repository.submit()` 或 `claim()` 正常回傳前，commit 已完成。
參見 [psycopg pool 官方文件](https://www.psycopg.org/psycopg3/docs/advanced/pool.html)。

重要：Rollback 只回滾該 DB 交易的資料。模擬已花掉的 CPU 時間、已寄出的信、
已送出的外部 HTTP 請求，都不會被 SQL rollback 撤銷。

## 5. ACID 對應到這個系統

| 特性 | 意義 | 本次對應 |
| --- | --- | --- |
| Atomicity 原子性 | 同一交易整組成功或整組不生效 | 領取時不能只改 running，卻沒記下擁有者 |
| Consistency 一致性 | 提交後符合已定義的資料規則 | CHECK、UNIQUE、NOT NULL、狀態轉換 trigger |
| Isolation 隔離性 | 並行交易依隔離規則互動 | 列鎖確保兩台不能同時取得同一 queued 任務 |
| Durability 持久性 | 提交成功後由 DB 持久保存 | API／Worker 重啟不會清空已提交任務 |

Consistency 不會自動證明模擬演算法正確；規則要由開發者正確寫進程式與 DB。
Durability 仍取決於 PostgreSQL WAL／同步提交設定及儲存可靠性，不等於已有備份。
本機 Docker volume 可跨容器重啟保存，但刪除 volume、磁碟故障或誤刪仍可能造成資料遺失。
ACID 的背景見 [PostgreSQL 交易教學](https://www.postgresql.org/docs/17/tutorial-transactions.html)。

PostgreSQL 預設為 Read Committed：一般 SELECT 讀取該語句開始前已提交的資料。
它不是把所有交易自動串行執行；同一交易兩次查詢可能看見不同的已提交狀態。
此處的安全性來自領取 SQL 的列鎖與原子更新，並不需要把整個系統改成 Serializable。
參見 [官方隔離層級說明](https://www.postgresql.org/docs/17/transaction-iso.html)。

## 6. Race condition：為何「先查再改」會出事

錯誤寫法是普通 SELECT 找 queued，離開交易後再 UPDATE，然後執行：

| 時刻 | Worker A | Worker B |
| --- | --- | --- |
| 1 | SELECT 找到任務 J | |
| 2 | | SELECT 也找到 J |
| 3 | 把 J 改為 running | |
| 4 | | 也把 J 改為 running |
| 5 | 執行 J | 也執行 J |

兩個人都根據過期觀察做決策，結果取決於交錯時序，這就是 race condition（競爭條件）。
單純包進一般 Read Committed 交易，卻沒有正確鎖定或條件更新，仍可能出事。
Python 的 `asyncio.Lock` 或 `threading.Lock` 也無法協調兩個獨立 Worker 程序。

本次使用的核心 SQL：

```sql
WITH candidate AS (
    SELECT id FROM monitor_jobs
    WHERE state = 'queued'
    ORDER BY created_at, id
    FOR UPDATE SKIP LOCKED
    LIMIT 1
)
UPDATE monitor_jobs j
SET state = 'running', worker_id = %s,
    started_at = clock_timestamp()
FROM candidate c
WHERE j.id = c.id
RETURNING j.*;
```

`FOR UPDATE` 對挑中的資料列加鎖。`SKIP LOCKED` 讓其他 Worker 跳過已被鎖的列，
改拿下一筆。選取與更新在同一個語句／交易裡完成，中間沒有「大家都讀到 queued」的空隙。

若 A 還沒 commit，B 跳過 A 鎖住的 J；若 A 已 commit，J 是 running，B 的 queued 查詢不會選到它。
如果 A 在 commit 前失敗，交易回滾，J 回到 queued，其他 Worker 可以領取；A 尚未開始模擬。

這是列鎖，不是鎖住整張表；不同任務仍可並行。SKIP LOCKED 不保證嚴格 FIFO，
較早但被鎖住的任務可能較晚領取。這是任務佇列可接受的折衷，不適合拿來算完整帳務總額。
[PostgreSQL SELECT 文件](https://www.postgresql.org/docs/17/sql-select.html) 明確提到此類多消費者佇列用途。

## 7. State machine：允許哪些轉換

```mermaid
stateDiagram-v2
    [*] --> queued: API 提交
    queued --> running: Worker 原子領取
    running --> succeeded: 同一 Worker 寫入結果
    running --> failed: 同一 Worker 寫入錯誤
    succeeded --> [*]
    failed --> [*]
```

資料庫 CHECK 限制每個狀態需要的欄位：queued 沒有擁有者與時間；running 必須有擁有者、
開始時間；succeeded 必須有結果與結束時間；failed 必須有錯誤與結束時間。
Trigger 另外限制「舊狀態 → 新狀態」，拒絕 running 回 queued、終態回 running、改掉設定副本等操作。
CHECK 管一列的合法形狀；trigger 管更新前後的合法關係，兩者處理不同問題。

Worker 寫回時使用條件：

```sql
WHERE id = %s AND state = 'running' AND worker_id = %s
```

其他 Worker 的 id 無法透過 Repository 結束這筆工作，重複寫回終態也會被拒絕。
這是應用層的擁有者檢查，不是 DB 使用者授權：持有相同 DB 密碼的程式仍可直接執行 SQL，
甚至指定別人的 worker_id。因此服務固定綁定 127.0.0.1，延續本機開發用途，尚無帳號／角色認證。

任務 payload 是建立時的設定副本；之後改動設定 CRUD，不會改掉已排隊的工作。
目前 POST 直接傳設定值，沒有 `config_id` 自動解析、取消、暫停或優先權；已新增抽樣快照與人工復原／重新送件 API，見 [整合平台操作](platform_operations.md)。

## 8. 故障、Exactly-once 與復原邊界

「不重複領取同一筆 DB 任務」和「任何故障下必定恰好成功一次」是不同保證。
這版不會將 running 自動重新排隊，因此在正常協定下，一筆任務只有一次已提交的領取。
它偏向 at-most-once attempt（最多嘗試一次），不承諾每一筆都一定成功完成。

| 故障時機 | 結果 |
| --- | --- |
| 送件 commit 前故障 | 沒有已接受任務；用相同 key 重試 |
| 送件 commit 後 HTTP 回覆遺失 | DB 已有任務；相同 key 取回同筆 |
| 領取 commit 前故障 | rollback，其他 Worker 可領 |
| 領取 commit 後、運算前硬崩潰 | 保持 running，不會自動重跑 |
| 運算一般例外 | 記為 failed |
| Ctrl+C／SIGTERM | 先停止模擬子程序，再嘗試寫 failed |
| SIGKILL／斷電 | 無法執行清理；可能留下 running，子程序也可能仍活著 |
| 結果提交時 DB 斷線 | Worker 停止；DB 可能仍為 running，也可能已提交，需重新查詢 |

DB commit 的回覆也可能遺失，所以錯誤不能一概解讀成「交易一定沒提交」。
本版遇到這類 DB 錯誤採停止策略，不會盲目重新執行同一工作。

人工復原時，先確認對應 Worker **及其模擬子程序** 都已停止，再將卡住的工作標記失敗，
記下原因，必要時用新的任務 id／key 重新送件。以下 SQL 只有在確認舊運算停止後才可使用：

```sql
UPDATE monitor_jobs
SET state = 'failed', error = '人工確認舊 Worker 與模擬已停止',
    finished_at = clock_timestamp()
WHERE id = '<任務 UUID>' AND state = 'running';
```

此 SQL 保留原 worker_id 與 started_at，符合狀態機；不要直接改回 queued。

未來若要自動復原，可增加 heartbeat、lease 到期時間、attempt token 與重試政策。
但 lease 到期不代表舊 Worker 已停止：GC 暫停或網路中斷後，它可能繼續運算。
必須搭配 fencing token／冪等輸出，才能阻止舊執行者提交過期結果。
對寄信、扣款等外部副作用，還需目標系統的冪等鍵或 outbox 等配合；DB 交易本身做不到跨系統撤銷。

## 9. 實際練習與驗證

1. 只開 API，送任務，確認 POST 已回覆而 GET 仍是 queued。
2. 重送同一 Idempotency-Key，確認 id 相同；更改 seed 重送相同 key，觀察 409。
3. 啟動兩個 Worker，送多筆任務，從列表觀察不同 worker_id 處理不同工作。
4. 任務執行中停止 API，Worker 仍能完成；重開 API 後可查到結果。
5. 閱讀並行測試：一條連線鎖住首筆，另一台跳過首筆；前者 rollback 後首筆可再領取。

```bash
# 不提供 DB 時，真實 PostgreSQL cases 會 skipped
.venv/bin/python -m pytest tests/test_jobs.py tests/test_settings.py tests/test_monitor.py tests/test_release.py -q

# 測試帳號需可建立／刪除 schema；每個 case 用隨機獨立 schema 並清理
TEST_DATABASE_URL="$DATABASE_URL" .venv/bin/python -m pytest \
  tests/test_jobs.py tests/test_settings.py tests/test_monitor.py tests/test_release.py -q
```

測試包含 24 筆任務由兩個並行消費者各領一次、持鎖跳過、強制 rollback、非法狀態轉換、
錯誤擁有者、重複完成、並行冪等送件、HTTP 錯誤、一般失敗與取消處理、真實模擬，
以及獨立 API CLI＋兩個獨立 Worker CLI 的完整送件至結果查詢。
既有監控／release 測試繼續確認單車物理與搜尋契約。
這不是長時間壓力測試、斷電實驗或高可用性驗證。

本次驗證紀錄（2026-12-04，Asia/Taipei）：

- 基底 commit：`2978dc29dc9a7d6f83e9c3bfab24cb854598a931` 加上當時既有工作目錄及本次修改；尚未建立新 commit。
- 使用獨立且可刪除的 PostgreSQL 17.12 Docker 容器，測試後已停止並移除；未改動使用者既有資料庫。
- 上述四個測試檔共 **28 passed，無 skipped**；Python compileall 與 Git diff 空白檢查通過。
- 真實模擬測試：seed=603、horizon=1、edge_budget=8、interval=0.01；獨立 API 配合兩個 Worker 各完成一筆。
- 並行領取測試：24 筆工作、兩個消費者，領取 id 全部唯一且全部結束成功。
- 這些結果僅支持本次功能與短程相容性；未驗證長時間負載、資料庫故障切換、SIGKILL 或斷電復原。
