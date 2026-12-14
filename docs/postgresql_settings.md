# PostgreSQL 與模擬設定 CRUD：執行與概念架構

> 2026-12-06 更新：整合入口、schema 4、人工復原、可選 events profile 與拆分映像，請先讀 [最新平台操作](platform_operations.md)。文末較早日期的驗證數字是歷史紀錄。

> 後續更新：資料庫已新增 schema version 2 的任務佇列。請先執行 `scripts/init_monitor_db.py` 再啟動新版服務；原有設定會保留。獨立任務 API、Worker、任務狀態與故障邊界見 [交易與 Worker 指南](transaction_workers.md)。以下功能與驗證敘述記錄原設定 CRUD 階段。

這次把「可重複使用的監控模擬設定」放進 PostgreSQL。正式評估仍由
`scripts/evaluate.py` 輸出原有 JSON；WebSocket 最新快照仍在程序記憶體。
沒有搬移歷史資料，也沒有改變 frozen 模型、單充電器物理或多充電器語義。

## 1. 啟動與操作

需要 Python 專案環境及 Docker Desktop。下列命令在專案根目錄執行：

```bash
.venv/bin/python -m pip install -r requirements-monitor.txt
cp .env.example .env
```

編輯 `.env`，將兩處密碼換成相同的本機密碼。若密碼含 URI 特殊字元，
`DATABASE_URL` 的密碼部分需 URL encode。`.env` 已被 Git 忽略，不要提交連線密碼。
接著：

```bash
# Compose 會自動讀取 .env；Python 程序則從環境變數讀取。
docker compose up -d postgres
set -a
source .env
set +a
.venv/bin/python scripts/init_monitor_db.py
.venv/bin/python scripts/monitor.py
```

開啟 http://127.0.0.1:8765 ，頁面下方「模擬設定」可新增、選取、修改、刪除設定。
新增只需要名稱，其餘參數有預設值；網頁會明列所有欄位。
名稱必須唯一，大小寫依 PostgreSQL 一般文字比較，`Demo` 與 `demo` 可並存。
設定列表每頁 20 筆，API 每頁最多 100 筆。

選取已保存的設定後，頁面顯示 UUID 與啟動指令。先 Ctrl+C 停止目前服務，再執行：

```bash
.venv/bin/python scripts/monitor.py --config-id <設定的 UUID>
```

此時 seed、horizon、edge-budget、interval 全部取自該筆資料，不能同時傳入這四個
CLI 參數；`--port` 仍可另設。啟動時複製設定值與版本給 worker，之後修改或刪除
該設定都不會改變已啟動的 run。這是「下次啟動用設定」，不是即時控制命令。

未設定 `DATABASE_URL` 時，原有監控仍可執行，設定 API 回應 503。若已設定 URL，
但資料庫連不上、未 migration、版本不符或指定設定不存在，服務啟動失敗，
不會悄悄改用預設參數啟動模擬。執行中資料庫故障時，CRUD 回應 503，
既有模擬與 WebSocket 可繼續工作；`/health` 仍只表示監控服務可回應。

資料保存在 Docker named volume `monitor_pgdata`（實際名稱通常帶 Compose 專案前綴）。
`docker compose stop` 或一般的 `docker compose down` 不刪 volume。
不要加 `down -v`，除非確定要刪除資料。volume 是持久儲存，不等於備份；
重要設定應另用 PostgreSQL 的 `pg_dump` 備份。

## 2. 全貌：三種資料，各有生命週期

| 資料 | 放在哪裡 | 保存多久 | 用途 |
| --- | --- | --- | --- |
| 模擬設定 | PostgreSQL `monitor_settings` | 跨服務重啟，直到刪除／儲存媒體故障 | 管理下次啟動的參數 |
| 正式評估輸出 | 既有結果 JSON | 檔案保留期間 | 研究分析與重現 |
| 最新監控快照 | 主程序記憶體 | 此次服務生命週期 | WebSocket 立即顯示與重連 |
| simulator 當前狀態 | 模擬子程序記憶體 | 此次模擬生命週期 | 事件排程、能量、位置、搜尋 |

「使用 JSON」與「使用資料庫」不是互斥：JSON 是交換／檔案格式；
PostgreSQL 是提供交易、查詢、約束與持久化的資料庫管理系統。
瀏覽器與 API 之間仍使用 JSON，但設定最後會寫入有型別的資料表欄位，
不是把整份設定不加區分地塞進一個 JSON 檔。

```mermaid
flowchart TD
    UI[瀏覽器：設定表單] -->|HTTP + JSON| API[aiohttp REST API]
    API --> V[輸入驗證與版本檢查]
    V --> R[SettingsRepository：參數化 SQL]
    R --> P[AsyncConnectionPool：最多 4 條連線]
    P --> DB[(PostgreSQL：設定資料表)]
    DB -->|啟動時讀取一次| START[主程序：設定值與版本副本]
    START -->|spawn| SIM[模擬子程序：原版 LP-BTS]
    SIM --> Q[容量 1 的跨程序 Queue]
    Q --> MEM[SnapshotStore：最新快照]
    MEM -->|WebSocket| MON[瀏覽器：地圖與電量]
```

讀圖時注意兩條路徑：HTTP CRUD 負責設定管理；WebSocket 負責模擬畫面。
表單儲存不會直接呼叫 simulator，也不會修改正在處理的充電事件。
資料庫連線留在主程序，沒有把連線或 pool 傳給子程序。

## 3. 各層職責與程式位置

| 程式 | 職責 | 為何分開 |
| --- | --- | --- |
| `monitor/settings.js`、`index.html` | 表單、列表、翻頁、HTTP 請求與訊息顯示 | UI 不需要知道 SQL 或資料庫密碼 |
| `monitor/settings_api.py` | 路由、JSON、UUID、來源限制、HTTP 狀態碼 | 把網路細節留在邊界 |
| `monitor/settings.py` | 欄位、預設值、型別及範圍驗證 | 驗證規則可獨立閱讀與測試 |
| `monitor/database.py` | pool、migration runner、Repository SQL | 把持久化操作集中，方便檢查交易 |
| `monitor/migrations/001_settings.sql` | 建表、約束、預設值 | 結構變更有版本，可重現 |
| `scripts/init_monitor_db.py` | 明確執行 migration | 啟動監控時不自動修改表結構 |
| `scripts/monitor.py` | 先驗證 DB／讀取設定，再啟動 worker | 防止錯誤設定下開始運算 |
| `monitor/worker.py` | 把設定 id、版本、名稱加入 run metadata | 讓畫面資料帶有設定來源識別 |

這裡使用 psycopg 3 直接執行 SQL，沒有額外引入 ORM。資料表與查詢很小，
直接 SQL 能讓資料型別、交易及版本條件一目了然。

## 4. 資料表怎麼設計

`monitor_settings` 一列代表一份可重複使用的設定：

| 欄位 | SQL 型別 | 語義 |
| --- | --- | --- |
| `id` | UUID primary key | 穩定識別，不依賴名稱 |
| `name` | varchar(100), unique | 人閱讀的名稱，API 去除前後空白 |
| `description` | varchar(2000) | 自由說明，預設空字串 |
| `seed` | bigint | 0–4294967295，符合 world RNG 使用範圍 |
| `horizon` | double precision | 模擬終止秒數，有限正數 |
| `edge_budget` | integer | 搜尋預算，正整數 |
| `interval` | double precision | 快照最短實際秒數，有限正數 |
| `version` | integer | 每次更新加一，預設 1 |
| `created_at` | timestamptz | 建立時刻 |
| `updated_at` | timestamptz | 最近更新時刻 |

UUID 讓重新命名不會改變識別碼；名稱的 UNIQUE 約束防止重複。
`timestamptz` 表示一個絕對時刻，API 以帶時區的 ISO 字串輸出。
資料庫 CHECK 約束再保護 seed、正值與有限浮點數；SQL 的 NULL 是不同狀態，
因此另外使用 NOT NULL。

為何 API 與 DB 都驗證？API 可在進入 SQL 前回覆格式錯誤；DB 約束則保護
所有寫入者，包括日後的腳本。前端的 number input 只提供操作便利，不能當作
後端或資料庫驗證的替代品。

`monitor_schema_migrations` 是第二張表，記錄已套用的結構版本與時間。
它不是設定歷史。現在沒有完整的設定修訂歷史表：version 用於防覆寫，
不能用它取回舊版內容；刪除設定也不會保留可復原副本。

## 5. CRUD API 與一筆資料的旅程

| 操作 | 請求 | 成功回覆 |
| --- | --- | --- |
| Create | `POST /api/settings` | 201，完整資料及 Location |
| Read list | `GET /api/settings?limit=50&offset=0` | 200，items / limit / offset |
| Read one | `GET /api/settings/{id}` | 200，完整資料 |
| Update | `PUT /api/settings/{id}` | 200，新版本完整資料 |
| Delete | `DELETE /api/settings/{id}?version=2` | 204，無 body |

POST 至少需要 `name`，其他欄位使用預設值。PUT 是完整替換，所以必須傳入
name、description、seed、horizon、edge_budget、interval 與讀取到的 version。
id 與 timestamps 是服務端欄位，不接受由客戶端寫入；未知欄位也會拒絕。

例如新增一份短程開發設定：

```bash
curl -i http://127.0.0.1:8765/api/settings \
  -H 'Content-Type: application/json' \
  -d '{"name":"短程測試","seed":603,"horizon":600,"edge_budget":64,"interval":0.2}'
```

64 是開發用預算，並非 release 的 2048。回傳的 id 可以用於查詢及 `--config-id`。

按下「儲存」後依序發生：

1. JavaScript 把表單轉成 JSON，用 fetch 發送 HTTP。
2. API 檢查來源、Content-Type、大小、欄位、型別與範圍。
3. Repository 向 pool 借出一條 PostgreSQL connection。
4. SQL 的 `%s` 佔位符與值分開傳送；名稱中的引號被當作資料，不會變成 SQL 指令。
5. PostgreSQL 檢查約束並執行 INSERT，以 RETURNING 回傳包含 UUID、版本與時間的列。
6. 離開 connection context 時成功 commit；發生例外則 rollback；連線交還 pool。
7. API 將 UUID、時間等轉為 JSON，瀏覽器顯示保存結果。

回覆 201 之前交易已 commit；成功訊息不只是「前端已接收」。這保證的是 DB
已確認交易，並不取代備份、磁碟耐久性與資料庫維運。

錯誤契約：400 格式／範圍／DB 約束錯誤、403 跨來源、404 不存在、
409 名稱重複或版本過期、413 超過 16 KiB、415 非 application/json、503 DB 未啟用
或暫時不可用。一般 CRUD 錯誤使用 `{"error":"..."}`；框架級 413／415 等可能為文字回應。

## 6. 為什麼需要交易與版本號

交易把一項資料操作當作整體：全部成功才提交，失敗就回滾。
例如更新名稱撞到 UNIQUE，不會只改了 seed、卻沒改名稱。

但交易本身不會自動防止「舊表單覆寫新資料」。假設 A、B 都讀到 version=1：

```sql
UPDATE monitor_settings
SET seed = %s, version = version + 1, updated_at = clock_timestamp()
WHERE id = %s AND version = %s
RETURNING *;
```

A 成功把版本改成 2。B 仍用條件 version=1，SQL 更新不到資料，API 回應 409。
這稱為樂觀並行控制：讀取期間不持續鎖住資料，寫入時才確認版本仍相同。
刪除同樣要求 version，避免刪掉別人剛更新的設定。

遇到 409，應重新選取設定讀取最新版，檢查差異，再修改並儲存；程式不會自動
重送舊值。若那筆資料已被刪除，則回覆 404。

## 7. async、pool 與生命週期

HTTP／WebSocket 共用 aiohttp event loop。DB 使用 AsyncConnectionPool：
等待資料庫 I/O 時能讓出 event loop，避免同步 SQL 卡住所有連線。
最多四條 DB connection，多出的請求等待可用連線；借用等待與 SQL 都設有逾時。
這不是四個模擬 worker，CPU 搜尋仍在原有獨立程序。

啟動順序是：開 pool 並等待可用 → 確認 schema → 必要時讀設定 → spawn worker →
開始 HTTP。關閉時先清理 worker，再關 pool。migration 不在每次 HTTP 請求執行。

migration runner 以 PostgreSQL transaction-level advisory lock 串行化初始化者；
SQL 建表與版本紀錄在同一交易提交，避免失敗只留下一半結構。後續結構變更應新增
002 等 migration，並調整版本檢查；不要修改已部署的 001 來假裝資料庫已更新。
目前僅提供向前 migration，沒有自動 downgrade。

## 8. 邊界與驗證方法

此版本固定綁定 127.0.0.1，沒有帳號、角色或多使用者權限。瀏覽器 CRUD 採同源限制，
拒絕不符的 Origin 與 cross-site Fetch Metadata；不開 CORS。無 Origin 的本機 CLI
仍可呼叫，與既有 WebSocket 契約一致。這些措施不等於認證，不能直接改成公開網路服務。

既有 JSON 不需匯入，因為它們是評估結果而非上述 profile。這次沒有實作
run 歷史表、快照入庫、暫停／繼續、從 DB 續跑、即時套用參數、多車功能或正式結果 DB。
啟動 metadata 記錄設定 id／版本／名稱與實際 seed、budget、interval；完整設定值亦用於
horizon 等快照欄位。這是監控追蹤資訊，不是持久化 run 稽核表。

```bash
# 基本驗證：沒有 DB 也可跑；integration case 會標記 skipped。
.venv/bin/python -m pytest tests/test_settings.py tests/test_monitor.py tests/test_release.py -q

# 使用可建立／刪除 schema 的測試資料庫帳號。每次建立獨立隨機 schema，最後清理。
TEST_DATABASE_URL="$DATABASE_URL" .venv/bin/python -m pytest tests/test_settings.py -q
node --check monitor/settings.js
```

整合測試使用真正 PostgreSQL，涵蓋重複 migration、完整 CRUD、分頁、重啟後保存、
同時更新只有一方成功、過期刪除、名稱衝突後回滾、SQL injection 字串、DB CHECK 約束、
輸入與跨來源限制、pool 關閉時回覆 503，以及 DB 不可用時監控 health 仍可回應。
`tests/test_monitor.py` 與 `test_release.py` 繼續檢查既有物理、搜尋與監控契約。
本次實際執行 22 項測試全數通過，使用獨立臨時 PostgreSQL 16.2（macOS arm64），
包含真實 `scripts/monitor.py --config-id`、spawn 模擬程序、250 感測器的 completed
WebSocket 快照、設定來源版本，以及刪除 profile 後 run 快照維持原樣。這個 smoke
使用 seed 603、horizon 1 秒、edge budget 8、interval 0.01 秒。
Node 語法檢查及 Compose 配置解析通過。Docker Hub 映像下載未完成，因此沒有實測
Compose 所指定的 PostgreSQL 17 容器；本次真實 SQL 驗證使用上述 PostgreSQL 16.2。
瀏覽器工具回報 access host unavailable，未完成實際視覺與點擊驗證。
這些是功能／短程相容性檢查，不是長時間負載或災難復原驗證。

## 9. 建議怎麼學

先在網頁新增設定，開瀏覽器 Network 面板看 POST／JSON／201；接著對照
`settings_api.py` 的 create、`SettingsRepository.create()`、migration 中的欄位。
這樣可以追完一筆資料，理解每一層如何接力。

再用兩個分頁選同一設定，先後修改，觀察第二個分頁收到 409，對照 SQL 的
`WHERE version=...`。最後關掉並重啟服務，體會「connection、程序記憶體、資料表與
Docker volume」是四個不同生命週期。能清楚說明這幾個例子，就掌握這套架構的核心。

官方資料：[psycopg 非同步 pool](https://www.psycopg.org/psycopg3/docs/advanced/pool.html)、
[PostgreSQL 約束](https://www.postgresql.org/docs/17/ddl-constraints.html)、
[RETURNING](https://www.postgresql.org/docs/17/dml-returning.html)。
