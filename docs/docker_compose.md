# Docker Compose：一個指令啟動完整任務系統

> 2026-12-06 更新：整合入口、schema 4、人工復原、可選 events profile 與拆分映像，請先讀 [最新平台操作](platform_operations.md)。文末較早日期的驗證數字是歷史紀錄。

此部署包裝既有單充電器任務流程：前端、API、Worker、PostgreSQL 四個常駐服務，
加上一個執行完就退出的 migration 服務。不改模擬物理、frozen checkpoints 或 release 預設。
任務頁已整合排隊、抽樣地圖、回放及人工復原；`scripts/monitor.py` 保留為 WebSocket 參考工具。

## 啟動與使用

需要 Docker Engine / Docker Desktop 與 Docker Compose v2（本次驗證版本列於文末）。
在 repository 根目錄首次設定：

```bash
cp .env.example .env
# 編輯 .env，將 POSTGRES_PASSWORD 換成本機密碼。
# 若也要從本機 Python 連線，DATABASE_URL 中的密碼需同步，特殊字元需 URL 編碼。
```

若已存在 `.env`，直接沿用，不要覆蓋。此實作階段已為本機建立隨機密碼的 `.env`，
權限為 0600，Git 與 Docker build context 均排除此檔。

之後只需：

```bash
docker compose up -d --build --wait
```

開啟 <http://127.0.0.1:8080>。頁面可保存新設定、載入設定、提交模擬、查詢任務及結果。
預設 horizon=1、edge_budget=8 是短程流程檢查，不能當成正式研究設定或效能結果。
第一次要下載 Python、PyTorch、NGINX、PostgreSQL，會比之後慢。

```bash
docker compose ps -a
docker compose logs -f api worker
docker compose stop                    # 停止容器，保留容器與資料
docker compose start                   # 啟動既有容器
docker compose down                    # 移除本專案容器與網路，保留具名 Volume
docker compose up -d --build --wait     # 重建並啟動
```

`docker compose down -v` 會刪除本專案宣告的 Volume，包含資料庫；一般重建不要加 `-v`。
Volume 是持久化機制，不是備份；刪除 Volume 或主機磁碟故障仍可能失去資料。
這些行為見 [Docker Compose down 官方說明](https://docs.docker.com/reference/cli/docker/compose/down/)。

## 架構與資料流

```mermaid
flowchart LR
    B[瀏覽器] -->|localhost:8080| F[frontend / NGINX]
    F -->|同源 /api/*| A[api / aiohttp :8766]
    A -->|寫入設定與 queued 任務| D[(postgres :5432)]
    W[worker / Python] -->|領取任務、寫回結果| D
    W --> S[單車模擬子程序]
    D --- V[(monitor_pgdata Volume)]
    M[migrate / 一次性服務] -->|建立或升級 schema| D
```

1. 瀏覽器只連前端。NGINX 提供 HTML/JS，並把 `/api/*` 代理到 `api:8766`。
2. API 驗證輸入，用交易寫入 PostgreSQL；提交任務回覆 202，表示已接受，並非已完成。
3. Worker 獨立從資料庫領取 queued 任務，先提交領取交易，再啟動模擬子程序，避免長時間鎖表。
4. Worker 把成功結果或錯誤寫回 DB。前端每兩秒查詢狀態，選取任務後查看 JSON 結果。
5. 重新建立容器後，設定、任務、已完成結果仍由同一個 Volume 供 PostgreSQL 讀取。

API 不執行耗時模擬，因此 Worker 忙碌時仍可查設定與送件。
此專案以 PostgreSQL 作為任務佇列；可選 events profile 的 Kafka 只傳完成事件。
已有的 `FOR UPDATE SKIP LOCKED` 讓多個 Worker 跳過彼此鎖住的任務。
可用 `docker compose up -d --scale worker=2 --wait` 啟動兩個 Worker；CPU 與記憶體需求也會增加。

## 六個核心概念

| 術語 | 在本專案的具體意義 |
|---|---|
| Image（映像檔） | 包含程式與依賴的執行模板；API／migration／事件角色用 `wrsn-service:local`，Worker 用 `wrsn-worker:local` |
| Container（容器） | 從 Image 建立的隔離執行實例；同一 Image 可以產生多個不同命令的容器 |
| Dockerfile | 建立 Image 的步驟；後端用 Python，前端用 NGINX |
| Network（網路） | 容器互連與名稱解析；服務以 `api`、`postgres` 找到彼此 |
| Volume（資料卷） | 容器生命週期之外的資料儲存；保存 PostgreSQL 資料目錄 |
| Environment variable（環境變數） | 啟動時注入設定，例如密碼、DB 連線參數、CPU 執行緒數 |

### Image、Dockerfile、Container 的關係

可以把 Dockerfile 看成配方、Image 看成做好的執行模板、Container 看成正在執行的實例。
`docker compose build` 根據 Dockerfile 建立 Image；`up` 根據 Image 建立並啟動 Container。
改本機程式後，容器不會自動看到變更：這裡使用 COPY 將程式放入 Image，必須重新 build。

後端 Dockerfile 先建立輕量依賴，再分成 service 與 worker targets；依賴層都位於程式碼 COPY 之前。
只改程式碼時可重用快取。僅 Worker 安裝 PyTorch CPU，API／migration／事件程序使用沒有模擬依賴的 service。
兩種映像應由同一個來源版本建置，各自指定 command。
後端用一般使用者執行，`init: true` 協助處理子程序回收。

`.dockerignore` 採用允許清單，只送入必要的 runtime 程式、migration、兩個 frozen 模型。
不把 `.venv`、`.env`、研究輸出、訓練資料或歷史 artifacts 打包進 Image。
現有依賴範圍與基底 tag 並非全部鎖版，重新下載建置不保證逐位元一致；
正式研究仍需記錄套件版本、Image digest、平台與來源 commit。

### Network：localhost 為什麼容易用錯？

每個容器都有自己的網路空間。在 API 容器內，`127.0.0.1` 指向 API 自己，並不指向 DB。
所以 API 連 DB 使用 `host=postgres`，NGINX 連 API 使用 `api:8766`。
Compose 網路會提供服務名稱的 DNS 解析；瀏覽器位於主機，不能拿 Docker 服務名稱當公開網址。
見 [Compose networking 官方說明](https://docs.docker.com/compose/how-tos/networking/)。

`127.0.0.1:8080:80` 表示「主機 loopback 8080 → 前端容器 80」。
API 沒有發布主機 port；容器網路仍能存取 8766。DB 保留 `127.0.0.1:5432:5432`，
方便沿用本機 Python、psql 與既有教學。若 port 衝突，可在 `.env` 改 `FRONTEND_PORT` 或 `POSTGRES_PORT`；
只改主機 port，容器仍用 80、8766、5432。

API 在容器內必須監聽 `0.0.0.0`，其他容器才連得到，因此新增 `--host` 參數；
直接執行 Python 的預設仍是 127.0.0.1。
NGINX 保留瀏覽器原始 Host（包含 port），使 API 的同源檢查正常運作；
並用 Docker DNS 動態解析 API，讓 API 容器更換 IP 後代理能重新解析。
參考 [NGINX proxy 模組](https://nginx.org/en/docs/http/ngx_http_proxy_module.html)。

### Volume：為什麼重建後資料仍在？

一般容器寫入層會隨容器刪除。這裡把 PostgreSQL 的 `/var/lib/postgresql/data`
掛載到具名 Volume `monitor_pgdata`；實際名稱通常是 `<Compose專案名>_monitor_pgdata`。
DB 容器刪掉後，新容器重新掛載同一個 Volume，就會讀到既有資料。
這裡保留舊 Compose 的資料卷 key 與 PostgreSQL 主版本 17，避免無意間切換儲存位置。

持久化成立的條件是使用同一個 Docker context、同一個 Compose project name、同一個 Volume。
換目錄名稱、改 `-p`、改 `COMPOSE_PROJECT_NAME` 或 Docker context，可能看見全新的資料庫；
應先確認原 Volume，而不是判定資料被刪掉。

保存的項目：設定、任務狀態、Worker ID、成功結果與失敗原因。
容器 console log、既有即時監控的記憶體快照不會因此自動成為研究 artifacts。
備份可用 `docker compose exec -T postgres pg_dump -U wrsn -d wrsn_monitor > backup.sql`，
自行保存於 Git 忽略的位置；不要把備份或密碼加入 Git。

### Environment variable：三個不同層次

1. `.env` 先由 Compose 讀取，供 `${POSTGRES_PASSWORD}` 等變數替換。
2. `environment:` 才決定哪些值傳入容器。`.env` 不會無條件全部注入每個容器。
3. 應用程式從自己的環境讀取 `DATABASE_URL`，libpq 透過 `PGPASSWORD` 取得密碼。

Compose 的 `DATABASE_URL` 使用 libpq key/value 格式，固定 `host=postgres`，
密碼獨立放在 `PGPASSWORD`，不必為容器 URI 處理密碼特殊字元。
`.env.example` 中的 URI 用於主機 Python，Compose 不使用這個主機 URI。
Shell 環境可以覆蓋 `.env` 的替換值；排錯時留意終端機是否殘留 `POSTGRES_PASSWORD`。
見 [Compose 環境變數優先順序](https://docs.docker.com/compose/how-tos/environment-variables/envvars-precedence/)。

環境變數不等同密碼保險箱：有 Docker 管理權限者能查看容器設定。
`docker compose config` 可能展開密碼；只驗證語法時用 `docker compose config --quiet`。
PostgreSQL 的 POSTGRES_PASSWORD 用於新資料目錄初始化；已有 Volume 時更改 `.env`
不會改 DB 既有帳號密碼。需要同步輪替 DB 密碼，不能靠刪除 Volume 解決。

## 啟動順序、健康檢查與故障邊界

順序為 `postgres healthy → migrate exit 0 → API / Worker → API healthy → frontend`。
單純 `depends_on` 不代表資料庫可以接收連線，因此 DB 使用 pg_isready；
migration 必須成功退出，API 與 Worker 才可啟動。migration 本身有交易與 advisory lock，
重跑只套用尚未記錄的版本。這是 [Compose 啟動依賴條件](https://docs.docker.com/compose/how-tos/startup-order/) 的用途。

`--wait` 等待有 healthcheck 的服務健康及其他服務 running；
Worker 沒有工作時仍正常等待，真正的工作能力應用短程任務驗證。
API `/health` 表示 HTTP 程序已啟動；啟動前會驗 schema，但該端點不會每次查 DB。
因此 DB 在啟動後故障時，API 仍可能 healthy，而資料 API 回覆 503。
healthcheck 失敗本身不會觸發重啟；`restart: unless-stopped` 主要處理程序退出。
Worker 遇 DB/commit 錯誤會退出，避免盲目重做，之後由容器 restart policy 重啟。

正常 SIGTERM 會取消模擬並嘗試把工作標記失敗，Worker 有 30 秒寬限。
SIGKILL、斷電或 DB 中斷仍可能留下 running 任務；目前沒有 lease 或自動重送機制。
資料仍在不等於任務保證執行一次或自動復原，詳見 [交易與 Worker 指南](transaction_workers.md)。

## 驗證

```bash
python3 scripts/check_compose.py
# 以下會替換本專案所有容器；請在沒有長任務時執行。
python3 scripts/check_compose.py --recreate
```

腳本透過前端代理新增唯一名稱的設定、以相同冪等 key 送件兩次、確認只有同一個任務 ID，
等待真實 Worker 完成並檢查 250 個感測器與 scenario hash。
`--recreate` 再執行 `up --force-recreate --wait`，驗證設定與完整任務結果逐欄位相同。
腳本留下兩筆資料作為證據，不會刪 Volume。

### 本次實測紀錄（2026-12-04）

- 來源基準 commit：`2978dc29dc9a7d6f83e9c3bfab24cb854598a931`，包含本次及既有未提交工作目錄變更；不是乾淨 commit 的重現聲明。
- 平台：Docker Desktop 4.39.0、Engine 28.0.1、Compose 2.33.1、Linux arm64 容器。
- 後端：Python 3.12.16、torch 2.15.0+cpu、numpy 2.5.5、aiohttp 3.14.5、psycopg 3.3.9；PostgreSQL 17.12。
- 後端 Image ID：`sha256:d0285de6657fe169ed4c1c03ea485e3f250f2e00cea1b55bccc6be2029a1a140`。
- `docker compose build` 與 `up -d --wait` 成功；migration exit 0，API、前端、DB healthy，Worker running。
- `python3 scripts/check_compose.py --recreate` 成功；seed=603、horizon=1、edge_budget=8、interval=0.01。
- 持久化證據：設定 `384176ff-c63c-4d15-b3b6-2b2cca8cdc53`、任務 `7aedfe09-1fe4-47fc-81a9-423753128165`；重建後內容相同。
- 本機 `.venv` 執行 monitor/settings/jobs 測試，連線本次 PostgreSQL 的隔離測試 schema：25 passed；release tests：3 passed。
- `node --check docker/frontend/app.js` 與 `git diff --check` 通過。
- 瀏覽器控制 host 無法使用，未完成畫面與瀏覽器點擊 QA；已驗證靜態頁 HTTP、同源代理、API、真實 Worker 與持久化。
- 範圍限於本機短程流程與容器重建；未宣稱長程研究結果、跨平台逐位元一致、斷電復原或正式環境可用性。
