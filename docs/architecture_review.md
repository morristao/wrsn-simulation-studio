# 任務平台架構：從實際失敗情境理解取捨

盤點日期：2026-12-06（Asia/Taipei）。來源為 commit
`2978dc29dc9a7d6f83e9c3bfab24cb854598a931` 加上目前未提交工作目錄。
這是工程架構檢視，沒有改動模擬物理、研究結果或 frozen checkpoints。

## 先說對目前的系統

目前後端是 **aiohttp + psycopg + 手寫 SQL migration**，不是 Flask、SQLAlchemy 或 Alembic。
目前任務入口已整合設定 CRUD、地圖、抽樣快照回放與人工復原；Python task API 與 NGINX 使用相同靜態資產。舊 WebSocket 入口只保留為單車參考工具。

```mermaid
flowchart LR
    B[瀏覽器] --> N[NGINX]
    N --> A[aiohttp API]
    A -->|設定 CRUD／建立 queued 任務| D[(PostgreSQL)]
    W[獨立 Worker] -->|原子領取／寫回終態| D
    W --> S[模擬子程序]
    D -->|同一交易寫入| O[(Outbox)]
    O --> P[事件 Producer]
    P --> K[Kafka]
    K --> C[統計 Consumer]
    C -->|去重與更新計數，同一交易| D
```

任務狀態以 DB 為準；Kafka 傳完成事件。DB 保存最終快照及每筆任務最多 300 筆抽樣畫面，不是完整物理事件紀錄。
平台中的多 Worker 是並行跑不同單車模擬，不能稱為已實作多充電器。

## 已避免的問題與付出的代價

| 設計／程式位置 | 避免什麼 | 代價與邊界 |
|---|---|---|
| `monitor/jobs.py`：交易提交後才回覆 API | 回 202 後才發現任務根本沒保存 | DB 無法提交時不能接受新工作；202 不代表成功完成 |
| `Idempotency-Key` + UNIQUE | HTTP 回覆遺失後重試建立重複工作 | 呼叫端必須沿用 key；前端 pending key 現存 sessionStorage，可跨同分頁重整；清除瀏覽資料仍會遺失 |
| `FOR UPDATE SKIP LOCKED` 原子領取 | 兩個程序根據過期 SELECT 同時領同一工作 | 不保證嚴格 FIFO；輪詢增加 DB 負載，需要量測再擴充 |
| 領取與完成使用短交易 | CPU 運算長時間占用 DB 連線與列鎖 | 領取提交後硬崩潰會留下 running，沒有自動重試 |
| 任務保存 payload 副本，trigger 禁止修改 | 修改設定後歷史任務的輸入跟著變 | 會重複保存設定；完整重現還需要程式、依賴與模型版本 |
| `monitor/database.py`：version 條件更新 | 兩人修改設定時後寫覆蓋前寫 | 衝突回 409，呼叫端仍需重新載入、決定如何修改 |
| `003_job_events.sql`：終態與 outbox 同交易 | DB 成功了，事件卻因程序崩潰永久漏發 | trigger 是隱含副作用，需 migration 與測試維護；outbox 需保存與清理政策 |
| `monitor/job_events.py`：去重與計數同交易，之後 commit offset | Consumer 重送造成重複計數 | 是此 DB 投影的冪等效果；不是所有外部副作用都 exactly-once |

PostgreSQL 當佇列讓任務狀態與領取共用交易，對目前規模容易理解。
若排隊量、輪詢壓力或排程要求增加，才比較專門佇列；換 Kafka 不會自動解決重試與重複執行。
同樣地，目前只有單一統計用途時也可直接查 DB；Kafka 的價值在練習獨立消費、重播與故障隔離，
代價是多一套服務、offset 管理與最終一致性。

## 尚未避免的問題：依需求逐項補

| 現況 | 可採取的下一步 | 為什麼不直接套上去 |
|---|---|---|
| SIGKILL 後可能永久 running；已有人工確認停止、標記失敗與重新送件 | 未來可加 heartbeat、lease、attempt token、受控重試與過期寫回防護 | lease 到期不代表舊程序已死；只加 timeout 重排可能產生兩份運算 |
| Consumer 遇不合法事件會退出，重啟後可能再卡同筆 | 隔離事件、告警與人工／受控重播 | 直接略過會漏統計；須先決定錯誤事件如何稽核 |
| 統計落後任務完成 | 顯示待統計量、監測最舊事件延遲 | 不應把暫時的統計差異誤判成任務失敗 |
| Publisher 等 Kafka ACK 時持有 DB 交易／列鎖 | 量測後比較批次發布或具 lease 的 outbox 領取 | 現版簡單且可去重；換短交易需處理 relay 崩潰與重送 |
| 領取索引只覆蓋 queued；歷史列表依建立時間排序 | 用實際資料 EXPLAIN ANALYZE 評估列表索引、游標分頁 | 多索引增加寫入與儲存成本；未量測不宣稱瓶頸 |
| 共用 DB 身分；同源檢查沒有帳號權限功能 | 對外提供前加入身分驗證、授權、限流與服務權限分離 | 本機展示的存取假設不能直接搬到公開服務 |
| Volume／PVC 持久化，尚非備份或 HA | 備份與還原演練，定義可接受資料損失及復原時間 | 多 API Pod 無法消除單一 DB／主機故障 |
| 無提交數量限制、執行期限與保留政策 | 定義資源配額、排隊上限、運算期限與清理政策 | 合法參數不代表運算成本可接受；門檻需要依測量制定 |

## 第一課：DB 壞了，為什麼不要一直重啟 API？

假設 API event loop 正常，但 DB 暫時不可用。重啟 API 通常無法修復 DB，
反而可能增加連線建立壓力。因此使用兩個訊號：

| 端點 | 檢查內容 | 故障反應 |
|---|---|---|
| `/health` | HTTP event loop 可以回應 | 作為 liveness，連續失敗達門檻才重啟容器 |
| `/ready` | migration 版本、設定／任務表讀取；包含 pool 等待的總上限 2 秒 | 回 503；Kubernetes readiness 失敗達門檻後不再向 Pod 送流量 |

原 Kubernetes 已經用 `/api/settings?limit=1` 做 DB readiness；本次改為專用端點，
不用回傳使用者設定，且對 pool 等待加上整體上限。
Compose 現有 healthcheck 仍使用 `/health`，意義是程序存活；不要把它說成整套服務可用。
前端 NGINX 自己的 `/health` 也只代表靜態服務存活。

`/ready` 不檢查 Worker、Kafka、DB 寫入能力或磁碟可用空間。
Worker 暫停時仍可接受排隊，Kafka 暫停時仍可完成任務；若把所有元件綁進同一 readiness，
會讓可繼續提供的功能也停止服務。另需任務排隊時間、Worker 心跳與事件延遲等營運指標。
Readiness 是抽樣觀察，不保證下一個請求必定成功；請求本身仍需錯誤處理。
Probe 行為依據 [Kubernetes 官方文件](https://kubernetes.io/docs/concepts/workloads/pods/probes/)。

故障練習使用 `tests/test_jobs.py::test_readiness_pool_exhaustion_and_recovery`：
占滿隔離測試 pool → `/ready` 回 503、`/health` 仍 200 → 釋放連線 → `/ready` 恢復 200。
另外 `tests/test_health.py` 驗證 DB 錯誤、schema 不符、逾時及恢復，不將連線細節回傳給呼叫端。

面試練習：請用自己的話依序解釋「檢查什麼 → 失敗後誰做什麼 → 為什麼這樣做 → 仍沒保證什麼」。
如果能解釋為什麼不把 Kafka 放進此端點，就比只背 liveness/readiness 定義更扎實。

## 後續學習次序

每次選一個情境，先預測交錯時序，再看 SQL／程式、執行故障測試，最後討論替代設計。

1. HTTP 回覆遺失：冪等 key 放哪裡、何時清除、重整頁面怎麼辦。
2. 兩個 Worker 同時領取：列鎖、隔離層級、commit 前後的崩潰差異。
3. Worker 硬崩潰：最多嘗試一次與可重試之間的取捨，再設計 lease／過期寫回防護。
4. Kafka 重送：outbox、DB 去重、offset 提交的三個崩潰窗口。
5. 部署與容量：Pod 補回、資料復原、資源上限與壓力測試各自驗證什麼。

## 本次驗證範圍

2026-12-06：以獨立 PostgreSQL 17 Docker 容器及每個 case 的隨機 schema 執行
`test_health.py`、`test_jobs.py`、`test_settings.py`、`test_job_events.py`、
`test_monitor.py`、`test_release.py`，結果 **42 passed、1 skipped**。
略過的是未提供 `TEST_KAFKA_BOOTSTRAP_SERVERS` 的真實 broker 測試；
不宣稱此次重新驗證 Kafka 網路傳輸。測試容器使用暫存資料目錄，結束後已移除。
Python compileall 及 `git diff --check` 通過。
此輪沒有重建既有 Compose／Kubernetes 部署，也未進行真實 DB 斷線或叢集流量切換演練。
