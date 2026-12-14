# Kafka 任務事件：從完成任務到可靠統計

本功能接在既有 PostgreSQL 任務系統之後，不改模擬物理、模型、任務領取規則或研究結果。
「完成事件」在本系統表示任務進入終態，包含 `succeeded` 與 `failed`；統計分開記錄兩者。
統計是任務營運資訊，不能拿來解讀為研究方法的成功率。

## 1. 先看資料怎麼流

```mermaid
flowchart LR
    U[瀏覽器] --> A[Task API]
    A --> Q[(PostgreSQL 任務佇列)]
    Q --> W[Task Worker 執行模擬]
    W --> T[同一 DB transaction]
    T --> R[(任務終態與結果)]
    T --> O[(Outbox 待發布事件)]
    O --> P[獨立 Producer relay]
    P --> K[Kafka Topic / 3 partitions]
    K --> C[Statistics Consumer group]
    C --> X[同一 DB transaction]
    X --> I[(Processed events 去重表)]
    X --> S[(Statistics 統計表)]
    X --> F[DB commit 後提交 Kafka offset]
    S --> A
    A --> U
```

既有 Worker 仍從 PostgreSQL 領任務。Kafka 這一層負責傳遞「任務已結束」的事實。
CPU 密集的模擬與統計消費各有自己的程序；增加統計需求時不必讓模擬 Worker 等待它。
頁面每兩秒讀一次統計 API；統計屬於**最終一致性**，可能暫時落後任務狀態。

## 2. 七個核心概念，對應本次實作

| 概念 | 意義 | 在本系統的位置 |
| --- | --- | --- |
| Producer | 將事件寫入 Kafka 的客戶端 | `scripts/task_events.py producer`，從 outbox 讀事件 |
| Consumer | 讀取事件並執行業務處理 | `scripts/task_events.py consumer`，更新 PostgreSQL 統計 |
| Topic | 一類事件的具名日誌 | `wrsn.jobs.completed.v1`，不是資料表，也不是讀完即刪的工作箱 |
| Partition | Topic 內可分配給 consumer 的有序日誌 | 本機建 3 個；只保證單一 partition 的順序 |
| Consumer group | 共同分攤同一訂閱進度的 consumer 集合 | 固定 `wrsn-job-statistics-v1`；同 group 分工，不會每人都收一份 |
| Offset | 某 partition 內一筆紀錄的位置；group 儲存下次讀取位置 | DB 成功提交後，才同步提交該訊息的下一個 offset |
| Idempotency | 同一業務事件處理多次，結果與一次相同 | `monitor_processed_job_events.event_id` 主鍵與統計交易 |

例如三個 partition、兩個同 group consumer：一個可能負責兩個 partition，另一個負責一個。
加入或離開 consumer 會發生 rebalance，重新分配 partition；過程中可能重讀已處理但未提交的事件。
超過三個 consumer 時，此 Topic 同時最多三個 consumer 分到 partition。
不同 group 可各自讀完整 Topic，適合未來的通知、稽核等獨立用途。
但本次統計只有**一份固定投影**，去重範圍也是全域；換 group 並不會另外建立一份新統計。

發布時使用 `job_id` 作為 Kafka key。同樣 key 在 partition 數固定時會被送到同一 partition。
本次每個任務只會有一個終態事件，因此統計不依賴跨 partition 順序；將來若擴充完整生命週期，
不能假設所有任務之間有全域順序，增加 partition 也會改變 key 的映射。

## 3. 為什麼要有 Outbox

直接在 Python 寫「先更新任務、再呼叫 Kafka」存在兩次獨立提交：

1. PostgreSQL 已成功提交。
2. 程序當機，Kafka 呼叫還沒發生。
3. 任務永遠完成了，但統計永遠缺一筆。

反過來先送 Kafka 也不行：資料庫可能最後回滾，卻已送出假的完成事件。
因此 migration 003 建立 `AFTER UPDATE` trigger，把任務終態與 outbox 寫入包在**同一筆 PostgreSQL transaction**。
任一寫入失敗，兩者都回滾；既有 `JobsRepository.finish()` 不需要連 Kafka。
直接以 SQL 執行既有合法終態轉移，也會產生事件。

Producer relay 用 `FOR UPDATE SKIP LOCKED` 取得一筆未發布事件，持有鎖直到 broker 回覆成功，
接著設定 `published_at` 並提交。多個 relay 可各自拿不同事件。
本教學選擇容易理解的逐筆發布；持有 DB connection 等待 ACK，吞吐較低，未來高流量可改成有租期的批次領取。

若 Kafka 收到事件、relay 尚未提交 DB 就當機，該 outbox 仍是待發布，下次會再送。
這就是刻意接受的 **at-least-once（至少一次）**：寧可重送，再由 consumer 去重。
`published_at` 只代表 broker 已確認發布，不代表統計已更新。

## 4. 事件契約與資料表

事件範例（UUID 與時間僅示意）：

```json
{
  "event_id": "ec97cf35-8c43-4ea3-a0d6-503c72a848a6",
  "job_id": "ec97cf35-8c43-4ea3-a0d6-503c72a848a6",
  "type": "job.completed",
  "version": 1,
  "state": "succeeded",
  "finished_at": "2026-12-05T10:00:00+00:00"
}
```

目前狀態機禁止終態任務再執行，所以一個任務恰好一個終態事件，`event_id = job_id`。
即使重送，ID 與內容都維持原值；不能每次重送就產生新 UUID。
若未來要重試同一任務，必須重新設計 attempt 與 event ID，不能沿用這個假設。
大份感測器結果不塞進事件；仍透過任務 ID 查既有結果 API。

| 資料表 | 內容與用途 |
| --- | --- |
| `monitor_jobs` | 任務真實狀態與模擬結果 |
| `monitor_job_outbox` | 待發布事件及成功發布時間；也是本機事件驗證來源 |
| `monitor_processed_job_events` | 已計入統計的 event ID，主鍵保護併發重送 |
| `monitor_job_statistics` | 單一全域彙總列：成功、失敗、最後更新時間 |

升級至 schema 3 時，migration 會替**歷史已結束任務補建事件**，全部經過同一消費流程。
因此剛啟動看到待發布／待統計數較大是正常的；不是只從今天開始計數。
Migration 是版本化、交易化的，重跑不會重建同一批事件。

## 5. Consumer 為什麼不會重複加一

每筆訊息依序進行：

1. 檢查事件型別、版本、UUID、終態。
2. 比對本機 outbox 原始 JSON，拒絕未知或內容不符的事件。
3. 在 DB transaction 插入 `monitor_processed_job_events`，使用 `ON CONFLICT DO NOTHING RETURNING`。
4. 只有實際插入新 ID 才更新統計；重複事件直接略過加總。
5. DB transaction 成功提交後，呼叫 `consumer.commit(message=..., asynchronous=False)`。

步驟 3 與 4 是同一筆交易，所以不會出現「ID 已登記但統計沒增加」的半套狀態。
兩個 consumer 同時遇到相同 ID，也由資料庫唯一約束協調，只有一個成功插入。
SQL 使用 `succeeded=succeeded+1` 的原子更新，不會在 Python 讀舊值後互相覆蓋。

`enable.auto.commit=false` 禁用自動提交；`enable.auto.offset.store=false` 禁用提前儲存讀取位置。
這裡 offset 不是防重複的業務主鍵：同一事件重送會拿到不同 offset，仍需同一 event ID 去重。

Producer 的 `enable.idempotence=true` 與 `acks=all` 提升 Kafka 傳輸重試可靠性，
卻無法防止程序重啟後從 outbox 再送一次的業務重複。
這也不是 PostgreSQL 與 Kafka 共用的分散式 ACID transaction；
本設計用至少一次傳輸＋交易去重達到「同一完成事件只影響這份統計一次」。
Kafka 的 transaction 無法自動讓任意外部 PostgreSQL 更新與 offset 原子提交。

## 6. 故障時會發生什麼

| 故障點 | 結果與復原方式 |
| --- | --- |
| 終態更新提交前當機 | 任務終態與 outbox 一起回滾；原有任務卡 running 的人工處理邊界仍存在 |
| Kafka 離線 | 任務仍可完成；outbox 累積；producer 發布失敗退出，Compose 重啟後重試 |
| broker ACK 後、outbox 提交前當機 | 事件可能再送；consumer 主鍵去重 |
| consumer DB 更新失敗 | 去重紀錄與加總一起回滾，offset 不提交 |
| DB commit 後、offset commit 前當機 | 重讀事件，但不再加總；然後提交 offset |
| offset 提交或 rebalance 出錯 | 程序退出重啟，已提交的 DB 結果受去重保護 |
| 壞 JSON／未知版本／與 outbox 不符 | 停止、不跳過 offset；檢查日誌與事件來源後修復，避免靜默漏算 |
| 單 broker 資料卷損毀或事件過期 | 不能承諾 Kafka 不遺失；需要從保留的 outbox 重新發布與備份復原 |

這個本機版本沒有 dead-letter topic、自動跳過壞訊息、監控告警或批次吞吐最佳化。
壞訊息會阻擋該程序持續處理，重啟並不會自動修復資料；這是避免悄悄漏統計的明確選擇。
不要刪去重表來「修復重複」：刪掉後再重播會重複加總。
也不要只換 group 就宣稱重建成功；重建新投影需要新的統計表與去重命名空間，
或受控地同時清空投影與去重資料再完整重播。後者不是本次提供的自動操作。

## 7. 操作：Docker Compose

已有 `.env` 就沿用；首次使用依 `.env.example` 設定本機密碼。

```bash
docker compose --profile events up -d --build --wait
# 頁面 http://127.0.0.1:8080
# 統計 API
curl http://127.0.0.1:8080/api/jobs/statistics
# 程序日誌
docker compose logs --tail=50 event-producer statistics-consumer
# Topic 與 partition
docker compose exec kafka /opt/kafka/bin/kafka-topics.sh \
  --bootstrap-server kafka:19092 --describe --topic wrsn.jobs.completed.v1
# Consumer group 的已提交進度與 lag
docker compose exec kafka /opt/kafka/bin/kafka-consumer-groups.sh \
  --bootstrap-server kafka:19092 --describe --group wrsn-job-statistics-v1
```

API 回覆：`completed`、`succeeded`、`failed`、`updated_at`、`pending_publish`、`pending_statistics`。
`pending_statistics` 包含所有尚未計入統計的 outbox，包括尚未發布的事件，**不可與 pending_publish 相加**。
Kafka consumer lag 是「還沒提交多少 transport records」，不等於待統計的不同任務數；
例如 DB 已完成、offset 還沒提交，lag 仍可能大於零。

```bash
# 同 group 增加 consumer；本 Topic 最多 3 個可同時分攤 partition
docker compose --profile events up -d --scale statistics-consumer=2
# 暫停統計後從頁面送一個短任務：任務應先完成，待統計增加
docker compose stop statistics-consumer
# 恢復後待統計應逐步歸零
docker compose up -d statistics-consumer
```

Kafka 使用 `monitor_kafkadata` 具名卷、PostgreSQL 沿用 `monitor_pgdata`。
停止使用 `docker compose down`；加 `-v` 會刪除資料，不是一般重啟方式。
本機 Kafka 是單節點 KRaft（broker 與 controller 同程序），不需要 ZooKeeper。
3 partitions、replication factor 1，保留 7 天；沒有多副本容錯、TLS 或驗證，僅綁定本機 host port。
`acks=all` 在一個 replica 時也只是這一台確認，不能抵抗該台磁碟遺失。
Outbox 與去重表暫不自動清除，資料量會持續增加；清除策略需要先訂定重播、稽核與備份契約。
目前既有 Kubernetes 教學部署沒有加入 Kafka；請用此 Compose 流程操作這項功能。

## 8. 操作：本機 Python 程序

```bash
.venv/bin/python -m pip install -r requirements-monitor.txt
# 在各終端機以自己的安全設定載入 DATABASE_URL；不要把真密碼寫進 Git
export KAFKA_BOOTSTRAP_SERVERS=127.0.0.1:9092
.venv/bin/python scripts/init_monitor_db.py
.venv/bin/python scripts/task_api.py
.venv/bin/python scripts/task_worker.py
.venv/bin/python scripts/task_events.py producer
.venv/bin/python scripts/task_events.py consumer
```

最後四個長駐命令分別在不同終端機執行，並確保各自有 `DATABASE_URL`。
Kafka broker 與 Topic 可用 `docker compose up -d kafka kafka-init` 啟動。
容器內連 `kafka:19092`，host 連 `127.0.0.1:9092`；
Kafka bootstrap 之後會使用 broker 的 advertised listeners，因此不能只隨意修改其中一邊位址。
使用自訂 `KAFKA_PORT` 時，host Python 的 bootstrap 也要對應修改。

## 9. 程式碼閱讀順序與驗證

1. `monitor/migrations/003_job_events.sql`：先理解終態 trigger、outbox、唯一鍵與統計表。
2. `monitor/jobs.py` 的 `finish()`：既有任務交易如何觸發事件寫入。
3. `monitor/job_events.py` 的 `publish_once()`：領取、送達確認、發布標記。
4. 同檔 `apply()` 與 `consume_message()`：去重／加總交易與 offset 提交的先後。
5. `scripts/task_events.py`：真正獨立程序、consumer group、錯誤退出與關閉。
6. `monitor/jobs_api.py`、`monitor/platform.js`：最終一致性的統計呈現。
7. `tests/test_job_events.py`：用故障注入驗證設計，而非只驗證正常 happy path。

```bash
# TEST_DATABASE_URL 請指向允許建立／刪除隔離 test schema 的資料庫
TEST_DATABASE_URL="$DATABASE_URL" \
TEST_KAFKA_BOOTSTRAP_SERVERS=127.0.0.1:9092 \
.venv/bin/python -m pytest tests/test_job_events.py tests/test_jobs.py tests/test_settings.py -q
```

測試會在唯一命名 schema 內驗證 DB transaction 回滾、併發重複消費、加總失敗、
ACK／offset 不確定時重試，另可用真 Kafka 發兩筆同 ID 事件並確認只增加一次。
真 Kafka 測試會建立唯一命名的臨時 Topic 與 consumer group，結束後刪除該測試 Topic；
不會把隔離 schema 的事件送進應用程式的正式 Topic。測試帳號需要建立與刪除 Topic 的權限。
另提供整個 Compose 服務的驗證（請在無其他任務完成的閒置時段執行）：

```bash
.venv/bin/python scripts/check_kafka_events.py
```

需要正確的 `DATABASE_URL` 與 `KAFKA_BOOTSTRAP_SERVERS`。這個工具透過 HTTP 提交一件短程任務，
等待獨立 consumer 統計，刻意再次發布同一事件，以額外的觀察 group 確認兩次送達，
並確認應用 group 已提交越過重送紀錄的 offset、總數沒有再增加。
會留下該短程任務作為驗證資料，不清空統計、不重設 offset。

沒有對應環境變數時，整合測試會明確 skip，不代表已完成服務整合驗證。

## 10. 本次實測紀錄

2026-12-05：使用真 PostgreSQL 與 Kafka，相關任務、設定、監控、release 回歸共 **39 passed，0 skipped**。
容器端到端驗證透過 API 建立 seed 603、horizon 1、edge budget 8 的短程任務，
觀察到同一事件兩次送達，應用 consumer 已提交超過重送紀錄的位置，完成總數仍為 2 → 2。
既有歷史任務也已經由 outbox 納入統計；頁面、API、producer、consumer 均啟動成功。

版本、來源 commit、受測檔案 SHA-256 與結果摘要見 [驗證紀錄](kafka_verification.json)。
這是本機可靠性與回歸驗證，沒有測量高流量吞吐、多 broker 容錯或 Kubernetes Kafka 部署。

### 2026-12-06 整合複查

Compose 的真實 PostgreSQL／Kafka 回歸測試再次通過：**39 passed，0 skipped**（12.48 秒）。
HTTP 提交短程任務 `60621efd-dd7b-41ee-b24a-bc0a53035a60` 成功完成；同一完成事件實際送達兩次，
應用 consumer 已提交越過重送位置，統計維持 **3 → 3**。檢查後待發布與待統計均為 0。
API、Worker、producer、consumer 容器內五個受查核心檔案與目前工作目錄 hash 相同；
前次驗證紀錄列出的檔案也都未改變。

**這份整合僅適用於 Compose。** Kubernetes 的 manifests 沒有 Kafka broker、producer relay 或
statistics consumer；現有 API Pod 的舊映像也沒有 `monitor.job_events` 或 Kafka client。
因此不能將本次 Compose 通過結果當成 Kubernetes 已整合的證據。本次複查未變更部署或應用程式。

Kafka 目前傳遞任務終態事件供統計，Worker 仍從 PostgreSQL 領取任務，尚未改成 Kafka 任務佇列。
測試輸出保留於 Git 忽略的 `.k8s-local/kafka-audit-20261206/`，
精簡結果與受查檔案 hash 見 [本次複查紀錄](kafka_integration_audit.json)。

參考官方文件：

- [Apache Kafka 設計與訊息投遞語義](https://kafka.apache.org/41/design/design/)
- [Confluent Python client：Producer、Consumer 與手動提交 offset](https://docs.confluent.io/kafka-clients/python/current/overview.html)
- [Apache Kafka 官方 Docker 指南](https://kafka.apache.org/41/getting-started/docker/)
