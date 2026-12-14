# 本機 Kubernetes：部署、故障補回、更新與回滾

> 2026-12-06 更新：整合入口、schema 4、人工復原、可選 events profile 與拆分映像，請先讀 [最新平台操作](platform_operations.md)。文末較早日期的驗證數字是歷史紀錄。

沿用 Compose 的前端、任務 API、Worker 與 PostgreSQL；不改單車模擬、模型或正式研究設定。
這裡用 kind 在 Docker 中建立一個獨立的單節點叢集 `wrsn-local`，namespace 也叫 `wrsn-local`。
它使用自己的 PostgreSQL PVC 與隨機密碼，不連接或匯入 Compose 資料庫。

## 1. 啟動

需要 Docker 正在執行、Python 3、kubectl、kind。kind 安裝方式見
[官方 Quick Start](https://kind.sigs.k8s.io/docs/user/quick-start/)。
本教材實測用 kind 0.27.0、Kubernetes 1.32.2、kubectl 1.32.2；這是固定教學組合，
不是目前受支援版本的建議。若升級，請一起檢查 client/server 版本相容性。

在 repository 根目錄執行：

```bash
python3 scripts/k8s_local.py up
python3 scripts/k8s_local.py port-forward
```

本次實作將 kind 放在 Git 忽略的 `.k8s-local/bin/kind`；未全域安裝時使用：

```bash
python3 scripts/k8s_local.py up --kind .k8s-local/bin/kind
```

`up` 會建立／重用這個具名叢集、建置 v1 映像並載入節點、建立 namespace、首次產生 Secret、
套用 YAML，最後等待四個 Deployment 就緒。已有 Secret 時沿用，避免意外更換 DB 密碼。
重跑 `up` 會把 API 映像調回宣告的 v1，請不要在版本實驗進行到一半時重跑。

第二條指令保持終端機開啟；瀏覽 <http://127.0.0.1:18080>。
它只綁定 loopback，沒有公開到區域網路。Ctrl+C 只停止轉送，叢集內應用仍在執行。
8080 的既有 Compose 應用可以同時存在。

另開終端機設定操作範圍；腳本內也固定使用同樣的檔案、context 與 namespace：

```bash
export KUBECONFIG="$PWD/.k8s-local/kubeconfig"
kubectl --context kind-wrsn-local -n wrsn-local get pods,deploy,svc,pvc
kubectl --context kind-wrsn-local -n wrsn-local logs deployment/api -c api
kubectl --context kind-wrsn-local -n wrsn-local logs deployment/worker -c worker
```

部署檔分工：`k8s/backend.yaml` 是 API／Worker，`postgres.yaml` 是 DB／PVC，
`frontend.yaml` 是前端，`config.yaml` 是一般設定。`kustomization.yaml` 整合並指定 namespace，
同時從 `nginx.conf` 產生帶內容 hash 的 ConfigMap。

## 2. 架構與核心物件

```mermaid
flowchart LR
    B[瀏覽器 :18080] --> P[kubectl port-forward]
    P --> F[frontend Pod / NGINX]
    F --> S[api Service :8766]
    S --> A1[API Pod 1]
    S --> A2[API Pod 2]
    A1 --> DS[postgres Service :5432]
    A2 --> DS
    W[Worker Pod] --> DS
    DS --> D[PostgreSQL Pod]
    D --> V[postgres-data PVC / PV]
```

| 概念 | 此專案的用途 | 最重要的區別 |
|---|---|---|
| Pod | API、Worker、NGINX、DB 的執行單位 | Pod 可被替換，名稱、UID、IP 會改變 |
| Deployment | API 維持 2 個副本；其他各 1 個 | 宣告期望狀態，由 controller 持續協調 |
| Service | `api`、`postgres`、`frontend` 的 ClusterIP 入口 | 依 label selector 尋找 Ready endpoints，讓呼叫者不必記 Pod IP |
| ConfigMap | DB 主機／帳號、執行緒數、NGINX 設定 | 放非機密設定；環境變數只在程序啟動時讀入 |
| Secret | `db-secret` 的 `password` | 分開管理憑證；base64 是編碼，並非加密 |
| Probe | 啟動、接流量、程序存活檢查 | readiness 失敗移出流量；liveness 失敗才重啟容器 |
| PVC | 請求 2 GiB PostgreSQL 儲存空間 | 保存資料的生命週期獨立於 Pod；不是備份 |
| Rolling update | API 每次最多增加 1 個 Pod，保持原有可用數 | 新版本 Ready 後才逐步移除舊副本；仍需驗證應用相容性 |

### Pod 被刪除後，誰補回？

Deployment 管理 ReplicaSet，ReplicaSet 管理 Pods。當目前非終止中的副本少於期望值，
controller 建立新的 Pod；排程器選節點、kubelet 啟動容器。這是**建立替代實例**，
不是讓已刪除的 Pod 復活。容器本身崩潰時，kubelet 也可在同一 Pod 內重啟容器。
參考 [Deployment 官方說明](https://kubernetes.io/docs/concepts/workloads/controllers/deployment/)。

```bash
kubectl --context kind-wrsn-local -n wrsn-local get pods -l app=api -w
# 另一個終端機，先列出名稱，再選其中一個刪除：
kubectl --context kind-wrsn-local -n wrsn-local get pods -l app=api
kubectl --context kind-wrsn-local -n wrsn-local delete pod <其中一個API-Pod名稱>
```

會看到新名稱的 Pod，最後回到兩個 Ready API。直接刪 Deployment 則會刪除期望狀態，
不會再自動補回。兩個 API 都使用 DB 保存狀態，不依賴單個 API 的記憶體。

### Service 與 DNS

NGINX 代理 `/api/*` 到 `http://api:8766`，API／Worker 連到 `host=postgres`。
這些名稱由叢集 DNS 解析，瀏覽器仍只連本機的 18080。
Kubernetes 使用的 NGINX ConfigMap 覆蓋映像內 Compose 專用設定；
不能沿用 Docker DNS 的 `127.0.0.11`。API Service 的穩定 VIP 將流量導向可用副本。
`proxy_set_header Host $http_host` 保留瀏覽器的 Host（含 port），通過既有同源檢查。

`port-forward service/frontend` 實際選一個前端 Pod 建立通道，並不是正式外部負載平衡器。
選到的前端 Pod 被替換時需重開轉送；本練習更換的是後方 API Pod，前端通道會保留。

### 啟動順序與 Probe

Kubernetes 不使用 Compose 的 `depends_on`。API 與 Worker 各有一個 `migrate` init container，
migration init container 統一使用輕量 service 映像與同一 DB 憑證；成功結束後才啟動主容器，主 Worker 使用含推論依賴的 worker 映像。
DB 尚未就緒時初始化可能先失敗，kubelet 會退避重試。
既有 migration 以交易與 advisory lock 序列化，多個 API 同時初始化不會重複套用 schema。

API 的三種 Probe：

- **startup**：`/health`，最多約 120 秒；成功前暫不執行另兩種 Probe。
- **readiness**：`/ready`，每 3 秒檢查 migration 版本及設定／任務表讀取權限，整體等待上限 2 秒（包含等待 pool）。失敗回 503，Pod 經 Probe 失敗門檻判定後移出流量；檢查不回傳設定資料，也不驗證 Worker／Kafka 或 DB 寫入能力。
- **liveness**：`/health`，每 10 秒確認 HTTP event loop 能回應；不查 DB，避免 DB 故障造成 API 重啟風暴。

DB 使用 pg_isready 的 startup／readiness；沒有加入可能干擾復原的 liveness。
Worker 沒有 HTTP 健康端點，因此不加入無法證明工作進度的探針。
程序退出會由 kubelet 重啟，真正的消費能力用端到端短程任務驗證。
參考 [Probe 官方說明](https://kubernetes.io/docs/concepts/workloads/pods/probes/)。

## 3. 更新版本與回滾

先建置並載入示範 v2（未全域安裝 kind 時追加 `--kind .k8s-local/bin/kind`）：

```bash
python3 scripts/k8s_local.py demo-image
kubectl --context kind-wrsn-local -n wrsn-local set image deployment/api api=wrsn-service:k8s-v4 migrate=wrsn-service:k8s-v4
kubectl --context kind-wrsn-local -n wrsn-local rollout status deployment/api --timeout=180s
kubectl --context kind-wrsn-local -n wrsn-local rollout history deployment/api
kubectl --context kind-wrsn-local -n wrsn-local get pods -l app=api -o wide

kubectl --context kind-wrsn-local -n wrsn-local rollout undo deployment/api
kubectl --context kind-wrsn-local -n wrsn-local rollout status deployment/api --timeout=180s
```

示範 v2 加入映像版本 label，與 v1 有不同 Image ID，但程式功能相同；目的是實測映像替換及回滾。
真正發版時，修改程式、建立唯一新 tag、載入 kind，再同時更新主容器及 migration 的映像。
不要覆寫同一個 tag，因為 `IfNotPresent` 會重用節點快取，且 tag 相同不會觸發 Pod template 變更。
此範例先獨立練習 API；正式整套發版也需協調 Worker，並維持新舊版本可共存的 DB schema。

API 設定 `maxUnavailable: 0`、`maxSurge: 1`、`minReadySeconds: 3`：原本 2 個副本，
更新時最多 3 個非終止中的副本，新 Pod 連續 Ready 至少 3 秒後才縮掉舊副本。
終止中的 Pod 可能讓短時間實際程序數更高。需要預留 CPU／記憶體讓新 Pod 有空間啟動。

若新映像不存在或 Probe 一直失敗，rollout 會卡住並在期限後回報失敗；
**Deployment 不會自動回滾**，需要操作 `rollout undo`。
回滾只復原 Pod template，不會回復 DB 資料、migration、外部 ConfigMap 或 Secret。
所以資料庫 migration 必須考慮向後相容；不要把應用回滾當成 DB 還原。
參考 [官方更新流程](https://kubernetes.io/docs/tasks/run-application/update-deployment-rolling/)。

## 4. Secret、ConfigMap 與持久化

密碼首次由腳本隨機產生，經 stdin 傳給 kubectl，不寫入版本庫或命令列參數。
API／Worker 用 `PGPASSWORD` 讀同一個 Secret；DB 初始化使用 `POSTGRES_PASSWORD`。
環境變數形式的 Secret／ConfigMap 更改後，需重啟 Pod 才生效。
已有 DB 資料時，改 Secret **不會改 PostgreSQL 帳號密碼**，必須同步輪替資料庫憑證。
有叢集管理權的人仍能讀取 Secret；正式環境還需 RBAC、儲存加密與適當的憑證管理。
見 [Secret 官方說明](https://kubernetes.io/docs/concepts/configuration/secret/)。

NGINX 設定以檔案掛載，Kustomize 的 hash 名稱變動會更新 Pod template，觸發前端更換。
直接編輯已掛載的檔案型 ConfigMap 並不會讓 NGINX 自動 reload；請修改來源並重新套用。

PVC 交由 kind 的預設 StorageClass 動態配置 PV。DB Pod 更換時掛回 `postgres-data`，
設定、任務與結果會留下。PostgreSQL Deployment 使用 `Recreate` 及單副本，
避免 rollout 同時啟動兩個 DB 程序共用同一資料目錄；一般 Pod 刪除請使用正常 grace period，
不要對 DB 強制刪除後立刻啟動替代程序。

`ReadWriteOnce` 只限制單節點掛載，不保證同一節點只會有一個寫入程序。
此範例沒有 DB 高可用性：DB 更換時會短暫停止服務；kind 儲存位於 Docker 節點容器內，
刪除叢集可能連同資料消失，PVC／namespace 刪除也可能依 reclaim policy 刪除 PV。
見 [Persistent Volumes 官方說明](https://kubernetes.io/docs/concepts/storage/persistent-volumes/)。

備份先輸出到 Git 忽略的目錄：

```bash
mkdir -p .k8s-local/backups
kubectl --context kind-wrsn-local -n wrsn-local exec deployment/postgres -- pg_dump -U wrsn -d wrsn_monitor > .k8s-local/backups/monitor.sql
```

一般暫停可縮成 0，保留 PVC；恢復用 `up`：

```bash
kubectl --context kind-wrsn-local -n wrsn-local scale deployment/api deployment/worker deployment/frontend --replicas=0
kubectl --context kind-wrsn-local -n wrsn-local scale deployment/postgres --replicas=0
```

停止 Worker 可能中斷執行中的任務，請在沒有長任務時練習。
正常 SIGTERM 會取消子程序並嘗試記錄失敗；SIGKILL、節點故障或 DB 斷線仍可能留下 running。
目前無 lease／重新派送／fencing，所以補回 Worker Pod 不代表任務保證恢復或恰好執行一次。

## 5. 驗證與排錯

保持 port-forward 執行，另開終端機：

```bash
python3 scripts/check_kubernetes.py
python3 scripts/k8s_local.py demo-image --kind .k8s-local/bin/kind
# 會刪除一個 API Pod、更新並回滾 API，最後正常替換 DB Pod；避免同時執行長任務。
python3 scripts/check_kubernetes.py --exercise
```

檢查透過 NGINX 新增設定、冪等提交任務、等待真正 Worker 完成，確認 250 個感測器與 scenario hash。
`--exercise` 比較刪除前後 Pod UID，更新 API 到 v2，再指定原 revision 回滾；
同時每約 0.1 秒查 DB-backed API，記錄成功／失敗。最後更換 DB Pod，確認設定與完整結果相同。
資料庫重建後也會再送一筆短程任務，驗證 Worker 重新連線／重啟後可以繼續工作。
這是有限時間取樣，不是零中斷保證、壓力測試或跨節點容錯證明。

```bash
kubectl --context kind-wrsn-local -n wrsn-local describe pod <Pod名稱>
kubectl --context kind-wrsn-local -n wrsn-local get events --sort-by=.lastTimestamp
kubectl --context kind-wrsn-local -n wrsn-local logs <Pod名稱> -c migrate
kubectl --context kind-wrsn-local -n wrsn-local logs <Pod名稱> -c api --previous
kubectl --context kind-wrsn-local -n wrsn-local get endpointslices -l kubernetes.io/service-name=api
```

- `ImagePullBackOff`：確認新 tag 已用 kind load 載入正確叢集。
- `Pending`：看 describe 的排程原因、PVC 是否 Bound、預設 StorageClass 是否存在。
- `Init:CrashLoopBackOff`：讀 migrate 日誌，確認 DB／Secret／schema。
- `Running` 但 `0/1 Ready`：看 Probe 與 Service endpoints；Running 不代表可接流量。
- 18080 連不上：確認 port-forward 是否仍執行、是否占用 port。

實測結果見文件末尾的驗證紀錄；原始檢查輸出保留在 Git 忽略的 `.k8s-local/`。

### 驗證中的故障觀察

首次 DB Pod 更換後，直接讀完整結果得到 503；連線池當時正在丟棄舊連線並建立新連線。
檢查腳本因此將 **DB 替換之後** 的 502／503／504 視為暫時不可用，記錄並最多等待 60 秒；
資料內容不一致、其他 HTTP 錯誤仍立即失敗。API Pod 補回與版本切換期間仍要求取樣零錯誤。
這是補上復原等待，不是宣稱單一 DB 可以無中斷替換。

Worker 在 DB 中斷時會退出，由 kubelet 重啟；本次只在沒有執行中任務時更換 DB。
沒有驗證長任務在 DB 故障時自動恢復，既有 running 任務限制仍然適用。

Dockerfile 的依賴範圍與基底 tag 未全部鎖版，因此記錄本次映像識別與輸入 hash，
不宣稱未來重建逐位元一致；詳細基底限制見 [Compose 指南](docker_compose.md)。

### 本次完成驗證（2026-12-04，Asia/Taipei）

- 基底 commit：`2978dc29dc9a7d6f83e9c3bfab24cb854598a931`，加上既有及本次未提交變更。
- kind 0.27.0、Kubernetes／kubectl 1.32.2、Linux arm64 容器、PostgreSQL 17.12。
- API 維持兩個 Ready 副本；刪除一個後出現新 UID 的替代 Pod。
- v1 → v2 → 原 revision 的 v1 成功，主容器及 migrate init container 一起更新／回滾；
  runtime Image ID 確認不同。v2 僅為映像版本 label 示範，沒有功能差異。
- API Pod 補回、更新與回滾期間，**267 次 DB-backed HTTP 查詢成功，取樣錯誤 0 次**。
- DB Pod 正常替換後，原設定及完整任務結果逐欄位相同；本次最終重跑在 DB Ready 後未再遇到 503。
- Worker 在 DB 中斷後由 kubelet 重啟，之後提交的新任務成功完成。
- 任務參數：seed=603、horizon=1、edge_budget=8、interval=0.01；只作部署功能驗證。
- 使用本次 DB 的隨機獨立測試 schema 執行四個既有測試檔：**28 passed，0 skipped**；
  Kustomize、API server dry-run、Python 編譯與空白檢查通過。
- 叢集與 PVC 保留；API 已回滾到 v1；未修改既有 Compose 資料或推送外部服務。

詳細任務 ID、映像識別、部署檔及 runtime 輸入 hash 見
[精簡驗證摘要](kubernetes_verification.json)。未進行瀏覽器點擊 QA；已驗證靜態頁 HTTP、
同源代理、API、真實 Worker 與資料保存。這些結果不代表長程研究結果或正式環境可用性。
