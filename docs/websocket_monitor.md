# WebSocket 即時監控：執行與架構說明

這是本機、單次模擬、唯讀的監控功能。沿用 frozen LP-BTS 單充電器模型與既有物理；
不是多充電器成果，也不是正式評估結果儲存器。

## 執行

```bash
.venv/bin/python -m pip install -r requirements-monitor.txt
.venv/bin/python scripts/monitor.py
```

開啟 http://127.0.0.1:8765 。每次啟動自動開始一個新 run；關閉網頁不會停止模擬。
Ctrl+C 關閉服務及它啟動的模擬子程序。完成後服務保留最終快照，直到關閉服務。
服務固定綁定 loopback，這一版沒有帳號認證或外部部署設定。

短程驗證可使用：

```bash
.venv/bin/python scripts/monitor.py --seed 603 --horizon 600 --edge-budget 64
```

`64` 是降低運算量的開發用預算，不是原版的 `2048` 評估設定。預設 horizon 是
30000 模擬秒；預設 interval 是 0.2 實際秒。間隔控制快照生產的最高頻率，不能保證
每 0.2 秒都有資料。搜尋還沒完成時沒有新的穩定事件邊界可供發布。

## 元件與資料流

```mermaid
flowchart LR
    S[模擬子程序：LP-BTS + 原版事件迴圈] --> O[穩定時間點 observer]
    O --> Q[跨程序佇列：最多一個完整快照]
    Q --> C[主程序：最新快照快取]
    C --> A[瀏覽器 A 的獨立發送工作]
    C --> B[瀏覽器 B 的獨立發送工作]
    A --> U[地圖、電量、抽樣曲線]
```

- `scripts/monitor.py`：參數、程序生命週期與啟動。
- `simulator/simulator.py`：可選的 `run(observer=...)` 觀測入口；原有 `run()` 呼叫仍可使用。
- `monitor/worker.py`：載入模型、建立 world、依實際時間節流、複製與驗證快照。
- `monitor/server.py`：HTTP、WebSocket、快取、跨來源限制、斷線與關閉。
- `monitor/index.html`：無建置工具的前端、Canvas 圖面、重連與狀態顯示。

網路服務使用 aiohttp 的 async HTTP/WebSocket API。CPU 密集的模型與搜尋在獨立
`spawn` 子程序中執行；因此不會直接堵住主程序的 async event loop。
參見 [aiohttp 官方文件](https://docs.aiohttp.org/en/stable/web_quickstart.html#websockets)。

## 重要設計節點

### 一、快照必須對應一致狀態

observer 的 `start` 在事件處理前呼叫；`update` 在該模擬時間點的所有事件及其同時間
後續事件全部處理完後呼叫；`completed` 在迴圈結束後呼叫。沒有改變既有事件排序。

這避免在扣電後、死亡事件處理前擷取半完成狀態。相同時間點若產生無限事件，原模擬仍
可能停滯，監控不會改寫這種物理／排程行為。observer 本身是同步 callback，必須保持
輕量且不能修改 simulator；唯讀是程式契約，不是 Python 權限隔離。

### 二、分開理解模擬時鐘與網路時鐘

`sim_time` 來自事件時間；節流採 `time.monotonic()`；`sent_at` 是 UTC 快照產生時間。
前端另顯示距離最近收到快照的秒數。搜尋花費十秒時，連線仍可運作，但模擬時間可能
沒有前進。沒有新快照不等於網路斷線，也不能只靠連線存在就判定模擬沒有卡住。

`HeartbeatEvent` 負責模擬耗能；WebSocket 的 15 秒 ping/pong 負責連線存活，彼此獨立。

### 三、背壓與慢客戶端隔離

跨程序 Queue 容量為 1，生產者在佇列滿時移除過期畫面快照；服務端保留一個最新快照。
每個連線各自每 0.1 秒檢查是否有新序號，傳送等待超過 3 秒會關閉該連線。
一個慢瀏覽器不會阻塞其他瀏覽器的發送工作。Queue feeder 尚未提供可讀資料時，生產者
可能短暫等待，所以這是容量受限的管道，不是硬即時或完全無阻塞保證。

顯示可以跳過中間狀態，正式科學事件紀錄不能依此丟棄。監控入口沒有寫入正式 episode
JSON；需要正式結果時使用原本 `scripts/evaluate.py`。前端曲線只反映收到的快照，且
最多保留 1500 點，不能用來替代正式 Alive-AUC。

### 四、重連的核心是狀態恢復

每則訊息都是完整快照，所以新連線直接取得快取即可，不依賴先前訊息。自動重連採
1、2、4 秒逐步退避，最高 30 秒，另加入隨機偏移。前端依 `run_id` 重置舊狀態，依
`seq` 忽略過期更新。序號跳號代表中間快照可能已合併，不應直接推論成網路遺失。

最終快照保存在記憶體中，服務關閉後不保留。重新啟動會建立新的 run，不會續跑舊模擬。
若未來採差異更新，就必須另外設計 `base_seq`、缺漏偵測與完整快照重同步。

### 五、協定與邊界

端點：

| 路徑 | 功能 |
| --- | --- |
| `GET /` | 本機監控頁 |
| `GET /health` | run_id、status、seq；代表服務可回應，不保證模擬正在前進 |
| `GET /ws` | WebSocket，立即取得最新快照並持續接收更新 |
| `GET /ws?run_id=...` | 限定此服務正在執行的 run；不符回應 404 |

服務只有一個 run，連線即訂閱它，沒有額外訂閱指令。瀏覽器 Origin 必須與 HTTP
服務同源，否則回應 403；沒有 Origin 的本機非瀏覽器 client 可連接。這不是使用者
認證。任何 client 文字或二進位指令都以 close code 1008 拒絕，服務不接受控制指令。

傳輸契約 `schema_version=1`、`type=simulation_snapshot`：

| 欄位 | 語義 |
| --- | --- |
| `run_id`, `seq` | 本次執行識別與遞增序號 |
| `status` | starting / running / completed / failed |
| `sim_time` | 最近處理的事件時間；完成時不強制改寫成 horizon |
| `horizon` | running/completed 快照的設定終止時間 |
| `sent_at` | running/completed 快照的產生時間，並非網路抵達時間 |
| `sensors` | id、位置、能量 J、最大能量 J、存活狀態 |
| `chargers` | id、位置、能量 J、最大能量 J、充電半徑 m |
| `alive_count` | 該快照中的存活數 |
| `metadata` | seed、搜尋預算；初始化後附 scenario、physics、模型 hashes |
| `error` | 失敗時的錯誤原因 |

starting 或初始化失敗時可能只有部分 metadata 及空陣列；前端必須容忍尚未初始化。
正式快照禁止 NaN/Infinity。JSON schema 是應用程式定義，WebSocket 協定只負責傳輸。
位置直接呈現既有模擬器在事件邊界保存的狀態，不做連續移動插值，也不重新解釋原版充電時間語義。

## 建議學習順序

1. **先追一筆資料**：從 `HeartbeatEvent` 扣電，走到 observer、snapshot、Queue、
   `SnapshotStore`、`send_str`、前端 `onmessage`，最後看 Canvas 如何重畫。
   先理解資料的來源與擁有者，比先背框架 API 更有用。
2. **async / await 與 event loop**：`await` 讓 I/O 等待時可處理其他連線；它不會自動
   把同步 CPU 搜尋變成平行工作。這正是此處使用獨立程序的原因。
3. **程序、序列化與資料所有權**：跨程序傳的是可序列化的值，不能共享正在被改動的
   simulator 參考。快照包含複製的原生 Python 數字、陣列與字典。
4. **背壓**：研究「生產比消費快時怎麼辦」。監控以最新狀態為優先；交易或完整事件
   稽核可能需要持久佇列與確認機制，不能直接套用丟棄中間快照的策略。
5. **分散狀態與重連**：連線恢復與應用狀態恢復是不同工作。完整快照先讓協定簡單可靠，
   有量測顯示傳輸量成為瓶頸後，再考慮 delta、二進位或壓縮。
6. **生命週期**：學會取消 async task、關閉 WebSocket、清理子程序，避免服務離開後
   模擬仍在背景運算。此版 Ctrl+C 會終止監控啟動的子程序，不提供續跑。

若日後加入暫停／繼續，需另設命令識別碼、回覆確認、允許的狀態轉移，以及在事件邊界
接收命令的控制通道；不可從 WebSocket handler 同時修改模擬器。

## 驗證範圍與限制

開發基底 HEAD：`2978dc29dc9a7d6f83e9c3bfab24cb854598a931`，工作區原有研究修改未提交；
這個 commit 並非所有既有修改的完整來源識別。監控未更動 frozen checkpoints。

```bash
.venv/bin/python -m pytest tests/test_monitor.py tests/test_release.py -q
```

測試涵蓋同時間後續事件、觀測前後物理一致、LP-BTS 搜尋動作一致、容量受限佇列、
WebSocket 最終狀態重連、來源限制、唯讀限制及子程序異常退出，共 9 項通過。
物理與決策一致測試使用 seed 603、
短 horizon 10/50 秒與搜尋預算 64，並非長程或跨平台等價證明。

另以真實 spawn 子程序執行 seed 603、horizon 600、edge budget 64，經 HTTP 和
WebSocket 收到 250 感測器／1 充電車的 completed 快照，重連取得相同快照。
JavaScript 通過 Node 語法檢查。瀏覽器工具回報 access host unavailable，未完成
實際視覺 QA；未做大量連線、長時間負載、TLS 或外部部署驗證。

## 後續擴充：PostgreSQL 設定管理

目前新增可選的設定 CRUD，詳見 [PostgreSQL 與設定管理](postgresql_settings.md)。
本文的「唯讀」仍指模擬狀態與 WebSocket：設定表單可以寫入 PostgreSQL，
但只供下次啟動使用，不會從 HTTP handler 修改執行中的模擬。
新增 `/settings.js` 與 `/api/settings` REST 端點；原有快照生命週期保持不變。
