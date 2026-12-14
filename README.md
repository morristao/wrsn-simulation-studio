# WRSN Simulation Studio

具備網頁操作介面的無線可充電感測網路（WRSN）模擬系統。
使用 **LP-BTS** 規劃單台充電車的移動與充電，透過前端查看地圖、電量、任務進度與回放。

## 功能

- 編輯並保存模擬設定，提交背景任務。
- 地圖呈現感測器、充電車、充電範圍及存活比例曲線。
- 查詢任務歷史、播放抽樣回放、下載回放 JSON。
- PostgreSQL 保存設定、結果與快照；獨立 Worker 執行模擬。
- 可選 Kafka 事件統計；一般操作不需要啟動 Kafka。

**目前支援單充電器 LP-BTS。沒有 HQRF／HQARRF，也尚未實作多充電器或演算法切換。**
上游 LP-BTS 是模擬與研究程式；本專案增加前端、API 與任務管理。

## 快速啟動

需要 Docker 與 Docker Compose。

```bash
cp .env.example .env
# 編輯 .env，將 POSTGRES_PASSWORD 改成本機密碼。
docker compose up -d --build --wait
```

開啟 **http://127.0.0.1:8080**，保留預設短程參數後點「提交模擬任務」。
預設 1 秒模擬只供確認流程；正式長程執行可把 horizon 設為 30000、edge budget 設為 2048，
所需時間取決於硬體、感測器狀態與搜尋預算。

```bash
docker compose down  # 保留資料；不要加 -v
```

## 結構與依賴

```text
瀏覽器 → NGINX → Python API → PostgreSQL
                                ↑
                          Python Worker → LP-BTS 模擬
```

| 目錄／檔案 | 用途 |
|---|---|
| `monitor/` | 前端、API、任務佇列、快照與資料庫 migration |
| `lpbts/`、`simulator/` | LP-BTS 推論與事件模擬 |
| `checkpoints/` | 兩個必要的 frozen 模型及校驗碼 |
| `scripts/`、`tests/` | 啟動、功能檢查與回歸測試 |
| `docker/`、`compose.yaml` | 容器打包與本機部署 |

API 只安裝 Web／資料庫套件；Worker 才安裝 CPU PyTorch、numpy、networkx。
Kafka client 僅裝在選配事件映像。前端使用原生 JavaScript 與 Canvas，沒有 Node runtime 或前端套件依賴。
不提交 `.env`、虛擬環境、資料庫、映像 tar、原始實驗資料或訓練輸出。

## 開發與驗證

使用 Python 3.12。Linux 原生安裝時，建立虛擬環境後先安裝 CPU 版 PyTorch，
再安裝開發依賴，避免帶入 CUDA 套件：
`python -m pip install --index-url https://download.pytorch.org/whl/cpu --no-deps 'torch==2.15.0'`。
macOS 可直接依下列步驟安裝；Docker 已自動處理 CPU 依賴。

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m pytest -q
node tests/test_platform_ui.cjs
```

真實整合測試需設定 `TEST_DATABASE_URL`；Kafka 測試另需
`TEST_KAFKA_BOOTSTRAP_SERVERS`。未設定時對應測試會略過。
完整 CI 會啟動資料庫與 Kafka，再檢查 API、獨立 Worker、回放及重送去重。

[操作與故障處理](docs/operations.md) · [驗證紀錄與限制](docs/verification.md) ·
[來源與模型身分](docs/PROVENANCE.json) · [上游 LP-BTS 說明](docs/LP_BTS_UPSTREAM_README.md)

MIT License。保留上游作者、授權與 frozen checkpoints；完整研究快照保留在 Git 歷史的 `7027dfd`；本機另保留 `research/multi-charger` 分支。
