# 發布驗證

2026-12-14（Asia/Taipei）。這是系統功能檢查；不代表多充電器已完成或演算法效果保證。

## 已驗證

- 精簡分支：**45 個測試全部通過，沒有略過**，使用真實 PostgreSQL 與 Kafka。
- frozen 模型 SHA-256、單車世界重現、監控前後的決策及能量一致。
- 設定 CRUD、版本衝突、API／雙獨立 Worker、交易回滾、任務冪等、回放保存及復原。
- Kafka 事件重送去重，以及終態／outbox 的交易一致性。
- Node DOM 邏輯：不確定送件保留 key、回放 seek／play／live、人工復原限制。
- 精簡前的研究快照 `7027dfd` 為 80 項通過；發布分支排除實驗模組及其專屬測試。

單車功能抽查使用 seed 603、250 感測器與 frozen LP-BTS。
前次完整 30,000 秒測試在 edge budget=64 時完成 81 次決策、fallback=0；
此為功能測試設定，並非論文評估設定。發布版另重跑 200 秒、edge budget=2048 的入口檢查。
原始結果保留在本機 Git 忽略的 `results/`；本 repository 不附大量實驗資料。

## 已知邊界

- 演算法為 LP-BTS，沒有 HQRF／HQARRF；目前只支援單充電器。
- 額外的 30 感測器、seed 603、edge budget=2048 診斷在約 21,700 模擬秒後推進變慢，
  於 180 秒壁鐘診斷上限停止，未產生終局結果。此小型情境不在介面目前的固定 250 感測器設定中；
  不據此更改 frozen 模型或參考物理，也不宣稱所有情境都能快速完成。
- 本機曾因磁碟空間不足出現 Docker 映像匯入 I/O 錯誤，詳見本機研究分支歷史紀錄。
- 瀏覽器控制服務不可用且未取得原生電腦控制權限；HTTP／DOM 邏輯檢查不等於實際瀏覽器點擊或視覺驗收。
- 上游研究歷史、checkpoint 身分與授權保留；這次清理不重新訓練模型或修改模擬物理。

完整整合檢查方式見 [操作指南](operations.md) 與 `.github/workflows/verify.yml`。
發布建置、重建與產物摘要將保存在 [release-verification.json](release-verification.json)。
