# SUPER_MULTI_WRSN

以 LP-BTS 為起點的 Multi Charger WRSN 研究專案。

## 目前狀態

2026-10-16 建立獨立 Git repository；目前程式仍是原版單充電器 LP-BTS。
尚未實作或驗證多充電器功能，不能將現有輸出當成 Multi Charger 結果。

- 起始來源：本機 `../LP-BTS`。
- 來源 commit：`0a5bd7b3472aa62f78fdcd05679a48e9fc754cb8`。
- 保留來源 Git 歷史、LICENSE、原始 simulator、LP-BTS 方法與 frozen checkpoints。
- Git objects 獨立複製，沒有使用 shared object store 或 alternates。
- 工作分支：`research/multi-charger`。
- 沒有設定 remote，也沒有推送到外部服務。
- 原有 SUPER_WRSN、V2 與 LP-BTS 均保持原樣。

原始安裝、評估與訓練說明見 [LP-BTS upstream README](docs/LP_BTS_UPSTREAM_README.md)。

## 後續開發順序

1. 驗證原版 release checks，建立固定單台案例作為 regression baseline。
2. 定義多台共同時間軸、重疊充電、能量守恆、同時事件順序及返航規則。
3. 建立各自規劃、固定分區與預約協調的比較基準。
4. 擴充全體 charger 狀態、模型特徵、搜尋環境與訓練流程。
5. 比較固定每台資源與固定總資源兩種實驗條件。

本次只建立專案，未修改模擬器行為、未重新訓練、未執行正式實驗。
