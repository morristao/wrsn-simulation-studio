# 候選篩選模型首次訓練：固定契約

2026-10-18，使用者已授權開始訓練；這是開發pilot，不是confirmatory實驗。
原版單車物理、policy與critic checkpoint均保持不變。所有新資料與模型放在Git忽略路徑。
source commit及實際未提交程式hash由manifest記錄，source.zip封存實際原始碼。

## 部署時的預處理

每次真實動作前，只在根狀態生成完整原版候選；每個候選是實際停靠座標，
可充電對象不限三個。以18維當前狀態特徵輸入4,801參數的共享MLP，
搭配候選集合mean/max context，產生一個保留分數。
依分數降冪選32個位置，canonical ID打破同分；沒有隨機抽樣或新造座標。

18維：x、y、車到位置距離、基地距離、覆蓋比例、接收者平均/最低電量比例、
平均缺電比例、最低/平均剩餘壽命、危急比例、平均有效耗電率、最大/平均接收距離、
目前時間、剩餘時間、車電量比例、網路存活比例。正常化與模型見`root_pool.py`。
TTD由剩餘能量除有效耗電率估算；不是預知未來的標籤。

整次PUCT共用這32個位置，每個節點只對剩餘可服務位置算原policy prior；
接收者、能量和時間持續更新。預設同一條模擬路徑不重訪同一位置；
2048 edge tokens、depth ceiling16，執行第一個動作後重規劃。
這輪未加幾何多樣性重排、候選生成前壓縮或主動回基地動作。

## 情境與資料切割

每個情境250 sensors。uniform horizon30000秒；clustered使用原訓練情境、20000秒。
兩族的感測/轉送設定也不同，不能把跨族差異全歸於幾何分布。

| family | train | validation | test |
|---|---|---|---|
| uniform | 1800–1805 | 1810、1811 | 1900、1901 |
| clustered | 1820–1825 | 1830、1831 | 1920、1921 |

不用600–629 confirmatory bank，不使用上一輪700/900系列作本次訓練。
以完整episode ID分割，避免同一網路不同時間狀態洩漏。

用原版LPBTS、32 edge tokens的低預算行為策略跑真實事件模擬，
保存首次決策，以及第一次決策時間≥horizon/3、≥2horizon/3的狀態。
低預算只用於蒐集狀態，不能稱為2048預算的原版效能基線。
預期36 train、12 validation、12 test狀態；若情境沒有到達某門檻決策，記錄缺失，不偽造狀態。
每個情境使用獨立spawn process，避免模組config污染。

## 離線近似老師：明確的弱監督定義

1. 根狀態生成完整候選一次，**每個候選都做實際一步transition和frozen critic評分**。
2. beam width8，最多4步，同一路徑不重訪同一位置。
3. 更深的每個beam節點最多展開64個根位置：一半依根的一步評分，
   一半依目前接收者缺電/TTD/行車時間的便宜規則；去重後用當前規則補滿。
4. 每層保留最高分路徑，且每個首動作最多一條prefix，避免beam全被同一首動作占滿。
5. 所有評分用既有critic；物理終局用實際存活比例。這不是精確最優老師。
6. 最後最多8條路徑，每個位置的target為其出現路徑比例。
   例如A→B→C與A→D→C，得到A=1、B=.5、C=1、D=.5。

**target=0表示沒有出現在這批近似老師的elite路徑裡，不表示這個位置被證明不好。**
所有根動作都被實際評估，因此這輪的observed mask全為true；
但根的一步評估不代表它所有未來用法都被搜尋。這仍然是受限老師的經驗蒸餾標籤，
可能把有用但老師漏掉的位置標為0，是這次pilot最主要的風險。
未來若有根候選沒評估，必須mask為未知，不能直接塞0計loss。

這個可重現的近似定義取代「尚未確定負例就停下」的先前狀態；
先驗證它能否學習和泛化，不因使用者授權就聲稱標籤有最優性。
沒有把上一輪未訪問的動作當負例，也沒有直接模仿舊policy top32。

## 模型與訓練

現有`CandidateSelector`，width32、18維輸入、兩層encoder，加mean/max set context及MLP head。
masked balanced soft-label BCE，Adam lr1e-3、gradient clip5、每個決策一次update。
固定seed1710、120 epochs、單執行緒；保留validation loss最低的checkpoint。
不以test結果選epoch、改特徵或調整老師。
recall32定義為選中32個所包含的老師positive target mass除全部positive mass。
候選可能互相重疊，所以高recall不等於真實存活率提升。

## 固定模型後的測試

只重播test的early/late狀態，預期8個相同狀態×4個方法=32次決策：

- release：原版逐節點抽K32，2048 tokens。
- control：舊policy根top32，整棵樹固定集合。
- learned：新selector根top32，整棵樹固定集合。
- oracle：老師membership根top32，僅為不可部署診斷，不當真實上限或最優解。

每個方法在相同state、相同物理與checkpoint下重播。串行、單執行緒、先暖機、輪替方法順序。
記錄時間、teacher recall、深度、policy/critic calls、tokens及首動作transition。
release使用planner seed301。固定集合方法無抽樣。
一步後的critic或存活數因經過時間不同，不能當成完整episode品質比較。
這輪先完成模型訓練與matched-state驗證，**不宣稱完成新模型完整閉迴路存活率實驗**。

## 重現

```bash
.venv/bin/python scripts/run_selector_pilot.py --phase collect \
  --workers 6 --out results/selector_pilot_v1
.venv/bin/python scripts/train_candidate_selector.py \
  --data results/selector_pilot_v1/labels_train_validation.jsonl \
  --out checkpoints/trained/selector_pilot_v1 --epochs 120 --seed 1710
.venv/bin/python scripts/run_selector_pilot.py --phase replay \
  --out results/selector_pilot_v1 --checkpoint checkpoints/trained/selector_pilot_v1/selector.pt
```

若source或協定改變，使用新目錄；不能混用先前實作結果。
pilot前測與正式資料目錄分開。保留原始資料hash、checkpoint hash、實際seeds與缺失情況。
