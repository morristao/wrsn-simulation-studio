# 候選篩選模型：首次訓練與測試

2026-10-18。已完成模型訓練及8個held-out相同狀態、32次搜尋。
這輪沒有完成訓練後模型的完整閉迴路存活率比較，不能宣稱網路壽命提升。

## 預處理到底做什麼

每次真實決策生成完整原版停靠位置，轉成18維當前狀態特徵；
4,801參數MLP搭配整組候選mean/max摘要輸出分數，deterministic保留top32。
整次PUCT共用位置集合，不再逐節點生成完整候選或隨機抽樣。
各節點仍更新接收者並只對最多32個位置計算原policy prior；執行第一個動作後重規劃。
原版物理與frozen policy/critic不變，這次僅訓練額外的selector。

## 訓練內容

使用12個train、4個validation、4個test情境，兩類網路均為250 sensors；
實際狀態筆數：{'train': 36, 'validation': 12, 'test': 12}。完整seeds與設定見[固定協定](selector_pilot_protocol.md)。
狀態由32-token原版行為策略在真實事件模擬蒐集，該低預算策略不是效能基線。
老師先對全部根候選做一步物理模擬，再做width8、depth4的受限beam search。
target是位置在最多8條elite路徑的出現比例。0表示經驗樣本未出現，不是證明位置不好。
更深64個展開名額含手工急迫性規則，葉節點沿用舊critic，因此存在老師搜尋及模型偏差。

訓練120 epochs，seed1710，Adam lr1e-3，balanced soft-label BCE，單執行緒。
依validation loss選第 **54** 個epoch，未用test選模型。
checkpoint SHA256：`fea381d3583f2c4047156fdac613dbaefe44a8c4d21f0ab85f406956a0a25106`。

## 模型對近似老師的召回

| 資料 | 網路 | 狀態數 | 候選數均值 | 正向位置均值 | recall32 | 隨機32預期recall |
|---|---|---:|---:|---:|---:|---:|
| train | uniform | 18 | 1139.3 | 13.7 | 26.2% | 2.8% |
| train | clustered | 18 | 2295.7 | 15.8 | 25.7% | 1.4% |
| validation | uniform | 6 | 1088.2 | 14.8 | 22.4% | 3.0% |
| validation | clustered | 6 | 2102.8 | 16.2 | 14.1% | 1.5% |
| test | uniform | 6 | 1182.5 | 11.3 | 14.1% | 2.7% |
| test | clustered | 6 | 2308.2 | 15.5 | 9.4% | 1.4% |

隨機欄位是均勻不放回選32個的解析預期值，不是額外跑出的RL或MCTS方法。
recall是老師positive target mass，不是最佳解召回、分類準確率或網路存活率。
這是精確位置ID召回；選到附近、覆蓋相近的位置也可能有用，但不會算成命中，
同時覆蓋相同也不保證充電距離與路徑成本相同。
同一seed的多個狀態相依，不當作獨立統計樣本。

## 同狀態搜尋

每族2個全新test seeds各取early/late；串行、單執行緒、暖機後輪替方法順序。
全部2048 edge tokens，depth ceiling16，固定集合內禁止同一路徑重訪同一位置。
release的有效候選可能少於32，因為原版抽樣有放回；其他方法保留最多32個不同位置。
oracle使用老師標籤，不能部署，也不是最優性保證。

| 網路 | 方法 | 老師recall | 平均秒數 | 配對時間比 | 平均深度 |
|---|---|---:|---:|---:|---:|
| uniform | release | 0.0% | 19.60 | 1.000 | 2.161 |
| uniform | control | 1.6% | 5.44 | 0.282 | 2.300 |
| uniform | learned | 15.6% | 4.19 | 0.215 | 3.657 |
| uniform | oracle | 100.0% | 4.12 | 0.212 | 3.873 |
| clustered | release | 0.0% | 37.54 | 1.000 | 2.138 |
| clustered | control | 4.7% | 5.81 | 0.169 | 2.364 |
| clustered | learned | 10.9% | 4.74 | 0.138 | 3.350 |
| clustered | oracle | 100.0% | 3.90 | 0.114 | 4.404 |

配對時間比是每個狀態相對release的比值再平均，不是兩個平均秒數直接相除。
平均深度以simulation數加權；不是最大深度，也不是規劃的物理時間長度。
保留集合本身改變搜尋路徑，因此計算量與深度都須實測，不能只由候選數推論。

## 如何解讀

同樣使用固定32位置，較能隔離新模型影響的learned/control比較如下：

- uniform：learned相對control的老師recall差 +14.06 個百分點；配對時間比 0.769；平均每狀態深度差 +1.400。
- clustered：learned相對control的老師recall差 +6.25 個百分點；配對時間比 0.816；平均每狀態深度差 +1.016。

這次可以回答模型是否學會近似老師的偏好，以及固定集合下的推論成本和搜尋深度。
所有狀態都由低預算原版行為策略蒐集，尚未檢驗learned自身閉迴路造成的狀態分布偏移。
訓練集只有每族6個seeds，摘要特徵也沒有完整保留感測器圖及候選間互補關係。
如果learned比control的recall高，只能說更接近此老師，不能單獨證明決策更好。
如果時間下降，也可能來自固定候選重用；control提供拆解這個效果的參考。
下一步應以完整閉迴路、相同真實決策時間比較存活率與alive-AUC，
再決定是否增大訓練集、改善老師及加入覆蓋多樣性。
不能用本輪test結果回頭調模型後，仍把相同test稱為未見資料。

## 稽核與產物

已檢查episode分割、訓練資料hash、所有根動作已評估、路徑不重複、
測試state hash/root critic一致、checkpoint一致及edge/simulation計數。
蒐集行為策略fallback合計：0。
source commit：`2978dc29dc9a7d6f83e9c3bfab24cb854598a931`；未提交實作hash：`a0c0bf1d62fb75988185f83a8f190935c74ffe44e1f57ac3c031830ded933a57`。
原始資料及source.zip：`results/selector_pilot_v1/`；
模型：`checkpoints/trained/selector_pilot_v1/selector.pt`。這些大型產物不進Git。
圖表：`results/selector_pilot_v1/comparison.png`；精簡數值與hash另附summary。
