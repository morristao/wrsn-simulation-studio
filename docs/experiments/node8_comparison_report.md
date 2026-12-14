# 原版LPBTS、固定32、逐節點8：閉迴路比較與停滯紀錄

2026-10-18。共18個episode紀錄：六個已封存原版基線、12個新實驗；
其中真正完成horizon為 **10/18**，其餘明列停止原因。
另做18次全新的同狀態串行搜尋。原版與frozen模型保持不變。

## 方法與公平性

- release：完整候選原policy評分，每個新節點有放回抽K32，原版PUCT。
- root32：既有selector在根取32個位置，整棵樹固定集合。
- node8：每個新展開節點，根據該節點state重新生成完整候選、selector評分取8個。

root32/node8不隨機抽樣，對保留位置計原policy prior，同一模擬路徑不重訪同一位置。
release不新增重訪限制。共用2048 edge tokens、depth ceiling16、原版充電與返航物理。
selector沿用上一輪第54 epoch，沒有針對node8重訓；其原訓練目標是根多步路徑membership。
這是三個整體方案比較，刷新方式、數量及重訪等因素尚未逐一消融。

每族3個開發seeds、250 sensors。uniform700–702跑30000秒；clustered900–902跑20000秒。
這些seeds沒有用來訓練selector，但已用於先前開發實驗，並非新的盲測或confirmatory bank。
兩族也有感測/轉送設定差異，不只幾何不同。

原版完整episode來自前一輪A組。已驗證原依賴source hashes、checkpoint、數值套件、
原產物hash與新方法的完整初始化及事件queue一致；新原版重播的動作及root critic亦與封存紀錄相符。
保留原來源及hash，不修改舊資料。原版完整episode wall time來自舊批次，
因此主要時間結論使用本輪六個相同early state的全新串行重播，而不直接比較跨批次wall time。

## 完成率與閉迴路結果

| 網路 | 方法 | 完成數 | 完成者存活率 | 完成者alive-AUC | 已用CPU秒 | 已執行平均決策數 |
|---|---|---:|---:|---:|---:|---:|
| uniform | release | 3/3 | 48.27% | 0.8120 | 1991.0 | 70.0 |
| uniform | root32 | 3/3 | 42.27% | 0.7848 | 661.4 | 145.0 |
| uniform | node8 | 0/3 | 未完成 | 未完成 | 687.9 | 29.7 |
| clustered | release | 3/3 | 56.40% | 0.8467 | 3712.5 | 69.7 |
| clustered | root32 | 1/3 | 53.20% | 0.8262 | 238.1 | 49.3 |
| clustered | node8 | 0/3 | 未完成 | 未完成 | 1406.8 | 34.3 |

存活率及alive-AUC只對完成者計算；未完成者不填0%，也不拿當下存活率冒充終局。
若完成數不同，表中平均值不是同一組seeds，不能直接推論優劣；以後面的完整配對為準。
CPU及決策數是已消耗的實際成本，未完成者只含prefix，不能當作整個horizon的省時。
詳細服務能量、移動與返航次數在CSV；失敗prefix的這些值也不是整episode總量。

### 停止原因

- clustered seed900 node8：stalled，停止於模擬時間 2116.848 秒，已做 35 次決策；原因 `{"kind": "stalled", "time": 2116.8476049871942, "decisions": 35, "window": 24, "advance_seconds": 25.091962339690326}`。
- clustered seed900 root32：stalled，停止於模擬時間 4233.325 秒，已做 38 次決策；原因 `{"kind": "stalled", "time": 4233.324946873777, "decisions": 38, "window": 24, "advance_seconds": 11.692133938194274}`。
- clustered seed901 node8：stalled，停止於模擬時間 2290.025 秒，已做 33 次決策；原因 `{"kind": "stalled", "time": 2290.02535773466, "decisions": 33, "window": 24, "advance_seconds": 19.66119093984662}`。
- clustered seed902 node8：stalled，停止於模擬時間 2233.613 秒，已做 35 次決策；原因 `{"kind": "stalled", "time": 2233.612968198925, "decisions": 35, "window": 24, "advance_seconds": 12.243750007912695}`。
- clustered seed902 root32：stalled，停止於模擬時間 4688.194 秒，已做 45 次決策；原因 `{"kind": "stalled", "time": 4688.1943695868795, "decisions": 45, "window": 24, "advance_seconds": 14.25114716663029}`。
- uniform seed700 node8：stalled，停止於模擬時間 1388.096 秒，已做 31 次決策；原因 `{"kind": "stalled", "time": 1388.095761086552, "decisions": 31, "window": 24, "advance_seconds": 11.535807566287758}`。
- uniform seed701 node8：stalled，停止於模擬時間 1046.182 秒，已做 30 次決策；原因 `{"kind": "stalled", "time": 1046.1823373951383, "decisions": 30, "window": 24, "advance_seconds": 11.196875003277228}`。
- uniform seed702 node8：stalled，停止於模擬時間 927.290 秒，已做 28 次決策；原因 `{"kind": "stalled", "time": 927.2897647936999, "decisions": 28, "window": 24, "advance_seconds": 11.468750016652507}`。

v1前測觀察到反覆微小服務後中止，source/progress與原因保留在原目錄。
v2才加入實驗層guard：24個真實動作只前進≤30秒，或超過1024決策／7200 CPU秒，就保存prefix並停止。
這是看過前測之後的修訂，非原先預註冊門檻；沒有更改任何模型動作或模擬物理。
stalled表示在此門檻下沒有實用進展，不能據此證明它在無限時間下永遠不會完成。
resource_limit則是本輪資源截斷，不能當作終局表現。未完成結果具有選擇性缺失。

最後窗口的行為診斷（電量由實際決策snapshot計算，不是從神經網路分數推測）：

- clustered seed900 node8最後24個動作：1個不同位置／1個覆蓋集合，所選位置接收者平均電量比例 1.000，計畫移動距離中位數 0.000000m；搜尋平均深度 4.47，模擬路徑對應物理未來平均 510.46秒。
- clustered seed900 root32最後24個動作：1個不同位置／1個覆蓋集合，所選位置接收者平均電量比例 1.000，計畫移動距離中位數 0.000000m；搜尋平均深度 3.31，模擬路徑對應物理未來平均 722.32秒。
- clustered seed901 node8最後24個動作：1個不同位置／1個覆蓋集合，所選位置接收者平均電量比例 1.000，計畫移動距離中位數 0.000000m；搜尋平均深度 4.43，模擬路徑對應物理未來平均 663.22秒。
- clustered seed902 node8最後24個動作：1個不同位置／1個覆蓋集合，所選位置接收者平均電量比例 1.000，計畫移動距離中位數 0.000000m；搜尋平均深度 4.34，模擬路徑對應物理未來平均 339.47秒。
- clustered seed902 root32最後24個動作：1個不同位置／1個覆蓋集合，所選位置接收者平均電量比例 1.000，計畫移動距離中位數 0.000000m；搜尋平均深度 4.55，模擬路徑對應物理未來平均 951.15秒。
- uniform seed700 node8最後24個動作：1個不同位置／1個覆蓋集合，所選位置接收者平均電量比例 1.000，計畫移動距離中位數 0.000000m；搜尋平均深度 4.74，模擬路徑對應物理未來平均 733.52秒。
- uniform seed701 node8最後24個動作：1個不同位置／1個覆蓋集合，所選位置接收者平均電量比例 1.000，計畫移動距離中位數 0.000000m；搜尋平均深度 5.61，模擬路徑對應物理未來平均 948.64秒。
- uniform seed702 node8最後24個動作：1個不同位置／1個覆蓋集合，所選位置接收者平均電量比例 1.000，計畫移動距離中位數 0.000000m；搜尋平均深度 5.11，模擬路徑對應物理未來平均 712.94秒。

| 網路 | seed | release存活率 | root32存活率 | node8存活率 |
|---|---:|---:|---:|---:|
| clustered | 900 | 58.00% | 未完成 | 未完成 |
| clustered | 901 | 52.00% | 53.20% | 未完成 |
| clustered | 902 | 59.20% | 未完成 | 未完成 |
| uniform | 700 | 49.20% | 43.20% | 未完成 |
| uniform | 701 | 48.00% | 41.20% | 未完成 |
| uniform | 702 | 47.60% | 42.40% | 未完成 |

逐seed配對差異：

- uniform，root32_vs_release：3個完整配對，存活率 -6.00 個百分點，alive-AUC -2.72 個百分點；逐seed存活率差 [-6.0, -6.8, -5.2]。
- uniform，node8_vs_release：沒有完整配對，不能計算終局存活率差。
- uniform，node8_vs_root32：沒有完整配對，不能計算終局存活率差。
- clustered，root32_vs_release：1個完整配對，存活率 +1.20 個百分點，alive-AUC -0.47 個百分點；逐seed存活率差 [None, 1.2, None]。
- clustered，node8_vs_release：沒有完整配對，不能計算終局存活率差。
- clustered，node8_vs_root32：沒有完整配對，不能計算終局存活率差。

每族最多3個完整配對；未完成不是隨機缺失，不用完成者的小樣本差異宣稱整體優越。

## 新的同狀態時間與深度

三方法都暖幾何與模型，單執行緒串行、輪替順序；沒有與完整episode同時執行。

| 網路 | 方法 | 新重播平均秒數 | 配對時間比／原版 | 重播平均深度 |
|---|---|---:|---:|---:|
| uniform | release | 21.58 | 1.000 | 2.144 |
| uniform | root32 | 4.88 | 0.228 | 3.152 |
| uniform | node8 | 17.46 | 0.824 | 5.844 |
| clustered | release | 28.92 | 1.000 | 2.078 |
| clustered | root32 | 5.19 | 0.182 | 2.979 |
| clustered | node8 | 42.45 | 1.487 | 3.977 |

配對時間比是各狀態variant/release比值再平均。重播深度以simulation數加權。
早期snapshot的速度不能直接外推整個episode，後期候選數與充電網路狀態不同。
這是固定edge budget比較，尚未做固定真實秒數的搜尋停止條件。
規劃耗用的真實秒數不回灌模擬時鐘，沿用原版設定；長計算本身不直接增加本輪的模擬耗電。

node8成本拆解：

- uniform node8：同狀態每決策平均候選生成 8.00 秒，selector（含特徵）6.90 秒。
- clustered node8：同狀態每決策平均候選生成 21.12 秒，selector（含特徵）17.36 秒。

逐節點重選保留了後續新增位置的可能性，但反覆生成完整候選與算特徵也有成本。
它不保證留下順路位置，尤其現有模型沒有專為當前節點top8目標訓練。
深度16端點比例另保留於數值摘要；深度上限若被碰到，不能再稱為完全不約束。

## 結論的界線

存活率與alive-AUC是本次品質指標，搜尋深度只用來解釋預算分配。
不能因為變深就宣稱服務更好，也不能把單次快當成episode總計算更少。
root32/node8已執行真實事件模擬閉迴路；只有完成者有終局品質指標。
若方法反覆服務附近健康位置而觸發停滯，這個負面結果應先修正訓練／行為，再談加深搜尋的收益。
現有selector標籤、硬top8、舊critic與以動作步數計的搜尋上限同時作用，
沒有進一步消融，不能把停滯單獨歸因於「逐節點重選」這個概念。
後續可分開驗證：逐節點決策效益的重新訓練、以共同物理時間評估的lookahead，
以及避免微小重複服務的明確動作資格規則。這些都會改變方法，本輪保持模型與物理固定。
同一模擬路徑內禁止重訪，並不禁止下次真實重規劃又選相同位置。
因此即使模擬路徑預計未來離開，連續執行的第一個動作仍可能反覆留在原地；
不能單憑較長的模擬lookahead認為真實服務路線也有前進。
確認行為有效之後，再優化逐節點候選物件建立與特徵計算，才有實際意義。
觀察僅適用於本checkpoint、設定與六個開發網路。預設release沒有替換。

## 稽核與產物

fallback合計：0；edge與simulation計數已核對。
來源commit：`2978dc29dc9a7d6f83e9c3bfab24cb854598a931`；本輪source內容hash：`64c802a945fb9f34ccaa8c39441a4deb29040561ddeeba12741a039d86d85d2a`。
selector SHA256：`fea381d3583f2c4047156fdac613dbaefe44a8c4d21f0ab85f406956a0a25106`。
固定設定見[協定](node8_comparison_protocol.md)。
原始產物：`results/node8_comparison_v2/`；圖表：`comparison.png`／`comparison.svg`。
小型CSV與summary保留於docs，生成資料與模型保持Git忽略。
