# node8 停滯診斷：排除近滿電低收益候選

日期：2026-10-18。這是兩個既有停滯 seed 的短程診斷，不是正式效能評估，也沒有改變 release 預設。

## 問題與對照

上一輪 node8 在 uniform seed 701 與 clustered seed 900 分別於模擬時間 1046.18 秒、2116.85 秒觸發停滯保護；兩者最後 24 次真實決策都選同一座標。原版設定使用同一個 frozen selector、每個新節點重新選 top‑8、2048 edge tokens、depth ceiling 16、PUCT/no-repeat 與既有物理模型。

本輪只加一個實驗用資格條件：在候選點到達時，若涵蓋感測器的平均電量比例至少 99%，而依目前能量、移動耗電、充電距離衰減及充電期間耗電估算的總受電量低於 5 J，就從該節點候選中排除。若因此沒有候選，則退回原候選集。其餘搜尋與充電物理不變。過濾是逐節點執行，沒有跨真實決策永久封鎖位置。

每個案例以先前同一個初始化狀態重跑，短程時間上限設在該 seed 原本觸發停滯的時間；模擬事件可能在上限後才進入下一個決策，因此實際停止時間略晚。對照 prefix 取自上一輪完整封存的 node8 episode。存活比例是該時刻的 partial observation，不是終局 survival/AUC。

## 結果

### 5 J 過濾版與原始 node8

| seed | 方法 | 停止模擬時間 | 決策數 | 當時存活 | 累積感測器受電 | 移動距離 | 診斷 prefix 不同座標數 |
|---|---|---:|---:|---:|---:|---:|---:|
| uniform 701 | 原始 node8 | 1046.18 s | 30 | 250/250 | 355.53 J | 731.85 m | 1 |
| uniform 701 | 近滿電低收益過濾 | 1094.21 s | 5 | 250/250 | 390.85 J | 585.37 m | 5 個總決策座標 |
| clustered 900 | 原始 node8 | 2116.85 s | 35 | 248/250 | 599.71 J | 2166.97 m | 1 |
| clustered 900 | 近滿電低收益過濾 | 2132.86 s | 9 | 248/250 | 612.36 J | 2148.93 m | 9 個總決策座標 |

原始方法在指定的最後 24 次決策中，每次只讓模擬時間前進約 11.20 秒（uniform）及 25.09 秒（clustered），並反覆選同一位置。過濾版在相近模擬時間內以 5 次及 9 次決策推進，累積受電量相近或略多；兩個案例的當時存活感測器數也與原方法相同。這是支持「近滿電位置的小額服務造成重選」為重要停滯機制的直接證據，但不是終局品質或普遍成功率的證明。

根節點的資格檢查也直接命中反覆選擇的位置。例如 uniform seed 701 第二次決策重新看到 `(364.086909, 632.077315)` 時，唯一受電者抵達時電量為 99.28%，預估受電 1.10 J，因而被排除；該點正是原始 node8 之後連續 24 次選擇的位置。clustered seed 900 在第二次決策也排除上一個所選點 `(460.371774, 841.428573)`，其受電者平均電量 99.37%、預估受電 0.96 J。

規則只刪掉完整生成候選的少數項目：uniform 約 113 萬個節點候選評估中排除 2,343 個（0.207%）；clustered 約 484 萬次評估中排除 7,184 個（0.148%）。這表示它主要修正搜尋重選的行為，不是候選空間壓縮策略。clustered 過濾版在第 5、6 次決策仍曾重訪同一點，但沒有形成原始案例那種連續微小動作；這也說明不應永久禁用已選過的位置。

### 1、5、10 J 門檻掃描

以下三組都用相同 seed、起始狀態、selector、top‑8、2048 edge tokens 與短程截止時間。每個比例都是停止當下的 prefix 統計；未完成全 horizon，因此不代表終局存活成績。

| seed | 最低排除門檻 | 停止時間 | 決策數 | 當時存活 | 累積受電 | 篩除比例 |
|---|---:|---:|---:|---:|---:|---:|
| uniform 701 | 1 J | 1077.09 s | 6 | 250/250 | 376.15 J | 0.168% |
| uniform 701 | 5 J | 1094.21 s | 5 | 250/250 | 390.85 J | 0.207% |
| uniform 701 | 10 J | 1094.21 s | 5 | 250/250 | 390.85 J | 0.207% |
| clustered 900 | 1 J | 2193.41 s | 10 | 248/250 | 642.01 J | 0.109% |
| clustered 900 | 5 J | 2132.86 s | 9 | 248/250 | 612.36 J | 0.148% |
| clustered 900 | 10 J | 2132.86 s | 9 | 248/250 | 612.36 J | 0.148% |

5 J 與 10 J 在這兩個案例的每個節點排除數、所選路線和結果完全相同，表示觀察到的狀態中沒有額外符合「平均電量≥99%、預估補能介於5至10 J」的候選。1 J 改變了部分選點，兩個案例都多做一次決策；clustered prefix 多前進約60秒並多受電約30 J，但 uniform prefix 停得較早、受電總量較少。這些不同長度的 prefix 不構成門檻優劣排名。就目前資料而言，沒有理由把門檻拉到10 J；1 J 也不能只憑這兩個案例判為最佳。

## 限制與後續

只有兩個開發 seed，且兩個族群各一例；短程存活比例相同不代表長期 survival 或 alive‑AUC 相同。門檻 99% 與 5 J 是為了機制診斷設定，未經調參掃描，也未驗證對所有 charging power、電池狀態或感測密度都合適。估算依規劃模型近似，沒有把車載電量不足以完成充電／返航的候選另行篩掉。額外資格運算會增加搜尋成本；本輪不以 wall time 宣稱加速。

目前建議保留這條規則作為候選可行性／收益特徵，下一步用較多開發 seed 與門檻消融（例如最低預估服務量 1、5、10 J，以及只排除近滿電的對照）確認穩定性；再把這種狀態條件納入逐節點 selector 訓練標籤。正式比較需用未參與開發的新 seed，報告完整 episode survival/AUC 與搜尋時間。原版 release 保持不變。

## 新 seed 的停滯重現診斷

日期：2026-10-18。為避免把舊 seed 的現象當成普遍結論，另用未參與前述門檻選擇的 uniform 703 與 clustered 903 做配對診斷。每個案例都從同一新生成的狀態開始，使用 frozen selector、policy、critic、top‑8、2048 edge tokens、depth ceiling 16；只比較原 node8 與 99%／5 J 資格條件。這仍是預先設定的短 prefix 診斷，非完整 episode 評估。

原版若連續 5 次選中同一 canonical 動作，且這 5 次合計模擬時間推進不超過 5 秒，就以 `repeat_loop_diagnostic` 停止，避免再花 24 次完整搜尋預算確認明顯重複。過濾版跑到 uniform 1,300 秒、clustered 2,600 秒的診斷線；事件迴圈會在下一次決策邊界停止，因此實際時間可稍微越過上限。原有 24 動作／30 秒保護仍保留作為較寬的後備保護。

| seed | 方法 | 停止模擬時間 | 決策數 | 停止原因 | 當時存活 | 累積感測器受電 | wall time |
|---|---|---:|---:|---|---:|---:|---:|
| uniform 703 | 原 node8 | 1051.33 s | 13 | 5 次同動作僅推進 2.05 s | 250/250 | 345.10 J | 251.7 s |
| uniform 703 | 5 J 過濾 | 1346.92 s | 6 | 越過 1300 s 診斷線 | 250/250 | 391.42 J | 115.4 s |
| clustered 903 | 原 node8 | 2501.66 s | 15 | 5 次同動作僅推進 2.26 s | 249/250 | 700.32 J | 458.3 s |
| clustered 903 | 5 J 過濾 | 2876.80 s | 12 | 越過 2600 s 診斷線 | 249/250 | 709.19 J | 386.9 s |

兩個新案例都重現了原 node8 的短步重選。資格條件版在這兩個診斷 prefix 都越過原方法低推進區，且以較少決策和較短 wall time 到達更晚的模擬時間。clustered 903 前 11 次決策路線與原版相同，之後才脫離重複點；這符合狀態式資格條件只在低收益近滿電候選真正出現時介入的設計。filter 也會帶來額外候選評估，故 wall time 可能受 seed 與路線影響，兩例不能支持普遍加速幅度。

這些資料只支持「5 J 規則可在兩個新 seed 的診斷區間避開已觀察到的同動作低推進迴圈」，不證明完整 survival、alive‑AUC 或長期能量分配變好。當時的存活數在配對間相同；受電量不同是因停止時間不同，不能用累積值直接比較策略品質。下一步應在較多 seed 上做完整 horizon、固定物理與配對 seed 的 A/B，並報告 terminal survival、alive‑AUC、充電能量、wall time 及低推進重複率。在完成這種確認前，5 J 條件只保留為實驗假設，不改 release 預設。

### 外部研究給的設計方向

在 receding-horizon 多代理規劃中，temporal sampling annealing 的做法是保留近期承諾、放寬較遠期規劃，降低重規劃抖動；切換成本研究則指出離散控制可能頻繁切換（chattering），可用切換成本抑制。這些論文不是 WRSN 充電策略的直接驗證，但支持下一步比較兩類方法：本報告的狀態式低收益資格門檻，以及帶狀態記憶的短期 commitment／切換成本。充電任務中不能直接加固定 cooldown，因為電池與候選收益會隨模擬時間改變；應測試以預估能量收益作為退出承諾條件。

- Aaron Ma, Mike Ouimet, and Jorge Cortés, [Temporal sampling annealing schemes for receding horizon multi-agent planning](https://doi.org/10.1016/j.robot.2021.103823), *Robotics and Autonomous Systems*, 2021.
- Yu-Han Lyu and Devin Balkcom, [Optimal trajectories for kinematic planar rigid bodies with switching costs](https://doi.org/10.1177/0278364915594243), *The International Journal of Robotics Research*, 2016.

重現命令：`.venv/bin/python scripts/run_stagnation_generalization.py --uniform-seeds 703 --clustered-seeds 903`。完整 traces、狀態 reference 與進度檔在 Git 忽略的 `results/stagnation_generalization/`；各輸出 SHA‑256、初始狀態摘要、selector／policy／critic hash 與基準 commit 見[精簡摘要](stagnation_generalization_summary.json)。

## 重現與稽核

- 邊預算 2048、top‑8、selector checkpoint SHA‑256：`fea381d3583f2c4047156fdac613dbaefe44a8c4d21f0ab85f406956a0a25106`。
- 源碼基準 commit：`2978dc29dc9a7d6f83e9c3bfab24cb854598a931`；診斷 runner SHA‑256 與逐 seed 輸入／輸出 hashes 見[精簡摘要](stagnation_diagnosis_summary.json)。
- 重跑門檻：`.venv/bin/python scripts/run_stagnation_diagnosis.py --min-gain-j 1 --out results/stagnation_diagnosis_1J`（將 1 換成 5 或 10 即可）。
- 完整 trace、進度、run index 及被向量化前中斷的診斷檔保存在 Git 忽略的 `results/stagnation_diagnosis_1J/`、`results/stagnation_diagnosis_10J/`、`results/stagnation_diagnosis_v1/`、`results/stagnation_diagnosis_v2/`；release simulator 與 frozen checkpoints 未修改。
