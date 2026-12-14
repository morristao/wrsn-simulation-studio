# 原版／固定32／逐節點8：完整episode比較契約

2026-10-18。使用者指定三方法的存活率與搜尋成本比較。單車；不改物理或release預設。
開跑前固定本契約；新程式以manifest與source.zip封存，未提交source commit另加內容hash。

## v2修訂：保留前測失敗，加入實驗停止分類

v1曾啟動完整模擬，但uniform701/702的node8出現持續微小充電／移動，
連續多次昂貴決策只讓物理時間前進約一秒。已將v1最後progress、source archive與中止原因
保留於`results/node8_comparison_v1/aborted_preflight.json`，沒有拿未完成資料當成最終存活率。
v1整批停止後，以相同規劃演算法及物理重新跑v2；這個修訂發生在觀察前測之後，
不是宣稱原先就預註冊的門檻。

v2對兩個新方法同樣套用實驗層guard：24個真實動作的滑動窗口若只前進≤30秒，
記為`stalled`；單episode若超過1024次決策或7200 CPU秒，記為`resource_limit`。
guard不改選出的動作、不替車改去其他位置、不改充電物理；它只停止無法在本輪完成的實驗。
保存完整prefix traces與當下狀態，`survival`及`alive_auc`填null，不外推剩餘horizon。
三方法先報完成率；存活率比較僅用真正完成的配對情境，缺失明列，不能當成0%或當下存活率。
原版六個episode已完整結束且最大決策數遠小於1024，不會把舊結果冒充guard後重跑。
若某方法所有情境皆未完成，這輪只得到其停滯／資源失敗及搜尋成本，沒有其終局存活率結論。

## 三組方法

| 方法 | 候選生成與篩選 | 搜尋 |
|---|---|---|
| release | 原版每個新展開節點完整生成、原policy評分、抽32次，有放回 | 原版sampling-corrected PUCT |
| root32 | 每次真實決策在根生成完整候選，已訓練selector取top32，整棵樹共用 | 不抽樣；各節點只對剩餘位置計原policy prior |
| node8 | 每個新展開節點重新生成該狀態完整候選，selector重新評分取top8 | 不抽樣；各節點對保留位置計原policy prior |

重訪同一個已展開節點不重新篩選，因為該節點的state沒有改變；
不同分支或深度的新state重新選擇。node8可以選到根top8完全未包含的位置。
selector評分完整當前候選集合後，排除同一模擬路徑已訪問的canonical位置，再取8個。
root32也維持前一版同一路徑不重訪位置的設定；release原版不加此限制。
位置不重訪不代表覆蓋感測器不重疊，也不禁止下一次真實決策再訪。
候選不足時保留實際數量；受限集合耗盡不是物理死亡，保留critic值截斷。

共用：2048 edge tokens、depth ceiling16、c_puct1.5、原frozen policy及critic，
原版seed為300+從1起算的決策數。計數規則是每次走邊消耗token，已開始模擬會跑完，
因此可能略超2048。物理及返航規則不變，每次只執行根動作再重新規劃。
新方法trace的beta/count/K等舊欄位僅為相容用途；真正篩選設定見comparison資料。

## 篩選模型與解讀限制

共用`checkpoints/trained/selector_pilot_v1/selector.pt`，SHA256
`fea381d3583f2c4047156fdac613dbaefe44a8c4d21f0ab85f406956a0a25106`。
18維摘要特徵、4801參數、第54 epoch。本輪不重訓、不因比較結果換checkpoint。
模型原先學的是根狀態多步路徑membership，沒有專門為逐節點top8重新訓練。
因此這輪比較的是「同一既有模型在兩種候選機制的實際表現」，不能把負面結果當作
逐節點學習篩選的普遍上限。候選重選也不保證能選中順路位置。

三組同時改變了刷新方式、保留數量、抽樣及重訪限制，這是使用者指定的整體方案比較，
不是能單獨辨認每個因素因果效果的完整factorial ablation。

## 情境與原版基線重用

沿用開發情境：uniform seeds700、701、702，250 sensors，horizon30000秒；
clustered seeds900、901、902，250 sensors，horizon20000秒。
兩族感測及轉送設定也不同，不把跨族結果差異全歸於幾何。
這些seeds不在selector訓練/validation bank，但已用於前一輪研究，屬開發比較而非盲測。
不用confirmatory bank600–629。

原版六個完整episode已在`results/candidate_round1/episodes/*_A.json`封存。
先驗證原依賴source hashes、數值套件版本、模型hash、原產物hash、2048預算與零fallback，
再將其結果帶入本輪並標記`baseline_reused=true`及原始path/hash；不修改原產物。
兩個新方法各重新跑六個完整episode，共12個新episode，合計18列比較。
新情境直接從原始world或resolved_config重建，驗證完整初始化及事件queue hash一致；
uniform另驗證physical fingerprint。

原版完整episode只含額外量測wrapper，前一輪已驗證其行為與release相同。
本輪再用六個early snapshot串行重播原版，驗證選中動作及root critic與封存trace相同。
若驗證失敗，不沿用失配基線。

## 時間公平性與度量

完整episode以最多8個單執行緒spawn workers執行，一個episode一個新process，
先排node8讓較快root32填補空閒。原版完整episode來自先前8-worker批次，
保留其CPU與wall time作背景，**不以跨批次wall time直接宣稱方法加速倍數**。

完整episode後，再對六個原版early state跑三方法的18次新串行重播。
三方法均暖幾何及模型，輪替順序，不與完整episode同時執行；
用這些新的同狀態資料作主要搜尋時間比較。暖機不代表首次冷啟動延遲。

主要指標：terminal survival、alive-AUC、逐seed差異、episode CPU總成本、
每決策CPU均值、同狀態搜尋秒數、simulation endpoint平均深度、≥4/≥5比例、
depth16截斷比例、candidate生成/selector/policy/critic呼叫數、服務能量與返航次數。
episode路線與決策數不同，不能只用每決策秒數取代總計算成本。
同狀態深度較深也不等於存活率較高；完整閉迴路是本輪的品質依據。
每族僅3個seeds，結果作描述性開發觀察，不宣稱統計顯著或普遍優越。

## 重現

```bash
.venv/bin/python -m pytest tests -q
.venv/bin/python scripts/run_node8_comparison.py --phase episodes \
  --workers 8 --out results/node8_comparison_v2
.venv/bin/python scripts/run_node8_comparison.py --phase replay \
  --out results/node8_comparison_v2
```

依賴原始封存基線及selector checkpoint；新資料與環境保持Git忽略。
保留小型報告、CSV、設定與產物hash。source變更後使用新目錄，不混用實驗。
