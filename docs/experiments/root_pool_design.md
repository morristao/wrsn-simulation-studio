# 每次決策固定32個候選：實作與訓練設計

2026-10-18更新：使用者已授權訓練，首次近似老師蒸餾與held-out搜尋驗證已完成。
新的標籤定義、限制與結果見[訓練協定](selector_pilot_protocol.md)及[報告](selector_pilot_report.md)。
以下保留2026-10-17原型階段的設計與尚未訓練狀態，作為研究歷程。

日期：2026-10-17。單車、明確啟用的研究版本，不改 release 預設。
起始 source commit：`2978dc29dc9a7d6f83e9c3bfab24cb854598a931`。
本次新增程式尚未 commit；執行器另記錄實際 source hashes。

## 已實作的搜尋契約

1. 每次真實決策，在根狀態生成原版完整候選一次。
2. selector 對所有候選輸出分數，按分數降冪、canonical ID破同分，保留最多32個原有位置。
3. 整次搜尋共用這個位置集合；不再逐節點生成完整候選或抽K次。
4. 每個模擬節點重算該位置的存活接收者，無接收者則暫時排除；到達後的接收者、充電時間及能量仍由原版 `step` 計算。
5. 預設同一路徑不重訪同一位置；不同分支可比較不同順序。
   這是短期排序假設，不代表真實網路永遠不必再次充電。`--allow-repeat` 可取消。
6. 預設在留下的位置上重新計算原版policy prior，最多32個；沒有抽樣，也不使用抽樣修正。
   `--node-prior uniform` 是完全移除逐節點policy的對照版本。
7. PUCT、critic、2048 edge tokens及已開始模擬完成後才停止的規則沿用原版。
   深度預設16，與候選數分開設定；沒有宣稱32個候選就會搜到32步。
8. 候選耗盡是受限搜尋截斷，以節點critic值評估，不能誤當成物理終局。
9. 真實執行僅承諾根動作，執行完再選新集合與搜尋。沒有把整條模擬路徑一次執行。

固定位置不會消除不同位置的覆蓋重疊；同一感測器仍可能在不同服務點被充電。
跨模擬節點的位置集合固定，不表示電量、急迫性、行車成本或動作價值固定。
位置不再生成也不等於分支大幅減少；32個位置仍有大量順序，深度提升必須量測。

`RootPoolStrategy` 必須明確提供selector，沒有暗中載入未訓練模型或替換release。
舊trace中的 `sampled`、`beta`、`count` 為相容欄位；此版本沒有抽樣，
`root_pool.sampling=none`，`P_eff` 為當前節點直接prior，`count=1`不是抽中次數。

## 最接近的研究與適用界線

- [NeuroLKH，NeurIPS 2021](https://proceedings.nips.cc/paper_files/paper/2021/file/3d863b367aa379f71c7afc0c9cdca41d-Paper.pdf)：
  用圖網路預測候選邊，先建立候選集合，再交給LKH搜尋。邊分數以監督學習訓練，
  其TSP訓練資料使用Concorde求解。借用「學習保留好的解會用到的構成元素」精神，
  不移植TSP路徑限制，也不假設WSN有現成最優老師。
- [L2R，KDD 2026，v3](https://arxiv.org/html/2503.03137v3)：
  分離縮減與建構模型，以完整路徑reward用REINFORCE共同訓練。
  它是逐建構步動態縮減；不是我們的整棵樹固定根集合。
  可借用最終成果訓練selector的原理，但不能直接沿用負路徑長度作為WSN目標。

本專案實作是獨立原型，沒有複製上述研究程式或聲稱重現其結果。

## 模型原型：多標籤候選召回

`CandidateSelector`使用18個當前狀態摘要特徵：位置、行車及基地距離、覆蓋比例、
接收者能量與缺口、TTD、有效耗電率、接收距離、目前及剩餘時間、車電量及存活比例。
實際充電半徑與有效耗電率來自state，保留原有位置精度。

共享MLP先產生每個候選的32維表示，再拼接整組候選的mean/max context輸出一個logit。
候選順序改變時分數會對應改變，不使用固定2000維輸出頭，也不做M×M注意力。
神經網路計分隨候選數線性增加；目前幾何特徵仍需要O(M×N)距離計算。
這是待比較的輕量起點，尚未證明18個摘要足以保留網路拓撲與候選間互補關係。

輸出意義應是「此位置值得留給後面幾步規劃的程度」，不強迫softmax只選一個位置。
實際推論為deterministic top32；目前未加多樣性重排。
高分位置可能集中在同一區，未來應量測覆蓋多樣性及候選集合整體品質。

## 訓練標籤：尚待小規模老師實驗驗證

目前沒有產生科學訓練資料或訓練出可評估的selector checkpoint。
原版搜尋多數候選未被抽中，既有root visits不足以標記幾千個候選的品質；
更不能把未訪問候選全部當負例。舊policy top32僅為可執行控制組。

建議優先驗證的方案：

1. 使用全新training seeds，抽取early/mid/late狀態；與validation、test以完整episode分割。
   不使用confirmatory bank來調整模型。
2. 離線用較廣、多起點的搜尋產生數條品質接近的多步路徑；路徑使用根狀態的原有位置，
   與部署的固定集合契約一致。記錄每個候選是否被評估、訪問量、路徑成果及老師設定。
3. 以好路徑中的位置當正向證據，學多標籤排序／召回；只對明確定義並有評估證據的
   負向標籤計loss，未評估者mask掉。
4. 老師使用critic的短期評分仍可能有偏差，須抽查完整rollout的存活率、alive-AUC及服務能量。
   「某條差路徑包含此位置」並不足以證明此位置不好；「沒在最佳路徑出現」也不是最優性證明。
5. 首先比較老師自己的大集合與壓成32後的受限搜尋，確認32的容量足夠；
   再看模型對老師的recall32及相同決策時間下的實際網路成果。
6. 若老師昂貴或標籤偏差太大，再採用L2R精神：訓練時對候選子集作隨機選擇，
   以後續搜尋／執行的成果訓練selector；部署時仍可deterministic選32。
   訓練探索與部署逐節點抽樣是不同的事情。這需要另外設計variance reduction及compute-aware reward。

這裡沒有足夠證據直接挑定老師預算、路徑長度或正負標籤門檻，因此不啟動大型訓練，
也不把原版policy分數自動包裝成新模型的正確答案。使用者已明確允許在訓練設計不自然時繼續討論。

## 可用的訓練入口與資料契約

`scripts/train_candidate_selector.py`已實作masked balanced soft-label BCE、episode split檢查、
validation loss選checkpoint、observed teacher positive mass recall32、資料與source hashes。
unknown標籤不直接計loss。多標籤loss不會自動解決top32的集合互補性，需實驗評估。

每行JSONL為一個決策，欄位：

```json
{
  "feature_schema": "root_pool_aggregate_v1",
  "episode_id": "training-seed-X",
  "split": "train",
  "candidate_ids": ["..."],
  "features": [[0.0]],
  "targets": [1.0],
  "observed": [true],
  "teacher_provenance": {
    "source_commit": "...",
    "config": {"budget": 0},
    "label_definition": "需明確記錄標籤意義、取得方式及其限制"
  }
}
```

上述僅示意欄位；實際features每列必須為 `FEATURE_NAMES` 順序的18維，
每列對齊唯一candidate ID。targets為[0,1]，observed=false的項目為未知。
每筆狀態必須有正向及負向證據；train/validation不可共用episode ID。
資料產生器尚未實作，因為老師及標籤契約尚未確認。

```bash
.venv/bin/python scripts/train_candidate_selector.py \
  --data data/root_pool/labels.jsonl --out checkpoints/trained/root_pool_v1
.venv/bin/python scripts/run_root_pool.py \
  --selector-checkpoint checkpoints/trained/root_pool_v1/selector.pt \
  --seeds 1900 --out results/root_pool_learned_v1
```

## 已執行驗證與限制

- 全部14項測試通過，包括原版release、上一輪A/B/C/D，以及本次6項測試。
- 每次搜尋僅生成一次候選且selector僅呼叫一次；下一次搜尋會重選。
- 每條路徑遵守候選集合及不重複規則，接收者死亡會更新，不改原版transition結果。
- 遍歷token與simulation endpoint計數一致；候選耗盡不會誤當物理死亡。
- 模型集合等變性、未知標籤mask、episode split拒絕資料洩漏均通過。
- 用測試暫存的synthetic labels驗證訓練入口與checkpoint載入；不保存或宣稱這是研究訓練。
- seed1700、30 sensors、1200秒、128 tokens的控制組短程episode跑通27次決策，
  但服務能量為0、回基地26次。這是範圍受限的負面觀察，不能宣稱實用改善。
  未修改回基地機制；同一路徑不重複也不會禁止跨真實決策再次選中相同位置。
- seed1700、250 sensors、2048 tokens的單次決策已跑通；詳細量測與hash見精簡summary。
  控制組不是新訓練的selector，單個狀態沒有品質或泛化結論，沒有宣稱比原版更快。

重現控制組（使用全新輸出目錄）：

```bash
.venv/bin/python scripts/run_root_pool.py --policy-top-control \
  --seeds 1700 --sensors 250 --single-decision --out results/root_pool_decision_reproduction
.venv/bin/python -m pytest tests -q
```

生成資料與checkpoint保持Git忽略；僅程式、契約與精簡摘要保留。
