# 單車候選壓縮與漸進開放：第一輪實驗契約

日期：2026-10-16。這是開發性消融實驗，不是原論文的 confirmatory evaluation。
來源 commit：`2978dc29dc9a7d6f83e9c3bfab24cb854598a931`。
正式執行前以 manifest 固定實作檔案 SHA-256、套件版本及 frozen checkpoints hash。

## 比較與固定參數

| 版本 | 覆蓋集合壓縮 | 漸進開放 |
| --- | --- | --- |
| A | 關 | 關；原版 LP-BTS |
| B | 開 | 關 |
| C | 關 | 開 |
| D | 開 | 開 |

- 每次決策 edge budget 2048，K=32 放回抽樣，tau=1、epsilon=0.05、c_puct=1.5、深度上限16。
- 沿用原版 policy／critic，不重訓，不變更充電／移動／回充物理，不加入主動基地動作。
- 原版 planner seed 是 300 + 從1起算的 decision_count；重播沿用同一規則。
- B/D：按照當前存活受電 sensor ID 集合分組，每組至多保留兩個既有位置。
  第一個是距當前車位最近的位置；第二個從其餘位置中選最大受電距離最小者。
  平手以 canonical_action_id 決定；輸出以 canonical_stop_point_key 排序。
  所有原始覆蓋集合均保留。不同集合不合併，不新增座標，也不保證同集合不同位置物理等價。
- C/D：原版抽樣與 sampling-corrected weights 完整保留，形成固定的最多32個不同動作池。
  池依原始 P_eff 降序、policy P 降序、候選 index 升序排列。
  節點訪問 N 次時只開放前 min(pool_size, 2 + floor(0.5 sqrt(N))) 個動作。
  在已開放集合內重新正規化原始 P_eff，再套用原版 PUCT。
  這是 sampled-pool progressive unpruning，不宣稱等同完整動作空間的無偏 prior 或具有既有收斂保證。
  未開放動作不參與選擇，但保留在紀錄中且訪問數為0。

## 案例與執行

- 均勻部署：250 sensors，seeds 700、701、702，完整 horizon 30000秒。
- 群聚部署：原版 training scenario，250 sensors，seeds 900、901、902，完整 horizon 20000秒。
- 每案例四版本配對，共24個完整 episodes；不使用 sealed confirmatory seeds 600–629。
- 每個 episode 使用獨立 process，CPU、PyTorch/BLAS單執行緒。並行只用於獨立 episodes。
- 正式episodes使用8個workers（機器10個logical CPUs、16 GiB記憶體）；pilot使用4個workers。
- 不按測得存活率挑選參數／案例，不以第一輪結果重調參數後混入同一輪。
- 完整 episode 的 wall time 受到並行與散熱影響，另存 process CPU time。
- A 在第一個決策，以及首次越過 horizon 的1/3、2/3的決策，各保存完整 planning state。
  六個案例共18個狀態，四版本串行重播，共72次搜尋，固定相同2048 edge budget。
  重播先暖幾何 cache 和網路，再計時；版本順序按狀態輪替。
- 此輪為固定 edge budget 的比較，沒有實作固定 wall-time 提前終止；實際時間是測量端點。

執行命令：

```sh
.venv/bin/python -m pytest tests -q
.venv/bin/python scripts/run_candidate_experiment.py --phase pilot --workers 4
.venv/bin/python scripts/run_candidate_experiment.py --phase episodes --workers 8
.venv/bin/python scripts/run_candidate_experiment.py --phase replay --workers 1
.venv/bin/python scripts/analyze_candidate_experiment.py
```

環境：Python3.11、torch2.8.0、numpy2.2.6、networkx2.8.8；完整套件清單保存在產物目錄。
首次使用最新networkx3.6.1時，原版seed900候選為2367而非release要求的2351；
固定上列版本後release tests通過，不修改原版測試預期值。

## 指標與解讀

- 品質：terminal survival、alive-AUC；每個 seed 配對差異，均勻／群聚分開報告。
- 成本：episode／decision wall time、process CPU time、matched-state重播時間、候選與網路呼叫數。
- 深度：新建子節點平均深度（原版 effective_depth_mean）、所有 simulation 終點深度分布、
  到達深度4/5比例、實際模擬時間前瞻、各深度edge tokens、具有深層證據的根分支數。
- 由 incoming_edge.N - sum(outgoing_edge.N) 重建終點次數（根以simulations為incoming），
  包含cached terminal／深度上限停留。原版backup未更新cached終點本身的node.visit_count，
  因此不能直接用node.visit_count重建。本輪保留此原版backup行為，僅修正量測方式。
  所有 edge.N 的加總必須等於實際 edge tokens，終點次數總和必須等於 simulations。
- 搜尋可能完整結束最後一條路徑，因此實際tokens可略超過2048；如上限16開始常觸及，另行報告。
- 更深不是獨立成功條件；必須同時呈現品質代價、根分支覆蓋與每動作不同的時間跨度。
- 每種部署僅3個seed，報告描述性效果與配對明細，不宣稱統計顯著或推廣到全部部署。

## 保存與參考

原始episodes、snapshots、逐決策progress、source.zip、套件清單與manifest保存在忽略的
`results/candidate_round1/`。Git僅保留實作、測試、此契約、精簡摘要與原始產物hash。

- Progressive Strategies for Monte-Carlo Tree Search：
  https://cris.maastrichtuniversity.nl/en/publications/progressive-strategies-for-monte-carlo-tree-search-2/
- Policy improvement by planning with Gumbel（後續比較，本輪未實作）：
  https://openreview.net/pdf?id=bERaNdoegnO
