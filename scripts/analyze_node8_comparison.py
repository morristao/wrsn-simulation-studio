#!/usr/bin/env python3
"""Audit and summarize full release/root32/node8 episodes and fresh replays."""
import os
import sys
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(key, "1")
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import lpbts  # initializes the simulator module path for local planning-state snapshots

import argparse
import csv
import hashlib
import json
import pickle
import math
from collections import defaultdict, Counter
import zipfile
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

VARIANTS = ("release", "root32", "node8")
FAMILIES = {"uniform": [700, 701, 702], "clustered": [900, 901, 902]}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def diagnostic(trace):
    return trace["comparison"] if "comparison" in trace else trace["experiment"]


def depth_stats(traces):
    hist = defaultdict(int)
    horizon_sum = 0.
    for trace in traces:
        d = diagnostic(trace)
        if sum(d["traversal_depth_hist"].values()) != trace["search"]["edge_tokens"]:
            raise AssertionError("episode token accounting mismatch")
        if sum(d["simulation_endpoint_depth_hist"].values()) != trace["search"]["simulations"]:
            raise AssertionError("episode simulation accounting mismatch")
        for k, v in d["simulation_endpoint_depth_hist"].items():
            hist[int(k)] += v
        horizon_sum += d["simulation_horizon_seconds_mean"] * trace["search"]["simulations"]
    total = sum(hist.values())
    return {"simulations": total, "depth_mean": sum(k*v for k,v in hist.items()) / total,
        "depth_ge4": sum(v for k,v in hist.items() if k >= 4) / total,
        "depth_ge5": sum(v for k,v in hist.items() if k >= 5) / total,
        "depth16": hist.get(16, 0) / total, "lookahead_seconds_mean": horizon_sum / total}


def mean(values):
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else None


def percent(value):
    return "未完成" if value is None else f"{value:.2%}"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out).resolve()
    manifest = json.loads((out / "manifest.json").read_text())
    for p, h in manifest["source_files"].items():
        if sha(ROOT / p) != h:
            raise AssertionError(f"source changed: {p}")
    with zipfile.ZipFile(out / "source.zip") as z:
        for p, h in manifest["source_files"].items():
            if hashlib.sha256(z.read(p)).hexdigest() != h:
                raise AssertionError("source archive mismatch")
    rows = [json.loads(p.read_text()) for p in sorted((out / "episodes").glob("*.json"))]
    replays = [json.loads(p.read_text()) for p in sorted((out / "replay").glob("*.json"))]
    expected = {(f, seed, v) for f, seeds in FAMILIES.items() for seed in seeds for v in VARIANTS}
    if {(r["family"], r["seed"], r["variant"]) for r in rows} != expected or len(rows) != 18:
        raise AssertionError("expected 18 episode attempt records")
    if {(r["family"], r["seed"], r["variant"]) for r in replays} != expected or len(replays) != 18:
        raise AssertionError("expected 18 fresh matched-state replays")
    pairs = defaultdict(dict)
    replay_pairs = defaultdict(dict)
    compact = []
    failure_diagnostics = []
    for r in rows:
        pairs[(r["family"],r["seed"])][r["variant"]] = r
        if r["implementation_sha256"] != manifest["implementation_sha256"]:
            raise AssertionError("mixed episode implementation")
        if r["policy_sha256"] != manifest["policy_sha256"] or r["critic_sha256"] != manifest["critic_sha256"]:
            raise AssertionError("mixed frozen policy/critic")
        if r["variant"] != "release" and r["selector_sha256"] != manifest["selector_sha256"]:
            raise AssertionError("mixed selector")
        if r["variant"] == "release":
            if sha(ROOT / r["baseline_source"]) != r["baseline_source_sha256"]:
                raise AssertionError("reused baseline changed")
        if not r["completed"] and (r["survival"] is not None or r["alive_auc"] is not None):
            raise AssertionError("incomplete episode has invalid terminal metrics")
        ds = depth_stats(r["traces"])
        compact.append({"family":r["family"], "seed":r["seed"], "variant":r["variant"],
            "completed":r["completed"], "status":r["status"],
            "survival":r["survival"], "alive_auc":r["alive_auc"]["alive_auc"] if r["completed"] else None,
            "episode_cpu_seconds":r["cpu_seconds"], "episode_wall_seconds":r["secs"],
            "decisions":r["decisions"], "cpu_seconds_per_decision":r["cpu_seconds"]/r["decisions"],
            "movement":r["summary"]["movement"],
            "sensor_received_energy_total":r["summary"]["sensor_received_energy_total"],
            "base_recharge_count":r["summary"]["base_recharge_count"],
            "fallback":r["fallback"], "baseline_reused":r["baseline_reused"], **ds})
        if not r["completed"]:
            snapshot_path = ROOT / "results/candidate_round1/snapshots" / f'{r["family"]}_s{r["seed"]}_early.pkl'
            state = pickle.loads(snapshot_path.read_bytes())["state"]
            window = r["traces"][-24:]
            energy_ratios, moves, signatures = [], [], set()
            for trace in window:
                xy = trace["sampled"][trace["selected_edge"]]["xy"]
                mask = np.asarray([bool(alive) and math.dist(pos,xy) <= state.charging_range
                    for alive,pos in zip(trace["snapshot"]["sensor_alive"],state.sensor_positions)])
                signatures.add(tuple(int(state.sensor_ids[i]) for i in np.flatnonzero(mask)))
                ratios = np.asarray(trace["snapshot"]["sensor_energies"]) / state.sensor_max_energies
                energy_ratios.extend(ratios[mask].tolist())
                moves.append(float(np.linalg.norm(np.asarray(trace["charger"]["position"]) - xy)))
            failure_diagnostics.append({"family":r["family"],"seed":r["seed"],"variant":r["variant"],
                "status":r["status"], "window_actions":len(window),
                "unique_positions":len({t["selected_canonical_action_id"] for t in window}),
                "unique_coverage_sets":len(signatures),
                "mean_selected_recipient_energy_ratio":mean(energy_ratios),
                "min_selected_recipient_energy_ratio":min(energy_ratios) if energy_ratios else None,
                "median_planned_move_meters":float(np.median(moves)),
                "window_depth_mean":mean([diagnostic(t)["simulation_depth_mean"] for t in window]),
                "window_lookahead_seconds_mean":mean([diagnostic(t)["simulation_horizon_seconds_mean"] for t in window])})
    for key, group in pairs.items():
        if len({r["initial_state_sha256"] for r in group.values()}) != 1:
            raise AssertionError("episode initialization differs")
        if len({r["traces"][0]["state_hash"] for r in group.values()}) != 1:
            raise AssertionError("first real decision states differ")
    for r in replays:
        replay_pairs[(r["family"],r["seed"])][r["variant"]] = r
        if r["implementation_sha256"] != manifest["implementation_sha256"]:
            raise AssertionError("mixed replay implementation")
        d = r["diagnostic"]
        if sum(d["traversal_depth_hist"].values()) != r["edge_tokens"] or sum(d["simulation_endpoint_depth_hist"].values()) != r["simulations"]:
            raise AssertionError("replay accounting mismatch")
        if r["variant"] == "node8" and r["profile"]["generation_calls"] != r["profile"]["selector_calls"]:
            raise AssertionError("node8 refresh calls mismatch")
        first = pairs[(r["family"],r["seed"])][r["variant"]]["traces"][0]
        if r["selected_action"] != first["selected_canonical_action_id"] or r["root_value"] != first["root_V"]:
            raise AssertionError("fresh replay does not reproduce first real decision")
    for key, group in replay_pairs.items():
        if len({r["snapshot_sha256"] for r in group.values()}) != 1:
            raise AssertionError("unmatched replay snapshots")
        if max(r["root_value"] for r in group.values()) - min(r["root_value"] for r in group.values()) > 1e-7:
            raise AssertionError("root critic differs")
    family_stats = []
    paired = []
    replay_stats = []
    for family in FAMILIES:
        for variant in VARIANTS:
            group = [r for r in compact if r["family"]==family and r["variant"]==variant]
            stats = {"family":family,"variant":variant,"seeds":len(group)}
            stats["completed"] = sum(r["completed"] for r in group)
            stats["completion_rate"] = stats["completed"] / len(group)
            stats["status_counts"] = dict(Counter(r["status"] for r in group))
            for field in ("survival","alive_auc","episode_cpu_seconds","episode_wall_seconds","decisions",
                          "cpu_seconds_per_decision","depth_mean","depth_ge4","depth_ge5","depth16",
                          "lookahead_seconds_mean",
                          "sensor_received_energy_total","base_recharge_count","movement"):
                stats[field] = mean([r[field] for r in group])
            family_stats.append(stats)
            rg = [r for r in replays if r["family"]==family and r["variant"]==variant]
            count = sum(r["simulations"] for r in rg)
            replay_stats.append({"family":family,"variant":variant,"states":len(rg),
                "seconds_mean":mean([r["secs"] for r in rg]),
                "paired_seconds_ratio_to_release":mean([r["secs"] / replay_pairs[(family,r["seed"])]["release"]["secs"] for r in rg]),
                "depth_mean":sum(r["diagnostic"]["simulation_depth_mean"]*r["simulations"] for r in rg)/count,
                "policy_calls_mean":mean([r["policy_calls"] for r in rg]),
                "critic_calls_mean":mean([r["critic_calls"] for r in rg]),
                "generation_seconds_mean":mean([r["profile"].get("generation_seconds",0.) for r in rg]) if variant=="node8" else None,
                "selector_seconds_mean":mean([r["profile"].get("selector_seconds",0.) for r in rg]) if variant=="node8" else None})
        for candidate, reference in (("root32","release"),("node8","release"),("node8","root32")):
            differences, auc = [], []
            for seed in FAMILIES[family]:
                c,r = pairs[(family,seed)][candidate], pairs[(family,seed)][reference]
                valid = c["completed"] and r["completed"]
                differences.append((c["survival"]-r["survival"])*100 if valid else None)
                auc.append((c["alive_auc"]["alive_auc"]-r["alive_auc"]["alive_auc"])*100 if valid else None)
            valid_differences = [x for x in differences if x is not None]
            paired.append({"family":family,"comparison":f"{candidate}_vs_{reference}",
                "complete_pairs":len(valid_differences),
                "survival_delta_pp":mean(differences),"survival_seed_deltas_pp":differences,
                "wins":sum(x>1e-9 for x in valid_differences),"ties":sum(abs(x)<=1e-9 for x in valid_differences),
                "losses":sum(x < -1e-9 for x in valid_differences),"alive_auc_delta_pp":mean(auc)})
    result = {"date":"2026-10-18","source_commit":manifest["source_commit"],
        "implementation_sha256":manifest["implementation_sha256"],"selector_sha256":manifest["selector_sha256"],
        "episodes":18,"new_episodes":12,"reused_release_episodes":6,"fresh_replays":18,
        "completed_episodes":sum(r["completed"] for r in rows),
        "all_first_decision_actions_reproduced":True,
        "status_counts":dict(Counter(r["status"] for r in rows)),
        "failure_diagnostics":failure_diagnostics,
        "preflight_abort_sha256":sha(ROOT / "results/node8_comparison_v1/aborted_preflight.json"),
        "fallback_total":sum(r["fallback"] for r in rows),"family_means":family_stats,
        "paired_survival":paired,"fresh_matched_search":replay_stats,"analysis_sha256":sha(__file__)}
    (out / "analysis_source.py").write_bytes(Path(__file__).read_bytes())
    (out / "summary.json").write_text(json.dumps(result,indent=2)+"\n")
    for name, data in (("episodes",compact),("matched",replay_stats),("family_means",family_stats)):
        with (out / f"{name}_summary.csv").open("w") as stream:
            writer=csv.DictWriter(stream,fieldnames=list(data[0])); writer.writeheader(); writer.writerows(data)
    fig, axes=plt.subplots(2,3,figsize=(14,8))
    colors=["#777777","#d89b39","#3478ba"]
    for col,family in enumerate(FAMILIES):
        ax=axes[0,col]
        for seed in FAMILIES[family]:
            ax.plot(range(3),[pairs[(family,seed)][v]["survival"]*100 if pairs[(family,seed)][v]["completed"] else np.nan for v in VARIANTS],marker="o",label=str(seed),alpha=.8)
        ax.set_xticks(range(3),VARIANTS); ax.set(ylabel="Terminal survival (%)",title=f"{family}: paired full episodes")
        for i,v in enumerate(VARIANTS):
            count=sum(pairs[(family,s)][v]["completed"] for s in FAMILIES[family])
            ax.text(i, .03, f"{count}/3 complete",transform=ax.get_xaxis_transform(),ha="center",fontsize=8)
        ax.legend(title="Seed",fontsize=8)
    for ax, field, title, ylabel, data in (
        (axes[0,2],"alive_auc","Alive-AUC, full episodes","Alive-AUC",family_stats),
        (axes[1,0],"completion_rate","Completion under the experiment guard","Completed / attempts",family_stats),
        (axes[1,1],"seconds_mean","Fresh serial matched-state search","Seconds per decision",replay_stats),
        (axes[1,2],"depth_mean","Fresh matched-state search depth","Mean simulation endpoint depth",replay_stats)):
        for index, variant in enumerate(VARIANTS):
            values=[next(r[field] for r in data if r["family"]==family and r["variant"]==variant) for family in FAMILIES]
            values=[x if x is not None else np.nan for x in values]
            ax.bar(np.arange(2)+(index-1)*.24,values,width=.23,label=variant,color=colors[index])
        ax.set_xticks([0,1],list(FAMILIES)); ax.set(title=title,ylabel=ylabel)
        if field=="completion_rate": ax.set_ylim(0,1.1)
        if field=="alive_auc": ax.legend(fontsize=8)
    fig.suptitle("Release vs root32 vs node8: 250 sensors, 3 development seeds per family",fontsize=13)
    fig.text(.5,.005,"Missing outcomes = incomplete attempts; outcome means use completed cases only (see completion counts).",ha="center",fontsize=9)
    fig.tight_layout(rect=[0,.025,1,.96]); fig.savefig(out/"comparison.png",dpi=160); fig.savefig(out/"comparison.svg"); plt.close(fig)
    table=["| 網路 | 方法 | 完成數 | 完成者存活率 | 完成者alive-AUC | 已用CPU秒 | 已執行平均決策數 |", "|---|---|---:|---:|---:|---:|---:|"]
    for r in family_stats:
        auc_text="未完成" if r["alive_auc"] is None else f'{r["alive_auc"]:.4f}'
        table.append(f'| {r["family"]} | {r["variant"]} | {r["completed"]}/3 | {percent(r["survival"])} | {auc_text} | {r["episode_cpu_seconds"]:.1f} | {r["decisions"]:.1f} |')
    timing=["| 網路 | 方法 | 新重播平均秒數 | 配對時間比／原版 | 重播平均深度 |", "|---|---|---:|---:|---:|"]
    for r in replay_stats:
        timing.append(f'| {r["family"]} | {r["variant"]} | {r["seconds_mean"]:.2f} | {r["paired_seconds_ratio_to_release"]:.3f} | {r["depth_mean"]:.3f} |')
    contrasts="\n".join((f'- {r["family"]}，{r["comparison"]}：{r["complete_pairs"]}個完整配對，存活率 {r["survival_delta_pp"]:+.2f} 個百分點，'
        f'alive-AUC {r["alive_auc_delta_pp"]:+.2f} 個百分點；逐seed存活率差 {[round(x,2) if x is not None else None for x in r["survival_seed_deltas_pp"]]}。')
        if r["complete_pairs"] else f'- {r["family"]}，{r["comparison"]}：沒有完整配對，不能計算終局存活率差。' for r in paired)
    seed_table=["| 網路 | seed | release存活率 | root32存活率 | node8存活率 |", "|---|---:|---:|---:|---:|"]
    for (family,seed), group in sorted(pairs.items()):
        seed_table.append(f'| {family} | {seed} | {percent(group["release"]["survival"])} | {percent(group["root32"]["survival"])} | {percent(group["node8"]["survival"])} |')
    failures="\n".join(f'- {r["family"]} seed{r["seed"]} {r["variant"]}：{r["status"]}，'
        f'停止於模擬時間 {r["partial_observation"]["time"]:.3f} 秒，已做 {r["decisions"]} 次決策；原因 `{json.dumps(r["stop_reason"],ensure_ascii=False)}`。' for r in rows if not r["completed"])
    failure_details="\n".join(f'- {r["family"]} seed{r["seed"]} {r["variant"]}最後{r["window_actions"]}個動作：'
        f'{r["unique_positions"]}個不同位置／{r["unique_coverage_sets"]}個覆蓋集合，所選位置接收者平均電量比例 {r["mean_selected_recipient_energy_ratio"]:.3f}，'
        f'計畫移動距離中位數 {r["median_planned_move_meters"]:.6f}m；'
        f'搜尋平均深度 {r["window_depth_mean"]:.2f}，模擬路徑對應物理未來平均 {r["window_lookahead_seconds_mean"]:.2f}秒。'
        for r in failure_diagnostics if r["mean_selected_recipient_energy_ratio"] is not None)
    profiles="\n".join(f'- {r["family"]} node8：同狀態每決策平均候選生成 {r["generation_seconds_mean"]:.2f} 秒，'
        f'selector（含特徵）{r["selector_seconds_mean"]:.2f} 秒。' for r in replay_stats if r["variant"]=="node8")
    report=f'''# 原版LPBTS、固定32、逐節點8：閉迴路比較與停滯紀錄

2026-10-18。共18個episode紀錄：六個已封存原版基線、12個新實驗；
其中真正完成horizon為 **{result["completed_episodes"]}/18**，其餘明列停止原因。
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

{chr(10).join(table)}

存活率及alive-AUC只對完成者計算；未完成者不填0%，也不拿當下存活率冒充終局。
若完成數不同，表中平均值不是同一組seeds，不能直接推論優劣；以後面的完整配對為準。
CPU及決策數是已消耗的實際成本，未完成者只含prefix，不能當作整個horizon的省時。
詳細服務能量、移動與返航次數在CSV；失敗prefix的這些值也不是整episode總量。

### 停止原因

{failures if failures else "所有新實驗均完成horizon，沒有觸發停止規則。"}

v1前測觀察到反覆微小服務後中止，source/progress與原因保留在原目錄。
v2才加入實驗層guard：24個真實動作只前進≤30秒，或超過1024決策／7200 CPU秒，就保存prefix並停止。
這是看過前測之後的修訂，非原先預註冊門檻；沒有更改任何模型動作或模擬物理。
stalled表示在此門檻下沒有實用進展，不能據此證明它在無限時間下永遠不會完成。
resource_limit則是本輪資源截斷，不能當作終局表現。未完成結果具有選擇性缺失。

最後窗口的行為診斷（電量由實際決策snapshot計算，不是從神經網路分數推測）：

{failure_details if failure_details else "沒有未完成prefix可分析。"}

{chr(10).join(seed_table)}

逐seed配對差異：

{contrasts}

每族最多3個完整配對；未完成不是隨機缺失，不用完成者的小樣本差異宣稱整體優越。

## 新的同狀態時間與深度

三方法都暖幾何與模型，單執行緒串行、輪替順序；沒有與完整episode同時執行。

{chr(10).join(timing)}

配對時間比是各狀態variant/release比值再平均。重播深度以simulation數加權。
早期snapshot的速度不能直接外推整個episode，後期候選數與充電網路狀態不同。
這是固定edge budget比較，尚未做固定真實秒數的搜尋停止條件。
規劃耗用的真實秒數不回灌模擬時鐘，沿用原版設定；長計算本身不直接增加本輪的模擬耗電。

node8成本拆解：

{profiles}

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

fallback合計：{result["fallback_total"]}；edge與simulation計數已核對。
來源commit：`{manifest["source_commit"]}`；本輪source內容hash：`{manifest["implementation_sha256"]}`。
selector SHA256：`{manifest["selector_sha256"]}`。
固定設定見[協定](node8_comparison_protocol.md)。
原始產物：`{out.relative_to(ROOT)}/`；圖表：`comparison.png`／`comparison.svg`。
小型CSV與summary保留於docs，生成資料與模型保持Git忽略。
'''
    (out/"report.md").write_text(report)
    docs=ROOT/"docs/experiments"
    for src,dst in (("report.md","node8_comparison_report.md"),("summary.json","node8_comparison_summary.json"),
        ("episodes_summary.csv","node8_comparison_episodes.csv"),("matched_summary.csv","node8_comparison_matched.csv")):
        (docs/dst).write_bytes((out/src).read_bytes())
    inventory={str(p.relative_to(ROOT)):{"bytes":p.stat().st_size,"sha256":sha(p)}
               for p in sorted(out.rglob("*")) if p.is_file() and p.suffix!=".log" and p.name!="work_state.json"}
    for p in (ROOT / "results/node8_comparison_v1/aborted_preflight.json", ROOT / "results/node8_comparison_v1/source.zip"):
        inventory[str(p.relative_to(ROOT))]={"bytes":p.stat().st_size,"sha256":sha(p)}
    (docs/"node8_comparison_artifacts.json").write_text(json.dumps(inventory,indent=2)+"\n")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
