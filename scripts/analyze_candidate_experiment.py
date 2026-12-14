#!/usr/bin/env python3
"""Validate and summarize the completed fixed-budget A/B/C/D experiment."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from lpbts.candidate_experiment import VARIANTS
from run_candidate_experiment import FAMILIES, atomic_json


def average(values):
    return statistics.mean(values) if values else 0.0


def histogram(rows, field):
    result = Counter()
    for row in rows:
        result.update({int(k): v for k, v in row[field].items()})
    return result


def depth_metrics(diagnostics):
    endpoints = histogram(diagnostics, "simulation_endpoint_depth_hist")
    nodes = histogram(diagnostics, "new_node_depth_hist")
    traversal = histogram(diagnostics, "traversal_depth_hist")
    sims = sum(endpoints.values())
    tokens = sum(traversal.values())
    return {
        "simulation_depth_mean": sum(k * v for k, v in endpoints.items()) / max(1, sims),
        "new_node_depth_mean": sum(k * v for k, v in nodes.items()) / max(1, sum(nodes.values())),
        "depth_ge4_fraction": sum(v for k, v in endpoints.items() if k >= 4) / max(1, sims),
        "depth_ge5_fraction": sum(v for k, v in endpoints.items() if k >= 5) / max(1, sims),
        "depth16_fraction": endpoints[16] / max(1, sims),
        "depth_max": max(endpoints, default=0),
        "top2_token_fraction": (traversal[1] + traversal[2]) / max(1, tokens),
        "root_arms_depth4_mean": average([d["root_arms_reaching_depth4"] for d in diagnostics]),
        "root_arms_depth5_mean": average([d["root_arms_reaching_depth5"] for d in diagnostics]),
        "root_visited_arms_mean": average([d["root_visited_arms"] for d in diagnostics]),
        "horizon_seconds_mean": average([d["simulation_horizon_seconds_mean"] for d in diagnostics]),
        "candidate_retained_fraction": sum(d["candidate_retained_total"] for d in diagnostics) /
            max(1, sum(d["candidate_full_total"] for d in diagnostics)),
        "root_full_candidates_mean": average([d["root_candidates"]["full_candidates"] for d in diagnostics]),
        "root_retained_candidates_mean": average([d["root_candidates"]["retained_candidates"] for d in diagnostics]),
        "root_active_arms_mean": average([d["root_active_arms_final"] for d in diagnostics]),
        "generator_seconds_mean": average([d["generator_seconds"] for d in diagnostics]),
        "expand_seconds_mean": average([d["expand_seconds"] for d in diagnostics]),
        "value_seconds_mean": average([d["value_seconds"] for d in diagnostics]),
        "search_seconds_mean": average([d["search_seconds"] for d in diagnostics]),
    }


def episode_metrics(row):
    traces = row["traces"]
    diagnostic = [t["experiment"] for t in traces]
    return {"family": row["family"], "seed": row["seed"], "variant": row["variant"],
        "survival": row["survival"], "alive_auc": row["alive_auc"]["alive_auc"],
        "decisions": row["decisions"], "episode_seconds": row["secs"],
        "cpu_seconds": row["cpu_seconds"], "decision_seconds_mean": average([t["decision_secs"] for t in traces]),
        "cpu_seconds_per_decision": row["cpu_seconds"] / max(1, row["decisions"]),
        "policy_calls_per_decision": average([t["search"]["policy_calls"] for t in traces]),
        "critic_calls_per_decision": average([t["search"]["critic_calls"] for t in traces]),
        "simulations_per_decision": average([t["search"]["simulations"] for t in traces]),
        "movement": row["summary"]["movement"],
        "received_energy": row["summary"]["sensor_received_energy_total"],
        "fallback": row["fallback"], **depth_metrics(diagnostic)}


def validate(raw, replay, manifest):
    expected = {(f, s, v) for f, spec in FAMILIES.items() for s in spec["seeds"] for v in VARIANTS}
    actual = {(r["family"], r["seed"], r["variant"]) for r in raw}
    if actual != expected or len(raw) != 24:
        raise RuntimeError(f"incomplete episodes: missing {sorted(expected - actual)}")
    if len(replay) != 72:
        raise RuntimeError(f"expected 72 replay rows, got {len(replay)}")
    index = {(r["family"], r["seed"], r["variant"]): r for r in raw}
    for family, spec in FAMILIES.items():
        for seed in spec["seeds"]:
            rows = [index[family, seed, variant] for variant in VARIANTS]
            if len({r["scenario"]["initial_state_sha256"] for r in rows}) != 1:
                raise AssertionError("variants received different initial states")
            if family == "uniform" and len({r["scenario"]["physics_sha256"] for r in rows}) != 1:
                raise AssertionError("variants received different physics")
    cap = manifest["planner_config"]["max_depth"]
    for row in raw:
        assert row["implementation_sha256"] == manifest["implementation_sha256"]
        assert row["policy_sha256"] == manifest["policy_sha256"]
        assert row["critic_sha256"] == manifest["critic_sha256"]
        assert row["fallback"] == 0
        assert row["horizon"] == FAMILIES[row["family"]]["horizon"]
        assert row["decisions"] == len(row["traces"])
        for trace in row["traces"]:
            diagnostic = trace["experiment"]
            search = trace["search"]
            assert row["edge_budget"] <= search["edge_tokens"] < row["edge_budget"] + cap
            assert sum(diagnostic["traversal_depth_hist"].values()) == search["edge_tokens"]
            assert sum(diagnostic["simulation_endpoint_depth_hist"].values()) == search["simulations"]
            assert abs(sum(trace["pi_search"]) - 1) < 1e-10
    matched = {}
    for row in replay:
        key = row["family"], row["seed"], row["phase"]
        matched.setdefault(key, []).append(row)
        assert row["implementation_sha256"] == manifest["implementation_sha256"]
        assert row["edge_budget"] <= row["edge_tokens"] < row["edge_budget"] + cap
        if row["variant"] == "A":
            original = index[row["family"], row["seed"], "A"]["traces"][row["decision_index"]]
            assert row["selected_action"] == original["selected_canonical_action_id"]
            assert row["root_value"] == original["root_V"]
            assert row["edge_tokens"] == original["search"]["edge_tokens"]
    assert len(matched) == 18
    for rows in matched.values():
        assert {r["variant"] for r in rows} == set(VARIANTS)
        assert len({r["snapshot_sha256"] for r in rows}) == 1
        assert len({r["root_value"] for r in rows}) == 1
    return {"episodes": 24, "replays": 72, "matched_states": 18,
            "paired_initial_states_equal": True, "checkpoint_hashes_match": True,
            "zero_fallbacks": True, "edge_accounting_matches": True,
            "replayed_A_actions_and_values_match_episodes": True}


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def aggregate(episodes, replays):
    summary = {"episodes": {}, "replay": {}, "paired_quality": [], "factorial_quality": []}
    for family in FAMILIES:
        ep_family = [r for r in episodes if r["family"] == family]
        rp_family = [r for r in replays if r["family"] == family]
        summary["episodes"][family] = {}
        summary["replay"][family] = {}
        for variant in VARIANTS:
            group = [r for r in ep_family if r["variant"] == variant]
            metrics = {key: average([r[key] for r in group]) for key, value in group[0].items()
                       if isinstance(value, (float, int)) and key != "seed"}
            metrics["survival_sd"] = statistics.stdev(r["survival"] for r in group)
            metrics["alive_auc_sd"] = statistics.stdev(r["alive_auc"] for r in group)
            summary["episodes"][family][variant] = metrics
            group = [r for r in rp_family if r["variant"] == variant]
            metrics = depth_metrics([r["experiment"] for r in group])
            metrics["seconds_mean"] = average([r["secs"] for r in group])
            baseline = {(r["seed"], r["phase"]): r for r in rp_family if r["variant"] == "A"}
            ratios = [r["secs"] / baseline[r["seed"], r["phase"]]["secs"] for r in group]
            metrics["paired_time_ratio_mean"] = average(ratios)
            metrics["paired_time_ratio_median"] = statistics.median(ratios)
            metrics["paired_time_ratio_min"] = min(ratios)
            metrics["paired_time_ratio_max"] = max(ratios)
            metrics["action_agreement_with_A"] = average([
                r["selected_action"] == baseline[r["seed"], r["phase"]]["selected_action"] for r in group])
            summary["replay"][family][variant] = metrics
        for seed in FAMILIES[family]["seeds"]:
            base = next(r for r in ep_family if r["seed"] == seed and r["variant"] == "A")
            cell = {r["variant"]: r for r in ep_family if r["seed"] == seed}
            for metric in ("survival", "alive_auc"):
                a, b, c, d = [cell[v][metric] for v in VARIANTS]
                summary["factorial_quality"].append({"family": family, "seed": seed, "metric": metric,
                    "compression_without_unpruning": b-a, "compression_with_unpruning": d-c,
                    "unpruning_without_compression": c-a, "unpruning_with_compression": d-b,
                    "interaction": d-c-b+a})
            for row in (r for r in ep_family if r["seed"] == seed):
                summary["paired_quality"].append({"family": family, "seed": seed,
                    "variant": row["variant"], "survival_delta": row["survival"] - base["survival"],
                    "alive_auc_delta": row["alive_auc"] - base["alive_auc"]})
    return summary


def plot(summary, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = ["#586475", "#278477", "#d58a28", "#7653a4"]
    variants = list(VARIANTS)
    figure, axes = plt.subplots(2, 3, figsize=(13, 7), constrained_layout=True)
    for row, family in enumerate(FAMILIES):
        episode = summary["episodes"][family]
        replay = summary["replay"][family]
        bars = axes[row, 0].bar(variants, [100 * episode[v]["survival"] for v in variants], color=colors)
        axes[row, 0].bar_label(bars, fmt="%.1f", padding=3)
        axes[row, 0].set_ylabel("Terminal survival (%)")
        axes[row, 0].set_ylim(0, 100)
        axes[row, 0].set_title(f"{family}: complete episodes (3 seeds)")
        bars = axes[row, 1].bar(variants, [replay[v]["paired_time_ratio_mean"] for v in variants], color=colors)
        axes[row, 1].bar_label(bars, fmt="%.2f", padding=3)
        axes[row, 1].axhline(1, color="#333333", linewidth=1, linestyle="--")
        axes[row, 1].set_ylabel("Serial matched-state time / A")
        axes[row, 1].set_title("Same 2,048-edge budget (9 states)")
        bars = axes[row, 2].bar(variants, [replay[v]["simulation_depth_mean"] for v in variants], color=colors)
        axes[row, 2].bar_label(bars, fmt="%.2f", padding=3)
        axes[row, 2].axhspan(4, 5, color="#278477", alpha=0.1)
        axes[row, 2].set_ylabel("Simulation endpoint depth")
        axes[row, 2].set_title("Matched-state depth (pooled simulations)")
        for ax in axes[row]:
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", alpha=0.15)
            ax.set_axisbelow(True)
    figure.suptitle("Single-charger candidate compression and progressive unpruning", fontsize=15)
    figure.savefig(out / "comparison.png", dpi=180)
    figure.savefig(out / "comparison.svg")
    plt.close(figure)


def report(summary, manifest, validation, out):
    lines = ["# 單車候選壓縮與搜尋深度：A／B／C／D 第一輪結果", "",
        "本報告為固定 edge budget 的開發性消融；每種部署3個seeds，不能據此宣稱統計顯著或全面優於原版。",
        "完整實驗定義見 [實驗契約](candidate_round1_protocol.md)。", "",
        "A＝原版；B＝每個覆蓋集合最多兩個代表點；C＝原版候選＋漸進開放；D＝壓縮＋漸進開放。",
        "這裡A–D是實驗版本名稱，四者使用同一組發布版checkpoint，不是不同訓練世代。",
        "沿用 frozen policy／critic、K=32、每次決策2048 edge tokens，沒有重訓或改變物理。", "",
        "## 完整 episodes：品質與成本", "",
        "均勻部署seeds700–702、horizon30000秒；群聚部署seeds900–902、horizon20000秒。",
        "兩組也有不同耗電／感測／轉送設定，不能把跨組差異歸因於幾何部署；方法效果只在同案例內配對比較。",
        "以下先對每個episode計算指標，再取3個seeds的平均；品質以百分比呈現。", "",
        "| 部署 | 版本 | 存活率 % | alive-AUC % | 決策數 | CPU秒/決策 | 新節點深度 | simulation深度 | ≥4層 % | ≥5層 % |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    findings = ["## 本輪判讀與下一步", "",
        "**建議先保留B作為下一輪研究基礎；目前沒有同時達成低成本、平均前瞻4–5步的目標。**",
        "A保留原版決策行為並加入共用量測；B–D均為明確啟用的實驗版本，沒有取代release預設。", ""]
    for family, label in (("uniform", "均勻部署"), ("clustered", "群聚部署")):
        a, b, d = [summary["episodes"][family][v] for v in "ABD"]
        rb, rd = [summary["replay"][family][v] for v in "BD"]
        findings.append(
            f"- {label}：B的平均存活率較A增加{100*(b['survival']-a['survival']):.2f}個百分點，"
            f"alive-AUC增加{100*(b['alive_auc']-a['alive_auc']):.3f}個百分點。"
            f"相同狀態的平均時間倍率為{rb['paired_time_ratio_mean']:.3f}；"
            f"完整episode的平均CPU總時間變化為{100*(b['cpu_seconds']/a['cpu_seconds']-1):+.1f}%。"
            f"D相對B的存活率差為{100*(d['survival']-b['survival']):+.2f}個百分點，"
            f"相同狀態時間為A的{rd['paired_time_ratio_mean']:.3f}倍。")
    findings += ["",
        "B的alive-AUC在六個seed均高於A，terminal survival五勝一負；D的terminal survival六個seed均高於A，"
        "但相較B，均勻部署僅多0.27個百分點，群聚部署少1.20個百分點。C六個seed沒有任何一個terminal survival高於A。"
        "這是本輪配對觀察，不是統計顯著性結論。", "",
        "**搜尋確實深入，但平均仍約3.5–3.6層。** 在相同狀態上，C／D約55–56%的simulation到達第4層，"
        "約12–17%到達第5層；前兩層消耗的token比例從約91%降到55–56%。"
        "深度16上限沒有觸及；budget確實移到較深層。代價是被訪問的根分支從約29個減至13–14個。"
        "C的平均搜尋時間增加44%／74%，D增加15%／47%（均勻／群聚）。", "",
        "**候選減少不等於整段搜尋等比例加速。** 初始候選減少約24–29%；群聚案例2351→1690、2250→1601、2527→1822，"
        "尚未達到約1000點。後續因sensor死亡、覆蓋集合合併，整棵搜尋樹的候選保留比例約60–62%。"
        "壓縮版的policy呼叫數反而可能增加；目前做法仍先建立完整候選物件，再分組壓縮，只省下部分特徵與評分成本。"
        "群聚B的配對時間倍率範圍為0.742–1.527，中位數0.905、平均0.995；平均近乎持平，不能承諾每次決策都更快。", "",
        "下一輪建議先把相同覆蓋集合的辨識與代表選取移到候選物件建立前，驗證省下的生成成本；"
        "再用固定實際決策時間比較「根節點維持較寬、只在深層漸進開放」。"
        "同時限制或記錄policy展開／候選評分量，不能只把edge tokens當成計算成本。"
        "之後才比較每組1／2／4個代表或不同覆蓋集合融合。這些是後續建議，本輪未實作或調參。", "",
        "本輪未重訓，不能據此排除新policy／critic訓練後的改善；也沒有把規劃的wall-time延遲回灌到物理模擬時間。", ""]
    insertion = lines.index("## 完整 episodes：品質與成本")
    lines[insertion:insertion] = findings
    for family, variants in summary["episodes"].items():
        for variant, m in variants.items():
            lines.append(f"| {family} | {variant} | {100*m['survival']:.2f} | {100*m['alive_auc']:.3f} | "
                f"{m['decisions']:.1f} | {m['cpu_seconds_per_decision']:.2f} | {m['new_node_depth_mean']:.3f} | "
                f"{m['simulation_depth_mean']:.3f} | {100*m['depth_ge4_fraction']:.1f} | {100*m['depth_ge5_fraction']:.1f} |")
    lines += ["", "完整episodes以8個單執行緒process並行。CPU時間有記錄，但仍可能受快取／散熱影響；",
        "演算法速度判斷應優先看下一節串行matched-state重播。路線改變也會改變決策數與遇到的狀態。", "",
        "## 相同狀態串行重播", "",
        "每個A episode各取早／中／晚3個狀態，共18個狀態、72次搜尋；每版本面對同一狀態與規劃seed。",
        "每次搜尋先暖幾何cache與模型；同樣固定2048 edge budget，不是固定wall-time實驗。",
        "深度為每種部署全部simulation加權；時間倍率為9個狀態各自對A的比值取平均。", "",
        "| 部署 | 版本 | 候選保留 % | 搜尋秒 | 時間/A | 新節點深度 | simulation深度 | ≥4層 % | ≥5層 % | 前2層token % | 根分支到4層 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for family, variants in summary["replay"].items():
        for variant, m in variants.items():
            lines.append(f"| {family} | {variant} | {100*m['candidate_retained_fraction']:.1f} | {m['seconds_mean']:.2f} | "
                f"{m['paired_time_ratio_mean']:.3f} | {m['new_node_depth_mean']:.3f} | {m['simulation_depth_mean']:.3f} | "
                f"{100*m['depth_ge4_fraction']:.1f} | {100*m['depth_ge5_fraction']:.1f} | "
                f"{100*m['top2_token_fraction']:.1f} | {m['root_arms_depth4_mean']:.2f} |")
    lines += ["", "候選保留比例以所有展開節點候選總數計算；不同搜尋會走到不同深層狀態，不能當成完全相同候選的逐點比值。",
        "初始根候選及每個重播的時間／深度明細另存CSV。", "",
        "| 部署 | 版本 | 平均前瞻秒（未裁切） | 訪問根分支數 | 根分支到5層 | 終點達深度16 % | 動作與A相同 % |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for family, variants in summary["replay"].items():
        for variant, m in variants.items():
            lines.append(f"| {family} | {variant} | {m['horizon_seconds_mean']:.1f} | "
                f"{m['root_visited_arms_mean']:.2f} | {m['root_arms_depth5_mean']:.2f} | "
                f"{100*m['depth16_fraction']:.2f} | {100*m['action_agreement_with_A']:.1f} |")
    lines += ["", "## 配對品質差異", "",
        "相對同seed的A；單位為百分點，正值較好。", "",
        "| 部署 | seed | 版本 | 存活率差 | alive-AUC差 |", "| --- | ---: | --- | ---: | ---: |"]
    for row in summary["paired_quality"]:
        if row["variant"] != "A":
            lines.append(f"| {row['family']} | {row['seed']} | {row['variant']} | "
                         f"{100*row['survival_delta']:+.2f} | {100*row['alive_auc_delta']:+.3f} |")
    lines += ["", "## 初始狀態到底壓縮多少", "",
        "以下比較同一個初始狀態；每種覆蓋集合保留至多兩點，未設定全域候選數上限。",
        "B／D相同，A／C相同。", "",
        "| 部署 | seed | 原始候選 | 不同覆蓋集合 | 壓縮後候選 | 減少 % |",
        "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for row in summary["initial_candidates"]:
        lines.append(f"| {row['family']} | {row['seed']} | {row['full']} | {row['coverage_sets']} | "
            f"{row['retained']} | {100*(1-row['retained']/row['full']):.1f} |")
    lines += ["", "## 兩個因素分開看", "",
        "以下是每個seed先作差，再取3個seed平均；品質單位為百分點。交互作用為D−C−B＋A。",
        "這些是本輪設定下的描述性差異，不作顯著性推論。", "",
        "| 部署 | 指標 | 壓縮 B−A | 壓縮 D−C | 漸進開放 C−A | 漸進開放 D−B | 交互作用 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for family in FAMILIES:
        for metric in ("survival", "alive_auc"):
            group = [r for r in summary["factorial_quality"] if r["family"] == family and r["metric"] == metric]
            columns = ["compression_without_unpruning", "compression_with_unpruning",
                       "unpruning_without_compression", "unpruning_with_compression", "interaction"]
            values = [100*average([r[key] for r in group]) for key in columns]
            lines.append(f"| {family} | {metric} | " + " | ".join(f"{v:+.3f}" for v in values) + " |")
    lines += ["", "## 完整episodes的計算成本分解", "",
        "以下為每次決策的episode內平均，再對3個seeds取平均。候選生成與展開時間會受實際路線影響。",
        "展開其餘時間＝展開總時間減候選生成時間，包含特徵建構、policy推論與抽樣；不等於純神經網路時間。", "",
        "| 部署 | 版本 | policy呼叫/決策 | critic呼叫/決策 | 候選生成秒/決策 | 展開其餘秒/決策 | value秒/決策 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for family, variants in summary["episodes"].items():
        for variant, m in variants.items():
            lines.append(f"| {family} | {variant} | {m['policy_calls_per_decision']:.1f} | "
                f"{m['critic_calls_per_decision']:.1f} | {m['generator_seconds_mean']:.2f} | "
                f"{m['expand_seconds_mean']-m['generator_seconds_mean']:.2f} | {m['value_seconds_mean']:.2f} |")
    lines += ["", "## 深度與時間的解讀", "",
        "- 新節點深度對齊原版effective_depth_mean；simulation終點深度額外包含重複抵達cached terminal及深度上限的搜尋。",
        "- 根分支到4層的數量用來辨認深層證據是否只集中在極少數第一步，不能只看最大深度。",
        "- 每個動作的充電／回充耗時不同；更深的動作序列不必然推進更多物理時間。精簡JSON保留時間前瞻指標，",
        "  該指標使用規劃transition的時間差，未裁切至episode剩餘horizon。",
        "- 漸進開放可能讓更多非根節點反覆被訪問、進而觸發昂貴的整批候選prior評分；即使simulation數變少也可能更慢。",
        "- 同覆蓋集合的位置不等價：此壓縮可能損失移動或充電效率。沒有更動、重新分攤或補償原版充電物理。",
        "- 壓縮也會改變softmax正規化與每種覆蓋集合的prior總質量；品質變化同時包含這個動作分布效果，",
        "  不能把B／D解讀成原策略的無損加速。候選代表是在NN評分前選出，未先評分全體再挑選。",
        "", "## 驗證與重現", "",
        f"- 完成{validation['episodes']}個完整episodes、{validation['replays']}次重播，無fallback。",
        "- 四版本初始狀態hash一致；uniform物理fingerprint一致；checkpoint hash一致。",
        "- 搜尋edge token與simulation終點數記帳通過；重播A的動作、root value及tokens與原episode一致。",
        "- 原版release checks與新增科學契約測試通過。原版runtime程式與frozen checkpoints沒有修改。",
        f"- 來源基底commit：`{manifest['source_commit']}`；實作指紋：`{manifest['implementation_sha256']}`。",
        "  新增實作以逐檔hash及source.zip封存；分析程式另存analysis_source.py並記錄hash，不把基底commit誤當成新增實作的commit。",
        f"- Python：{manifest['python'].split()[0]}；torch：{manifest['torch']}；numpy：{manifest['numpy']}；networkx：{manifest['networkx']}。",
        "- 初次最新相依環境造成release候選數不符，改用上游版本後通過；未修改預期值。",
        "- 原始產物保存在`results/candidate_round1/`（Git忽略）；來源封存、環境及資料hash見`candidate_round1_artifacts.json`。",
        "- 重現時pilot請使用獨立輸出，例如`--phase pilot --workers 4 --out results/candidate_round1_pilot_reproduction`，",
        "  再以全新的正式輸出目錄執行`--phase episodes --workers 8`。manifest的workers欄記錄建立目錄時的值，",
        "  不會因resume變更；不要把pilot的manifest沿用為正式批次的資源紀錄。本次正式manifest確實以8個workers建立。",
        "- 本次先導與實作調整階段資料另存`results/candidate_round1_pilot/`，未納入正式結果或產物hash清單。",
        "- 本輪沒有重訓、不同覆蓋集合的幾何融合、固定wall-time比較或多車實驗。", ""]
    (out / "candidate_round1_report.md").write_text("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, default=ROOT / "results/candidate_round1")
    ap.add_argument("--output", type=Path, default=ROOT / "docs/experiments")
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((args.input / "manifest.json").read_text())
    raw = [json.loads(p.read_text()) for p in sorted((args.input / "episodes").glob("*.json"))]
    replays = [json.loads(p.read_text()) for p in sorted((args.input / "replay").glob("*.json"))]
    validation = validate(raw, replays, manifest)
    episodes = [episode_metrics(row) for row in raw]
    summary = aggregate(episodes, replays)
    summary["initial_candidates"] = []
    for row in raw:
        if row["variant"] == "B":
            counts = row["traces"][0]["experiment"]["root_candidates"]
            summary["initial_candidates"].append({"family": row["family"], "seed": row["seed"],
                "full": counts["full_candidates"], "retained": counts["retained_candidates"],
                "coverage_sets": counts["coverage_sets"]})
    summary["validation"] = validation
    summary["source_commit"] = manifest["source_commit"]
    summary["implementation_sha256"] = manifest["implementation_sha256"]
    summary["analysis_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    atomic_json(args.output / "candidate_round1_summary.json", summary)
    write_csv(args.output / "candidate_round1_episodes.csv", episodes)
    replay_rows = [{"family": r["family"], "seed": r["seed"], "phase": r["phase"],
        "variant": r["variant"], "state_time": r["state_time"], "seconds": r["secs"],
        "cpu_seconds": r["cpu_seconds"], "edge_tokens": r["edge_tokens"],
        **depth_metrics([r["experiment"]])} for r in replays]
    write_csv(args.output / "candidate_round1_replays.csv", replay_rows)
    report(summary, manifest, validation, args.output)
    plot(summary, args.input)
    (args.input / "analysis_source.py").write_bytes(Path(__file__).read_bytes())
    # Small hash inventory is tracked; bulk raw data and chart files remain ignored.
    paths = sorted(p for p in args.input.rglob("*") if p.is_file()
                   and not p.name.endswith(".tmp") and p.name != "analysis.log")
    artifacts = {str(p.relative_to(ROOT)): {"sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                                         "bytes": p.stat().st_size} for p in paths}
    atomic_json(args.output / "candidate_round1_artifacts.json", artifacts)
    print(json.dumps({"validation": validation, "summary": summary}, indent=2))


if __name__ == "__main__":
    main()
