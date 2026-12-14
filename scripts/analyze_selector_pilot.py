#!/usr/bin/env python3
"""Audit first selector training and matched-state evaluation, then report."""
import os
import sys
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(key, "1")
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import argparse
import csv
import hashlib
import json
from collections import defaultdict
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from lpbts.root_pool import CandidateSelector


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def mean(values):
    return float(np.mean(values))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--checkpoint", required=True)
    a = ap.parse_args()
    torch.set_num_threads(1)
    out = Path(a.out).resolve()
    ckpt = torch.load(a.checkpoint, map_location="cpu", weights_only=True)
    manifest = json.loads((out / "manifest.json").read_text())
    training = json.loads((Path(a.checkpoint).parent / "training.json").read_text())
    if ckpt["training_provenance"]["data_sha256"] != sha(out / "labels_train_validation.jsonl"):
        raise AssertionError("training data hash mismatch")
    for relative, digest in manifest["source_files"].items():
        if sha(ROOT / relative) != digest:
            raise AssertionError(f"runtime source changed: {relative}")
    episodes = [json.loads(p.read_text()) for p in sorted((out / "episodes").glob("*.json"))]
    records = [r for ep in episodes for r in ep["records"]]
    groups = defaultdict(set)
    for r in records:
        groups[r["split"]].add(r["episode_id"])
        if r["teacher"]["root_actions_evaluated"] != len(r["targets"]):
            raise AssertionError("root actions not fully evaluated")
        if not all(r["observed"]):
            raise AssertionError("unexpected unknown label")
        if r["teacher_provenance"]["implementation_sha256"] != manifest["implementation_sha256"]:
            raise AssertionError("teacher source mismatch")
        if any(len(set(route["indices"])) != len(route["indices"]) for route in r["teacher"]["routes"]):
            raise AssertionError("teacher route repeats position")
    if any(groups[x] & groups[y] for x, y in (("train", "validation"), ("train", "test"), ("validation", "test"))):
        raise AssertionError("episode split leakage")
    test_ids = groups["test"]
    if test_ids & set(ckpt["training_provenance"]["train_episodes"] + ckpt["training_provenance"]["validation_episodes"]):
        raise AssertionError("checkpoint used test episodes")
    model = CandidateSelector(ckpt["width"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    retrieval = []
    with torch.no_grad():
        for r in records:
            scores = model(torch.tensor(r["features"], dtype=torch.float32)).numpy()
            order = sorted(range(len(scores)), key=lambda i: (-scores[i], r["candidate_ids"][i]))[:32]
            y = np.asarray(r["targets"])
            retrieval.append({"episode_id": r["episode_id"], "family": r["family"],
                "split": r["split"], "phase": r["phase"], "candidates": len(y),
                "positive_positions": int((y > 0).sum()),
                "recall32": float(y[order].sum() / y.sum()),
                "uniform_without_replacement_expected_recall32": min(32, len(y)) / len(y)})
    replay_rows = [json.loads(p.read_text()) for p in sorted((out / "replays").glob("*.json"))]
    retrieval_by_key = {(r["episode_id"], r["phase"]): r for r in retrieval}
    matched = defaultdict(dict)
    for r in replay_rows:
        matched[(r["episode_id"], r["phase"])][r["variant"]] = r
        d = r["diagnostic"]
        if sum(int(k) * v for k, v in d["traversal_depth_hist"].items()) < 0:
            raise AssertionError("invalid depth histogram")
        if sum(d["traversal_depth_hist"].values()) != r["edge_tokens"]:
            raise AssertionError("token accounting mismatch")
        if sum(d["simulation_endpoint_depth_hist"].values()) != r["simulations"]:
            raise AssertionError("simulation accounting mismatch")
        if r["selector_sha256"] != sha(a.checkpoint):
            raise AssertionError("mixed checkpoints")
        if abs(r["learned_recall32"] - retrieval_by_key[(r["episode_id"], r["phase"])]["recall32"]) > 1e-7:
            raise AssertionError("stored-feature vs live-feature selector discrepancy")
    expected = {(r["episode_id"], r["phase"]) for r in records
                if r["split"] == "test" and r["phase"] in ("early", "late")}
    if set(matched) != expected:
        raise AssertionError("missing test states")
    for key, variants in matched.items():
        if set(variants) != {"release", "control", "learned", "oracle"}:
            raise AssertionError("missing method")
        if len({r["state_hash"] for r in variants.values()}) != 1:
            raise AssertionError("unmatched states")
        if max(r["root_value"] for r in variants.values()) - min(r["root_value"] for r in variants.values()) > 1e-7:
            raise AssertionError("root critic discrepancy")
    stats = []
    for family in ("uniform", "clustered"):
        for variant in ("release", "control", "learned", "oracle"):
            rows = [r for r in replay_rows if r["family"] == family and r["variant"] == variant]
            ratio = [r["seconds"] / matched[(r["episode_id"], r["phase"])]["release"]["seconds"] for r in rows]
            count = sum(r["simulations"] for r in rows)
            depth = sum(r["diagnostic"]["simulation_depth_mean"] * r["simulations"] for r in rows) / count
            stats.append({"family": family, "variant": variant, "states": len(rows),
                "seconds_mean": mean([r["seconds"] for r in rows]),
                "paired_time_ratio_mean": mean(ratio), "paired_time_ratio_median": float(np.median(ratio)),
                "teacher_recall_mean": mean([r["teacher_positive_mass_recall"] for r in rows]),
                "simulation_depth_pooled": depth,
                "depth_ge4_fraction": sum(r["diagnostic"]["simulation_depth_ge4_fraction"] * r["simulations"] for r in rows) / count,
                "policy_calls_mean": mean([r["policy_calls"] for r in rows]),
                "critic_calls_mean": mean([r["critic_calls"] for r in rows])})
    retrieval_stats = []
    for split in ("train", "validation", "test"):
        for family in ("uniform", "clustered"):
            rows = [r for r in retrieval if r["split"] == split and r["family"] == family]
            retrieval_stats.append({"split": split, "family": family, "states": len(rows),
                **{k + "_mean": mean([r[k] for r in rows]) for k in
                   ("candidates", "positive_positions", "recall32", "uniform_without_replacement_expected_recall32")}})
    contrasts = []
    for family in ("uniform", "clustered"):
        pairs = [v for v in matched.values() if v["learned"]["family"] == family]
        contrasts.append({"family": family,
            "learned_vs_control_recall_pp": mean([(v["learned"]["teacher_positive_mass_recall"] -
                v["control"]["teacher_positive_mass_recall"]) * 100 for v in pairs]),
            "learned_vs_control_time_ratio": mean([v["learned"]["seconds"] / v["control"]["seconds"] for v in pairs]),
            "learned_vs_control_depth_delta": mean([v["learned"]["diagnostic"]["simulation_depth_mean"] -
                v["control"]["diagnostic"]["simulation_depth_mean"] for v in pairs])})
    summary = {"date": "2026-10-18", "source_commit": manifest["source_commit"],
        "implementation_sha256": manifest["implementation_sha256"],
        "selector_sha256": sha(a.checkpoint), "selected_epoch": ckpt["selected_epoch"],
        "validation_at_selected_epoch": ckpt["validation"], "parameters": sum(p.numel() for p in model.parameters()),
        "episode_counts": {split: len(ids) for split, ids in groups.items()},
        "record_counts": {split: sum(r["split"] == split for r in records) for split in groups},
        "replays": len(replay_rows), "matched_states": len(matched), "retrieval": retrieval_stats,
        "matched_search": stats, "learned_vs_control": contrasts, "closed_loop_trained_evaluation": False,
        "teacher_seconds_total": sum(r["teacher_seconds"] for r in records),
        "collection_fallbacks": sum(e["collection_fallbacks"] for e in episodes),
        "analysis_sha256": sha(__file__)}
    (out / "analysis_source.py").write_bytes(Path(__file__).read_bytes())
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    for name, rows in (("retrieval", retrieval), ("matched", stats)):
        with (out / f"{name}.csv").open("w") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    history = training["history"]
    ax = axes[0, 0]
    for key, label in (("train_loss", "Train"), ("val_loss", "Validation")):
        ax.plot([r["epoch"] for r in history], [r[key] for r in history], label=label)
    ax.axvline(ckpt["selected_epoch"], color="grey", ls="--", alpha=.6)
    ax.set(xlabel="Epoch", ylabel="Balanced soft-label BCE", title="Training (checkpoint chosen by validation)")
    ax.legend()
    colors = ["#777777", "#d89b39", "#3478ba", "#46956f"]
    for ax, key, title, ylabel in ((axes[0, 1], "teacher_recall_mean", "Held-out teacher membership recall", "Recall (not network survival)"),
        (axes[1, 0], "paired_time_ratio_mean", "Matched-state decision time", "Mean paired ratio to release"),
        (axes[1, 1], "simulation_depth_pooled", "Search depth under 2,048 edge tokens", "Mean simulation endpoint depth")):
        for index, variant in enumerate(("release", "control", "learned", "oracle")):
            values = [next(r[key] for r in stats if r["family"] == family and r["variant"] == variant)
                      for family in ("uniform", "clustered")]
            ax.bar(np.arange(2) + (index - 1.5) * .19, values, width=.18, label=variant, color=colors[index])
        ax.set_xticks([0, 1], ["Uniform", "Clustered"])
        ax.set(title=title, ylabel=ylabel)
        if key == "teacher_recall_mean":
            ax.set_ylim(0, 1.08)
            ax.legend(fontsize=8, ncol=2)
    fig.suptitle("Root-pool selector pilot: 2 held-out seeds per family, early + late states", fontsize=12)
    fig.tight_layout()
    fig.savefig(out / "comparison.png", dpi=160)
    fig.savefig(out / "comparison.svg")
    plt.close(fig)
    table = ["| 網路 | 方法 | 老師recall | 平均秒數 | 配對時間比 | 平均深度 |", "|---|---|---:|---:|---:|---:|"]
    for r in stats:
        table.append(f'| {r["family"]} | {r["variant"]} | {r["teacher_recall_mean"]:.1%} | {r["seconds_mean"]:.2f} | {r["paired_time_ratio_mean"]:.3f} | {r["simulation_depth_pooled"]:.3f} |')
    recall_table = ["| 資料 | 網路 | 狀態數 | 候選數均值 | 正向位置均值 | recall32 | 隨機32預期recall |", "|---|---|---:|---:|---:|---:|---:|"]
    for r in retrieval_stats:
        recall_table.append(f'| {r["split"]} | {r["family"]} | {r["states"]} | {r["candidates_mean"]:.1f} | {r["positive_positions_mean"]:.1f} | {r["recall32_mean"]:.1%} | {r["uniform_without_replacement_expected_recall32_mean"]:.1%} |')
    contrast_text = "\n".join(f'- {r["family"]}：learned相對control的老師recall差 {r["learned_vs_control_recall_pp"]:+.2f} 個百分點；'
        f'配對時間比 {r["learned_vs_control_time_ratio"]:.3f}；平均每狀態深度差 {r["learned_vs_control_depth_delta"]:+.3f}。' for r in contrasts)
    report = f'''# 候選篩選模型：首次訓練與測試

2026-10-18。已完成模型訓練及{len(matched)}個held-out相同狀態、{len(replay_rows)}次搜尋。
這輪沒有完成訓練後模型的完整閉迴路存活率比較，不能宣稱網路壽命提升。

## 預處理到底做什麼

每次真實決策生成完整原版停靠位置，轉成18維當前狀態特徵；
4,801參數MLP搭配整組候選mean/max摘要輸出分數，deterministic保留top32。
整次PUCT共用位置集合，不再逐節點生成完整候選或隨機抽樣。
各節點仍更新接收者並只對最多32個位置計算原policy prior；執行第一個動作後重規劃。
原版物理與frozen policy/critic不變，這次僅訓練額外的selector。

## 訓練內容

使用12個train、4個validation、4個test情境，兩類網路均為250 sensors；
實際狀態筆數：{summary["record_counts"]}。完整seeds與設定見[固定協定](selector_pilot_protocol.md)。
狀態由32-token原版行為策略在真實事件模擬蒐集，該低預算策略不是效能基線。
老師先對全部根候選做一步物理模擬，再做width8、depth4的受限beam search。
target是位置在最多8條elite路徑的出現比例。0表示經驗樣本未出現，不是證明位置不好。
更深64個展開名額含手工急迫性規則，葉節點沿用舊critic，因此存在老師搜尋及模型偏差。

訓練120 epochs，seed1710，Adam lr1e-3，balanced soft-label BCE，單執行緒。
依validation loss選第 **{ckpt["selected_epoch"]}** 個epoch，未用test選模型。
checkpoint SHA256：`{sha(a.checkpoint)}`。

## 模型對近似老師的召回

{chr(10).join(recall_table)}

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

{chr(10).join(table)}

配對時間比是每個狀態相對release的比值再平均，不是兩個平均秒數直接相除。
平均深度以simulation數加權；不是最大深度，也不是規劃的物理時間長度。
保留集合本身改變搜尋路徑，因此計算量與深度都須實測，不能只由候選數推論。

## 如何解讀

同樣使用固定32位置，較能隔離新模型影響的learned/control比較如下：

{contrast_text}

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
蒐集行為策略fallback合計：{summary["collection_fallbacks"]}。
source commit：`{manifest["source_commit"]}`；未提交實作hash：`{manifest["implementation_sha256"]}`。
原始資料及source.zip：`results/selector_pilot_v1/`；
模型：`{a.checkpoint}`。這些大型產物不進Git。
圖表：`results/selector_pilot_v1/comparison.png`；精簡數值與hash另附summary。
'''
    (out / "report.md").write_text(report)
    docs = ROOT / "docs/experiments"
    for source, dest in (("report.md", "selector_pilot_report.md"), ("summary.json", "selector_pilot_summary.json"),
                         ("matched.csv", "selector_pilot_matched.csv"), ("retrieval.csv", "selector_pilot_retrieval.csv")):
        (docs / dest).write_bytes((out / source).read_bytes())
    paths = [p for p in out.rglob("*") if p.is_file() and p.suffix != ".log"]
    paths += [Path(a.checkpoint).resolve(), Path(a.checkpoint).resolve().parent / "training.json"]
    inventory = {str(p.relative_to(ROOT)): {"sha256": sha(p), "bytes": p.stat().st_size} for p in sorted(paths)}
    (docs / "selector_pilot_artifacts.json").write_text(json.dumps(inventory, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
