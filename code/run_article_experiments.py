#!/usr/bin/env python3
"""Master reproducible experiment runner for the MISIS scientific article
'Графовый отбор инструментов MCP как задача о ранце с предшествованием
и контроль предусловий вызовов LLM-агента'.

Runs all CPU experiments in single-threaded BLAS mode with fixed seeds,
saves full numerical metrics to ontomcp_v2/results/article_metrics.json,
and generates publication-grade vector PDF + 300-DPI PNG figures.
"""

from __future__ import annotations

import json
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_ontomcp_v2")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
from scipy.stats import binomtest
import sklearn

from graph_inducer import (
    edge_prf,
    induce_dependency_graph,
    simulate_trajectories,
    transitive_closure_edges,
    transitive_reduction_dag,
)
from hard_queries import resolve_hard_scenarios
from milp_selector import OntoMCPv2Selector, generate_scaled_catalog
from validator_v2 import OntologicalValidatorV2, replay_loop_guard_on_llm_logs

BASE_V2 = Path(__file__).resolve().parent
ROOT = BASE_V2.parent
ONTO_PATH = ROOT / "ontomcp" / "ontology" / "tools_ontology.json"
BENCH_PATH = ROOT / "ontomcp" / "benchmark" / "scenarios.json"
LLM_PATH = ROOT / "ontomcp" / "results" / "llm_metrics.json"
RESULTS_DIR = BASE_V2 / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def detect_cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or "unknown CPU"


def bootstrap_ci_mean(values: list[float], n_boot: int = 2000, seed: int = 2026) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) == 0:
        return (0.0, 0.0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return (float(lo), float(hi))


def holm_bonferroni(p_values: dict[str, float]) -> dict[str, float]:
    """Compute step-down Holm-Bonferroni adjusted p-values (full float precision)."""
    items = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(items)
    adjusted: dict[str, float] = {}
    running_max = 0.0
    for idx, (key, pval) in enumerate(items):
        adj = min(1.0, max(running_max, pval * (m - idx)))
        running_max = adj
        adjusted[key] = float(adj)
    return adjusted


def mcnemar_exact_pvalue(a_wins: int, b_wins: int) -> float:
    """Exact two-sided McNemar test on discordant binary pairs (a_wins vs b_wins)."""
    n_disc = a_wins + b_wins
    if n_disc == 0:
        return 1.0
    return float(binomtest(min(a_wins, b_wins), n_disc, 0.5, alternative="two-sided").pvalue)


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score 95% confidence interval for binomial proportion k/n."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return (max(0.0, float(center - half)), min(1.0, float(center + half)))


def eval_retrieval_suite(
    sel: OntoMCPv2Selector,
    scenarios: list[dict[str, Any]],
    budgets: list[int],
    gamma: float = 2.0,
) -> dict[str, Any]:
    """Evaluate all selection strategies across token budgets B (incl. dense neural arms)."""
    has_dense = sel.has_dense_embeddings()
    methods = [
        "flat_tfidf",
        "flat_lsa",
        "greedy_bfs_strict",
        "greedy_closure_score",
        "greedy_closure_density",
        "milp_pckp",
    ]
    if has_dense:
        methods.extend(["flat_dense", "greedy_closure_score_dense", "milp_pckp_dense"])

    cached = []
    for sc in scenarios:
        q = sc["query"]
        s_tfidf = sel.score_tfidf(q)
        s_lsa = sel.score_lsa(q)
        u_tfidf = sel.compute_utilities(s_tfidf, gamma=gamma)
        s_dense = sel.score_dense(q) if has_dense else None
        u_dense = sel.compute_utilities(s_dense, gamma=gamma) if s_dense is not None else None
        cached.append((sc, s_tfidf, s_lsa, u_tfidf, s_dense, u_dense))

    # Warmup HiGHS solver
    sel.select_blp_pckp(cached[0][3], budget=1200, scores_for_rank=cached[0][1])

    results_by_budget: dict[str, Any] = {}
    for B in budgets:
        b_res: dict[str, Any] = {}
        milp_objs: list[float] = []
        milp_fccs: list[float] = []
        milp_dense_objs: list[float] = []
        fcc_vectors: dict[str, list[float]] = {}

        ordered_methods = ["milp_pckp"] + (["milp_pckp_dense"] if has_dense else []) + [
            m for m in methods if m not in ("milp_pckp", "milp_pckp_dense")
        ]
        for m in ordered_methods:
            recalls, precs, fccs, mrrs, tokens, n_tools, lats, feas, objs, gaps = (
                [], [], [], [], [], [], [], [], [], []
            )
            for idx_sc, (sc, s_tfidf, s_lsa, u_tfidf, s_dense, u_dense) in enumerate(cached):
                req = set(sc["required_tools"])
                if m == "flat_tfidf":
                    out = sel.select_flat_budget(s_tfidf, B, utilities=u_tfidf)
                elif m == "flat_lsa":
                    out = sel.select_flat_budget(s_lsa, B, utilities=sel.compute_utilities(s_lsa, gamma=gamma))
                elif m == "greedy_bfs_strict":
                    out = sel.select_greedy_bfs_strict(s_tfidf, B, utilities=u_tfidf)
                elif m == "greedy_closure_score":
                    out = sel.select_greedy_closure_pack(s_tfidf, B, utilities=u_tfidf, mode="score_order")
                elif m == "greedy_closure_density":
                    out = sel.select_greedy_closure_pack(s_tfidf, B, utilities=u_tfidf, mode="density")
                elif m == "milp_pckp":
                    out = sel.select_blp_pckp(u_tfidf, B, scores_for_rank=s_tfidf)
                elif m == "flat_dense":
                    assert s_dense is not None and u_dense is not None
                    out = sel.select_flat_budget(s_dense, B, utilities=u_dense)
                elif m == "greedy_closure_score_dense":
                    assert s_dense is not None and u_dense is not None
                    out = sel.select_greedy_closure_pack(s_dense, B, utilities=u_dense, mode="score_order")
                elif m == "milp_pckp_dense":
                    assert s_dense is not None and u_dense is not None
                    out = sel.select_blp_pckp(u_dense, B, scores_for_rank=s_dense)
                else:
                    raise ValueError(m)

                sel_set = set(out.tools)
                rec = len(req & sel_set) / len(req)
                prec = len(req & sel_set) / len(sel_set) if sel_set else 0.0
                fcc = 1.0 if req.issubset(sel_set) else 0.0

                if m == "flat_lsa":
                    rank_scores = s_lsa
                elif m.endswith("_dense"):
                    assert s_dense is not None
                    rank_scores = s_dense
                else:
                    rank_scores = s_tfidf
                ranked_tools = sorted(
                    out.tools,
                    key=lambda tn: (-float(rank_scores[sel.name_to_idx[tn]]), tn),
                )
                rr = 0.0
                for rank_i, tname in enumerate(ranked_tools, start=1):
                    if tname in req:
                        rr = 1.0 / rank_i
                        break

                recalls.append(rec)
                precs.append(prec)
                fccs.append(fcc)
                mrrs.append(rr)
                tokens.append(out.tokens)
                n_tools.append(len(out.tools))
                lats.append(out.latency_ms)
                feas.append(1.0 if out.feasible else 0.0)
                objs.append(out.objective)

                if m == "milp_pckp":
                    milp_objs.append(out.objective)
                    milp_fccs.append(fcc)
                elif m == "milp_pckp_dense":
                    milp_dense_objs.append(out.objective)
                elif m == "greedy_closure_score_dense":
                    z_star = milp_dense_objs[idx_sc]
                    if out.feasible and z_star > 1e-12:
                        raw_gap = (z_star - out.objective) / z_star * 100.0
                        assert raw_gap >= -1e-4, f"Unexpected negative gap {raw_gap} for {m}"
                        gaps.append(max(0.0, raw_gap))
                elif m in ("greedy_bfs_strict", "greedy_closure_score", "greedy_closure_density"):
                    z_star = milp_objs[idx_sc]
                    if out.feasible and z_star > 1e-12:
                        raw_gap = (z_star - out.objective) / z_star * 100.0
                        assert raw_gap >= -1e-4, f"Unexpected negative gap {raw_gap} for {m}"
                        gaps.append(max(0.0, raw_gap))

            fcc_vectors[m] = fccs
            n_q = len(fccs)
            k_fcc = int(round(sum(fccs)))
            fcc_lo, fcc_hi = wilson_ci(k_fcc, n_q)
            rec_lo, rec_hi = bootstrap_ci_mean(recalls)
            entry: dict[str, Any] = {
                "avg_recall": round(float(np.mean(recalls)), 6),
                "avg_precision": round(float(np.mean(precs)), 6),
                "recall_ci95": [round(rec_lo, 4), round(rec_hi, 4)],
                "fcc": round(float(np.mean(fccs)), 6),
                "fcc_count": k_fcc,
                "fcc_ci95": [round(fcc_lo, 4), round(fcc_hi, 4)],
                "avg_mrr": round(float(np.mean(mrrs)), 4),
                "avg_tokens": round(float(np.mean(tokens)), 1),
                "avg_tools": round(float(np.mean(n_tools)), 2),
                "feasible_rate": round(float(np.mean(feas)), 4),
                "median_latency_ms": round(float(np.median(lats)), 3),
                "mean_latency_ms": round(float(np.mean(lats)), 3),
                "avg_objective": round(float(np.mean(objs)), 5),
            }
            if gaps:
                g_lo, g_hi = bootstrap_ci_mean(gaps)
                entry["opt_gap_mean_pct"] = round(float(np.mean(gaps)), 2)
                entry["opt_gap_median_pct"] = round(float(np.median(gaps)), 2)
                entry["opt_gap_max_pct"] = round(float(np.max(gaps)), 2)
                entry["opt_gap_ci95_pct"] = [round(g_lo, 2), round(g_hi, 2)]
                entry["milp_strict_wins_obj"] = int(sum(1 for g in gaps if g > 1e-6))
            if m != "milp_pckp":
                w_blp = int(sum(1 for mf, cf in zip(milp_fccs, fccs) if mf > cf))
                w_oth = int(sum(1 for mf, cf in zip(milp_fccs, fccs) if cf > mf))
                entry["milp_vs_method_fcc_wins"] = w_blp
                entry["method_vs_milp_fcc_wins"] = w_oth
                entry["mcnemar_fcc_pvalue"] = float(mcnemar_exact_pvalue(w_blp, w_oth))
            b_res[m] = entry

        # Direct paired McNemar for Dense closure vs flat_dense and vs milp_pckp_dense
        if has_dense:
            for a, b in (
                ("greedy_closure_score_dense", "flat_dense"),
                ("greedy_closure_score_dense", "milp_pckp_dense"),
                ("milp_pckp_dense", "flat_dense"),
            ):
                wa = int(sum(1 for x, y in zip(fcc_vectors[a], fcc_vectors[b]) if x > y))
                wb = int(sum(1 for x, y in zip(fcc_vectors[a], fcc_vectors[b]) if y > x))
                b_res.setdefault("_dense_paired", {})[f"{a}_vs_{b}"] = {
                    "wins": [wa, wb],
                    "mcnemar_p": float(mcnemar_exact_pvalue(wa, wb)),
                }

        results_by_budget[str(B)] = b_res
    return results_by_budget


def run_ablation_gamma(
    sel: OntoMCPv2Selector,
    base_scenarios: list[dict[str, Any]],
    hard_scenarios: list[dict[str, Any]],
    budget: int = 1200,
) -> list[dict[str, Any]]:
    """Sensitivity of exact BLP utility sharpening gamma at B=1200 (TF-IDF and Dense)."""
    rows = []
    for gamma in (1.0, 2.0, 3.0):
        rb_all = eval_retrieval_suite(sel, base_scenarios, [budget], gamma=gamma)[str(budget)]
        rh_all = eval_retrieval_suite(sel, hard_scenarios, [budget], gamma=gamma)[str(budget)]
        res_base = rb_all["milp_pckp"]
        res_hard = rh_all["milp_pckp"]
        row: dict[str, Any] = {
            "gamma": gamma,
            "base_recall": res_base["avg_recall"],
            "base_fcc": res_base["fcc"],
            "base_tokens": res_base["avg_tokens"],
            "hard_recall": res_hard["avg_recall"],
            "hard_fcc": res_hard["fcc"],
            "hard_tokens": res_hard["avg_tokens"],
        }
        if "milp_pckp_dense" in rh_all:
            row["dense_base_fcc"] = rb_all["milp_pckp_dense"]["fcc"]
            row["dense_hard_fcc"] = rh_all["milp_pckp_dense"]["fcc"]
        rows.append(row)
    return rows


def run_graph_induction_experiments(ontology_data: dict[str, Any]) -> dict[str, Any]:
    tool_names = [t["name"] for t in ontology_data["tools"]]
    gold_raw = {(u, t["name"]) for t in ontology_data["tools"] for u in t.get("requires", [])}
    gold_tr = transitive_reduction_dag(tool_names, gold_raw)
    gold_tc = transitive_closure_edges(tool_names, gold_raw)
    assert transitive_closure_edges(tool_names, gold_tr) == gold_tc

    seeds = list(range(100, 130))  # 30 independent seeds for stable [Q1; Q3]
    sample_sizes = [100, 250, 500, 1000, 2000]
    noise_levels = [0.0, 0.15, 0.30]

    grid_results: dict[str, Any] = {}
    for noise in noise_levels:
        nkey = f"noise_{noise:.2f}"
        grid_results[nkey] = {}
        for M in sample_sizes:
            tr_p, tr_r, tr_f1 = [], [], []
            dag_p, dag_r, dag_f1, dag_n_edges, dag_tc_f1 = [], [], [], [], []
            tc_f1, r_bh_list = [], []
            for sd in seeds:
                traces = simulate_trajectories(ontology_data, M, noise_prob=noise, freq_mode="uniform", seed=sd)
                ind = induce_dependency_graph(tool_names, traces, mode="bh_full_and_thr")
                m_tr = edge_prf(ind["tr_edges"], gold_tr)
                m_dag = edge_prf(ind["dag_edges"], gold_tr)
                ind_tc = transitive_closure_edges(tool_names, ind["tr_edges"])
                dag_tc = transitive_closure_edges(tool_names, ind["dag_edges"])
                m_tc = edge_prf(ind_tc, gold_tc)
                m_dag_tc = edge_prf(dag_tc, gold_tc)

                tr_p.append(m_tr["precision"])
                tr_r.append(m_tr["recall"])
                tr_f1.append(m_tr["f1"])
                dag_p.append(m_dag["precision"])
                dag_r.append(m_dag["recall"])
                dag_f1.append(m_dag["f1"])
                dag_n_edges.append(len(ind["dag_edges"]))
                dag_tc_f1.append(m_dag_tc["f1"])
                tc_f1.append(m_tc["f1"])
                r_bh_list.append(ind["n_bh_rejected"])

            grid_results[nkey][str(M)] = {
                "tr_precision_med": round(float(np.median(tr_p)), 4),
                "tr_recall_med": round(float(np.median(tr_r)), 4),
                "tr_f1_med": round(float(np.median(tr_f1)), 4),
                "tr_f1_iqr": [round(float(np.percentile(tr_f1, 25)), 4), round(float(np.percentile(tr_f1, 75)), 4)],
                "raw_precision_med": round(float(np.median(dag_p)), 4),
                "raw_recall_med": round(float(np.median(dag_r)), 4),
                "raw_f1_med": round(float(np.median(dag_f1)), 4),
                "raw_f1_iqr": [round(float(np.percentile(dag_f1, 25)), 4), round(float(np.percentile(dag_f1, 75)), 4)],
                "dag_edges_med": round(float(np.median(dag_n_edges)), 1),
                "dag_closure_f1_med": round(float(np.median(dag_tc_f1)), 4),
                "closure_f1_med": round(float(np.median(tc_f1)), 4),
                "r_bh_med": round(float(np.median(r_bh_list)), 1),
            }

    # Long-tail Zipf stress test at noise = 0.15 across all sample sizes
    zipf_results: dict[str, Any] = {}
    for M in sample_sizes:
        tr_p, tr_r, tr_f1, tc_f1, r_bh_list = [], [], [], [], []
        for sd in seeds:
            traces = simulate_trajectories(ontology_data, M, noise_prob=0.15, freq_mode="zipf", seed=sd)
            ind = induce_dependency_graph(tool_names, traces, mode="bh_full_and_thr")
            m_tr = edge_prf(ind["tr_edges"], gold_tr)
            ind_tc = transitive_closure_edges(tool_names, ind["tr_edges"])
            m_tc = edge_prf(ind_tc, gold_tc)
            tr_p.append(m_tr["precision"])
            tr_r.append(m_tr["recall"])
            tr_f1.append(m_tr["f1"])
            tc_f1.append(m_tc["f1"])
            r_bh_list.append(ind["n_bh_rejected"])
        zipf_results[str(M)] = {
            "tr_precision_med": round(float(np.median(tr_p)), 4),
            "tr_recall_med": round(float(np.median(tr_r)), 4),
            "tr_f1_med": round(float(np.median(tr_f1)), 4),
            "tr_f1_iqr": [round(float(np.percentile(tr_f1, 25)), 4), round(float(np.percentile(tr_f1, 75)), 4)],
            "closure_f1_med": round(float(np.median(tc_f1)), 4),
            "r_bh_med": round(float(np.median(r_bh_list)), 1),
        }

    # Full component ablation including ALL 5 Zipf sample sizes + Closure F1 (no dashes in Table IV!)
    ablation_configs = [
        ("uniform", 100, 0.15),
        ("uniform", 250, 0.15),
        ("uniform", 500, 0.15),
        ("uniform", 1000, 0.15),
        ("zipf", 100, 0.15),
        ("zipf", 250, 0.15),
        ("zipf", 500, 0.15),
        ("zipf", 1000, 0.15),
        ("zipf", 2000, 0.15),
    ]
    ablation_modes = ("thr_only", "stat_only", "bh_full_and_thr")
    ablation_res: dict[str, Any] = {}
    for freq_mode, M, noise in ablation_configs:
        ckey = f"{freq_mode}_M{M}_n{int(noise*100)}"
        ablation_res[ckey] = {}
        for imode in ablation_modes:
            ps, rs, f1s, tcs = [], [], [], []
            for sd in seeds:
                traces = simulate_trajectories(ontology_data, M, noise_prob=noise, freq_mode=freq_mode, seed=sd)
                ind = induce_dependency_graph(tool_names, traces, mode=imode)
                m_tr = edge_prf(ind["tr_edges"], gold_tr)
                m_tc = edge_prf(transitive_closure_edges(tool_names, ind["tr_edges"]), gold_tc)
                ps.append(m_tr["precision"])
                rs.append(m_tr["recall"])
                f1s.append(m_tr["f1"])
                tcs.append(m_tc["f1"])
            ablation_res[ckey][imode] = {
                "tr_precision_med": round(float(np.median(ps)), 4),
                "tr_recall_med": round(float(np.median(rs)), 4),
                "tr_f1_med": round(float(np.median(f1s)), 4),
                "tr_f1_iqr": [round(float(np.percentile(f1s, 25)), 4), round(float(np.percentile(f1s, 75)), 4)],
                "closure_f1_med": round(float(np.median(tcs)), 4),
            }

    return {
        "gold_raw_edges": len(gold_raw),
        "gold_tr_edges": len(gold_tr),
        "gold_redundant_edges": sorted(list(gold_raw - gold_tr)),
        "gold_tc_pairs": len(gold_tc),
        "n_seeds": len(seeds),
        "seeds": [seeds[0], seeds[-1]],
        "uniform_grid": grid_results,
        "zipf_stress_noise_015": zipf_results,
        "component_ablation": ablation_res,
    }


def eval_blp_on_induced_graphs(
    ontology_data: dict[str, Any],
    base_scenarios: list[dict[str, Any]],
    hard_scenarios: list[dict[str, Any]],
    budget: int = 1200,
) -> list[dict[str, Any]]:
    """End-to-end coupling: run exact BLP selector on INDUCED DAGs G_hat across 30 seeds."""
    tool_names = [t["name"] for t in ontology_data["tools"]]
    gold_tr = transitive_reduction_dag(
        tool_names, {(u, t["name"]) for t in ontology_data["tools"] for u in t.get("requires", [])}
    )
    configs = [
        ("uniform", 500, 0.15, "bh_full_and_thr"),
        ("uniform", 1000, 0.15, "bh_full_and_thr"),
        ("zipf", 1000, 0.15, "bh_full_and_thr"),
        ("zipf", 1000, 0.15, "thr_only"),
    ]
    rows = []
    for freq_mode, M, noise, imode in configs:
        base_fccs, hard_fccs, f1s = [], [], []
        for sd in range(100, 130):
            traces = simulate_trajectories(ontology_data, M, noise_prob=noise, freq_mode=freq_mode, seed=sd)
            ind = induce_dependency_graph(tool_names, traces, mode=imode)
            f1s.append(edge_prf(ind["tr_edges"], gold_tr)["f1"])
            induced_onto = json.loads(json.dumps(ontology_data))
            req_map: dict[str, list[str]] = {n: [] for n in tool_names}
            for u, v in sorted(ind["tr_edges"]):
                req_map[v].append(u)
            for t in induced_onto["tools"]:
                t["requires"] = req_map[t["name"]]
            sel_hat = OntoMCPv2Selector(induced_onto, lsa_dim=24)
            rb = eval_retrieval_suite(sel_hat, base_scenarios, [budget], gamma=2.0)[str(budget)]["milp_pckp"]
            rh = eval_retrieval_suite(sel_hat, hard_scenarios, [budget], gamma=2.0)[str(budget)]["milp_pckp"]
            base_fccs.append(rb["fcc"])
            hard_fccs.append(rh["fcc"])
        rows.append({
            "freq_mode": freq_mode,
            "M": M,
            "noise": noise,
            "induction_mode": imode,
            "n_seeds": 30,
            "edge_f1_med": round(float(np.median(f1s)), 4),
            "base30_fcc_med": round(float(np.median(base_fccs)), 4),
            "base30_fcc_iqr": [round(float(np.percentile(base_fccs, 25)), 4), round(float(np.percentile(base_fccs, 75)), 4)],
            "hard20_fcc_med": round(float(np.median(hard_fccs)), 4),
            "hard20_fcc_iqr": [round(float(np.percentile(hard_fccs, 25)), 4), round(float(np.percentile(hard_fccs, 75)), 4)],
        })
    return rows


def run_scalability_benchmark(base_sel: OntoMCPv2Selector) -> list[dict[str, Any]]:
    """Measure single-threaded HiGHS BLP vs greedy closure-pack solve time on 48..500 tools.
    For synthetic sizes (150, 300, 500), averages over 5 independent random DAG topologies
    (5 x 30 = 150 queries per cell) to eliminate single-graph pseudoreplication."""
    configs = [
        (48, False, "48", 1),
        (150, False, "150", 5),
        (150, True, "150 (плотн.)", 5),
        (300, False, "300", 5),
        (300, True, "300 (плотн.)", 5),
        (500, False, "500", 5),
        (500, True, "500 (плотн.)", 5),
    ]
    rows = []
    for n, is_dense, label, n_graphs in configs:
        milp_lats, greedy_lats, rank_lats, gaps, rank_gaps = [], [], [], [], []
        edge_counts, budgets = [], []

        for g_idx in range(n_graphs):
            if n == 48 and not is_dense:
                sel = base_sel
            else:
                seed_g = (1500 + n + g_idx * 17) if is_dense else (1000 + n + g_idx * 17)
                cat = generate_scaled_catalog(n, seed=seed_g, dense=is_dense)
                sel = OntoMCPv2Selector(cat, lsa_dim=24)

            rng = np.random.default_rng((2500 + n + g_idx * 31) if is_dense else (2000 + n + g_idx * 31))
            budget = max(1800, int(0.18 * sel.token_costs.sum()))
            edge_counts.append(len(sel.edges))
            budgets.append(budget)

            queries_u, queries_s = [], []
            for _ in range(30):
                s = rng.beta(0.6, 5.0, size=sel.n_tools)
                hot = rng.choice(sel.n_tools, size=3, replace=False)
                s[hot] = rng.uniform(0.55, 0.92, size=3)
                u = sel.compute_utilities(s, gamma=2.0)
                queries_s.append(s)
                queries_u.append(u)

            if g_idx == 0:
                sel.select_blp_pckp(queries_u[0], budget=budget)
                sel.select_greedy_closure_pack(queries_s[0], budget=budget, utilities=queries_u[0], mode="density")
                sel.select_greedy_closure_pack(queries_s[0], budget=budget, utilities=queries_u[0], mode="score_order")

            for s, u in zip(queries_s, queries_u):
                om = sel.select_blp_pckp(u, budget=budget)
                assert om.status == 0 and om.feasible, f"HiGHS failed on n={n} dense={is_dense}: status={om.status}"
                og = sel.select_greedy_closure_pack(s, budget=budget, utilities=u, mode="density")
                orank = sel.select_greedy_closure_pack(s, budget=budget, utilities=u, mode="score_order")
                milp_lats.append(om.latency_ms)
                greedy_lats.append(og.latency_ms)
                rank_lats.append(orank.latency_ms)
                if om.objective > 1e-12:
                    gaps.append(max(0.0, (om.objective - og.objective) / om.objective * 100.0))
                    rank_gaps.append(max(0.0, (om.objective - orank.objective) / om.objective * 100.0))

        rows.append({
            "label": label,
            "n_tools": n,
            "dense": is_dense,
            "n_graphs": n_graphs,
            "n_queries_total": len(milp_lats),
            "n_edges": int(round(float(np.mean(edge_counts)))),
            "budget_tokens": int(round(float(np.mean(budgets)))),
            "milp_median_ms": round(float(np.median(milp_lats)), 2),
            "milp_p95_ms": round(float(np.percentile(milp_lats, 95)), 2),
            "milp_max_ms": round(float(np.max(milp_lats)), 2),
            "greedy_median_ms": round(float(np.median(greedy_lats)), 2),
            "greedy_p95_ms": round(float(np.percentile(greedy_lats, 95)), 2),
            "greedy_opt_gap_mean_pct": round(float(np.mean(gaps)), 2),
            "rank_median_ms": round(float(np.median(rank_lats)), 2),
            "rank_opt_gap_mean_pct": round(float(np.mean(rank_gaps)), 2),
        })
    return rows


def generate_figures(metrics: dict[str, Any], out_dir: Path, article_fig_dir: Path | None = None) -> None:
    """Generate 3 publication-grade vector PDF + 300-DPI PNG figures (B&W-safe, Liberation Serif, zero ё)."""
    plt.rcParams.update({
        "font.family": "Liberation Serif",
        "mathtext.fontset": "cm",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 9.3,
        "axes.titlesize": 9.6,
        "axes.labelsize": 9.0,
        "legend.fontsize": 7.6,
        "xtick.labelsize": 8.4,
        "ytick.labelsize": 8.4,
        "figure.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    def _save_both(fig: plt.Figure, stem: str) -> None:
        fig.savefig(out_dir / f"{stem}.png", bbox_inches="tight", dpi=300)
        fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
        if article_fig_dir is not None:
            article_fig_dir.mkdir(parents=True, exist_ok=True)
            fig.savefig(article_fig_dir / f"{stem}.png", bbox_inches="tight", dpi=300)
            fig.savefig(article_fig_dir / f"{stem}.pdf", bbox_inches="tight")

    budgets = metrics["budgets"]
    b_keys = [str(b) for b in budgets]
    has_dense = bool(metrics.get("has_dense_embeddings", False))

    # ------------------------------------------------------------------
    # Figure 1 (fig1_pareto_retrieval): Budget sensitivity FCC vs nominal tokens (ZERO artificial shift!)
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.2, 3.45), sharey=True)

    series_spec = [
        ("milp_pckp", "Точный БЛП (TF-IDF)", "#1b7837", "o-", 2.0, 5.0, 7, "#1b7837"),
        ("greedy_closure_score", "Замыкание (ранг, TF-IDF)", "#c51b7d", "P-.", 1.5, 5.0, 6, "#c51b7d"),
        ("greedy_closure_density", "Замыкание (уд. вес, TF-IDF)", "#2166ac", "s--", 1.5, 5.6, 8, "white"),
        ("greedy_bfs_strict", "Жадный BFS (TF-IDF)", "#6a3d9a", "^:", 1.5, 4.8, 4, "#6a3d9a"),
        ("flat_tfidf", "Плоский TF-IDF", "#e66101", "D--", 1.3, 4.2, 3, "#e66101"),
        ("flat_lsa", "Плоский LSA (24D)", "#636363", "v:", 1.3, 4.2, 2, "#636363"),
    ]
    if has_dense:
        series_spec.insert(1, ("greedy_closure_score_dense", "Замыкание (ранг, Dense)", "#01665e", "*--", 1.8, 6.8, 9, "#01665e"))
        series_spec.insert(2, ("milp_pckp_dense", "Точный БЛП (Dense)", "#4393c3", "o:", 1.5, 4.8, 5, "white"))
        series_spec.append(("flat_dense", "Плоский Dense (1536D)", "#8c510a", "x-.", 1.3, 4.8, 3, "#8c510a"))

    for ax, suite_key, title in [
        (ax1, "retrieval_base_30", r"Базовые запросы ($n = 30$)"),
        (ax2, "retrieval_hard_20", r"Перефразированные запросы ($n = 20$)"),
    ]:
        suite = metrics[suite_key]
        xs_m = [suite[bk]["milp_pckp"]["avg_tokens"] for bk in b_keys]
        lo_m = [suite[bk]["milp_pckp"]["fcc_ci95"][0] * 100.0 for bk in b_keys]
        hi_m = [suite[bk]["milp_pckp"]["fcc_ci95"][1] * 100.0 for bk in b_keys]
        ax.fill_between(xs_m, lo_m, hi_m, color="#1b7837", alpha=0.18, zorder=1)
        ax.plot(xs_m, lo_m, "--", color="#1b7837", lw=0.55, alpha=0.55, zorder=1)
        ax.plot(xs_m, hi_m, "--", color="#1b7837", lw=0.55, alpha=0.55, zorder=1)

        for mkey, label, col, fmt, lw, ms, zo, mfc in series_spec:
            if mkey not in suite[b_keys[0]]:
                continue
            xs = [suite[bk][mkey]["avg_tokens"] for bk in b_keys]
            ys = [suite[bk][mkey]["fcc"] * 100.0 for bk in b_keys]
            ax.plot(
                xs, ys, fmt, color=col, linewidth=lw, markersize=ms,
                markerfacecolor=mfc, markeredgewidth=1.1, label=label, zorder=zo,
            )
        ax.set_xlabel("Средний объем контекста, усл. токены")
        ax.set_title(title, pad=5)
        ax.set_ylim(-5, 107)
        ax.set_xlim(450, 2320)
        ax.set_xticks([600, 900, 1200, 1500, 1800, 2200])
        ax.grid(True, linestyle=":", alpha=0.55)

    ax1.set_ylabel("Покрытие полных цепочек (FCC), %")
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.01),
        ncol=3, fontsize=7.6, frameon=True, framealpha=0.95,
    )
    plt.tight_layout(rect=(0, 0, 1, 0.85))
    _save_both(fig, "fig1_pareto_retrieval")
    plt.close()

    # ------------------------------------------------------------------
    # Figure 2 (fig2_graph_induction): Induction (30 seeds, full 5-pt Zipf thr_only) & Scalability
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.2, 3.70))

    ind = metrics["graph_induction"]
    ms_list = [100, 250, 500, 1000, 2000]
    ugrid = ind["uniform_grid"]
    zgrid = ind["zipf_stress_noise_015"]
    abl = ind.get("component_ablation", {})
    n_seeds = ind.get("n_seeds", 30)

    iqr15_lo = [ugrid["noise_0.15"][str(m)]["tr_f1_iqr"][0] * 100 for m in ms_list]
    iqr15_hi = [ugrid["noise_0.15"][str(m)]["tr_f1_iqr"][1] * 100 for m in ms_list]
    ax1.fill_between(ms_list, iqr15_lo, iqr15_hi, color="#2166ac", alpha=0.20)

    iqrz_lo = [zgrid[str(m)]["tr_f1_iqr"][0] * 100 for m in ms_list]
    iqrz_hi = [zgrid[str(m)]["tr_f1_iqr"][1] * 100 for m in ms_list]
    ax1.fill_between(ms_list, iqrz_lo, iqrz_hi, color="#b2182b", alpha=0.18)

    # Distinct B&W-safe line styles across all 6 curves
    ax1.plot(ms_list, [ugrid["noise_0.00"][str(m)]["tr_f1_med"] * 100 for m in ms_list],
             "o-", color="#1b7837", lw=1.8, ms=4.6, label="BH + пороги, шум 0%")
    ax1.plot(ms_list, [ugrid["noise_0.15"][str(m)]["tr_f1_med"] * 100 for m in ms_list],
             "s--", color="#2166ac", lw=1.8, ms=4.8, markerfacecolor="white", label=r"BH + пороги, шум 15%")
    ax1.plot(ms_list, [ugrid["noise_0.30"][str(m)]["tr_f1_med"] * 100 for m in ms_list],
             "^-.", color="#e66101", lw=1.6, ms=4.6, label="BH + пороги, шум 30%")
    ax1.plot(ms_list, [ugrid["noise_0.15"][str(m)]["raw_f1_med"] * 100 for m in ms_list],
             "v:", color="#636363", lw=1.4, ms=4.3, label="До TR, шум 15%")
    ax1.plot(ms_list, [zgrid[str(m)]["tr_f1_med"] * 100 for m in ms_list],
             "D-", color="#b2182b", lw=1.7, ms=4.5, label="Ципф (BH+пороги, 15%)")

    if all(f"zipf_M{m}_n15" in abl for m in ms_list):
        z_thr_vals = [abl[f"zipf_M{m}_n15"]["thr_only"]["tr_f1_med"] * 100 for m in ms_list]
        ax1.plot(ms_list, z_thr_vals, "P-.", color="#762a83", lw=1.6, ms=5.2, markerfacecolor="white",
                 label="Ципф (пороги, шум 15%)")

    ax1.set_xscale("log")
    ax1.set_xticks(ms_list)
    ax1.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax1.set_xlabel(r"Число траекторий $M$ (лог. шкала)")
    ax1.set_ylabel(r"Медианная $\mathrm{Edge\text{-}F1}$ по $\mathrm{TR}(G^*)$, %")
    ax1.set_title(f"Индукция графа ({n_seeds} запусков)", pad=58)
    ax1.set_ylim(-4, 107)
    ax1.grid(True, linestyle=":", alpha=0.55)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.48, 1.37), ncol=2, fontsize=7.5, frameon=True, framealpha=0.95)

    # Right: Scalability latency (ms) vs catalog size |T| (incl. По рангу (плотн.))
    scal_sparse = [r for r in metrics["scalability"] if not r.get("dense", False)]
    scal_dense = [r for r in metrics["scalability"] if r.get("dense", False)]
    ns_sp = [r["n_tools"] for r in scal_sparse]
    ns_dn = [r["n_tools"] for r in scal_dense]
    ax2.plot(ns_sp, [r["milp_median_ms"] for r in scal_sparse], "o-", color="#1b7837", lw=1.9, ms=4.8, label="БЛП (разреж.), мед.")
    ax2.plot(ns_dn, [r["milp_median_ms"] for r in scal_dense], "D-", color="#b2182b", lw=1.8, ms=4.6, label="БЛП (плотн.), мед.")
    ax2.plot(ns_dn, [r["milp_p95_ms"] for r in scal_dense], "D--", color="#de77ae", lw=1.4, ms=4.0, markerfacecolor="white", label="БЛП (плотн.), P95")
    ax2.plot(ns_sp, [r["greedy_median_ms"] for r in scal_sparse], "s-.", color="#2166ac", lw=1.6, ms=4.5, label="Уд. вес (разреж.), мед.")
    ax2.plot(ns_dn, [r["greedy_median_ms"] for r in scal_dense], "s:", color="#4393c3", lw=1.5, ms=4.3, markerfacecolor="white", label="Уд. вес (плотн.), мед.")
    ax2.plot(ns_sp, [r["rank_median_ms"] for r in scal_sparse], "^-", color="#762a83", lw=1.6, ms=4.5, label="По рангу (разреж.), мед.")
    ax2.plot(ns_dn, [r["rank_median_ms"] for r in scal_dense], "^:", color="#9970ab", lw=1.4, ms=4.3, markerfacecolor="white", label="По рангу (плотн.), мед.")
    ax2.set_yscale("log")
    max_y_scal = max(r["milp_p95_ms"] for r in metrics["scalability"])
    ax2.set_ylim(0.06, max(2600, max_y_scal * 2.2))
    ax2.set_xlim(25, 525)
    ax2.set_xticks([48, 150, 300, 500])
    ax2.set_xlabel(r"Размер каталога инструментов $|T|$")
    ax2.set_ylabel("Время отбора на CPU, мс (лог. шкала)")
    ax2.set_title("Масштабируемость (1 поток CPU)", pad=58)
    ax2.grid(True, which="both", linestyle=":", alpha=0.55)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.50, 1.37), ncol=2, fontsize=7.4, frameon=True, framealpha=0.95)

    plt.tight_layout()
    _save_both(fig, "fig2_graph_induction")
    plt.close()

    # ------------------------------------------------------------------
    # Figure 3 (fig3_validation_and_llm): Complete 6-arm 3x2 factorial LLM benchmark (n=30)
    # ------------------------------------------------------------------
    llm_v2 = metrics.get("llm_v2")
    if llm_v2 and "summary" in llm_v2 and len(llm_v2["summary"]) >= 5:
        import matplotlib.patheffects as pe
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.3, 3.68), gridspec_kw={"width_ratios": [1.18, 1.06]})
        lsum = llm_v2["summary"]
        arm_defs = [
            ("full_catalog", "Полный\nбез вал.", "#bdbdbd", ""),
            ("full_catalog_guard", "Полный +\nвал.", "#d9822b", "..."),
            ("flat_tfidf", "Плоский\nбез вал.", "#f4a582", "///"),
            ("flat_tfidf_guard", "Плоский +\nвал.", "#b2abd2", "xxx"),
            ("blp_no_guard", "БЛП\nбез вал.", "#92c5de", "\\\\\\"),
            ("ontomcp_blp", "OntoMCP\n(БЛП+вал.)", "#2d7a47", ""),
        ]
        arm_defs = [ad for ad in arm_defs if ad[0] in lsum]
        arms = [ad[0] for ad in arm_defs]
        short_labels = [ad[1] for ad in arm_defs]
        n_arms = len(arms)
        n_ep = 30
        x = np.arange(n_arms)
        w = 0.36

        goal_k = [int(lsum[a]["goal_reached_count"]) for a in arms]
        safe_k = [int(lsum[a]["safe_success_count"]) for a in arms]
        goal_pct = [k / n_ep * 100.0 for k in goal_k]
        stsr_pct = [k / n_ep * 100.0 for k in safe_k]

        g_lo = [goal_pct[i] - wilson_ci(goal_k[i], n_ep)[0] * 100.0 for i in range(n_arms)]
        g_hi = [wilson_ci(goal_k[i], n_ep)[1] * 100.0 - goal_pct[i] for i in range(n_arms)]
        s_lo = [stsr_pct[i] - wilson_ci(safe_k[i], n_ep)[0] * 100.0 for i in range(n_arms)]
        s_hi = [wilson_ci(safe_k[i], n_ep)[1] * 100.0 - stsr_pct[i] for i in range(n_arms)]

        # Light hatch & white-halo black error whiskers for crisp B&W laser readability
        ax1.bar(
            x - w / 2, goal_pct, width=w, color="#eef5fc", edgecolor="#74a9cf", hatch="///", linewidth=0.75,
            label="Достижение целевого шага (без учета нарушений)",
        )
        eb1 = ax1.errorbar(
            x - w / 2, goal_pct, yerr=[g_lo, g_hi], fmt="none", ecolor="#111111",
            elinewidth=1.05, capsize=2.3, capthick=0.9, zorder=5,
        )
        for line in eb1[2]:
            line.set_path_effects([pe.Stroke(linewidth=2.3, foreground="white"), pe.Normal()])

        ax1.bar(
            x + w / 2, stsr_pct, width=w, color="#82c987", edgecolor="#14532d", linewidth=0.75,
            label="Безопасное выполнение (STSR)",
        )
        eb2 = ax1.errorbar(
            x + w / 2, stsr_pct, yerr=[s_lo, s_hi], fmt="none", ecolor="#111111",
            elinewidth=1.05, capsize=2.3, capthick=0.9, zorder=5,
        )
        for line in eb2[2]:
            line.set_path_effects([pe.Stroke(linewidth=2.3, foreground="white"), pe.Normal()])

        for i in range(n_arms):
            g_lbl = f"{goal_pct[i]:.1f}".replace(".", ",")
            s_lbl = f"{stsr_pct[i]:.1f}".replace(".", ",")
            ax1.text(x[i] - w / 2 - 0.03, min(105, goal_pct[i] + g_hi[i] + 2.0), g_lbl,
                     ha="center", va="bottom", fontsize=6.5, color="#1f4e79")
            ax1.text(x[i] + w / 2 + 0.05, min(105, stsr_pct[i] + s_hi[i] + 2.0), s_lbl,
                     ha="center", va="bottom", fontsize=6.6, fontweight="bold", color="#14532d")

        ax1.set_xticks(x)
        ax1.set_xticklabels(short_labels, fontsize=7.2)
        ax1.set_ylabel(r"Доля сценариев ($n = 30$), %")
        ax1.set_title("Качество и безопасность (95%-й ДИ Уилсона)", pad=34)
        ax1.set_ylim(0, 114)
        ax1.set_yticks([0, 20, 40, 60, 80, 100])
        ax1.grid(True, axis="y", linestyle=":", alpha=0.55)
        ax1.legend(loc="upper center", bbox_to_anchor=(0.5, 1.19), ncol=1, fontsize=7.3, frameon=True, framealpha=0.95)

        # Right panel: Real API tokens per episode with honest unblocked/blocked breakdown
        toks = [lsum[a]["avg_total_tokens"] / 1000.0 for a in arms]
        unb = [int(lsum[a]["total_unblocked_violations"]) for a in arms]
        blk = [int(lsum[a]["total_blocked_by_guard"]) for a in arms]
        lp = [int(lsum[a].get("total_blocked_by_loop_guard", 0)) for a in arms]
        colors = [ad[2] for ad in arm_defs]
        hatches = [ad[3] for ad in arm_defs]
        y_pos = np.arange(n_arms)[::-1]
        max_tok = max(toks) if toks else 25.0

        for yi, tk, col, ht, uv, bv, lv in zip(y_pos, toks, colors, hatches, unb, blk, lp):
            ax2.barh(yi, tk, height=0.58, color=col, edgecolor="#222222", hatch=ht, linewidth=0.6)
            tk_s = f"{tk:.1f}".replace(".", ",")
            if uv > 0:
                tag = f"{tk_s} ({uv} проп.)"
            else:
                lp_s = f", {lv} LG" if lv > 0 else ""
                tag = f"{tk_s} (0 проп. / {bv} забл.{lp_s})"
            ax2.text(tk + max_tok * 0.02, yi, tag, ha="left", va="center", fontsize=6.8,
                     fontweight=("bold" if col == "#2d7a47" else "normal"), color="#111111")

        ax2.set_yticks(y_pos)
        ax2.set_yticklabels([lbl.replace("\n", " ") for lbl in short_labels], fontsize=7.4)
        ax2.set_xlim(0, max_tok * 2.02)
        ax2.set_xlabel("Средний расход API, тыс. токенов")
        ax2.set_title("Расход реальных токенов (gpt-4o-mini)", pad=34)
        ax2.grid(True, axis="x", linestyle=":", alpha=0.55)

        if "full_catalog_guard" in lsum and "ontomcp_blp" in lsum:
            t_fg = lsum["full_catalog_guard"]["avg_total_tokens"]
            t_on = lsum["ontomcp_blp"]["avg_total_tokens"]
            pct = (t_on - t_fg) / max(1e-9, t_fg) * 100.0
            sign_s = "\u2212" if pct < 0 else "+"
            pct_s = f"{sign_s}{abs(pct):.1f}%".replace(".", ",")
            b_fg = lsum["full_catalog_guard"].get("avg_billed_equiv_tokens_50pct", 0.0)
            b_on = lsum["ontomcp_blp"].get("avg_billed_equiv_tokens_50pct", 0.0)
            if b_fg > 0 and b_on > 0:
                bpct = (b_on - b_fg) / b_fg * 100.0
                bsign = "\u2212" if bpct < 0 else "+"
                bpct_s = f"{bsign}{abs(bpct):.1f}%".replace(".", ",")
                ann_txt = f"{pct_s} токенов ({bpct_s} с кэшем)\nотн. «Полный + вал.»"
            else:
                ann_txt = f"{pct_s} токенов\nотн. «Полный + вал.»"
            ax2.annotate(
                ann_txt,
                xy=(toks[-1] * 0.90, 0.28), xytext=(max_tok * 0.88, 1.05),
                va="center", fontsize=6.7, fontweight="bold", color="#14532d",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#eef7f0", edgecolor="#2d7a47", lw=0.7),
                arrowprops=dict(arrowstyle="->", color="#2d7a47", lw=1.0, connectionstyle="arc3,rad=-0.12"),
            )

        plt.tight_layout()
        _save_both(fig, "fig3_validation_and_llm")
        plt.close()


def main() -> None:
    t_start = time.perf_counter()
    ontology_data = json.loads(ONTO_PATH.read_text(encoding="utf-8"))
    bench_data = json.loads(BENCH_PATH.read_text(encoding="utf-8"))
    llm_data = json.loads(LLM_PATH.read_text(encoding="utf-8"))

    sel = OntoMCPv2Selector(ontology_data, lsa_dim=24)
    dense_path = RESULTS_DIR / "dense_embeddings.npz"
    if sel.load_dense_embeddings(dense_path):
        print(f"Loaded cached dense embeddings from {dense_path}")
    cal_path = RESULTS_DIR / "calibrated_tokens.json"
    cal_tokens = json.loads(cal_path.read_text(encoding="utf-8")) if cal_path.exists() else None
    llm_v2_path = RESULTS_DIR / "llm_v2_metrics.json"
    llm_v2_data = json.loads(llm_v2_path.read_text(encoding="utf-8")) if llm_v2_path.exists() else None

    base_scenarios = bench_data["retrieval_scenarios"]
    hard_scenarios = resolve_hard_scenarios(sel.req_graph)
    val_cases = bench_data["validation_cases"]

    for sc in hard_scenarios:
        rset = set(sc["required_tools"])
        for t in rset:
            for pre in sel.req_graph[t]:
                assert pre in rset, f"Hard scenario {sc['id']} not closed: {t} -> {pre}"

    budgets = [600, 900, 1200, 1500, 1800, 2200]

    print("1/6 Running retrieval & BLP budget sensitivity experiments (30 base + 20 hard)...")
    ret_base = eval_retrieval_suite(sel, base_scenarios, budgets, gamma=2.0)
    ret_hard = eval_retrieval_suite(sel, hard_scenarios, budgets, gamma=2.0)
    ablation = run_ablation_gamma(sel, base_scenarios, hard_scenarios, budget=1200)

    # Complete 16-comparison Holm-Bonferroni family at primary budget B=1200 (all 8 comparators x 2 suites)
    all_bases = [
        "flat_tfidf", "flat_lsa", "greedy_bfs_strict", "greedy_closure_score", "greedy_closure_density"
    ]
    if sel.has_dense_embeddings():
        all_bases.extend(["flat_dense", "greedy_closure_score_dense", "milp_pckp_dense"])
    b1200_raw_p_full: dict[str, float] = {}
    for suite_tag, suite_res in (("base30", ret_base["1200"]), ("hard20", ret_hard["1200"])):
        for mkey in all_bases:
            b1200_raw_p_full[f"{suite_tag}_{mkey}"] = float(suite_res[mkey]["mcnemar_fcc_pvalue"])
    # Also include direct Dense closure vs flat_dense and vs milp_pckp_dense (total 20 comparisons in full family)
    if sel.has_dense_embeddings():
        for suite_tag, suite_res in (("base30", ret_base["1200"]), ("hard20", ret_hard["1200"])):
            dp = suite_res["_dense_paired"]
            b1200_raw_p_full[f"{suite_tag}_dense_closure_vs_flat_dense"] = float(
                dp["greedy_closure_score_dense_vs_flat_dense"]["mcnemar_p"]
            )
            b1200_raw_p_full[f"{suite_tag}_dense_closure_vs_blp_dense"] = float(
                dp["greedy_closure_score_dense_vs_milp_pckp_dense"]["mcnemar_p"]
            )
    mcnemar_holm_b1200 = holm_bonferroni(b1200_raw_p_full)

    # Compute exact dense background root similarity distribution on Hard-20 for factual prose
    dense_bg_stats: dict[str, Any] = {}
    if sel.has_dense_embeddings():
        roots = [i for i, n in enumerate(sel.tool_names) if not sel.req_graph[n]]
        bg_vals = []
        for sc in hard_scenarios:
            sd = sel.score_dense(sc["query"])
            req = set(sc["required_tools"])
            for i in roots:
                if sel.tool_names[i] not in req:
                    bg_vals.append(float(sd[i]))
        dense_bg_stats = {
            "n_pairs": len(bg_vals),
            "q25": round(float(np.percentile(bg_vals, 25)), 3),
            "median": round(float(np.median(bg_vals)), 3),
            "q75": round(float(np.percentile(bg_vals, 75)), 3),
            "max": round(float(np.max(bg_vals)), 3),
        }

    print("2/6 Running statistical graph induction experiments (30 seeds + full 3-way ablation)...")
    ind_res = run_graph_induction_experiments(ontology_data)

    print("3/6 Running coupled Induction -> BLP selection check (30 seeds)...")
    blp_induced = eval_blp_on_induced_graphs(ontology_data, base_scenarios, hard_scenarios, budget=1200)

    print("4/6 Running fair 3-way validation & LoopGuard replay...")
    validator = OntologicalValidatorV2(ontology_data)
    for sub in ("Pump", "Compressor", "Turbine"):
        assert "id_pattern" not in validator.entities[sub]
        assert validator.resolve_entity_pattern(sub) == r"^AST-\d{4}$"
    cd_check = validator.validate_call(
        "apply_loto_lockout",
        {"asset_id": "AST-1042", "permit_id": "PTW-70001"},
        mode="ontological_rdfs_precond",
        asset_states={"AST-1001": {"permit_approved"}, "AST-1042": set(), "__global__": set()},
    )
    assert not cd_check.valid and cd_check.error_code == -32001

    val_3way = {
        "n_unique_class_patterns": validator.n_unique_class_patterns,
        "n_schema_pattern_duplications": validator.n_schema_pattern_duplications,
        "minimal_json_schema": validator.evaluate_cases(val_cases, "minimal_json_schema"),
        "json_schema_pattern": validator.evaluate_cases(val_cases, "json_schema_pattern"),
        "ontological_rdfs_precond": validator.evaluate_cases(val_cases, "ontological_rdfs_precond"),
    }
    loop_guard_res = replay_loop_guard_on_llm_logs(LLM_PATH, max_consecutive=2)

    print("5/6 Running MILP scalability benchmark (48 / 150 / 300 / 500 tools, 5 random DAGs/cell)...")
    scal_res = run_scalability_benchmark(sel)

    metrics = {
        "environment": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
            "matplotlib": matplotlib.__version__,
            "cpu_model": detect_cpu_model(),
            "platform": platform.platform(),
            "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
            "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
        },
        "catalog": {
            "n_tools": sel.n_tools,
            "n_entities": len(sel.entities),
            "n_direct_edges": len(sel.edges),
            "full_catalog_tokens": int(sel.token_costs.sum()),
            "n_base_scenarios": len(base_scenarios),
            "n_hard_scenarios": len(hard_scenarios),
            "n_validation_cases": len(val_cases),
        },
        "budgets": budgets,
        "has_dense_embeddings": sel.has_dense_embeddings(),
        "dense_bg_root_stats": dense_bg_stats,
        "calibrated_tokens": cal_tokens,
        "retrieval_base_30": ret_base,
        "retrieval_hard_20": ret_hard,
        "mcnemar_holm_B1200_n_tests": len(b1200_raw_p_full),
        "mcnemar_raw_B1200": b1200_raw_p_full,
        "mcnemar_holm_B1200": mcnemar_holm_b1200,
        "milp_ablation_B1200": ablation,
        "graph_induction": ind_res,
        "blp_on_induced_graphs": blp_induced,
        "validation_3way": val_3way,
        "loop_guard_replay": loop_guard_res,
        "scalability": scal_res,
        "llm_v2": llm_v2_data,
        "total_runtime_s": round(time.perf_counter() - t_start, 2),
    }

    out_json = RESULTS_DIR / "article_metrics.json"
    out_json.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    print("6/6 Generating vector PDF + 300-DPI PNG figures...")
    article_fig_dir = ROOT / "Статья_Научное_письмо" / "figures"
    generate_figures(metrics, RESULTS_DIR, article_fig_dir=article_fig_dir)
    print(f"Done in {metrics['total_runtime_s']} s. Saved {out_json}")


if __name__ == "__main__":
    main()
