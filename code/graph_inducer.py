"""Statistical induction of tool dependency DAGs from noisy execution trajectories.

Implements:
  1. Exact DAG transitive reduction (Aho, Garey, Ullman, 1972)
  2. Trajectory simulator with configurable noise and uniform / Zipf goal frequency
  3. Precedence probability + PMI + one-sided Fisher exact test + Benjamini-Hochberg FDR
  4. Minimum-weight cycle breaking + transitive reduction
  5. Multi-seed evaluation of Edge Precision/Recall/F1 and Closure F1
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

import numpy as np
from scipy.stats import binomtest, fisher_exact


def transitive_closure_edges(nodes: list[str], edges: set[tuple[str, str]]) -> set[tuple[str, str]]:
    """Compute all reachable ordered pairs (u, v), u != v, in directed graph (nodes, edges)."""
    adj: dict[str, list[str]] = defaultdict(list)
    for u, v in edges:
        adj[u].append(v)
    tc: set[tuple[str, str]] = set()
    for src in nodes:
        vis: set[str] = set()
        stack = list(adj[src])
        while stack:
            cur = stack.pop()
            if cur in vis or cur == src:
                continue
            vis.add(cur)
            tc.add((src, cur))
            stack.extend(adj[cur])
    return tc


def transitive_reduction_dag(nodes: list[str], edges: set[tuple[str, str]]) -> set[tuple[str, str]]:
    """Exact transitive reduction of a DAG in O(|V|(|V|+|E|)) via precomputed reachability."""
    adj: dict[str, set[str]] = {n: set() for n in nodes}
    for u, v in edges:
        adj[u].add(v)

    # Precompute reachable set reach[w] for every vertex w in O(|V|(|V|+|E|))
    reach: dict[str, set[str]] = {}
    for src in nodes:
        vis: set[str] = set()
        stack = list(adj[src])
        while stack:
            cur = stack.pop()
            if cur in vis:
                continue
            vis.add(cur)
            stack.extend(adj[cur])
        reach[src] = vis

    # Edge (u, v) is redundant iff some other neighbor w in adj[u] \ {v} reaches v
    reduced: set[tuple[str, str]] = set()
    for u, v in edges:
        if not any(v in reach[w] for w in adj[u] if w != v):
            reduced.add((u, v))
    return reduced


def break_cycles_min_weight(
    nodes: list[str],
    weighted_edges: dict[tuple[str, str], float],
) -> set[tuple[str, str]]:
    """Iteratively remove the lowest-weight edge from any directed cycle to guarantee a DAG."""
    edges = dict(weighted_edges)

    def find_cycle() -> list[tuple[str, str]] | None:
        adj: dict[str, list[str]] = defaultdict(list)
        for u, v in edges:
            adj[u].append(v)
        color: dict[str, int] = {n: 0 for n in nodes}
        parent: dict[str, str] = {}

        for start in nodes:
            if color[start] != 0:
                continue
            stack: list[tuple[str, int]] = [(start, 0)]
            path: list[str] = []
            while stack:
                u, idx = stack[-1]
                if idx == 0:
                    color[u] = 1
                    path.append(u)
                nbrs = adj[u]
                if idx < len(nbrs):
                    stack[-1] = (u, idx + 1)
                    v = nbrs[idx]
                    if color[v] == 1:
                        pos = path.index(v)
                        cyc_nodes = path[pos:] + [v]
                        return [(cyc_nodes[i], cyc_nodes[i + 1]) for i in range(len(cyc_nodes) - 1)]
                    if color[v] == 0:
                        parent[v] = u
                        stack.append((v, 0))
                else:
                    color[u] = 2
                    path.pop()
                    stack.pop()
        return None

    while True:
        cyc = find_cycle()
        if not cyc:
            break
        weakest = min(cyc, key=lambda e: (edges[e], e))
        del edges[weakest]
    return set(edges.keys())


def _random_topo_order(
    subset: set[str],
    req_graph: dict[str, list[str]],
    rng: np.random.Generator,
) -> list[str]:
    """Sample a valid topological ordering via randomized Kahn algorithm (deterministic per seed)."""
    ordered_subset = sorted(subset)
    in_deg = {v: 0 for v in ordered_subset}
    fwd: dict[str, list[str]] = {v: [] for v in ordered_subset}
    for v in ordered_subset:
        for u in sorted(req_graph.get(v, [])):
            if u in subset:
                fwd[u].append(v)
                in_deg[v] += 1
    ready = [v for v in ordered_subset if in_deg[v] == 0]
    order: list[str] = []
    while ready:
        pick_i = int(rng.integers(0, len(ready)))
        u = ready.pop(pick_i)
        order.append(u)
        for v in fwd[u]:
            in_deg[v] -= 1
            if in_deg[v] == 0:
                ready.append(v)
    return order


def simulate_trajectories(
    ontology_data: dict[str, Any],
    n_trajectories: int,
    noise_prob: float = 0.15,
    freq_mode: str = "uniform",
    seed: int = 100,
) -> list[list[str]]:
    """Simulate agent tool-call trajectories over the ground-truth ontology DAG.

    freq_mode='uniform': every tool sampled uniformly as episode target.
    freq_mode='zipf': heavy-tailed Zipf(s=1.35) target frequency (long-tail stress test).
    """
    rng = np.random.default_rng(seed)
    tool_names = [t["name"] for t in ontology_data["tools"]]
    req_graph = {t["name"]: list(t.get("requires", [])) for t in ontology_data["tools"]}

    # Precompute full prerequisite closures
    closures: dict[str, set[str]] = {}
    for t in tool_names:
        vis = {t}
        stack = [t]
        while stack:
            cur = stack.pop()
            for u in req_graph[cur]:
                if u not in vis:
                    vis.add(u)
                    stack.append(u)
        closures[t] = vis

    # Distractor / exploratory tools that commonly appear as noise in agent traces
    distractors = [
        "search_assets",
        "get_asset_status",
        "list_open_work_orders",
        "send_shift_notification",
        "find_available_technicians",
        "register_new_asset",
    ]

    # Target sampling weights
    if freq_mode == "uniform":
        probs = np.ones(len(tool_names), dtype=np.float64) / len(tool_names)
    elif freq_mode == "zipf":
        # Sort by depth ascending so deep critical tools fall into the rare tail
        depths = {t: len(closures[t]) for t in tool_names}
        rank_order = sorted(range(len(tool_names)), key=lambda i: (depths[tool_names[i]], i))
        ranks = np.empty(len(tool_names), dtype=np.float64)
        for r, idx in enumerate(rank_order, start=1):
            ranks[idx] = r
        raw = 1.0 / (ranks ** 1.35)
        probs = raw / raw.sum()
    else:
        raise ValueError(f"Unknown freq_mode: {freq_mode}")

    trajectories: list[list[str]] = []
    for _ in range(n_trajectories):
        target = tool_names[int(rng.choice(len(tool_names), p=probs))]
        seq = _random_topo_order(closures[target], req_graph, rng)

        if noise_prob > 0.0:
            # 1) Insert 1-2 distractor calls with probability noise_prob
            if rng.random() < noise_prob:
                n_ins = int(rng.choice([1, 2], p=[0.7, 0.3]))
                for _ in range(n_ins):
                    d = str(rng.choice(distractors))
                    if d not in seq:
                        pos = int(rng.integers(0, len(seq) + 1))
                        seq.insert(pos, d)
            # 2) Drop one non-target step (simulating noisy/unvalidated trace; target never dropped)
            non_target_idxs = [i for i, x in enumerate(seq) if x != target]
            if len(non_target_idxs) >= 2 and rng.random() < 0.35 * noise_prob:
                drop_idx = int(rng.choice(non_target_idxs))
                seq.pop(drop_idx)
            # 3) Swap two adjacent steps with small probability (logged order inversion)
            if len(seq) >= 2 and rng.random() < 0.25 * noise_prob:
                swap_idx = int(rng.integers(0, len(seq) - 1))
                seq[swap_idx], seq[swap_idx + 1] = seq[swap_idx + 1], seq[swap_idx]

        trajectories.append(seq)
    return trajectories


def benjamini_hochberg(p_values: list[float], total_tests: int | None = None) -> list[float]:
    """Compute Benjamini-Hochberg FDR-adjusted p-values (q-values) over `total_tests` hypotheses."""
    k = len(p_values)
    if k == 0:
        return []
    m = max(k, total_tests or k)
    order = np.argsort(p_values)
    adj = np.empty(k, dtype=np.float64)
    prev = 1.0
    for rank_rev in range(k - 1, -1, -1):
        idx = order[rank_rev]
        rank = rank_rev + 1
        val = min(prev, p_values[idx] * m / rank)
        adj[idx] = val
        prev = val
    return [float(min(1.0, x)) for x in adj]


def induce_dependency_graph(
    tool_names: list[str],
    trajectories: list[list[str]],
    theta_p: float = 0.75,
    theta_pmi: float = 0.30,
    fdr_q: float = 0.05,
    mode: str = "bh_full_and_thr",
) -> dict[str, Any]:
    """Induce directed prerequisite DAG from execution logs.

    Modes:
      - 'bh_full_and_thr' (default): Compute intersection-union p = max(p_cooc, p_dir) on ALL
        observed pairs (n_{u<v} > 0), apply BH-FDR over full m = N*(N-1) family WITHOUT
        pre-filtering selection bias, then intersect with (P(u<v|v) >= theta_p, PMI >= theta_pmi).
      - 'thr_only': Pure threshold filter (P >= theta_p and PMI >= theta_pmi) + cycle break + TR.
      - 'stat_only': Full-family BH-FDR (Fisher + binomial) without effect-size thresholds + TR.
    """
    M = len(trajectories)
    N = len(tool_names)
    total_ordered_pairs = N * (N - 1)
    count_t: dict[str, int] = defaultdict(int)
    count_both: dict[tuple[str, str], int] = defaultdict(int)
    count_prec: dict[tuple[str, str], int] = defaultdict(int)

    for tau in trajectories:
        first_pos: dict[str, int] = {}
        for idx, t in enumerate(tau):
            if t not in first_pos:
                first_pos[t] = idx
        present = list(first_pos.keys())
        for t in present:
            count_t[t] += 1
        for i in range(len(present)):
            u = present[i]
            pu = first_pos[u]
            for j in range(len(present)):
                if i == j:
                    continue
                v = present[j]
                count_both[(u, v)] += 1
                if pu < first_pos[v]:
                    count_prec[(u, v)] += 1

    observed: list[tuple[str, str, float, float, float]] = []
    for (u, v), n_uv in count_prec.items():
        n_v = count_t[v]
        n_u = count_t[u]
        n_both = count_both[(u, v)]
        p_cond = n_uv / n_v
        pmi = math.log2((n_both * M) / max(1e-12, n_u * n_v))

        if mode == "thr_only":
            p_comb = 0.0
        else:
            a = n_both
            b = n_v - n_both
            c = n_u - n_both
            d = M - n_u - n_v + n_both
            assert a >= 0 and b >= 0 and c >= 0 and d >= 0 and (a + b + c + d == M)
            _, p_cooc = fisher_exact([[a, b], [c, d]], alternative="greater")
            p_dir = float(binomtest(n_uv, n_both, 0.5, alternative="greater").pvalue)
            p_comb = max(float(p_cooc), p_dir)
        observed.append((u, v, p_cond, pmi, p_comb))

    raw_weighted: dict[tuple[str, str], float] = {}
    n_bh_rejected = 0
    if mode == "thr_only":
        for u, v, p_cond, pmi, _ in observed:
            if p_cond >= theta_p and pmi >= theta_pmi:
                raw_weighted[(u, v)] = p_cond
    else:
        # Strict full-family BH-FDR over ALL observed pairs (remaining unobserved pairs have p=1)
        q_vals = benjamini_hochberg([c[4] for c in observed], total_tests=total_ordered_pairs)
        for (u, v, p_cond, pmi, _), qv in zip(observed, q_vals):
            if qv <= fdr_q:
                n_bh_rejected += 1
                if mode == "stat_only" or (p_cond >= theta_p and pmi >= theta_pmi):
                    raw_weighted[(u, v)] = p_cond

    dag_edges = break_cycles_min_weight(tool_names, raw_weighted)
    tr_edges = transitive_reduction_dag(tool_names, dag_edges)

    return {
        "raw_edges": set(raw_weighted.keys()),
        "dag_edges": dag_edges,
        "tr_edges": tr_edges,
        "n_candidates_tested": len(observed),
        "n_bh_rejected": n_bh_rejected,
        "total_hypotheses_bh": total_ordered_pairs,
    }


def edge_prf(pred: set[tuple[str, str]], gold: set[tuple[str, str]]) -> dict[str, float]:
    tp = len(pred & gold)
    fp = len(pred - gold)
    fn = len(gold - pred)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {"precision": prec, "recall": rec, "f1": f1, "tp": tp, "fp": fp, "fn": fn}
