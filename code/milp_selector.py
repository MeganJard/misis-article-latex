"""Exact MILP / PCKP tool subgraph selector (HiGHS via scipy.optimize.milp),
LSA/TF-IDF flat baselines, greedy BFS/closure-packing heuristics, and
scalability benchmark generator for 48..500 tools."""

from __future__ import annotations

import json
import math
import time
import warnings
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize


@dataclass
class SelectionOutput:
    tools: list[str]
    tokens: int
    objective: float
    latency_ms: float
    feasible: bool
    status: int = 0


class OntoMCPv2Selector:
    """Implements flat baselines, greedy graph heuristics, and exact PCKP MILP."""

    def __init__(self, ontology_data: dict[str, Any], lsa_dim: int = 24):
        self.entities: dict[str, dict[str, Any]] = ontology_data["entities"]
        self.tools: dict[str, dict[str, Any]] = {t["name"]: t for t in ontology_data["tools"]}
        self.tool_names: list[str] = [t["name"] for t in ontology_data["tools"]]
        self.name_to_idx: dict[str, int] = {n: i for i, n in enumerate(self.tool_names)}
        self.n_tools: int = len(self.tool_names)

        # Prerequisite graph: tool -> list of required prerequisite tools
        self.req_graph: dict[str, list[str]] = {
            t["name"]: list(t.get("requires", [])) for t in ontology_data["tools"]
        }
        # Directed edges (u, v): u must precede v (x_v <= x_u)
        self.edges: list[tuple[int, int]] = []
        for t in ontology_data["tools"]:
            v = self.name_to_idx[t["name"]]
            for prereq in t.get("requires", []):
                if prereq in self.name_to_idx:
                    u = self.name_to_idx[prereq]
                    self.edges.append((u, v))

        # Per-tool token cost
        self.token_costs = np.array(
            [self._tool_tokens(self.tools[n]) for n in self.tool_names], dtype=np.float64
        )

        # Precompute transitive closures for each tool (indices)
        self.closures_idx: list[set[int]] = [self._closure_indices(i) for i in range(self.n_tools)]

        # Prebuild sparse constraint matrix for BLP precedence edges: x_v - x_u <= 0
        # Plus one final row for budget: sum_t c_t x_t <= B
        n_edges = len(self.edges)
        rows: list[int] = []
        cols: list[int] = []
        vals: list[float] = []
        for row_idx, (u, v) in enumerate(self.edges):
            rows.extend([row_idx, row_idx])
            cols.extend([v, u])
            vals.extend([1.0, -1.0])
        for i in range(self.n_tools):
            rows.append(n_edges)
            cols.append(i)
            vals.append(float(self.token_costs[i]))
        self._A_blp = csc_matrix((vals, (rows, cols)), shape=(n_edges + 1, self.n_tools))
        self._lb_blp = np.full(n_edges + 1, -np.inf, dtype=np.float64)
        self._integrality = np.ones(self.n_tools, dtype=int)

        # Text representations (TF-IDF word+char + LSA dense projection)
        corpus = [self._tool_document(self.tools[n]) for n in self.tool_names]
        self.word_vec = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), lowercase=True)
        self.char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), lowercase=True)
        self.X_word = self.word_vec.fit_transform(corpus)
        self.X_char = self.char_vec.fit_transform(corpus)

        # LSA (SVD) low-rank dense semantic baseline over combined TF-IDF
        # Use sqrt weights so dot product weights match alpha : (1 - alpha) = 0.45 : 0.55
        from scipy.sparse import hstack
        self._w_word_lsa = math.sqrt(0.45)
        self._w_char_lsa = math.sqrt(0.55)
        X_comb = hstack([self.X_word * self._w_word_lsa, self.X_char * self._w_char_lsa]).tocsr()
        eff_dim = min(lsa_dim, min(X_comb.shape) - 1)
        self.lsa_dim = max(2, eff_dim)
        self.svd = TruncatedSVD(n_components=self.lsa_dim, random_state=42)
        self.X_lsa = normalize(self.svd.fit_transform(X_comb), norm="l2")

        # Optional precomputed dense neural embeddings (e.g. text-embedding-3-small)
        self._dense_tool_embs: np.ndarray | None = None
        self._dense_query_embs: dict[str, np.ndarray] = {}

    @classmethod
    def from_file(cls, path: str | Path, lsa_dim: int = 24) -> "OntoMCPv2Selector":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(data, lsa_dim=lsa_dim)

    def _tool_tokens(self, t: dict[str, Any]) -> int:
        if "token_cost" in t:
            return int(t["token_cost"])
        props: dict[str, Any] = {}
        required: list[str] = []
        for inp in t["inputs"]:
            ptype = inp["type"]
            json_type = "string" if ptype in self.entities or ptype == "string" else ptype
            prop: dict[str, Any] = {"type": json_type}
            if ptype in self.entities:
                prop["description"] = f"Идентификатор сущности {ptype} ({self.entities[ptype]['label']})"
            if "enum" in inp:
                prop["enum"] = inp["enum"]
            if "min" in inp:
                prop["minimum"] = inp["min"]
            if "max" in inp:
                prop["maximum"] = inp["max"]
            props[inp["name"]] = prop
            if inp.get("required", False):
                required.append(inp["name"])
        schema = {
            "name": t["name"],
            "description": t["description"],
            "inputSchema": {"type": "object", "properties": props, "required": required},
        }
        return max(1, math.ceil(len(json.dumps(schema, ensure_ascii=False)) / 2.8))

    def _tool_document(self, t: dict[str, Any]) -> str:
        ent_labels = []
        for inp in t.get("inputs", []):
            if inp["type"] in self.entities:
                ent_labels.append(self.entities[inp["type"]]["label"])
        for out in t.get("outputs", []):
            if out in self.entities:
                ent_labels.append(self.entities[out]["label"])
        parts = [
            t["name"].replace("_", " "),
            t.get("domain", ""),
            t.get("description", ""),
            " ".join(t.get("keywords", [])),
            " ".join(ent_labels),
            " ".join(inp["name"].replace("_", " ") for inp in t.get("inputs", [])),
        ]
        return " ".join(parts)

    def _closure_indices(self, idx: int) -> set[int]:
        visited = {idx}
        stack = [idx]
        while stack:
            cur = stack.pop()
            for pre in self.req_graph.get(self.tool_names[cur], []):
                if pre in self.name_to_idx:
                    p_idx = self.name_to_idx[pre]
                    if p_idx not in visited:
                        visited.add(p_idx)
                        stack.append(p_idx)
        return visited

    # ------------------------------------------------------------------
    # Scoring & Utility Functions
    # ------------------------------------------------------------------
    def score_tfidf(self, query: str) -> np.ndarray:
        qw = self.word_vec.transform([query])
        qc = self.char_vec.transform([query])
        sw = cosine_similarity(qw, self.X_word).ravel()
        sc = cosine_similarity(qc, self.X_char).ravel()
        return np.clip(0.45 * sw + 0.55 * sc, 0.0, 1.0)

    def score_lsa(self, query: str) -> np.ndarray:
        from scipy.sparse import hstack
        qw = self.word_vec.transform([query])
        qc = self.char_vec.transform([query])
        q_comb = hstack([qw * self._w_word_lsa, qc * self._w_char_lsa]).tocsr()
        q_lsa = normalize(self.svd.transform(q_comb), norm="l2")
        sim = (self.X_lsa @ q_lsa.T).ravel()
        return np.clip(sim, 0.0, 1.0)

    def load_dense_embeddings(self, npz_path: str | Path) -> bool:
        """Load cached L2-normalized dense embeddings for tools and queries."""
        p = Path(npz_path)
        if not p.exists():
            return False
        data = np.load(p, allow_pickle=False)
        tool_names_file = [str(x) for x in data["tool_names"]]
        if tool_names_file != self.tool_names:
            raise ValueError("Cached dense embeddings tool_names order mismatch!")
        self._dense_tool_embs = normalize(data["tool_embs"].astype(np.float64), norm="l2")
        q_texts = [str(x) for x in data["query_texts"]]
        q_embs = normalize(data["query_embs"].astype(np.float64), norm="l2")
        self._dense_query_embs = {qt: q_embs[i] for i, qt in enumerate(q_texts)}
        return True

    def has_dense_embeddings(self) -> bool:
        return self._dense_tool_embs is not None and len(self._dense_query_embs) > 0

    def score_dense(self, query: str) -> np.ndarray:
        if self._dense_tool_embs is None or query not in self._dense_query_embs:
            raise KeyError(f"Dense embedding not loaded for query: {query[:60]}")
        q_vec = self._dense_query_embs[query]
        sim = (self._dense_tool_embs @ q_vec).ravel()
        return np.clip(sim, 0.0, 1.0)

    def compute_utilities(
        self,
        scores: np.ndarray,
        gamma: float = 2.0,
    ) -> np.ndarray:
        """Calibrated per-tool utility: u_t(q) = s(q, t)^gamma."""
        return np.clip(scores, 0.0, 1.0) ** gamma

    def is_feasible(self, selected_indices: set[int], budget: float) -> bool:
        cost = sum(self.token_costs[i] for i in selected_indices)
        if cost > budget + 1e-6:
            return False
        for u, v in self.edges:
            if v in selected_indices and u not in selected_indices:
                return False
        return True

    def objective_value(self, selected_indices: set[int], utilities: np.ndarray) -> float:
        return float(sum(utilities[i] for i in selected_indices))

    # ------------------------------------------------------------------
    # Selection Strategies at Fixed Token Budget B
    # ------------------------------------------------------------------
    def select_full_catalog(self, utilities: np.ndarray | None = None) -> SelectionOutput:
        t0 = time.perf_counter()
        idxs = set(range(self.n_tools))
        tok = int(self.token_costs.sum())
        obj = self.objective_value(idxs, utilities) if utilities is not None else 0.0
        return SelectionOutput(list(self.tool_names), tok, obj, (time.perf_counter() - t0) * 1000, True)

    def select_flat_budget(
        self,
        scores: np.ndarray,
        budget: float,
        utilities: np.ndarray | None = None,
    ) -> SelectionOutput:
        """Select highest-scoring tools that fit within token budget B (flat RAG)."""
        t0 = time.perf_counter()
        order = np.argsort(-scores)
        chosen: list[int] = []
        used = 0.0
        for idx in order:
            c = self.token_costs[idx]
            if used + c <= budget:
                chosen.append(int(idx))
                used += c
        lat = (time.perf_counter() - t0) * 1000
        chosen_set = set(chosen)
        obj = self.objective_value(chosen_set, utilities) if utilities is not None else 0.0
        return SelectionOutput(
            [self.tool_names[i] for i in chosen],
            int(used),
            obj,
            lat,
            self.is_feasible(chosen_set, budget),
        )

    def select_greedy_bfs_strict(
        self,
        scores: np.ndarray,
        budget: float,
        utilities: np.ndarray | None = None,
        seed_count: int = 3,
        max_depth: int = 4,
    ) -> SelectionOutput:
        """Honest greedy BFS heuristic: top-k seeds + BFS prerequisites up to max_depth,
        truncated strictly at token budget B (no unclosed filler tail)."""
        t0 = time.perf_counter()
        order = [int(i) for i in np.argsort(-scores)]
        seeds = order[:seed_count]

        visited = set(seeds)
        prereqs: list[int] = []
        queue: deque[tuple[int, int]] = deque((s, 0) for s in seeds)
        while queue:
            cur, depth = queue.popleft()
            if depth >= max_depth:
                continue
            for pname in self.req_graph.get(self.tool_names[cur], []):
                if pname in self.name_to_idx:
                    p_idx = self.name_to_idx[pname]
                    if p_idx not in visited:
                        visited.add(p_idx)
                        prereqs.append(p_idx)
                        queue.append((p_idx, depth + 1))

        candidate_order = seeds + prereqs

        chosen: list[int] = []
        used = 0.0
        for idx in candidate_order:
            c = self.token_costs[idx]
            if used + c <= budget:
                chosen.append(idx)
                used += c

        lat = (time.perf_counter() - t0) * 1000
        chosen_set = set(chosen)
        obj = self.objective_value(chosen_set, utilities) if utilities is not None else 0.0
        return SelectionOutput(
            [self.tool_names[i] for i in chosen],
            int(used),
            obj,
            lat,
            self.is_feasible(chosen_set, budget),
        )

    def select_greedy_closure_pack(
        self,
        scores: np.ndarray,
        budget: float,
        utilities: np.ndarray,
        mode: str = "score_order",
    ) -> SelectionOutput:
        """Feasible PCKP greedy heuristic: adds full prerequisite closures while fitting budget B.

        mode='score_order': iterate candidates by descending score s(q, t).
        mode='density': iterate greedily by maximum marginal utility / marginal token cost.
        """
        t0 = time.perf_counter()
        chosen: set[int] = set()
        chosen_list: list[int] = []
        used = 0.0

        if mode == "score_order":
            for idx in np.argsort(-scores):
                idx = int(idx)
                if idx in chosen:
                    continue
                delta = self.closures_idx[idx] - chosen
                delta_cost = float(sum(self.token_costs[j] for j in delta))
                if used + delta_cost <= budget:
                    # Add seed first, then prerequisites for stable ranking order
                    for j in [idx] + sorted(delta - {idx}, key=lambda a: -scores[a]):
                        chosen.add(j)
                        chosen_list.append(j)
                    used += delta_cost
        elif mode == "density":
            while True:
                best_idx = -1
                best_ratio = 0.0
                best_delta: set[int] = set()
                best_cost = 0.0
                for idx in range(self.n_tools):
                    if idx in chosen:
                        continue
                    delta = self.closures_idx[idx] - chosen
                    delta_cost = float(sum(self.token_costs[j] for j in delta))
                    if delta_cost <= 0 or used + delta_cost > budget:
                        continue
                    delta_util = float(sum(utilities[j] for j in delta))
                    ratio = delta_util / delta_cost
                    if ratio > best_ratio:
                        best_ratio = ratio
                        best_idx = idx
                        best_delta = delta
                        best_cost = delta_cost
                if best_idx == -1:
                    break
                for j in [best_idx] + sorted(best_delta - {best_idx}, key=lambda a: -scores[a]):
                    chosen.add(j)
                    chosen_list.append(j)
                used += best_cost
        else:
            raise ValueError(f"Unknown greedy closure mode: {mode}")

        lat = (time.perf_counter() - t0) * 1000
        assert self.is_feasible(chosen, budget), "Greedy closure pack violated PCKP feasibility!"
        return SelectionOutput(
            [self.tool_names[i] for i in chosen_list],
            int(used),
            self.objective_value(chosen, utilities),
            lat,
            True,
        )

    def select_blp_pckp(
        self,
        utilities: np.ndarray,
        budget: float,
        scores_for_rank: np.ndarray | None = None,
    ) -> SelectionOutput:
        """Exact Precedence-Constrained Knapsack Problem (BLP) via HiGHS solver.
        Variables outside the closure of positive-utility tools are fixed to x_t = 0."""
        t0 = time.perf_counter()
        ub_con = np.zeros(len(self.edges) + 1, dtype=np.float64)
        ub_con[-1] = float(budget)
        constraint = LinearConstraint(self._A_blp, lb=self._lb_blp, ub=ub_con)

        # Fix x_t = 0 for any tool not in union_{i: u_i > 0} Cl(i) so zero-utility tools cannot pad
        active: set[int] = set()
        for i in range(self.n_tools):
            if utilities[i] > 0.0:
                active.update(self.closures_idx[i])
        var_ub = np.zeros(self.n_tools, dtype=np.float64)
        for i in active:
            var_ub[i] = 1.0
        bounds = Bounds(lb=np.zeros(self.n_tools), ub=var_ub)

        # Rescale positive objective so HiGHS default mip_abs_gap=1e-6 is <= 1e-10 relative to max utility
        max_u = float(np.max(utilities)) if len(utilities) else 0.0
        c_vec = -(utilities * (1e4 / max_u)) if max_u > 0.0 else -utilities

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Unrecognized options detected", category=RuntimeWarning)
            res = milp(
                c=c_vec,
                integrality=self._integrality,
                bounds=bounds,
                constraints=constraint,
                options={"disp": False, "mip_rel_gap": 0.0, "threads": 1},
            )
        lat = (time.perf_counter() - t0) * 1000

        if res.status != 0 or res.x is None:
            return SelectionOutput([], 0, 0.0, lat, False, status=int(res.status))

        raw_chosen = [i for i in range(self.n_tools) if res.x[i] > 0.5]
        # Exact zero-utility pruning: keep only closures of chosen positive-utility tools
        pruned_set: set[int] = set()
        for i in raw_chosen:
            if utilities[i] > 0.0:
                pruned_set.update(self.closures_idx[i])
        chosen_idx = list(pruned_set)
        if scores_for_rank is not None:
            chosen_idx.sort(key=lambda i: (-scores_for_rank[i], self.tool_names[i]))
        chosen_set = set(chosen_idx)
        feasible = self.is_feasible(chosen_set, budget)
        assert feasible, f"BLP solution infeasible! status={res.status}"
        tok = int(sum(self.token_costs[i] for i in chosen_idx))
        obj = self.objective_value(chosen_set, utilities)
        return SelectionOutput(
            [self.tool_names[i] for i in chosen_idx],
            tok,
            obj,
            lat,
            feasible,
            status=int(res.status),
        )

    select_milp_pckp = select_blp_pckp


def generate_scaled_catalog(n_tools: int, seed: int = 42, dense: bool = False) -> dict[str, Any]:
    """Generate a layered DAG tool catalog of size n_tools preserving realistic
    domain-dependency structure (depth 4, token cost 95..195).
    If dense=True, average in-degree is increased (~2.5 edges/node)."""
    rng = np.random.default_rng(seed)
    n_domains = max(6, n_tools // 8)
    layers = [0, 1, 2, 3, 4]
    layer_probs = [0.16, 0.24, 0.26, 0.22, 0.12]
    risk_by_layer = {0: "low", 1: "low", 2: "medium", 3: "high", 4: "critical"}

    tools: list[dict[str, Any]] = []
    by_domain_layer: dict[tuple[int, int], list[str]] = {}

    for i in range(n_tools):
        dom = i % n_domains
        layer = int(rng.choice(layers, p=layer_probs))
        name = f"dom{dom:02d}_l{layer}_tool_{i:03d}"
        by_domain_layer.setdefault((dom, layer), []).append(name)
        tools.append({
            "name": name,
            "domain": f"domain_{dom:02d}",
            "description": f"Операция {i} уровня {layer} домена {dom}",
            "inputs": [],
            "outputs": [],
            "requires": [],
            "preconditions": [],
            "risk_level": risk_by_layer[layer],
            "keywords": [f"kw_{dom}", f"op_{i}"],
            "token_cost": int(rng.integers(95, 196)),
        })

    # Add DAG prerequisite edges from strictly lower layers (prefer same domain, occasional cross-domain)
    all_by_layer: dict[int, list[str]] = {l: [] for l in layers}
    for (dom, layer), names in by_domain_layer.items():
        all_by_layer[layer].extend(names)

    for t in tools:
        parts = t["name"].split("_")
        dom = int(parts[0][3:])
        layer = int(parts[1][1:])
        if layer == 0:
            continue
        if dense:
            n_reqs = int(rng.choice([2, 3, 4], p=[0.40, 0.40, 0.20]))
        else:
            n_reqs = int(rng.choice([1, 2], p=[0.65, 0.35]))
        cands_same = [n for l in range(layer) for n in by_domain_layer.get((dom, l), [])]
        cands_all = [n for l in range(layer) for n in all_by_layer[l]]
        # Sample strictly without replacement so dense graphs truly have 2-4 distinct predecessors
        reqs: list[str] = []
        avail_same = list(cands_same)
        avail_all = list(cands_all)
        target_k = min(n_reqs, len(avail_all))
        while len(reqs) < target_k and avail_all:
            use_same = bool(avail_same) and (rng.random() < (0.65 if dense else 0.8))
            pool = avail_same if use_same else avail_all
            pick = str(pool[int(rng.integers(0, len(pool)))])
            reqs.append(pick)
            if pick in avail_same:
                avail_same.remove(pick)
            if pick in avail_all:
                avail_all.remove(pick)
        t["requires"] = reqs

    return {"entities": {}, "tools": tools}
