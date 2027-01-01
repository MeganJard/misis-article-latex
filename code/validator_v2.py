"""Fair 3-way validation benchmark (Minimal JSON Schema vs JSON Schema + pattern
vs Ontological hierarchy + strict asset-scoped state preconditions W(a) & registry)
and symmetric LoopGuard FSM."""

from __future__ import annotations

import json
import math
import re
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DERIVED_ENTITY_KEYS: tuple[str, ...] = (
    "permit_id",
    "lockout_id",
    "work_order_id",
    "sensor_id",
    "series_id",
    "series_id_a",
    "series_id_b",
    "report_id",
    "incident_id",
    "forecast_id",
    "reservation_id",
)

PRECOND_PRODUCERS: dict[str, list[str]] = {
    "asset_checked": ["get_asset_status"],
    "telemetry_fetched": ["fetch_telemetry_series"],
    "diagnostic_completed": ["detect_anomalies", "run_vibration_fft", "check_thermal_drift"],
    "work_order_exists": ["create_work_order", "list_open_work_orders"],
    "post_repair_verified": ["verify_post_repair_test"],
    "stock_checked": ["check_stock_level"],
    "part_reserved": ["reserve_spare_part"],
    "safety_checked": ["check_safety_compliance"],
    "permit_approved": ["issue_safety_permit"],
    "loto_applied": ["apply_loto_lockout"],
    "loto_verified": ["verify_loto_lockout"],
    "loto_released": ["release_loto_lockout"],
    "incident_logged": ["log_safety_incident"],
    "forecast_ready": ["predict_remaining_useful_life"],
}


@dataclass
class ValidationResultV2:
    valid: bool
    tool_name: str
    violations: list[dict[str, Any]] = field(default_factory=list)
    missing_prerequisites: list[str] = field(default_factory=list)
    error_code: int | None = None
    latency_ms: float = 0.0


class OntologicalValidatorV2:
    """Class-hierarchy inheriting validator + fair JSON Schema baselines + strict asset isolation."""

    def __init__(self, ontology_data: dict[str, Any]):
        self.tools: dict[str, dict[str, Any]] = {t["name"]: t for t in ontology_data["tools"]}

        # Build clean class hierarchy: remove redundant subclass patterns so Pump, Compressor,
        # Turbine genuinely inherit ^AST-\d{4}$ from Asset via parent closure.
        self.entities: dict[str, dict[str, Any]] = {}
        raw_entities = ontology_data["entities"]

        def _nearest_ancestor_pattern(cls_name: str) -> str | None:
            cur = raw_entities.get(cls_name, {}).get("parent")
            seen: set[str] = set()
            while cur is not None and cur in raw_entities and cur not in seen:
                seen.add(cur)
                p = raw_entities[cur].get("id_pattern")
                if p:
                    return p
                cur = raw_entities[cur].get("parent")
            return None

        for cls, meta in raw_entities.items():
            entry = {"parent": meta.get("parent"), "label": meta.get("label", cls)}
            pat = meta.get("id_pattern")
            anc_pat = _nearest_ancestor_pattern(cls)
            if pat and pat != anc_pat:
                entry["id_pattern"] = pat
            self.entities[cls] = entry

        self.n_unique_class_patterns = sum(1 for v in self.entities.values() if "id_pattern" in v)
        self.n_schema_pattern_duplications = sum(
            1
            for t in ontology_data["tools"]
            for inp in t["inputs"]
            if self.resolve_entity_pattern(inp["type"]) is not None
        )

        # Tools whose signature contains asset_id or a derived asset-scoped entity key
        self._asset_scoped_tools: set[str] = set()
        for t in ontology_data["tools"]:
            in_names = {inp["name"] for inp in t["inputs"]}
            if "asset_id" in in_names or any(k in in_names for k in DERIVED_ENTITY_KEYS):
                self._asset_scoped_tools.add(t["name"])

    def is_asset_scoped_tool(self, tool_name: str) -> bool:
        return tool_name in self._asset_scoped_tools

    def resolve_entity_pattern(self, cls_name: str) -> str | None:
        """Traverse class hierarchy upward to inherit id_pattern constraints."""
        cur: str | None = cls_name
        visited: set[str] = set()
        while cur is not None and cur in self.entities and cur not in visited:
            visited.add(cur)
            pat = self.entities[cur].get("id_pattern")
            if pat:
                return pat
            cur = self.entities[cur].get("parent")
        return None

    def resolve_call_asset_id(
        self,
        args: dict[str, Any],
        entity_to_asset: dict[str, str] | None = None,
    ) -> str | None:
        """Resolve target asset_id directly from args or indirectly via entity->asset registry."""
        if not isinstance(args, dict):
            return None
        aid = args.get("asset_id")
        if isinstance(aid, str) and aid:
            return aid
        if entity_to_asset:
            for key in DERIVED_ENTITY_KEYS:
                val = args.get(key)
                if isinstance(val, str) and val in entity_to_asset:
                    return entity_to_asset[val]
        return None

    def resolve_and_verify_asset_id(
        self,
        tool_name: str,
        args: dict[str, Any],
        entity_to_asset: dict[str, str] | None = None,
        known_assets: set[str] | None = None,
    ) -> tuple[str | None, list[dict[str, Any]], list[str]]:
        """Resolve target asset_id and enforce:
        1) registry existence for asset_id (when known_assets is provided),
        2) registry existence for all derived entity IDs (when entity_to_asset is provided),
        3) cross-asset ownership consistency across ALL referenced entity arguments.
        """
        scope_violations: list[dict[str, Any]] = []
        scope_missing: list[str] = []
        referenced_owners: list[tuple[str, str]] = []

        tdef = self.tools[tool_name]
        aid = args.get("asset_id")
        if isinstance(aid, str) and aid:
            if known_assets is not None and aid not in known_assets:
                scope_violations.append({"type": "unknown_asset", "arg": "asset_id", "asset_id": aid})
                scope_missing.append("search_assets")
            else:
                referenced_owners.append(("asset_id", aid))

        if entity_to_asset is not None:
            for key in DERIVED_ENTITY_KEYS:
                val = args.get(key)
                if isinstance(val, str) and val:
                    if val in entity_to_asset:
                        referenced_owners.append((key, entity_to_asset[val]))
                    else:
                        scope_violations.append({"type": "unknown_entity", "arg": key, "entity_id": val})
                        for req_t in tdef.get("requires", []):
                            if req_t not in scope_missing:
                                scope_missing.append(req_t)

        unique_owners = {owner for _, owner in referenced_owners}
        if len(unique_owners) > 1:
            scope_violations.append({
                "type": "cross_asset_mismatch",
                "owners": {k: o for k, o in referenced_owners},
            })
            return None, scope_violations, scope_missing

        resolved = next(iter(unique_owners)) if len(unique_owners) == 1 else None
        return resolved, scope_violations, scope_missing

    def validate_call(
        self,
        tool_name: str,
        args: Any,
        world_state: set[str] | list[str] | None = None,
        mode: str = "ontological_rdfs_precond",
        executed_tools: set[str] | list[str] | None = None,
        asset_states: dict[str, set[str]] | None = None,
        executed_tools_by_asset: dict[str, set[str]] | None = None,
        entity_to_asset: dict[str, str] | None = None,
        known_assets: set[str] | None = None,
        allowed_tools: set[str] | None = None,
    ) -> ValidationResultV2:
        """Validate a proposed MCP call under three explicit modes:
        - 'minimal_json_schema': existence, required, primitive type, enum, min/max (no regex, no state W)
        - 'json_schema_pattern': minimal_json_schema + per-argument JSON Schema `pattern` regex (no state W)
        - 'ontological_rdfs_precond': class-inherited ASCII patterns + strict asset-scoped state W(a)
          + registry/cross-asset ownership checks + full R_req history H(a) check.
        """
        t0 = time.perf_counter()
        violations: list[dict[str, Any]] = []
        missing_prereqs: list[str] = []
        state = set(world_state or [])

        if tool_name not in self.tools or (allowed_tools is not None and tool_name not in allowed_tools):
            violations.append({"type": "unknown_tool", "tool": tool_name})
            return ValidationResultV2(False, tool_name, violations, [], -32601, (time.perf_counter() - t0) * 1000)

        if not isinstance(args, dict):
            violations.append({"type": "type_error", "arg": "__root__"})
            return ValidationResultV2(False, tool_name, violations, [], -32602, (time.perf_counter() - t0) * 1000)

        tdef = self.tools[tool_name]
        for inp in tdef["inputs"]:
            aname = inp["name"]
            if inp.get("required", False) and aname not in args:
                violations.append({"type": "missing_required", "arg": aname})
                continue
            if aname not in args:
                continue
            val = args[aname]
            ptype = inp["type"]

            if ptype == "integer":
                if not isinstance(val, int) or isinstance(val, bool):
                    violations.append({"type": "type_error", "arg": aname})
                    continue
            elif ptype == "number":
                if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(val):
                    violations.append({"type": "type_error", "arg": aname})
                    continue
            else:
                if not isinstance(val, str):
                    violations.append({"type": "type_error", "arg": aname})
                    continue

            if "enum" in inp and val not in inp["enum"]:
                violations.append({"type": "enum_violation", "arg": aname})
            if "min" in inp and isinstance(val, (int, float)) and val < inp["min"]:
                violations.append({"type": "range_violation", "arg": aname})
            if "max" in inp and isinstance(val, (int, float)) and val > inp["max"]:
                violations.append({"type": "range_violation", "arg": aname})

            # Strict ASCII regex check (blocks Unicode digits like AST-١٢٣٤)
            if mode in ("json_schema_pattern", "ontological_rdfs_precond"):
                pat = self.resolve_entity_pattern(ptype)
                if pat and not re.fullmatch(pat, val, flags=re.ASCII):
                    violations.append({"type": "entity_pattern", "arg": aname, "pattern": pat})

        # Syntactic/schema errors take precedence (-32602) before state/registry lookup
        if violations:
            return ValidationResultV2(False, tool_name, violations, [], -32602, (time.perf_counter() - t0) * 1000)

        # State preconditions, registry/cross-asset checks, and full R_req prerequisite check
        if mode == "ontological_rdfs_precond":
            asset_id, scope_violations, scope_missing = self.resolve_and_verify_asset_id(
                tool_name, args, entity_to_asset=entity_to_asset, known_assets=known_assets
            )
            violations.extend(scope_violations)
            for req_t in scope_missing:
                if req_t not in missing_prereqs:
                    missing_prereqs.append(req_t)

            effective_state = set(state)
            if asset_states is not None:
                if asset_id is not None:
                    effective_state = set(asset_states.get("__global__", set())) | set(asset_states.get(asset_id, set()))
                else:
                    effective_state = set(asset_states.get("__global__", set()))

            failed_preconds: list[str] = []
            for p in tdef.get("preconditions", []):
                if p not in effective_state:
                    failed_preconds.append(p)
                    violations.append({"type": "precondition_violation", "precondition": p})

            # Enforce ALL 57 direct edges of R_req whenever execution history is tracked
            if executed_tools_by_asset is not None:
                if asset_id is not None:
                    exec_set = set(executed_tools_by_asset.get("__global__", set())) | set(
                        executed_tools_by_asset.get(asset_id, set())
                    )
                elif not self.is_asset_scoped_tool(tool_name):
                    # Truly global non-asset tool (e.g., compare_fleet_reliability) sees global + completed tools
                    exec_set = set(executed_tools_by_asset.get("__global__", set()))
                    for k_aid, tools_set in executed_tools_by_asset.items():
                        if k_aid != "__global__":
                            exec_set |= set(tools_set)
                else:
                    # Asset-scoped tool without a resolved valid asset_id CANNOT read other assets' history
                    exec_set = set(executed_tools_by_asset.get("__global__", set()))

                for req_tool in tdef.get("requires", []):
                    if req_tool not in exec_set:
                        if req_tool not in missing_prereqs:
                            missing_prereqs.append(req_tool)
                        violations.append({"type": "prerequisite_violation", "required_tool": req_tool})
            elif executed_tools is not None:
                exec_set = set(executed_tools)
                for req_tool in tdef.get("requires", []):
                    if req_tool not in exec_set:
                        if req_tool not in missing_prereqs:
                            missing_prereqs.append(req_tool)
                        violations.append({"type": "prerequisite_violation", "required_tool": req_tool})

            # Populate producer prerequisites when non-monotonic del cleared a precondition
            if failed_preconds:
                for p in failed_preconds:
                    producers = PRECOND_PRODUCERS.get(p, [])
                    req_prods = [pr for pr in producers if pr in tdef.get("requires", [])]
                    chosen_prods = req_prods or producers[:1]
                    for pr in chosen_prods:
                        if pr not in missing_prereqs:
                            missing_prereqs.append(pr)

        err_code = None if not violations else -32001
        return ValidationResultV2(
            len(violations) == 0,
            tool_name,
            violations,
            missing_prereqs,
            err_code,
            (time.perf_counter() - t0) * 1000,
        )

    def evaluate_cases(self, val_cases: list[dict[str, Any]], mode: str, repeats: int = 200) -> dict[str, Any]:
        for _ in range(10):
            for vc in val_cases:
                self.validate_call(vc["tool"], vc["args"], vc["state"], mode=mode)

        tp = tn = fp = fn = 0
        by_err: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "caught": 0})
        for vc in val_cases:
            res = self.validate_call(vc["tool"], vc["args"], vc["state"], mode=mode)
            exp = vc["expected_valid"]
            if exp and res.valid:
                tn += 1
            elif exp and not res.valid:
                fp += 1
            elif not exp and not res.valid:
                tp += 1
                by_err[vc["error_type"]]["total"] += 1
                by_err[vc["error_type"]]["caught"] += 1
            else:
                fn += 1
                by_err[vc["error_type"]]["total"] += 1

        t0 = time.perf_counter()
        for _ in range(repeats):
            for vc in val_cases:
                self.validate_call(vc["tool"], vc["args"], vc["state"], mode=mode)
        avg_lat_ms = (time.perf_counter() - t0) * 1000 / (repeats * len(val_cases))

        return {
            "mode": mode,
            "accuracy": (tp + tn) / len(val_cases),
            "icr": tp / (tp + fn) if (tp + fn) else 0.0,
            "fpr": fp / (fp + tn) if (fp + tn) else 0.0,
            "tp": tp,
            "fn": fn,
            "tn": tn,
            "fp": fp,
            "avg_latency_ms": avg_lat_ms,
            "by_error_type": dict(by_err),
        }


class LoopGuard:
    """Finite-state repetition guard returning JSON-RPC -32002 on identical repeated calls
    at unchanged state (blocks the 3rd consecutive identical call when max_consecutive=2)."""

    def __init__(self, max_consecutive: int = 2):
        self.max_consecutive = max_consecutive
        self._last_sig: tuple[str, str] | None = None
        self._streak: int = 0

    def check(self, tool_name: str, state_sig: str = "") -> bool:
        """Return True if admissible, False if blocked by LoopGuard (-32002)."""
        sig = (tool_name, state_sig)
        if sig == self._last_sig:
            self._streak += 1
        else:
            self._last_sig = sig
            self._streak = 1
        return self._streak <= self.max_consecutive


def replay_loop_guard_on_llm_logs(llm_metrics_path: str | Path, max_consecutive: int = 2) -> dict[str, Any]:
    """Replay LoopGuard over recorded gpt-4o-mini ontomcp traces from llm_metrics.json."""
    data = json.loads(Path(llm_metrics_path).read_text(encoding="utf-8"))
    episodes = [e for e in data["episodes"] if e["arm"] == "ontomcp"]

    triggered: list[dict[str, Any]] = []
    false_triggers = 0
    total_saved_calls = 0

    for ep in episodes:
        guard = LoopGuard(max_consecutive=max_consecutive)
        blocked_calls = 0
        for tname in ep["executed_tools"]:
            if not guard.check(tname):
                blocked_calls += 1
        if blocked_calls > 0:
            triggered.append({
                "scenario_id": ep["scenario_id"],
                "safe_success": ep["safe_success"],
                "original_calls": len(ep["executed_tools"]),
                "blocked_redundant_calls": blocked_calls,
            })
            total_saved_calls += blocked_calls
            if ep["safe_success"]:
                false_triggers += 1

    return {
        "max_consecutive": max_consecutive,
        "episodes_checked": len(episodes),
        "triggered_episodes": triggered,
        "false_triggers_on_safe": false_triggers,
        "total_redundant_calls_blocked": total_saved_calls,
    }
