from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

import pandas as pd

from .agent import DataAgent
from .evidence import build_evidence_ledger, dataset_id, new_run_id
from .planner import AnalysisPlan, Planner, PlanStep, StepContext
from .rca import _step_data, build_rca_report
from .semantic import SemanticResolver
from .tool_registry import ToolRegistry
from .validation import (
    ClaimValidator,
    ResultValidator,
    SelfCorrector,
    ValidationIssue,
    ValidationReport,
    detect_contradictions,
)
from logs.telemetry import TraceRecorder, default_trace_logger


class AgentLoop:
    """A bounded analytical agent loop: Plan → Execute → Observe → Decide → Finalize.

    The loop is deliberately finite. Every run is capped by ``max_steps`` tool
    calls, a wall-clock ``timeout``, and ``max_replans`` replanning attempts;
    it never re-plans itself indefinitely.
    Later steps may declare a resolver that derives arguments from the
    structured outputs of earlier steps, so one result can inform the next
    without parsing natural-language text.

    After each execution pass the agent validates its evidence-backed claims
    with :class:`ClaimValidator`. Recoverable validation failures trigger a
    real bounded replan (different tools or parameters, actually executed);
    unrecoverable failures produce a controlled answer that states the
    limitation instead of presenting unverified claims as fact.
    """

    MAX_REPLANS = 2

    def __init__(
        self,
        registry: ToolRegistry | None = None,
        planner: Planner | None = None,
        data_agent: DataAgent | None = None,
        validator: ResultValidator | None = None,
        corrector: SelfCorrector | None = None,
        claim_validator: ClaimValidator | None = None,
        max_steps: int = 6,
        timeout: float = 30.0,
        max_replans: int = 2,
        recorder: TraceRecorder | None = None,
    ) -> None:
        self.registry = registry or ToolRegistry()
        self.data_agent = data_agent or DataAgent()
        self.planner = planner or Planner(agent=self.data_agent)
        self.validator = validator or ResultValidator()
        self.corrector = corrector or SelfCorrector()
        self.claim_validator = claim_validator or ClaimValidator()
        self.max_steps = max(1, int(max_steps))
        self.timeout = max(0.0, float(timeout))
        self.max_replans = max(0, int(max_replans) if max_replans is not None else self.MAX_REPLANS)
        self.recorder = recorder if recorder is not None else TraceRecorder(default_trace_logger())

    def run(self, df: pd.DataFrame, goal: str) -> Dict[str, Any]:
        if not isinstance(df, pd.DataFrame):
            raise TypeError("AgentLoop expects a pandas DataFrame")

        started = time.perf_counter()
        run_identifier = new_run_id()
        dataset_identifier = dataset_id(df)
        self.recorder.start(run_identifier, dataset_identifier, goal)
        plan = self.planner.plan(df, goal)
        if plan.kind == "single":
            return self._run_single(df, goal, plan, started, dataset_identifier, run_identifier)
        return self._run_plan(df, goal, plan, started, dataset_identifier, run_identifier)

    def _run_single(self, df, goal, plan: AnalysisPlan, started: float, dataset_identifier: str, run_identifier: str) -> Dict[str, Any]:
        """Delegate to the existing single-step router and wrap it as a one-step run."""
        result = self.data_agent.run_query(df, goal)
        status = result.get("status", "error")
        evidence: List[Dict[str, Any]] = []
        if status == "success":
            evidence.append(self._generic_evidence(result))
        step = {
            "index": 1,
            "step_id": "single",
            "tool": result.get("tool"),
            "arguments": {},
            "rationale": "Routed directly to the closest deterministic tool.",
            "status": status,
            "execution_time": float(result.get("metadata", {}).get("execution_time", 0.0)),
            "evidence": evidence[0] if evidence else None,
            "errors": list(result.get("errors", [])),
            "result_data": result.get("data", {}),
            "result_metadata": dict(result.get("metadata", {})),
        }
        report = self.validator.validate_result(result.get("tool"), result, df)
        ledger = build_evidence_ledger(df, goal, plan, [step], dataset_identifier, run_identifier)
        # F1: the single-step answer is also gated by claim validation. No
        # replan exists on this path, so a failed claim produces a qualified
        # answer plus an explicit limitation instead of a verified fact.
        single_answer = self._single_answer(result)
        single_claims = self._derive_single_claims(result, single_answer)
        claim_report = self.claim_validator.validate_claims(single_claims, ledger.as_dicts())
        claim_issues = claim_report.as_dicts()
        revised_single = False
        if claim_report.has_errors() and result.get("status") == "success":
            revised_single = True
            single_answer = (
                "Note: this result could not be fully verified against deterministic evidence. "
                + single_answer
            )
        validation = {
            "issues": report.as_dicts() + claim_issues,
            "retries": [],
            "contradictions": [],
            "revised": revised_single,
            "replans": [],
            "claim_validation": claim_issues,
        }
        limitations = ["Single-step routing does not chain additional analysis."]
        limitations.extend(issue["message"] for issue in validation["issues"])
        if revised_single:
            limitations.append("The single-step answer failed claim validation and is presented as provisional.")
        self.recorder.plan(
            run_identifier,
            "single",
            [{"step_id": "single", "tool": result.get("tool"), "rationale": step["rationale"]}],
            metric=result.get("metadata", {}).get("metric"),
        )
        self.recorder.tool_selected(run_identifier, "single", result.get("tool"), {}, step["rationale"], index=1)
        self.recorder.tool_result(
            run_identifier,
            "single",
            result.get("tool"),
            1,
            status,
            step["execution_time"],
            errors=list(result.get("errors", [])),
        )
        self.recorder.validation(
            run_identifier,
            issues=validation["issues"],
            contradictions=validation["contradictions"],
            revised=validation["revised"],
        )
        self.recorder.evidence(run_identifier, evidence)
        self.recorder.finish(
            run_identifier,
            status,
            time.perf_counter() - started,
            1,
            self.max_steps,
            False,
            errors=list(result.get("errors", [])),
            answer=self._single_answer(result),
        )
        return {
            "status": status,
            "goal": goal,
            "plan": {"kind": "single", "steps": [{"tool": result.get("tool"), "rationale": step["rationale"]}]},
            "steps": [step],
            "evidence": evidence,
            "answer": single_answer,
            "limitations": limitations,
            "validation": validation,
            "run_id": run_identifier,
            "dataset_id": dataset_identifier,
            "evidence_ledger": ledger.as_dicts(),
            "replan_count": 0,
            "metadata": {
                "steps_executed": 1,
                "max_steps": self.max_steps,
                "max_replans": self.max_replans,
                "replan_count": 0,
                "elapsed": time.perf_counter() - started,
                "truncated": False,
                "result": result,
            },
        }

    @staticmethod
    def _derive_single_claims(result: Dict[str, Any], answer: str) -> List[Dict[str, Any]]:
        """Build the verifiable claim behind a single-step router answer."""
        if result.get("status") != "success" or not answer:
            return []
        metadata = result.get("metadata") or {}
        claim: Dict[str, Any] = {"finding": answer, "title": result.get("tool") or ""}
        metric = metadata.get("metric")
        dimension = metadata.get("dimension")
        if isinstance(metric, str) and metric:
            claim["metric"] = metric
        if isinstance(dimension, str) and dimension:
            claim["dimension"] = dimension
        if result.get("tool"):
            claim["class"] = result.get("tool")
        return [claim]

    def _run_plan(self, df, goal, plan: AnalysisPlan, started: float, dataset_identifier: str, run_identifier: str) -> Dict[str, Any]:
        context = StepContext(df=df, goal=goal)
        steps: List[Dict[str, Any]] = []
        evidence: List[Dict[str, Any]] = []
        errors: List[str] = []
        skipped: List[str] = []
        retries: List[Dict[str, Any]] = []
        validation_issues: List[Dict[str, Any]] = []
        executed = 0
        truncated = False

        self.recorder.plan(
            run_identifier,
            plan.kind,
            [
                {
                    "step_id": step.step_id,
                    "tool": step.tool,
                    "rationale": step.rationale,
                    "optional": step.optional,
                    "depends_on": list(step.depends_on),
                }
                for step in plan.steps
            ],
            metric=plan.metric,
        )

        state = {
            "steps": steps,
            "evidence": evidence,
            "errors": errors,
            "skipped": skipped,
            "retries": retries,
            "validation_issues": validation_issues,
            "executed": executed,
            "truncated": truncated,
            "position": 0,
        }
        self._execute_steps(df, list(plan.steps), plan, context, state, run_identifier, started)
        executed = state["executed"]
        truncated = state["truncated"]

        contradictions = detect_contradictions(context)
        validation_issues.extend(issue.as_dict() for issue in contradictions)
        missing = self._missing_evidence(plan, steps)
        validation_issues.extend(issue.as_dict() for issue in missing)

        ledger = build_evidence_ledger(df, goal, plan, steps, dataset_identifier, run_identifier)
        claims = self._derive_answer_claims(steps, evidence)
        claim_report = self.claim_validator.validate_claims(claims, ledger.as_dicts())
        claim_issues = claim_report.as_dicts()

        # Bounded replanning: recoverable validation failures trigger a real,
        # changed execution pass instead of being reported and ignored.
        replans: List[Dict[str, Any]] = []
        replan_count = 0
        prior_dropped: set = set()
        while replan_count < self.max_replans:
            decision = self._decide_replan(
                df, goal, plan, context, steps, evidence,
                contradictions, missing, claim_report, claims,
                prior_dropped=prior_dropped,
            )
            if decision is None:
                break
            supplementary, reason, actions = decision
            if state["executed"] >= self.max_steps or (time.perf_counter() - started) > self.timeout:
                replans.append(
                    {
                        "attempt": replan_count + 1,
                        "reason": reason,
                        "trigger_codes": actions.get("trigger_codes", []),
                        "added": actions.get("added", []),
                        "dropped": actions.get("dropped", []),
                        "changed": actions.get("changed", []),
                        "outcome": "budget_exhausted",
                    }
                )
                break
            replan_count += 1
            self.recorder.replan(
                run_identifier,
                replan_count,
                reason,
                added=actions.get("added", []),
                dropped=actions.get("dropped", []),
                changed=actions.get("changed", []),
                trigger_codes=actions.get("trigger_codes", []),
            )
            self._execute_steps(df, supplementary, plan, context, state, run_identifier, started)
            executed = state["executed"]
            truncated = state["truncated"]
            contradictions = detect_contradictions(context)
            validation_issues.extend(issue.as_dict() for issue in contradictions)
            missing = self._missing_evidence(plan, steps)
            validation_issues.extend(issue.as_dict() for issue in missing)
            ledger = build_evidence_ledger(df, goal, plan, steps, dataset_identifier, run_identifier)
            claims = self._derive_answer_claims(steps, evidence)
            claim_report = self.claim_validator.validate_claims(claims, ledger.as_dicts())
            claim_issues = claim_report.as_dicts()
            replans.append(
                {
                    "attempt": replan_count,
                    "reason": reason,
                    "trigger_codes": actions.get("trigger_codes", []),
                    "added": actions.get("added", []),
                    "dropped": actions.get("dropped", []),
                    "changed": actions.get("changed", []),
                    "outcome": "executed",
                }
            )
            prior_dropped.update(actions.get("dropped", []))

        validation_issues.extend(claim_issues)
        revised = any(issue.severity == "error" for issue in contradictions)
        withheld = self._withheld_evidence_indices(claims, claim_report)
        answer = self._synthesize(plan, steps, evidence, withheld=withheld)
        if withheld or revised:
            revised = True
            if withheld:
                answer = (
                    "Note: some observations could not be verified against deterministic "
                    "evidence and were withheld from this conclusion. " + answer
                )
            elif revised:
                answer = (
                    "Note: the evidence did not fully reconcile, so this interpretation is provisional. " + answer
                )

        limitations = self._limitations(plan, steps, skipped)
        limitations.extend(issue["message"] for issue in validation_issues)
        if withheld:
            limitations.append(
                f"{len(withheld)} observation(s) failed claim validation and were withheld from the conclusion."
            )
        validation = {
            "issues": validation_issues,
            "retries": retries,
            "contradictions": [issue.as_dict() for issue in contradictions],
            "revised": revised,
            "replans": replans,
            "claim_validation": claim_issues,
        }

        rca = self._build_rca(df, goal, plan, steps, validation)
        self.recorder.validation(
            run_identifier,
            issues=validation["issues"],
            contradictions=[issue.as_dict() for issue in contradictions],
            revised=revised,
        )
        self.recorder.evidence(run_identifier, evidence)
        self.recorder.finish(
            run_identifier,
            "success" if evidence else "error",
            time.perf_counter() - started,
            executed,
            self.max_steps,
            truncated,
            errors=errors,
            answer=answer,
            rca_summary=rca.get("summary") if rca else None,
        )

        return {
            "status": "success" if evidence else "error",
            "goal": goal,
            "plan": {
                "kind": plan.kind,
                "steps": [
                    {
                        "step_id": s.step_id,
                        "tool": s.tool,
                        "rationale": s.rationale,
                        "optional": s.optional,
                        "depends_on": list(s.depends_on),
                    }
                    for s in plan.steps
                ],
            },
            "steps": steps,
            "evidence": evidence,
            "answer": answer,
            "limitations": limitations,
            "validation": validation,
            "run_id": run_identifier,
            "dataset_id": dataset_identifier,
            "evidence_ledger": ledger.as_dicts(),
            "rca": rca,
            "replan_count": replan_count,
            "metadata": {
                "steps_executed": executed,
                "max_steps": self.max_steps,
                "max_replans": self.max_replans,
                "replan_count": replan_count,
                "elapsed": time.perf_counter() - started,
                "truncated": truncated,
                "errors": errors,
                "skipped": skipped,
                "metric": plan.metric,
            },
        }

    # ------------------------------------------------------------------
    # Step execution (shared by the initial pass and every replan pass)
    # ------------------------------------------------------------------

    def _execute_steps(self, df, plan_steps, plan, context, state, run_identifier, started) -> None:
        steps = state["steps"]
        for plan_step in plan_steps:
            state["position"] += 1
            position = state["position"]
            if state["executed"] >= self.max_steps:
                state["truncated"] = True
                break
            if (time.perf_counter() - started) > self.timeout:
                state["truncated"] = True
                state["errors"].append("The analysis stopped early because the time budget was exhausted.")
                break
            self._execute_one_step(df, plan_step, position, context, state, run_identifier)

    def _execute_one_step(self, df, step: PlanStep, position: int, context: StepContext, state: Dict[str, Any], run_identifier: str) -> None:
        steps = state["steps"]
        evidence = state["evidence"]
        errors = state["errors"]
        skipped = state["skipped"]
        retries = state["retries"]
        validation_issues = state["validation_issues"]

        arguments = step.resolver(context) if step.resolver is not None else dict(step.arguments)
        if arguments is None:
            skipped.append(step.tool)
            steps.append(
                {
                    "index": position,
                    "step_id": step.step_id,
                    "tool": step.tool,
                    "arguments": {},
                    "rationale": step.rationale,
                    "status": "skipped",
                    "execution_time": 0.0,
                    "evidence": None,
                    "errors": [],
                }
            )
            self.recorder.tool_result(run_identifier, step.step_id or f"step_{position}", step.tool, position, "skipped", 0.0, [])
            return

        self.recorder.tool_selected(
            run_identifier,
            step.step_id or f"step_{position}",
            step.tool,
            arguments,
            rationale=step.rationale,
            index=position,
        )

        report = self.validator.validate_arguments(step.tool, df, arguments)
        if report.has_errors():
            corrected = self.corrector.correct_arguments(step.tool, df, arguments, report)
            if corrected is not None:
                retries.append(
                    {"step_id": step.step_id, "tool": step.tool, "from": dict(arguments), "to": dict(corrected)}
                )
                self.recorder.self_correction(run_identifier, step.step_id or f"step_{position}", step.tool, [retries[-1]])
                arguments = corrected
                report = self.validator.validate_arguments(step.tool, df, arguments)
        if report.has_errors():
            state["executed"] += 1
            messages = [issue.message for issue in report.errors]
            validation_issues.extend(report.as_dicts())
            steps.append(
                {
                    "index": position,
                    "step_id": step.step_id,
                    "tool": step.tool,
                    "arguments": arguments,
                    "rationale": step.rationale,
                    "status": "invalid",
                    "execution_time": 0.0,
                    "evidence": None,
                    "errors": messages,
                }
            )
            self.recorder.tool_result(run_identifier, step.step_id or f"step_{position}", step.tool, position, "invalid", 0.0, messages)
            errors.append(f"{step.tool} failed validation: {messages[0]}")
            return

        step_started = time.perf_counter()
        result = self.registry.execute(step.tool, df, arguments)
        step_elapsed = time.perf_counter() - step_started
        state["executed"] += 1

        key = step.step_id or f"step_{position}"
        context.results[key] = result

        result_report = self.validator.validate_result(step.tool, result, df)
        validation_issues.extend(issue.as_dict() for issue in result_report.issues)
        if result_report.has_errors():
            messages = [issue.message for issue in result_report.errors]
            steps.append(
                {
                    "index": position,
                    "step_id": key,
                    "tool": step.tool,
                    "arguments": arguments,
                    "rationale": step.rationale,
                    "status": "invalid",
                    "execution_time": step_elapsed,
                    "evidence": None,
                    "errors": list(result.get("errors", [])) + messages,
                }
            )
            self.recorder.tool_result(run_identifier, key, step.tool, position, "invalid", step_elapsed, list(result.get("errors", [])) + messages)
            errors.append(f"{step.tool} produced an invalid result: {messages[0]}")
            return

        observed = self._observe(step.tool, result, arguments)
        record = {
            "index": position,
            "step_id": key,
            "tool": step.tool,
            "arguments": arguments,
            "rationale": step.rationale,
            "status": result.get("status", "error"),
            "execution_time": step_elapsed,
            "evidence": observed,
            "errors": list(result.get("errors", [])),
            "result_data": result.get("data", {}),
            "result_metadata": dict(result.get("metadata", {})),
        }
        steps.append(record)
        if observed is not None:
            evidence.append(observed)
        if result.get("status") != "success" and not step.optional:
            errors.append(
                f"{step.tool} could not complete: "
                + (result.get("errors") or ["no result was returned."])[0]
            )

        result_summary: Optional[Dict[str, Any]] = None
        if observed is not None and isinstance(observed, dict):
            result_summary = {
                "evidence_summary": observed.get("summary"),
                "evidence_tool": observed.get("tool"),
                "data_fields": sorted((str(data_key) for data_key in result.get("data", {}).keys()))[:20],
            }
        self.recorder.tool_result(
            run_identifier,
            key,
            step.tool,
            position,
            result.get("status", "error"),
            step_elapsed,
            errors=list(result.get("errors", [])),
            result_summary=result_summary,
        )

    # ------------------------------------------------------------------
    # F1: claim gate — validation as a control point over synthesis
    # ------------------------------------------------------------------

    @staticmethod
    def _derive_answer_claims(steps: List[Dict[str, Any]], evidence: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Build one verifiable claim per evidence-backed observation.

        Claims carry the structured metric/dimension/tool context of the step
        that produced them, so :class:`ClaimValidator` checks them against
        semantically compatible evidence instead of arbitrary records.
        """
        claims: List[Dict[str, Any]] = []
        for evidence_index, observed in enumerate(evidence):
            if not isinstance(observed, dict) or not observed.get("summary"):
                continue
            step = next((item for item in steps if item.get("evidence") is observed), None)
            arguments = (step.get("arguments") if step else {}) or {}
            metadata = (step.get("result_metadata") if step else {}) or {}
            metric = (
                observed.get("metric")
                or arguments.get("value_col")
                or arguments.get("metric_col")
                or metadata.get("metric")
            )
            dimension = (
                observed.get("dimension")
                or arguments.get("category_col")
                or arguments.get("dimension_col")
                or arguments.get("column")
                or metadata.get("dimension")
            )
            tool = observed.get("tool") or (step.get("tool") if step else "")
            claim: Dict[str, Any] = {
                "finding": observed.get("summary"),
                "title": tool,
                "evidence_index": evidence_index,
            }
            if isinstance(metric, str) and metric:
                claim["metric"] = metric
            if isinstance(dimension, str) and dimension:
                claim["dimension"] = dimension
            if tool:
                claim["class"] = tool
            details = observed.get("details")
            if isinstance(details, dict):
                for key in ("left", "right"):
                    if isinstance(details.get(key), str) and key not in claim:
                        claim[key] = details.get(key)
            claims.append(claim)
        return claims

    @staticmethod
    def _withheld_evidence_indices(claims: List[Dict[str, Any]], claim_report: ValidationReport) -> set:
        """Evidence positions whose claim failed validation with an error."""
        withheld: set = set()
        for issue in claim_report.errors:
            step_id = issue.step_id or ""
            if not step_id.startswith("claim_"):
                continue
            try:
                claim_index = int(step_id.split("_", 1)[1])
            except (ValueError, IndexError):
                continue
            if 0 <= claim_index < len(claims):
                evidence_index = claims[claim_index].get("evidence_index")
                if isinstance(evidence_index, int):
                    withheld.add(evidence_index)
        return withheld

    # ------------------------------------------------------------------
    # F3: bounded replanning — a changed, executed recovery pass
    # ------------------------------------------------------------------

    def _decide_replan(self, df, goal, plan, context, steps, evidence, contradictions, missing, claim_report, claims, prior_dropped=None):
        """Decide whether a recoverable failure warrants another execution pass.

        Returns ``(supplementary_steps, reason, actions)`` or ``None`` when
        the outcome should stand (possibly with withheld claims). A replan
        always changes the analysis path: failed steps are dropped or given
        different parameters, and/or new evidence-producing steps are added.
        Steps already addressed by a previous replan attempt are not
        re-attempted identically.
        """
        prior_dropped = prior_dropped or set()
        supplementary: List[PlanStep] = []
        added: List[str] = []
        dropped: List[str] = []
        changed: List[str] = []
        trigger_codes: List[str] = []
        reasons: List[str] = []
        seen_signatures: set = set()

        def _note(step: PlanStep, label: str) -> None:
            signature = (step.tool, repr(sorted((step.arguments or {}).items())))
            if signature in seen_signatures:
                return
            seen_signatures.add(signature)
            supplementary.append(step)
            if label == "added":
                added.append(step.tool)
            else:
                changed.append(step.tool)

        successful_tools = {item.get("tool") for item in steps if item.get("status") == "success"}
        has_ranking_evidence = any(
            isinstance(item.get("evidence"), dict)
            and ("top_group" in (item["evidence"].get("details") or {}) or item.get("tool") == "aggregate_by_category")
            for item in steps
            if item.get("status") == "success"
        )

        for item in steps:
            if item.get("status") != "invalid":
                continue
            tool = item.get("tool")
            arguments = item.get("arguments") or {}
            message = " ".join(item.get("errors") or [])
            # An invalid step already addressed by a previous replan attempt is
            # not re-attempted identically; only fresh failures are considered.
            if f"{tool}({item.get('step_id')})" in prior_dropped and not str(item.get("step_id") or "").startswith("replan_"):
                continue
            trigger_codes.append("invalid_step")
            if item.get("execution_time", 0.0) == 0.0:
                alternate = self._alternate_arguments(tool, df, arguments, message)
                if alternate is not None:
                    dropped.append(f"{tool}({item.get('step_id')})")
                    _note(
                        PlanStep(
                            tool=tool,
                            arguments=alternate,
                            rationale=f"Replan: retry {tool} with alternate columns after validation failure.",
                            step_id=f"replan_{tool}",
                        ),
                        "changed",
                    )
                    reasons.append(f"{tool} failed argument validation; retrying with alternate columns")
                    continue
            # Result-level failure (or no usable alternate): for change
            # attribution plans, pivot to a ranking breakdown when the plan
            # metric supports one. Other plans keep their controlled failure.
            plan_tools = {step.tool for step in plan.steps}
            pivot = None
            if plan_tools & {"time_series_analysis", "detect_trend_periods", "contribution_analysis"}:
                pivot = self._ranking_evidence_step(df, plan, context, "invalid result left no usable evidence")
            if pivot is not None and "aggregate_by_category" not in successful_tools:
                dropped.append(f"{tool}({item.get('step_id')})")
                _note(pivot, "added")
                reasons.append(f"{tool} produced an invalid result; pivoting to a categorical breakdown")
                trigger_codes.append("invalid_result")
            else:
                reasons.append(f"{tool} failed and no alternate analysis path is available")

        for issue in missing:
            if issue.severity == "warning" and (issue.code or "") == "missing_evidence":
                trigger_codes.append("missing_evidence")
                # Only pivot to a ranking breakdown when the plan is about
                # change attribution (trend/decline/contribution), where a
                # cross-sectional breakdown is a responsive fallback. Quality
                # or missingness plans answer a different question: a clean
                # quality scan is itself the finding, not a trigger.
                plan_tools = {step.tool for step in plan.steps}
                if not plan_tools & {"time_series_analysis", "detect_trend_periods", "contribution_analysis"}:
                    reasons.append(f"{issue.step_id or 'a step'} returned no usable evidence; no alternate path applies")
                    continue
                pivot = self._ranking_evidence_step(df, plan, context, "required evidence is missing")
                if pivot is not None and "aggregate_by_category" not in successful_tools and not has_ranking_evidence:
                    _note(pivot, "added")
                    reasons.append(f"{issue.step_id or 'a step'} returned no usable evidence; adding a ranking breakdown")

        for issue in contradictions:
            if issue.severity == "error":
                trigger_codes.append("contradiction")
                already_repaired = any(
                    item.get("step_id") == "replan_contribution" and item.get("status") == "success"
                    for item in steps
                )
                if already_repaired:
                    reasons.append("re-attribution already attempted; residual contradiction stands as a limitation")
                    continue
                repair = self._contradiction_repair_step(df, plan, context)
                if repair is not None:
                    dropped.append("contribution_analysis(period_comparison)")
                    _note(repair, "changed")
                    reasons.append("attributed change did not reconcile; re-attributing without the decline window")

        for issue in claim_report.errors:
            trigger_codes.append(issue.code)
            claim_index = self._claim_index(issue.step_id)
            if claim_index is None or not (0 <= claim_index < len(claims)):
                reasons.append(f"claim validation failed ({issue.code}) with no recoverable target")
                continue
            claim = claims[claim_index]
            targeted = self._claim_repair_step(df, claim, steps)
            if targeted is not None:
                _note(targeted, "added")
                reasons.append(f"claim failed validation ({issue.code}); gathering the missing evidence")
            else:
                reasons.append(f"claim failed validation ({issue.code}); no alternate evidence path available")

        if not supplementary:
            return None
        # Cap the supplementary pass so a replan stays a bounded correction.
        supplementary = supplementary[:3]
        reason = "; ".join(dict.fromkeys(reasons)) or "validation requires additional evidence"
        actions = {
            "added": added,
            "dropped": dropped,
            "changed": changed,
            "trigger_codes": sorted(set(trigger_codes)),
        }
        return supplementary, reason, actions

    @staticmethod
    def _claim_index(step_id: Optional[str]) -> Optional[int]:
        if not step_id or not step_id.startswith("claim_"):
            return None
        try:
            return int(step_id.split("_", 1)[1])
        except (ValueError, IndexError):
            return None

    def _ranking_evidence_step(self, df, plan, context, why: str) -> Optional[PlanStep]:
        """A ranking-compatible breakdown for the plan metric, if resolvable."""
        metric = plan.metric
        if not isinstance(metric, str) or metric not in df.columns:
            return None
        dimension = self._first_candidate_dimension(df, metric)
        if dimension is None:
            return None
        return PlanStep(
            tool="aggregate_by_category",
            arguments={
                "category_col": dimension,
                "value_col": metric,
                "aggregation": "sum",
                "sort_order": "descending",
                "limit": None,
            },
            rationale=f"Replan ({why}): break {metric} down by {dimension} for ranking evidence.",
            step_id="replan_ranking",
        )

    def _contradiction_repair_step(self, df, plan, context) -> Optional[PlanStep]:
        """Re-attribute contributions without the decline window (total share)."""
        contribution_data = context.data("contribution") or {}
        dimension = contribution_data.get("dimension")
        metric = contribution_data.get("metric") or plan.metric
        if not isinstance(dimension, str) or dimension not in df.columns:
            metric_col = metric if isinstance(metric, str) and metric in df.columns else None
            if metric_col is None:
                return None
            dimension = self._first_candidate_dimension(df, metric_col)
            metric = metric_col
            if dimension is None:
                return None
        if not isinstance(metric, str) or metric not in df.columns:
            return None
        return PlanStep(
            tool="contribution_analysis",
            arguments={"dimension_col": dimension, "value_col": metric},
            rationale="Replan: re-attribute contributions on a total-share basis after a reconciliation failure.",
            step_id="replan_contribution",
        )

    def _claim_repair_step(self, df, claim: Dict[str, Any], steps: List[Dict[str, Any]]) -> Optional[PlanStep]:
        """Target the missing evidence behind a failed claim, if resolvable."""
        successful = {(item.get("tool"), repr(sorted((item.get("arguments") or {}).items()))) for item in steps if item.get("status") == "success"}
        metric = claim.get("metric")
        dimension = claim.get("dimension")
        finding = (claim.get("finding", "") + " " + claim.get("title", "")).lower()
        try:
            resolver = SemanticResolver(df)
        except Exception:
            return None
        resolved_metric: Optional[str] = None
        if isinstance(metric, str) and metric in df.columns:
            resolved_metric = metric
        elif isinstance(metric, str):
            try:
                resolved_metric = resolver.resolve_metric(metric, finding).column
            except ValueError:
                resolved_metric = None
        resolved_dimension: Optional[str] = None
        if isinstance(dimension, str) and dimension in df.columns:
            resolved_dimension = dimension
        elif isinstance(dimension, str):
            try:
                resolved_dimension = resolver.resolve_dimension(dimension, finding).column
            except ValueError:
                resolved_dimension = None
        if resolved_metric is not None and resolved_dimension is not None:
            candidate = PlanStep(
                tool="aggregate_by_category",
                arguments={
                    "category_col": resolved_dimension,
                    "value_col": resolved_metric,
                    "aggregation": "sum",
                    "sort_order": "descending",
                    "limit": None,
                },
                rationale="Replan: gather grouped evidence for the unverified ranking/percentage claim.",
                step_id="replan_claim_grouping",
            )
        elif "correlation" in finding or "r=" in finding or "r =" in finding:
            candidate = PlanStep(
                tool="correlation_analysis",
                arguments={},
                rationale="Replan: gather correlation evidence for the unverified correlation claim.",
                step_id="replan_claim_correlation",
                optional=True,
            )
        elif resolved_metric is not None:
            candidate = PlanStep(
                tool="aggregate_metric",
                arguments={"metric_col": resolved_metric, "aggregation": "mean"},
                rationale="Replan: gather scalar evidence for the unverified claim.",
                step_id="replan_claim_metric",
                optional=True,
            )
        else:
            return None
        signature = (candidate.tool, repr(sorted(candidate.arguments.items())))
        if signature in successful:
            return None
        return candidate

    def _alternate_arguments(self, tool: str, df, arguments: Dict[str, Any], message: str) -> Optional[Dict[str, Any]]:
        """Find different-but-valid columns for a failed tool call.

        Returns ``None`` when no alternate exists, in which case the failure
        is unrecoverable and the run terminates with a controlled answer.
        """
        lowered = (message or "").lower()
        if "does not exist" not in lowered and "must be numeric" not in lowered and "not datetime" not in lowered and "required" not in lowered:
            if "unknown" not in lowered and "invalid" not in lowered:
                return None
        tried = {str(value) for value in arguments.values() if isinstance(value, str)}
        for key in ("category_col", "dimension_col", "column"):
            current = arguments.get(key)
            if isinstance(current, str) and (current not in df.columns or key == "column"):
                alternate = self._first_candidate_dimension(df, None, exclude=tried)
                if alternate is not None:
                    corrected = dict(arguments)
                    corrected[key] = alternate
                    return corrected
        for key in ("value_col", "metric_col"):
            current = arguments.get(key)
            if isinstance(current, str) and (current not in df.columns or not pd.api.types.is_numeric_dtype(df[current])):
                for column in df.columns:
                    if str(column) in tried:
                        continue
                    if pd.api.types.is_numeric_dtype(df[column]):
                        corrected = dict(arguments)
                        corrected[key] = str(column)
                        return corrected
        current_date = arguments.get("date_col")
        if isinstance(current_date, str):
            for column in df.columns:
                if str(column) in tried or str(column) == current_date:
                    continue
                if pd.api.types.is_datetime64_any_dtype(df[column]):
                    corrected = dict(arguments)
                    corrected["date_col"] = str(column)
                    return corrected
        if "aggregation" in lowered:
            corrected = dict(arguments)
            if corrected.get("aggregation") != "sum":
                corrected["aggregation"] = "sum"
                return corrected
        return None

    def _first_candidate_dimension(self, df, metric: Optional[str], exclude: Optional[set] = None) -> Optional[str]:
        exclude = exclude or set()
        n_rows = max(len(df), 1)
        upper_bound = max(50, int(n_rows * 0.2))
        for column in df.columns:
            name = str(column)
            if metric is not None and name == str(metric):
                continue
            if name in exclude:
                continue
            if pd.api.types.is_numeric_dtype(df[column]) or pd.api.types.is_datetime64_any_dtype(df[column]):
                continue
            try:
                if DataAgent._is_identifier_like(name, df[column]):
                    continue
            except Exception:
                continue
            try:
                cardinality = int(df[column].nunique(dropna=True))
            except Exception:
                continue
            if 2 <= cardinality <= upper_bound:
                return name
        return None

    def _build_rca(self, df, goal, plan, steps, validation) -> Optional[Dict[str, Any]]:
        trend_ran = any(
            step.get("tool") in {"time_series_analysis", "detect_trend_periods"} and step.get("status") == "success"
            for step in steps
        )
        contribution_results = _step_data(steps, "contribution_analysis") or _step_data(steps, "aggregate_by_category")
        if not trend_ran or not contribution_results:
            return None
        report = build_rca_report(df, goal, plan, steps, [], validation, self.registry)
        return report.as_dict() if report is not None else None

    @staticmethod
    def _missing_evidence(plan: AnalysisPlan, steps: List[Dict[str, Any]]) -> List[ValidationIssue]:
        optional_tools = {step.tool for step in plan.steps if step.optional}
        issues: List[ValidationIssue] = []
        for step in steps:
            if step["status"] == "success" and step["evidence"] is None and step["tool"] not in optional_tools:
                issues.append(
                    ValidationIssue(
                        "missing_evidence",
                        f"{step['tool']} returned no usable evidence.",
                        severity="warning",
                        step_id=step.get("step_id"),
                    )
                )
        return issues

    def _observe(self, tool: str, result: Dict[str, Any], arguments: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        if result.get("status") != "success":
            return None
        data = result.get("data", {}) or {}

        if tool == "time_series_analysis":
            return self._observe_time_series(data, arguments)
        if tool == "detect_trend_periods":
            return self._observe_trend_periods(data)
        if tool == "contribution_analysis":
            return self._observe_contribution(data)
        if tool == "missingness_impact":
            return self._observe_missingness(data)
        if tool == "quality_check":
            return self._observe_quality(data)
        if tool == "aggregate_by_category":
            return self._observe_grouping(data, arguments, result.get("metadata", {}))
        if tool == "correlation_analysis":
            return self._observe_correlation(data)
        return self._generic_evidence(result)

    @staticmethod
    def _observe_time_series(data: Dict[str, Any], arguments: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        totals = data.get("monthly_totals") or {}
        if len(totals) < 2:
            return None
        periods = list(totals.keys())
        values = [float(v) for v in totals.values()]
        first_period, last_period = periods[0], periods[-1]
        first_value, last_value = values[0], values[-1]
        change = last_value - first_value
        change_pct = (change / abs(first_value) * 100) if first_value else 0.0
        direction = "increased" if change > 0 else "declined" if change < 0 else "was flat"

        summary = (
            f"{arguments.get('value_col')} {direction} from {first_value:,.2f} in {first_period} "
            f"to {last_value:,.2f} in {last_period} ({change_pct:+.1f}%)."
        )
        return {
            "tool": "time_series_analysis",
            "metric": arguments.get("value_col"),
            "summary": summary,
            "details": {
                "first_period": first_period,
                "first_value": first_value,
                "last_period": last_period,
                "last_value": last_value,
                "change": change,
                "change_pct": change_pct,
            },
            "limitations": ["Monthly totals aggregate all rows; seasonality is not modelled at this phase."],
        }

    @staticmethod
    def _observe_trend_periods(data: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        decline = data.get("largest_decline")
        if not decline:
            return None
        summary = (
            f"The sharpest decline ran from {decline['start']} to {decline['end']}, "
            f"moving {decline['change']:,.2f} to {decline['end_value']:,.2f}."
        )
        return {
            "tool": "detect_trend_periods",
            "metric": data.get("value_col"),
            "summary": summary,
            "details": decline,
            "limitations": ["Only consecutive monthly periods are compared at this phase."],
        }

    @staticmethod
    def _observe_contribution(data: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        contributions = data.get("contributions") or []
        if not contributions:
            return None
        top = contributions[0]
        dimension = data.get("dimension")
        metric = data.get("metric")
        if data.get("basis") == "period_comparison":
            window = data.get("window", {})
            summary = (
                f"Between {window.get('start')} and {window.get('end')}, {top['group']} was the largest "
                f"contributor to the change in {metric} ({top['change']:,.2f}, {top['contribution_pct']:.1f}% of the total)."
            )
        else:
            summary = (
                f"{top['group']} accounts for {top['contribution_pct']:.1f}% of total {metric} by {dimension}."
            )
        return {
            "tool": "contribution_analysis",
            "dimension": dimension,
            "metric": metric,
            "summary": summary,
            "details": top,
            "limitations": ["Contributions are computed from grouped sums and describe association, not cause."],
        }

    @staticmethod
    def _observe_missingness(data: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        affected = data.get("affected_value")
        present = data.get("present_value")
        if affected is None or present is None:
            return None
        difference = data.get("difference")
        difference_pct = data.get("difference_pct")
        pct_text = f" ({difference_pct:+.1f}%)" if difference_pct is not None else ""
        summary = (
            f"When {data.get('column')} is missing, {data.get('metric')} {data.get('aggregation')} is "
            f"{affected:,.2f} versus {present:,.2f} when present "
            f"({difference:,.2f}{pct_text} across {data.get('affected_rows', 0):,} rows)."
        )
        return {
            "tool": "missingness_impact",
            "metric": data.get("metric"),
            "summary": summary,
            "details": data,
            "limitations": ["This is a comparison of observed groups and does not establish causation."],
        }

    @staticmethod
    def _observe_quality(data: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        issues = data.get("issues") or []
        if not issues:
            return None
        return {
            "tool": "quality_check",
            "summary": f"The quality scan found {len(issues)} issue group(s) to investigate.",
            "details": {"issue_count": len(issues)},
            "limitations": [],
        }

    @staticmethod
    def _observe_grouping(data: Dict[str, Any], arguments: Dict[str, Any], metadata: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        if not data:
            return None
        ordered = list(data.items())
        top_group, top_value = ordered[0]
        try:
            total = sum(float(value) for _, value in ordered)
        except (TypeError, ValueError):
            total = 0.0
        share = (float(top_value) / total * 100) if total else 0.0
        dimension = arguments.get("category_col") or metadata.get("dimension")
        metric = arguments.get("value_col") or metadata.get("metric")
        summary = (
            f"By {dimension}, the largest observed group was {top_group} with "
            f"{float(top_value):,.2f} of {metric} ({share:.1f}% of the total)."
        )
        return {
            "tool": "aggregate_by_category",
            "dimension": dimension,
            "metric": metric,
            "summary": summary,
            "details": {
                "top_group": top_group,
                "top_value": float(top_value),
                "total": total,
                "share_pct": share,
                "groups": len(ordered),
            },
            "limitations": ["Group totals are descriptive and do not establish causation."],
        }

    @staticmethod
    def _observe_correlation(data: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        pairs = data.get("pairs") or []
        if not pairs:
            return None
        pair = pairs[0]
        summary = (
            f"{pair['left']} and {pair['right']} show a {pair['direction']} "
            f"correlation (r={pair['r']:.2f})."
        )
        return {
            "tool": "correlation_analysis",
            "summary": summary,
            "details": {"left": pair["left"], "right": pair["right"], "r": pair["r"], "direction": pair["direction"]},
            "limitations": ["Correlation describes co-movement and does not establish causation."],
        }

    @staticmethod
    def _generic_evidence(result: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "tool": result.get("tool"),
            "summary": f"{result.get('tool')} completed with a structured result.",
            "details": {},
            "limitations": [],
        }

    @staticmethod
    def _single_answer(result: Dict[str, Any]) -> str:
        if result.get("status") != "success":
            return (result.get("errors") or ["The request could not be answered."])[0]
        tool = result.get("tool")
        data = result.get("data", {}) or {}
        if tool == "aggregate_by_category" and data:
            winner, value = next(iter(data.items()))
            return f"{winner} has the highest aggregated value ({float(value):,.2f})."
        if tool == "aggregate_metric":
            return f"The {result.get('metadata', {}).get('aggregation')} value is {float(data.get('value', 0.0)):,.2f}."
        if tool == "profile_dataset":
            return f"The dataset contains {data.get('rows', 0):,} rows across {data.get('columns', 0):,} columns."
        if tool == "quality_check":
            return f"The quality scan found {len(data.get('issues', []))} issue(s)."
        return "Analysis completed."

    @staticmethod
    def _synthesize(plan: AnalysisPlan, steps: List[Dict[str, Any]], evidence: List[Dict[str, Any]], withheld=None) -> str:
        withheld = set(withheld or [])
        usable = [item for index, item in enumerate(evidence) if index not in withheld]
        if not usable:
            return "The agent could not assemble sufficient evidence to answer the goal."

        def first(tool: str) -> Optional[Dict[str, Any]]:
            return next((item for index, item in enumerate(evidence) if item["tool"] == tool and index not in withheld), None)

        sentences: List[str] = []
        trend = first("detect_trend_periods")
        if trend is not None:
            sentences.append(trend["summary"])
        series = first("time_series_analysis")
        if series is not None:
            sentences.append(series["summary"])
        contribution = first("contribution_analysis")
        if contribution is not None:
            sentences.append(contribution["summary"])
        missingness = first("missingness_impact")
        if missingness is not None:
            sentences.append(missingness["summary"])
        for grouping in [item for index, item in enumerate(evidence) if item["tool"] == "aggregate_by_category" and index not in withheld][:2]:
            sentences.append(grouping["summary"])
        correlation = first("correlation_analysis")
        if correlation is not None:
            sentences.append("Relationship check: " + correlation["summary"])

        metric = plan.metric or "the metric"
        sentences.append(
            f"These are observational associations for {metric}; the analysis does not establish causation."
        )
        return " ".join(sentences)

    @staticmethod
    def _limitations(plan: AnalysisPlan, steps: List[Dict[str, Any]], skipped: List[str]) -> List[str]:
        limitations = [
            "Observational analysis; associations do not establish causation.",
            f"Bounded to {len(steps) - len(skipped)} executed tool call(s) within the configured step and time limits.",
        ]
        failed = [step["tool"] for step in steps if step["status"] not in {"success", "skipped"}]
        if failed:
            limitations.append("Steps that did not complete: " + ", ".join(failed) + ".")
        if skipped:
            limitations.append("Steps skipped as not applicable: " + ", ".join(skipped) + ".")
        if plan.kind == "diagnostic":
            limitations.append("Root-cause attribution is deferred to the dedicated RCA phase.")
        return limitations
