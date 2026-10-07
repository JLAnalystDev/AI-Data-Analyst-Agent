from __future__ import annotations

from datetime import datetime
from typing import Any, Callable, Dict, List, Optional

import pandas as pd

from .agent import DataAgent
from .agent_loop import AgentLoop
from .anomaly import AnomalyEngine
from .evidence import EvidenceLedger, _statistics, dataset_id, new_run_id
from .forecast import ForecastEngine
from .insights import InsightEngine
from .planner import Planner
from logs.telemetry import TraceRecorder, default_trace_logger

ANOMALY_TERMS = (
    "anomal", "outlier", "abnormal", "irregular", "unusual value",
    "spike", "extreme value", "extreme values", "deviation", "deviating",
)

FORECAST_TERMS = (
    "forecast", "predict", "prediction", "predicted", "projection",
    "projecting", "projections", "future sales", "future value",
    "what will sales", "expect sales", "upcoming period",
)

DISCOVERY_TERMS = (
    "insight", "discover", "surprising", "surprise", "anomal",
    "interesting", "what stands out", "notable", "something i don't know",
    "anything unusual", "patterns of interest",
)


class ChatAnalyst:
    """Run DataAgent queries and turn deterministic results into evidence cards."""

    def __init__(
        self,
        agent: DataAgent | None = None,
        memory: Dict[str, Any] | None = None,
        recorder: TraceRecorder | None = None,
        run_saver: Callable[[Dict[str, Any]], None] | None = None,
    ) -> None:
        self.agent = agent or DataAgent()
        self.memory = memory if memory is not None else {}
        self.conversation_memory = self.memory
        self.recorder = recorder if recorder is not None else TraceRecorder(default_trace_logger())
        self.run_saver = run_saver

    def ask(self, df: pd.DataFrame, question: str, conversation: List[Dict[str, Any]] | None = None) -> Dict[str, Any]:
        """Answer one question while retaining a bounded conversational context."""
        if not question.strip():
            return self._error("Please enter a question about the dataset.")

        dataset_identifier = dataset_id(df)
        context = self._context_for_question(question, conversation or [])
        effective_question = f"{question}\n{context}" if context else question
        try:
            result = self.agent.run_query(df, effective_question)
        except Exception as exc:
            self.recorder.request(dataset_id=dataset_identifier, goal=question, route="single", status="error")
            return self._error(f"The analysis could not be completed: {exc}")

        if result.get("status") != "success":
            self.recorder.request(dataset_id=dataset_identifier, goal=question, route="single", tool=result.get("tool"), status="error")
            return self._error((result.get("errors") or ["Unable to answer because the required evidence is unavailable."])[0], result)
        response = {
            "question": question,
            "timestamp": datetime.now().astimezone().isoformat(),
            "answer": self._answer(result, question),
            "evidence": self._evidence(result),
            "interpretation": self._interpretation(result),
            "next_action": "Ask a follow-up question to explore the result further.",
            "confidence": "High" if result.get("data") else "Low",
            "trace": {
                "tool": result.get("tool"),
                "status": result.get("status"),
                "execution_time": result.get("metadata", {}).get("execution_time", 0.0),
                "records": self._record_count(result),
                "reasoning": self._reasoning(result.get("tool")),
            },
        }
        self._update_memory(question, result)
        response.update(self._single_provenance(df, result))
        self.recorder.request(dataset_id=dataset_identifier, goal=question, route="single", tool=result.get("tool"), status="success", run_id=response.get("run_id"))
        self._persist_run(self._single_run_record(question, result, response))
        return response

    @staticmethod
    def _single_run_record(question: str, result: Dict[str, Any], response: Dict[str, Any]) -> Dict[str, Any]:
        metadata = result.get("metadata", {}) or {}
        return {
            "run_id": response.get("run_id"),
            "dataset_id": response.get("dataset_id"),
            "goal": question,
            "status": result.get("status", "success"),
            "kind": "single",
            "plan": {
                "kind": "single",
                "steps": [
                    {
                        "step_id": "single",
                        "tool": result.get("tool"),
                        "rationale": "Routed directly to the closest deterministic tool.",
                    }
                ],
            },
            "steps": [
                {
                    "index": 1,
                    "step_id": "single",
                    "tool": result.get("tool"),
                    "arguments": result.get("metadata") or {},
                    "rationale": "Routed directly to the closest deterministic tool.",
                    "status": result.get("status", "success"),
                    "execution_time": float(metadata.get("execution_time", 0.0)),
                    "errors": list(result.get("errors", [])),
                }
            ],
            "evidence_ledger": response.get("evidence_ledger", []),
        }

    @staticmethod
    def _single_provenance(df: pd.DataFrame, result: Dict[str, Any]) -> Dict[str, Any]:
        run_identifier = new_run_id()
        dataset_identifier = dataset_id(df)
        metadata = result.get("metadata", {}) or {}
        data = result.get("data", {}) or {}
        parameters = {
            key: value
            for key, value in metadata.items()
            if key not in ("intent", "source", "execution_time", "validation")
        }
        columns = [
            metadata[key]
            for key in ("metric", "dimension", "metric_col")
            if metadata.get(key) and metadata.get(key) in df.columns
        ]
        ledger = EvidenceLedger(dataset_id=dataset_identifier, run_id=run_identifier)
        ledger.record(
            claim="Single-step deterministic answer.",
            tool=result.get("tool"),
            parameters=parameters,
            columns=columns,
            rows_analyzed=int(metadata.get("records_analyzed") or len(df)),
            result=data,
            statistics=_statistics(result.get("tool"), data),
            timestamp=datetime.now().astimezone().isoformat(),
            limitations=[],
            step_id="single",
        )
        return {"run_id": run_identifier, "dataset_id": dataset_identifier, "evidence_ledger": ledger.as_dicts()}

    def ask_goal(self, df: pd.DataFrame, question: str, conversation: List[Dict[str, Any]] | None = None) -> Dict[str, Any]:
        """Answer diagnostic goals through the bounded agent loop.

        Non-diagnostic questions fall back to the existing single-step ``ask``
        path, so behavior is unchanged unless the goal is genuinely multi-step.
        """
        if not question.strip():
            return self._error("Please enter a question about the dataset.")

        dataset_identifier = dataset_id(df)
        lowered = question.lower()
        route, routed_tool = "single", None
        if any(term in lowered for term in ANOMALY_TERMS):
            route, routed_tool = "anomaly", "anomaly_detection"
        elif any(term in lowered for term in FORECAST_TERMS):
            route, routed_tool = "forecast", "forecast_analysis"
        elif any(term in lowered for term in DISCOVERY_TERMS):
            route, routed_tool = "insight", "insight_discovery"
        self.recorder.request(dataset_id=dataset_identifier, goal=question, route=route, tool=routed_tool)

        if route == "anomaly":
            return self._card_from_anomalies(df, question)
        if route == "forecast":
            return self._card_from_forecast(df, question)
        if route == "insight":
            return self._card_from_insights(df, question)

        if Planner(agent=self.agent).plan(df, question).kind == "single":
            return self.ask(df, question, conversation)

        run = AgentLoop(data_agent=self.agent, recorder=self.recorder).run(df, question)
        return self._card_from_run(question, run)

    def _card_from_anomalies(self, df: pd.DataFrame, question: str) -> Dict[str, Any]:
        result = AnomalyEngine().detect(df)
        findings = result["findings"]
        if not findings:
            return {
                "question": question,
                "timestamp": datetime.now().astimezone().isoformat(),
                "answer": result["summary"],
                "evidence": "No observations exceeded the anomaly thresholds for the applied methods.",
                "interpretation": "An absence of detected anomalies does not prove the data is error-free; each method has defined limitations.",
                "next_action": "Ask a follow-up such as a quality check, correlation, or trend question to explore further.",
                "confidence": "Medium",
                "trace": {
                    "tool": "anomaly_detection",
                    "status": result["status"],
                    "execution_time": 0.0,
                    "records": 0,
                    "reasoning": "Detected an anomaly question; applied deterministic anomaly detection and found no threshold-crossing observations.",
                },
                "plan": [],
                "validation": {},
                "findings": findings,
                "anomaly_vs_error": result["anomaly_vs_error"],
                "method_explanations": result["method_explanations"],
                "run_id": result["run_id"],
                "dataset_id": result["dataset_id"],
                "evidence_ledger": result["evidence_ledger"],
                "limitations": list(result["limitations"]),
            }
        answer = "\n".join(f"{index}. {finding['explanation']}" for index, finding in enumerate(findings, start=1))
        confidence = "High" if any(finding["severity"] == "high" for finding in findings) else "Medium"
        return {
            "question": question,
            "timestamp": datetime.now().astimezone().isoformat(),
            "answer": answer,
            "evidence": result["summary"],
            "interpretation": "Flagged observations deviate from a deterministic reference distribution; they may be legitimate and are not asserted to be errors.",
            "next_action": "Ask a follow-up about any flagged column, value, or time period to inspect it in depth.",
            "confidence": confidence,
            "trace": {
                "tool": "anomaly_detection",
                "status": result["status"],
                "execution_time": 0.0,
                "records": len(findings),
                "reasoning": "Detected an anomaly question; applied deterministic anomaly detection and ranked the flagged observations.",
            },
            "plan": [],
            "validation": {},
            "findings": findings,
            "anomaly_vs_error": result["anomaly_vs_error"],
            "method_explanations": result["method_explanations"],
            "run_id": result["run_id"],
            "dataset_id": result["dataset_id"],
            "evidence_ledger": result["evidence_ledger"],
            "limitations": list(result["limitations"]),
        }

    def _card_from_forecast(self, df: pd.DataFrame, question: str) -> Dict[str, Any]:
        result = ForecastEngine().forecast(df)
        forecast = result["forecast"]
        if not forecast:
            return {
                "question": question,
                "timestamp": datetime.now().astimezone().isoformat(),
                "answer": result["summary"],
                "evidence": "No forecast could be produced from the available history.",
                "interpretation": "Forecasting requires an ordered numeric series long enough to fit a baseline and validate it.",
                "next_action": "Ask a follow-up on a value column with a date column, or explore trends and correlations.",
                "confidence": "Low",
                "trace": {
                    "tool": "forecast_analysis",
                    "status": result["status"],
                    "execution_time": 0.0,
                    "records": 0,
                    "reasoning": "Detected a forecasting question; no forecast points could be generated.",
                },
                "plan": [],
                "validation": result["validation"],
                "forecast": forecast,
                "best_model": result["best_model"],
                "time_checks": result["time_checks"],
                "missing_periods": result["missing_periods"],
                "uncertainty": result["uncertainty"],
                "run_id": result["run_id"],
                "dataset_id": result["dataset_id"],
                "evidence_ledger": result["evidence_ledger"],
                "limitations": list(result["limitations"]),
            }
        confidence = "High" if result["validation"]["origins"] > 0 else "Medium"
        return {
            "question": question,
            "timestamp": datetime.now().astimezone().isoformat(),
            "answer": result["summary"],
            "evidence": result["validation"]["note"],
            "interpretation": "Forecasts extend observed patterns with strong deterministic baselines; intervals reflect backtested uncertainty, not guarantees.",
            "next_action": "Ask a follow-up about the best baseline, a specific interval, or the trend checks to understand the forecast.",
            "confidence": confidence,
            "trace": {
                "tool": "forecast_analysis",
                "status": result["status"],
                "execution_time": 0.0,
                "records": len(forecast),
                "reasoning": "Detected a forecasting question; validated the time series, backtested baselines, and produced interval forecasts.",
            },
            "plan": [],
            "validation": result["validation"],
            "forecast": forecast,
            "best_model": result["best_model"],
            "model_selection": result["model_selection"],
            "time_checks": result["time_checks"],
            "missing_periods": result["missing_periods"],
            "gap_count": result["gap_count"],
            "filled_missing": result["filled_missing"],
            "baselines": result["baselines"],
            "uncertainty": result["uncertainty"],
            "run_id": result["run_id"],
            "dataset_id": result["dataset_id"],
            "evidence_ledger": result["evidence_ledger"],
            "limitations": list(result["limitations"]),
        }

    def _card_from_insights(self, df: pd.DataFrame, question: str) -> Dict[str, Any]:
        result = InsightEngine().discover(df)
        insights = result["insights"]
        if not insights:
            return self._error("No evidence-backed insights met the ranking threshold for this dataset.")
        self._persist_run(self._insight_run_record(question, result), insights=insights)
        answer = "\n".join(f"{insight['rank']}. {insight['finding']}" for insight in insights)
        top_confidence = insights[0]["factors"].get("confidence", 0.0)
        confidence = "High" if top_confidence >= 0.7 else ("Medium" if top_confidence >= 0.45 else "Low")
        return {
            "question": question,
            "timestamp": datetime.now().astimezone().isoformat(),
            "answer": answer,
            "evidence": result["summary"],
            "interpretation": "Insights are ranked by evidence-based factors; a higher rank is a stronger observed pattern, not a confirmed business cause.",
            "next_action": "Ask a follow-up about any ranked insight, dimension, or period to explore it in depth.",
            "confidence": confidence,
            "trace": {
                "tool": "insight_discovery",
                "status": result["status"],
                "execution_time": 0.0,
                "records": len(insights),
                "reasoning": "Detected an autonomous discovery request; scanned the dataset across insight classes and ranked the evidence-backed findings.",
            },
            "plan": [],
            "validation": {},
            "insights": insights,
            "ranking_factors": result["ranking_factors"],
            "run_id": result["run_id"],
            "dataset_id": result["dataset_id"],
            "evidence_ledger": result["evidence_ledger"],
            "limitations": list(result["limitations"]),
        }

    def _card_from_run(self, question: str, run: Dict[str, Any]) -> Dict[str, Any]:
        self._persist_run(run)
        evidence = " ".join(item.get("summary", "") for item in run.get("evidence", [])) or "No supporting evidence was returned."
        metadata = run.get("metadata", {})
        plan_steps = run.get("plan", {}).get("steps", [])
        validation = run.get("validation", {}) or {}
        issues = validation.get("issues", []) or []
        revised = bool(validation.get("revised"))
        if run.get("status") != "success":
            confidence = "Low"
        elif revised or issues:
            confidence = "Medium"
        else:
            confidence = "High"
        limitations = list(run.get("limitations", []))
        limitations.extend(issue.get("message", "") for issue in issues if issue.get("message"))
        rca = run.get("rca")
        if rca and rca.get("summary"):
            interpretation = rca["summary"]
        elif revised:
            interpretation = "The evidence did not fully reconcile, so the interpretation was revised and is provisional."
        else:
            interpretation = "The agent planned and executed a bounded multi-step analysis; findings are observational associations."
        return {
            "question": question,
            "timestamp": datetime.now().astimezone().isoformat(),
            "answer": run.get("answer", ""),
            "evidence": evidence,
            "interpretation": interpretation,
            "next_action": "Review the execution trace, then ask a follow-up about a specific dimension or period.",
            "confidence": confidence,
            "trace": {
                "tool": "agent_loop",
                "status": run.get("status", "error"),
                "execution_time": float(metadata.get("elapsed", 0.0)),
                "records": len(run.get("evidence", [])),
                "reasoning": f"Planned {len(plan_steps)} step(s); executed {metadata.get('steps_executed', 0)} within the step and time limits.",
            },
            "plan": [
                {"tool": step.get("tool"), "rationale": step.get("rationale")} for step in plan_steps
            ],
            "validation": validation,
            "rca": rca,
            "run_id": run.get("run_id"),
            "dataset_id": run.get("dataset_id"),
            "evidence_ledger": run.get("evidence_ledger", []),
            "limitations": limitations,
        }

    def _persist_run(self, run: Dict[str, Any], insights: List[Dict[str, Any]] | None = None) -> None:
        """Persist a completed run through the optional injection point without raising."""
        if self.run_saver is None:
            return
        try:
            self.run_saver(run, insights=insights)
        except Exception:
            pass

    @staticmethod
    def _insight_run_record(question: str, result: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "run_id": result.get("run_id"),
            "dataset_id": result.get("dataset_id"),
            "goal": question,
            "status": result.get("status", "success"),
            "kind": "insight",
            "plan": None,
            "steps": [],
            "evidence_ledger": result.get("evidence_ledger", []),
            "metadata": {"tool": "insight_discovery"},
        }

    def _context_for_question(self, question: str, conversation: List[Dict[str, Any]]) -> str:
        """Resolve only the prior context required by the current question."""
        lowered = question.lower()
        aggregation_words = ("average", "mean", "total", "sum", "maximum", "minimum", "median", "count")
        grouping_words = ("by", "group", "highest", "lowest", "top", "best", "worst", "higher", "compare", "across")
        has_aggregation = any(word in lowered for word in aggregation_words)
        has_grouping_request = any(word in lowered for word in grouping_words)
        has_metric = self.agent._requested_metric(lowered) is not None
        has_dimension = self.agent._requested_dimension(lowered) is not None

        if has_aggregation and not has_grouping_request and not has_dimension:
            if not has_metric and self.memory.get("last_metric"):
                return f"{self.memory['last_metric']}"
            return ""

        if has_grouping_request and self.memory:
            prior_dimension = self.memory.get("last_dimension")
            prior_metric = self.memory.get("last_metric")
            parts = [value for value in (prior_dimension, prior_metric) if value and value.lower() not in lowered]
            if parts:
                return "Resolved context: " + " ".join(parts)

        return self._context_prompt(conversation)

    def _context_prompt(self, conversation: List[Dict[str, Any]]) -> str:
        recent = conversation[-6:]
        parts = []
        if recent:
            parts.append("Conversation context: " + " | ".join(f"Q: {item.get('question', '')} A: {item.get('answer', '')}" for item in recent))
        if self.conversation_memory:
            parts.append("Resolved context: " + "; ".join(f"{key}={value}" for key, value in self.conversation_memory.items() if key != "last_result"))
        return "\n".join(parts)

    @staticmethod
    def _answer(result: Dict[str, Any], question: str) -> str:
        tool = result.get("tool")
        data = result.get("data", {})
        if tool == "aggregate_by_category" and data:
            winner, value = next(iter(data.items()))
            if "higher" in question.lower() and len(data) > 1:
                second_value = list(data.values())[1]
                return f"{winner} is {value - second_value:,.2f} higher than the second-ranked {result['metadata']['dimension']}."
            return f"{winner} has the highest total {result['metadata']['metric']} ({value:,.2f}) across {result['metadata']['dimension']} groups."
        if tool == "aggregate_metric":
            return f"The {result['metadata']['aggregation']} {result['metadata']['metric']} is {data.get('value', 0):,.2f}."
        if tool == "profile_dataset":
            return f"The dataset contains {data.get('rows', 0):,} rows across {data.get('columns', 0):,} columns."
        if tool == "quality_check":
            return f"The quality scan found {len(data.get('issues', []))} issue(s)."
        if tool == "correlation_analysis":
            if data.get("pairs"):
                pair = data["pairs"][0]
                strength = "strongly " if pair["strong"] else ""
                return f"{pair['left']} and {pair['right']} show a {strength}{pair['direction']} correlation (r = {pair['r']:.2f})."
            return "No numeric relationships were available for correlation analysis."
        if tool == "inferential_analysis":
            finding = (data.get("findings") or [{}])[0]
            return finding.get("interpretation", "The inferential analysis completed without a reportable finding.")
        if tool == "time_series_analysis":
            return "The time-series summary was calculated from the available date and numeric columns."
        return f"Analysis completed for: {question}"

    @staticmethod
    def _evidence(result: Dict[str, Any]) -> str:
        data = result.get("data", {})
        if result.get("tool") == "aggregate_by_category" and data:
            winner, value = next(iter(data.items()))
            metadata = result.get("metadata", {})
            return (
                f"Dimension: {metadata.get('dimension')}; Metric: {metadata.get('metric')}; "
                f"Aggregation: {str(metadata.get('aggregation', 'sum')).upper()}; Groups analyzed: {metadata.get('groups_analyzed', len(data))}; "
                f"Top group: {winner}; Total: {value:,.2f}."
            )
        if result.get("tool") == "profile_dataset":
            return f"Columns: {', '.join(data.get('column_names', []))}."
        if result.get("tool") == "quality_check":
            return "; ".join(issue.get("message", "") for issue in data.get("issues", [])) or "No quality issues detected."
        if result.get("tool") == "aggregate_metric":
            metadata = result.get("metadata", {})
            return f"Metric: {metadata.get('metric')}; Aggregation: {str(metadata.get('aggregation', '')).title()}; Records analyzed: {metadata.get('records_analyzed', 0):,}."
        if result.get("tool") == "correlation_analysis":
            pair = (data.get("pairs") or [{}])[0]
            return f"Pearson Correlation = {pair.get('r', 0):.2f}; variables analyzed: {len(result.get('metadata', {}).get('numeric_columns', []))}."
        if result.get("tool") == "inferential_analysis":
            finding = (data.get("findings") or [{}])[0]
            return f"Test: {finding.get('test', 'Inferential analysis')}; {finding.get('interpretation', '')}"
        return str(data.get("interpretation", "Results were computed from the uploaded dataset."))

    @staticmethod
    def _interpretation(result: Dict[str, Any]) -> str:
        if result.get("tool") == "quality_check":
            return "Use the quality findings to decide whether cleaning is needed before reporting."
        if result.get("tool") == "inferential_analysis":
            return "A significant result indicates evidence of group differences, not causation."
        if result.get("tool") == "correlation_analysis":
            return "Correlation describes co-movement and does not establish causation."
        return "This finding is descriptive and reflects only the uploaded data."

    @staticmethod
    def _record_count(result: Dict[str, Any]) -> int:
        data = result.get("data", {})
        if result.get("tool") == "aggregate_by_category":
            return int(result.get("metadata", {}).get("groups_analyzed", len(data)))
        if result.get("tool") == "profile_dataset":
            return int(data.get("rows", 0))
        return len(data) if isinstance(data, dict) else 0

    @staticmethod
    def _reasoning(tool: str | None) -> str:
        return {
            "profile_dataset": "Detected a descriptive dataset question.",
            "quality_check": "Detected a data quality question.",
            "aggregate_by_category": "Detected a ranking or aggregation query.",
            "aggregate_metric": "Detected a single-metric aggregation query.",
            "describe_statistics": "Detected a descriptive statistics query.",
            "correlation_analysis": "Detected a relationship query between numeric variables.",
            "inferential_analysis": "Detected a significance or group comparison query.",
            "time_series_analysis": "Detected a time-based trend query.",
        }.get(tool, "Selected the closest available analytical tool.")

    @staticmethod
    def _error(message: str, result: Dict[str, Any] | None = None) -> Dict[str, Any]:
        return {
            "question": "",
            "timestamp": datetime.now().astimezone().isoformat(),
            "answer": message,
            "evidence": "No supporting evidence was returned.",
            "interpretation": "Try rephrasing the question using a column or measure present in the dataset.",
            "next_action": "Review the dataset columns and ask a more specific question.",
            "confidence": "Low",
            "trace": {"tool": (result or {}).get("tool"), "status": "error", "execution_time": 0.0, "records": 0, "reasoning": "The request could not be routed safely."},
        }
    def _update_memory(self, question: str, result: Dict[str, Any]) -> None:
        metadata = result.get("metadata", {})
        self.memory.update({
            "last_question": question,
            "last_intent": metadata.get("intent"),
            "last_analysis": result.get("tool"),
            "last_result": result.get("data"),
        })
        if result.get("tool") == "aggregate_by_category" and result.get("data"):
            self.memory.update({
                "last_dimension": metadata.get("dimension"),
                "last_metric": metadata.get("metric"),
                "last_aggregation": metadata.get("aggregation"),
                "last_entity": next(iter(result["data"])),
            })
        elif result.get("tool") == "aggregate_metric":
            self.memory.update({
                "last_dimension": None,
                "last_metric": metadata.get("metric"),
                "last_aggregation": metadata.get("aggregation"),
                "last_entity": None,
            })