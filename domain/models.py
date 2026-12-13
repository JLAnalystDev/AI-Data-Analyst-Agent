from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional


def _require_non_empty(value: str, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string.")
    return value.strip()


@dataclass
class AnalysisResult:
    profile: Dict[str, Any]
    issues: List[Dict[str, Any]] = field(default_factory=list)
    stats: Dict[str, Any] = field(default_factory=dict)
    charts: List[Dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not isinstance(self.profile, dict):
            raise TypeError("profile must be a dictionary.")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class Dataset:
    name: str
    rows: int
    columns: int
    column_names: List[str]
    file_type: str = "csv"
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.name = _require_non_empty(self.name, "name")
        if self.rows < 0:
            raise ValueError("rows must be non-negative.")
        if self.columns < 0:
            raise ValueError("columns must be non-negative.")
        if not isinstance(self.column_names, list):
            raise TypeError("column_names must be a list.")
        if self.columns != len(self.column_names):
            raise ValueError("columns and column_names length must match.")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class AnalysisRequest:
    user_question: str
    dataset_name: str
    requested_metrics: List[str] = field(default_factory=list)
    grouping_dimensions: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.user_question = _require_non_empty(self.user_question, "user_question")
        self.dataset_name = _require_non_empty(self.dataset_name, "dataset_name")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ToolCall:
    name: str
    arguments: Dict[str, Any]
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.name = _require_non_empty(self.name, "name")
        if not isinstance(self.arguments, dict):
            raise TypeError("arguments must be a dictionary.")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ToolResult:
    status: str
    tool_name: str
    result: Dict[str, Any]
    metadata: Dict[str, Any] = field(default_factory=dict)
    errors: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.status = self.status.lower()
        self.tool_name = _require_non_empty(self.tool_name, "tool_name")
        if not isinstance(self.result, dict):
            raise TypeError("result must be a dictionary.")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class Evidence:
    source: str
    metric: str
    rows: int
    summary: str
    limitations: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.source = _require_non_empty(self.source, "source")
        self.metric = _require_non_empty(self.metric, "metric")
        self.summary = _require_non_empty(self.summary, "summary")
        if self.rows < 0:
            raise ValueError("rows must be non-negative.")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class StatisticalFinding:
    test: str
    interpretation: str
    evidence: List[Evidence]
    p_value: Optional[float] = None
    effect_size: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.test = _require_non_empty(self.test, "test")
        self.interpretation = _require_non_empty(self.interpretation, "interpretation")
        if not isinstance(self.evidence, list):
            raise TypeError("evidence must be a list.")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class Insight:
    title: str
    finding: str
    evidence: List[Evidence]
    confidence: float = 0.0
    recommendation: str = "Review the evidence and validate assumptions before acting."

    def __post_init__(self) -> None:
        self.title = _require_non_empty(self.title, "title")
        self.finding = _require_non_empty(self.finding, "finding")
        if not isinstance(self.evidence, list):
            raise TypeError("evidence must be a list.")
        if not 0.0 <= float(self.confidence) <= 1.0:
            raise ValueError("confidence must be between 0.0 and 1.0.")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class AnalysisRun:
    run_id: str
    dataset_name: str
    insights: List[Insight]
    evidence: List[Evidence]
    created_at: str = field(default_factory=lambda: datetime.now().astimezone().isoformat())
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.run_id = _require_non_empty(self.run_id, "run_id")
        self.dataset_name = _require_non_empty(self.dataset_name, "dataset_name")
        if not isinstance(self.insights, list):
            raise TypeError("insights must be a list.")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class AnalysisProject:
    name: str
    filename: str
    created_at: str
    rows: int
    columns: int
    status: str = "complete"
    profile: Dict[str, Any] = field(default_factory=dict)
    issues: List[Dict[str, Any]] = field(default_factory=list)
    issue_details: List[Dict[str, Any]] = field(default_factory=list)
    stats: Dict[str, Any] = field(default_factory=dict)
    charts: List[Dict[str, Any]] = field(default_factory=list)
    insights: str = ""

    def __post_init__(self) -> None:
        self.name = _require_non_empty(self.name, "name")
        self.filename = _require_non_empty(self.filename, "filename")
        if self.rows < 0:
            raise ValueError("rows must be non-negative.")
        if self.columns < 0:
            raise ValueError("columns must be non-negative.")

    @classmethod
    def from_uploaded_file(cls, filename: str, df, analysis: AnalysisResult, insights: str) -> "AnalysisProject":
        return cls(
            name=filename,
            filename=filename,
            created_at=datetime.now().astimezone().isoformat(),
            rows=len(df),
            columns=len(df.columns),
            status="complete",
            profile=analysis.profile,
            issues=analysis.issues,
            stats=analysis.stats,
            charts=analysis.charts,
            insights=insights,
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class Report:
    title: str
    dataset_name: str
    profile: Dict[str, Any]
    quality: Dict[str, Any]
    statistics: Dict[str, Any]
    insights: List[Insight] | List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.title = _require_non_empty(self.title, "title")
        self.dataset_name = _require_non_empty(self.dataset_name, "dataset_name")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
