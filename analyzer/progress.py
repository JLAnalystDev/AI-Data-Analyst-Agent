from __future__ import annotations

from dataclasses import dataclass, field
from time import monotonic
from typing import Any


@dataclass
class AnalysisProgress:
    """Render truthful progress updates for the synchronous analysis pipeline."""

    progress_bar: Any
    status_text: Any
    details_text: Any
    total_steps: int = 7
    started_at: float = field(default_factory=monotonic)

    def update(self, value: float, message: str, step: int, details: str = "") -> None:
        self.progress_bar.progress(value, text=f"Analyzing dataset... {value:.0%}")
        self.status_text.markdown(f"**{message}**")
        elapsed = monotonic() - self.started_at
        detail_text = f"Step {step} of {self.total_steps}  |  Elapsed: {elapsed:.1f}s"
        if details:
            detail_text = f"{detail_text}  |  {details}"
        self.details_text.caption(detail_text)

    def complete(self, message: str = "Analysis complete!") -> None:
        elapsed = monotonic() - self.started_at
        self.progress_bar.progress(1.0, text="Analyzing dataset... 100%")
        self.status_text.success(f"✅ {message}")
        self.details_text.caption(f"Completed in {elapsed:.1f}s")

    def fail(self, error: Exception, step: int, message: str = "Analysis failed") -> None:
        elapsed = monotonic() - self.started_at
        self.status_text.error(f"❌ {message}")
        self.details_text.caption(f"Progress stopped at step {step} of {self.total_steps}  |  Elapsed: {elapsed:.1f}s")
        self.details_text.error(f"Error: {error}")