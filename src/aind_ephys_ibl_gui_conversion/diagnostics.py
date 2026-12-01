"""Portable failed expectations, independent of logging and execution hosts."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from typing import Any, Literal, cast

DIAGNOSTIC_VERSION = "1.0.0"
Outcome = Literal["failed", "unknown", "unsupported", "blocked"]


def safe_value(value: Any) -> Any:
    """Keep JSON portable and remove credentials from nested evidence."""
    if isinstance(value, str):
        return re.sub(r"(https?://[^\s?]+)\?[^\s]+", r"\1?[redacted]", value)
    if isinstance(value, dict):
        return {str(k): safe_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [safe_value(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


@dataclass(frozen=True)
class Diagnostic:
    """Explain one unmet expectation at its source, preserving the evidence."""

    code: str
    message: str
    expected: str
    observed: dict[str, Any]
    next_step: str
    subject: dict[str, Any] = field(default_factory=dict)
    evidence: tuple[dict[str, Any], ...] = ()
    outcome: Outcome = "failed"
    severity: Literal["error", "warning", "info"] = "error"
    caused_by: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Reject incomplete definitions before they become user messages."""
        if not all(
            isinstance(value, str) and value
            for value in (
                self.code,
                self.message,
                self.expected,
                self.next_step,
            )
        ):
            raise ValueError(
                "Diagnostics require a code, explanation and action"
            )
        if self.outcome not in {"failed", "unknown", "unsupported", "blocked"}:
            raise ValueError("Unknown diagnostic outcome")
        if self.severity not in {"error", "warning", "info"}:
            raise ValueError("Unknown diagnostic severity")
        if not isinstance(self.observed, dict) or not isinstance(
            self.subject, dict
        ):
            raise ValueError(
                "Diagnostics require structured observations and subjects"
            )
        for key in ("message", "expected", "observed", "next_step", "subject"):
            object.__setattr__(self, key, safe_value(getattr(self, key)))
        object.__setattr__(self, "evidence", tuple(safe_value(self.evidence)))
        object.__setattr__(self, "caused_by", tuple(self.caused_by))
        if any(
            not isinstance(cause, str) or not cause for cause in self.caused_by
        ):
            raise ValueError("Diagnostic causes must be IDs")

    @property
    def id(self) -> str:
        """Keep identity stable across transport and cause linking."""
        content = json.dumps(
            [self.code, self.subject, self.observed, self.evidence],
            sort_keys=True,
        )
        return hashlib.sha256(content.encode()).hexdigest()[:24]

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-compatible fields without dropping machine evidence."""
        return cast(
            dict[str, Any],
            json.loads(json.dumps(dict(id=self.id, **asdict(self)))),
        )


@dataclass(frozen=True)
class DiagnosticReport:
    """Carry root causes and independent progress facts across processes."""

    diagnostics: tuple[Diagnostic, ...]
    facts: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Reject missing causes and cycles before rendering."""
        by_id = {d.id: d for d in self.diagnostics}
        if len(by_id) != len(self.diagnostics):
            raise ValueError("Duplicate diagnostic IDs")
        visiting: set[str] = set()
        visited: set[str] = set()

        def visit(key: str) -> None:
            """Detect cycles in the causal graph."""
            if key in visiting:
                raise ValueError("Diagnostic cause cycle")
            if key in visited:
                return
            if key not in by_id:
                raise ValueError("Missing diagnostic cause")
            visiting.add(key)
            for cause in by_id[key].caused_by:
                visit(cause)
            visiting.remove(key)
            visited.add(key)

        for key in by_id:
            visit(key)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the contract and the library's explanation."""
        return dict(
            schema_version=DIAGNOSTIC_VERSION,
            diagnostics=[d.to_dict() for d in self.diagnostics],
            facts=safe_value(self.facts),
            summary=self.render(),
        )

    def render(self) -> str:
        """Group root causes while retaining every affected subject."""
        groups: dict[str, list[Diagnostic]] = defaultdict(list)
        for diagnostic in self.diagnostics:
            if diagnostic.caused_by:
                continue
            key = json.dumps(
                [
                    diagnostic.code,
                    diagnostic.message,
                    diagnostic.expected,
                    diagnostic.observed,
                    diagnostic.next_step,
                    diagnostic.outcome,
                    diagnostic.severity,
                ],
                sort_keys=True,
            )
            groups[key].append(diagnostic)
        lines = []
        priority = {"error": 0, "warning": 1, "info": 2}
        for entries in sorted(
            groups.values(), key=lambda items: priority[items[0].severity]
        ):
            first = entries[0]
            lines.append(f"{first.message} [{first.code}]")
            subjects = sorted({_subject(d.subject) for d in entries})
            lines.append(
                f"Affected ({len(subjects)}): " + "; ".join(subjects[:5])
            )
            if len(subjects) > 5:
                lines.append(
                    f"  and {len(subjects) - 5} more; see full diagnostics."
                )
            lines.append(f"Expected: {first.expected}")
            for key, value in first.observed.items():
                text = json.dumps(value, ensure_ascii=False)
                lines.append(
                    f"{key.replace('_', ' ').capitalize()}: {text[:800]}"
                )
            lines.append(f"Next step: {first.next_step}")
            lines.append("")
        text = "\n".join(lines).strip()
        if len(text) > 12000:
            text = (
                text[:11800].rsplit("\n", 1)[0]
                + "\nAdditional diagnoses are retained in the full report."
            )
        return text


def _subject(subject: dict[str, Any]) -> str:
    """Prefer authorable locations over internal inventory hashes."""
    location = "/".join(
        str(subject[k]) for k in ("recording", "collection") if subject.get(k)
    )
    location = (
        location
        or "/".join(
            str(subject[k]) for k in ("asset", "path") if subject.get(k)
        )
        or "run"
    )
    if subject.get("row") is not None:
        location += f" row {subject['row']}"
    if subject.get("column"):
        location += f" ({subject['column']})"
    if subject.get("layer"):
        location += f" layer {subject['layer']}"
    return location


class DiagnosticError(ValueError):
    """Stop execution while retaining a machine-readable diagnostic report."""

    def __init__(self, report: DiagnosticReport) -> None:
        """Keep the original report available to process-boundary handlers."""
        self.diagnostic_report = report.to_dict()
        super().__init__(report.render())
