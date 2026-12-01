"""Compatibility imports for the portable diagnostic contract.

New consumers should import the model directly from aind_diagnostics.
Domain-specific conversion checks remain in plan_diagnostics.
"""

from aind_diagnostics import (
    DIAGNOSTIC_VERSION,
    Diagnostic,
    DiagnosticError,
    DiagnosticReport,
    Outcome,
    safe_value,
)

__all__ = [
    "DIAGNOSTIC_VERSION",
    "Diagnostic",
    "DiagnosticError",
    "DiagnosticReport",
    "Outcome",
    "safe_value",
]
