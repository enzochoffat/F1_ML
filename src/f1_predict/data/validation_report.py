"""DATA-007 — Validation report structures.

Structured validation results for data quality checks.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any


class ValidationSeverity(StrEnum):
    """Severity level of a validation issue."""

    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"


class ValidationCategory(StrEnum):
    """Category of validation check."""

    SCHEMA = "SCHEMA"
    TYPES = "TYPES"
    MISSING = "MISSING"
    DUPLICATES = "DUPLICATES"
    TEMPORAL = "TEMPORAL"
    DRIVER_TEAM = "DRIVER_TEAM"
    SESSION = "SESSION"


class MissingValueStrategy(StrEnum):
    """Strategy for handling missing values."""

    REPORT_ONLY = "REPORT_ONLY"
    FAIL_FAST = "FAIL_FAST"
    IMPUTE_SESSION = "IMPUTE_SESSION"
    DROP_SESSION = "DROP_SESSION"


@dataclass(frozen=True)
class ValidationIssue:
    """A single validation issue found during data validation."""

    category: ValidationCategory
    severity: ValidationSeverity
    endpoint: str
    session_name: str | None
    driver_number: int | None
    message: str
    details: dict[str, Any] = field(default_factory=dict)

    def to_log_dict(self) -> dict[str, Any]:
        """Return a loggable dictionary representation."""
        return {
            "category": self.category.value,
            "severity": self.severity.value,
            "endpoint": self.endpoint,
            "session_name": self.session_name,
            "driver_number": self.driver_number,
            "message": self.message,
            "details": self.details,
        }


@dataclass(frozen=True)
class ValidationReport:
    """Complete validation report for a race."""

    race_id: str
    generated_at: datetime
    issues: tuple[ValidationIssue, ...]

    @property
    def has_errors(self) -> bool:
        """Return True if any ERROR severity issues exist."""
        return any(issue.severity == ValidationSeverity.ERROR for issue in self.issues)

    @property
    def has_warnings(self) -> bool:
        """Return True if any WARNING severity issues exist."""
        return any(issue.severity == ValidationSeverity.WARNING for issue in self.issues)

    @property
    def errors(self) -> tuple[ValidationIssue, ...]:
        """Return all ERROR severity issues."""
        return tuple(issue for issue in self.issues if issue.severity == ValidationSeverity.ERROR)

    @property
    def warnings(self) -> tuple[ValidationIssue, ...]:
        """Return all WARNING severity issues."""
        return tuple(issue for issue in self.issues if issue.severity == ValidationSeverity.WARNING)

    @property
    def infos(self) -> tuple[ValidationIssue, ...]:
        """Return all INFO severity issues."""
        return tuple(issue for issue in self.issues if issue.severity == ValidationSeverity.INFO)

    def issues_by_category(self, category: ValidationCategory) -> tuple[ValidationIssue, ...]:
        """Return all issues for a specific category."""
        return tuple(issue for issue in self.issues if issue.category == category)

    def issues_by_endpoint(self, endpoint: str) -> tuple[ValidationIssue, ...]:
        """Return all issues for a specific endpoint."""
        return tuple(issue for issue in self.issues if issue.endpoint == endpoint)

    def to_log_dict(self) -> dict[str, Any]:
        """Return a loggable dictionary representation."""
        return {
            "race_id": self.race_id,
            "generated_at": self.generated_at.isoformat(),
            "total_issues": len(self.issues),
            "n_errors": len(self.errors),
            "n_warnings": len(self.warnings),
            "n_infos": len(self.infos),
            "has_errors": self.has_errors,
            "categories": {
                cat.value: len(self.issues_by_category(cat)) for cat in ValidationCategory
            },
            "endpoints": {
                endpoint: len(self.issues_by_endpoint(endpoint))
                for endpoint in {i.endpoint for i in self.issues}
            },
            "issues": [issue.to_log_dict() for issue in self.issues],
        }

    @classmethod
    def empty(cls, race_id: str) -> ValidationReport:
        """Create an empty validation report."""
        return cls(
            race_id=race_id,
            generated_at=datetime.now(UTC),
            issues=(),
        )
