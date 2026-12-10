"""Reusable schema validation, row rejection tracking, and quality reporting."""

from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import Decimal
import json
from pathlib import Path
from typing import Any

import pandas as pd


@dataclass
class QualityCheckResult:
    """Outcome of a single data quality assertion."""

    check_name: str
    passed: bool
    affected_records: int
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "check_name": self.check_name,
            "passed": self.passed,
            "affected_records": self.affected_records,
            "details": self.details,
        }


def validate_required_columns(
    df: pd.DataFrame,
    required_columns: list[str],
    dataset_label: str,
) -> QualityCheckResult:
    """Verify all expected columns exist in the DataFrame; raise ValueError if missing."""
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise ValueError(
            f"Schema validation failed for '{dataset_label}': missing columns {missing}"
        )
    return QualityCheckResult(
        check_name=f"{dataset_label}_schema_columns",
        passed=True,
        affected_records=0,
        details={"required_count": len(required_columns)},
    )


def quarantine_mask(
    df: pd.DataFrame,
    invalid_mask: pd.Series,
    reason: str,
    table_name: str,
    quarantine_bucket: list[dict[str, Any]],
    max_capture: int = 10_000,
) -> pd.DataFrame:
    """Split invalid rows out into quarantine_bucket with explicit rejection reasons."""
    if not invalid_mask.any():
        return df

    bad_df = df.loc[invalid_mask]
    remaining_cap = max(0, max_capture - len(quarantine_bucket))
    if remaining_cap > 0:
        sample_bad = bad_df.head(remaining_cap)
        for record in sample_bad.to_dict(orient="records"):
            cleaned_payload = {
                str(k): (None if pd.isna(v) else _json_safe(v))
                for k, v in record.items()
            }
            quarantine_bucket.append(
                {
                    "table_name": table_name,
                    "reason": reason,
                    "payload": cleaned_payload,
                }
            )
    return df.loc[~invalid_mask].copy()


def _json_safe(value: Any) -> Any:
    if isinstance(value, (pd.Timestamp, datetime, date)):
        return value.isoformat()
    if isinstance(value, Decimal):
        return float(value)
    if hasattr(value, "item"):
        return value.item()
    return value


def write_quarantine_and_quality_files(
    output_dir: Path,
    batch_id: str,
    source_dataset: str,
    checks: list[QualityCheckResult],
    quarantined_rows: list[dict[str, Any]],
    summary_stats: dict[str, Any],
) -> tuple[Path, Path | None]:
    """Write human-readable JSON quality report and quarantined records file to processed/."""
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / f"{batch_id}_quality_report.json"
    report_payload = {
        "batch_id": batch_id,
        "source_dataset": source_dataset,
        "summary": summary_stats,
        "checks": [c.to_dict() for c in checks],
    }
    report_path.write_text(json.dumps(report_payload, indent=2, default=str), encoding="utf-8")

    quarantine_path: Path | None = None
    if quarantined_rows:
        quarantine_path = output_dir / f"{batch_id}_quarantine.json"
        quarantine_path.write_text(
            json.dumps(quarantined_rows, indent=2, default=str),
            encoding="utf-8",
        )
    return report_path, quarantine_path
