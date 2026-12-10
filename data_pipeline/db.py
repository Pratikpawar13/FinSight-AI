"""Database bridge connecting standalone data_pipeline scripts with backend SQLAlchemy models."""

from datetime import datetime, timezone
from pathlib import Path
import sys
from typing import Any
import uuid

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = PROJECT_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from sqlalchemy import delete  # noqa: E402
from sqlalchemy.dialects.postgresql import insert as pg_insert  # noqa: E402
from sqlalchemy.orm import Session  # noqa: E402

from app.infrastructure.database import models  # noqa: E402
from app.infrastructure.database.init_db import init_db  # noqa: E402
from app.infrastructure.database.session import (  # noqa: E402
    get_engine,
    get_session_factory,
)


def make_batch_id(source_dataset: str) -> str:
    """Generate a unique, readable batch identifier for a pipeline run."""
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    short_uid = uuid.uuid4().hex[:8]
    return f"{source_dataset}_{ts}_{short_uid}"


def start_pipeline_run(
    session: Session,
    batch_id: str,
    source_dataset: str,
) -> models.PipelineRunModel:
    """Insert an initial RUNNING pipeline_runs audit row."""
    run = models.PipelineRunModel(
        batch_id=batch_id,
        source_dataset=source_dataset,
        started_at=datetime.now(timezone.utc),
        status="running",
    )
    session.add(run)
    session.commit()
    return run


def finish_pipeline_run(
    session: Session,
    batch_id: str,
    status: str,
    records_received: int,
    records_processed: int,
    records_rejected: int,
    records_skipped_duplicate: int = 0,
    error_details: str | None = None,
) -> None:
    """Update pipeline_runs row with final counts and execution status."""
    if not session.is_active:
        session.rollback()
    run = session.get(models.PipelineRunModel, batch_id)
    if run is None:
        return
    run.finished_at = datetime.now(timezone.utc)
    run.status = status
    run.records_received = records_received
    run.records_processed = records_processed
    run.records_rejected = records_rejected
    run.records_skipped_duplicate = records_skipped_duplicate
    run.error_details = error_details
    session.commit()


def save_quality_checks(
    session: Session,
    batch_id: str,
    source_dataset: str,
    checks: list[dict[str, Any]],
) -> None:
    """Persist data quality check results for a pipeline batch."""
    for chk in checks:
        session.add(
            models.DataQualityReportModel(
                batch_id=batch_id,
                source_dataset=source_dataset,
                check_name=chk["check_name"],
                passed=bool(chk["passed"]),
                affected_records=int(chk["affected_records"]),
                details_json=chk.get("details", {}),
            )
        )
    session.commit()


def save_quarantined_rows(
    session: Session,
    batch_id: str,
    source_dataset: str,
    table_name: str,
    rejected_rows: list[dict[str, Any]],
    max_db_rows: int = 5000,
) -> None:
    """Persist quarantined invalid records in PostgreSQL (capped for very large batches)."""
    if not rejected_rows:
        return
    to_insert = [
        models.QuarantinedRecordModel(
            batch_id=batch_id,
            source_dataset=source_dataset,
            table_name=table_name,
            raw_payload_json=row["payload"],
            rejection_reason=row["reason"],
        )
        for row in rejected_rows[:max_db_rows]
    ]
    session.bulk_save_objects(to_insert)
    session.commit()


def bulk_upsert_ignore(
    session: Session,
    model_cls: Any,
    records: list[dict[str, Any]],
    conflict_columns: list[str],
    chunk_size: int = 2000,
) -> int:
    """Insert rows in chunks using PostgreSQL ON CONFLICT DO NOTHING; returns attempted count."""
    if not records:
        return 0
    for start in range(0, len(records), chunk_size):
        chunk = records[start : start + chunk_size]
        stmt = (
            pg_insert(model_cls)
            .values(chunk)
            .on_conflict_do_nothing(index_elements=conflict_columns)
        )
        session.execute(stmt)
    session.commit()
    return len(records)


def replace_rows_for_keys(
    session: Session,
    model_cls: Any,
    key_column: Any,
    key_values: list[Any],
    records: list[dict[str, Any]],
    chunk_size: int = 2000,
) -> None:
    """Delete and re-insert rows only for affected entity keys (incremental Gold refresh)."""
    if key_values:
        session.execute(delete(model_cls).where(key_column.in_(key_values)))
    for start in range(0, len(records), chunk_size):
        chunk = records[start : start + chunk_size]
        session.execute(pg_insert(model_cls).values(chunk))
    session.commit()


__all__ = [
    "PROJECT_ROOT",
    "init_db",
    "get_engine",
    "get_session_factory",
    "make_batch_id",
    "start_pipeline_run",
    "finish_pipeline_run",
    "save_quality_checks",
    "save_quarantined_rows",
    "bulk_upsert_ignore",
    "replace_rows_for_keys",
    "models",
]
