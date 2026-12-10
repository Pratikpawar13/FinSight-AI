"""Model artifact persistence and PostgreSQL model_registry helper."""

from datetime import datetime, timezone
from pathlib import Path
import sys
from typing import Any

import joblib
from sqlalchemy import update

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = PROJECT_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.infrastructure.database import models  # noqa: E402
from app.infrastructure.database.init_db import init_db  # noqa: E402
from app.infrastructure.database.session import get_session_factory  # noqa: E402


def save_artifact(obj: Any, relative_path: str) -> Path:
    """Serialize model bundle with joblib inside the repo and return path."""
    target = PROJECT_ROOT / relative_path
    target.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, target, compress=3)
    return target


def register_model(
    module_name: str,
    model_name: str,
    version: str,
    dataset_source: str,
    metrics: dict[str, Any],
    artifact_relative_path: str,
    is_active: bool = True,
) -> int:
    """Insert a trained model version into PostgreSQL model_registry."""
    init_db()
    with get_session_factory()() as session:
        if is_active:
            session.execute(
                update(models.ModelRegistryModel)
                .where(
                    models.ModelRegistryModel.module_name == module_name,
                    models.ModelRegistryModel.dataset_source == dataset_source,
                )
                .values(is_active=False)
            )
        row = models.ModelRegistryModel(
            module_name=module_name,
            model_name=model_name,
            version=version,
            dataset_source=dataset_source,
            metrics_json=metrics,
            artifact_path=artifact_relative_path,
            is_active=is_active,
            trained_at=datetime.now(timezone.utc),
        )
        session.add(row)
        session.commit()
        session.refresh(row)
        return int(row.model_id)
