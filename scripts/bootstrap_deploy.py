"""Idempotent startup bootstrap for cloud deployments with an empty PostgreSQL database."""

import logging
from pathlib import Path
import sys

import joblib
from sqlalchemy import func, select

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = PROJECT_ROOT / "backend"
for path_str in (str(PROJECT_ROOT), str(BACKEND_DIR)):
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

from app.infrastructure.database import models  # noqa: E402
from app.infrastructure.database.init_db import init_db  # noqa: E402
from app.infrastructure.database.session import get_session_factory  # noqa: E402
from data_pipeline.pipelines.synthetic_sme import run_synthetic_sme_pipeline  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger("bootstrap_deploy")

MODEL_SPECS = [
    (
        "credit_risk",
        "uci_credit_default",
        "ml/credit_risk/saved_models/uci_credit_risk_v1.joblib",
    ),
    (
        "credit_risk",
        "lending_club",
        "ml/credit_risk/saved_models/lending_club_credit_risk_v1.joblib",
    ),
    (
        "cashflow",
        "synthetic_sme",
        "ml/cashflow/saved_models/sme_cashflow_forecaster_v1.joblib",
    ),
    (
        "transaction_classification",
        "synthetic_sme",
        "ml/transaction_classification/saved_models/txn_classifier_v1.joblib",
    ),
    (
        "anomaly_detection",
        "synthetic_sme",
        "ml/anomaly_detection/saved_models/anomaly_detector_v1.joblib",
    ),
]


def _extract_model_meta(module_name: str, rel_path: str) -> tuple[str, dict]:
    bundle = joblib.load(PROJECT_ROOT / rel_path)
    if module_name == "credit_risk":
        best = bundle["best_model_name"]
        metrics = bundle.get("metrics", {}).get(f"{best}_calibrated", {})
        return f"{best}_calibrated", metrics
    if module_name == "cashflow":
        in_name = bundle["inflow_bundle"]["best_model_name"]
        out_name = bundle["outflow_bundle"]["best_model_name"]
        return f"inflow_{in_name}_outflow_{out_name}", bundle.get("metrics", {})
    if module_name == "transaction_classification":
        best = bundle["best_model_name"]
        return best, bundle.get("metrics", {}).get(best, {})
    model_name = bundle["model_name"]
    return model_name, bundle.get("comparison", {}).get(model_name, {})


def bootstrap() -> None:
    """Initialize tables, seed demo SME data if empty, and register active ML models."""
    init_db()
    session_factory = get_session_factory()

    with session_factory() as session:
        biz_count = int(session.scalar(select(func.count()).select_from(models.BusinessModel)) or 0)
        if biz_count == 0:
            demo_sme_dir = PROJECT_ROOT / "data" / "demo" / "synthetic_sme"
            if demo_sme_dir.exists():
                logger.info("Seeding demo Synthetic SME data from %s...", demo_sme_dir)
                res = run_synthetic_sme_pipeline(
                    session=session,
                    raw_dir=demo_sme_dir,
                    processed_dir=PROJECT_ROOT / "data" / "processed",
                    load_to_db=True,
                    write_parquet=False,
                )
                logger.info("Seeded Synthetic SME demo data: %s", res)
            else:
                logger.warning("Demo directory not found at %s; skipping SME seed.", demo_sme_dir)
        else:
            logger.info("Database already has %d businesses; skipping SME seed.", biz_count)

        reg_count = int(
            session.scalar(select(func.count()).select_from(models.ModelRegistryModel)) or 0
        )
        if reg_count == 0:
            for module_name, dataset_source, rel_path in MODEL_SPECS:
                artifact_file = PROJECT_ROOT / rel_path
                if not artifact_file.exists():
                    logger.warning("Missing model artifact %s; skipping registration.", rel_path)
                    continue
                model_name, metrics = _extract_model_meta(module_name, rel_path)
                session.add(
                    models.ModelRegistryModel(
                        module_name=module_name,
                        model_name=model_name,
                        version="v1",
                        dataset_source=dataset_source,
                        metrics_json=metrics,
                        artifact_path=rel_path,
                        is_active=True,
                    )
                )
            session.commit()
            logger.info("Registered active ML model bundles in model_registry.")
        else:
            logger.info("Model registry already has %d entries; skipping.", reg_count)


if __name__ == "__main__":
    bootstrap()
