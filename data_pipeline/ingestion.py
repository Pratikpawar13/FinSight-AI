"""Public ingestion facade exposing all dataset-specific ETL runners."""

from data_pipeline.pipelines.lending_club import run_lending_club_pipeline
from data_pipeline.pipelines.olist import run_olist_pipeline
from data_pipeline.pipelines.synthetic_sme import run_synthetic_sme_pipeline
from data_pipeline.pipelines.uci import run_uci_pipeline

__all__ = [
    "run_uci_pipeline",
    "run_olist_pipeline",
    "run_lending_club_pipeline",
    "run_synthetic_sme_pipeline",
]
