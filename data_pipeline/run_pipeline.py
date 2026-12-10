"""CLI entrypoint to run FinSight AI ETL pipelines independently or together."""

import argparse
import json
import logging
from pathlib import Path
from typing import Any

from data_pipeline.db import PROJECT_ROOT, get_session_factory, init_db
from data_pipeline.ingestion import (
    run_lending_club_pipeline,
    run_olist_pipeline,
    run_synthetic_sme_pipeline,
    run_uci_pipeline,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger("data_pipeline.run_pipeline")


def run_selected_datasets(
    dataset: str,
    raw_base: Path | None = None,
    processed_base: Path | None = None,
    load_to_db: bool = True,
    lending_club_db_sample: int = 200_000,
) -> list[dict[str, Any]]:
    """Run one or all independent dataset ETL pipelines and return execution summaries."""
    raw_root = raw_base or (PROJECT_ROOT / "data" / "raw")
    processed_root = processed_base or (PROJECT_ROOT / "data" / "processed")

    init_db()
    session_factory = get_session_factory()
    results: list[dict[str, Any]] = []

    targets = (
        ["uci", "olist", "synthetic_sme", "lending_club"]
        if dataset == "all"
        else [dataset]
    )

    with session_factory() as session:
        for target in targets:
            logger.info("Starting pipeline for dataset=%s", target)
            if target == "uci":
                res = run_uci_pipeline(
                    session,
                    raw_root / "uci_credit_default",
                    processed_root,
                    load_to_db=load_to_db,
                )
            elif target == "olist":
                res = run_olist_pipeline(
                    session,
                    raw_root / "olist_ecommerce",
                    processed_root,
                    load_to_db=load_to_db,
                )
            elif target == "lending_club":
                res = run_lending_club_pipeline(
                    session,
                    raw_root / "lending_club",
                    processed_root,
                    db_sample_size=lending_club_db_sample,
                    load_to_db=load_to_db,
                )
            elif target == "synthetic_sme":
                res = run_synthetic_sme_pipeline(
                    session,
                    raw_root / "synthetic_sme",
                    processed_root,
                    load_to_db=load_to_db,
                )
            else:
                raise ValueError(f"Unsupported dataset target: {target}")
            logger.info("Finished dataset=%s -> %s", target, res)
            results.append(res)

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run FinSight AI ETL pipelines.")
    parser.add_argument(
        "--dataset",
        choices=["all", "uci", "olist", "lending_club", "synthetic_sme"],
        default="all",
        help="Dataset pipeline to run (default: all).",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=None,
        help="Override raw dataset directory (useful for incremental SME tests).",
    )
    parser.add_argument(
        "--no-db",
        action="store_true",
        help="Write cleaned Parquet/quality reports without loading into PostgreSQL.",
    )
    parser.add_argument(
        "--lc-sample-size",
        type=int,
        default=200_000,
        help="Stratified LendingClub sample rows to load into PostgreSQL (default: 200000).",
    )
    args = parser.parse_args()

    if args.raw_dir is not None and args.dataset == "all":
        raise SystemExit("--raw-dir can only be used when running a single --dataset.")

    raw_base = None
    if args.raw_dir is not None:
        # Support passing exact dataset dir when running single dataset
        raw_base = args.raw_dir.parent

    if args.raw_dir is not None:
        init_db()
        processed_root = PROJECT_ROOT / "data" / "processed"
        with get_session_factory()() as session:
            if args.dataset == "synthetic_sme":
                res = [
                    run_synthetic_sme_pipeline(
                        session, args.raw_dir, processed_root, load_to_db=not args.no_db
                    )
                ]
            elif args.dataset == "uci":
                res = [
                    run_uci_pipeline(
                        session, args.raw_dir, processed_root, load_to_db=not args.no_db
                    )
                ]
            elif args.dataset == "olist":
                res = [
                    run_olist_pipeline(
                        session, args.raw_dir, processed_root, load_to_db=not args.no_db
                    )
                ]
            else:
                res = [
                    run_lending_club_pipeline(
                        session,
                        args.raw_dir,
                        processed_root,
                        db_sample_size=args.lc_sample_size,
                        load_to_db=not args.no_db,
                    )
                ]
    else:
        res = run_selected_datasets(
            dataset=args.dataset,
            load_to_db=not args.no_db,
            lending_club_db_sample=args.lc_sample_size,
        )

    print(json.dumps(res, indent=2, default=str))


if __name__ == "__main__":
    main()
