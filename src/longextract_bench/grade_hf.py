"""Grade a Hugging Face prediction dataset against LongExtractBench."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

from . import dataset, grading, report, score
from .classify import classify


def read_predictions(files: list[Path], document_ids: set[str]) -> dict[str, str | None]:
    try:
        from pyarrow.parquet import ParquetFile
    except ImportError as exc:
        raise ValueError("Install Parquet support with pip install -e '.[hf]'") from exc

    predictions: dict[str, str | None] = {}
    for path in files:
        with ParquetFile(path) as parquet:
            missing = {"uuid", "prediction"} - set(parquet.schema_arrow.names)
            if missing:
                raise ValueError(f"{path.name} is missing columns: {', '.join(sorted(missing))}")
            for batch in parquet.iter_batches(columns=["uuid", "prediction"]):
                for row in batch.to_pylist():
                    slug = row["uuid"]
                    raw = row["prediction"]
                    if not isinstance(slug, str) or slug not in document_ids:
                        raise ValueError(f"Unknown benchmark document ID: {slug!r}")
                    if slug in predictions:
                        raise ValueError(f"Duplicate prediction for document: {slug!r}")
                    if raw is not None and not isinstance(raw, str):
                        raise ValueError(f"Expected a JSON string or null for document: {slug!r}")
                    predictions[slug] = raw
    return predictions


def grade_prediction(raw: str | None, schema_path: Path, truth_path: Path) -> dict:
    try:
        result = json.loads(raw) if raw is not None else None
    except json.JSONDecodeError:
        return {"state": "failure", "reason": "invalid prediction JSON"}

    state, reason = classify({"result": result})
    if state == "failure":
        return {"state": state, "reason": reason}

    result = grading._collapse(result)
    if not isinstance(result, dict):
        return {"state": "failure", "reason": "prediction is not a JSON object"}

    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    truth = grading._load_gt(truth_path)
    return {"state": "success", **score.grade_metrics(result, truth, schema)}


def grade_dataset(
    repo_id: str,
    *,
    split: str = "train",
    revision: str | None = None,
    benchmark_revision: str | None = dataset.DEFAULT_REVISION,
) -> dict:
    """Fetch the predictions and answer keys, then return aggregate and document scores."""
    snapshot_args = {"repo_type": "dataset", "cache_dir": dataset.DEFAULT_CACHE_DIR}
    parquet_pattern = f"data/{split}-*.parquet"
    prediction_root = Path(snapshot_download(
        repo_id, revision=revision, allow_patterns=[parquet_pattern], **snapshot_args,
    ))
    files = sorted(prediction_root.glob(parquet_pattern))
    if not files:
        raise ValueError(f"No Parquet shards matching {parquet_pattern!r} in {repo_id!r}")

    benchmark_repo = dataset.DEFAULT_REPO_ID
    reference_root = Path(snapshot_download(
        benchmark_repo,
        revision=benchmark_revision,
        allow_patterns=[f"*/{name}" for name in (*grading.SCHEMA_NAMES, *grading.GT_NAMES)],
        **snapshot_args,
    ))
    references = {}
    for doc in sorted(reference_root.iterdir()):
        schema = dataset.schema_path(doc)
        truth = dataset.ground_truth_path(doc)
        if schema is None and truth is None:
            continue
        if schema is None or truth is None:
            raise ValueError(f"Benchmark document {doc.name!r} needs a schema and answer key")
        references[dataset.slug_of(doc)] = (schema, truth)
    if not references:
        raise ValueError(f"No benchmark documents found in {benchmark_repo!r}")

    predictions = read_predictions(files, set(references))
    docs = {}
    for slug, (schema, truth) in references.items():
        if slug in predictions:
            record = grade_prediction(predictions[slug], schema, truth)
        else:
            record = {"state": "failure", "reason": "missing prediction"}
        docs[slug] = {"providers": {repo_id: record}}

    return {
        "meta": {
            "providers": [repo_id],
            "predictions": {"repo": repo_id, "revision": prediction_root.name, "split": split},
            "benchmark": {"repo": benchmark_repo, "revision": reference_root.name},
        },
        "docs": docs,
        "summary": report.aggregate(docs, providers=(repo_id,))[repo_id],
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo_id", help="Hugging Face prediction dataset ID (owner/name)")
    parser.add_argument("--split", default="train", help="prediction split (default: train)")
    parser.add_argument("--revision", help="prediction dataset revision")
    parser.add_argument("--benchmark-revision", default=dataset.DEFAULT_REVISION,
                        help="official benchmark dataset revision")
    parser.add_argument("--output", type=Path, help="write aggregate and per-document scores as JSON")
    args = parser.parse_args(argv)
    if not args.split or any(char in args.split for char in "/\\*?[]"):
        parser.error("--split must be a split name")

    print(f"Loading {args.repo_id} and grading against {dataset.DEFAULT_REPO_ID}...",
          file=sys.stderr, flush=True)
    try:
        result = grade_dataset(
            args.repo_id, split=args.split, revision=args.revision,
            benchmark_revision=args.benchmark_revision,
        )
    except ValueError as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")

    summary = result["summary"]
    total = summary["n_docs"]
    completed = summary["successful"]
    print(args.repo_id)
    print(f"Completed: {completed}/{total} ({completed / total:.1%})")
    if completed:
        print(f"Row precision: {summary['precision']:.2%}")
        print(f"Row recall: {summary['recall']:.2%}")
        print(f"Leaf accuracy: {summary['leaf']:.2f}%")
    if failures := summary["fail_reasons"]:
        reasons = ", ".join(f"{count} × {reason}" for reason, count in failures.most_common())
        print(f"Failures: {reasons}")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(f"Scores written to {args.output}")


if __name__ == "__main__":
    main()
