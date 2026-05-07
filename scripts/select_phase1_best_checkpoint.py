from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any


DEFAULT_METRICS_K = "1,5,10,50"
DEFAULT_SELECTION_DIR = "checkpoint_selection"


@dataclass(frozen=True)
class Candidate:
    name: str
    path: Path
    step: int | None
    kind: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate Phase I retrieval checkpoints on a validation split and "
            "select the best checkpoint by a retrieval metric."
        ),
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="Training run directory containing checkpoint-* subdirectories.",
    )
    parser.add_argument(
        "--benchmark-dir",
        type=Path,
        default=None,
        help="Benchmark directory. When omitted, evaluation falls back to run/checkpoint config.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="val",
        choices=["val", "test"],
        help="Split used for checkpoint selection. Use val for model selection.",
    )
    parser.add_argument(
        "--metric",
        type=str,
        default="recall@10",
        help="Metric key used to select the best checkpoint, e.g. recall@10 or mrr@10.",
    )
    parser.add_argument(
        "--corpus-scope",
        type=str,
        default="split",
        choices=["split", "global"],
        help="Document gallery scope passed to evaluate_phase1_retrieval.py.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=50,
        help="Top-k ranking depth passed to evaluate_phase1_retrieval.py.",
    )
    parser.add_argument(
        "--metrics-k",
        type=str,
        default=DEFAULT_METRICS_K,
        help="Comma-separated metric cutoffs passed to evaluate_phase1_retrieval.py.",
    )
    parser.add_argument(
        "--query-batch-size",
        type=int,
        default=8,
        help="Query encoding batch size.",
    )
    parser.add_argument(
        "--document-batch-size",
        type=int,
        default=8,
        help="Document encoding batch size.",
    )
    parser.add_argument(
        "--score-document-chunk-size",
        type=int,
        default=64,
        help="Number of documents scored per chunk.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Torch device passed to evaluation.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "Directory for selection artifacts. Defaults to "
            "<run-dir>/checkpoint_selection."
        ),
    )
    parser.add_argument(
        "--checkpoint-glob",
        type=str,
        default="checkpoint-*",
        help="Glob used to find checkpoint directories under run-dir.",
    )
    parser.add_argument(
        "--checkpoint-limit",
        type=int,
        default=None,
        help="Optional maximum number of latest checkpoints to evaluate.",
    )
    parser.add_argument(
        "--no-final-model",
        action="store_true",
        help="Do not include the final model saved in run-dir as a candidate.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run evaluation even if metrics.json already exists.",
    )
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Pass --local-files-only to evaluation.",
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Pass --trust-remote-code to evaluation.",
    )
    return parser.parse_args()


def parse_checkpoint_step(path: Path) -> int | None:
    match = re.fullmatch(r"checkpoint-(\d+)", path.name)
    if match is None:
        return None
    return int(match.group(1))


def find_candidates(args: argparse.Namespace) -> list[Candidate]:
    run_dir = args.run_dir.resolve()
    if not run_dir.exists():
        raise SystemExit(f"--run-dir does not exist: {run_dir}")
    if not run_dir.is_dir():
        raise SystemExit(f"--run-dir must be a directory: {run_dir}")

    checkpoint_dirs = [
        path
        for path in run_dir.glob(args.checkpoint_glob)
        if path.is_dir()
    ]
    checkpoint_dirs.sort(
        key=lambda path: (
            parse_checkpoint_step(path) is None,
            parse_checkpoint_step(path) or -1,
            path.name,
        )
    )
    if args.checkpoint_limit is not None:
        if args.checkpoint_limit <= 0:
            raise SystemExit("--checkpoint-limit must be > 0 when provided.")
        checkpoint_dirs = checkpoint_dirs[-args.checkpoint_limit :]

    candidates = [
        Candidate(
            name=path.name,
            path=path.resolve(),
            step=parse_checkpoint_step(path),
            kind="checkpoint",
        )
        for path in checkpoint_dirs
    ]

    if not args.no_final_model:
        candidates.append(
            Candidate(
                name="final_model",
                path=run_dir,
                step=None,
                kind="final",
            )
        )

    if not candidates:
        raise SystemExit(
            f"No candidates found under {run_dir}; use --checkpoint-glob or "
            "omit --no-final-model."
        )
    return candidates


def metrics_path_for(output_dir: Path) -> Path:
    return output_dir / "metrics.json"


def load_metrics(path: Path) -> dict[str, float]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def run_evaluation(
    candidate: Candidate,
    args: argparse.Namespace,
    eval_output_dir: Path,
) -> dict[str, float]:
    metrics_path = metrics_path_for(eval_output_dir)
    if metrics_path.exists() and not args.force:
        return load_metrics(metrics_path)

    evaluate_script = Path(__file__).with_name("evaluate_phase1_retrieval.py")
    command = [
        sys.executable,
        str(evaluate_script),
        "--model-name-or-path",
        str(candidate.path),
        "--split",
        args.split,
        "--corpus-scope",
        args.corpus_scope,
        "--top-k",
        str(args.top_k),
        "--metrics-k",
        args.metrics_k,
        "--query-batch-size",
        str(args.query_batch_size),
        "--document-batch-size",
        str(args.document_batch_size),
        "--score-document-chunk-size",
        str(args.score_document_chunk_size),
        "--output-dir",
        str(eval_output_dir),
    ]
    if args.benchmark_dir is not None:
        command.extend(["--benchmark-dir", str(args.benchmark_dir)])
    if args.device is not None:
        command.extend(["--device", args.device])
    if args.local_files_only:
        command.append("--local-files-only")
    if args.trust_remote_code:
        command.append("--trust-remote-code")

    subprocess.run(command, check=True)
    if not metrics_path.exists():
        raise RuntimeError(f"Evaluation did not produce metrics: {metrics_path}")
    return load_metrics(metrics_path)


def write_summary_tsv(
    path: Path,
    rows: list[dict[str, Any]],
    metric_keys: list[str],
) -> None:
    columns = [
        "rank",
        "candidate",
        "kind",
        "step",
        "selected_metric",
        "selected_metric_value",
        "model_path",
        "eval_dir",
        *metric_keys,
    ]
    with path.open("w", encoding="utf-8") as handle:
        handle.write("\t".join(columns) + "\n")
        for row in rows:
            values = []
            for column in columns:
                value = row.get(column, "")
                values.append("" if value is None else str(value))
            handle.write("\t".join(values) + "\n")


def main() -> None:
    args = parse_args()
    if min(
        args.top_k,
        args.query_batch_size,
        args.document_batch_size,
        args.score_document_chunk_size,
    ) <= 0:
        raise SystemExit(
            "--top-k, batch sizes, and --score-document-chunk-size must be > 0."
        )
    if args.split == "test":
        raise SystemExit(
            "Do not select checkpoints on test. Use --split val, then evaluate "
            "the selected checkpoint on test separately."
        )

    run_dir = args.run_dir.resolve()
    output_dir = (
        args.output_dir.resolve()
        if args.output_dir is not None
        else (run_dir / DEFAULT_SELECTION_DIR).resolve()
    )
    eval_root = output_dir / args.split
    output_dir.mkdir(parents=True, exist_ok=True)
    eval_root.mkdir(parents=True, exist_ok=True)

    candidates = find_candidates(args)
    rows = []
    for candidate in candidates:
        eval_output_dir = eval_root / candidate.name
        metrics = run_evaluation(
            candidate=candidate,
            args=args,
            eval_output_dir=eval_output_dir,
        )
        if args.metric not in metrics:
            available = ", ".join(sorted(metrics))
            raise SystemExit(
                f"Metric {args.metric!r} was not found for {candidate.name}. "
                f"Available metrics: {available}"
            )
        rows.append(
            {
                "candidate": candidate.name,
                "kind": candidate.kind,
                "step": candidate.step,
                "selected_metric": args.metric,
                "selected_metric_value": metrics[args.metric],
                "model_path": str(candidate.path),
                "eval_dir": str(eval_output_dir),
                "metrics": metrics,
            }
        )

    rows.sort(
        key=lambda row: (
            float(row["selected_metric_value"]),
            row["step"] if row["step"] is not None else float("inf"),
        ),
        reverse=True,
    )
    metric_keys = sorted({key for row in rows for key in row["metrics"]})
    flattened_rows = []
    for rank, row in enumerate(rows, start=1):
        flattened_row = {
            "rank": rank,
            **{key: value for key, value in row.items() if key != "metrics"},
        }
        flattened_row.update(row["metrics"])
        flattened_rows.append(flattened_row)

    summary_tsv = output_dir / "summary.tsv"
    summary_json = output_dir / "summary.json"
    best_json = output_dir / "best_checkpoint.json"

    write_summary_tsv(summary_tsv, flattened_rows, metric_keys)
    with summary_json.open("w", encoding="utf-8") as handle:
        json.dump(flattened_rows, handle, indent=2, ensure_ascii=True)

    best_row = flattened_rows[0]
    latest_checkpoint = max(
        (candidate for candidate in candidates if candidate.kind == "checkpoint"),
        key=lambda candidate: candidate.step or -1,
        default=None,
    )
    final_model = next(
        (candidate for candidate in candidates if candidate.kind == "final"),
        None,
    )
    best_payload = {
        "run_dir": str(run_dir),
        "split": args.split,
        "metric": args.metric,
        "best_candidate": best_row["candidate"],
        "best_kind": best_row["kind"],
        "best_step": best_row["step"],
        "best_metric_value": best_row["selected_metric_value"],
        "best_model_path": best_row["model_path"],
        "best_eval_dir": best_row["eval_dir"],
        "latest_checkpoint_path": (
            str(latest_checkpoint.path) if latest_checkpoint is not None else None
        ),
        "final_model_path": str(final_model.path) if final_model is not None else None,
        "summary_tsv": str(summary_tsv),
        "summary_json": str(summary_json),
    }
    with best_json.open("w", encoding="utf-8") as handle:
        json.dump(best_payload, handle, indent=2, ensure_ascii=True)

    print("Finished Phase I checkpoint selection.")
    print(f"  run dir: {run_dir}")
    print(f"  split: {args.split}")
    print(f"  metric: {args.metric}")
    print(f"  candidates: {len(candidates)}")
    print(f"  best candidate: {best_payload['best_candidate']}")
    print(f"  best metric value: {best_payload['best_metric_value']:.6f}")
    print(f"  best model path: {best_payload['best_model_path']}")
    print(f"  summary: {summary_tsv}")
    print(f"  best json: {best_json}")


if __name__ == "__main__":
    main()
