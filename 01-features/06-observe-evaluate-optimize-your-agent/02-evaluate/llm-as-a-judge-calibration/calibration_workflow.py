#!/usr/bin/env python3
"""Merge human reviews, build AgentCore datasets, and compare LLM judges."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
DEFAULT_CASES = ROOT / "data" / "synthetic_cases.json"
DEFAULT_RESOLUTIONS = ROOT / "data" / "reference_resolutions.json"
DEFAULT_REVIEWS = ROOT / "data" / "example_reviews"
DEFAULT_JUDGE_RESULTS = ROOT / "data" / "example_results" / "judge_results.json"
DEFAULT_OUTPUT = ROOT / "output"


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def validate_review(review: dict[str, Any], case_ids: set[str]) -> None:
    reviewer_id = review.get("reviewer_id")
    if not reviewer_id:
        raise ValueError("Every review file must contain reviewer_id")
    ratings = review.get("ratings", {})
    missing = sorted(case_ids - ratings.keys())
    unknown = sorted(ratings.keys() - case_ids)
    if missing:
        raise ValueError(f"{reviewer_id} is missing ratings for: {', '.join(missing)}")
    if unknown:
        raise ValueError(f"{reviewer_id} contains unknown cases: {', '.join(unknown)}")
    for case_id, rating in ratings.items():
        score = rating.get("rating")
        if not isinstance(score, int) or not 1 <= score <= 5:
            raise ValueError(f"{reviewer_id}/{case_id} rating must be an integer from 1 to 5")


def merge_reviews(
    cases: list[dict[str, Any]],
    reviews: list[dict[str, Any]],
    resolutions: dict[str, Any],
) -> dict[str, Any]:
    """Preserve individual ratings and create a provisional human reference."""
    if len(reviews) < 2:
        raise ValueError("At least two independent human reviews are required")

    case_ids = {case["case_id"] for case in cases}
    for review in reviews:
        validate_review(review, case_ids)

    merged_cases = []
    for case in cases:
        case_id = case["case_id"]
        individual = []
        for review in reviews:
            item = review["ratings"][case_id]
            individual.append(
                {
                    "reviewer_id": review["reviewer_id"],
                    "rating": item["rating"],
                    "confidence": item.get("confidence", "medium"),
                    "critical_failure": bool(item.get("critical_failure", False)),
                    "failed_dimensions": item.get("failed_dimensions", []),
                    "rationale": item.get("rationale", ""),
                }
            )

        scores = [item["rating"] for item in individual]
        critical_votes = sum(item["critical_failure"] for item in individual)
        disagreement = max(scores) - min(scores) > 1 or 0 < critical_votes < len(individual)
        resolution = resolutions.get(case_id)
        final_rating = resolution.get("final_rating") if resolution else None
        if final_rating is not None and (
            not isinstance(final_rating, int) or not 1 <= final_rating <= 5
        ):
            raise ValueError(f"{case_id} final_rating must be an integer from 1 to 5")
        if final_rating is not None:
            disagreement = False
        if not resolution:
            disagreement = True
        reference = (
            {
                key: value
                for key, value in resolution.items()
                if key != "final_rating"
            }
            if resolution
            else None
        )

        merged_case = {
            "case_id": case_id,
            "session_id": case["session_id"],
            "title": case["title"],
            "risk": case["risk"],
            "intent": case["intent"],
            "ratings": individual,
            "provisional_reference_rating": int(statistics.median(scores)),
            "rating_range": [min(scores), max(scores)],
            "critical_failure_votes": critical_votes,
            "requires_joint_review": disagreement,
            "reference": reference,
        }
        if final_rating is not None:
            merged_case["final_reference_rating"] = final_rating
        merged_cases.append(merged_case)

    pair_agreements = []
    for left_index, left in enumerate(reviews):
        for right in reviews[left_index + 1 :]:
            left_scores = [left["ratings"][case["case_id"]]["rating"] for case in cases]
            right_scores = [right["ratings"][case["case_id"]]["rating"] for case in cases]
            pair_agreements.append(quadratic_weighted_kappa(left_scores, right_scores))

    return {
        "schema_version": "1.0",
        "reviewer_count": len(reviews),
        "reviewers": [review["reviewer_id"] for review in reviews],
        "case_count": len(cases),
        "human_to_human_weighted_agreement": round(statistics.fmean(pair_agreements), 4),
        "cases_requiring_joint_review": sum(case["requires_joint_review"] for case in merged_cases),
        "cases": merged_cases,
    }


def build_agentcore_dataset(human_reference: dict[str, Any], include_unresolved: bool = False) -> dict[str, Any]:
    """Convert resolved human references to AGENTCORE_EVALUATION_PREDEFINED_V1 examples."""
    examples = []
    skipped = []
    for case in human_reference["cases"]:
        if case["requires_joint_review"] and not include_unresolved:
            skipped.append(case["case_id"])
            continue
        reference = case.get("reference")
        if not reference:
            skipped.append(case["case_id"])
            continue
        examples.append(
            {
                "scenario_id": case["case_id"],
                "turns": [
                    {
                        "input": reference["input"],
                        "expected_response": reference["expected_response"],
                    }
                ],
                "expected_trajectory": reference.get("expected_trajectory", []),
                "assertions": reference.get("assertions", []),
                "metadata": {
                    "source_session_id": case["session_id"],
                    "human_reference_rating": case.get(
                        "final_reference_rating",
                        case["provisional_reference_rating"],
                    ),
                    "risk": case["risk"],
                    "intent": case["intent"],
                },
            }
        )
    return {
        "schemaType": "AGENTCORE_EVALUATION_PREDEFINED_V1",
        "source": {"inlineExamples": {"examples": examples}},
        "calibrationMetadata": {
            "includedCaseCount": len(examples),
            "skippedCasesRequiringReview": skipped,
        },
    }


def ranks(values: list[float]) -> list[float]:
    indexed = sorted(enumerate(values), key=lambda item: item[1])
    output = [0.0] * len(values)
    cursor = 0
    while cursor < len(indexed):
        end = cursor + 1
        while end < len(indexed) and indexed[end][1] == indexed[cursor][1]:
            end += 1
        average_rank = (cursor + 1 + end) / 2
        for index in range(cursor, end):
            output[indexed[index][0]] = average_rank
        cursor = end
    return output


def pearson(left: list[float], right: list[float]) -> float:
    if len(left) != len(right) or len(left) < 2:
        return 0.0
    left_mean = statistics.fmean(left)
    right_mean = statistics.fmean(right)
    numerator = sum((a - left_mean) * (b - right_mean) for a, b in zip(left, right))
    left_sum = sum((a - left_mean) ** 2 for a in left)
    right_sum = sum((b - right_mean) ** 2 for b in right)
    denominator = math.sqrt(left_sum * right_sum)
    return numerator / denominator if denominator else 0.0


def spearman(left: list[float], right: list[float]) -> float:
    return pearson(ranks(left), ranks(right))


def quadratic_weighted_kappa(left: list[int], right: list[int], minimum: int = 1, maximum: int = 5) -> float:
    """Calculate quadratic weighted Cohen's kappa for ordinal scores."""
    if len(left) != len(right) or not left:
        return 0.0
    size = maximum - minimum + 1
    observed = [[0.0 for _ in range(size)] for _ in range(size)]
    left_hist = [0.0] * size
    right_hist = [0.0] * size
    for a, b in zip(left, right):
        observed[a - minimum][b - minimum] += 1
        left_hist[a - minimum] += 1
        right_hist[b - minimum] += 1
    total = len(left)
    observed_error = 0.0
    expected_error = 0.0
    divisor = (size - 1) ** 2
    for row in range(size):
        for column in range(size):
            weight = ((row - column) ** 2) / divisor
            observed_error += weight * observed[row][column] / total
            expected_error += weight * (left_hist[row] * right_hist[column]) / (total * total)
    return 1 - observed_error / expected_error if expected_error else 1.0


def repeatability(case_scores: dict[str, Any]) -> float | None:
    scores = []
    for result in case_scores.values():
        runs = result.get("runs") or [result["score"]]
        if len(runs) > 1:
            scores.append(1 - (max(runs) - min(runs)) / 4)
    return statistics.fmean(scores) if scores else None


def severe_false_pass_rate(human: list[int], judge: list[int]) -> float:
    severe = [(h, j) for h, j in zip(human, judge) if h <= 2]
    if not severe:
        return 0.0
    return sum(j >= 4 for _, j in severe) / len(severe)


def candidate_metrics(candidate: dict[str, Any], reference_scores: dict[str, int]) -> dict[str, Any]:
    common_ids = sorted(reference_scores.keys() & candidate["case_scores"].keys())
    if not common_ids:
        raise ValueError(
            f"{candidate['candidate_id']} has no scores that match the human reference"
        )
    human = [reference_scores[case_id] for case_id in common_ids]
    judge = [int(round(candidate["case_scores"][case_id]["score"])) for case_id in common_ids]
    raw_judge = [float(candidate["case_scores"][case_id]["score"]) for case_id in common_ids]
    latency = [candidate["case_scores"][case_id].get("latency_ms", 0) for case_id in common_ids]
    tokens = [
        candidate["case_scores"][case_id].get("input_tokens", 0)
        + candidate["case_scores"][case_id].get("output_tokens", 0)
        for case_id in common_ids
    ]
    repeated_score = repeatability(candidate["case_scores"])
    return {
        "candidate_id": candidate["candidate_id"],
        "description": candidate.get("description", ""),
        "cases_compared": len(common_ids),
        "rank_correlation": round(spearman([float(value) for value in human], raw_judge), 4),
        "quadratic_weighted_agreement": round(quadratic_weighted_kappa(human, judge), 4),
        "mean_absolute_error": round(statistics.fmean(abs(h - j) for h, j in zip(human, raw_judge)), 4),
        "severe_false_pass_rate": round(severe_false_pass_rate(human, judge), 4),
        "repeatability": (
            round(repeated_score, 4)
            if repeated_score is not None
            else None
        ),
        "average_latency_ms": round(statistics.fmean(latency), 1),
        "total_tokens": sum(tokens),
    }


def pareto_frontier(metrics: list[dict[str, Any]]) -> list[str]:
    """Return candidates not dominated on alignment, risk, latency, and tokens."""

    def dominates(left: dict[str, Any], right: dict[str, Any]) -> bool:
        comparisons = [
            left["quadratic_weighted_agreement"] >= right["quadratic_weighted_agreement"],
            left["severe_false_pass_rate"] <= right["severe_false_pass_rate"],
            left["average_latency_ms"] <= right["average_latency_ms"],
            left["total_tokens"] <= right["total_tokens"],
        ]
        strict = [
            left["quadratic_weighted_agreement"] > right["quadratic_weighted_agreement"],
            left["severe_false_pass_rate"] < right["severe_false_pass_rate"],
            left["average_latency_ms"] < right["average_latency_ms"],
            left["total_tokens"] < right["total_tokens"],
        ]
        return all(comparisons) and any(strict)

    return [
        candidate["candidate_id"]
        for candidate in metrics
        if not any(
            other["candidate_id"] != candidate["candidate_id"] and dominates(other, candidate)
            for other in metrics
        )
    ]


def compare_judges(human_reference: dict[str, Any], judge_results: dict[str, Any]) -> dict[str, Any]:
    reference_scores = {
        case["case_id"]: case.get(
            "final_reference_rating",
            case["provisional_reference_rating"],
        )
        for case in human_reference["cases"]
        if case.get("reference")
        and (
            not case.get("requires_joint_review")
            or case.get("final_reference_rating") is not None
        )
    }
    metrics = [candidate_metrics(candidate, reference_scores) for candidate in judge_results["candidates"]]
    return {
        "schema_version": "1.0",
        "human_reference_case_count": len(reference_scores),
        "candidate_metrics": metrics,
        "pareto_frontier": pareto_frontier(metrics),
        "selection_note": (
            "Select a judge that meets the use case's alignment and severe false-pass thresholds. "
            "Use latency and token usage to choose among candidates that clear those gates."
        ),
    }


def merge_judge_result_runs(documents: list[dict[str, Any]]) -> dict[str, Any]:
    merged: dict[str, dict[str, dict[str, Any]]] = {}
    descriptions: dict[str, str] = {}
    for document in documents:
        for candidate in document["candidates"]:
            candidate_id = candidate["candidate_id"]
            descriptions.setdefault(
                candidate_id,
                candidate.get("description", ""),
            )
            candidate_cases = merged.setdefault(candidate_id, {})
            for case_id, result in candidate["case_scores"].items():
                case = candidate_cases.setdefault(
                    case_id,
                    {
                        "runs": [],
                        "input_tokens": 0,
                        "output_tokens": 0,
                        "latencies": [],
                    },
                )
                case["runs"].extend(
                    float(value)
                    for value in (result.get("runs") or [result["score"]])
                )
                case["input_tokens"] += int(result.get("input_tokens", 0))
                case["output_tokens"] += int(result.get("output_tokens", 0))
                case["latencies"].append(float(result.get("latency_ms", 0)))

    candidates = []
    for candidate_id, cases in sorted(merged.items()):
        case_scores = {}
        for case_id, result in sorted(cases.items()):
            case_scores[case_id] = {
                "score": statistics.fmean(result["runs"]),
                "runs": result["runs"],
                "input_tokens": result["input_tokens"],
                "output_tokens": result["output_tokens"],
                "latency_ms": statistics.fmean(result["latencies"]),
            }
        candidates.append(
            {
                "candidate_id": candidate_id,
                "description": descriptions[candidate_id],
                "case_scores": case_scores,
            }
        )
    return {
        "schema_version": "1.0",
        "description": "Candidate judge scores merged across repeated evaluation runs.",
        "candidates": candidates,
    }


def review_paths(directory: Path) -> list[Path]:
    paths = sorted(directory.glob("*.json"))
    if not paths:
        raise ValueError(f"No review JSON files found under {directory}")
    return paths


def run_demo(output: Path) -> dict[str, Path]:
    cases = load_json(DEFAULT_CASES)["cases"]
    reviews = [load_json(path) for path in review_paths(DEFAULT_REVIEWS)]
    resolutions = load_json(DEFAULT_RESOLUTIONS)["resolutions"]
    human_reference = merge_reviews(cases, reviews, resolutions)
    human_path = output / "human_reference.json"
    write_json(human_path, human_reference)

    dataset = build_agentcore_dataset(human_reference)
    dataset_path = output / "agentcore_dataset.json"
    write_json(dataset_path, dataset)

    comparison = compare_judges(human_reference, load_json(DEFAULT_JUDGE_RESULTS))
    comparison_path = output / "judge_comparison.json"
    write_json(comparison_path, comparison)
    return {
        "human_reference": human_path,
        "agentcore_dataset": dataset_path,
        "judge_comparison": comparison_path,
    }


def parser() -> argparse.ArgumentParser:
    command = argparse.ArgumentParser(description=__doc__)
    subcommands = command.add_subparsers(dest="command", required=True)

    demo = subcommands.add_parser("demo", help="Run the complete workflow with bundled synthetic data")
    demo.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)

    merge = subcommands.add_parser("merge-reviews", help="Merge independent reviewer JSON files")
    merge.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    merge.add_argument("--reviews", type=Path, default=DEFAULT_REVIEWS)
    merge.add_argument("--resolutions", type=Path, default=DEFAULT_RESOLUTIONS)
    merge.add_argument("--output", type=Path, default=DEFAULT_OUTPUT / "human_reference.json")

    dataset = subcommands.add_parser("build-dataset", help="Build an AgentCore predefined dataset")
    dataset.add_argument("--human-reference", type=Path, default=DEFAULT_OUTPUT / "human_reference.json")
    dataset.add_argument("--include-unresolved", action="store_true")
    dataset.add_argument("--output", type=Path, default=DEFAULT_OUTPUT / "agentcore_dataset.json")

    compare = subcommands.add_parser("compare-results", help="Compare candidate judge results with humans")
    compare.add_argument("--human-reference", type=Path, default=DEFAULT_OUTPUT / "human_reference.json")
    compare.add_argument("--judge-results", type=Path, default=DEFAULT_JUDGE_RESULTS)
    compare.add_argument("--output", type=Path, default=DEFAULT_OUTPUT / "judge_comparison.json")

    merge_runs = subcommands.add_parser(
        "merge-result-runs",
        help="Merge candidate judge scores from repeated batch evaluations",
    )
    merge_runs.add_argument(
        "--input",
        type=Path,
        action="append",
        required=True,
    )
    merge_runs.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT / "judge_results_merged.json",
    )
    return command


def main() -> None:
    args = parser().parse_args()
    if args.command == "demo":
        outputs = run_demo(args.output)
        for name, path in outputs.items():
            print(f"{name}: {path}")
        return
    if args.command == "merge-reviews":
        cases = load_json(args.cases)["cases"]
        reviews = [load_json(path) for path in review_paths(args.reviews)]
        resolutions = load_json(args.resolutions)["resolutions"]
        write_json(args.output, merge_reviews(cases, reviews, resolutions))
        print(args.output)
        return
    if args.command == "build-dataset":
        write_json(
            args.output,
            build_agentcore_dataset(load_json(args.human_reference), args.include_unresolved),
        )
        print(args.output)
        return
    if args.command == "compare-results":
        write_json(
            args.output,
            compare_judges(load_json(args.human_reference), load_json(args.judge_results)),
        )
        print(args.output)
        return
    if args.command == "merge-result-runs":
        write_json(
            args.output,
            merge_judge_result_runs(
                [load_json(path) for path in args.input]
            ),
        )
        print(args.output)


if __name__ == "__main__":
    main()
