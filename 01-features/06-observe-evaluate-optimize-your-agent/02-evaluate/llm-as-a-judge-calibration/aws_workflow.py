#!/usr/bin/env python3
"""Optional AWS operations for the human-aligned LLM judge workflow."""

from __future__ import annotations

import argparse
import json
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, default=str) + "\n", encoding="utf-8")


def parse_time(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def export_sessions(args: argparse.Namespace) -> None:
    from bedrock_agentcore.evaluation import CloudWatchAgentSpanCollector

    manifest = load_json(args.sessions)
    collector = CloudWatchAgentSpanCollector(
        log_group_name=args.log_group,
        region=args.region,
        max_wait_seconds=args.max_wait,
        poll_interval_seconds=args.poll_interval,
    )
    exported = []
    for item in manifest["sessions"]:
        spans = collector.collect(
            session_id=item["session_id"],
            start_time=parse_time(item["start_time"]),
            end_time=parse_time(item["end_time"]),
        )
        exported.append(
            {
                **item,
                "span_count": len(spans),
                "raw_spans": spans,
            }
        )
        print(f"{item['session_id']}: {len(spans)} spans")
    write_json(args.output, {"sessions": exported})
    print(args.output)


def create_evaluator(args: argparse.Namespace) -> None:
    import boto3

    config = load_json(args.config)
    client = boto3.client("bedrock-agentcore-control", region_name=args.region)
    response = client.create_evaluator(**config)
    write_json(args.output, response)
    print(f"evaluatorId: {response['evaluatorId']}")
    print(args.output)


def start_batch(args: argparse.Namespace) -> None:
    import boto3

    human_reference = load_json(args.human_reference)
    evaluator_ids = args.evaluator_id
    session_metadata = []
    session_ids = []
    for case in human_reference["cases"]:
        reference = case.get("reference")
        if not reference:
            continue
        session_ids.append(case["session_id"])
        session_metadata.append(
            {
                "sessionId": case["session_id"],
                "testScenarioId": case["case_id"],
                "groundTruth": {
                    "inline": {
                        "turns": [
                            {
                                "input": {"prompt": reference["input"]},
                                "expectedResponse": {"text": reference["expected_response"]},
                            }
                        ],
                        "expectedTrajectory": {
                            "toolNames": reference.get("expected_trajectory", []),
                        },
                        "assertions": [{"text": text} for text in reference.get("assertions", [])],
                    }
                },
            }
        )

    cloudwatch: dict[str, Any] = {
        "logGroupNames": ["aws/spans", args.log_group],
        "filterConfig": {"sessionIds": session_ids},
    }
    if args.service_name:
        cloudwatch["serviceNames"] = [args.service_name]

    client = boto3.client("bedrock-agentcore", region_name=args.region)
    response = client.start_batch_evaluation(
        batchEvaluationName=args.name or f"judge_calibration_{uuid.uuid4().hex[:8]}",
        evaluators=[{"evaluatorId": evaluator_id} for evaluator_id in evaluator_ids],
        dataSourceConfig={"cloudWatchLogs": cloudwatch},
        evaluationMetadata={"sessionMetadata": session_metadata},
        clientToken=str(uuid.uuid4()),
    )
    batch_id = response["batchEvaluationId"]
    print(f"batchEvaluationId: {batch_id}")

    if not args.wait:
        write_json(args.output, response)
        print(args.output)
        return

    terminal = {"COMPLETED", "COMPLETED_WITH_ERRORS", "FAILED", "STOPPED"}
    while True:
        result = client.get_batch_evaluation(batchEvaluationId=batch_id)
        print(f"status: {result['status']}")
        if result["status"] in terminal:
            write_json(args.output, result)
            print(args.output)
            return
        time.sleep(args.poll_interval)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--region", default="us-east-1")
    subcommands = parser.add_subparsers(dest="command", required=True)

    export = subcommands.add_parser("export-sessions", help="Export raw AgentCore spans from CloudWatch")
    export.add_argument("--sessions", type=Path, required=True, help="JSON manifest with session IDs and time windows")
    export.add_argument("--log-group", required=True)
    export.add_argument("--max-wait", type=int, default=60)
    export.add_argument("--poll-interval", type=int, default=10)
    export.add_argument("--output", type=Path, default=Path("output/exported_sessions.json"))
    export.set_defaults(handler=export_sessions)

    evaluator = subcommands.add_parser("create-evaluator", help="Create a versioned custom evaluator")
    evaluator.add_argument("--config", type=Path, required=True)
    evaluator.add_argument("--output", type=Path, default=Path("output/evaluator.json"))
    evaluator.set_defaults(handler=create_evaluator)

    batch = subcommands.add_parser("start-batch", help="Run candidate evaluators on frozen sessions")
    batch.add_argument("--human-reference", type=Path, required=True)
    batch.add_argument("--evaluator-id", action="append", required=True)
    batch.add_argument("--log-group", required=True)
    batch.add_argument("--service-name")
    batch.add_argument("--name")
    batch.add_argument("--wait", action="store_true")
    batch.add_argument("--poll-interval", type=int, default=30)
    batch.add_argument("--output", type=Path, default=Path("output/batch_evaluation.json"))
    batch.set_defaults(handler=start_batch)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
