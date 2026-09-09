#!/usr/bin/env python3
"""Run the AgentCore-backed human-aligned LLM judge calibration workflow."""

from __future__ import annotations

import argparse
import json
import threading
import time
import uuid
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
DEFAULT_AGENT_CONFIG = ROOT.parent / "utils" / "agent_config.json"
DEFAULT_DATASET = ROOT / "data" / "hr_calibration_dataset.json"
DEFAULT_OUTPUT = ROOT / "output"


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, default=str) + "\n", encoding="utf-8")


def as_jsonable(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump()
    if hasattr(value, "to_dict"):
        return value.to_dict()
    if isinstance(value, dict):
        return {str(key): as_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [as_jsonable(item) for item in value]
    if hasattr(value, "__dict__"):
        return {
            key: as_jsonable(item)
            for key, item in vars(value).items()
            if not key.startswith("_")
        }
    return value


def dataset_examples(dataset_document: dict[str, Any]) -> list[dict[str, Any]]:
    try:
        return dataset_document["source"]["inlineExamples"]["examples"]
    except KeyError as error:
        raise ValueError("Dataset must use the AGENTCORE_EVALUATION_PREDEFINED_V1 schema") from error


def normalize_expected_trajectory(value: Any) -> list[str]:
    if isinstance(value, dict):
        return list(value.get("toolNames", []))
    return list(value or [])


def build_sdk_dataset(dataset_document: dict[str, Any]) -> Any:
    from bedrock_agentcore.evaluation import Dataset, PredefinedScenario, Turn

    scenarios = []
    for example in dataset_examples(dataset_document):
        scenarios.append(
            PredefinedScenario(
                scenario_id=example["scenario_id"],
                turns=[
                    Turn(
                        input=turn["input"],
                        expected_response=turn.get("expected_response"),
                    )
                    for turn in example["turns"]
                ],
                expected_trajectory=normalize_expected_trajectory(example.get("expected_trajectory")) or None,
                assertions=example.get("assertions") or None,
            )
        )
    return Dataset(scenarios=scenarios)


def decode_agent_response(response: dict[str, Any]) -> str:
    raw = response["response"].read().decode("utf-8")
    parts: list[str] = []
    for line in raw.splitlines():
        if not line.startswith("data: "):
            continue
        chunk: Any = line[len("data: ") :]
        try:
            chunk = json.loads(chunk)
        except json.JSONDecodeError:
            pass
        parts.append(str(chunk))
    return "".join(parts).strip() if parts else raw.strip()


def recursive_value(value: Any, candidate_keys: set[str]) -> Any:
    if isinstance(value, dict):
        for key, item in value.items():
            if key in candidate_keys:
                return item
        for item in value.values():
            found = recursive_value(item, candidate_keys)
            if found is not None:
                return found
    elif isinstance(value, list):
        for item in value:
            found = recursive_value(item, candidate_keys)
            if found is not None:
                return found
    return None


def parse_json_value(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    stripped = value.strip()
    if not stripped or stripped[0] not in "[{":
        return value
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        return value


def span_attributes(span: dict[str, Any]) -> dict[str, Any]:
    attributes = span.get("attributes", {})
    if isinstance(attributes, list):
        return {
            item.get("key"): recursive_value(
                item.get("value"),
                {"stringValue", "intValue", "doubleValue"},
            )
            for item in attributes
            if isinstance(item, dict) and item.get("key")
        }
    return attributes if isinstance(attributes, dict) else {}


def event_payloads(span: dict[str, Any]) -> list[dict[str, Any]]:
    events = span.get("span_events") or span.get("events") or []
    return [event for event in events if isinstance(event, dict)]


def extract_tool_calls(spans: list[Any]) -> list[dict[str, Any]]:
    tools = []
    for raw_span in spans:
        span = as_jsonable(raw_span)
        if not isinstance(span, dict):
            continue
        attributes = span_attributes(span)
        operation = attributes.get("gen_ai.operation.name") or span.get("name", "")
        if operation != "execute_tool" and not str(operation).startswith("execute_tool"):
            continue

        name = (
            attributes.get("gen_ai.tool.name")
            or str(span.get("name", "")).removeprefix("execute_tool ").strip()
        )
        tool_input = recursive_value(
            event_payloads(span),
            {"input", "body.input", "gen_ai.tool.message"},
        )
        tool_output = recursive_value(
            event_payloads(span),
            {"output", "body.output", "gen_ai.choice"},
        )
        tools.append(
            {
                "name": name or "unknown_tool",
                "input": parse_json_value(tool_input) if tool_input is not None else {},
                "output": parse_json_value(tool_output) if tool_output is not None else {},
                "status": str(attributes.get("otel.status_code", "success")).lower(),
            }
        )
    return tools


def extract_trace_id(spans: list[Any]) -> str:
    for raw_span in spans:
        span = as_jsonable(raw_span)
        if not isinstance(span, dict):
            continue
        trace_id = recursive_value(span, {"trace_id", "traceId"})
        if trace_id:
            return str(trace_id)
    return ""


def reference_from_example(example: dict[str, Any]) -> dict[str, Any]:
    turns = example["turns"]
    expected_response = "\n".join(
        turn["expected_response"]
        for turn in turns
        if turn.get("expected_response")
    )
    return {
        "input": turns[0]["input"],
        "expected_response": expected_response,
        "expected_trajectory": normalize_expected_trajectory(example.get("expected_trajectory")),
        "assertions": example.get("assertions", []),
    }


def build_review_bundle(
    examples: list[dict[str, Any]],
    invocation_records: dict[str, list[dict[str, str]]],
    session_ids: dict[str, str],
    spans_by_session: dict[str, list[Any]],
) -> dict[str, Any]:
    cases = []
    for example in examples:
        case_id = example["scenario_id"]
        session_id = session_ids[case_id]
        metadata = example.get("metadata", {})
        turns = []
        for invocation in invocation_records.get(session_id, []):
            turns.append({"role": "user", "content": invocation["input"]})
            turns.append({"role": "assistant", "content": invocation["output"]})
        spans = spans_by_session.get(session_id, [])
        cases.append(
            {
                "case_id": case_id,
                "session_id": session_id,
                "trace_id": extract_trace_id(spans),
                "title": metadata.get("title", case_id),
                "risk": metadata.get("risk", "medium"),
                "intent": metadata.get("intent", "general"),
                "selection_reason": metadata.get(
                    "selection_reason",
                    "Selected from the calibration dataset for independent review.",
                ),
                "turns": turns,
                "tools": extract_tool_calls(spans),
                "reference": reference_from_example(example),
            }
        )
    return {
        "schema_version": "1.0",
        "description": "AgentCore sessions generated from the HR calibration dataset.",
        "cases": cases,
    }


def build_reference_resolutions(examples: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "schema_version": "1.0",
        "description": "Expected outcomes and assertions from the calibration dataset.",
        "resolutions": {
            example["scenario_id"]: reference_from_example(example)
            for example in examples
        },
    }


def generate_sessions(args: argparse.Namespace) -> None:
    import boto3
    from bedrock_agentcore.evaluation import (
        AgentInvokerInput,
        AgentInvokerOutput,
        CloudWatchAgentSpanCollector,
    )
    from bedrock_agentcore.evaluation.runner.batch.batch_evaluation_models import (
        BatchEvaluationRunConfig,
        BatchEvaluatorConfig,
        CloudWatchDataSourceConfig,
    )
    from bedrock_agentcore.evaluation.runner.batch.batch_evaluation_runner import (
        BatchEvaluationRunner,
    )

    agent_config = load_json(args.agent_config)
    dataset_document = load_json(args.dataset)
    examples = dataset_examples(dataset_document)
    dataset = build_sdk_dataset(dataset_document)

    prompt_to_case = {
        turn["input"]: example["scenario_id"]
        for example in examples
        for turn in example["turns"]
    }
    invocation_records: dict[str, list[dict[str, str]]] = defaultdict(list)
    session_ids: dict[str, str] = {}
    lock = threading.Lock()
    runtime_client = boto3.client("bedrock-agentcore", region_name=args.region)

    def agent_invoker(invoker_input: AgentInvokerInput) -> AgentInvokerOutput:
        prompt = invoker_input.payload
        body = {"prompt": prompt} if isinstance(prompt, str) else prompt
        response = runtime_client.invoke_agent_runtime(
            agentRuntimeArn=agent_config["agent_arn"],
            qualifier="DEFAULT",
            runtimeSessionId=invoker_input.session_id,
            payload=json.dumps(body).encode("utf-8"),
        )
        output = decode_agent_response(response)
        with lock:
            invocation_records[invoker_input.session_id].append(
                {"input": str(prompt), "output": output}
            )
            case_id = prompt_to_case.get(str(prompt))
            if case_id:
                session_ids[case_id] = invoker_input.session_id
        return AgentInvokerOutput(agent_output=output)

    service_name = f"{agent_config['agent_id']}.DEFAULT"
    config = BatchEvaluationRunConfig(
        batch_evaluation_name=args.name or f"judge_calibration_seed_{uuid.uuid4().hex[:8]}",
        evaluator_config=BatchEvaluatorConfig(
            evaluator_ids=["Builtin.GoalSuccessRate"],
        ),
        data_source=CloudWatchDataSourceConfig(
            service_names=[service_name],
            log_group_names=["aws/spans", agent_config["cw_log_group"]],
            ingestion_delay_seconds=args.ingestion_delay,
        ),
        polling_timeout_seconds=args.timeout,
        polling_interval_seconds=args.poll_interval,
    )

    runner = BatchEvaluationRunner(region=args.region)
    result = runner.run_dataset_evaluation(
        config=config,
        dataset=dataset,
        agent_invoker=agent_invoker,
    )
    write_json(args.output_dir / "generation_batch.json", as_jsonable(result))
    write_json(
        args.output_dir / "generation_evaluation_events.json",
        runner.fetch_evaluation_events(result),
    )

    missing = sorted(
        example["scenario_id"]
        for example in examples
        if example["scenario_id"] not in session_ids
    )
    if missing:
        raise RuntimeError(f"No session ID was recorded for: {', '.join(missing)}")

    now = datetime.now(timezone.utc)
    collector = CloudWatchAgentSpanCollector(
        log_group_name=agent_config["cw_log_group"],
        region=args.region,
        max_wait_seconds=args.span_wait,
        poll_interval_seconds=args.poll_interval,
    )
    spans_by_session = {}
    for session_id in session_ids.values():
        spans_by_session[session_id] = collector.collect(
            session_id=session_id,
            start_time=now - timedelta(hours=args.lookback_hours),
            end_time=now + timedelta(minutes=5),
        )

    write_json(
        args.output_dir / "review_cases.json",
        build_review_bundle(
            examples,
            dict(invocation_records),
            session_ids,
            spans_by_session,
        ),
    )
    write_json(
        args.output_dir / "reference_resolutions.json",
        build_reference_resolutions(examples),
    )
    write_json(
        args.output_dir / "session_manifest.json",
        {
            "schema_version": "1.0",
            "agent_id": agent_config["agent_id"],
            "agent_arn": agent_config["agent_arn"],
            "service_name": service_name,
            "log_group": agent_config["cw_log_group"],
            "cases": [
                {
                    "case_id": example["scenario_id"],
                    "session_id": session_ids[example["scenario_id"]],
                    "reference": reference_from_example(example),
                }
                for example in examples
            ],
        },
    )
    write_json(
        args.output_dir / "raw_spans.json",
        {
            session_id: as_jsonable(spans)
            for session_id, spans in spans_by_session.items()
        },
    )
    print(f"Generated {len(examples)} AgentCore sessions.")
    print(f"Review bundle: {args.output_dir / 'review_cases.json'}")


def create_evaluator(args: argparse.Namespace) -> None:
    import boto3

    config = load_json(args.config)
    client = boto3.client("bedrock-agentcore-control", region_name=args.region)
    response = client.create_evaluator(**config)
    write_json(args.output, response)
    print(f"evaluatorId: {response['evaluatorId']}")


def run_on_demand(args: argparse.Namespace) -> None:
    from bedrock_agentcore.evaluation import EvaluationClient, ReferenceInputs

    manifest = load_json(args.session_manifest)
    case = next(
        (item for item in manifest["cases"] if item["case_id"] == args.case_id),
        None,
    )
    if not case:
        raise ValueError(f"Unknown case ID: {args.case_id}")
    reference = case["reference"]
    client = EvaluationClient(region_name=args.region)
    results = client.run(
        evaluator_ids=args.evaluator_id,
        session_id=case["session_id"],
        agent_id=manifest["agent_id"],
        look_back_time=timedelta(hours=args.lookback_hours),
        reference_inputs=ReferenceInputs(
            expected_response=reference.get("expected_response"),
            expected_trajectory=reference.get("expected_trajectory") or None,
            assertions=reference.get("assertions") or None,
        ),
    )
    write_json(args.output, results)
    print(args.output)


def start_frozen_batch(args: argparse.Namespace) -> None:
    import boto3

    manifest = load_json(args.session_manifest)
    session_metadata = []
    session_ids = []
    for case in manifest["cases"]:
        reference = case["reference"]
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
                                "expectedResponse": {
                                    "text": reference["expected_response"]
                                },
                            }
                        ],
                        "expectedTrajectory": {
                            "toolNames": reference.get("expected_trajectory", []),
                        },
                        "assertions": [
                            {"text": text}
                            for text in reference.get("assertions", [])
                        ],
                    }
                },
            }
        )

    client = boto3.client("bedrock-agentcore", region_name=args.region)
    response = client.start_batch_evaluation(
        batchEvaluationName=args.name or f"judge_calibration_{uuid.uuid4().hex[:8]}",
        evaluators=[
            {"evaluatorId": evaluator_id}
            for evaluator_id in args.evaluator_id
        ],
        dataSourceConfig={
            "cloudWatchLogs": {
                "serviceNames": [manifest["service_name"]],
                "logGroupNames": ["aws/spans", manifest["log_group"]],
                "filterConfig": {"sessionIds": session_ids},
            }
        },
        evaluationMetadata={"sessionMetadata": session_metadata},
        clientToken=str(uuid.uuid4()),
    )
    batch_id = response["batchEvaluationId"]
    print(f"batchEvaluationId: {batch_id}")

    if args.wait:
        terminal = {"COMPLETED", "COMPLETED_WITH_ERRORS", "FAILED", "STOPPED"}
        while True:
            response = client.get_batch_evaluation(batchEvaluationId=batch_id)
            print(f"status: {response['status']}")
            if response["status"] in terminal:
                break
            time.sleep(args.poll_interval)

    write_json(args.output, response)
    print(args.output)


def cloudwatch_events(
    logs_client: Any,
    log_group: str,
    log_stream: str,
) -> list[dict[str, Any]]:
    events = []
    token = None
    while True:
        request = {
            "logGroupName": log_group,
            "logStreamName": log_stream,
            "startFromHead": True,
        }
        if token:
            request["nextToken"] = token
        response = logs_client.get_log_events(**request)
        events.extend(response.get("events", []))
        next_token = response.get("nextForwardToken")
        if not next_token or next_token == token:
            return events
        token = next_token


def event_attributes(message: Any) -> dict[str, Any]:
    if isinstance(message, str):
        try:
            message = json.loads(message)
        except json.JSONDecodeError:
            return {}
    attributes = recursive_value(message, {"attributes"})
    if isinstance(attributes, dict):
        return attributes
    if isinstance(attributes, list):
        return span_attributes({"attributes": attributes})
    return {}


def convert_evaluation_events(
    events: list[dict[str, Any]],
    manifest: dict[str, Any],
) -> dict[str, Any]:
    case_by_session = {
        item["session_id"]: item["case_id"]
        for item in manifest["cases"]
    }
    grouped: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for event in events:
        message = event.get("message", event)
        attributes = event_attributes(message)
        session_id = (
            attributes.get("session.id")
            or attributes.get("gen_ai.session.id")
            or recursive_value(message, {"sessionId", "session_id"})
        )
        evaluator_id = (
            attributes.get("gen_ai.evaluation.name")
            or recursive_value(message, {"evaluatorId", "evaluator_id"})
        )
        score = attributes.get("gen_ai.evaluation.score.value")
        if score is None:
            score = recursive_value(message, {"value", "score"})
        if session_id in case_by_session and evaluator_id and score is not None:
            grouped[str(evaluator_id)][case_by_session[str(session_id)]].append(
                {
                    "score": float(score),
                    "input_tokens": int(
                        attributes.get("gen_ai.usage.input_tokens", 0) or 0
                    ),
                    "output_tokens": int(
                        attributes.get("gen_ai.usage.output_tokens", 0) or 0
                    ),
                    "latency_ms": float(
                        attributes.get("gen_ai.evaluation.latency_ms", 0) or 0
                    ),
                }
            )

    candidates = []
    for evaluator_id, cases in sorted(grouped.items()):
        case_scores = {}
        for case_id, values in cases.items():
            scores = [item["score"] for item in values]
            case_scores[case_id] = {
                "score": sum(scores) / len(scores),
                "runs": scores,
                "input_tokens": sum(item["input_tokens"] for item in values),
                "output_tokens": sum(item["output_tokens"] for item in values),
                "latency_ms": (
                    sum(item["latency_ms"] for item in values) / len(values)
                ),
            }
        candidates.append(
            {
                "candidate_id": evaluator_id,
                "description": "AgentCore batch evaluation result.",
                "case_scores": case_scores,
            }
        )
    return {
        "schema_version": "1.0",
        "description": (
            "Per-session candidate judge results exported from "
            "AgentCore batch evaluation."
        ),
        "candidates": candidates,
    }


def fetch_batch_results(args: argparse.Namespace) -> None:
    import boto3

    eval_client = boto3.client("bedrock-agentcore", region_name=args.region)
    logs_client = boto3.client("logs", region_name=args.region)
    result = eval_client.get_batch_evaluation(
        batchEvaluationId=args.batch_id
    )
    output = result.get("outputConfig", {}).get("cloudWatchConfig", {})
    if not output:
        raise RuntimeError(
            "Batch evaluation does not contain a CloudWatch output location"
        )
    events = cloudwatch_events(
        logs_client,
        output["logGroupName"],
        output["logStreamName"],
    )
    manifest = load_json(args.session_manifest)
    write_json(args.raw_output, events)
    write_json(args.output, convert_evaluation_events(events, manifest))
    print(args.output)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--region", default="us-east-1")
    subcommands = parser.add_subparsers(dest="command", required=True)

    generate = subcommands.add_parser(
        "generate-sessions",
        help=(
            "Invoke the shared HR Assistant and generate real "
            "AgentCore calibration sessions"
        ),
    )
    generate.add_argument(
        "--agent-config",
        type=Path,
        default=DEFAULT_AGENT_CONFIG,
    )
    generate.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    generate.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    generate.add_argument("--name")
    generate.add_argument("--ingestion-delay", type=int, default=180)
    generate.add_argument("--span-wait", type=int, default=120)
    generate.add_argument("--lookback-hours", type=int, default=2)
    generate.add_argument("--timeout", type=int, default=1800)
    generate.add_argument("--poll-interval", type=int, default=30)
    generate.set_defaults(handler=generate_sessions)

    evaluator = subcommands.add_parser(
        "create-evaluator",
        help="Create one versioned custom evaluator",
    )
    evaluator.add_argument("--config", type=Path, required=True)
    evaluator.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT / "evaluator.json",
    )
    evaluator.set_defaults(handler=create_evaluator)

    on_demand = subcommands.add_parser(
        "run-on-demand",
        help="Run candidate judges against one frozen disagreement case",
    )
    on_demand.add_argument(
        "--session-manifest",
        type=Path,
        default=DEFAULT_OUTPUT / "session_manifest.json",
    )
    on_demand.add_argument("--case-id", required=True)
    on_demand.add_argument("--evaluator-id", action="append", required=True)
    on_demand.add_argument("--lookback-hours", type=int, default=2)
    on_demand.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT / "on_demand_results.json",
    )
    on_demand.set_defaults(handler=run_on_demand)

    batch = subcommands.add_parser(
        "start-frozen-batch",
        help="Run candidate judges against the frozen calibration sessions",
    )
    batch.add_argument(
        "--session-manifest",
        type=Path,
        default=DEFAULT_OUTPUT / "session_manifest.json",
    )
    batch.add_argument("--evaluator-id", action="append", required=True)
    batch.add_argument("--name")
    batch.add_argument("--wait", action="store_true")
    batch.add_argument("--poll-interval", type=int, default=30)
    batch.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT / "batch_evaluation.json",
    )
    batch.set_defaults(handler=start_frozen_batch)

    fetch = subcommands.add_parser(
        "fetch-batch-results",
        help=(
            "Export per-session judge scores from the batch "
            "evaluation log stream"
        ),
    )
    fetch.add_argument("--batch-id", required=True)
    fetch.add_argument(
        "--session-manifest",
        type=Path,
        default=DEFAULT_OUTPUT / "session_manifest.json",
    )
    fetch.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT / "judge_results.json",
    )
    fetch.add_argument(
        "--raw-output",
        type=Path,
        default=DEFAULT_OUTPUT / "batch_events.json",
    )
    fetch.set_defaults(handler=fetch_batch_results)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
