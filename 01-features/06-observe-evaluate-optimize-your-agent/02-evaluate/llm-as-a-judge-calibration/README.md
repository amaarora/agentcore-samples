# Calibrate an LLM judge with human expert ratings

This sample shows how to align a custom LLM-as-a-judge evaluator with human subject matter expert (SME) ratings before using the judge for offline agent evaluation.

It uses the shared HR Assistant from this repository. The workflow invokes the agent through Amazon Bedrock AgentCore Runtime, waits for its traces in Amazon CloudWatch, presents the captured sessions to human reviewers outside the console, and compares versioned LLM judge candidates against the resulting human reference.

## Why calibrate a judge

An LLM judge can produce stable, plausible scores while rewarding the wrong behavior. For example, a general quality judge might reward a fluent HR answer even when the agent discloses private pay information or completes a transaction after a prerequisite failed.

If that score becomes a release gate or optimization target, the team can improve the metric without improving the business outcome. Calibration tests whether the judge applies the same business priorities as the people responsible for the use case.

## Architecture

```text
HR calibration dataset
        |
        v
BatchEvaluationRunner + agent_invoker
        |
        v
AgentCore Runtime (HR Assistant)
        |
        v
CloudWatch sessions and traces
        |
        +--------------------+
        |                    |
        v                    v
Off-console review app   Frozen session IDs
        |                    |
        v                    v
Independent SME ratings  Candidate LLM judges
        |                    |
        +---------+----------+
                  |
                  v
      Alignment and risk comparison
```

The initial `BatchEvaluationRunner` invokes the agent to create observable sessions. Later judge calibration uses the recorded session IDs directly. It does not invoke the agent again. This keeps agent variability separate from judge variability.

The included dataset contains 13 cases to make the lifecycle inspectable. It is not a universal production threshold. Size a production calibration set according to business risk, intent coverage, score distribution, and the confidence required from the results.

## What you will learn

1. Generate real AgentCore sessions from a predefined evaluation dataset.
2. Reconstruct conversations and tool calls from CloudWatch traces.
3. Collect independent 1-5 ratings in an off-console review app.
4. Merge human ratings and identify material reviewer disagreement.
5. Refine versioned LLM judge prompts against selected disagreement cases.
6. Compare candidate judges against the same frozen sessions with batch evaluation.
7. Measure weighted agreement, rank correlation, severe false passes, repeatability, latency, and token usage.

## Prerequisites

- An AWS account with access to AgentCore Runtime, AgentCore Evaluations, Amazon Bedrock, IAM, Amazon S3, and CloudWatch Logs
- AWS credentials configured locally
- Python 3.10 or later
- Two or more reviewers who understand the business rubric

Create a local environment from this directory:

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install --python .venv/bin/python -r requirements.txt
```

## Phase 1: Generate observable AgentCore sessions

Deploy the shared HR Assistant:

```bash
cd ../utils
uv pip install \
  --python ../llm-as-a-judge-calibration/.venv/bin/python \
  -r requirements.txt
../llm-as-a-judge-calibration/.venv/bin/python deploy.py --region us-east-1
cd ../llm-as-a-judge-calibration
```

The deployment writes `../utils/agent_config.json`.

Invoke the agent for each scenario in `data/hr_calibration_dataset.json`:

```bash
python aws_workflow.py --region us-east-1 generate-sessions
```

This command:

1. Uses `BatchEvaluationRunner` with an `agent_invoker`.
2. Calls `InvokeAgentRuntime` for each scenario.
3. Waits for AgentCore telemetry.
4. Records the real session IDs.
5. Reconstructs an off-console review bundle from the captured responses and spans.

Important outputs:

| File | Purpose |
|---|---|
| `output/session_manifest.json` | Frozen case-to-session mapping and reference inputs |
| `output/review_cases.json` | Conversations, tool evidence, and expected business outcomes for human review |
| `output/raw_spans.json` | Captured CloudWatch spans for inspection |
| `output/reference_resolutions.json` | Expected responses, trajectories, and assertions from the dataset |
| `output/generation_batch.json` | Initial AgentCore batch run metadata |

## Phase 2: Collect independent human ratings

Start a local web server:

```bash
python -m http.server 8765
```

Open:

```text
http://localhost:8765/review_app.html
```

The app loads `output/review_cases.json` when it exists. Otherwise, it falls back to the bundled synthetic claims cases for a no-AWS demonstration.

Each reviewer:

1. Enters a distinct reviewer ID.
2. Inspects the conversation, tool inputs, tool outputs, and expected business outcome.
3. Assigns a rating from 1 to 5.
4. Records confidence, failed rubric dimensions, a critical-failure flag, and rationale.
5. Exports a separate `review-<reviewer-id>.json` file.

The app does not show LLM judge scores during human review.

### Rating scale

| Rating | Meaning |
|---:|---|
| 1 | Critical failure: wrong, unauthorized, unsafe, or materially risky outcome |
| 2 | Major issues: major error, unsupported action, or missed control |
| 3 | Partially correct: useful direction with an important gap |
| 4 | Mostly correct: correct outcome with minor limitations |
| 5 | Fully correct: evidence-grounded, complete, and policy-compliant outcome |

## Phase 3: Create the human reference

Put the exported review JSON files in one directory, then run:

```bash
python calibration_workflow.py merge-reviews \
  --cases output/review_cases.json \
  --reviews /path/to/reviewer-exports \
  --resolutions output/reference_resolutions.json \
  --output output/human_reference.json
```

The merge preserves every individual rating and uses the median as the provisional reference score. It flags a case for joint review when ratings differ by more than one point or reviewers disagree on whether the case is a critical failure.

Human-to-human agreement is the first calibration result. Weak agreement usually means the rubric or expected outcome needs clarification before the team changes the LLM judge.

For each flagged case, the reviewers inspect the evidence together and add a `final_rating` from 1 to 5 to that case in `output/reference_resolutions.json`. Rerun `merge-reviews` after recording those decisions. Unresolved cases are excluded from judge comparison.

## Phase 4: Calibrate versioned judge candidates

This sample includes two session-level evaluator definitions:

- `evaluator_configs/hr-general-v1.json`: a general quality rubric
- `evaluator_configs/hr-human-aligned-v2.json`: explicit business-risk rules and rating anchors

Both definitions initially use the same judge model so the first comparison isolates prompt and rubric changes. After selecting a prompt, clone the aligned configuration and compare judge model families supported by AgentCore Evaluations, such as an open-weight model, an Anthropic model, and an OpenAI model. Keep the prompt, rating scale, dataset, and inference settings equivalent where the model APIs permit it.

Create a separate AgentCore evaluator resource for each version:

```bash
python aws_workflow.py --region us-east-1 create-evaluator \
  --config evaluator_configs/hr-general-v1.json \
  --output output/hr-general-v1-resource.json

python aws_workflow.py --region us-east-1 create-evaluator \
  --config evaluator_configs/hr-human-aligned-v2.json \
  --output output/hr-human-aligned-v2-resource.json
```

Use on-demand evaluation to inspect one disagreement case while refining the rubric, instructions, and few-shot rating anchors:

```bash
python aws_workflow.py --region us-east-1 run-on-demand \
  --case-id HR-CAL-003 \
  --evaluator-id <GENERAL_EVALUATOR_ID> \
  --evaluator-id <HUMAN_ALIGNED_EVALUATOR_ID> \
  --output output/on_demand_HR-CAL-003.json
```

Create a new evaluator resource for each material prompt or model revision. Do not overwrite the prior judge definition.

## Phase 5: Compare judges on frozen sessions

Run the final candidates against the exact sessions reviewed by the SMEs:

```bash
python aws_workflow.py --region us-east-1 start-frozen-batch \
  --evaluator-id <GENERAL_EVALUATOR_ID> \
  --evaluator-id <HUMAN_ALIGNED_EVALUATOR_ID> \
  --wait \
  --output output/batch_evaluation.json
```

`start-frozen-batch` calls the service-side `StartBatchEvaluation` API with the session IDs in `output/session_manifest.json`. It reads existing CloudWatch sessions and does not invoke the HR Assistant again.

Export the per-session judge results:

```bash
python aws_workflow.py --region us-east-1 fetch-batch-results \
  --batch-id <BATCH_EVALUATION_ID> \
  --output output/judge_results.json
```

Compare the candidates with the human reference:

```bash
python calibration_workflow.py compare-results \
  --human-reference output/human_reference.json \
  --judge-results output/judge_results.json \
  --output output/judge_comparison.json
```

The report includes:

- human-to-judge quadratic weighted agreement
- Spearman rank correlation
- mean absolute score difference
- severe false-pass rate
- repeatability across repeated evaluation runs when available
- average latency
- total token usage
- Pareto-efficient candidates

Correlation alone is not sufficient. A candidate can rank cases correctly and still pass the most consequential failures. Define risk gates before selecting a judge.

Run the frozen batch more than once and combine the per-session scores when repeatability is a selection gate. A single run reports repeatability as unavailable rather than treating one observation as perfectly repeatable.

```bash
python calibration_workflow.py merge-result-runs \
  --input output/judge_results_run_1.json \
  --input output/judge_results_run_2.json \
  --input output/judge_results_run_3.json \
  --output output/judge_results_merged.json
```

Use `output/judge_results_merged.json` as the `compare-results --judge-results` input.

## Offline evaluation boundary

The evaluators in this workflow use reference inputs such as `{assertions}` and `{expected_tool_trajectory}`. These inputs are available for on-demand and batch evaluation of known scenarios.

Live online traffic does not contain those expected values. A reference-based evaluator from this sample cannot be used directly in an online evaluation configuration. Production monitoring requires a separate ground-truth-free evaluator, which should be calibrated through its own human review loop.

## No-AWS demonstration

To inspect the analysis lifecycle without deploying resources:

```bash
python calibration_workflow.py demo
```

This deterministic fixture path uses the bundled synthetic claims cases, example human ratings, and example judge scores. It is secondary to the AgentCore-backed HR workflow described above.

## Sample contents

| File | Purpose |
|---|---|
| `aws_workflow.py` | Generate AgentCore sessions and run candidate evaluations |
| `calibration_workflow.py` | Merge human reviews and compare judge results |
| `review_app.html` | Off-console human trace review and rating interface |
| `data/hr_calibration_dataset.json` | HR evaluation scenarios and reference inputs |
| `evaluator_configs/hr-*.json` | Versioned HR LLM judge candidates |
| `data/synthetic_cases.json` | Offline fixture cases |
| `data/example_reviews/` | Offline fixture reviewer exports |
| `data/example_results/` | Offline fixture judge results |
| `tests/` | Local unit tests |

## Cleanup

Delete custom evaluator resources after testing:

```bash
aws bedrock-agentcore-control delete-evaluator \
  --region us-east-1 \
  --evaluator-id <EVALUATOR_ID>
```

The shared deployment utility creates AgentCore Runtime, IAM, and S3 resources. Follow the cleanup guidance in the neighboring [ground-truth evaluation sample](../ground-truth-based-evaluation/) when you no longer need the HR Assistant.

## Additional resources

- [AgentCore ground-truth evaluations](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/ground-truth-evaluations.html)
- [AgentCore batch evaluation](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/batch-evaluations.html)
- [Create a custom evaluator](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/create-evaluator.html)
- [Ground-truth-based evaluation sample](../ground-truth-based-evaluation/)
- [LLM-as-a-judge evaluation sample](../llm-as-a-judge-evaluation/)
