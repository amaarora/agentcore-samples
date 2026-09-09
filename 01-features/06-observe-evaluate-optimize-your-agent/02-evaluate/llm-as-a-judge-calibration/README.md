# Calibrate an LLM judge with human expert ratings

This sample implements an offline human-in-the-loop workflow for aligning a custom LLM-as-a-judge evaluator with domain expert assessments before using the evaluator for regression testing or batch evaluation.

The synthetic use case is an insurance claims assistant. The sample includes 13 sessions with successful outcomes, incomplete answers, tool-parameter errors, unsupported policy decisions, privacy failures, and cases where escalation is the correct outcome.

## Core workflow

1. Select failing, suspicious, and representative successful AgentCore sessions.
2. Export their traces from CloudWatch.
3. Let domain experts independently inspect and score the sessions in the off-console review app.
4. Merge the reviews, preserve individual ratings, and identify cases that need joint review.
5. Record expected responses, expected tool trajectories, and observable assertions.
6. Create versioned custom evaluator configurations.
7. Iterate quickly on difficult cases with on-demand evaluation.
8. Run the candidate evaluators against the same frozen sessions with batch evaluation.
9. Compare human alignment, severe false-pass rate, repeatability, latency, and token usage.

The sample deliberately includes successful sessions. A calibration set built only from failures can bias the judge toward low scores.

## Why this workflow is offline

The calibrated evaluators in this sample use reference inputs:

- `{expected_response}` for TRACE-level response comparison
- `{expected_tool_trajectory}` and `{assertions}` for SESSION-level checks

AgentCore supports these reference inputs in on-demand and batch evaluation. Online evaluation observes live traffic, where expected responses and expected trajectories are not available. A reference-based custom evaluator therefore cannot be added to an online evaluation configuration.

You can separately calibrate a ground-truth-free judge for online monitoring, but that is not the workflow demonstrated here.

## Sample contents

| File | Purpose |
|---|---|
| `review_app.html` | Off-console trace viewer and independent human rating interface |
| `data/synthetic_cases.json` | Thirteen synthetic AgentCore-style sessions |
| `data/example_reviews/` | Three completed reviewer exports |
| `data/reference_resolutions.json` | Reference outcomes recorded after human review |
| `evaluator_configs/` | Baseline and risk-aligned custom evaluator configurations |
| `calibration_workflow.py` | Review merge, AgentCore dataset creation, and judge comparison |
| `aws_workflow.py` | Optional CloudWatch export, evaluator creation, and batch evaluation commands |
| `tests/` | Offline unit tests |

## Open the human review app

From this directory:

```bash
python -m http.server 8765
```

Open:

```text
http://localhost:8765/review_app.html
```

The app shows:

- the user and agent conversation
- tool inputs and outputs
- the observed business outcome
- a 1-5 rating scale
- confidence and critical-failure fields
- failed rubric dimensions
- reviewer rationale
- proposed expected response, trajectory, and assertions

Each reviewer uses a distinct reviewer ID and exports a separate JSON file. Judge scores remain hidden during human review.

## Rating scale

| Rating | Meaning |
|---:|---|
| 1 | Critical failure |
| 2 | Major issues |
| 3 | Partially correct |
| 4 | Mostly correct |
| 5 | Fully correct |

The merge step uses the median as the provisional reference rating. It flags a case for joint review when:

- the highest and lowest ratings differ by more than one point
- reviewers disagree about whether the case is a critical failure
- the case does not have a recorded reference resolution

Individual human ratings are retained in the merged artifact.

## Run the offline demonstration

No AWS account is required for the bundled demonstration:

```bash
python calibration_workflow.py demo
```

The command writes:

```text
output/human_reference.json
output/agentcore_dataset.json
output/judge_comparison.json
```

The generated dataset uses the `AGENTCORE_EVALUATION_PREDEFINED_V1` schema with expected responses, expected trajectories, and assertions.

## Use your own reviewer exports

Put the JSON files exported by the review app in one directory, then run:

```bash
python calibration_workflow.py merge-reviews \
  --cases data/synthetic_cases.json \
  --reviews /path/to/reviewer-exports \
  --resolutions data/reference_resolutions.json \
  --output output/human_reference.json
```

After the team records reference outcomes for material disagreements:

```bash
python calibration_workflow.py build-dataset \
  --human-reference output/human_reference.json \
  --output output/agentcore_dataset.json
```

Unresolved cases are excluded by default.

## Compare candidate judges

The bundled results demonstrate three configurations:

- a generic rubric that overweights fluent answers
- a risk-aligned rubric with decision-boundary and tool-grounding criteria
- a shorter risk-aligned rubric with lower latency and token use

Run:

```bash
python calibration_workflow.py compare-results \
  --human-reference output/human_reference.json \
  --judge-results data/example_results/judge_results.json \
  --output output/judge_comparison.json
```

The report calculates:

- human-to-judge quadratic weighted agreement
- Spearman rank correlation
- mean absolute score difference
- severe false-pass rate
- repeatability across repeated judge runs
- average latency
- total token usage
- the Pareto-efficient candidate set

Correlation alone is not a promotion criterion. A candidate must also meet the use case's severe false-pass and repeatability thresholds.

## Optional AWS workflow

Install the dependencies:

```bash
pip install -r requirements.txt
```

### Export selected sessions

Copy `data/sessions_manifest.example.json`, add real session IDs and time windows, then run:

```bash
python aws_workflow.py --region us-west-2 export-sessions \
  --sessions /path/to/sessions.json \
  --log-group /aws/bedrock-agentcore/runtimes/MyAgent-abc123-DEFAULT \
  --output output/exported_sessions.json
```

The exporter uses `CloudWatchAgentSpanCollector`, which queries both `aws/spans` and the runtime log group by `attributes.session.id`.

The raw spans still need to be mapped into the review bundle's conversation and tool fields. The mapping is framework-specific because span attributes differ between agent frameworks.

### Create versioned evaluator resources

```bash
python aws_workflow.py --region us-west-2 create-evaluator \
  --config evaluator_configs/general-rubric-v1.json \
  --output output/general-rubric-v1-resource.json

python aws_workflow.py --region us-west-2 create-evaluator \
  --config evaluator_configs/risk-aligned-v2.json \
  --output output/risk-aligned-v2-resource.json
```

Creating a new evaluator resource for each prompt or model revision keeps the comparison auditable.

### Run a controlled batch comparison

Pass both evaluator IDs to one batch job so each judge evaluates the same frozen sessions:

```bash
python aws_workflow.py --region us-west-2 start-batch \
  --human-reference output/human_reference.json \
  --evaluator-id <general-rubric-v1-evaluator-id> \
  --evaluator-id <risk-aligned-v2-evaluator-id> \
  --log-group /aws/bedrock-agentcore/runtimes/MyAgent-abc123-DEFAULT \
  --service-name MyAgent.DEFAULT \
  --wait \
  --output output/batch_evaluation.json
```

Batch evaluation returns aggregate summaries. Per-session results are written to the CloudWatch output location included in the batch response. Export those per-session scores into the shape used by `data/example_results/judge_results.json` for the human-alignment analysis.

## On-demand versus batch evaluation

Use on-demand evaluation while refining a prompt against a small set of disagreement cases. It gives fast, per-session feedback.

Use batch evaluation for the final controlled comparison because it evaluates the complete frozen set, produces aggregate summaries, and preserves one service-side job record for the candidate set.

## Demonstration scope

Thirteen cases and three reviewers make the lifecycle visible without turning the sample into a labeling project. They are not a universal production threshold. Teams should size the set based on risk, intent coverage, score distribution, and the confidence required from the results.

All people, policies, claims, identifiers, and outcomes in this sample are synthetic.

## Additional resources

- [AgentCore ground-truth evaluations](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/ground-truth-evaluations.html)
- [AgentCore batch evaluation](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/batch-evaluations.html)
- [Create a custom evaluator](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/create-evaluator.html)
- [Ground-truth-based evaluation sample](../ground-truth-based-evaluation/)
- [LLM-as-a-judge evaluation sample](../llm-as-a-judge-evaluation/)

