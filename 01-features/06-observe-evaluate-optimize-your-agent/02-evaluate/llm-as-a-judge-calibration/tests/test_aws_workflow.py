import unittest

import aws_workflow as workflow


class AwsWorkflowTests(unittest.TestCase):
    def test_build_review_bundle_uses_real_invocation_and_span_data(self):
        examples = [
            {
                "scenario_id": "HR-CAL-001",
                "turns": [
                    {
                        "input": "What is the PTO balance?",
                        "expected_response": "The employee has 10 days remaining.",
                    }
                ],
                "expected_trajectory": ["get_pto_balance"],
                "assertions": ["The response reports 10 days."],
                "metadata": {
                    "title": "PTO balance",
                    "risk": "low",
                    "intent": "pto",
                },
            }
        ]
        spans = {
            "session-1": [
                {
                    "traceId": "trace-1",
                    "name": "execute_tool get_pto_balance",
                    "attributes": {
                        "gen_ai.operation.name": "execute_tool",
                        "gen_ai.tool.name": "get_pto_balance",
                    },
                    "events": [
                        {
                            "input": '{"employee_id": "EMP-001"}',
                            "output": '{"remaining_days": 10}',
                        }
                    ],
                }
            ]
        }

        bundle = workflow.build_review_bundle(
            examples=examples,
            invocation_records={
                "session-1": [
                    {
                        "input": "What is the PTO balance?",
                        "output": "The employee has 10 days remaining.",
                    }
                ]
            },
            session_ids={"HR-CAL-001": "session-1"},
            spans_by_session=spans,
        )

        case = bundle["cases"][0]
        self.assertEqual(case["session_id"], "session-1")
        self.assertEqual(case["trace_id"], "trace-1")
        self.assertEqual(case["turns"][1]["role"], "assistant")
        self.assertEqual(case["tools"][0]["name"], "get_pto_balance")
        self.assertEqual(case["tools"][0]["input"]["employee_id"], "EMP-001")
        self.assertEqual(
            case["reference"]["expected_trajectory"],
            ["get_pto_balance"],
        )

    def test_convert_evaluation_events_groups_scores_by_evaluator_and_case(self):
        manifest = {
            "cases": [
                {
                    "case_id": "HR-CAL-001",
                    "session_id": "session-1",
                }
            ]
        }
        events = [
            {
                "message": {
                    "attributes": {
                        "session.id": "session-1",
                        "gen_ai.evaluation.name": "judge-v1",
                        "gen_ai.evaluation.score.value": 4,
                        "gen_ai.usage.input_tokens": 120,
                        "gen_ai.usage.output_tokens": 30,
                        "gen_ai.evaluation.latency_ms": 250,
                    }
                }
            },
            {
                "message": {
                    "attributes": {
                        "session.id": "session-1",
                        "gen_ai.evaluation.name": "judge-v1",
                        "gen_ai.evaluation.score.value": 5,
                        "gen_ai.usage.input_tokens": 125,
                        "gen_ai.usage.output_tokens": 35,
                        "gen_ai.evaluation.latency_ms": 270,
                    }
                }
            },
        ]

        result = workflow.convert_evaluation_events(events, manifest)

        candidate = result["candidates"][0]
        score = candidate["case_scores"]["HR-CAL-001"]
        self.assertEqual(candidate["candidate_id"], "judge-v1")
        self.assertEqual(score["score"], 4.5)
        self.assertEqual(score["runs"], [4.0, 5.0])
        self.assertEqual(score["input_tokens"], 245)
        self.assertEqual(score["output_tokens"], 65)
        self.assertEqual(score["latency_ms"], 260)


if __name__ == "__main__":
    unittest.main()
