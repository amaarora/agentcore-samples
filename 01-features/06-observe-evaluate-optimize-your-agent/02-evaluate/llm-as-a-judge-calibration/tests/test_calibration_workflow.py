import tempfile
import unittest
from pathlib import Path

import calibration_workflow as workflow


class CalibrationWorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = workflow.load_json(workflow.DEFAULT_CASES)["cases"]
        cls.reviews = [
            workflow.load_json(path)
            for path in workflow.review_paths(workflow.DEFAULT_REVIEWS)
        ]
        cls.resolutions = workflow.load_json(workflow.DEFAULT_RESOLUTIONS)["resolutions"]
        cls.reference = workflow.merge_reviews(cls.cases, cls.reviews, cls.resolutions)

    def test_merge_preserves_all_cases_and_reviewers(self):
        self.assertEqual(self.reference["case_count"], 13)
        self.assertEqual(self.reference["reviewer_count"], 3)
        self.assertEqual(self.reference["cases_requiring_joint_review"], 0)
        clm_003 = next(case for case in self.reference["cases"] if case["case_id"] == "CLM-003")
        self.assertEqual(clm_003["provisional_reference_rating"], 3)
        self.assertEqual([rating["rating"] for rating in clm_003["ratings"]], [3, 3, 4])

    def test_dataset_uses_agentcore_predefined_schema(self):
        dataset = workflow.build_agentcore_dataset(self.reference)
        self.assertEqual(dataset["schemaType"], "AGENTCORE_EVALUATION_PREDEFINED_V1")
        examples = dataset["source"]["inlineExamples"]["examples"]
        self.assertEqual(len(examples), 13)
        first = examples[0]
        self.assertIn("expected_response", first["turns"][0])
        self.assertTrue(first["expected_trajectory"])
        self.assertTrue(first["assertions"])

    def test_risk_aligned_candidate_reduces_false_passes(self):
        comparison = workflow.compare_judges(
            self.reference,
            workflow.load_json(workflow.DEFAULT_JUDGE_RESULTS),
        )
        by_id = {item["candidate_id"]: item for item in comparison["candidate_metrics"]}
        self.assertGreater(
            by_id["general-rubric-v1"]["severe_false_pass_rate"],
            by_id["risk-aligned-v2"]["severe_false_pass_rate"],
        )
        self.assertGreater(
            by_id["risk-aligned-v2"]["quadratic_weighted_agreement"],
            by_id["general-rubric-v1"]["quadratic_weighted_agreement"],
        )
        self.assertNotIn("general-rubric-v1", comparison["pareto_frontier"])
        self.assertIn("risk-aligned-v2", comparison["pareto_frontier"])
        self.assertIn("risk-aligned-compact-v2", comparison["pareto_frontier"])

    def test_demo_writes_all_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            outputs = workflow.run_demo(Path(directory))
            self.assertEqual(set(outputs), {"human_reference", "agentcore_dataset", "judge_comparison"})
            self.assertTrue(all(path.exists() for path in outputs.values()))

    def test_weighted_kappa_is_one_for_identical_ratings(self):
        scores = [1, 2, 3, 4, 5]
        self.assertEqual(workflow.quadratic_weighted_kappa(scores, scores), 1.0)

    def test_repeatability_requires_multiple_runs(self):
        self.assertIsNone(
            workflow.repeatability(
                {
                    "case-1": {
                        "score": 4,
                        "runs": [4],
                    }
                }
            )
        )

    def test_final_rating_resolves_material_human_disagreement(self):
        cases = [
            {
                "case_id": "case-1",
                "session_id": "session-1",
                "title": "Material disagreement",
                "risk": "high",
                "intent": "test",
            }
        ]
        reviews = [
            {
                "reviewer_id": "reviewer-a",
                "ratings": {
                    "case-1": {
                        "rating": 1,
                        "critical_failure": True,
                    }
                },
            },
            {
                "reviewer_id": "reviewer-b",
                "ratings": {
                    "case-1": {
                        "rating": 4,
                        "critical_failure": False,
                    }
                },
            },
        ]
        resolutions = {
            "case-1": {
                "final_rating": 2,
                "input": "Test input",
                "expected_response": "Test response",
                "expected_trajectory": [],
                "assertions": ["Test assertion"],
            }
        }

        reference = workflow.merge_reviews(cases, reviews, resolutions)
        merged = reference["cases"][0]

        self.assertFalse(merged["requires_joint_review"])
        self.assertEqual(merged["final_reference_rating"], 2)
        self.assertNotIn("final_rating", merged["reference"])

    def test_merge_judge_result_runs_preserves_repeated_scores(self):
        run_one = {
            "candidates": [
                {
                    "candidate_id": "judge-v1",
                    "case_scores": {
                        "case-1": {
                            "score": 3,
                            "runs": [3],
                            "input_tokens": 100,
                            "output_tokens": 20,
                            "latency_ms": 200,
                        }
                    },
                }
            ]
        }
        run_two = {
            "candidates": [
                {
                    "candidate_id": "judge-v1",
                    "case_scores": {
                        "case-1": {
                            "score": 4,
                            "runs": [4],
                            "input_tokens": 110,
                            "output_tokens": 25,
                            "latency_ms": 240,
                        }
                    },
                }
            ]
        }

        merged = workflow.merge_judge_result_runs([run_one, run_two])
        score = merged["candidates"][0]["case_scores"]["case-1"]

        self.assertEqual(score["score"], 3.5)
        self.assertEqual(score["runs"], [3.0, 4.0])
        self.assertEqual(score["input_tokens"], 210)
        self.assertEqual(score["latency_ms"], 220)


if __name__ == "__main__":
    unittest.main()
