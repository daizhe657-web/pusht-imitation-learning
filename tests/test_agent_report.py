"""报告完整性、方案约束及实际 LangChain 工具循环的离线检查。"""

import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx2

from robot_agent.agent_report import build_failure_facts, render_report, validate_proposal
from robot_agent.data_io import OUTPUTS


class AgentReportTests(unittest.TestCase):
    def setUp(self):
        base = (OUTPUTS / "agent_checks").resolve()
        base.mkdir(parents=True, exist_ok=True)
        temporary = tempfile.TemporaryDirectory(prefix="quality_", dir=base)
        self.root = Path(temporary.name).resolve()
        # 清理只针对已确认位于 D 盘本项目检查目录中的临时文件夹。
        if not self.root.is_relative_to(base):
            raise RuntimeError("Invalid temporary check directory")
        self.addCleanup(temporary.cleanup)
        self.batch_id = "batch_fixture"
        batch = self.root / "batch_evaluations" / self.batch_id
        source = batch / "analysis" / "failure_cases.json"
        source.parent.mkdir(parents=True)
        cases = []
        for seed in range(100, 105):
            folder = batch / "model" / f"seed_{seed}"
            folder.mkdir(parents=True)
            summary, trajectory = folder / "summary.json", folder / "trajectory.csv"
            summary.write_text("{}", encoding="utf-8")
            trajectory.write_text("step,coverage\n0,0.1\n", encoding="utf-8")
            static = seed in (100, 101, 103)
            cases.append({
                "case_id": f"{self.batch_id}/model/seed_{seed}", "policy": "model", "seed": seed,
                "label_description": "物体未明显移动" if static else "物体移动但最终覆盖率下降",
                "source_summary": str(summary), "trajectory": str(trajectory),
                "evidence": {"initial_coverage": 0.1, "final_coverage": 0.1 if static else 0.05, "coverage_gain": 0.0 if static else -0.05},
            })
        source.write_text(json.dumps({"failures": cases}), encoding="utf-8")
        (batch / "batch_summary.json").write_text(json.dumps({"batch_id": self.batch_id, "seeds": list(range(100, 105)), "max_steps": 300, "checkpoint": "fixture-only.pt"}), encoding="utf-8")
        self.result = {
            "batch_id": self.batch_id, "policy": "model", "failure_count": 5,
            "label_counts": {"物体未明显移动": 3, "物体移动但最终覆盖率下降": 2},
            "source_file": str(source), "cases": cases,
            "evaluation_context": {"seeds": list(range(100, 105)), "max_steps": 300},
        }
        self.proposal = {
            "status": "proposed_unverified",
            "hypothesis": "动作目标距离偏小可能限制了推物进展，但目前不能证明是失败根因。",
            "evidence_case_ids": [cases[0]["case_id"], cases[2]["case_id"]],
            "change": {"variable": "action_delta_scale", "control": "1.0", "treatment": "1.5", "implementation": "仅在仿真推理阶段缩放目标相对当前位置的位移，然后使用相同边界裁剪。"},
            "fixed_conditions": ["checkpoint", "seeds", "max_steps", "observation_preprocessing", "action_clipping"],
            "metrics": ["mean_final_coverage", "mean_coverage_gain", "object_static_count"],
            "decision_rule": "按相同种子逐一配对比较覆盖率和静止案例数；如果覆盖率下降则不支持当前放大幅度。",
        }

    def check_proposal(self, proposal):
        return validate_proposal(json.dumps(proposal, ensure_ascii=False), self.result)

    def test_every_category_has_seeds_and_existing_evidence(self):
        facts = build_failure_facts(self.result)
        groups = {group["label"]: group for group in facts["groups"]}
        self.assertEqual(groups["物体未明显移动"]["seeds"], [100, 101, 103])
        self.assertEqual(groups["物体移动但最终覆盖率下降"]["seeds"], [102, 104])
        proposal, validation = self.check_proposal(self.proposal)
        report = render_report(facts, proposal, validation)
        self.assertIn("100, 101, 103", report)
        self.assertIn("102, 104", report)
        self.assertIn("seed_100/trajectory.csv", report)
        self.assertIn("seed_102/trajectory.csv", report)
        self.assertIn("尚未实施", report)

    def test_old_free_text_is_rejected_but_complete_facts_remain(self):
        proposal, validation = validate_proposal("共有五个失败案例，建议优化算法。", self.result)
        self.assertIsNone(proposal)
        self.assertFalse(validation["passed"])
        report = render_report(build_failure_facts(self.result), proposal, validation)
        self.assertIn("102, 104", report)
        self.assertIn("本次报告不完整", report)

    def test_missing_fields_are_rejected(self):
        del self.proposal["change"]
        self.assertFalse(self.check_proposal(self.proposal)[1]["passed"])

    def test_fabricated_case_reference_is_rejected(self):
        self.proposal["evidence_case_ids"] = ["batch_other/model/seed_999"]
        self.assertFalse(self.check_proposal(self.proposal)[1]["passed"])

    def test_numerically_identical_control_and_treatment_are_rejected(self):
        self.proposal["change"]["treatment"] = "1"
        self.assertFalse(self.check_proposal(self.proposal)[1]["passed"])

    def test_prediction_error_alone_is_not_a_task_metric(self):
        self.proposal["metrics"] = ["mean_requested_offset", "mean_realized_step"]
        self.assertFalse(self.check_proposal(self.proposal)[1]["passed"])

    def test_fixed_seeds_and_preprocessing_are_required(self):
        self.proposal["fixed_conditions"] = ["checkpoint", "max_steps", "action_clipping"]
        self.assertFalse(self.check_proposal(self.proposal)[1]["passed"])

    def test_claiming_experiment_completed_is_rejected(self):
        self.proposal["status"] = "verified"
        self.assertFalse(self.check_proposal(self.proposal)[1]["passed"])

    def test_fenced_json_is_supported(self):
        proposal, validation = validate_proposal("```json\n" + json.dumps(self.proposal) + "\n```", self.result)
        self.assertIsNotNone(proposal)
        self.assertTrue(validation["passed"])

    def test_inconsistent_counts_are_rejected(self):
        self.result["failure_count"] = 10
        with self.assertRaises(ValueError):
            build_failure_facts(self.result)

    def test_missing_second_category_evidence_is_rejected(self):
        for case in self.result["cases"]:
            if case["seed"] in (102, 104):
                case["trajectory"] = str(self.root / "missing.csv")
                case["source_summary"] = str(self.root / "missing.json")
        with self.assertRaises(ValueError):
            build_failure_facts(self.result)

    def test_real_tool_loop_validates_and_saves_report_in_two_requests(self):
        from robot_agent import agent, tools
        from scripts import run_agent

        for valid in (True, False):
            with self.subTest(valid=valid):
                requests = []

                def reply(client, request, *args, **kwargs):
                    body = json.loads(request.content)
                    requests.append(body)
                    if len(requests) == 1:
                        message = {"role": "assistant", "content": None, "tool_calls": [{"id": "fixture_call", "type": "function", "function": {"name": "get_failure_cases", "arguments": json.dumps({"batch_id": self.batch_id, "policy": "model"})}}]}
                        reason = "tool_calls"
                    else:
                        tool_results = [json.loads(item["content"]) for item in body["messages"] if item["role"] == "tool"]
                        self.assertEqual(tool_results[0]["failure_count"], 5)
                        self.assertEqual(len(tool_results[0]["failure_groups"]), 2)
                        content = json.dumps(self.proposal, ensure_ascii=False) if valid else "建议优化算法。"
                        message = {"role": "assistant", "content": content}
                        reason = "stop"
                    return httpx2.Response(200, request=request, json={"id": "fixture-only", "object": "chat.completion", "created": 0, "model": body["model"], "choices": [{"index": 0, "message": message, "finish_reason": reason}]})

                report_root = self.root / ("valid" if valid else "invalid")
                with (
                    patch.dict(os.environ, {"ZAI_API_KEY": "fixture-not-a-real-key", "LANGSMITH_TRACING": "false", "LANGCHAIN_TRACING_V2": "false"}),
                    patch("sys.argv", ["run_agent", "--direct", "--batch-id", self.batch_id]),
                    patch.object(agent, "OUTPUTS", self.root),
                    patch.object(tools, "OUTPUTS", self.root),
                    patch.object(run_agent, "OUTPUTS", report_root),
                    patch.object(httpx2.Client, "send", reply),
                    contextlib.redirect_stdout(io.StringIO()) as output,
                ):
                    self.assertEqual(run_agent.main(), 0 if valid else 1, output.getvalue())
                self.assertEqual(len(requests), 2)
                folders = list((report_root / "agent_analyses").iterdir())
                self.assertEqual(len(folders), 1)
                folder = folders[0]
                self.assertEqual(json.loads((folder / "validation.json").read_text(encoding="utf-8"))["passed"], valid)
                self.assertEqual((folder / "proposal.json").is_file(), valid)
                report = (folder / "analysis.md").read_text(encoding="utf-8")
                self.assertIn("seed_102/trajectory.csv", report)
                for path in folder.iterdir():
                    self.assertNotIn("fixture-not-a-real-key", path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
