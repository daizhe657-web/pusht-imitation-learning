"""用工具数据生成事实表，并校验模型提出的实验方案。"""

import json
from collections import Counter
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator


CONDITION_LABELS = {
    "checkpoint": "策略权重（checkpoint）",
    "seeds": "初始场景种子",
    "max_steps": "每场最大步数",
    "observation_preprocessing": "观测输入和归一化方式",
    "action_clipping": "动作坐标边界裁剪方式",
}
METRIC_LABELS = {
    "success_rate": "任务成功率（需运行完整评测后统计）",
    "mean_final_coverage": "平均最终覆盖率",
    "mean_coverage_gain": "平均覆盖率增量",
    "object_static_count": "物体未明显移动的案例数",
    "mean_requested_offset": "平均目标动作距离",
    "mean_realized_step": "平均实际单步位移",
}
PATH_LABELS = {"source_summary": "场景记录", "trajectory": "逐步轨迹", "video": "视频", "gif_preview": "GIF预览"}


class ProposedChange(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    variable: str = Field(min_length=3, max_length=100)
    control: str = Field(min_length=1, max_length=200)
    treatment: str = Field(min_length=1, max_length=200)
    implementation: str = Field(min_length=12, max_length=600)

    @model_validator(mode="after")
    def require_concrete_change(self):
        if self.variable in {"优化算法", "改进算法", "调整模型", "优化模型"}:
            raise ValueError("修改项过于笼统，需要具体参数或操作。")
        same = self.control.casefold() == self.treatment.casefold()
        try:
            control, treatment = Decimal(self.control), Decimal(self.treatment)
        except InvalidOperation:
            pass
        else:
            if not control.is_finite() or not treatment.is_finite():
                raise ValueError("对照设置必须为有限的数值或具体文字设置。")
            same = control == treatment
        if same:
            raise ValueError("对照组与实验组不能使用相同设置。")
        return self


class ExperimentProposal(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    status: Literal["proposed_unverified"]
    hypothesis: str = Field(min_length=12, max_length=600)
    evidence_case_ids: list[str] = Field(min_length=1, max_length=20)
    change: ProposedChange
    fixed_conditions: list[
        Literal["checkpoint", "seeds", "max_steps", "observation_preprocessing", "action_clipping"]
    ] = Field(min_length=3, max_length=5)
    metrics: list[
        Literal["success_rate", "mean_final_coverage", "mean_coverage_gain", "object_static_count", "mean_requested_offset", "mean_realized_step"]
    ] = Field(min_length=2, max_length=6)
    decision_rule: str = Field(min_length=15, max_length=600)

    @model_validator(mode="after")
    def require_comparable_groups(self):
        if not {"seeds", "max_steps", "observation_preprocessing"}.issubset(self.fixed_conditions):
            raise ValueError("必须固定初始种子、最大步数和观测预处理。")
        if not {"mean_final_coverage", "mean_coverage_gain"}.issubset(self.metrics):
            raise ValueError("必须比较最终覆盖率和覆盖率增量，不能只看预测误差。")
        for values in (self.fixed_conditions, self.metrics, self.evidence_case_ids):
            if len(values) != len(set(values)):
                raise ValueError("条件、指标和案例引用列表不能重复。")
        if self.change.variable in self.fixed_conditions:
            raise ValueError("不能把待修改变量同时列为固定条件。")
        return self


PROPOSAL_EXAMPLE = {
    "status": "proposed_unverified",
    "hypothesis": "用工具中的观测提出待验证假设，不能声称已经找到根因。",
    "evidence_case_ids": ["填写工具 cases 中真实的 case_id"],
    "change": {
        "variable": "action_delta_scale",
        "control": "1.0",
        "treatment": "1.5",
        "implementation": "仅为格式示例：在仿真推理中缩放目标相对当前位置的位移，再沿用原动作边界裁剪。",
    },
    "fixed_conditions": ["checkpoint", "seeds", "max_steps", "observation_preprocessing", "action_clipping"],
    "metrics": ["mean_final_coverage", "mean_coverage_gain", "object_static_count"],
    "decision_rule": "说明如何对相同场景逐一配对比较，以及什么结果支持或不支持这项假设。",
}


def build_failure_facts(result: dict) -> dict:
    """数量、类别与引用由 Python 从真实工具记录中确定，不由模型生成。"""
    cases = result["cases"]
    counts = Counter(case["label_description"] for case in cases)
    if len(cases) != result["failure_count"] or dict(counts) != result["label_counts"]:
        raise ValueError("工具记录的分类数量与案例列表不一致。")
    ids = [case["case_id"] for case in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("工具记录出现重复案例。")
    source = Path(result["source_file"]).resolve()
    if not source.is_file():
        raise ValueError("本次查询的失败索引文件不存在。")
    batch_root = source.parent.parent
    groups = []
    for description in sorted(counts):
        members = sorted((case for case in cases if case["label_description"] == description), key=lambda case: case["seed"])
        for case in members:
            if case["policy"] != result["policy"]:
                raise ValueError("工具结果混入了其他策略的案例。")
        example = None
        for case in members:
            paths = {}
            for key in ("source_summary", "trajectory", "video", "gif_preview"):
                if not case.get(key):
                    continue
                path = Path(case[key]).resolve()
                if not path.is_relative_to(batch_root):
                    raise ValueError("证据路径超出当前批次目录。")
                if path.is_file():
                    paths[key] = path.as_posix()
            if paths:
                example = {"case_id": case["case_id"], "seed": case["seed"], "paths": paths, "evidence": case["evidence"]}
                break
        if example is None:
            raise ValueError("有一类失败找不到可用的证据文件。")
        groups.append({"label": description, "count": len(members), "seeds": [case["seed"] for case in members], "example": example})
    return {
        "batch_id": result["batch_id"], "policy": result["policy"],
        "failure_count": len(cases), "source_file": source.as_posix(),
        "groups": groups, "evaluation_context": result.get("evaluation_context", {}),
    }


def validate_proposal(text: str, result: dict) -> tuple[ExperimentProposal | None, dict]:
    content = text.strip()
    if content.startswith("```"):
        lines = content.splitlines()
        if len(lines) >= 3 and lines[0].strip().lower() in ("```", "```json") and lines[-1].strip() == "```":
            content = "\n".join(lines[1:-1])
    try:
        data = json.loads(content)
    except json.JSONDecodeError:
        return None, {"passed": False, "errors": ["模型回答必须是一个完整 JSON 对象；旧版自由文本不能通过检查。"]}
    try:
        proposal = ExperimentProposal.model_validate(data)
    except ValidationError as exc:
        errors = [f"{'.'.join(str(part) for part in error['loc']) or 'proposal'}: {error['msg']}" for error in exc.errors(include_input=False, include_url=False)]
        return None, {"passed": False, "errors": errors}
    allowed = {case["case_id"] for case in result["cases"]}
    if not set(proposal.evidence_case_ids).issubset(allowed):
        return None, {"passed": False, "errors": ["方案引用了不属于本次工具结果的案例。"]}
    return proposal, {
        "passed": True,
        "checks": ["方案字段完整", "对照设置不同", "固定条件和任务指标齐全", "引用案例属于本次查询", "方案标记为待验证"],
        "limitations": ["这是结构与引用检查，不能证明因果关系、建议合理性或实验效果；实施前仍需人工核对。"],
    }


def render_report(facts: dict, proposal: ExperimentProposal | None, validation: dict) -> str:
    def cell(value: str) -> str:
        return value.replace("|", "\\|").replace("\n", "<br>")

    lines = [
        "# PushT 失败分析与待验证方案", "",
        f"批次：`{facts['batch_id']}`；策略：`{facts['policy']}`；失败记录：**{facts['failure_count']} 条**。",
        "事实部分由 Python 根据工具记录生成。这里只有失败集合，未据此计算总体成功率。", "",
        "| 失败现象 | 数量 | seed | 代表案例证据 |", "|---|---:|---|---|",
    ]
    for group in facts["groups"]:
        example = group["example"]
        links = "、".join(f"[{PATH_LABELS[key]}](<{path}>)" for key, path in example["paths"].items() if key in ("source_summary", "trajectory"))
        if not links:
            key, path = next(iter(example["paths"].items()))
            links = f"[{PATH_LABELS[key]}](<{path}>)"
        lines.append(f"| {group['label']} | {group['count']} | {', '.join(map(str, group['seeds']))} | seed {example['seed']}：{links} |")
    lines.extend(["", "## 代表案例的观测值", "", "覆盖率为 0～1 之间的物体与目标重合比例。", ""])
    for group in facts["groups"]:
        example, evidence = group["example"], group["example"]["evidence"]
        lines.append(f"- {group['label']}，seed {example['seed']}：覆盖率 {evidence['initial_coverage']:.4f} → {evidence['final_coverage']:.4f}，变化 {evidence['coverage_gain']:+.4f}。")
    lines.extend(["", f"完整失败索引：[failure_cases.json]({facts['source_file']})。", ""])
    if proposal is None:
        lines.extend(["## 实验方案尚未通过检查", "", "事实表已生成；大模型建议未通过结构或引用检查，本次报告不完整。"])
        lines.extend(f"- {error}" for error in validation["errors"])
    else:
        lines.extend([
            "## 待验证的对照实验", "",
            "**状态：仅为建议，尚未实施，也未证实根因。**", "",
            f"假设：{proposal.hypothesis}", "",
            f"参考案例：{', '.join(f'`{value}`' for value in proposal.evidence_case_ids)}。", "",
            "| 修改项 | 对照组 | 实验组 |", "|---|---|---|",
            f"| {cell(proposal.change.variable)} | {cell(proposal.change.control)} | {cell(proposal.change.treatment)} |", "",
            f"具体操作：{proposal.change.implementation}", "", "固定条件：",
        ])
        context = facts["evaluation_context"]
        for condition in proposal.fixed_conditions:
            value = context.get(condition)
            if condition == "checkpoint" and isinstance(value, str):
                value = f"`{Path(value).as_posix()}`"
            suffix = f"：{value}" if value is not None else "（执行前按原评测配置核对）"
            lines.append(f"- {CONDITION_LABELS[condition]}{suffix}")
        lines.extend(["", "比较指标：" + "、".join(METRIC_LABELS[value] for value in proposal.metrics) + "。", "", f"判定方法：{proposal.decision_rule}", "", "检查结果：结构与案例引用检查通过；自然语言建议仍需人工审阅，不能据此保证性能提升。"])
    return "\n".join(lines) + "\n"
