import json

from robot_agent.data_io import OUTPUTS


def get_failure_cases(batch_id, policy="model"):
    path = (
        OUTPUTS
        / "batch_evaluations"
        / batch_id
        / "analysis"
        / "failure_cases.json"
    )

    data = json.loads(path.read_text(encoding="utf-8"))

    results = []

    for case in data["failures"]:
        # 你来补：只保留 policy 与传入参数相同的案例
        if case["policy"] == policy:
            results.append(case)

    return results