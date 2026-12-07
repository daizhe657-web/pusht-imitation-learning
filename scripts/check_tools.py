from robot_agent.tools import get_failure_cases
from robot_agent.agent import DEFAULT_BATCH_ID

cases = get_failure_cases(
    batch_id=DEFAULT_BATCH_ID,
    policy="model",
)

print("模型失败案例数量：", len(cases))

for case in cases:
    print(case["seed"], case["label_description"])
