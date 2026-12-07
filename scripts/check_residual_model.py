import torch

from robot_agent.model import ResidualBehaviorCloningPolicy

# 创建全新的模型，暂时不加载旧权重
model = ResidualBehaviorCloningPolicy()
model.eval()

# 两张模拟图片，以及两个已知的推杆位置
image = torch.rand(2, 3, 96, 96)
state = torch.tensor([
    [0.2, 0.3],
    [0.8, 0.6],
])

with torch.no_grad():
    prediction = model(image, state)

print("当前位置：", state)
print("预测目标：", prediction)
print("预测位移：", prediction - state)

assert prediction.shape == state.shape
assert torch.allclose(prediction, state), "初始输出不等于当前位置，请检查模型代码"

print("检查通过：新模型初始行为等同于保持当前位置")