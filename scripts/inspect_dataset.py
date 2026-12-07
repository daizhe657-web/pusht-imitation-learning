"""步骤 2：python -m scripts.inspect_dataset，查看数据字段说明。"""

import json

from robot_agent.data_io import ROOT, download


def main():
    path = ROOT / "info.json"
    if not path.is_file():
        path = download("meta/info.json")
    info = json.loads(path.read_text(encoding="utf-8"))
    print("示范轨迹数量：", info["total_episodes"])
    print("总帧数：", info["total_frames"])
    for name, feature in info["features"].items():
        print(name, "形状：", feature["shape"], "类型：", feature["dtype"])


if __name__ == "__main__":
    main()
