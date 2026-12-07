"""步骤 3：python -m scripts.read_episode，查看第一条轨迹的前五帧。"""

import pyarrow.parquet as pq

from robot_agent.data_io import ROOT, download


def main():
    path = ROOT / "file-000.parquet"
    if not path.is_file():
        path = download("data/chunk-000/file-000.parquet")
    columns = ["episode_index", "frame_index", "observation.state", "action"]
    rows = pq.read_table(path, columns=columns).to_pylist()
    episode_id = rows[0]["episode_index"]
    episode = [row for row in rows if row["episode_index"] == episode_id]
    print("轨迹编号：", episode_id)
    print("轨迹帧数：", len(episode))
    print("前 5 帧：")
    for row in episode[:5]:
        print("帧：", row["frame_index"], "状态：", row["observation.state"],
              "动作：", row["action"])


if __name__ == "__main__":
    main()
