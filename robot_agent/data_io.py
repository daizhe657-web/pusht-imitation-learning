"""所有脚本共用的数据位置和下载函数；路径相对于项目，不依赖当前工作目录。"""

from pathlib import Path
from urllib.request import urlopen


PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "data" / "pusht"
OUTPUTS = PROJECT / "outputs"
BASE_URL = "https://huggingface.co/datasets/lerobot/pusht/resolve/main/"
VIDEO_KEY = "observation.image"


def download(relative_path):
    """复用已完成的下载，下载成功后才把临时文件改为正式文件名。"""
    destination = ROOT / relative_path
    if destination.is_file():
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".download")
    print(f"Downloading: {relative_path}", flush=True)
    with urlopen(BASE_URL + relative_path, timeout=60) as response:
        with temporary.open("wb") as output:
            while block := response.read(1024 * 1024):
                output.write(block)
    temporary.replace(destination)
    return destination
