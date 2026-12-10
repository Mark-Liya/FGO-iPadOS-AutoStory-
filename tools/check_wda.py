r"""
快速诊断 WDA 连接状态，并截取一张测试图保存到 debug_shots/test_wda.png
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config
from wda_client import WDAClient


def main() -> None:
    client = WDAClient(base_url=config.WDA_URL)
    print(f"正在检测 WDA: {config.WDA_URL} ...")
    status = client.check_status()
    print("WDA 状态正常:", status.get("value", {}).get("os", status))

    sid = client.ensure_session()
    print(f"Session ID: {sid}")
    print(f"iPad 逻辑分辨率 (points): {client.logical_size}")

    img = client.screenshot()
    h, w = img.shape[:2]
    print(f"截图实际分辨率 (pixels): {w} x {h}")

    config.DEBUG_DIR.mkdir(parents=True, exist_ok=True)
    out = config.DEBUG_DIR / "test_wda.png"
    cv2.imencode(".png", img)[1].tofile(str(out))
    print(f"测试截图已保存到: {out}")


if __name__ == "__main__":
    main()
