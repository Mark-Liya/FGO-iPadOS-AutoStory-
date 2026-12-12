"""
自动从本机 tunneld (http://127.0.0.1:49151) 读取 iPad 隧道地址，
自动发现设备上已签名的 WebDriverAgent Bundle ID，
并调用 go-ios/ios.exe runwda 启动 iPadOS 17/18 上的 WebDriverAgent。
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
GO_IOS_EXE = ROOT / "go-ios" / "ios.exe"
TUNNELD_URL = "http://127.0.0.1:49151"
FALLBACK_BUNDLE_ID = "com.facebook.WebDriverAgentRunner.xctrunner"


def get_tunnel_info() -> tuple[str, str, int]:
    for attempt in range(1, 16):
        try:
            resp = requests.get(TUNNELD_URL, timeout=3)
            resp.raise_for_status()
            data = resp.json()
            for udid, entries in data.items():
                if entries:
                    info = entries[0]
                    return udid, info["tunnel-address"], int(info["tunnel-port"])
        except Exception as exc:
            print(f"[等待 tunneld] ({attempt}/15) {exc}")
        time.sleep(1.5)
    raise RuntimeError("未检测到已建立的 iPad 隧道，请先右键以管理员身份运行 1_start_tunnel_ADMIN.bat！")


def auto_detect_wda_bundle_id() -> str:
    """自动通过 tidevice3/pymobiledevice3 查询设备上已安装的 WebDriverAgent Bundle ID。"""
    t3_exe = ROOT / ".venv" / "Scripts" / "t3.exe"
    cmd = [str(t3_exe), "app", "list"] if t3_exe.exists() else [sys.executable, "-m", "tidevice3", "app", "list"]
    try:
        out = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL, timeout=15)
        for line in out.splitlines():
            parts = line.strip().split()
            if parts and ("webdriveragent" in parts[0].lower() or "xctrunner" in parts[0].lower()):
                return parts[0]
    except Exception:
        pass
    return FALLBACK_BUNDLE_ID


def ensure_developer_image_mounted() -> None:
    """
    先通过纯本地 USB 查询 mounter list（0.3 秒，不联网）。
    如果 DeveloperDiskImage 已经挂载，直接跳过 auto-mount，避免联网访问 GitHub/Apple TSS 超时卡死。
    """
    py = sys.executable
    try:
        out = subprocess.check_output(
            [py, "-m", "pymobiledevice3", "mounter", "list"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=10,
        )
        if '"IsMounted": true' in out or '"DeveloperDiskImage"' in out:
            print("[WDA启动器] DeveloperDiskImage 已挂载，跳过联网挂载步骤。")
            return
    except Exception:
        pass

    print("[WDA启动器] 未检测到已挂载镜像，正在尝试 auto-mount（超时 25 秒）...")
    try:
        subprocess.run([py, "-m", "pymobiledevice3", "mounter", "auto-mount"], timeout=25)
    except subprocess.TimeoutExpired:
        print("[WDA启动器] auto-mount 联网超时，继续尝试直接启动 WDA（若失败请检查网络/代理）...")


def main() -> None:
    if not GO_IOS_EXE.exists():
        raise FileNotFoundError(
            f"未找到 {GO_IOS_EXE}！请先从 https://github.com/danielpaulus/go-ios/releases 下载 go-ios-win.zip 并解压 ios.exe 到 go-ios/ 目录。"
        )

    ensure_developer_image_mounted()

    if len(sys.argv) > 1 and sys.argv[1].strip():
        bundle_id = sys.argv[1].strip()
    elif os.environ.get("WDA_BUNDLE_ID"):
        bundle_id = os.environ["WDA_BUNDLE_ID"].strip()
    else:
        bundle_id = auto_detect_wda_bundle_id()

    udid, addr, port = get_tunnel_info()
    print(f"[WDA启动器] 设备 UDID: {udid}")
    print(f"[WDA启动器] 隧道地址: [{addr}]:{port}")
    print(f"[WDA启动器] 启动 WDA: {bundle_id}")

    cmd = [
        str(GO_IOS_EXE),
        "runwda",
        f"--udid={udid}",
        f"--address={addr}",
        f"--rsd-port={port}",
        f"--bundleid={bundle_id}",
        f"--testrunnerbundleid={bundle_id}",
        "--xctestconfig=WebDriverAgentRunner.xctest",
    ]
    proc = subprocess.run(cmd)
    sys.exit(proc.returncode)


if __name__ == "__main__":
    main()
