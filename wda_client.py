"""
WebDriverAgent (WDA) HTTP 客户端封装
负责与 iPad 上运行的 WDA 通信，提供：
1. 截屏（直接返回 OpenCV BGR 图像）
2. 像素坐标 / 归一化坐标自动换算为 iPad 逻辑点坐标并点击（含随机微调）
3. 自动建立/恢复 WDA Session
"""

from __future__ import annotations

import base64
import random
import time
from typing import Optional, Tuple

import cv2
import numpy as np
import requests


class WDAClient:
    def __init__(self, base_url: str = "http://127.0.0.1:8100", timeout: float = 10.0, jitter_px: int = 6):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.jitter_px = jitter_px
        self.http = requests.Session()
        self.session_id: Optional[str] = None
        self.logical_size: Optional[Tuple[int, int]] = None  # (width, height) in iOS points
        self.last_img_size: Optional[Tuple[int, int]] = None  # (width, height) in pixels

    def check_status(self) -> dict:
        resp = self.http.get(f"{self.base_url}/status", timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()

    def ensure_session(self) -> str:
        """确保存在有效的 WDA sessionId，并缓存逻辑屏幕尺寸。"""
        if self.session_id:
            return self.session_id

        status = self.check_status()
        sid = status.get("sessionId")
        if not sid:
            resp = self.http.post(
                f"{self.base_url}/session",
                json={"capabilities": {}},
                timeout=self.timeout,
            )
            resp.raise_for_status()
            data = resp.json()
            sid = data.get("sessionId") or data.get("value", {}).get("sessionId")

        if not sid:
            raise RuntimeError(f"无法创建 WDA Session，返回内容: {status}")

        self.session_id = sid
        self._refresh_window_size()
        return self.session_id

    def _refresh_window_size(self) -> Tuple[int, int]:
        sid = self.session_id
        resp = self.http.get(f"{self.base_url}/session/{sid}/window/size", timeout=self.timeout)
        resp.raise_for_status()
        val = resp.json().get("value", {})
        w, h = int(val.get("width", 0)), int(val.get("height", 0))
        if w > 0 and h > 0:
            self.logical_size = (w, h)
        return self.logical_size or (0, 0)

    def screenshot(self) -> np.ndarray:
        """从 WDA 获取实时截屏，返回 OpenCV BGR ndarray。"""
        resp = self.http.get(f"{self.base_url}/screenshot", timeout=self.timeout)
        resp.raise_for_status()
        b64_data = resp.json().get("value")
        if not b64_data:
            raise RuntimeError("WDA /screenshot 返回空数据")

        img_bytes = base64.b64decode(b64_data)
        arr = np.frombuffer(img_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError("OpenCV 解码 WDA 截图失败")

        h, w = img.shape[:2]
        self.last_img_size = (w, h)
        return img

    def _px_to_point(self, px_x: int, px_y: int) -> Tuple[int, int]:
        """将截图像素坐标转换为 iPad 逻辑点坐标（自动处理 Retina 2x 缩放）。"""
        if not self.logical_size:
            self.ensure_session()
        if not self.last_img_size:
            self.screenshot()

        img_w, img_h = self.last_img_size
        log_w, log_h = self.logical_size

        # 处理横竖屏宽高一致映射
        if (img_w > img_h and log_w < log_h) or (img_w < img_h and log_w > log_h):
            log_w, log_h = log_h, log_w

        scale_x = img_w / float(log_w)
        scale_y = img_h / float(log_h)
        return int(round(px_x / scale_x)), int(round(px_y / scale_y))

    def tap_point(self, x: int, y: int, hold_sec: float = 0.10) -> None:
        """按 iPad 逻辑点坐标点击（优先使用 W3C Actions，失败则回退到 /wda/tap/0）。"""
        sid = self.ensure_session()
        if self.jitter_px > 0:
            x = max(1, x + random.randint(-self.jitter_px, self.jitter_px))
            y = max(1, y + random.randint(-self.jitter_px, self.jitter_px))

        payload = {
            "actions": [
                {
                    "type": "pointer",
                    "id": "finger1",
                    "parameters": {"pointerType": "touch"},
                    "actions": [
                        {"type": "pointerMove", "duration": 0, "x": x, "y": y},
                        {"type": "pointerDown", "button": 0},
                        {"type": "pause", "duration": int(hold_sec * 1000)},
                        {"type": "pointerUp", "button": 0},
                    ],
                }
            ]
        }
        try:
            resp = self.http.post(
                f"{self.base_url}/session/{sid}/actions",
                json=payload,
                timeout=self.timeout,
            )
            if resp.status_code == 200:
                return
            if resp.status_code == 404:
                # Session 失效，重置后重试一次
                self.session_id = None
                sid = self.ensure_session()
                resp = self.http.post(
                    f"{self.base_url}/session/{sid}/actions",
                    json=payload,
                    timeout=self.timeout,
                )
                if resp.status_code == 200:
                    return
        except requests.RequestException:
            pass

        # 回退到传统 WDA tap 接口
        resp = self.http.post(
            f"{self.base_url}/session/{sid}/wda/tap/0",
            json={"x": x, "y": y},
            timeout=self.timeout,
        )
        resp.raise_for_status()

    def tap_px(self, px_x: int, px_y: int) -> None:
        """按截图像素坐标点击。"""
        pt_x, pt_y = self._px_to_point(px_x, px_y)
        self.tap_point(pt_x, pt_y)

    def tap_norm(self, rx: float, ry: float) -> None:
        """按归一化比例坐标 (0.0~1.0, 0.0~1.0) 点击。"""
        if not self.last_img_size:
            self.screenshot()
        img_w, img_h = self.last_img_size
        self.tap_px(int(img_w * rx), int(img_h * ry))

    def swipe_norm(self, rx1: float, ry1: float, rx2: float, ry2: float, duration_ms: int = 350) -> None:
        """按归一化坐标滑动（用于地图或助战列表翻页）。"""
        sid = self.ensure_session()
        if not self.last_img_size:
            self.screenshot()
        img_w, img_h = self.last_img_size
        x1, y1 = self._px_to_point(int(img_w * rx1), int(img_h * ry1))
        x2, y2 = self._px_to_point(int(img_w * rx2), int(img_h * ry2))

        payload = {
            "actions": [
                {
                    "type": "pointer",
                    "id": "finger1",
                    "parameters": {"pointerType": "touch"},
                    "actions": [
                        {"type": "pointerMove", "duration": 0, "x": x1, "y": y1},
                        {"type": "pointerDown", "button": 0},
                        {"type": "pointerMove", "duration": duration_ms, "x": x2, "y": y2},
                        {"type": "pointerUp", "button": 0},
                    ],
                }
            ]
        }
        resp = self.http.post(
            f"{self.base_url}/session/{sid}/actions",
            json=payload,
            timeout=self.timeout,
        )
        if resp.status_code == 404:
            # Session 失效，重置后自动重试一次，防止翻页/拖拽地图时报错中断
            self.session_id = None
            sid = self.ensure_session()
            resp = self.http.post(
                f"{self.base_url}/session/{sid}/actions",
                json=payload,
                timeout=self.timeout,
            )
        resp.raise_for_status()

    def wait_until_ready(self, retry_interval: float = 2.0, max_retries: int = 30) -> bool:
        for i in range(max_retries):
            try:
                self.check_status()
                self.ensure_session()
                return True
            except Exception as exc:
                print(f"[WDA] 等待连接 ({i + 1}/{max_retries}): {exc}")
                time.sleep(retry_interval)
        return False
