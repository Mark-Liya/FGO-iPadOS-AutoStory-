"""
基于 OpenCV 的轻量级图像识别模块（纯 CPU，单线程限流，不占用 GPU/显存）。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

# 限制 OpenCV 仅使用单线程，避免与后台模型训练争抢 CPU 核心
cv2.setNumThreads(1)


@dataclass
class MatchResult:
    name: str
    score: float
    center_px: Tuple[int, int]
    bbox: Tuple[int, int, int, int]  # (x, y, w, h)


class TemplateMatcher:
    def __init__(self, template_dir: Path):
        self.template_dir = template_dir
        self.templates: Dict[str, np.ndarray] = {}
        self.reload()

    def reload(self) -> None:
        self.templates.clear()
        if not self.template_dir.exists():
            return
        for p in sorted(self.template_dir.glob("*.png")):
            # 使用 imdecode 支持中文路径
            data = np.fromfile(str(p), dtype=np.uint8)
            img = cv2.imdecode(data, cv2.IMREAD_COLOR)
            if img is not None:
                self.templates[p.stem] = img

    def has(self, name: str) -> bool:
        return name in self.templates

    def find(
        self,
        screen_bgr: np.ndarray,
        name: str,
        threshold: float = 0.80,
        roi_norm: Optional[Tuple[float, float, float, float]] = None,
    ) -> Optional[MatchResult]:
        """
        在屏幕截图中查找指定模板。
        roi_norm: 可选 (x1, y1, x2, y2) 归一化搜索区域，加速匹配并减少误判。
        """
        tpl = self.templates.get(name)
        if tpl is None:
            return None

        sh, sw = screen_bgr.shape[:2]
        ox, oy = 0, 0
        search_img = screen_bgr
        if roi_norm is not None:
            x1 = max(0, int(sw * roi_norm[0]))
            y1 = max(0, int(sh * roi_norm[1]))
            x2 = min(sw, int(sw * roi_norm[2]))
            y2 = min(sh, int(sh * roi_norm[3]))
            if x2 > x1 and y2 > y1:
                search_img = screen_bgr[y1:y2, x1:x2]
                ox, oy = x1, y1

        th, tw = tpl.shape[:2]
        if search_img.shape[0] < th or search_img.shape[1] < tw:
            return None

        res = cv2.matchTemplate(search_img, tpl, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        if max_val < threshold:
            return None

        bx = ox + max_loc[0]
        by = oy + max_loc[1]
        cx = bx + tw // 2
        cy = by + th // 2
        return MatchResult(name=name, score=float(max_val), center_px=(cx, cy), bbox=(bx, by, tw, th))

    def find_any(
        self,
        screen_bgr: np.ndarray,
        names: List[str],
        threshold: float = 0.80,
    ) -> Optional[MatchResult]:
        best: Optional[MatchResult] = None
        for name in names:
            m = self.find(screen_bgr, name, threshold=threshold)
            if m and (best is None or m.score > best.score):
                best = m
        return best


def classify_command_card_color(screen_bgr: np.ndarray, norm_pos: Tuple[float, float]) -> str:
    """
    通过采样指令卡下半部分色块（HSV 色彩空间）判断卡色：
    buster (红) / arts (蓝) / quick (绿) / unknown
    """
    h, w = screen_bgr.shape[:2]
    cx, cy = int(w * norm_pos[0]), int(h * norm_pos[1])
    # 采样卡面下方文字与底色带区域
    y1 = max(0, cy + int(h * 0.04))
    y2 = min(h, cy + int(h * 0.12))
    x1 = max(0, cx - int(w * 0.04))
    x2 = min(w, cx + int(w * 0.04))
    patch = screen_bgr[y1:y2, x1:x2]
    if patch.size == 0:
        return "unknown"

    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    # 仅统计饱和度与亮度较高的彩色像素
    sat_mask = (hsv[:, :, 1] > 90) & (hsv[:, :, 2] > 70)
    if np.count_nonzero(sat_mask) < 20:
        return "unknown"

    hue = hsv[:, :, 0][sat_mask]
    red_cnt = int(np.count_nonzero((hue <= 12) | (hue >= 165)))
    blue_cnt = int(np.count_nonzero((hue >= 95) & (hue <= 135)))
    green_cnt = int(np.count_nonzero((hue >= 40) & (hue <= 85)))

    counts = {"buster": red_cnt, "arts": blue_cnt, "quick": green_cnt}
    best_color, best_cnt = max(counts.items(), key=lambda kv: kv[1])
    return best_color if best_cnt >= 15 else "unknown"


def is_skill_ready(screen_bgr: np.ndarray, norm_pos: Tuple[float, float]) -> bool:
    """
    判断指定位置的从者技能图标是否处于“可释放（高亮）”状态。
    已锁/冷却中的技能图标明显偏暗（实测 mean_V ~ 30~80），可释放技能高亮（mean_V ~ 160~230, p85_V ~ 255）。
    """
    h, w = screen_bgr.shape[:2]
    cx, cy = int(w * norm_pos[0]), int(h * norm_pos[1])
    r = max(16, int(min(w, h) * 0.02))
    y1, y2 = max(0, cy - r), min(h, cy + r)
    x1, x2 = max(0, cx - r), min(w, cx + r)
    patch = screen_bgr[y1:y2, x1:x2]
    if patch.size == 0:
        return False

    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    v = hsv[:, :, 2]
    return float(v.mean()) >= 115.0 and float(np.percentile(v, 85)) >= 175.0


def read_servant_hp_ratios(
    screen_bgr: np.ndarray,
    hp_bars: List[Tuple[float, float, float]],
) -> List[float]:
    """
    读取己方 3 名从者的当前血量百分比 (0.0 ~ 1.0)。
    hp_bars: [(x1_norm, x2_norm, y_norm), ...]
    FGO 血条有血区域为高饱和/高亮彩色（蓝/绿/黄/红），空血区域为深灰黑色。
    """
    h, w = screen_bgr.shape[:2]
    ratios: List[float] = []
    for x1_n, x2_n, y_n in hp_bars:
        x1, x2 = int(w * x1_n), int(w * x2_n)
        y = int(h * y_n)
        strip = screen_bgr[max(0, y - 2) : min(h, y + 3), x1:x2]
        if strip.size == 0:
            ratios.append(1.0)
            continue
        hsv = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)
        filled_cols = ((hsv[:, :, 1] > 75) & (hsv[:, :, 2] > 95)).mean(axis=0) > 0.5
        ratios.append(float(filled_cols.mean()))
    return ratios
