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

    def find_map_arrow(
        self,
        screen_bgr: np.ndarray,
        name: str = "map_arrow",
        threshold: float = 0.65,
    ) -> Optional[MatchResult]:
        """
        专门用于地图上金黄色“下一个”标记的双通道抗背景匹配：
        1. 通道 A（原图 RGB 匹配，阈值 >= 0.72）：对金黄羊皮纸地图（如第二特异点罗马）、草地等高对比度场景极准；
        2. 通道 B（纯金橙色笔画多尺度匹配）：对深褐山地/海洋/夜景等暗背景（原图 RGB 降分）场景极准。
        双通道互补，覆盖全部特异点地图背景并支持地图缩放（0.75x ~ 1.08x）。
        """
        tpl = self.templates.get(name)
        if tpl is None:
            return None

        # 通道 A：先在有效地图区域做常规 RGB 匹配（极快，且在罗马羊皮纸等金黄地图上可达 0.86+）
        rgb_hit = self.find(screen_bgr, name, threshold=max(threshold, 0.72), roi_norm=(0.0, 0.095, 1.0, 0.82))
        if rgb_hit is not None:
            return rgb_hit

        # 通道 B：暗背景/变色背景回退到金橙色笔画多尺度匹配
        def _gold_map(bgr: np.ndarray) -> np.ndarray:
            hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
            m = (
                (hsv[:, :, 0] >= 14)
                & (hsv[:, :, 0] <= 28)
                & (hsv[:, :, 1] >= 120)
                & (hsv[:, :, 2] >= 140)
            ).astype(np.float32)
            return cv2.GaussianBlur(m, (5, 5), 1.2)

        sh, sw = screen_bgr.shape[:2]
        s_half = cv2.resize(screen_bgr, (sw // 2, sh // 2))
        t_half = cv2.resize(tpl, (tpl.shape[1] // 2, tpl.shape[0] // 2))

        h2, w2 = s_half.shape[:2]
        y_top, y_bot = int(h2 * 0.095), int(h2 * 0.82)
        gs = _gold_map(s_half[y_top:y_bot, :])
        gt = _gold_map(t_half)

        best_val = 0.0
        best_res: Optional[MatchResult] = None
        for sc in (0.75, 0.85, 0.92, 1.00, 1.08):
            tw = max(8, int(gt.shape[1] * sc))
            th = max(8, int(gt.shape[0] * sc))
            if gs.shape[0] < th or gs.shape[1] < tw:
                continue
            gt_s = cv2.resize(gt, (tw, th))
            res = cv2.matchTemplate(gs, gt_s, cv2.TM_CCOEFF_NORMED)
            # 过滤纯空/低金像素区域，防止全 0 块在 TM_CCOEFF_NORMED 下误报
            local_mean = cv2.blur(gs, (tw, th))
            ox, oy = tw // 2, th // 2
            lm = local_mean[oy : oy + res.shape[0], ox : ox + res.shape[1]]
            res[lm < 0.04] = 0.0

            _, val, _, loc = cv2.minMaxLoc(res)
            if val > best_val:
                best_val = float(val)
                bx = loc[0] * 2
                by = (y_top + loc[1]) * 2
                bw, bh = tw * 2, th * 2
                best_res = MatchResult(
                    name=name,
                    score=best_val,
                    center_px=(bx + bw // 2, by + bh // 2),
                    bbox=(bx, by, bw, bh),
                )

        if best_res and best_res.score >= threshold:
            return best_res

        # 通道 C（终极兜底）：若已安装 rapidocr-onnxruntime，直接识字定位“下一个”（完全无视任何地图背景）
        return self._find_text_ocr(screen_bgr, target_keywords=("下一个", "下一"), roi_norm=(0.0, 0.095, 1.0, 0.82), name=name)

    def get_ocr_engine(self):
        if not hasattr(self, "_ocr_engine"):
            try:
                from rapidocr_onnxruntime import RapidOCR

                self._ocr_engine = RapidOCR(intra_op_num_threads=1, inter_op_num_threads=1)
            except Exception:
                self._ocr_engine = None
        return self._ocr_engine

    def _find_text_ocr(
        self,
        screen_bgr: np.ndarray,
        target_keywords: Tuple[str, ...],
        roi_norm: Tuple[float, float, float, float],
        name: str,
    ) -> Optional[MatchResult]:
        engine = self.get_ocr_engine()
        if engine is None:
            return None

        sh, sw = screen_bgr.shape[:2]
        x1, y1 = int(sw * roi_norm[0]), int(sh * roi_norm[1])
        x2, y2 = int(sw * roi_norm[2]), int(sh * roi_norm[3])
        roi = screen_bgr[y1:y2, x1:x2]
        try:
            res, _ = engine(roi)
        except Exception:
            return None
        for box, text, score in (res or []):
            if any(kw in text for kw in target_keywords):
                xs = [int(p[0]) for p in box]
                ys = [int(p[1]) for p in box]
                bx, by = x1 + min(xs), y1 + min(ys)
                bw, bh = max(xs) - min(xs), max(ys) - min(ys)
                return MatchResult(
                    name=name,
                    score=float(score),
                    center_px=(bx + bw // 2, by + bh // 2),
                    bbox=(bx, by, bw, bh),
                )
        return None

    def find_skip_button(
        self,
        screen_bgr: np.ndarray,
        name: str = "skip",
        threshold: float = 0.62,
    ) -> Optional[MatchResult]:
        """
        专门用于剧情右上角半透明“跳过 ▶”按钮的抗背景干扰匹配：
        只提取纯白描边与白色文字笔画（S<=55, V>=210），忽略背后不断变化的剧情场景背景。
        """
        tpl = self.templates.get(name)
        if tpl is None:
            return None

        def _white_map(bgr: np.ndarray) -> np.ndarray:
            hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
            m = ((hsv[:, :, 1] <= 55) & (hsv[:, :, 2] >= 210)).astype(np.float32)
            return cv2.GaussianBlur(m, (5, 5), 1.0)

        sh, sw = screen_bgr.shape[:2]
        x1, y1, x2, y2 = int(sw * 0.75), int(sh * 0.08), sw, int(sh * 0.28)
        roi = screen_bgr[y1:y2, x1:x2]
        th, tw = tpl.shape[:2]
        if roi.shape[0] < th or roi.shape[1] < tw:
            return None

        ws = _white_map(roi)
        wt = _white_map(tpl)
        res = cv2.matchTemplate(ws, wt, cv2.TM_CCOEFF_NORMED)
        local_mean = cv2.blur(ws, (tw, th))
        ox, oy = tw // 2, th // 2
        lm = local_mean[oy : oy + res.shape[0], ox : ox + res.shape[1]]
        res[lm < 0.03] = 0.0

        _, val, _, loc = cv2.minMaxLoc(res)
        if val >= threshold:
            bx = x1 + loc[0]
            by = y1 + loc[1]
            return MatchResult(
                name=name,
                score=float(val),
                center_px=(bx + tw // 2, by + th // 2),
                bbox=(bx, by, tw, th),
            )

        # 兜底：遇到纯白/高亮背景（如白天云层、白光闪屏）导致纯白笔画对比度下降时，直接用 RapidOCR 识字找右上角“跳过”
        return self._find_text_ocr(screen_bgr, target_keywords=("跳过",), roi_norm=(0.80, 0.08, 1.0, 0.26), name=name)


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


def is_np_bar_full(
    screen_bgr: np.ndarray,
    bar: Tuple[float, float, float],
) -> bool:
    """
    判断单个从者的底部 NP 充能条是否真正达到 100%+ 满充能：
    - 在 y-3..y+4 共 7px 垂直范围内按列取“任意行亮起”（解决 NP 条本身仅 3~4px 细导致平均占比偏低的问题）；
    - 同时兼容 100% 金黄/亮白闪烁（V >= 180）与 200% 青蓝满充能；
    - 要求内部 >= 98.5% 满亮且最右侧末端 4px 亮起，精准区分 98%/99% 与 100%+。
    """
    h, w = screen_bgr.shape[:2]
    x1_n, x2_n, y_n = bar
    x1 = int(w * x1_n) + 1
    x2 = int(w * x2_n) - 1
    y = int(h * y_n)
    if x2 <= x1 + 10:
        return False

    strip = screen_bgr[max(0, y - 3) : min(h, y + 4), x1:x2]
    if strip.size == 0:
        return False
    hsv = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)

    # 每列只要有任意一行像素属于高亮充能条（金黄/青蓝/亮白闪烁）即视为该列已充能
    col_bright = (((hsv[:, :, 1] > 55) & (hsv[:, :, 2] > 100)) | (hsv[:, :, 2] >= 180)).any(axis=0)
    if float(col_bright.mean()) < 0.985:
        return False

    # 最右侧 4px 末端也必须至少有亮起像素（98%/99% NP 最右端为全暗）
    tip_max_v = hsv[:, -4:, 2].max(axis=0)
    return float(tip_max_v.mean()) >= 140.0


def read_servant_np_percents_ocr(
    screen_bgr: np.ndarray,
    np_bars: List[Tuple[float, float, float]],
    ocr_engine=None,
) -> List[Optional[int]]:
    """
    使用轻量 RapidOCR 读取底部 3 个从者的 NP 百分比数字（如 100% / 128% / 200%）。
    采样框位于每条 NP 条右上方数字位置，完全无视角色更换与满充能闪烁颜色。
    """
    import re

    if ocr_engine is None:
        return [None] * len(np_bars)

    h, w = screen_bgr.shape[:2]
    values: List[Optional[int]] = []
    for x1_n, x2_n, y_n in np_bars:
        # NP 数字（如 "98%" / "100%" / "147%"）紧贴在 NP 条右半段上方
        x1 = max(0, int(w * (x1_n + (x2_n - x1_n) * 0.35)))
        x2 = min(w, int(w * (x2_n + 0.020)))
        y1 = max(0, int(h * (y_n - 0.036)))
        y2 = min(h, int(h * (y_n + 0.008)))
        crop = screen_bgr[y1:y2, x1:x2]
        if crop.size == 0:
            values.append(None)
            continue
        # 给小裁剪图加 24px 黑边，大幅提升 RapidOCR 检测器对短数字（如 "100%"）的召回率
        padded = cv2.copyMakeBorder(crop, 24, 24, 24, 24, cv2.BORDER_CONSTANT, value=(0, 0, 0))
        try:
            res, _ = ocr_engine(padded)
            found: Optional[int] = None
            for _, text, _ in (res or []):
                # FGO 的 NP 百分比恒为整数（如 147%），OCR 偶发把噪点误识别为小数点（如 "14.7%"），直接去掉非数字字符还原整数
                digits = re.sub(r"\D", "", text)
                if digits:
                    val = int(digits[:3])
                    if 0 <= val <= 300:
                        found = val
                        break
            values.append(found)
        except Exception:
            values.append(None)
    return values


def detect_ready_np_cards(
    attack_screen_bgr: np.ndarray,
    card_screen_bgr: np.ndarray,
    np_positions: List[Tuple[float, float]],
    np_bars: Optional[List[Tuple[float, float, float]]] = None,
    ocr_engine=None,
) -> Tuple[List[Tuple[int, str, Tuple[float, float]]], List[Optional[int]]]:
    """
    在完全无遮挡的 Attack 主战斗界面上，结合“NP 充能条满亮 + RapidOCR 读出 >= 100%”双重判断
    上方宝具卡是否真正就绪；再从选卡界面读取对应宝具卡色。
    返回 ([(slot_idx, color, norm_pos), ...], ocr_vals)
    """
    if not np_bars:
        return [], []
    ocr_vals = read_servant_np_percents_ocr(attack_screen_bgr, np_bars, ocr_engine=ocr_engine)
    ready: List[Tuple[int, str, Tuple[float, float]]] = []
    for idx, pos in enumerate(np_positions):
        if idx >= len(np_bars):
            continue
        ocr_v = ocr_vals[idx] if idx < len(ocr_vals) else None
        bar_full = is_np_bar_full(attack_screen_bgr, np_bars[idx])
        # 双重联合判定：
        # 1) OCR 明确读出 >= 100 -> 必定就绪；
        # 2) OCR 明确读出 85~99 -> 确认为 98%/99% 未满，不触发；
        # 3) 其他情况（OCR 漏读或把 "100%" 误读成 "00"/"10"）只要底部 NP 充能条满亮 -> 照样触发！
        if ocr_v is not None and ocr_v >= 100:
            is_ready = True
        elif ocr_v is not None and 85 <= ocr_v <= 99:
            is_ready = False
        else:
            is_ready = bar_full
        if not is_ready:
            continue
        color = classify_command_card_color(card_screen_bgr, pos)
        ready.append((idx, color, pos))
    return ready, ocr_vals


def read_max_enemy_hp_ocr(
    attack_screen_bgr: np.ndarray,
    ocr_engine=None,
) -> Optional[int]:
    """
    使用 RapidOCR 一次性扫描画面左上方 3 名敌人的血量条区域（x=5%~59%, y=13.5%~18.5%），
    返回当前场上敌方【最高血量值】（如 9087 / 26445 / 150000）。未读出返回 None。
    """
    import re

    if ocr_engine is None:
        return None

    h, w = attack_screen_bgr.shape[:2]
    # 放宽右侧边界至 0.615、纵向至 0.125~0.195，避免 3 号位 Boss 的 6~7 位长血量（如 152,222）最右端被裁掉
    x1, x2 = int(w * 0.05), int(w * 0.615)
    y1, y2 = int(h * 0.125), int(h * 0.195)
    roi = attack_screen_bgr[y1:y2, x1:x2]
    if roi.size == 0:
        return None

    # 1.5 倍三次插值放大 + 黑边留白，显著降低 RapidOCR 把连续重复数字（如 152,222）吞成 15,222 的概率
    upscaled = cv2.resize(roi, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)
    padded = cv2.copyMakeBorder(upscaled, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    try:
        res, _ = ocr_engine(padded)
    except Exception:
        return None

    hps: List[int] = []
    for _, text, _ in (res or []):
        # 过滤掉“等级42”这类非血量文本
        if "等级" in text or "LV" in text.upper():
            continue
        # FGO 血量带千位逗号（如 "9,087"、"26,445"），去掉逗号/小数点/空格后提取纯数字
        cleaned = re.sub(r"[,\.\s]", "", text)
        for m in re.findall(r"\d{3,7}", cleaned):
            val = int(m)
            if 100 <= val <= 5_000_000:
                hps.append(val)

    return max(hps) if hps else None


def read_servant_names_ocr(
    attack_screen_bgr: np.ndarray,
    np_bars: List[Tuple[float, float, float]],
    ocr_engine=None,
) -> List[str]:
    """
    使用 RapidOCR 读取底部 3 名从者的名称文本（位于每个从者 NP 条下方 y=86.8%~90.2%），
    用于识别特定从者（如诸葛孔明）以调整宝具释放顺序。
    """
    names = [""] * len(np_bars)
    if ocr_engine is None:
        return names

    h, w = attack_screen_bgr.shape[:2]
    y1, y2 = int(h * 0.868), int(h * 0.904)
    for idx, (x1_n, x2_n, _) in enumerate(np_bars):
        # 名称位于每个从者血条/NP条正下方，略向左扩展以覆盖“等级XX 诸葛孔明”
        x1 = max(0, int(w * (x1_n - 0.04)))
        x2 = min(w, int(w * (x2_n + 0.015)))
        crop = attack_screen_bgr[y1:y2, x1:x2]
        if crop.size == 0:
            continue
        padded = cv2.copyMakeBorder(crop, 16, 16, 16, 16, cv2.BORDER_CONSTANT, value=(0, 0, 0))
        try:
            res, _ = ocr_engine(padded)
            names[idx] = "".join(text for _, text, _ in (res or []))
        except Exception:
            pass
    return names


def _detect_support_class_affinity(screen_bgr: np.ndarray, portrait_top_y: int) -> Tuple[int, str]:
    """
    检测助战卡片左上角职阶图标旁的克制/被克箭头（基于从者“等级XX”标签的顶部 Y 坐标定位，抗滚动偏移）：
    返回 (affinity_rank, label):
      - 3: 仅橙红色向上箭头（克制）
      - 2: 同时有橙红向上与蓝色向下，且橙红向上 >= 蓝色向下（偏克制，如狂阶/混职本）
      - 1: 无标记（普通）
      - 0: 仅蓝色向下箭头或蓝色向下 > 橙红向上（被克制）
    """
    h, w = screen_bgr.shape[:2]
    # 橙红▲/蓝▼小箭头紧贴在从者头像最左上角职阶图标旁（x=2.6%~6.6%）
    x1, x2 = int(w * 0.026), int(w * 0.066)
    y1 = max(0, portrait_top_y - int(h * 0.018))
    y2 = min(h, portrait_top_y + int(h * 0.028))
    patch = screen_bgr[y1:y2, x1:x2]
    if patch.size == 0:
        return 1, "无标记"

    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    sat_mask = (hsv[:, :, 1] >= 135) & (hsv[:, :, 2] >= 135)
    if np.count_nonzero(sat_mask) < 18:
        return 1, "无标记"

    hue = hsv[:, :, 0][sat_mask]
    # 橙红色向上箭头 (H <= 18 或 H >= 165)
    up_cnt = int(np.count_nonzero((hue <= 18) | (hue >= 165)))
    # 蓝色向下箭头 (H: 95 ~ 132)
    down_cnt = int(np.count_nonzero((hue >= 95) & (hue <= 132)))

    has_up = up_cnt >= 22
    has_down = down_cnt >= 22
    if has_up and not has_down:
        return 3, "克制▲"
    if has_up and has_down and up_cnt >= down_cnt:
        return 2, "克制偏优▲≥▼"
    if not has_up and not has_down:
        return 1, "无标记"
    return 0, "被克▼"


def scan_visible_supports(
    screen_bgr: np.ndarray,
    ocr_engine=None,
) -> List[Tuple[bool, int, int, int, str, int, int]]:
    """
    扫描“助战选择”界面当前可见的 3 栏助战卡片，读取：
    - 是否为系统默认客将从者 (is_npc: bool，检测“客将”/“NPC”字样)
    - 从者等级 (lv: int, 1~120)
    - 宝具等级 (np_lv: int, 1~5，读取“宝具 xxx 等级X”)
    - 职阶克制等级 (affinity_rank: 3/2/1/0) 与中文标签 (aff_label)
    - 该栏卡片的点击中心坐标 (click_x, click_y)
    返回 [(is_npc, lv, np_lv, affinity_rank, aff_label, click_x, click_y), ...]
    """
    import re

    if ocr_engine is None:
        return []

    h, w = screen_bgr.shape[:2]
    row_bands = [
        (0.29, 0.52),
        (0.52, 0.75),
        (0.75, 0.90),
    ]
    results: List[Tuple[bool, int, int, int, str, int, int]] = []
    for y1_n, y2_n in row_bands:
        y1, y2 = int(h * y1_n), int(h * y2_n)
        # 放宽右侧至 x=66%，完整覆盖从者头像(等级)、名称(客将)与“宝具 xxx 等级X”
        x1, x2 = int(w * 0.03), int(w * 0.66)
        roi = screen_bgr[y1:y2, x1:x2]
        if roi.size == 0:
            continue
        try:
            res, _ = ocr_engine(roi)
        except Exception:
            continue

        roi_w = float(x2 - x1)
        roi_h = float(y2 - y1)
        row_lv: Optional[int] = None
        np_lv = 1
        lv_top_y = y1 + int(h * 0.02)
        is_npc = False
        for box, text, _ in (res or []):
            if any(kw in text for kw in ("客将", "NPC", "npc")):
                is_npc = True
            bx_center = sum(p[0] for p in box) / 4.0
            by_center = sum(p[1] for p in box) / 4.0

            # 1) 左侧头像区（全屏 x < 19%，即 roi_w 前 26%）读取从者等级（如 等级110/110）
            if bx_center <= roi_w * 0.27:
                m = re.search(r"(?:等级|LV\.?|Lv\.?)?\s*(\d{1,3})(?:\s*/\s*\d{1,3})?", text)
                if m:
                    val = int(m.group(1))
                    if 1 <= val <= 120:
                        row_lv = val
                        lv_top_y = y1 + int(min(p[1] for p in box))
            # 2) 中部下半行（“宝具”行）读取宝具等级（如 等级5 / 等级3）
            elif by_center >= roi_h * 0.48 or "宝具" in text:
                m_np = re.search(r"(?:等级|LV\.?|Lv\.?)\s*([1-5])\b", text)
                if m_np:
                    np_lv = int(m_np.group(1))

        if row_lv is not None:
            aff_rank, aff_label = _detect_support_class_affinity(screen_bgr, lv_top_y)
            click_x = int(w * 0.50)
            click_y = min(int(h * 0.87), lv_top_y + int(h * 0.07))
            results.append((is_npc, row_lv, np_lv, aff_rank, aff_label, click_x, click_y))

    return results


def pick_highest_level_support(
    screen_bgr: np.ndarray,
    ocr_engine=None,
    prefer_player: bool = True,
    min_player_level: int = 100,
    min_np_level: int = 3,
) -> Optional[Tuple[int, int, int, int, bool, int, str]]:
    """
    从当前可见助战列表中按以下优先级选出最优助战：
      1. 玩家助战优先于系统客将 NPC（当 prefer_player=True）；
      2. 同时满足最低等级（lv >= min_player_level）与最低宝具等级（np_lv >= min_np_level）优先；
      3. 职阶克制优先：仅橙红▲ (3) > 橙红▲≥蓝▼ (2) > 无标记 (1) > 蓝色▼ (0)；
      4. 同克制档位下按宝具等级、从者等级降序。
    返回: (click_x, click_y, level, np_level, is_npc, aff_rank, aff_label) 或 None
    """
    rows = scan_visible_supports(screen_bgr, ocr_engine=ocr_engine)
    if not rows:
        return None

    def _sort_key(r: Tuple[bool, int, int, int, str, int, int]):
        is_npc, lv, np_lv, aff_rank, _, _, cy = r
        npc_pen = 1 if (prefer_player and is_npc) else 0
        qualified = (not is_npc) and (lv >= min_player_level) and (np_lv >= min_np_level)
        qual_pen = 0 if qualified else 1
        return (npc_pen, qual_pen, -aff_rank, -np_lv, -lv, cy)

    rows.sort(key=_sort_key)
    is_npc, lv, np_lv, aff_rank, aff_label, cx, cy = rows[0]
    return cx, cy, lv, np_lv, is_npc, aff_rank, aff_label


def cluster_cards_by_servant(
    screen_bgr: np.ndarray,
    card_positions: List[Tuple[float, float]],
    sim_threshold: float = 0.86,
) -> List[int]:
    """
    通过对比 5 张底部指令卡上方的从者头像区域相似度，为每张卡分配所属从者分组 ID。
    同一从者的 3 张卡会分到相同 ID，用于触发 4 段 EX 攻击（Brave Chain）。
    """
    h, w = screen_bgr.shape[:2]
    feats: List[np.ndarray] = []
    for rx, ry in card_positions:
        cx, cy = int(w * rx), int(h * ry)
        # 截取指令卡上半部分的从者立绘/头像区域（避开下方的力/技/迅文字）
        y1 = max(0, cy - int(h * 0.115))
        y2 = max(y1 + 8, cy - int(h * 0.025))
        x1 = max(0, cx - int(w * 0.036))
        x2 = min(w, cx + int(w * 0.036))
        patch = screen_bgr[y1:y2, x1:x2]
        if patch.size == 0:
            feats.append(np.zeros(32 * 32 * 3, dtype=np.float32))
            continue
        small = cv2.resize(patch, (32, 32)).astype(np.float32).reshape(-1)
        small -= small.mean()
        norm = float(np.linalg.norm(small))
        feats.append(small / norm if norm > 1e-6 else small)

    groups = [-1] * len(card_positions)
    next_gid = 0
    for i in range(len(card_positions)):
        if groups[i] != -1:
            continue
        groups[i] = next_gid
        for j in range(i + 1, len(card_positions)):
            if groups[j] == -1 and float(np.dot(feats[i], feats[j])) >= sim_threshold:
                groups[j] = next_gid
        next_gid += 1
    return groups


def detect_card_affinities(
    card_screen_bgr: np.ndarray,
    card_positions: List[Tuple[float, float]],
) -> List[str]:
    """
    检测底部 5 张指令卡右上角的职阶相性标识：
    - "weak"   (克制，红色向上三角 + 红底白字“克制”)
    - "resist" (抵抗，蓝色向下三角 + 蓝底白字“抵抗”)
    - "normal" (普通，无标识)
    """
    h, w = card_screen_bgr.shape[:2]
    affinities: List[str] = []
    for rx, ry in card_positions:
        cx, cy = int(w * rx), int(h * ry)
        # 标识位于每张指令卡的右上角（x: cx+2.5%..cx+8.0%, y: cy-17.5%..cy-11.5%）
        x1 = max(0, cx + int(w * 0.025))
        x2 = min(w, cx + int(w * 0.080))
        y1 = max(0, cy - int(h * 0.175))
        y2 = min(h, cy - int(h * 0.115))
        patch = card_screen_bgr[y1:y2, x1:x2]
        if patch.size == 0:
            affinities.append("normal")
            continue
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        sat_mask = (hsv[:, :, 1] >= 130) & (hsv[:, :, 2] >= 115)
        if np.count_nonzero(sat_mask) < 40:
            affinities.append("normal")
            continue
        hue = hsv[:, :, 0][sat_mask]
        red_cnt = int(np.count_nonzero((hue <= 10) | (hue >= 168)))
        blue_cnt = int(np.count_nonzero((hue >= 95) & (hue <= 132)))
        if red_cnt >= 60 and red_cnt > blue_cnt * 1.5:
            affinities.append("weak")
        elif blue_cnt >= 60 and blue_cnt > red_cnt * 1.5:
            affinities.append("resist")
        else:
            affinities.append("normal")
    return affinities


def read_card_crit_rates_ocr(
    card_screen_bgr: np.ndarray,
    card_positions: List[Tuple[float, float]],
    ocr_engine=None,
) -> List[int]:
    """
    使用单次 RapidOCR 扫描底部 5 张指令卡上方的暴击星概率条（如 20% / 50% / 100%），
    按水平坐标就近分配给对应的 5 张指令卡，返回 [c1, c2, c3, c4, c5]（0~100）。
    """
    import re

    rates = [0] * len(card_positions)
    if ocr_engine is None:
        return rates

    h, w = card_screen_bgr.shape[:2]
    x1, x2 = int(w * 0.02), int(w * 0.96)
    y1, y2 = int(h * 0.485), int(h * 0.565)
    strip = card_screen_bgr[y1:y2, x1:x2]
    if strip.size == 0:
        return rates

    try:
        res, _ = ocr_engine(strip)
    except Exception:
        return rates

    card_xs = [int(w * rx) for rx, _ in card_positions]
    for box, text, _ in (res or []):
        if "%" not in text and "％" not in text:
            continue
        m = re.search(r"(\d{1,3})", text)
        if not m:
            continue
        val = int(m.group(1))
        if not (0 <= val <= 100):
            continue
        gx = x1 + int(sum(p[0] for p in box) / 4)
        # 分配给水平距离最近的指令卡（允许误差在 10% 屏宽内）
        nearest_idx = min(range(len(card_xs)), key=lambda i: abs(card_xs[i] - gx))
        if abs(card_xs[nearest_idx] - gx) <= int(w * 0.10):
            rates[nearest_idx] = max(rates[nearest_idx], val)
    return rates


def choose_best_card_plan(
    bottom_colors: List[str],
    bottom_groups: List[int],
    ready_np_colors: List[str],
    bottom_affinities: Optional[List[str]] = None,
    bottom_crits: Optional[List[int]] = None,
) -> Tuple[List[int], str]:
    """
    综合考虑同色连携（红 > 蓝 > 绿）、三色不同（Mighty Chain）、同从者三卡（EX 第4段攻击）、
    克制/抵抗相性（优先克制、避开抵抗）、暴击几率（优先高暴击）以及已就绪宝具卡的颜色加成，
    选出最优的底部指令卡索引顺序。

    返回: (selected_bottom_indices_in_play_order, reason_str)
    """
    from itertools import combinations

    np_colors = ready_np_colors[:3]
    need = max(0, 3 - len(np_colors))
    if need == 0:
        return [], "三宝具连发"

    affs = bottom_affinities or ["normal"] * len(bottom_colors)
    crits = bottom_crits or [0] * len(bottom_colors)

    color_val = {"buster": 9, "arts": 6, "quick": 3, "unknown": 0}
    aff_val = {"weak": 28, "normal": 0, "resist": -25}
    best_score = -10**9
    best_combo: Tuple[int, ...] = tuple(range(need))
    best_tag = "普通选卡"

    for combo in combinations(range(len(bottom_colors)), need):
        all_colors = np_colors + [bottom_colors[i] for i in combo]
        cset = set(all_colors)

        # 1. 同色 Chain / 三色 Mighty Chain 评分（三红 > 三蓝 > 三色不同 > 三绿 > 杂色）
        chain_score = 0
        tag = "杂色"
        if len(all_colors) == 3 and "unknown" not in cset:
            if cset == {"buster"}:
                chain_score, tag = 100, "三红Buster连携"
            elif cset == {"arts"}:
                chain_score, tag = 85, "三蓝Arts连携"
            elif cset == {"buster", "arts", "quick"}:
                chain_score, tag = 75, "三色Mighty连携"
            elif cset == {"quick"}:
                chain_score, tag = 60, "三绿Quick连携"

        # 2. 同从者三张底部卡（触发 Brave Chain 额外第 4 段 EX 攻击）
        brave_score = 0
        if len(np_colors) == 0 and len(combo) == 3:
            if bottom_groups[combo[0]] == bottom_groups[combo[1]] == bottom_groups[combo[2]]:
                brave_score = 45
                tag = f"{tag}+同从者EX4段" if tag != "杂色" else "同从者Brave连携(EX4段)"

        # 3. 职阶克制（+28）/ 抵抗（-25）与暴击几率（0~100% -> 0~25分）加权
        aff_score = sum(aff_val.get(affs[i], 0) for i in combo)
        crit_score = sum(int(crits[i] * 0.25) for i in combo)

        # 4. 单卡颜色权重微调（红 > 蓝 > 绿）
        indiv_score = sum(color_val.get(c, 0) for c in all_colors)
        total = chain_score + brave_score + aff_score + crit_score + indiv_score
        if total > best_score:
            best_score = total
            best_combo = combo
            best_tag = tag

    # 5. 决定这几张底部卡的出牌顺序
    chosen = list(best_combo)
    all_c = np_colors + [bottom_colors[i] for i in chosen]
    if set(all_c) == {"buster", "arts", "quick"} or len(np_colors) >= 1:
        # 两种情况将高伤卡（红卡/高克制/高暴击）放末尾吃最高的第 3 卡位置倍率：
        # 1) 三色 Mighty Chain 自动附带全首卡加成 (Q -> A -> B)；
        # 2) 本回合已有宝具打头阵（首卡加成由宝具决定），后续平A按 Q -> A -> B 递增输出
        order_rank = {"quick": 0, "arts": 1, "buster": 2, "unknown": -1}
        chosen.sort(key=lambda idx: (order_rank.get(bottom_colors[idx], -1), aff_val.get(affs[idx], 0), crits[idx]))
    else:
        # 纯平A回合把红卡放首张（吃红卡首卡增伤），若有多张红卡则首尾放红（高克制/高暴击放后手吃更高倍率）
        busters = [i for i in chosen if bottom_colors[i] == "buster"]
        others = [i for i in chosen if bottom_colors[i] != "buster"]
        if len(busters) >= 2 and others:
            busters.sort(key=lambda idx: (aff_val.get(affs[idx], 0), crits[idx]))
            chosen = [busters[0]] + others + busters[1:]
        else:
            order_rank = {"buster": 0, "arts": 1, "quick": 2, "unknown": 3}
            chosen.sort(key=lambda idx: (order_rank.get(bottom_colors[idx], 3), -aff_val.get(affs[idx], 0), -crits[idx]))

    return chosen, best_tag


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


def extract_skill_icon(screen_bgr: np.ndarray, norm_pos: Tuple[float, float]) -> np.ndarray:
    """裁剪指定技能格子的内部图标区域，用于重复技能去重与保命/治疗图标匹配。"""
    h, w = screen_bgr.shape[:2]
    cx, cy = int(w * norm_pos[0]), int(h * norm_pos[1])
    r = max(24, int(min(w, h) * 0.028))
    y1, y2 = max(0, cy - r), min(h, cy + r)
    x1, x2 = max(0, cx - r), min(w, cx + r)
    return screen_bgr[y1:y2, x1:x2]


def _icon_feature_vec(icon_bgr: np.ndarray) -> np.ndarray:
    if icon_bgr.size == 0:
        return np.zeros(32 * 32 * 3, dtype=np.float32)
    small = cv2.resize(icon_bgr, (32, 32)).astype(np.float32).reshape(-1)
    small -= small.mean()
    norm = float(np.linalg.norm(small))
    return small / norm if norm > 1e-6 else small


def are_skill_icons_duplicate(
    icon_a: np.ndarray,
    icon_b: np.ndarray,
    sim_threshold: float = 0.90,
) -> bool:
    """判断两个技能图标是否为同款重复技能（如两名从者同时拥有领导力/魔放）。"""
    fa = _icon_feature_vec(icon_a)
    fb = _icon_feature_vec(icon_b)
    return float(np.dot(fa, fb)) >= sim_threshold


def load_skill_icon_dir(folder: Path) -> Dict[str, np.ndarray]:
    icons: Dict[str, np.ndarray] = {}
    if not folder.exists():
        return icons
    for p in sorted(folder.glob("*.png")):
        data = np.fromfile(str(p), dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if img is not None:
            icons[p.stem] = img
    return icons


def match_defensive_skill_icon(
    icon_bgr: np.ndarray,
    defensive_icons: Dict[str, np.ndarray],
    threshold: float = 0.78,
) -> Optional[str]:
    """
    判断某个技能图标是否属于保命/治疗/解除弱体/盾牌/回避/无敌黑名单。
    命中返回模板名称，未命中返回 None。
    """
    if icon_bgr.size == 0 or not defensive_icons:
        return None
    ih, iw = icon_bgr.shape[:2]
    for name, tpl in defensive_icons.items():
        # 缩放到相同尺寸后用归一化相关系数对比（抗轻微裁剪尺寸差异）
        tpl_resized = cv2.resize(tpl, (iw, ih))
        res = cv2.matchTemplate(icon_bgr, tpl_resized, cv2.TM_CCOEFF_NORMED)
        if float(res[0, 0]) >= threshold:
            return name
    return None


def detect_danger_dialog_ocr(
    screen_bgr: np.ndarray,
    ocr_engine=None,
) -> Optional[Tuple[str, str]]:
    """
    双层零消耗安全防呆：使用 RapidOCR 检测画面中央是否出现战败续关、圣晶石/令咒消耗或 AP 恢复弹窗。
    返回:
      - ("defeat_or_revive", matched_text) : 战败/撤退/令咒复活/圣晶石复活
      - ("ap_recovery", matched_text)      : 行动力不足/吃苹果/圣晶石回体
      - None                               : 安全
    """
    if ocr_engine is None:
        return None

    h, w = screen_bgr.shape[:2]
    roi = screen_bgr[int(h * 0.18) : int(h * 0.78), int(w * 0.18) : int(w * 0.82)]
    if roi.size == 0:
        return None
    try:
        res, _ = ocr_engine(roi)
    except Exception:
        return None

    defeat_kws = ("撤退", "全军覆没", "战斗失败", "败北", "使用圣晶石", "消耗圣晶石", "使用令咒", "消耗令咒", "令咒复活", "灵脉石")
    ap_kws = ("行动力不足", "AP不足", "恢复行动力", "行动力恢复", "黄金果实", "白银果实", "青铜果实", "黄金苹果", "白银苹果")

    for _, text, _ in (res or []):
        for kw in defeat_kws:
            if kw in text:
                return "defeat_or_revive", text
        for kw in ap_kws:
            if kw in text:
                return "ap_recovery", text
    return None


def verify_quest_card_ap_ocr(
    screen_bgr: np.ndarray,
    card_center_px: Tuple[int, int],
    ocr_engine=None,
) -> Optional[int]:
    """
    0 AP 进本前硬核对：扫描目标关卡卡片附近的 AP 消耗数字（如 "AP 0" -> 0, "AP 21" -> 21）。
    未读出返回 None。
    """
    import re

    if ocr_engine is None:
        return None

    h, w = screen_bgr.shape[:2]
    _, cy = card_center_px
    x1, x2 = int(w * 0.56), int(w * 0.82)
    y1 = max(0, cy - int(h * 0.05))
    y2 = min(h, cy + int(h * 0.09))
    roi = screen_bgr[y1:y2, x1:x2]
    if roi.size == 0:
        return None
    padded = cv2.copyMakeBorder(roi, 16, 16, 16, 16, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    try:
        res, _ = ocr_engine(padded)
    except Exception:
        return None

    for _, text, _ in (res or []):
        m = re.search(r"AP\s*[:：]?\s*(\d{1,3})", text, flags=re.IGNORECASE)
        if m:
            return int(m.group(1))
    return None


def find_free_quest_card_ocr(
    screen_bgr: np.ndarray,
    ocr_engine=None,
) -> Optional[Tuple[int, int, str, Optional[int]]]:
    """
    在右侧展开的关卡列表中，使用 RapidOCR 查找“Free Quest / 自由关卡”卡片。
    返回: (click_x, click_y, card_text, ap_cost) 或 None
    """
    if ocr_engine is None:
        return None

    h, w = screen_bgr.shape[:2]
    x1, x2 = int(w * 0.48), int(w * 0.94)
    y1, y2 = int(h * 0.18), int(h * 0.84)
    roi = screen_bgr[y1:y2, x1:x2]
    if roi.size == 0:
        return None
    try:
        res, _ = ocr_engine(roi)
    except Exception:
        return None

    for box, text, _ in (res or []):
        low = text.lower().replace(" ", "")
        if "freequest" in low or "自由关卡" in text or ("free" in low and "quest" in low):
            cx = x1 + int(sum(p[0] for p in box) / 4)
            cy = y1 + int(sum(p[1] for p in box) / 4)
            ap_cost = verify_quest_card_ap_ocr(screen_bgr, (cx, cy), ocr_engine=ocr_engine)
            return cx, cy, text, ap_cost
    return None


def find_map_orange_badge(screen_bgr: np.ndarray) -> Optional[Tuple[int, int]]:
    """
    在特异点/异闻带地图视野内查找未首通自由本的亮橙色数字圆圈角标（排除底部礼盒/任务角标与顶栏），
    返回对应城镇图标的点击坐标 (town_x, town_y)。
    """
    h, w = screen_bgr.shape[:2]
    # 排除顶部标题栏 (y < 18%)、底部礼盒/任务/菜单栏 (y > 72%) 以及左右边缘
    x1, x2 = int(w * 0.08), int(w * 0.90)
    y1, y2 = int(h * 0.18), int(h * 0.72)
    roi = screen_bgr[y1:y2, x1:x2]
    if roi.size == 0:
        return None

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    # 橙色未通角标圆圈：高饱和高亮度亮橙色 (H: 6~18, S >= 180, V >= 190)
    mask = ((hsv[:, :, 0] >= 6) & (hsv[:, :, 0] <= 18) & (hsv[:, :, 1] >= 180) & (hsv[:, :, 2] >= 190)).astype(np.uint8) * 255
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best_pt: Optional[Tuple[int, int]] = None
    best_area = 0.0
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if not (1200 <= area <= 10000):
            continue
        peri = cv2.arcLength(cnt, True)
        if peri <= 0:
            continue
        circularity = 4.0 * np.pi * area / (peri * peri)
        if circularity < 0.58:
            continue
        if area > best_area:
            best_area = area
            bx, by, bw, bh = cv2.boundingRect(cnt)
            # 橙色角标在城镇图标右上角，向左下微偏移命中城镇本体
            town_x = x1 + bx + bw // 2 - int(w * 0.025)
            town_y = y1 + by + bh // 2 + int(h * 0.035)
            best_pt = (max(10, town_x), min(h - 10, town_y))
    return best_pt


def is_on_singularity_map_ocr(screen_bgr: np.ndarray, ocr_engine=None) -> bool:
    """检查左上角按钮是否为“管理室 / HOME”，确认当前处于特异点或异闻带大地图。"""
    if ocr_engine is None:
        return False
    h, w = screen_bgr.shape[:2]
    roi = screen_bgr[int(h * 0.09) : int(h * 0.21), int(w * 0.005) : int(w * 0.16)]
    if roi.size == 0:
        return False
    try:
        res, _ = ocr_engine(roi)
    except Exception:
        return False
    for _, text, _ in (res or []):
        if "管理室" in text or "HOME" in text.upper():
            return True
    return False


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
