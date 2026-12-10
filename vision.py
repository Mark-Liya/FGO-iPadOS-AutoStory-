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
        专门用于地图上金黄色“下一个”标记的多尺度、抗背景干扰匹配：
        只提取金橙色笔画特征（H: 14~28, S>=120, V>=140），完全忽略背后草地/山地/沙漠/雪地等地图背景差异，
        并支持地图缩放（0.75x ~ 1.08x）。
        """
        tpl = self.templates.get(name)
        if tpl is None:
            return None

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
        if val < threshold:
            return None

        bx = x1 + loc[0]
        by = y1 + loc[1]
        return MatchResult(
            name=name,
            score=float(val),
            center_px=(bx + tw // 2, by + th // 2),
            bbox=(bx, by, tw, th),
        )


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


def detect_ready_np_cards(
    screen_bgr: np.ndarray,
    np_positions: List[Tuple[float, float]],
    np_bars: Optional[List[Tuple[float, float, float]]] = None,
) -> List[Tuple[int, str, Tuple[float, float]]]:
    """
    结合底部 3 名从者的实际宝具充能条判断上方宝具卡是否真正 100% 就绪：
    1. 充能条必须 >= 99.5% 满（避免经典的 98% / 99% NP 误判为满充能）；
    2. 充能条最右侧末端像素也必须亮起（99% 时最右端仍为暗色）。
    返回 [(slot_idx, color, norm_pos), ...]
    """
    if not np_bars:
        return []
    h, w = screen_bgr.shape[:2]
    np_ratios = read_servant_hp_ratios(screen_bgr, np_bars)
    ready: List[Tuple[int, str, Tuple[float, float]]] = []
    for idx, pos in enumerate(np_positions):
        if idx >= len(np_ratios) or np_ratios[idx] < 0.995:
            continue
        # 额外检查 NP 条最右侧 6 像素是否确实亮起（100% 满充能时全条满亮）
        _, x2_n, y_n = np_bars[idx]
        x2 = int(w * x2_n)
        y = int(h * y_n)
        tip = screen_bgr[max(0, y - 2) : min(h, y + 3), max(0, x2 - 6) : x2]
        if tip.size == 0:
            continue
        tip_hsv = cv2.cvtColor(tip, cv2.COLOR_BGR2HSV)
        if float(((tip_hsv[:, :, 1] > 60) & (tip_hsv[:, :, 2] > 100)).mean()) < 0.6:
            continue
        color = classify_command_card_color(screen_bgr, pos)
        ready.append((idx, color, pos))
    return ready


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


def choose_best_card_plan(
    bottom_colors: List[str],
    bottom_groups: List[int],
    ready_np_colors: List[str],
) -> Tuple[List[int], str]:
    """
    综合考虑同色连携（红 > 蓝 > 绿）、三色不同（Mighty Chain）、同从者三卡（EX 第4段攻击）
    以及已就绪宝具卡的颜色加成，选出最优的底部指令卡索引顺序。

    返回: (selected_bottom_indices_in_play_order, reason_str)
    """
    from itertools import combinations

    np_colors = ready_np_colors[:3]
    need = max(0, 3 - len(np_colors))
    if need == 0:
        return [], "三宝具连发"

    color_val = {"buster": 9, "arts": 6, "quick": 3, "unknown": 0}
    best_score = -1
    best_combo: Tuple[int, ...] = tuple(range(need))
    best_tag = "普通选卡"

    for combo in combinations(range(len(bottom_colors)), need):
        all_colors = np_colors + [bottom_colors[i] for i in combo]
        cset = set(all_colors)

        # 1. 同色 Chain / 三色 Mighty Chain 评分（红 > 蓝 > 绿 > 三色不同 > 杂色）
        chain_score = 0
        tag = "杂色"
        if len(all_colors) == 3 and "unknown" not in cset:
            if cset == {"buster"}:
                chain_score, tag = 100, "三红Buster连携"
            elif cset == {"arts"}:
                chain_score, tag = 85, "三蓝Arts连携"
            elif cset == {"quick"}:
                chain_score, tag = 75, "三绿Quick连携"
            elif cset == {"buster", "arts", "quick"}:
                chain_score, tag = 65, "三色Mighty连携"

        # 2. 同从者三张底部卡（触发 Brave Chain 额外第 4 段 EX 攻击）
        brave_score = 0
        if len(np_colors) == 0 and len(combo) == 3:
            if bottom_groups[combo[0]] == bottom_groups[combo[1]] == bottom_groups[combo[2]]:
                brave_score = 45
                tag = f"{tag}+同从者EX4段" if tag != "杂色" else "同从者Brave连携(EX4段)"

        # 3. 单卡颜色权重微调（红 > 蓝 > 绿）
        indiv_score = sum(color_val.get(c, 0) for c in all_colors)
        total = chain_score + brave_score + indiv_score
        if total > best_score:
            best_score = total
            best_combo = combo
            best_tag = tag

    # 4. 决定这几张底部卡的出牌顺序
    chosen = list(best_combo)
    all_c = np_colors + [bottom_colors[i] for i in chosen]
    if set(all_c) == {"buster", "arts", "quick"}:
        # 三色 Mighty Chain 自动附带全部首卡加成，把红卡放最后享受最高第3张卡倍率 (Q -> A -> B)
        order_rank = {"quick": 0, "arts": 1, "buster": 2, "unknown": 3}
        chosen.sort(key=lambda idx: order_rank.get(bottom_colors[idx], 3))
    else:
        # 其他情况把红卡放首张（吃红卡首卡增伤），若有多张红卡则首尾放红（如 红 -> 蓝/绿 -> 红）
        busters = [i for i in chosen if bottom_colors[i] == "buster"]
        others = [i for i in chosen if bottom_colors[i] != "buster"]
        if len(busters) >= 2 and others:
            chosen = [busters[0]] + others + busters[1:]
        else:
            order_rank = {"buster": 0, "arts": 1, "quick": 2, "unknown": 3}
            chosen.sort(key=lambda idx: order_rank.get(bottom_colors[idx], 3))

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
