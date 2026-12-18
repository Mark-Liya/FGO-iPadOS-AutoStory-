"""
FGO B服 iPad 全自动推剧情主脚本
特点：
- 纯 CPU 单线程 + 低进程优先级运行，绝不干扰后台模型训练
- 基于状态机循环：地图选关 -> 跳过剧情 -> 选助战 -> 开始任务 -> 自动战斗 -> 结算跳过
- 内置安全兜底：团灭自动暂停、超时回合暂停、AP 不足可配置停止或吃苹果
"""

from __future__ import annotations

import ctypes
import sys
import time
from datetime import datetime
from typing import List, Tuple

import cv2

import config
from vision import (
    TemplateMatcher,
    are_skill_icons_duplicate,
    choose_best_card_plan,
    classify_command_card_color,
    cluster_cards_by_servant,
    detect_card_affinities,
    detect_ready_np_cards,
    extract_skill_icon,
    is_skill_ready,
    load_skill_icon_dir,
    match_defensive_skill_icon,
    pick_highest_level_support,
    read_card_crit_rates_ocr,
    read_max_enemy_hp_ocr,
    read_servant_hp_ratios,
    read_servant_names_ocr,
)
from wda_client import WDAClient


def set_low_process_priority() -> None:
    """在 Windows 下将本脚本进程优先级调为 BELOW_NORMAL，确保不与模型训练抢占 CPU。"""
    if sys.platform != "win32":
        return
    try:
        BELOW_NORMAL_PRIORITY_CLASS = 0x00004000
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        ctypes.windll.kernel32.SetPriorityClass(handle, BELOW_NORMAL_PRIORITY_CLASS)
        print("[系统] 已将脚本进程优先级设为 BELOW_NORMAL（低优先级，不影响模型训练）")
    except Exception:
        pass


class FGOStoryBot:
    def __init__(self) -> None:
        self.wda = WDAClient(
            base_url=config.WDA_URL,
            timeout=config.WDA_TIMEOUT,
            jitter_px=config.CLICK_JITTER_PX,
        )
        self.matcher = TemplateMatcher(config.TEMPLATE_DIR)
        self.defensive_skill_icons = load_skill_icon_dir(config.DEFENSIVE_SKILL_DIR)
        self.turn_counter = 0
        self.unknown_streak = 0
        self.in_battle = False
        self.known_empty_skill_slots: dict[int, object] = {}  # 记录本场战斗误触详情页的空技能槽图像特征
        self._last_tpl_check = time.time()
        self._last_tpl_count = len(self.matcher.templates) + len(self.defensive_skill_icons)

    def _maybe_reload_templates(self) -> None:
        now = time.time()
        if now - self._last_tpl_check < 5.0:
            return
        self._last_tpl_check = now
        pngs = list(config.TEMPLATE_DIR.glob("*.png"))
        def_pngs = list(config.DEFENSIVE_SKILL_DIR.glob("*.png")) if config.DEFENSIVE_SKILL_DIR.exists() else []
        total = len(pngs) + len(def_pngs)
        if total != self._last_tpl_count:
            self.matcher.reload()
            self.defensive_skill_icons = load_skill_icon_dir(config.DEFENSIVE_SKILL_DIR)
            self._last_tpl_count = len(self.matcher.templates) + len(self.defensive_skill_icons)
            self.log(
                f"[热更新] 已重新加载模板 ({len(self.matcher.templates)} 常规, "
                f"{len(self.defensive_skill_icons)} 保命技能)"
            )

    def log(self, msg: str) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        print(f"[{ts}] {msg}")

    def _tap_match(self, match, wait_sec: float = 0.8) -> None:
        self.log(f"命中模板 [{match.name}] (score={match.score:.2f}) -> 点击 {match.center_px}")
        self.wda.tap_px(*match.center_px)
        time.sleep(wait_sec)

    def _select_best_support(self, screen) -> None:
        """
        智能助战选择：
        1. 除强制锁系统客将的关卡外，要求玩家助战等级 >= SUPPORT_MIN_PLAYER_LEVEL（默认 101，即严格高于 100 级）；
        2. 职阶克制优先：仅橙红▲ (3) > 橙红▲≥蓝▼ (2) > 无标记 (1) > 蓝色▼ (0)；
        3. 若当前页没有达标的克制玩家助战（或全是客将），自动向下翻页（最多 SUPPORT_MAX_SCROLLS 次）：
           - 看到达标且克制（aff_rank >= 2）的玩家助战立即选定；
           - 看到达标但无标记/被克的玩家助战会继续往下翻找克制（若翻到底没找到，则回到或选择当前最合适者）；
           - 强制锁客将滑不动时自动停止并选克制最高/等级最高的客将。
        """
        import numpy as np

        ocr = self.matcher.get_ocr_engine()
        cur = screen
        # 记录翻页前已看到的最优“无标记/被克但等级达标”玩家（仅在没翻到克制时用于提示）
        for scroll_idx in range(config.SUPPORT_MAX_SCROLLS + 1):
            best = pick_highest_level_support(
                cur,
                ocr_engine=ocr,
                prefer_player=config.SUPPORT_PREFER_PLAYER,
                min_player_level=config.SUPPORT_MIN_PLAYER_LEVEL,
                min_np_level=config.SUPPORT_MIN_NP_LEVEL,
            )
            if best:
                sx, sy, lv, np_lv, is_npc, aff_rank, aff_label = best
                is_qualified_player = (
                    (not is_npc)
                    and (lv >= config.SUPPORT_MIN_PLAYER_LEVEL)
                    and (np_lv >= config.SUPPORT_MIN_NP_LEVEL)
                )
                # 立即选定的条件：
                # - 已找到“等级 >= 100 且 宝具 >= 3宝 且 克制(▲ 或 ▲≥▼)”的玩家助战；或
                # - 已达最大翻页次数
                if (
                    (not config.SUPPORT_PREFER_PLAYER)
                    or (is_qualified_player and aff_rank >= 2)
                    or (scroll_idx >= config.SUPPORT_MAX_SCROLLS)
                ):
                    role_tag = "系统客将NPC" if is_npc else "玩家助战"
                    self.log(f"检测到助战界面 -> 选择最优 [{role_tag}] Lv.{lv} {np_lv}宝 [{aff_label}] ({sx}, {sy})")
                    self.wda.tap_px(sx, sy)
                    time.sleep(1.3)
                    return

                self.log(
                    f"当前页最优为 [{'客将NPC' if is_npc else '玩家'} Lv.{lv} {np_lv}宝 {aff_label}]，"
                    f"继续下滑寻找 ≥{config.SUPPORT_MIN_PLAYER_LEVEL}级且≥{config.SUPPORT_MIN_NP_LEVEL}宝克制玩家助战 "
                    f"({scroll_idx + 1}/{config.SUPPORT_MAX_SCROLLS})..."
                )
            else:
                if scroll_idx >= config.SUPPORT_MAX_SCROLLS:
                    break
                self.log(f"当前页未读出有效助战，尝试向下滑动 ({scroll_idx + 1}/{config.SUPPORT_MAX_SCROLLS})...")

            # 向下滑动助战列表
            self.wda.swipe_norm(0.50, 0.78, 0.50, 0.38, duration_ms=420)
            time.sleep(0.9)
            nxt = self.wda.screenshot()
            diff = float(
                np.abs(
                    nxt[int(nxt.shape[0] * 0.30) : int(nxt.shape[0] * 0.88), :].astype("int16")
                    - cur[int(cur.shape[0] * 0.30) : int(cur.shape[0] * 0.88), :].astype("int16")
                ).mean()
            )
            cur = nxt
            if diff < 3.0:
                self.log("助战列表已滑到底部（可能为强制客将关卡），直接从当前页按克制、宝具与等级择优")
                best = pick_highest_level_support(
                    cur,
                    ocr_engine=ocr,
                    prefer_player=config.SUPPORT_PREFER_PLAYER,
                    min_player_level=config.SUPPORT_MIN_PLAYER_LEVEL,
                    min_np_level=config.SUPPORT_MIN_NP_LEVEL,
                )
                if best:
                    sx, sy, lv, np_lv, is_npc, aff_rank, aff_label = best
                    self.log(f"选择 [{'系统客将NPC' if is_npc else '玩家助战'}] Lv.{lv} {np_lv}宝 [{aff_label}] ({sx}, {sy})")
                    self.wda.tap_px(sx, sy)
                    time.sleep(1.3)
                    return
                break

        self.log("助战界面兜底 -> 选择第一位助战")
        self.wda.tap_norm(*config.POS_SUPPORT_FIRST)
        time.sleep(1.3)

    def _tap_skill_target(self) -> None:
        """
        依次尝试点击“请选择对象”弹窗中的从者头像：
        - 3人或1人在场时头像在正中 (0.50, 0.52)；
        - 2人在场时头像自动居中排版在 (0.38, 0.52) 与 (0.62, 0.52)（正中 0.50 是空隙！）；
        - 极少数不可选自身技能则继续尝试 (0.26, 0.52) / (0.74, 0.52)。
        点到有效目标且“请选择对象”消失后立即停止。
        """
        candidates = [
            config.DEFAULT_SKILL_TARGET_POS,
            (0.38, 0.52),
            (0.62, 0.52),
            (0.26, 0.52),
            (0.74, 0.52),
        ]
        for pos in candidates:
            self.wda.tap_norm(*pos)
            time.sleep(0.55)
            cur = self.wda.screenshot()
            if not self.matcher.find(cur, "skill_target", config.MATCH_THRESHOLD, roi_norm=(0.35, 0.22, 0.65, 0.42)):
                return

    def _wait_attack_ready(self, timeout_sec: float = 4.5) -> tuple[bool, object]:
        """等待技能动画结束、右下角 Attack 按钮重新出现。"""
        deadline = time.time() + timeout_sec
        last_img = None
        while time.time() < deadline:
            last_img = self.wda.screenshot()
            if self.matcher.find(last_img, "attack", config.MATCH_THRESHOLD, roi_norm=(0.65, 0.55, 1.0, 1.0)):
                return True, last_img
            # 如果意外弹出了带 × 的弹窗，立即关掉
            m_close = self.matcher.find(last_img, "close_btn", config.MATCH_THRESHOLD)
            if m_close:
                self.wda.tap_px(*m_close.center_px)
                time.sleep(0.5)
                continue
            time.sleep(0.4)
        return False, last_img

    def _cast_ready_skills(self, screen, allow_defensive: bool = False):
        """
        智能释放当前高亮可用（未锁、未冷却）的从者技能：
        - 进攻/增益类技能：开场即放、CD 转好即放、换后备新从者上场后自动接着放；
        - 同款重复技能（图标余弦相似度 >= SKILL_DUP_SIMILARITY）：本回合只放排在最前的第 1 个；
        - 保命/治疗/弱体解除/盾牌/回避/无敌技能（匹配 templates/defensive_skills/）：仅当 allow_defensive=True（残血）时释放。
        """
        cur_screen = screen
        cast_count = 0
        cast_icons = []
        for idx, (rx, ry) in enumerate(config.SKILL_POSITIONS, start=1):
            if cast_count >= config.MAX_SKILLS_PER_TURN:
                break
            if not is_skill_ready(cur_screen, (rx, ry)):
                continue

            icon = extract_skill_icon(cur_screen, (rx, ry))

            # 0) 若该槽位在本场战斗中曾误触角色详情（例如仅有 2 个技能的从者的第 3 槽），且画面特征未变，则直接跳过；
            #    若该角色阵亡换上拥有 3 技能的新从者，画面特征变化后会自动恢复释放。
            prev_empty = self.known_empty_skill_slots.get(idx)
            if prev_empty is not None and are_skill_icons_duplicate(icon, prev_empty, sim_threshold=0.85):
                continue

            # 1) 保命/治疗/解弱/盾牌/回避/无敌技能过滤：满血时不放，残血时解锁
            def_hit = match_defensive_skill_icon(
                icon,
                self.defensive_skill_icons,
                threshold=config.DEFENSIVE_SKILL_THRESHOLD,
            )
            if def_hit and not allow_defensive:
                self.log(f"跳过保命/治疗技能 #{idx} [{def_hit}]（当前血量健康，残血再放）")
                continue

            # 2) 重复技能去重：与本回合已放技能图标高度相似时跳过，只放第一个
            if any(
                are_skill_icons_duplicate(icon, prev, sim_threshold=config.SKILL_DUP_SIMILARITY)
                for prev in cast_icons
            ):
                self.log(f"跳过重复技能 #{idx}（与本回合已释放技能图标相同）")
                continue

            tag = f"保命[{def_hit}]" if def_hit else "进攻/增益"
            self.log(f"检测到可用技能 #{idx} ({tag}) -> 释放")
            self.wda.tap_norm(rx, ry)
            time.sleep(0.75)

            sub = self.wda.screenshot()
            # 3) 优先检查技能二次确认弹窗（“决定”按钮！必须先于 close_btn 检测，因为技能弹窗右上角也有 ×）
            m_yes = self.matcher.find_any(sub, ["skill_confirm", "skip_confirm"], config.MATCH_THRESHOLD)
            if m_yes:
                self.log(f"  检测到技能确认弹窗 [{m_yes.name}] -> 点击确认释放")
                self.wda.tap_px(*m_yes.center_px)
                time.sleep(0.8)
                sub = self.wda.screenshot()
            else:
                # 4) 没有“决定”按钮但出现了 ×，说明该位置没有技能（如仅 2 技能从者的第 3 槽），误触了角色详情弹窗
                #    -> 关闭弹窗、记住该空槽特征，然后 continue 继续释放后面其他角色的技能（不再 break 中断！）
                m_close = self.matcher.find(sub, "close_btn", config.MATCH_THRESHOLD)
                if m_close:
                    self.log(f"  技能槽 #{idx} 触发角色详情弹窗（无此技能）-> 关闭并继续释放后续角色技能")
                    self.known_empty_skill_slots[idx] = icon
                    self.wda.tap_px(*m_close.center_px)
                    time.sleep(0.6)
                    ok, refreshed = self._wait_attack_ready(timeout_sec=3.0)
                    if refreshed is not None:
                        cur_screen = refreshed
                    if not ok:
                        break
                    continue

            # 5) 检测是否弹出单体技能的“请选择对象”窗口（用专属模板 skill_target 精准匹配，不再依赖 × 猜测）
            m_target = self.matcher.find(sub, "skill_target", config.MATCH_THRESHOLD, roi_norm=(0.35, 0.22, 0.65, 0.42))
            if not m_target and not self.matcher.find(sub, "attack", config.MATCH_THRESHOLD, roi_norm=(0.65, 0.55, 1.0, 1.0)):
                time.sleep(0.6)
                sub2 = self.wda.screenshot()
                m_target = self.matcher.find(sub2, "skill_target", config.MATCH_THRESHOLD, roi_norm=(0.35, 0.22, 0.65, 0.42))
            if m_target:
                self.log(f"  检测到单体技能 [请选择对象] (score={m_target.score:.2f}) -> 自动点选存活目标")
                self._tap_skill_target()

            cast_count += 1
            cast_icons.append(icon)
            # 6) 等待本技能动画播完（Attack 重新出现）并额外稳停 0.45 秒再点下一个技能
            ok, next_screen = self._wait_attack_ready(timeout_sec=5.0)
            if ok:
                time.sleep(0.45)
                next_screen = self.wda.screenshot()
            if next_screen is not None:
                cur_screen = next_screen
            if not ok:
                break
        return cur_screen

    def _do_battle_turn(self, screen) -> None:
        self.turn_counter += 1
        self.log(f"进入战斗回合 #{self.turn_counter}")

        if self.turn_counter > config.MAX_TURNS_PER_BATTLE:
            self.log(f"[警告] 单场战斗已超过 {config.MAX_TURNS_PER_BATTLE} 回合，可能遇到机制 Boss，暂停等待人工介入！")
            input("人工处理完后按回车继续，或 Ctrl+C 退出...")
            self.turn_counter = 0
            return

        # 1. 每回合自动扫描 9 个技能格：
        #    - 进攻/增益类技能：开场即放、CD 好了即放、阵亡换新角色上场后自动放（重复图标只放第 1 个）
        #    - 保命/治疗/解弱/盾牌/回避/无敌技能：仅当任意存活从者血量 < SKILL_HP_TRIGGER 时解锁释放
        if config.USE_SKILLS:
            hp_ratios = read_servant_hp_ratios(screen, config.SERVANT_HP_BARS)
            hp_str = " / ".join(f"{r * 100:.0f}%" for r in hp_ratios)
            low_hp = any(0.03 < r < config.SKILL_HP_TRIGGER for r in hp_ratios)
            if low_hp:
                self.log(f"己方血量 [{hp_str}] -> 有从者低于 {config.SKILL_HP_TRIGGER*100:.0f}%，解锁保命/治疗技能！")
            else:
                self.log(f"己方血量 [{hp_str}] -> 仅释放非重复进攻/增益技能（保命/治疗技能保留）")
            screen = self._cast_ready_skills(screen, allow_defensive=low_hp)

        # 2. 点击 Attack 进入选卡界面
        m_atk = self.matcher.find(screen, "attack", config.MATCH_THRESHOLD, roi_norm=(0.65, 0.55, 1.0, 1.0))
        if m_atk:
            self.wda.tap_px(*m_atk.center_px)
        else:
            self.wda.tap_norm(*config.POS_ATTACK_BTN)
        time.sleep(1.2)

        # 3. 截屏识别上方就绪宝具（最高优先级：只要任一从者 NP >= 100% 就必定先放宝具，再选剩余底卡凑连携）
        card_screen = self.wda.screenshot()
        ready_nps, np_ocr_vals = detect_ready_np_cards(
            screen,
            card_screen,
            config.NP_CARD_POSITIONS,
            config.SERVANT_NP_BARS,
            ocr_engine=self.matcher.get_ocr_engine(),
        )
        self.log("己方 NP 读数: " + " / ".join(f"{v}%" if v is not None else "未读出" for v in np_ocr_vals))

        # 特殊从者宝具首位优先（如诸葛孔明：降防宝具永远排在第一位最先释放，再接其他宝具或指令卡）
        if len(ready_nps) >= 2 and config.PRIORITY_FIRST_NP_SERVANTS:
            servant_names = read_servant_names_ocr(
                screen, config.SERVANT_NP_BARS, ocr_engine=self.matcher.get_ocr_engine()
            )
            def _np_priority(item):
                slot_idx = item[0]
                sname = servant_names[slot_idx] if slot_idx < len(servant_names) else ""
                is_prio = any(kw in sname for kw in config.PRIORITY_FIRST_NP_SERVANTS)
                return (0 if is_prio else 1, slot_idx)

            ready_nps.sort(key=_np_priority)
            first_slot = ready_nps[0][0]
            first_name = servant_names[first_slot] if first_slot < len(servant_names) else ""
            if any(kw in first_name for kw in config.PRIORITY_FIRST_NP_SERVANTS):
                self.log(f"检测到优先首位宝具从者 [{first_name}] (位次#{first_slot + 1}) -> 排在第一个释放宝具！")

        # 若有多名从者宝具同时就绪，检查场上敌方最高血量：低于阈值（默认 20,000）时仅放 1 个宝具，留着其余宝具打下波/Boss
        if len(ready_nps) >= 2 and config.MULTI_NP_MIN_ENEMY_HP > 0:
            max_enemy_hp = read_max_enemy_hp_ocr(screen, ocr_engine=self.matcher.get_ocr_engine())
            if max_enemy_hp is not None and max_enemy_hp < config.MULTI_NP_MIN_ENEMY_HP:
                self.log(
                    f"场上敌方最高血量 {max_enemy_hp:,} < {config.MULTI_NP_MIN_ENEMY_HP:,} "
                    f"-> 节省宝具，本回合仅释放 1 个宝具 (NP#{ready_nps[0][0] + 1})"
                )
                ready_nps = ready_nps[:1]
            elif max_enemy_hp is not None:
                self.log(
                    f"场上敌方最高血量 {max_enemy_hp:,} >= {config.MULTI_NP_MIN_ENEMY_HP:,} "
                    f"-> 正常全放全部 {len(ready_nps)} 个就绪宝具"
                )

        ready_np_colors = [c for _, c, _ in ready_nps]
        if ready_nps:
            self.log("【优先释放宝具】检测到已就绪宝具: " + ", ".join(f"NP#{i+1}({c})" for i, c, _ in ready_nps))
            for _, _, np_pos in ready_nps[:3]:
                self.wda.tap_norm(*np_pos)
                time.sleep(0.45)

        bottom_colors = [classify_command_card_color(card_screen, pos) for pos in config.COMMAND_CARD_POSITIONS]
        bottom_groups = cluster_cards_by_servant(card_screen, config.COMMAND_CARD_POSITIONS)
        bottom_affs = detect_card_affinities(card_screen, config.COMMAND_CARD_POSITIONS)
        bottom_crits = read_card_crit_rates_ocr(
            card_screen, config.COMMAND_CARD_POSITIONS, ocr_engine=self.matcher.get_ocr_engine()
        )
        chosen_indices, plan_tag = choose_best_card_plan(
            bottom_colors,
            bottom_groups,
            ready_np_colors,
            bottom_affinities=bottom_affs,
            bottom_crits=bottom_crits,
        )

        aff_zh = {"weak": "克制", "normal": "普通", "resist": "抵抗"}
        card_summary = ", ".join(
            f"#{i+1}({bottom_colors[i]}/{aff_zh[bottom_affs[i]]}/{bottom_crits[i]}%)"
            for i in range(len(bottom_colors))
        )
        self.log(f"底卡详情: {card_summary}")
        self.log(
            f"策略 [{plan_tag}] -> 出牌: "
            + ", ".join(f"#{i+1}({bottom_colors[i]}/{aff_zh[bottom_affs[i]]}/{bottom_crits[i]}%)" for i in chosen_indices)
        )
        for idx in chosen_indices:
            self.wda.tap_norm(*config.COMMAND_CARD_POSITIONS[idx])
            time.sleep(0.48)

        # 兜底检查：若 0.8s 后仍停在选卡界面（例如某张宝具未触发导致只选了 2 张），自动补点一张未选的底卡
        time.sleep(0.8)
        check_img = self.wda.screenshot()
        if self.matcher.find(check_img, "card_back", config.MATCH_THRESHOLD, roi_norm=(0.80, 0.75, 1.0, 1.0)):
            remaining = [i for i in range(len(config.COMMAND_CARD_POSITIONS)) if i not in chosen_indices]
            for extra_idx in remaining:
                self.log(f"选卡尚未满 3 张 -> 自动补点底卡 #{extra_idx + 1}")
                self.wda.tap_norm(*config.COMMAND_CARD_POSITIONS[extra_idx])
                time.sleep(0.5)
                if not self.matcher.find(
                    self.wda.screenshot(), "card_back", config.MATCH_THRESHOLD, roi_norm=(0.80, 0.75, 1.0, 1.0)
                ):
                    break

        # 等待本回合攻击动画播放
        time.sleep(3.0)

    def step(self) -> bool:
        """执行单步状态检测与操作。返回 False 表示应停止主循环。"""
        self._maybe_reload_templates()
        screen = self.wda.screenshot()
        th = config.MATCH_THRESHOLD

        # 0. 安全检测：团灭/撤退界面
        if config.STOP_ON_DEFEAT and self.matcher.has("defeat"):
            m_defeat = self.matcher.find(screen, "defeat", th)
            if m_defeat:
                self.log("[安全暂停] 检测到战斗失败/撤退界面，请人工手打此关！")
                return False

        # 1. AP 不足弹窗
        if self.matcher.has("ap_empty"):
            m_ap = self.matcher.find(screen, "ap_empty", th)
            if m_ap:
                if not config.AUTO_EAT_APPLE:
                    self.log("[安全暂停] 检测到 AP 体力不足且未开启自动吃苹果，脚本停止。")
                    return False
                apple_tpl = f"apple_{config.APPLE_TYPE}"
                m_apple = self.matcher.find(screen, apple_tpl, th)
                if m_apple:
                    self._tap_match(m_apple, 0.8)
                    m_ok = self.matcher.find(self.wda.screenshot(), "confirm_yes", th)
                    if m_ok:
                        self._tap_match(m_ok, 1.2)
                    return True
                self.log(f"[安全暂停] 未找到苹果模板 [{apple_tpl}]，脚本停止。")
                return False

        # 2. 无战斗剧情节的“任务开始”弹窗（优先于 skip_confirm，限定右侧区域绝不误点左侧“取消”）
        m_no_battle = self.matcher.find(screen, "no_battle_start", th, roi_norm=(0.50, 0.55, 0.90, 0.85))
        if m_no_battle:
            self.unknown_streak = 0
            self.in_battle = False
            self._tap_match(m_no_battle, 1.5)
            return True

        # 2.5 剧情跳过确认弹窗（“跳过这段剧情吗 -> 是”，严格限定右半屏 x>=0.50，绝不误匹配左侧“取消/否”白按钮！）
        m_skip_yes = self.matcher.find(screen, "skip_confirm", th, roi_norm=(0.50, 0.50, 0.90, 0.90))
        if m_skip_yes:
            self.unknown_streak = 0
            self._tap_match(m_skip_yes, 1.0)
            return True

        # 3. 剧情界面右上角 SKIP 按钮（纯白笔画抗背景干扰匹配）
        m_skip = self.matcher.find_skip_button(screen, "skip", threshold=0.62)
        if m_skip:
            self.unknown_streak = 0
            self.in_battle = False
            self._tap_match(m_skip, 0.8)
            return True

        # 4. 战斗主界面（检测到 Attack 按钮，适配 iPad 底部蓝边）
        m_atk = self.matcher.find(screen, "attack", th, roi_norm=(0.65, 0.55, 1.0, 1.0))
        if m_atk:
            self.unknown_streak = 0
            self.in_battle = True
            self._do_battle_turn(screen)
            return True

        # 4.5 选卡界面兜底（如果选卡漏点导致卡在指令卡界面，点右下角“◀返回”重置回 Attack 界面重选）
        m_back = self.matcher.find(screen, "card_back", th, roi_norm=(0.80, 0.75, 1.0, 1.0))
        if m_back:
            self.unknown_streak = 0
            self.in_battle = True
            self.log("检测到滞留在指令卡选择界面 -> 点击“返回”重新选卡")
            self.wda.tap_px(*m_back.center_px)
            time.sleep(1.0)
            return True

        # 4.6 单体技能“请选择对象”弹窗兜底（防止直接停在该界面时卡住，自动兼容 1/2/3 人在场排版）
        m_st = self.matcher.find(screen, "skill_target", th, roi_norm=(0.35, 0.22, 0.65, 0.42))
        if m_st:
            self.unknown_streak = 0
            self.in_battle = True
            self.log("检测到 [请选择对象] 弹窗 -> 自动点选存活目标")
            self._tap_skill_target()
            return True

        # 5. 编队确认界面（“开始任务”按钮）
        m_start = self.matcher.find(screen, "start_quest", th, roi_norm=(0.65, 0.60, 1.0, 1.0))
        if m_start:
            self.unknown_streak = 0
            self.turn_counter = 0
            self.in_battle = False
            self.known_empty_skill_slots.clear()
            self._tap_match(m_start, 2.0)
            return True

        # 6. 助战选择界面（跳过系统客将 NPC，必要时自动下滑，选择高等级玩家助战）
        m_sup = self.matcher.find(screen, "support_header", th, roi_norm=(0.0, 0.05, 1.0, 0.32))
        if m_sup:
            self.unknown_streak = 0
            self.in_battle = False
            self._select_best_support(screen)
            return True

        # 7. 结算 / 羁绊 / 战利品 / 好友申请结束 / 误触从者详情返回 / 章节公告与普通弹窗关闭按钮
        m_next = self.matcher.find_any(
            screen,
            ["skill_confirm", "battle_next", "friend_end", "profile_close", "battle_result", "confirm_yes", "close_btn", "popup_close"],
            threshold=th,
        )
        if m_next:
            self.unknown_streak = 0
            if m_next.name != "close_btn":
                self.turn_counter = 0
                self.in_battle = False
            self._tap_match(m_next, 0.8)
            return True

        # 8. 右侧主线关卡卡片（必须在地图 map_arrow 之前检测！因为主线卡片上也有“下一个”，先点它直接进本）
        m_mq = self.matcher.find(screen, "main_quest_card", th, roi_norm=(0.45, 0.15, 1.0, 0.85))
        if m_mq:
            self.unknown_streak = 0
            self.turn_counter = 0
            self.in_battle = False
            self._tap_match(m_mq, 1.5)
            return True

        # 8.5 地图主线节点（三通道：RGB -> 金橙笔画多尺度 -> RapidOCR 识字，定位“下一个”并点击下方城镇）
        m_map = self.matcher.find_map_arrow(screen, "map_arrow", threshold=config.MAP_ARROW_THRESHOLD)
        if not m_map:
            m_map = self.matcher.find_any(
                screen,
                ["map_main", "map_new", "quest_section"],
                threshold=config.MAP_ARROW_THRESHOLD,
            )
        if m_map:
            self.unknown_streak = 0
            self.turn_counter = 0
            self.in_battle = False
            cx, cy = m_map.center_px
            if m_map.name == "map_arrow":
                # 区分“管理室主界面特异点列表（左上角有 ◀通知）”与“特异点内部地图”
                is_lobby = bool(self.matcher.find(screen, "lobby_notice", th, roi_norm=(0.0, 0.08, 0.20, 0.25)))
                if is_lobby:
                    # 主界面所有特异点横幅水平范围固定在 x = 51%~94%（偶/奇数章徽章在左右交替），直接点横幅水平正中 x = 73%
                    target_x = int(screen.shape[1] * 0.73)
                    target_y = min(screen.shape[0] - 10, cy + int(screen.shape[0] * 0.09))
                    self.log(f"命中主界面特异点 [下一个] (score={m_map.score:.2f}) -> 点击当前章节横幅 ({target_x}, {target_y})")
                    self.wda.tap_px(target_x, target_y)
                else:
                    town_y = min(screen.shape[0] - 10, cy + int(screen.shape[0] * config.MAP_TOWN_OFFSET_Y))
                    self.log(f"命中地图 [下一个] (score={m_map.score:.2f}) -> 点击下方城镇 ({cx}, {town_y})")
                    self.wda.tap_px(cx, town_y)
                time.sleep(1.3)
            else:
                self._tap_match(m_map, 1.2)
            return True

        # 9. 未命中已知模板：可能处于加载、战斗动画、剧情对话选项、或结算动画中
        self.unknown_streak += 1
        if self.unknown_streak % 3 == 0:
            self.log(f"画面过渡/对话中（连续 {self.unknown_streak} 次未命中模板）-> 轻点推进")
            # 战斗中绝不点屏幕正中（避免误触从者立绘弹出详情页），只点上方安全空白区
            if (not self.in_battle) and (self.unknown_streak % 6 == 0):
                self.wda.tap_norm(*config.POS_DIALOGUE_CHOICE)
            else:
                self.wda.tap_norm(*config.POS_EMPTY_SAFE)

        if config.SAVE_DEBUG_ON_UNKNOWN and self.unknown_streak == 10:
            config.DEBUG_DIR.mkdir(parents=True, exist_ok=True)
            out_path = config.DEBUG_DIR / f"unknown_{int(time.time())}.png"
            cv2.imencode(".png", screen)[1].tofile(str(out_path))
            self.log(f"已保存未知画面截图供排查: {out_path}")

        return True

    def run(self) -> None:
        set_low_process_priority()
        self.log(f"已加载模板数量: {len(self.matcher.templates)} ({list(self.matcher.templates.keys())})")
        if not self.matcher.templates:
            self.log("[提示] templates 文件夹目前为空！请先运行 '3_截图制作模板工具.bat' 截取按钮模板。")
            return

        self.log(f"正在连接 WDA ({config.WDA_URL}) ...")
        if not self.wda.wait_until_ready():
            self.log("[错误] 无法连接到 WDA，请确认已启动隧道和 WDA 转发脚本。")
            return

        self.log(f"WDA 连接成功！逻辑分辨率: {self.wda.logical_size}，开始推剧情循环（按 Ctrl+C 随时停止）")
        try:
            while True:
                try:
                    should_continue = self.step()
                    if not should_continue:
                        break
                except Exception as exc:
                    self.log(f"[异常] 本轮执行出错: {exc}，3 秒后尝试自动恢复 WDA 连接...")
                    self.wda.session_id = None
                    time.sleep(3.0)
                    continue
                time.sleep(config.LOOP_INTERVAL)
        except KeyboardInterrupt:
            self.log("收到手动中断信号，脚本已安全退出。")


if __name__ == "__main__":
    FGOStoryBot().run()
