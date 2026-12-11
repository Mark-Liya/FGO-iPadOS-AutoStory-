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
    choose_best_card_plan,
    classify_command_card_color,
    cluster_cards_by_servant,
    detect_ready_np_cards,
    is_skill_ready,
    read_servant_hp_ratios,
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
        self.turn_counter = 0
        self.unknown_streak = 0
        self.in_battle = False
        self._last_tpl_check = time.time()
        self._last_tpl_count = len(self.matcher.templates)

    def _maybe_reload_templates(self) -> None:
        now = time.time()
        if now - self._last_tpl_check < 5.0:
            return
        self._last_tpl_check = now
        pngs = list(config.TEMPLATE_DIR.glob("*.png"))
        if len(pngs) != self._last_tpl_count:
            self.matcher.reload()
            self._last_tpl_count = len(self.matcher.templates)
            self.log(f"[热更新] 检测到新模板，已重新加载 ({self._last_tpl_count} 个): {list(self.matcher.templates.keys())}")

    def log(self, msg: str) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        print(f"[{ts}] {msg}")

    def _tap_match(self, match, wait_sec: float = 0.8) -> None:
        self.log(f"命中模板 [{match.name}] (score={match.score:.2f}) -> 点击 {match.center_px}")
        self.wda.tap_px(*match.center_px)
        time.sleep(wait_sec)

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

    def _cast_ready_skills(self, screen):
        """智能释放当前高亮可用（未锁、未冷却）的从者技能，受 MAX_SKILLS_PER_TURN 限制避免耗时过长。"""
        cur_screen = screen
        cast_count = 0
        for idx, (rx, ry) in enumerate(config.SKILL_POSITIONS, start=1):
            if cast_count >= config.MAX_SKILLS_PER_TURN:
                break
            if not is_skill_ready(cur_screen, (rx, ry)):
                continue

            self.log(f"检测到技能 #{idx} 可用 -> 释放 ({cast_count + 1}/{config.MAX_SKILLS_PER_TURN})")
            self.wda.tap_norm(rx, ry)
            time.sleep(0.5)

            sub = self.wda.screenshot()
            # 1) 优先检查技能二次确认弹窗（“决定”按钮！必须先于 close_btn 检测，因为技能弹窗右上角也有 ×）
            m_yes = self.matcher.find_any(sub, ["skill_confirm", "skip_confirm"], config.MATCH_THRESHOLD)
            if m_yes:
                self.log(f"  检测到技能确认弹窗 [{m_yes.name}] -> 点击确认释放")
                self.wda.tap_px(*m_yes.center_px)
                time.sleep(0.5)
                sub = self.wda.screenshot()
            else:
                # 2) 没有“决定”按钮但出现了 ×，说明误触了角色详情弹窗 -> 关闭并中止本回合放技能
                m_close = self.matcher.find(sub, "close_btn", config.MATCH_THRESHOLD)
                if m_close:
                    self.log("  检测到角色详情弹窗 -> 自动关闭")
                    self.wda.tap_px(*m_close.center_px)
                    time.sleep(0.5)
                    break

            # 3) 如果 Attack 按钮消失，可能是单体技能正在等“选择对象”，也可能是正在播技能动画
            if not self.matcher.find(sub, "attack", config.MATCH_THRESHOLD, roi_norm=(0.65, 0.55, 1.0, 1.0)):
                # 等 0.7 秒再看一次，若仍无 Attack 且仍无变化，尝试点默认目标（2号位）
                time.sleep(0.7)
                sub2 = self.wda.screenshot()
                if not self.matcher.find(sub2, "attack", config.MATCH_THRESHOLD, roi_norm=(0.65, 0.55, 1.0, 1.0)):
                    self.wda.tap_norm(*config.DEFAULT_SKILL_TARGET_POS)
                    time.sleep(0.4)

            cast_count += 1
            # 4) 等待本技能动画播完（Attack 重新出现）再判断下一个技能
            ok, next_screen = self._wait_attack_ready(timeout_sec=4.5)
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

        # 1. 根据己方存活从者血量动态决定是否放技能（高血量直接跳过技能平A速推，任一存活从者低于阈值才放技能）
        if config.USE_SKILLS:
            hp_ratios = read_servant_hp_ratios(screen, config.SERVANT_HP_BARS)
            hp_str = " / ".join(f"{r * 100:.0f}%" for r in hp_ratios)
            need_skill = any(0.03 < r < config.SKILL_HP_TRIGGER for r in hp_ratios)
            if need_skill:
                self.log(f"己方血量 [{hp_str}] -> 有从者低于 {config.SKILL_HP_TRIGGER*100:.0f}%，触发放技能")
                screen = self._cast_ready_skills(screen)
            else:
                self.log(f"己方血量健康 [{hp_str}] -> 跳过技能，直接攻击")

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
        ready_np_colors = [c for _, c, _ in ready_nps]
        if ready_nps:
            self.log("【优先释放宝具】检测到已就绪宝具: " + ", ".join(f"NP#{i+1}({c})" for i, c, _ in ready_nps))
            for _, _, np_pos in ready_nps[:3]:
                self.wda.tap_norm(*np_pos)
                time.sleep(0.45)

        bottom_colors = [classify_command_card_color(card_screen, pos) for pos in config.COMMAND_CARD_POSITIONS]
        bottom_groups = cluster_cards_by_servant(card_screen, config.COMMAND_CARD_POSITIONS)
        chosen_indices, plan_tag = choose_best_card_plan(bottom_colors, bottom_groups, ready_np_colors)

        self.log(
            f"底部卡色: {bottom_colors} | 策略 [{plan_tag}] -> 出牌: "
            + ", ".join(f"#{i+1}({bottom_colors[i]})" for i in chosen_indices)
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

        # 2. 剧情跳过确认弹窗（“跳过这段剧情吗 -> 是”）
        m_skip_yes = self.matcher.find(screen, "skip_confirm", th)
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

        # 5. 编队确认界面（“开始任务”按钮）
        m_start = self.matcher.find(screen, "start_quest", th, roi_norm=(0.65, 0.60, 1.0, 1.0))
        if m_start:
            self.unknown_streak = 0
            self.turn_counter = 0
            self.in_battle = False
            self._tap_match(m_start, 2.0)
            return True

        # 6. 助战选择界面
        m_sup = self.matcher.find(screen, "support_header", th, roi_norm=(0.0, 0.05, 1.0, 0.32))
        if m_sup:
            self.unknown_streak = 0
            self.in_battle = False
            # 如果有强制 NPC 助战标识优先点 NPC，否则直接选列表首位
            m_npc = self.matcher.find(screen, "support_npc", th)
            if m_npc:
                self._tap_match(m_npc, 1.2)
            else:
                self.log("检测到助战界面 -> 选择第一位助战")
                self.wda.tap_norm(*config.POS_SUPPORT_FIRST)
                time.sleep(1.2)
            return True

        # 7. 结算 / 羁绊 / 战利品 / 好友申请结束 / 误触从者详情返回 / 关闭弹窗按钮
        m_next = self.matcher.find_any(
            screen,
            ["skill_confirm", "battle_next", "friend_end", "profile_close", "battle_result", "confirm_yes", "close_btn"],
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
