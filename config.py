"""
FGO iPad 全自动推剧情脚本配置文件
已针对 iPad Pro 11" (2388x1668) 上下约 9.7% 的蓝色边框做 16:9 游戏视口坐标校准。
"""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
TEMPLATE_DIR = BASE_DIR / "templates"
DEFENSIVE_SKILL_DIR = TEMPLATE_DIR / "defensive_skills"
DEBUG_DIR = BASE_DIR / "debug_shots"
PROGRESS_FILE = BASE_DIR / "progress.json"

# ================= 运行模式配置 =================
# "main" : 仅推主线剧情（默认）
# "free" : 仅清自由关卡（Free Quest 首通，自动找地图橙色未通角标与右侧 Free Quest 卡片）
# "both" : 主线优先，当前地图无主线“下一个”时自动清自由本首通
BOT_MODE = "main"

# ================= WDA 连接配置 =================
WDA_URL = "http://127.0.0.1:8100"
WDA_TIMEOUT = 10.0

# ================= 主循环与识别配置 =================
LOOP_INTERVAL = 0.8            # 每轮状态检测间隔（秒）
MATCH_THRESHOLD = 0.75         # 常规按钮 OpenCV 模板匹配阈值
MAP_ARROW_THRESHOLD = 0.65     # 地图“下一个”标记阈值（背景多变，适当放宽）
SKIP_THRESHOLD = 0.68          # 半透明“跳过”按钮阈值
SAVE_DEBUG_ON_UNKNOWN = False  # 未知画面时是否保存调试截图

# ================= 双层零消耗与安全防呆配置 =================
HARD_BLOCK_SQ_AND_CS = True    # 硬锁圣晶石/令咒/苹果：OCR 检测到战败复活、令咒/圣晶石消耗或 AP 恢复弹窗时立刻硬暂停
REQUIRE_ZERO_AP = False        # 0 AP 活动专用：开启后进本前强制 OCR 核对画面为 AP 0；非 0 AP 自动跳过
MAX_NON_ZERO_AP_SKIPS = 3      # 开启 REQUIRE_ZERO_AP 时，连续遇到非 0 AP 关卡达到该次数自动暂停防误耗
AUTO_EAT_APPLE = False         # AP 不足时是否自动吃苹果（默认关闭，更安全）
APPLE_TYPE = "silver"          # "golden" / "silver" / "bronze"
MAX_TURNS_PER_BATTLE = 25      # 单场战斗超过该回合数则暂停并提醒人工介入
STOP_ON_DEFEAT = True          # 检测到团灭/撤退界面时立即停止脚本
CLICK_JITTER_PX = 5            # 点击坐标随机微调像素范围

# ================= 第 2 部复杂地图寻路配置 =================
MAP_AUTO_EXPLORE = True        # 在特异点/异闻带地图视野内找不到目标时，自动 4 方向拖拽探索大地图
LB7_AUTO_SWITCH_LAYER = True   # 拖拽一整圈仍未找到目标时，尝试点击右侧快捷栏切换地图层级（如 LB7 黄金树海）

# ================= iPad 16:9 视口坐标换算 =================
# iPad Pro 11" (2388x1668) 中 FGO 有效画面位于 y = 9.7% ~ 90.3% 之间
VP_Y_TOP = 0.097
VP_Y_HEIGHT = 0.806


def vp(x: float, y_16_9: float) -> tuple[float, float]:
    """将标准 16:9 游戏内归一化坐标换算为 iPad 全屏归一化坐标。"""
    return (x, round(VP_Y_TOP + y_16_9 * VP_Y_HEIGHT, 4))


# ================= 助战选择策略配置 =================
SUPPORT_PREFER_PLAYER = True      # 优先选择玩家助战，跳过顶部的系统默认“客将从者 (NPC)”
SUPPORT_MIN_PLAYER_LEVEL = 100    # 玩家助战最低等级要求（>= 100 级）
SUPPORT_MIN_NP_LEVEL = 3          # 玩家助战最低宝具等级要求（3 表示“宝具等级大于 2”，即 3~5 宝）
SUPPORT_MAX_SCROLLS = 8           # 助战列表最多向下滑动翻页次数（滑到底或强制锁 NPC 时自动停止）

# ================= 战斗策略配置 =================
USE_SKILLS = True              # 是否开启智能自动放技能（改 False 可完全关闭）
SKILL_HP_TRIGGER = 0.70        # 任意存活从者血量低于该比例（默认 70%）时，解锁治疗/解弱/盾牌/回避/无敌等保命技能
MAX_SKILLS_PER_TURN = 9        # 单回合放技能数量上限（9 表示不限制，非重复技能全放；CD 好了或换后备上场会自动继续放）
SKILL_DUP_SIMILARITY = 0.90    # 技能图标余弦相似度 >= 该值视为重复技能（同回合只放第 1 个）
DEFENSIVE_SKILL_THRESHOLD = 0.78  # 匹配 templates/defensive_skills/ 保命类技能图标的阈值
MULTI_NP_MIN_ENEMY_HP = 20000  # 场上敌方最高血量低于该值（默认 20000）且有多名从者满宝具时，仅放 1 个宝具留给下波；>= 该值则全放
# 宝具优先排在第一位释放的从者名称关键词（例如诸葛孔明宝具降防，满宝具时永远排在首位先放）
PRIORITY_FIRST_NP_SERVANTS = ("孔明", "诸葛", "埃尔梅罗")

# 己方 3 名从者血条的归一化采样位置 (x1, x2, y)（已按 iPad Pro 11" 实测精准校准）
SERVANT_HP_BARS = [
    (0.1256, 0.2295, 0.820),  # 1号位从者血条
    (0.3740, 0.4779, 0.820),  # 2号位从者血条
    (0.6223, 0.7261, 0.820),  # 3号位从者血条
]

# 己方 3 名从者宝具充能条（NP）的归一化采样位置 (x1, x2, y)（实测 50% 充能读出 49.4%）
SERVANT_NP_BARS = [
    (0.1256, 0.2295, 0.856),  # 1号位从者 NP 条
    (0.3740, 0.4779, 0.856),  # 2号位从者 NP 条
    (0.6223, 0.7261, 0.856),  # 3号位从者 NP 条
]

# 己方 3 名从者的 9 个技能按钮中心点（已按 iPad Pro 11" 实测截图精准校准）
SKILL_POSITIONS = [
    # 1号位从者 技能1/2/3
    (0.056, 0.745), (0.124, 0.745), (0.192, 0.745),
    # 2号位从者 技能1/2/3
    (0.305, 0.745), (0.373, 0.745), (0.442, 0.745),
    # 3号位从者 技能1/2/3
    (0.553, 0.745), (0.622, 0.745), (0.690, 0.745),
]

# 释放单体指向性技能时的默认目标（1号位 x=0.26 / 2号位 x=0.50 / 3号位 x=0.74，y=0.52）
DEFAULT_SKILL_TARGET_POS = (0.50, 0.52)

# 宝具卡中心点（1/2/3 号位）
NP_CARD_POSITIONS = [
    vp(0.32, 0.28),
    vp(0.50, 0.28),
    vp(0.68, 0.28),
]

# 5 张普通指令卡的中心点
COMMAND_CARD_POSITIONS = [
    vp(0.11, 0.72),
    vp(0.30, 0.72),
    vp(0.50, 0.72),
    vp(0.70, 0.72),
    vp(0.89, 0.72),
]

# 选卡颜色优先级（数值越大越优先）：红卡 > 蓝卡 > 绿卡
CARD_COLOR_PRIORITY = {
    "buster": 3,   # 红卡
    "arts": 2,     # 蓝卡
    "quick": 1,    # 绿卡
    "unknown": 0,
}

# ================= 常用固定位置（已换算到 iPad 视口） =================
POS_ATTACK_BTN = vp(0.88, 0.83)       # 战斗右下角 Attack 按钮
POS_SKIP_BTN = vp(0.93, 0.08)         # 剧情右上角 跳过 按钮
POS_SKIP_CONFIRM = vp(0.66, 0.77)     # 跳过弹窗“是”
POS_DIALOGUE_CHOICE = vp(0.50, 0.52)  # 剧情强制二选一选项区
POS_SUPPORT_FIRST = vp(0.50, 0.35)    # 助战列表第一项
POS_START_QUEST = vp(0.91, 0.90)      # 编队右下角“开始任务”
POS_QUEST_FIRST = vp(0.73, 0.26)      # 点开城镇后右侧第一栏主线关卡
POS_EMPTY_SAFE = vp(0.50, 0.16)       # 结算/跳过对话的安全空白点击区

# 点击“下一个”标记下方多少比例的高度来命中城镇图标（同时兼容建筑与扁平圆盘）
MAP_TOWN_OFFSET_Y = 0.175
