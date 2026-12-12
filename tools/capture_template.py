"""
交互式模板制作工具：
从正在运行 FGO 的 iPad 实时截屏，用鼠标框选按钮区域，直接保存为 templates/<名称>.png。
操作方式：
  - 输入要截取的模板名（例如 attack / skip / skip_confirm / map_arrow / support_header / start_quest / battle_next / defeat）
  - 在弹出的窗口中用鼠标左键拖拽框选按钮，按回车或空格确认保存，按 C 取消
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config
from wda_client import WDAClient

RECOMMENDED_TEMPLATES = [
    ("skip", "剧情右上角 SKIP 按钮"),
    ("skip_confirm", "SKIP 弹窗中的“是”按钮"),
    ("attack", "战斗界面右下角 Attack 按钮"),
    ("support_header", "助战选择界面顶部标题（如“助战选择”）"),
    ("start_quest", "编队界面右下角“开始任务”按钮"),
    ("battle_next", "结算界面右下角“下一步”按钮"),
    ("map_arrow", "地图上主线关卡的 ARROW / NEXT 标记"),
    ("map_main", "地图上 MAIN 标记（可选）"),
    ("defeat", "团灭/撤退弹窗标题（可选，用于安全暂停）"),
    ("ap_empty", "AP 不足弹窗标题（可选）"),
]


def main() -> None:
    config.TEMPLATE_DIR.mkdir(parents=True, exist_ok=True)
    client = WDAClient(base_url=config.WDA_URL)
    print(f"正在连接 WDA ({config.WDA_URL}) ...")
    client.ensure_session()
    print("连接成功！建议依次截取以下模板：")
    for k, desc in RECOMMENDED_TEMPLATES:
        exists = "已存在" if (config.TEMPLATE_DIR / f"{k}.png").exists() else "未截取"
        print(f"  - {k:<15} [{exists}] : {desc}")

    while True:
        print("\n把 iPad 切到对应游戏画面后，输入模板名称（加前缀 def/ 可存为残血保命技能图标，如 def/heal、def/shield；输入 q 退出）：")
        name = input("> ").strip().lstrip("- ").strip()
        if not name or name.lower() == "q":
            break

        img = client.screenshot()
        h, w = img.shape[:2]
        # 缩小显示以适配电脑屏幕，同时保留原图坐标映射
        max_display_w = 1280
        scale = min(1.0, max_display_w / float(w))
        disp = cv2.resize(img, (int(w * scale), int(h * scale))) if scale < 1.0 else img.copy()

        win_title = f"Drag to select [{name}] - Enter/Space confirm, C cancel"
        roi = cv2.selectROI(win_title, disp, showCrosshair=True, fromCenter=False)
        cv2.destroyWindow(win_title)

        x, y, rw, rh = roi
        if rw == 0 or rh == 0:
            print("已取消保存。")
            continue

        ox, oy = int(x / scale), int(y / scale)
        ow, oh = int(rw / scale), int(rh / scale)
        crop = img[oy : oy + oh, ox : ox + ow]
        if name.startswith("def/"):
            config.DEFENSIVE_SKILL_DIR.mkdir(parents=True, exist_ok=True)
            out_path = config.DEFENSIVE_SKILL_DIR / f"{name[4:]}.png"
        else:
            out_path = config.TEMPLATE_DIR / f"{name}.png"
        cv2.imencode(".png", crop)[1].tofile(str(out_path))
        print(f"已保存模板: {out_path} ({ow}x{oh} px)")


if __name__ == "__main__":
    main()
