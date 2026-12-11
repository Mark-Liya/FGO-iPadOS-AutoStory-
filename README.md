# FGO iPad Auto-Story Bot (Windows + iPadOS 17/18 + WDA)

一个面向 **Windows + 免越狱 iPad（支持 iPadOS 17 / 18+）** 的《Fate/Grand Order》全自动推剧情与轻量战斗辅助脚本。

无需 Mac、无需越狱、无需额外硬件（采集卡/蓝牙外设），通过 `pymobiledevice3` 远程隧道 + `go-ios` 启动 `WebDriverAgent` + 纯 CPU `OpenCV` 图像识别，实现后台全自动过剧情、选关、战斗与结算。

> **免责声明**：本项目仅供学习 iOS 自动化测试（WebDriverAgent / OpenCV 状态机）与个人研究使用。游戏官方条款通常禁止使用第三方自动化脚本，请自行评估账号风险并合理使用。

---

## 核心特性

* **原生支持 Windows + iPadOS 17 / 18+**：结合 `pymobiledevice3 remote tunneld` 与 `go-ios runwda`，绕过旧版工具在 iOS 17/18 上的 `XCUITest` 协议兼容问题，自动识别已签名的 WDA Bundle ID。
* **完整推剧情状态机闭环**：
  * 三通道抗背景干扰地图主线识别（`RGB → 金橙色笔画多尺度 → RapidOCR 识字` 定位 `下一个`），自动区分**主界面章节列表（`◀ 通知`）**与**特异点内部地图**，并优先识别右侧弹出的 `Main Quest` 蓝色主线卡片一击进本
  * 抗背景干扰剧情跳过（纯白笔画匹配半透明 `跳过 ▶` → 确认 `是` / 强制对话选项推进）
  * 自动选助战 → 开始任务 → 自动战斗 → 结算与战利品 `下一步` → 好友申请自动点 `结束`（误触从者详情页自动点 `◀关闭`）
* **血量感知式智能放技能**：
  * 实时读取 3 名从者的血条百分比（支持蓝/黄/红血条，误差 < 1%）；
  * 满血/高血量直接跳过技能平 A 速推；一旦任意存活从者血量跌破阈值（默认 `70%`），自动检测高亮可用技能（跳过未解锁与冷却中技能）并释放，自动处理“技能使用 → 决定”二次确认弹窗与单体目标选择。
* **智能连携选卡引擎（含 OCR 宝具充能联动）**：
  * 在无遮挡主战斗界面上使用纯 CPU 单线程 `RapidOCR` 精准读取 3 名从者的真实 NP 百分比（≥ 100% 触发，并兼容 100% 金白闪烁满条兜底），彻底避免 98%/99% 误判或背景误触发，并将就绪宝具颜色计入连携；
  * 综合评分优先选择 **同色连携**（`三红 Buster > 三蓝 Arts > 三绿 Quick`）与 **三色不同连携**（`Mighty Chain`，自动按 `绿 → 蓝 → 红` 排序最大化伤害），并对比从者立绘优先凑出 **同从者 Brave Chain（额外第 4 段 EX 攻击）**；
  * 内置选卡界面 `◀返回` 自动脱困与缺卡自动补点，防止动画吞点击导致卡死。
* **极低资源占用，不干扰主力工作**：纯 CPU 单线程 OpenCV（`cv2.setNumThreads(1)`），零 GPU/显存占用，Windows 下自动降级进程优先级为 `BELOW_NORMAL`，且不占用电脑鼠标。
* **模板热加载与可视化截模板工具**：内置交互式框选工具 `capture_template.py`，新增模板 5 秒自动热生效。

---

## 环境要求

* **电脑**：Windows 10 / 11，Python 3.10+（推荐独立 `.venv` 虚拟环境）
* **iPad**：任意免越狱 iPad（已实测 **iPad Pro 11" / iPadOS 18.7.8**；其他分辨率 iPad 只需在 `config.py` 微调视口比例即可）
* **前置工具**：
  * Apple USB 驱动（安装官网版 iTunes 或爱思助手驱动）
  * [Sideloadly](https://sideloadly.io/)（免费，用于个人 Apple ID 给 WDA 签名，7 天有效）
  * [go-ios](https://github.com/danielpaulus/go-ios/releases)（下载 `go-ios-win.zip`，将 `ios.exe` 解压至项目根目录的 `go-ios/` 文件夹）
  * [Appium WebDriverAgent](https://github.com/appium/WebDriverAgent/releases)（下载真机版 `WebDriverAgentRunner-Runner.zip`，将里面的 `WebDriverAgentRunner-Runner.app` 放进 `Payload/` 文件夹并压缩重命名为 `WebDriverAgent.ipa`）

---

## 快速上手

### 1. 安装 Python 依赖

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. 安装 WDA 到 iPad（仅首次，之后每 7 天续签一次）

1. USB 连接 iPad 并在 iPad 上点“信任此电脑”。
2. 打开 **Sideloadly**，拖入打包好的 `WebDriverAgent.ipa`，使用任意免费 Apple ID 点击 **Start** 安装。
3. 在 iPad 上打开：**设置 → 通用 → VPN与设备管理** → 信任你的证书。
4. 在 iPad 上打开：**设置 → 隐私与安全性 → 开发者模式** → 开启并按提示重启 iPad。

### 3. 启动隧道与 WDA

1. **右键**运行 `1_start_tunnel_ADMIN.bat` → **以管理员身份运行**（看到 `Uvicorn running on http://127.0.0.1:49151` 保持窗口开启）。
2. **双击**运行 `2_start_wda.bat`（自动挂载开发者镜像、转发 `8100` 端口、自动检测 Bundle ID 并启动 WDA；看到 iPad 出现 `Automation Running` 水印即成功）。
3. 可选：运行 `.\.venv\Scripts\python.exe tools\check_wda.py` 验证截屏连通性。

### 4. 截取或复用按钮模板

`templates/` 目录已附带一份适配 **B 服 iPad Pro 11"（2388×1668）** 的通用 UI 按钮模板。如果你的设备分辨率或服务器（如日服/美服）不同，在 iPad 打开 FGO 后双击 `3_capture_templates.bat`，按提示鼠标框选即可覆盖生成自己的模板。

### 5. 开始自动推剧情

双击 `4_run_bot.bat` 即可开始运行，按 `Ctrl + C` 随时安全停止。

---

本项目由 [Mark-Liya](https://github.com/Mark-Liya) 与 **Antigravity (Google DeepMind AI Assistant)** 协作开发完成。

## 自定义配置（`config.py`）

| 参数 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `USE_SKILLS` | `True` | 是否开启血量触发式自动放技能 |
| `SKILL_HP_TRIGGER` | `0.70` | 任意存活从者血量低于 70% 时触发放技能 |
| `MAX_SKILLS_PER_TURN` | `2` | 触发时单回合最多释放几个可用技能 |
| `AUTO_EAT_APPLE` | `False` | AP 不足时是否自动吃苹果 |
| `MAX_TURNS_PER_BATTLE` | `25` | 单场超过该回合数暂停并提醒人工介入 |
| `STOP_ON_DEFEAT` | `True` | 检测到团灭弹窗时自动停止脚本 |

---

## 目录结构

```text
.
├── 1_start_tunnel_ADMIN.bat   # 启动 iPadOS 17/18 远程隧道（需管理员权限）
├── 2_start_wda.bat            # 挂载镜像 + 转发 8100 端口 + 自动启动 WDA
├── 3_capture_templates.bat    # 交互式鼠标框选截模板工具
├── 4_run_bot.bat              # 启动推剧情主脚本
├── config.py                  # 视口坐标、血量阈值与战斗策略配置
├── wda_client.py              # WDA HTTP 客户端（自动处理 Retina 缩放与重连）
├── vision.py                  # 单线程 OpenCV 模板匹配、卡色与血条读取
├── fgo_story_bot.py           # 主状态机（含低优先级启动与模板热重载）
├── templates/                 # 游戏按钮小图模板（不含任何个人账号信息）
├── tools/
│   ├── launch_wda.py          # 自动读取 tunneld 与 Bundle ID 并调用 go-ios
│   ├── check_wda.py           # WDA 连通性与分辨率诊断脚本
│   └── capture_template.py    # 交互式截模板工具源码
├── requirements.txt
├── .gitignore
└── LICENSE
```

---

## 致谢 (Acknowledgements)

本项目由 [Mark-Liya](https://github.com/Mark-Liya) 与 **Antigravity (Google DeepMind AI Assistant)** 协作开发完成。

