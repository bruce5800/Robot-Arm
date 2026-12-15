# 双臂主从遥操作与多物体 ACT 实机抓放系统

本项目基于 6 轴 Feetech 总线舵机主从双臂（白臂为教师端、黑臂为学生端）与双 USB 相机（手外全局视角 + 黑臂腕部视角），从零实现了端到端 **LeRobot ACT** 模仿学习系统的三阶段演进：

1. **ACT v3（单红块经典版）**：双相机 RGB + 亚像素目标坐标 + 因果关节运动历史，实机连续随机位置抓放 **6/6（100%）** 闭环验收；
2. **ACT v4.5（颜色无关多物体“指哪抓哪”）**：融合 50 条单红块 + 60 条 6 类杂乱多物体示教（红方块、红圆柱、黄方块、棕方块、浅蓝大方块、浅蓝长方体），引入全色相随机增强 + 双视角亮绿视觉提示框（Visual Prompt），支持点击画面、快捷按钮与中英文指令指定任意目标抓放；
3. **ACT v5.2（免标定粗-精协同 + 可移动托盘主动搜索）**：纯腕部相对增量动作（$\Delta q$）+ 逼近阶段防关节偷懒（State Noise/Dropout），结合**手外粗定左右 + 腕部前后径向扫视 + IBVS 视觉伺服居中 + 抬起爪内验抓防空放 + 可移动托盘搜盘放盘**，手外相机无需精确标定（甚至拔掉手外相机）即可完成大范围抓放。

---

## 实机演示与界面预览

### 实机闭环抓放演示（手腕主视角 + 手外粗引导视角）

![实机自动抓放动图](docs/media/grasp_demo.gif)

### 统一双模式实机控制台（顶部按钮一键热切换 v5.2 ⇄ v4.5，内置一键录 GIF 与截屏）

| v5.2 免标定主动搜索 + 可移动托盘模式 | v4.5 固定双视角直抓模式 |
| :---: | :---: |
| ![v5.2 免标定主动搜索](docs/media/gui_unified_v5.png) | ![v4.5 固定双视角直抓](docs/media/gui_unified_v4.png) |

---

## 一键桌面入口

| 入口文件 | 用途 |
| --- | --- |
| `启动指哪抓哪推理.command` | **推荐主入口**：启动统一双模式实机控制台（`run_act_unified_gui.py`），顶部一键热切换 **v5.2 免标定主动搜索（含可移动托盘与空夹重抓）** 与 **v4.5 固定双视角直抓**，支持一键录 GIF 与截屏 |
| `启动多物体点选采集.command` | 启动杂乱多物体主从遥操作采集（40Hz 跟随 / 20Hz 同步双相机录制，支持点选标注目标物体） |
| `启动主从遥操作采集.command` | 启动单红块主从遥操作与同步示教采集（空格录停、回车保存、D 键丢弃） |
| `启动ACT实机推理.command` | 启动单红块经典版 ACT v3 实机闭环控制台（6/6 验收稳定版） |
| `启动学生范围标定.command` | 只读手动测量学生臂六轴安全行程（不驱动电机） |

---

## 目录结构

| 目录 | 说明 |
| --- | --- |
| `scripts/collection/` | 主从遥操作引擎 `teleop_session.py`、采集界面 `teleop_gui.py`、macOS 原生唯一 ID 相机流 `native_camera_pair.py` / `list_cameras.swift` / `capture_single_camera.swift` |
| `scripts/training/` | 多物体追踪与托盘/验抓视觉模块 `multi_object_tracker.py`、数据集构建 `prepare_multi_object_v4.py`、双视角训练 `train_teleop_act_v4.py`、纯腕部相对动作训练 `train_teleop_act_v5_wrist.py`、v3 经典训练 `train_teleop_act_v3.py` |
| `scripts/inference/` | **统一双模式实机控制台 `run_act_unified_gui.py`**（v5.2 ⇄ v4.5 热切换 + GIF 录制）、经典单红块控制台 `run_act_real_gui.py` |
| `scripts/teleop/` | 双臂只读联检 `dual_readonly_check.py`、基础六轴跟随 `six_axis_follow.py` |
| `scripts/calibration/` | 舵机 ID、中位/P参数与安全行程基础标定工具 |
| `scripts/monitor/` | 舵机角度监视与学生端只读诊断 |
| `configs/` | 本机遥操作与双相机配置（`robot.teleop.local.json`、`cameras.teleop.local.json`） |
| `docs/media/` | README 演示动图 `grasp_demo.gif` 与控制台截图 |
| `apps/` | 教师端与学生端 3D 调试页面（`teacher_playground/`、`student_playground/`） |
| `vendor/` | Feetech 串口舵机 Python SDK（`scservo_sdk`） |
| `data/` / `datasets/` / `runs/` | 原始遥操作示教、预处理数据集与训练权重（不入 Git） |

---

## 完整复现流程

### 1. 硬件联检（只读）
```bash
.venv/bin/python scripts/teleop/dual_readonly_check.py --output /tmp/dual_check
```

### 2. 主从遥操作采集示教（20Hz）
```bash
# 多物体杂乱桌面点选采集（60 条）
.venv/bin/python scripts/collection/teleop_gui.py --multi-object --target-episodes 60
```

### 3. 训练模型（Apple Silicon MPS）
```bash
# 构建 110 条无提示框原始多物体数据集
.venv-act/bin/python scripts/training/prepare_multi_object_v4.py --raw-only

# 训练 v4.5 颜色无关双视角 ACT
.venv-act/bin/python scripts/training/train_teleop_act_v4.py --epochs 10

# 训练 v5.2 纯腕部相对增量 ACT（零手外依赖 + 逼近阶段防偷懒）
.venv-act/bin/python scripts/training/train_teleop_act_v5_wrist.py \
  --output-dir runs/teleop_act_v5_wrist_delta \
  --action-mode delta \
  --approach-state-noise 0.30 \
  --approach-state-dropout 0.25 \
  --epochs 15
```

### 4. 实机闭环推理（支持热切换与一键录 GIF）
双击 `启动指哪抓哪推理.command`，或终端运行：
```bash
.venv-act/bin/python scripts/inference/run_act_unified_gui.py --mode v5_active_search
```

### 5. 离线单元测试
```bash
.venv/bin/python scripts/run_tests.py
```
