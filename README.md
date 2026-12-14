# 双臂主从遥操作与 ACT 实机抓取

本项目基于 6 轴 Feetech 总线舵机主从双臂（白臂为教师端、黑臂为学生端）与双 USB 相机（手外全局视角 + 黑臂腕部视角），实现端到端 **LeRobot ACT（融合双相机 RGB + 亚像素目标坐标 + 因果关节运动历史）** 实机闭环自动抓取与放置。

当前最优实机模型（`runs/teleop_act_50ep_v3_hybrid/checkpoints/latest`）已在真实桌面完成 **6/6（100%）** 连续随机位置红块抓取并放入固定圆盘的闭环验收。

---

## 一键桌面入口

| 入口文件 | 用途 |
| --- | --- |
| `启动主从遥操作采集.command` | 启动主从遥操作（40Hz）与双相机同步示教采集（20Hz），支持空格键一键录停、回车保存、D 键丢弃 |
| `启动ACT实机推理.command` | 启动 ACT v3 实机闭环自动抓放控制台（20Hz，含平滑回 Home、亚像素红块准星与多重限位/过温保护） |
| `启动学生范围标定.command` | 只读手动测量学生臂六轴安全行程（不驱动电机） |

---

## 目录结构

| 目录 | 说明 |
| --- | --- |
| `scripts/collection/` | 主从遥操作会话引擎 `teleop_session.py`、采集界面 `teleop_gui.py`、macOS 原生唯一 ID 双相机流 `native_camera_pair.py` / `*.swift` |
| `scripts/training/` | 数据转换 `prepare_teleop_act_dataset.py`、去停顿 `build_v2_pausefree_dataset.py`、亚像素与速度特征 `visual_env_features.py`、ACT 训练 `train_teleop_act_v3.py` |
| `scripts/inference/` | 实机闭环推理控制台 `run_act_real_gui.py` |
| `scripts/teleop/` | 双臂只读联检 `dual_readonly_check.py`、基础六轴跟随 `six_axis_follow.py` |
| `scripts/calibration/` | 舵机 ID、中位/P参数与安全行程基础标定工具 |
| `scripts/monitor/` | 舵机角度监视与学生端只读诊断 |
| `configs/` | 本机遥操作与双相机配置（`robot.teleop.local.json`、`cameras.teleop.local.json` 等） |
| `apps/` | 教师端与学生端 3D 调试页面（`teacher_playground/`、`student_playground/`） |
| `vendor/` | Feetech 串口舵机 Python SDK（`scservo_sdk`） |
| `data/teleop_demonstrations/` | 50 条实机主从遥操作原始示教数据（不入 Git） |
| `datasets/teleop_act_v2/` | 去停顿与 320×240 预处理后的 ACT 训练集/验证集（不入 Git） |
| `runs/teleop_act_50ep_v3_hybrid/` | v3 混合精度 ACT 训练日志与最优实机权重（不入 Git） |

---

## 完整复现流程

### 1. 硬件联检（只读）
```bash
.venv/bin/python scripts/teleop/dual_readonly_check.py --output /tmp/dual_check
```

### 2. 主从遥操作采集示教（20Hz）
双击 `启动主从遥操作采集.command`，或终端运行：
```bash
.venv/bin/python scripts/collection/teleop_gui.py --target-episodes 50
```

### 3. 数据预处理与 ACT v3 训练（Apple Silicon MPS）
```bash
.venv-act/bin/python scripts/training/prepare_teleop_act_dataset.py
.venv-act/bin/python scripts/training/build_v2_pausefree_dataset.py
.venv-act/bin/python scripts/training/train_teleop_act_v3.py --epochs 14 --batch-size 32 --stride 2
```

### 4. 实机闭环推理
双击 `启动ACT实机推理.command`，或终端运行：
```bash
.venv-act/bin/python scripts/inference/run_act_real_gui.py
```

### 5. 离线单元测试
```bash
.venv/bin/python scripts/run_tests.py
```
