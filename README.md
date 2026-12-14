# 双臂遥操作与行为克隆准备

本项目负责教师/学生机械臂联调、示教采集与行为克隆准备。已有教师只读双相机采集、带来源校验的数据转换及离线BC基线；已完成本机30轮正式训练与验证分析，**当前模型仍有首步误差、过拟合及超限预测，不可直接部署**。双臂带运动采集与实机推理仍需单独验收，诊断日志不能直接当训练集。

## 目录

| 目录 | 用途 |
| --- | --- |
| `apps/teacher_playground/` | 教师端只读串口桥接与3D可视化 |
| `apps/student_playground/` | 学生端读回、受限单轴控制与可视化 |
| `apps/data_preview/` | 本地只读示教数据回放页面，无前端构建依赖 |
| `scripts/calibration/` | ID与中位标定；可能写EEPROM，非日常采集入口 |
| `scripts/monitor/` | 舵机角度监视 |
| `scripts/collection/` | V1 episode采集与离线校验，默认纯模拟 |
| `scripts/preview/` | 只读数据预览服务，不连接任何硬件 |
| `scripts/training/` | 教师未来轨迹转换/核验、NumPy加载与离线双相机BC基线 |
| `scripts/simulation/` | URDF/MuJoCo离线方向检查及ACT预测回放 |
| `scripts/teleop/` | 高频六轴位置跟随，默认只读 |
| `configs/` | 真实本机配置、未标定模板、未来采集配置草案 |
| `tests/` | 仅离线单元测试与模拟配置 |
| `data/diagnostics/` | 已有硬件诊断日志、摄像头测试照片 |
| `data/demonstrations/` | 原始示教episode、模拟记录及未完成/丢弃记录 |
| `datasets/` | 转换、校验后的离线派生训练数据，原始记录不改写 |
| `runs/`、`checkpoints/` | 未来训练输出与策略权重 |
| `docs/` | 使用说明、硬件状态、BC准备清单、厂家资料 |
| `vendor/` | 随附SDK、厂家参考源码和USB驱动，保留原许可证 |
| `archive/` | 历史实体调参脚本、旧配置/脚本、整理前源码快照 |

旧的 `资料/`、根目录 `teacher_playground/`、`student_playground/` 已移除，**不提供旧路径兼容**。外部示例仓库 `/Users/lizhuolun/Desktop/Embodied-AI/代码` 未改动。

## 安装与离线检查

```bash
cd "/Users/lizhuolun/Desktop/机械臂"
# 当前已有 .venv；新机器才需要 python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python scripts/check_repo.py
.venv/bin/python scripts/run_tests.py
```

测试入口会禁止创建真实串口，不连接机械臂、不开摄像头。不要用“遍历执行全部Python文件”的方式测试。

前端每个应用保留自己的锁文件；使用npm时执行 `npm ci`。本机学生端node_modules沿用教师端的相对软链接，源码路径已同步修正；未删除或重新安装依赖，也未替换锁文件。

```bash
npm --prefix apps/teacher_playground run build
npm --prefix apps/student_playground run build
```

## 活动入口

实机20mm红色方块抓取正在准备，尚未运动或验收：见[实机抓取准备](docs/real_grasp_preparation.md)。2026-12-12只读检查已核实学生端与双相机；当前肩/肘P均100，六轴扭矩关闭，相机名称修正使用独立实机配置。相机内外参、实际模型/TCP/夹爪与保持能力仍需验证。

| 功能 | 入口 | 硬件影响 |
| --- | --- | --- |
| 教师页面 | `apps/teacher_playground/teacher_bridge.py` | 串口只读；页面5173，桥接8766 |
| 学生页面 | `apps/student_playground/student_bridge.py` | 默认只读，明确解锁后可单轴运动；页面5174，桥接8767 |
| 六轴跟随 | `scripts/teleop/six_axis_follow.py` | 默认只读；`--enable-motion` 后控制六轴 |
| 角度监视GUI | `scripts/monitor/servo_angles.py` | 串口读取 |
| ID标定GUI | `scripts/calibration/calibrate_ids.py` | 写入ID |
| 中位/P参数GUI | `scripts/calibration/calibrate_mid.py` | 修改标定或P参数，可能写EEPROM |
| 学生范围标定GUI | `scripts/calibration/calibrate_student_range.py` / `启动学生范围标定.command` | 只读学生位置；报告与应用分离，不写舵机参数 |

六轴脚本和学生桥接默认读取 `configs/robot.local.json`。教师桥接的端口仍由 `--port` 指定/其原默认值提供；未为了整理而改变原控制行为。

先运行 `--help` 查看参数。实际接硬件前阅读 [硬件状态与风险](docs/hardware_status.md) 和 [遥操作说明](docs/teleoperation.md)。未完成保持能力验证前，不把已有安全范围或 `verified=true` 当成多轴防碰撞认证。

手动测量学生六轴最小/最大读数：双击`启动学生范围标定.command`，支撑好臂身、关闭扭矩并退出串口占用程序后再开始。工具不自动运动；保存报告不改变当前配置，明确审阅确认后才应用新`student_range`并将`verified`置false。见 [范围标定说明](docs/student_range_calibration.md)。

ID5现单独作为整圈模角轴处理，正常跨零不再误报，另记录展开角与绕线预算；界面可载入/离线重处理已有报告。只读报警不等于物理制动，旧运动执行器尚未验证整圈跨零，因此拒绝对该模式使能。

## 桌面可视化采集

双击根目录 `启动采集界面.command`，默认模拟模式。界面提供双相机预览、六轴读数、开始/停止、成功/失败保存和重录；保持教师端只读。见 [界面说明](docs/collection_gui.md)。

## 采集器

教师端只读＋手外/手上双相机已实现并完成短时实机只读诊断：见 [双相机教师采集说明](docs/teacher_dual_collection.md)。默认模拟，真实模式不打开学生端或发送动作。

原V1双臂遥操作采集的使用方法、数据格式和安全限制见 [采集器说明](docs/data_collection_v1.md)。默认simulate，不打开硬件。真实模式须显式指定相机，运动另需 `--enable-motion`；可选依赖在 `requirements-collection.txt`。

## 采集数据预览

双击根目录 `启动数据预览.command`，然后打开 <http://127.0.0.1:8780/>。页面可筛选记录、同步回放已保存的双相机图像、逐帧检查六轴轨迹及执行离线格式校验。它只读本地文件，不连接串口或摄像头，不修改记录。详见 [数据预览说明](docs/data_preview.md)。

## 后续行为克隆

时间配对已增加V3：每条实际源观测就绪时刻只建立一个锚点，保留+50～800ms未来目标，取消20Hz观测网格引入的重复源记录配对。原始记录、V1/V2及原30轮训练结果不覆盖；新时间元数据不等于已接入模型特征或已实现相机曝光同步，见 [V3时间配对说明](docs/teacher_bc_v3_timing.md)。

已完成V3到LeRobot原生格式的全量适配与本机ACT小批量测试：独立`.venv-act`，MPS、batch2、40步更新及推理重载检查通过，未进行完整ACT训练或实机控制。由于观测时间不规则，必须用显式未来块适配器，不能直接套默认相邻行动作采样，见[ACT适配与本机测试](docs/act_local_smoke.md)。

后续已启动30轮全量ACT训练：12,919训练窗口、1,609完整验证窗口，batch8/MPS，每轮以验证归一化L1选优，留测不参与。运行目录`runs/act_v1_full_30ep_20261211/`，真实状态以`progress.json`/`result.json`为准，不能把已启动当作已完成。见[全量ACT训练说明](docs/act_training_v1.md)。

**2026-12-12核验：该运行实际未完成30轮。** 仅25轮完整保存，最后记录在第26轮且进程已不在。第25轮是当前最佳，重载后完整验证MAE约4.02°，但首步仍差于保持基线，暂不适合直接实机部署。见[当前最佳模型复核报告](runs/act_v1_full_30ep_20261211/validation_review_20261212/report.md)；旧进度文件的training状态不能单独证明进程存活。

已增加[MuJoCo方向测试与预测动画](docs/act_simulation_direction.md)：按当前URDF做六轴方向探针，回放第25轮预测与教师参考，不连接硬件。该方向回放使用名义姿态映射，自身不构成自主闭环抓取测试。

后续已增加[历史状态、残差ACT与物理闭环抓取流程](docs/act_history_closed_loop.md)：独立训练与仿真域适配，使用自由物块、双指接触和每步新相机反馈验收。仿真策略保持不可直接部署，实测结果以对应运行目录中的完整评估为准。

2026-12-12实测：历史/残差ACT三轮微调将同一验证集首步反向率从22.26%降到4.42%。独立仿真适配后的策略在10个新种子中4次闭环抓起并低速保持，6次失败，仍不稳定；见[完整闭环验收、视频及局限](runs/act_history_sim_dagger_v1_20261212/closed_loop_review/report.md)。

后续多位置优化采用独立的[几何视觉＋分层ACT＋IK方案](docs/visual_goal_act_v2.md)，保留端到端关节ACT对照。原6次失败全部通过回归；在x132～180mm、y±25mm桌面区域，冻结策略最终49个网格点和30个随机新位置均成功。见[多位置验收与四角视频](runs/act_multisite_v2_20261212/review/report.md)。该结果依赖已知红色方块、合成标定与动作基元，不是通用物体或实机验收。

历史小模型训练默认仍使用`datasets/teacher_bc_v2/`，已应用第二轮学生范围并保留ID5绕线声明，冻结沿用80/10/10划分，不因时间修正而静默改变旧实验设置。双击`启动克隆训练检查.command`可运行默认8样本/200步离线检查；显式`--mode train`才执行全量训练，不连接机械臂。环境、数据来源、正式入口与限制见 [第一版训练说明](docs/bc_training_v1.md)。

离线转换入口：`scripts/training/prepare_teacher_dataset.py`，当前默认V3，须显式提供父划分与标定证据，完整命令见[V3说明](docs/teacher_bc_v3_timing.md)。它为成功教师演示生成因果观测与16步未来轨迹标签；越界窗口明确排除，不修改原始数据或自动扩大限位。当前不是已发送学生动作格式，离线训练完成也不等于实机验收；历史V1规则见 [首版训练数据说明](docs/teacher_bc_v1.md)。

按 [行为克隆准备清单](docs/behavior_cloning_readiness.md) 完成：可靠遥操作 → 相机视野与时间对齐 → episode录制/回放检查 → 数据集校验 → 离线训练 → 独立安全推理层。

## 版本与来源

本目录整理前没有 `.git`；此次不初始化Git、不提交、不推送。已补 `.gitignore`，忽略虚拟环境、依赖、构建、机器配置、原始数据和权重。该目录不会自动继承相邻示例仓库的版本管理。

迁移映射见 [整理清单](docs/reorganization_manifest_2026-11-27.json)。原项目源码快照为 `archive/snapshots/project_sources_before_reorganization_2026-11-27.zip`；实际日志与原始厂商资料完整保留。
