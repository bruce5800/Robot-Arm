# V1 示教采集器

需要“教师端只读＋双相机”请使用 `record_teacher.py`，见 `docs/teacher_dual_collection.md`。下文的record_episode.py仍保持单相机双臂控制模式，不要混用启动参数。

入口：`scripts/collection/record_episode.py`；离线校验：`scripts/collection/validate_episode.py`。

本版已实现episode录制、保存/丢弃/重录、真实图像文件和JSONL时序记录；**仅通过离线与模拟总线测试，尚未进行实机采集验收**。没有训练/策略推理，也不修改舵机P、标定或安全范围。当前肩肘承重问题仍应先验收。

## 1. 不接硬件验证流程（默认模式）

在项目根目录运行：

```bash
.venv/bin/python scripts/collection/record_episode.py \
  --task pick_block --duration 3 --rate 10 --noninteractive
```

产生彩色PPM模拟帧和模拟状态，`source=synthetic`、`training_eligible=false`。即使标签为success也不是真实抓取数据。默认输出在 `data/demonstrations/`；可以用 `--output /private/tmp/robot_demo_test` 隔离自测。

```bash
.venv/bin/python scripts/collection/validate_episode.py data/demonstrations/<打印出来的ID>.episode
.venv/bin/python scripts/run_tests.py
```

校验检查状态/动作维度、刻度范围、时序、文件引用和基本图像签名，不是完整图像解码、视觉回放或抓取成功判定。人工查看images与轨迹仍必不可少。

## 2. 真实相机与两端只读预览（不使能扭矩）

首次安装可选相机依赖（本次开发没有执行安装）：

```bash
.venv/bin/python -m pip install -r requirements-collection.txt
```

相机索引必须显式指定，1仅为此前USB摄像头的枚举结果，重插后可能改变。关闭网页桥接、监视器和其他占用串口/相机的进程，核对 `configs/robot.local.json` 两端身份。

```bash
.venv/bin/python scripts/collection/record_episode.py \
  --mode hardware --camera-index 1 --task pick_block_preview \
  --duration 10 --rate 20
```

此模式打开两端总线只读采样，不写运动目标/扭矩，`action=null`、`action_sent=false`，永不作为真实动作示教。先检查落盘图像确实来自正确相机、完整看到操作区且对焦正确。相机默认请求640×480、30fps，实际尺寸写入metadata。OpenCV可能缓存帧，host arrival不等于曝光时间；当前新鲜度检查不能消除设备端缓存延迟。

## 3. 明确使能遥操作并采集

**完成安全验收后再使用，以下命令本次未实机执行。** 固定底座、保持可安全回落/支撑、清空行程、现场有断电手段。停止/超时/异常会卸力，肩肘可能下落。采集器没有硬件看门狗，USB断线/进程被强杀不能保证卸力。

```bash
.venv/bin/python scripts/collection/record_episode.py \
  --mode hardware --enable-motion --camera-index 1 --task pick_block \
  --duration 15 --rate 20 --read-mode auto --speed 600 --acc 50
```

- 先准备episode，随后控制器还会要求本次六轴运动确认。两臂每轴初始映射目标与学生实际位置差需不超过3°。
- 运行中按**回车**结束当前episode；否则到duration自动结束。单episode最多60秒，采样请求频率1–50Hz。重录仍需重新摆齐姿态并确认使能，不自动移动归位。
- **Ctrl+C / SIGTERM**：按异常中止，控制器尝试卸力，数据保留.partial。确认每轴卸力；无法确认时立即切DC电源。
- 完成且卸力后：`s`成功保存、`f`失败保存、`d`丢弃、`r`丢弃并重新录、`q`保留待审核退出。
- 丢弃采用`.discarded`标记并保留文件，不直接删除。需在退出后自行清理数据，训练程序必须排除它们。
- 真实模式禁止`--noninteractive`。一次只录一个episode；没有自动批量运动/自动重置。

## 4. 数据结构与时间约定

```text
<ID>.episode/                  # 成功关闭并人工标记后的episode
  metadata.json                # task/source/label/status/training_eligible、代码SHA、相机和控制参数
  robot_config.json            # 本次机器人配置快照（真实模式）
  motor_snapshot.json          # 使能前两端六轴P/D/I、mode、torque（真实模式只读）
  frames.jsonl                 # 每个控制周期一行
  images/workspace/000000001.jpg
```

临时/异常为`.partial`，丢弃为`.discarded`。只有source=hardware、enable-motion、非空、完整关闭且用户标成功时training_eligible才为true；这只是候选筛选标志，**不代表控制安全或抓取成功已经由程序验证**。失败演示可保留供诊断，不自动混入成功BC训练集。

每行包括：

- `observation.state`：本轮动作发送**之前**读取的学生六轴编码器刻度；关节顺序1–6。
- `teacher_position_raw`、`mapped_goal`：原始教师输入与映射目标，仅供追溯，不当成发送成功的证据。
- `action`：SDK发送成功返回后记录的最终整数位置目标；`action_delivery=sdk_tx_success_not_servo_ack`。广播写没有逐轴应答，不证明到位。
- `timing`：教师读取起止、学生读取起止、准备时刻、动作发送起止的monotonic_ns。观测与其后发送的动作配对，不把动作后的反馈伪装成动作前状态。
- 图像字段：相机帧号、主机读取起止/编码时间、准备时的帧龄、是否复用。同一图像被多个控制周期引用时显式标记reused，不伪造新帧。

相机使用独立线程，串口只有原控制循环一个所有者。图像编码在相机线程中完成；落盘使用有界队列。相机断开、帧龄超过默认150ms、写入错误/队列满都会停止运动，并将episode标为异常；**不静默丢数据或用旧帧伪装正常**。队列满可能发生在最近一次发送之后，异常episode可能缺少最后一条发送记录，故整个episode不可用于训练。

不从主机时间戳推断硬件同步或精确曝光时间。当前输出不是现成LeRobot数据集，也不是仿真28维NPZ；需另做校验、单位转换、episode划分与导出。

## 5. 沿用的控制边界与V1限制

采集器直接调用当前六轴控制循环：保留模式/型号/扭矩/电压预检、安全范围、初始3°对齐、教师25°单轮突跳、工作周期250ms、30°误差持续0.5秒停止，以及轮询健康检查。**不是历史调P脚本的3°停止规则**，不应在未验收前假定其足够安全。

为接入录制，仅增加可选start/before_enable/prepare/commit回调与单调时间戳；卸力未确认现在会抛错，避免将不确定的停止保存为正常示教。正常CLI行为和目标映射未更改，普通六轴脚本无需安装OpenCV。

温度/电流不是每周期字段；motor_snapshot也只是启动快照。当前没有在线图像窗口、视频播放器、自动成功识别、自动硬件恢复、训练器或自主推理。相机线程读阻塞时可能不能立即释放，程序报告错误并拒绝继续录制，需结束进程。
