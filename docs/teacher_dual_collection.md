# 教师端只读＋手外/手上双相机采集

可视化桌面入口已提供：双击根目录 `启动采集界面.command`，见 `docs/collection_gui.md`。下文保留CLI使用方式。

入口：`scripts/collection/record_teacher.py`。这与 `record_episode.py` 的“教师控制学生”模式不同：**只打开教师端串口；不打开学生端串口；不使能/关闭任何扭矩、不写P或目标**。结束只是停止读取并关闭设备，不会对教师臂卸力，操作者应自行安全放置。

## 已验证的连接与取景（2026-11-30）

- 重新取景后：workspace俯视夹爪和多个物块，wrist拍夹爪/物块近景；两路640×480，请求30fps。此时无需额外旋转，`rotation=0`。
- 相机位置由用户调整；快照存于 `data/diagnostics/2026-11-30/camera_reframed_verified/`。
- 注意：OpenCV/原生AVFoundation设备顺序与FFmpeg不一致！FFmpeg的1/2不能直接用作OpenCV的1/2。OpenCV当前的workspace为0、wrist为1。
- 本机配置 `configs/cameras.local.json` 已保存两个USB唯一ID；启动时通过随附Swift枚举脚本按ID解析当前OpenCV顺序，不静默回退到其他相机。丢失/重插后ID改变时应重新枚举和检查，不猜测设备。
- macOS唯一ID解析需系统Swift工具链。没有Swift/其他平台时，可在人工确认后使用不同的显式索引并移除device_unique_id，但不再有设备身份匹配保障。
- 摄像头瞬时黑帧被跳过；持续约2秒的近全黑画面报错。此检查不能识别所有遮挡、虚焦、错误场景或坏图，仍需人工检查。
- 5秒“相机＋教师只读”自测：100组样本，实测约20.01Hz；最大两路主机帧到达时间差44.2ms，最大帧龄workspace 48.6ms、wrist 61.0ms。双相机总计199张不同图像，一路在一个采样周期中复用了上一帧并显式标记。
- 上述数据是diagnostic，不是正式抓取示教；没有宣称硬件同步曝光，也没有宣称抓取成功。

## 启动

从项目根目录运行，现有虚拟环境已安装OpenCV 5.1.0.95和NumPy 2.5.5。其他机器安装 `requirements-collection.txt`，本机测试版本见 `configs/collection_environment.local.json`。

### 纯离线双相机模拟

```bash
.venv/bin/python scripts/collection/record_teacher.py \
  --task offline_dual --duration 3 --noninteractive --output /private/tmp/teacher_dual_test
```

模拟数据不允许被标为真实教师演示或学生动作训练集。

### 先检查取景，不连接机械臂

```bash
.venv/bin/python scripts/collection/record_teacher.py \
  --mode hardware --preview --noninteractive \
  --output data/diagnostics/camera_preview
```

保存workspace.jpg、wrist.jpg及camera_info.json后自动释放相机，不持续录像。若倒置可给各相机配置 `rotation: 180`；也支持90/270顺时针。旋转是相机读取/编码阶段统一处理，不改变舵机映射。移动相机、改变旋转或改变视野后重新检查，并在episode中保留新配置快照。

### 正式教师演示录制（仅手动操作教师端）

```bash
.venv/bin/python scripts/collection/record_teacher.py \
  --mode hardware --task pick_block --duration 30 --rate 20
```

1. 关闭其他占用教师端串口或相机的程序。确认教师供电、六轴扭矩关闭，安全摆放并固定相机。
2. 核对 `configs/robot.local.json` 的teacher_port；学生端无需接入。此模式不要求两臂零位对齐，也不调用原六轴跟随程序。
3. 按回车开始本episode，然后手动演示抓取。运行中回车结束，也可到时自动结束。Ctrl+C/SIGTERM异常停止，保留.partial。
4. `s`成功保存、`f`失败保存、`d`丢弃、`r`丢弃并重录、`q`保留待审核退出。
5. 人工检查两视角可见性、动作完整性与标签。教师扭矩、通信、电压、帧龄、两路时间差或写入队列异常会中止，不自动修复或修改硬件。

单episode最长60秒，请求频率1–50Hz。正式hardware录制要求交互终端；禁止无人值守自动标成功。软件不具备硬件同步曝光或硬件看门狗功能。

相机配置的 `role_verified_by_user` 或 `role_verified_by_visual_check`，以及 `framing_verified_by_user` 必须经实际检查确认；不能为绕过检查随意标真。当前身份由本次快照检查，取景由用户调整并确认。复用到其他位置/机器时应重置并复核。

### 短时连接诊断

```bash
.venv/bin/python scripts/collection/record_teacher.py \
  --mode hardware --diagnostic --noninteractive --duration 5 \
  --output data/diagnostics/teacher_dual_test
```

最多10秒，可非交互运行，数据标diagnostic且不会成为teacher_demo_eligible。本次只执行了这种诊断，没有开始正式抓取示教。

## 数据语义（schema_version=2）

```text
<ID>.episode/
  metadata.json
  cameras_config.json           # 原生ID解析后的索引、取景/旋转设置
  robot_config.json             # 本机机器人配置快照（hardware模式）
  motor_snapshot.json           # 教师端启动时参数，只读
  frames.jsonl
  images/workspace/<帧号>.jpg
  images/wrist/<帧号>.jpg
```

每行保存：

- observation.state与teacher_position_raw：同一组教师六轴实测刻度；state_role=teacher，不冒充学生反馈。
- action=null、action_sent=false、student_state=null：没有驱动学生，不能编造学生动作或状态。action_delivery=not_sent_teacher_readonly。
- 两路图像各自的帧号、读取起止、主机到达时刻、编码完成时刻、帧龄、是否复用。
- camera_arrival_skew_ns：两路主机帧到达时刻的差，**不是两相机曝光同步误差**。
- teacher_health：最近一次只读扭矩/电压与读取时刻，每约0.5秒刷新，不能当每帧独立实时测量。

默认图像最大帧龄150ms，两路到达时间差最大100ms，超限终止并保留partial。参数可用 `--max-camera-age-ms` / `--max-camera-skew-ms` 设置，范围(0,250]ms。OpenCV/USB内部缓存延迟仍可能存在，不能只看主机时间戳认定同步。教师循环工作超过250ms也中止。

成功标记、非诊断、完整且非空的hardware教师演示可标 `teacher_demo_eligible=true`；但 `training_eligible` 仍为false，因为它不是V1“已发送学生目标”的监督格式。后续需明确teacher当前/未来姿态作为标签的时间定义、是否转换成学生目标、单位/零位/方向、动作窗口等，再导出教师演示训练集。**不会自动把教师位置当成已经发送给学生的动作。**

异常.partial、丢弃.discarded、模拟数据和连接诊断均不得混入成功示教。成功/失败是操作者标注，不是相机自动判定。

## 离线校验

```bash
.venv/bin/python scripts/collection/validate_episode.py data/demonstrations/<ID>.episode
.venv/bin/python scripts/run_tests.py
```

校验器兼容旧V1单相机schema1和教师双相机schema2，检查数据语义、时序、图像文件、两路时间差。它只做文件签名，不代替完整解码/视觉检查或任务成功验收。
