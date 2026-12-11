# 六轴连续跟随

程序：`scripts/teleop/six_axis_follow.py`，配置：`configs/robot.local.json`。

本说明对应活动六轴跟随脚本。已进行底座、肩肘的局部诊断，但尚未完成六轴实体连续跟随验收；方向、传动比例与机械安全行程不能从舵机中位标定或配置中的verified标志推断。最新证据和未解决问题见 `docs/hardware_status.md`。程序不重新标定或修改EEPROM。

## 准备

关闭所有角度监视器和标定程序，避免串口争用。只适用于当前读到型号码 0x0309 的两套机械臂（换硬件需重新核实）。两端需位置模式、六轴扭矩关闭、静止、脚本当前预检接受供电回报6.5–8.0V，但这不代表实物的额定允许范围；必须按完整型号确认供电。不要通过增大电压解决跟随误差。

在 VS Code 打开项目，终端执行：

```bash
cd "/Users/lizhuolun/Desktop/机械臂"
"/Users/lizhuolun/Desktop/机械臂/.venv/bin/python" -m pip install pyserial==3.5
```

核对两根 USB 线的串口身份，不能只凭列表顺序；更换线材/板卡后检查配置端口。学生端底座固定，臂身及夹爪无负载，行程内清空。准备可立即切断学生端圆口电源的开关/插头。扭矩关闭时肩肘可能下落，必须支撑，不能把手放在夹点内。

## 1. 采集软件零位（只读）

两臂摆成对应的可重复参考姿态，并支撑住学生端；采集不会使能扭矩：

```bash
"/Users/lizhuolun/Desktop/机械臂/.venv/bin/python" "/Users/lizhuolun/Desktop/机械臂/scripts/teleop/six_axis_follow.py" --capture
```

按回车保存六轴的 `teacher_zero` 和 `student_zero`，旧配置自动备份。与舵机内部“中位标定”不同，这是电脑侧映射零位。重新采集会清除 verified 标记。

## 2. 填写安全配置

使用角度监视器、在安全支撑和扭矩关闭条件下，一轴一轴核对关节ID及读数；不要硬掰或撞机械限位。配置中的 name 只是常见关节命名，不是已验证的真实映射。

- `teacher_range`：教师端该轴实际可用原始位置区间，例如 `[1900, 2200]`（仅格式示例，不能照抄）。
- `student_range`：学生端已核实、避开机械限位/线缆拉扯/碰撞的原始位置区间。首次应填零位附近的小范围，不应填默认全圈 `[0,4095]`。
- `direction`：同一物理动作在两端编码器同增同减填 `1`，一增一减填 `-1`。需逐轴验证，不能用局部试验替代六轴验收。
- `scale`：每个关节的映射比例，默认 `1.0`。夹爪或结构不同的轴需另外测量。
- `verified`：只有人工完成该轴方向和安全行程核对才改为 `true`。六轴全部确认后才允许运动。

映射公式：`学生目标 = 学生零位 + direction × scale × (教师读数 − 教师零位)`。

当前实现不自动解包跨圈读数：如果使用范围会跨过 4095→0，不要启用运动，应先调整零位/参考姿态或实现有验证的跨圈映射。

## 3. 默认只读预览

```bash
"/Users/lizhuolun/Desktop/机械臂/.venv/bin/python" "/Users/lizhuolun/Desktop/机械臂/scripts/teleop/six_axis_follow.py" --duration 30
```

无需 verified 即可预览。逐轴慢动教师端，观察 t（教师）、p（学生）与 goal（映射目标）。此模式不会写目标、扭矩或标定参数。只有零位都已采集才能预览。先确认每个 goal 对应正确的学生轴且处于其安全范围。

## 4. 显式启动全部六轴

两臂摆齐参考姿态，学生实际位置与映射目标每轴相差不超过3°，安全配置核对后运行：

```bash
"/Users/lizhuolun/Desktop/机械臂/.venv/bin/python" "/Users/lizhuolun/Desktop/机械臂/scripts/teleop/six_axis_follow.py" --enable-motion --duration 15
```

确认安全后回车启动，看到“跟随中”再慢动教师端。六轴同时跟随，首次仍应一次只动一个关节。`Ctrl+C`停止；默认15秒，`--duration 0` 持续运行。默认目标频率50Hz，支持1–200Hz，但实际频率取决于设备和USB通信。

启动前分别探测两端同步读能力：默认 `--read-mode auto`，不支持时在上扭矩前回退逐轴读取并警告；`--read-mode sync` 则要求两端同步读成功，否则退出。运行中出现同步读丢轴、校验失败或舵机错误直接停止，不静默回退。

六轴目标由单个广播 SyncWrite 数据包下发，不再逐轴等待写应答。同步写不代表电机绝对同时执行，返回成功仅代表发送成功；每轮实际位置反馈、轮询目标寄存器与健康检查用于发现故障。同步读取仍是总线上逐轴响应，也不是编码器严格同时采样。

已取消约4°/秒的软件爬坡、±22刻度的目标领先限制及固定55的舵机速度。直接将最新映射目标整组下发；默认 `--speed 600 --acc 50`，参数是舵机编码值，具体物理速度与加速度应按实际型号验证。禁止以0表示不受控/无限速。初始每轴映射目标与实际位置必须在3°内，否则拒绝使能。

仍保留单轴实际/目标安全范围、教师读数单轮25°突跳检测、250ms工作周期超时。上一指令与实际位置误差超过30°且持续0.5秒会停止。健康检查每0.1秒轮询一轴（六轴约0.6秒一遍，通信变慢时更长）。这些不是碰撞检测，也不保证小误差受阻一定被发现。异常会尝试关闭全部学生轴扭矩。不改教师端扭矩、ID、P增益或硬件标定。

### 高频只读验证（推荐先执行）

```bash
"/Users/lizhuolun/Desktop/机械臂/.venv/bin/python" "/Users/lizhuolun/Desktop/机械臂/scripts/teleop/six_axis_follow.py" --read-mode sync --rate 100 --duration 15
```

不带 `--enable-motion` 不会写动作目标。看每秒打印的实测Hz、最大工作耗时和超周期数；若同步读失败，先查设备支持情况，必要时用 `--read-mode auto`，不要假定已达到100Hz。

确认方向、行程与初始对齐后，运动命令示例：

```bash
"/Users/lizhuolun/Desktop/机械臂/.venv/bin/python" "/Users/lizhuolun/Desktop/机械臂/scripts/teleop/six_axis_follow.py" --enable-motion --read-mode sync --rate 50 --speed 600 --acc 50 --duration 15
```

高频版未进行实体运动验收，600/50不是已验证的安全上限；空载、固定底座、逐轴小范围测试，再逐步调整。Python/macOS/USB是尽力而为的软实时链路，不承诺硬实时或指定周期上限。

修改前脚本保存在 `archive/backups/4six_axis_follow.before_realtime.py.bak`。历史调参脚本位于 `archive/hardware_experiments/2026-11-26/`，不是正式入口。

**此脚本没有硬件看门狗。** Ctrl+C和超时卸力依赖电脑、USB及舵机通信正常；进程被强杀、电脑休眠、USB断线时无法保证自动卸力。异常时立即切学生端DC电源。安全区间只约束单轴，不能自动防止多轴组合碰撞。

## 当前验证范围

代码有离线配置/映射测试，但没有执行六轴实体跟随。此前底座多次出现目标与实际角度相差约1–1.6°，不能视为精确定位已验证；先核实机械阻力、电源及舵机控制参数，不要直接扩大动作范围。
