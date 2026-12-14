# 实机抓取准备

2026-12-13，学生臂在人工摆好悬空起点、撤手后，通过双相机视觉反馈完成了一次 20 mm 红块抓取、抬升、保持和放回。执行中分段恢复并补做高度修正。仅验证一个位置，ACT 尚未参与实机控制，多位置泛化和连续运行成功率尚待验证。

## 已有证据

- `data/diagnostics/real_grasp_20261212/student_readonly_01.json`：六轴扭矩关闭，P为60/100/100/60/60/60，电压6.9–7.0V。历史P36/28已不是当前状态。
- `resume_readonly_01.json`：22:11再次读取，六轴仍扭矩关闭、位置模式、目标寄存器全0，电压7.0–7.1V。电流到安培的换算和连续额定电流尚未核实，不把扭矩限制寄存器1000解释为安全电流。
- 六轴目标均0，不能直接使能。首次运动前须以实时反馈预置目标并读回核实；关闭扭矩可能导致臂身下落，禁止把无条件卸力当通用停止方式。
- `preview_01/`两路640×480照片：历史相机名称相反。新的`configs/cameras.real_grasp.local.json`按稳定USB唯一ID解析，手外旋转180度、学生手上0度；标定必须使用完全相同的方向、分辨率、设备与镜头设置。
- `configs/real_grasp.local.json`记录20mm尺寸和仍待验证的项目，默认禁止部署。未修改原始示教数据、已有权重、PID、舵机EEPROM、历史采集配置或冻结仿真报告。

## 标定板与相机内参

打印`output/pdf/grasp_charuco_A4_20mm.pdf`：A4、实际大小100%，关闭适合页面。图案为8×7格、20mm格长、14mm标记、DICT_4X4_50，OpenCV非legacy图案。底部100mm量尺和单格均须实测；贴平在硬质哑光板上，不弯折。该PDF已渲染检查，42个角点均可识别。

先放在桌面检查取景。内参采集时需要在每台相机前展示不同距离、倾斜和画面位置的标定板；机械臂保持支撑、无驱动。双相机不必每张都同时识别同一张板，但每路至少15张有效视角，推荐25–30张。以下为可复现入口；真实图像已经保存在`intrinsics_guided_01`，后续学生端手动姿态原图在`robot_eye_manual_01`。勿覆盖这些原图。

```bash
.venv/bin/python scripts/calibration/calibrate_grasp_cameras.py capture \
  --count 30 --interval 2 \
  --output data/diagnostics/real_grasp_20261212/intrinsics_01

# 用尺量实际单格边长，下面20.0只是按原比例打印的示例。
.venv/bin/python scripts/calibration/calibrate_grasp_cameras.py intrinsics \
  --images data/diagnostics/real_grasp_20261212/intrinsics_01 \
  --camera workspace --measured-square-mm 20.0 \
  --output data/diagnostics/real_grasp_20261212/workspace_intrinsics_candidate.json

# 手上相机同样执行，--camera wrist，使用独立输出文件。
```

捕获程序只打开相机，保存原始JPEG、主机到达时间戳与解析后的USB身份，不导入或打开舵机。间隔采集时配合缓慢改变标定板视角，每次停稳；相机实际曝光未硬同步。目录已存在即拒绝覆盖。相机权限需由操作系统允许。

拟合将每五张原始采集保留一张；显式排除或不可测图像不会移动剩余图像的原始分组。保留视角的外参仍从该视角图像拟合，所以重投影误差不能当作独立毫米精度证明。训练RMS>1px、任一保留视角RMS>1.5px、倾斜角变化不足20度或画面分布不足时不通过质量门槛。新增17×13全画面网格反畸变往返检查，任一点误差超过0.25px即拒绝。这些阈值是诊断门槛，不是物理精度认证。所有候选仍`deployment_ready=false`。

原手上候选`wrist_intrinsics_candidate_04.json`虽然通过旧的视角重投影检查，畸变多项式在画面边缘无法可靠反解，现已否决，原文件保留。重用已保存的导引照片和所有可测手动姿态，100张训练、24张完整保留视角生成`wrist_intrinsics_candidate_05.json`：训练RMS 0.723px，保留最大1.482px，全画面反畸变往返最大0.00150px。没有使用当前近距夹持照片重新拟合内参。

复现重算：

```bash
.venv/bin/python scripts/calibration/refit_saved_wrist_intrinsics.py \
  --guided data/diagnostics/real_grasp_20261212/intrinsics_guided_01 \
  --manual data/diagnostics/real_grasp_20261212/robot_eye_manual_01 \
  --exclusions data/diagnostics/real_grasp_20261212/wrist_invalid_measurements.json \
  --output /tmp/wrist_intrinsics_refit.json
```

`camera_calibration_repair_audit_01.json`记录了独立保存的近距夹持画面复核：18个候选角点中3个遮挡冲突点被剔除，15点联合位姿RMS 1.094px；两组不重叠角点的夹持点差异0.368mm、方向差异1.79°。这证明软件修正改善了该画面的自洽性，尚不证明真实TCP的毫米精度。

重生成图案可运行`calibrate_grasp_cameras.py board`；PDF使用`make_grasp_board_pdf.py`，需reportlab（本次用Codex内置文档Python环境生成）。

## 后续依赖

内参之后还需要外部相机到机器人基座/桌面、学生手上相机手眼、编码器到URDF方向与几何零位、TCP和夹爪开口映射的实物验证。手工范围标定和`verified=true`不证明这些关系。不得把合成相机外参或合成重力补偿直接用于实机。

旧的全局机器人手眼候选没有通过3mm/1.5°保留姿态检查，不能据此启动全局IK。正在使用新的内参重新诊断，旧候选和失败结果全部保留。

局部标定改用固定硬板上的共同刚体夹持点；两个交点组必须在4mm/3°内一致，不能给每个小码单独标一个不同的TCP来隐藏冲突。夹爪遮住相邻标记时使用实测内参插值交点，再以2px RANSAC几何一致性剔除异常；至少保留10点且占候选的70%，再检查不重叠角点组和条件位姿不确定性，各组RMS仍不超过1.5px。每次轻夹尝试在质量过滤前保存原图、关节读数和时间配对，失败也保留。保存回调重新读取最新帧，双相机和关节配对差均不得超过100ms。

`local_tool_gauge_02/audit_resume_01.json`显示旧局部基准码间差19.3mm/13.8°，不得用于运动。当前基准为`local_tool_gauge_07/local_visual_gauge.json`，已恢复并复核同步手动轻夹照片，随后由操作者保存张开读数2286。初次标定需要固定板和物体；完成后目标是在可达、可见的标定工作区内换位置抓取，不要求每次回到同一物块位置。

新几何阶段ACT在`runs/real_grasp_preparation_20261212/geometry_stage_act_v1/epoch_052`，只输入16维几何历史和10维视觉特征；训练来自合成专家数据。20mm方块3×3位置仿真为9/9成功，结果在`geometry_stage_cube20_grid3/result.json`。这既不等于100条实物示教已验证泛化，也不等于实机抓取成功。旧36维模型、25mm默认场景和原始训练数据保留。

之后依次进行有支撑的使能核验、空载低速方向/定位/保持验证、小工作区受控抓取和真实视觉成功判定。ID5沿用独立计圈要求，起点须有物理解绕确认；未经验证不做电动跨零。丢视觉、串口异常和保持失败的真实处置尚未验收，不能直接启动旧跟随脚本代替多轴自主执行器。

`guarded_position_bus.py`仅允许六轴易失位置和扭矩写入，拒绝EEPROM/PID/模式/广播写入；使能前先读稳定当前位置、预置全部六轴目标并读回。限制单步变化、目标领先反馈和局部关节包络，模式改变、过期反馈和写入失败阻止继续发目标。发生部分写入也视为已离开支撑，不能自动卸力。`test_supported_hold.py`的实机2秒保持在`supported_hold_03.json`中通过；随后操作者确认了真正离开红块的悬空保持。离线测试不构成实机保持或抓取验收。

## 离线验证

```bash
.venv/bin/python -m unittest tests.unit.test_grasp_camera_calibration \
  tests.unit.test_student_readonly_diagnostic tests.unit.test_student_range
.venv-act/bin/python -m unittest tests.unit.test_visual_goal_policy
.venv/bin/python scripts/check_repo.py
```

这些测试不访问真实硬件。静态检查和几何测试通过不等于真实成功抓取。


## 2026-12-13连续执行层

`supervised_position_session.py`单独持有串口和双相机，默认只读；使能需显式当前支撑确认。运动请求有时效，沿用每步2刻度、领先反馈22刻度、范围/电压/温度/ID5固定等检查。故障后不自动卸载空中臂身；恢复支撑后才关闭并核实六轴扭矩。可选1760秒有界监控，原生相机最长1800秒，避免编排流程被原560秒时限中断。

`measure_planar_image_response.py --metric`从真实同步图像和实际编码器测量局部响应，再用独立组合动作检验。当前特征为三维位置与肩肘腕编码器和；俯仰目标来自手动轻夹基准，视觉另查倾斜一致性。纯图像四轴模型仍因条件数不足被拒绝。空载高处使用5mm位置/5度方向条件界限；近物体位置界限为2mm，图像方向界限为5度并由编码器基准共同约束。门槛是软件诊断指标，不能声称真实毫米级精度认证。

`supervised_metric_servo.py`将每轴步长单独限制并比较预测误差，修复全局缩放取整导致小轴修正长期为零的问题；目标未改善或超过局部模型范围即停止发新目标。`real_cube_perception.py`支持板面内旋转的20mm红块，避免固定方位模型将真实方块拒绝。

`run_supervised_visual_grasp.py`是视觉执行层验证器，阶段顺序由规则给定，`uses_learned_policy=false`。它依次重测局部响应、分段接近、检测稳定夹爪接触，再沿已走过的接近路径逆向抬升。只有夹持点实际抬高、物块相对腕部保持、物块相对手外图像移动、板面未移动且持续保持至少1秒才允许记录成功。分段恢复后的独立复核结果见下文。


### 本轮休息时的确定状态（2026-12-13）

操作者明确要求休息后继续。`image_session_05/rest_torque_off_readonly.json`独立读回六轴扭矩均为0，控制与原生相机会话已退出；肩部关闭后读数50℃，其他轴26–28℃。尚无实际成功抓取。`continuous_grasp_10`通过到14mm的接近，`continuous_grasp_12`通过10mm局部图像对准，但夹爪只轻微闭合即触发45℃测试门槛，没有接触候选或抬升。

近距角点与角点跟踪均可能失效。`near_cube_reference_01.json`以14mm有效测量为锚点，只在最后10mm和限制关节/张开范围内用红块相对图像；25→18/14mm独立对比最大差1.664mm，并非独立绝对精度认证。`free_gripper_camera_probe_01`在真正悬空时只动夹爪，10个共同参考码中位位移0.147px、相机转角0.120°，未发现相机明显随夹爪运动。

当时发现了过温后遥测滞后和热机卸力误报两个问题。后续已分别拆开原始观测与运动许可、扭矩读回与温度检查，保留过温停止发目标和现场支撑要求。

## 2026-12-13 首次实机抓起并放回

本次证据在 `data/diagnostics/real_grasp_20261212/continuous_grasp_17/`。先看 `verified_result.json` 和 `grasp_replay.mp4`。视频左侧是手外相机，右侧是腕部相机，按两路实际采集帧合成，省略静止等待。片段范围保存在 `replay_segments.json`。原始分段报告均保留。

- 第 14 次运行重新测量板面和关节响应。通过 55、45、40、35、25、18、14 mm 目标后，近距估计一度越过高度门槛，程序暂停。停稳后第 15 次运行重新观测，10 mm 目标通过。首次闭合到 2175 未确认接触，没有抬升。
- 第 16 次运行因指垫反光影响红块轮廓被拒绝。第 17 次运行先验证停点后红块未动，再以红绿通道差抑制暗反光。逐刻度补夹后，目标 2157、反馈 2169，沿空载接近路径逆向抬升。初次估计高度 49.38 mm，未达到 50 mm 要求，故该阶段的 `report.json` 保留失败结果。
- 另行按视觉反馈将肩部目标从 2512 分三步调整至 2506，每步 2 刻度。随后用只读脚本 `scripts/calibration/verify_visual_hold.py` 独立检查。连续 14 对不同帧覆盖 1.08 秒，夹持点高度约 51.8 mm，相对夹持起点上升约 40.7 mm，手外图像中红块位移约 64 像素。腕部红块相对位置和尺寸、外部板面、夹爪阻挡反馈均通过检查。详见 `hold_recheck_01.json`。
- 沿已走过的路径返回，接近原位置后停止下降，张开夹爪放回红块。操作员托稳后关闭六轴扭矩，另开只读诊断确认全部为 0，肩部 27℃。记录在 `image_session_06/after_grasp_off_readonly.json`。
- 分段补夹、抬升后的肩部修正和返回由现场监督分步执行。单次调用抓取脚本不能保证复现全部过程。此次未改 PID、位置范围、ID5 保护或温度门槛。视觉估算的毫米数仍受标定与纸面平整度影响。
