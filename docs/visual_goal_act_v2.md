# 多位置抓取：几何视觉、分层ACT与IK

本分支已通过原六次失败的回归，并在扩大后的桌面区域完成49点网格和30个随机新位置的79/79验收。
这是一种新的分层方案，不是原端到端关节ACT继续训练后达到相同表现；旧模型与原始记录保留。

完整结果、物理轨迹复核、失败前后对比及四角视频见
[多位置验收报告](../runs/act_multisite_v2_20261212/review/report.md)。

## 各部分负责什么

```mermaid
flowchart LR
  RGB[双相机RGB与标定] --> V[红色方块几何定位]
  Q[关节反馈与命令历史] --> A[轻量ACT]
  V --> A
  A --> G[阶段选择与水平修正]
  G --> IK[笛卡尔小步跟踪与IK]
  IK --> S[有限力矩伺服与自由刚体接触]
  S --> Q
  S --> RGB
```

- 感知：已知红色、25mm方块及桌面平面；利用双相机像素包围盒、尺寸和标定拟合水平位置。不是通用目标检测器，也不直接读取仿真物块坐标。
- 学习：674,950参数的轻量ACT接收36维因果本体/命令历史和10维相机估计特征，预测四个动作阶段与水平修正量。没有原始RGB神经编码器。
- 动作：上方对齐、下降、闭合、抬起保持对应公开的动作基元。阶段由ACT选择，执行器不会自动推进阶段。阶段目标高度为55/12.5/12.5/60mm，夹爪开/闭目标为0.55/0.10rad。
- 执行：末端朝下，笛卡尔每步最多4mm；IK转为关节目标，使用已知合成机器人模型的重力前馈。保留原机械范围、速度步长和有限力矩。
- 记忆：模型选择闭合后锁住已选择的机器人抓取XY，避免追随夹持中物块形成漂移；没有锁住物块，物块一直是自由刚体。

36维状态为：当前角度/100与200ms速度/历史可用比例20维、末端位置3维、末端速度3维、上一命令目标3维、上一学习阶段4维、已发出闭合命令的时长1维、工具下向轴水平分量2维。
10维视觉特征为：估计物块XY、水平目标基准XY、水平目标误差、双视角可见性、双视角拟合质量，各2维。
LeRobot接口中的`observation.environment_state`仅是这10维相机估计量，并非真实物块状态。

已发命令、阶段记忆和闭合时长均由当前策略自己的历史产生；评估不传入物块真值、接触力、示教阶段或episode进度。
接触和物块真值只用于生成训练监督与评估评分。相机标定是精确的合成标定，真实部署需要独立标定。

## 数据与训练

本分支单独采集80条合成训练、16条合成验证演示，固定整个episode划分。
原100条真实教师数据没有改写，也没有把合成轨迹伪装为真实示教。
专家可以读取物块真值来生成动作标签，输入特征仍由实际渲染图像提取。

```bash
.venv-act/bin/python scripts/simulation/collect_goal_data.py \
  --output datasets/visual_goal_new --train 80 --validation 16

.venv-act/bin/python scripts/training/train_goal_act.py \
  --dataset datasets/visual_goal_new --output runs/goal_act_new \
  --epochs 60 --batch 128
```

本次训练输出位于`runs/act_multisite_v2_20261212/goal_act_v1/`，按验证损失选择第59轮。
验证首阶段准确率约99.75%，水平修正量预测MAE约0.044mm；该数字不代表整体视觉定位或实机精度。
检查点需包含`goal_policy.json`，与旧的`history_policy.json`残差关节策略不兼容。

## 复现最终多位置验收

```bash
.venv-act/bin/python scripts/simulation/evaluate_goal_act.py \
  --checkpoint runs/act_multisite_v2_20261212/goal_act_v1/epoch_059 \
  --output runs/goal_act_reproduction_new \
  --cases runs/act_multisite_v2_20261212/frozen_wide79_cases.json \
  --max-steps 180 \
  --video-cases wide7_0_0 wide7_0_6 wide7_6_0 wide7_6_6 wide7_3_3 wide_random_110000
```

输出目录必须不存在。`protocol.json`先记录全部测试条件；`result.json`保留全部成败。
每个位置保存角度历史、视觉估计、学习阶段、目标、命令、物块轨迹、接触力与保持时长，视频只按预先指定的位置记录。
不传`--video-cases`时，所有位置都保存视频。

最终验收区域是桌面x=132～180mm、y=−25～25mm，覆盖49个网格点和30个随机位置。
初始机械臂姿态独立于物块位置，并有随机扰动。
该有限覆盖不能证明连续空间、任意对象、任意遮挡或外力条件下的普遍成功。

## 物理判据与边界

物块抬升超过35mm、两指法向接触力均超过0.03N、物块速度低于0.03m/s，连续至少1s且结束仍满足，才计成功。
成功场景一般继续保持到约1.5s，再单独张爪检查自由下落。
重力9.81m/s²、物块质量20g、摩擦1.2和桌面/手指碰撞保持原值；物理场景XML与旧基准完全一致。
没有吸附、weld、执行中的物块位姿写入或专家接管。

所有正向场景使用冻结的同一模型，末端控制与重力前馈也是本次改进的一部分，不能把收益全部归于神经网络训练。
合成动力学与相机未做实物辨识，连杆自碰撞关闭，当前不含放置任务；保持`deployment_ready=false`。
20Hz指仿真时间，未承诺实体墙钟实时性能。

完全丢失视觉时不会继续生成抓取动作，但现有负对照观察到保持漂移/单侧接触；该分支不能视为已验收的稳定保持或安全停机机制。
一个额外的稳定保持修改因自动审批检查遇到账户用量上限而未能复测，已撤回，保留已测试版本。

相关测试可在离线环境运行：

```bash
.venv-act/bin/python -m unittest discover -s tests/unit -p 'test_act_*' -v
.venv-act/bin/python -m unittest discover -s tests/unit -p 'test_visual_goal_policy.py' -v
.venv/bin/python scripts/check_repo.py
```
