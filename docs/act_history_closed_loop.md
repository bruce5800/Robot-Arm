# 历史状态、残差ACT与闭环抓取仿真

这条流程把已诊断的首步问题落实到训练，并把方向回放扩展为真正的物理反馈任务。
只使用本机文件与MuJoCo渲染，不连接实体机械臂、USB相机或串口。

## 策略改动

`scripts/training/act_history_policy.py`统一真实数据与仿真中的输入/输出：

- 当前6轴参考角，加过去100/200ms实际时间上的6轴速度和两项历史可用比例，共20维。
- 历史只访问当前及之前的读数，跨episode重置；不按不规则数据的相邻行数假定时间间隔。
- 输出未来位移，执行目标为`当前参考角 + 预测位移`，零输出即保持当前姿态。
- 训练给首步8倍、接下来3步2倍权重，其余步1倍，并加入短时变化损失；以首步MAE加0.15倍全时域MAE选优。
- 先做确定性的ACT对照，关闭已出现潜变量塌缩的CVAE；不把这次修改说成已解决多路线分布建模。

真实数据的输入图像、源观测锚点和16步未来教师参考标签仍来自冻结V3。
只新增历史特征与训练数组，原始episode、旧数据集和第25轮检查点不覆盖。
新输出语义与旧绝对位置头不同，旧头重置为零，保留旧视觉/Transformer表示；新增状态列从零初始化。
新检查点必须由`restore()`读取`history_policy.json`，不能套用旧执行器。

## 真实数据对照训练

```bash
.venv-act/bin/python scripts/training/act_history_policy.py \
  --output datasets/teacher_act_history_new

.venv-act/bin/python scripts/training/train_act_history.py \
  --dataset datasets/teacher_act_history_new \
  --output runs/act_history_real_new \
  --init-old runs/act_v1_full_30ep_20261211/checkpoints/epoch_025 \
  --epochs 3
```

只访问80条训练/10条验证演示，不评价留测集。`run_config.json`、`history.json`、
`best.json`、`result.json`分别记录配置、完整轮次、选优和完成状态。
不能因进度文件写着training就认定任务仍存活。

## 物理场景与成功条件

`scripts/simulation/grasp_env.py`沿用仓库URDF尺寸和六轴链，场景具有：

- 重力9.81m/s²；25mm边长、20g自由刚体物块；摩擦系数1.2。
- 两个独立手指接触垫和简化连杆碰撞体，物块与桌面、手指真实接触。
- 有限位置伺服力矩、20Hz控制、关节范围及每步位置变化约束。
- 夹爪目标示教区间为0.10～0.55rad；执行沿用采集时的标定机械范围，不另加未经匹配训练的区间截断。
- 手外和手上两台仿真相机；手上相机位置经过渲染检查，避免被夹爪外壳遮挡。

验收要求：物块抬升超过35mm，两侧手指法向接触力均超过0.03N，
物块速度低于0.03m/s，连续保持至少1s，结束时仍满足条件。
评估通常延长到1.5s保持，并在成功后单独张爪，检查物块是否自然下落。

场景没有weld/equality吸附、物块绑定、重置后的物块位置写入或成功动画替代。
策略每50ms重新读取实际反馈角度、历史和新渲染的双相机图像。
物块真值、接触、专家阶段只用于日志/验收，不传入模型；无专家接管或失败后脚本代抓。
最终启用8窗口时间集成：把不同历史预测中对应同一执行时刻的绝对参考目标平均，
不能直接平均相对不同当前姿态的位移。20Hz指仿真时间，离线CPU推理与渲染不保证墙钟实时。

这是有限工作区的合成基准：初始物块在约`x=155mm,y=0`附近随机±12mm，
机械臂初始角度有扰动。惯量、摩擦、伺服、相机外参未做实物标定；
连杆自碰撞关闭，碰撞外形简化。成功仅说明该仿真任务闭环成立，不是实机抓取认证或放置任务完成。

## 仿真域适配与纠正示教

真实相机与渲染图像外观不同，必须分别记录“真实数据模型直接测试”和“仿真适配后测试”。
仿真示教由独立的训练专家读取物块状态生成，明确标为合成数据，不混入真实教师成功episode。

```bash
.venv-act/bin/python scripts/simulation/collect_grasp_sim.py \
  --output datasets/grasp_sim_new --train 32 --validation 8

.venv-act/bin/python scripts/training/train_act_history.py \
  --dataset datasets/grasp_sim_new --output runs/act_history_sim_new \
  --init-history runs/act_history_real_v1_20261212/epoch_001 \
  --epochs 8 --batch 16 --lr 0.00005 --freeze-backbone
```

策略访问到的空夹/走偏状态可以用DAgger补充专家纠正标签。失败记录保留真实状态；
这些新行只监督首个正确动作，未来策略轨迹不冒充专家未来标签。
训练专家与策略按概率混合执行，**只发生在采集阶段**。

```bash
.venv-act/bin/python scripts/simulation/collect_grasp_sim.py \
  --output datasets/grasp_sim_corrections_new --base datasets/grasp_sim_new \
  --policy runs/act_history_sim_v1_20261212/epoch_008 \
  --train 10 --validation 0 --seed-start 100 --expert-probability 0.35

.venv-act/bin/python scripts/training/train_act_history.py \
  --dataset datasets/grasp_sim_corrections_new --output runs/act_history_corrections_new \
  --init-history runs/act_history_sim_v1_20261212/epoch_008 \
  --epochs 8 --batch 16 --lr 0.00002 --freeze-backbone --unfreeze-layer4
```

训练种子0～31，纠正采集100～109，离线验证1000～1007。
开发闭环场景3000～3003用于发现问题；最终评估必须使用另外的种子并保留全部成败。

## 无接管的闭环评估

```bash
.venv-act/bin/python scripts/simulation/evaluate_grasp_policy.py \
  --checkpoint <含history_policy.json的检查点目录> \
  --output runs/grasp_evaluation_new --seeds 4000 4001 4002 4003 --max-steps 200 --ensemble-window 8

.venv-act/bin/python -m unittest discover -s tests/unit -p 'test_act_*' -v
.venv/bin/python scripts/check_repo.py
```

输出包括每次`rollout_种子.gif`、实际反馈/动作/物块/接触力数组、完整成败统计和张爪下落对照。
运行脚本不打开真实摄像头；macOS离屏渲染和MPS在受限进程中可能需要系统图形权限。
检查点与运行目录默认拒绝覆盖，回放验收时请使用新输出目录。

本次最终结果为新种子10次中4次成功、6次失败；仍不足以称为稳定抓取。
完整轨迹、张爪下落对照及真实数据模型的改进见
[最终闭环验收报告](../runs/act_history_sim_dagger_v1_20261212/closed_loop_review/report.md)。
