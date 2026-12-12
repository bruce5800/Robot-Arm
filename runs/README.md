# 实验运行输出

存放训练配置、指标、日志、检查点和可复现版本信息，实际运行输出默认不进入Git。

`bc_v1_overfit_*`是小样本加载/梯度/拟合与检查点验证，权重明确标记`smoke_only=true`，不能当作正式模型或部署策略。

`bc_v1_train_*`由显式`--mode train`创建，只使用训练/验证集，按验证误差保存`best.pt`。所有权重均标记`deployment_ready=false`，没有机械臂推理入口。

`bc_v1_train_30ep_20261211/`已完成30轮，验证选优为第4轮，训练耗时约41.7分钟。`validation_review/report.md`是最终分析，`validation_review/validation_analysis.json`及预测数组保留可复核数据；`validation_analysis/`为先前中间复算，最终解读以review为准。留测集未评估，当前不建议上机。

入口及限制见`docs/bc_training_v1.md`。

## ACT小批量离线测试补充

`act_local_smoke_20261211_mps/`为LeRobot0.7.1官方ACTPolicy的本机MPS链路检查：V3显式未来块适配、8个训练窗口、batch2、40步、检查点重载与30次预热后推理计时。全部权重仅供烟雾测试，`smoke_only=true`、`deployment_ready=false`，不是完整ACT模型或实机抓取验收。详见`docs/act_local_smoke.md`。

`act_v1_full_30ep_20261211/`为后续全量ACT训练，已启动30轮、batch8、完整训练/验证遍历，正式初始化不续用烟雾测试权重。`progress.json`记录进行中状态，`result.json`只在全部轮次完成后产生；以验证归一化L1选优，留测和硬件隔离，所有检查点仍不可直接部署。详见`docs/act_training_v1.md`。

2026-12-12核实该ACT运行已停止，仅有25轮完整检查点，最后记录在第26轮；没有30轮完成记录。当前最佳为第25轮，完整验证MAE约4.02°，但首步仍差于保持基线。重载复核、视觉置换、误差尾部及边界分析见`act_v1_full_30ep_20261211/validation_review_20261212/report.md`，不要把旧进度文件中的training视为存活证据。

`act_v1_full_30ep_20261211/simulation_direction_20261212_v2/`保存MuJoCo六轴方向检查及第25轮预测动画。50组随机姿态FK对照和六轴理想伺服测试通过；验证集首步明显运动关节点中22.3%与示教反向。该结果使用名义URDF映射和真实记录对应的预测，不是自主闭环抓取或实物方向标定，不能转译为成功率。入口见`docs/act_simulation_direction.md`。

`act_v1_full_30ep_20261211/direction_causes_20261212/report.md`进一步分析反向原因：原始标签重建、预测起点偏移拆分、短历史速度对照、129窗口潜变量敏感性与原始画面复核。首步反向主要表现为起点偏差，远期还有趋势偏差；未将诊断中的起点对齐或速度外推接入策略，未训练或连接硬件。

`act_history_real_v1_20261212/`完成历史/残差ACT三轮微调，同一真实验证集首步MAE 1.423°→0.527°、反向22.26%→4.42%。`act_history_sim_v1_20261212/`及`act_history_sim_dagger_v1_20261212/`分别完成独立仿真域适配和纠正训练，各8轮。最终无专家接管的10个新种子验收4次成功、6次失败，物块真实自由刚体抬升保持、张爪下落对照通过；未连接实机。见`act_history_sim_dagger_v1_20261212/closed_loop_review/report.md`，该结果不是稳定抓取或实机验收。

`act_multisite_v2_20261212/`分析了上述六次失败，并实现新的几何视觉＋阶段ACT＋IK分层策略。新策略训练60轮按验证损失选择第59轮；冻结权重最终在x132～180mm、y±25mm区域49个网格点及30随机新位置79/79成功，原失败6/6通过回归。完整正向验证218次（含回归和不同扰动），不是218个独立新位置；详见`review/report.md`与`review/review.json`。旧端到端模型不因此视为达到相同水平，实机未验收。
