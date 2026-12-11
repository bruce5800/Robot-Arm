# 实验运行输出

存放训练配置、指标、日志、检查点和可复现版本信息，实际运行输出默认不进入Git。

`bc_v1_overfit_*`是小样本加载/梯度/拟合与检查点验证，权重明确标记`smoke_only=true`，不能当作正式模型或部署策略。

`bc_v1_train_*`由显式`--mode train`创建，只使用训练/验证集，按验证误差保存`best.pt`。所有权重均标记`deployment_ready=false`，没有机械臂推理入口。

`bc_v1_train_30ep_20261211/`已完成30轮，验证选优为第4轮，训练耗时约41.7分钟。`validation_review/report.md`是最终分析，`validation_review/validation_analysis.json`及预测数组保留可复核数据；`validation_analysis/`为先前中间复算，最终解读以review为准。留测集未评估，当前不建议上机。

入口及限制见`docs/bc_training_v1.md`。

## ACT小批量离线测试补充

`act_local_smoke_20261211_mps/`为LeRobot0.7.1官方ACTPolicy的本机MPS链路检查：V3显式未来块适配、8个训练窗口、batch2、40步、检查点重载与30次预热后推理计时。全部权重仅供烟雾测试，`smoke_only=true`、`deployment_ready=false`，不是完整ACT模型或实机抓取验收。详见`docs/act_local_smoke.md`。

`act_v1_full_30ep_20261211/`为后续全量ACT训练，已启动30轮、batch8、完整训练/验证遍历，正式初始化不续用烟雾测试权重。`progress.json`记录进行中状态，`result.json`只在全部轮次完成后产生；以验证归一化L1选优，留测和硬件隔离，所有检查点仍不可直接部署。详见`docs/act_training_v1.md`。
