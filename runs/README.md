# 实验运行输出

存放训练配置、指标、日志、检查点和可复现版本信息，实际运行输出默认不进入Git。

`bc_v1_overfit_*`是小样本加载/梯度/拟合与检查点验证，权重明确标记`smoke_only=true`，不能当作正式模型或部署策略。

`bc_v1_train_*`由显式`--mode train`创建，只使用训练/验证集，按验证误差保存`best.pt`；本轮尚未启动全量训练。所有权重均标记`deployment_ready=false`，没有机械臂推理入口。

入口及限制见`docs/bc_training_v1.md`。
