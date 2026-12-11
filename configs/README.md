# 配置约定

- `robot.local.json`：原six_axis_follow.json原样迁入；真实串口、六轴零位、方向与安全范围。被.gitignore忽略；修改前做备份，不能被example覆盖。
- `robot.example.json`：未标定、默认禁止运动的分享模板。复制后必须逐轴验证；不会自动替代本机配置。
- `hardware_state.last_observed.json`：日志推导的历史观察，不是控制配置或实时读回，不自动写入硬件。
- `cameras.local.json`：record_teacher.py读取的双相机配置，包含workspace/wrist、原生USB唯一ID、索引及旋转；本机配置不进入Git。
- `collection_environment.local.json`：本次相机依赖的已测试版本。
- `teacher_bc_v1.json`：离线教师未来轨迹转换规则、派生相机通道/旋转、时间网格和窗口边界政策；不是硬件运动或限位配置。
- `bc_training_v1.json`：离线双相机CNN未来轨迹BC基线；默认只做8样本/200步过拟合检查，数据指向`teacher_bc_v2`。不是ACT/VLA或硬件控制配置。
- `training_environment.local.json`：本机已测试训练依赖和实际运行设备记录；不会让其他机器跳过环境检测。
- `cameras.example.json` / `collection.example.json`：后续采集器设计草案，当前无程序消费它们，不能凭模板声明已有录制能力。

真实配置依然由六轴脚本与学生桥接的 `--config` 选择。教师桥接端口仍通过 `--port` 提供。P增益在舵机内，不在robot.local.json；不要把历史P记录误认为程序会自动应用。
