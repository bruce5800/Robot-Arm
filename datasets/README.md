# 验证后的训练数据

存放原始示教的校验、格式转换结果和独立标记的合成仿真示教。保留转换配置、来源episode清单、哈希和整episode划分，实际数据默认不进入Git。

`teacher_bc_v1/`为首版教师未来轨迹监督数据：源数据只读、图像引用原始文件、16步未来标签、越界窗口不裁剪而排除。它不是已发送学生动作的数据集，也不包含模型权重。生成和读取见`docs/teacher_bc_v1.md`。

`teacher_bc_v2/`在不修改V1或100条原始episode的前提下，显式引入第二轮已应用的学生范围及ID5独立计圈策略，保留原80/10/10划分、原快照和标定证据。17,478个有效窗口，训练说明见`docs/bc_training_v1.md`。模型及小样本检查权重在`runs/`，不进入数据目录。

`teacher_bc_v3/`保留V2标定与划分，改为每条实际源观测就绪时刻只建立一个锚点，消除观测网格引入的重复配对；未来参考标签仍为+50～800ms。显式保留目标时刻、帧龄、源帧间隔及相机时间差；不是已曝光同步或已训练模型。见`docs/teacher_bc_v3_timing.md`。

`teacher_lerobot_v1/`为V3的原生LeRobotDataset v3适配，train/validation/test分开保存、共16,275窗口，无损图片嵌入Parquet。保留实际观测时间及每行显式未来块；`fps=20`不代表均匀观测。ACT必须使用本项目`ExplicitFutureACTDataset`，禁止默认相邻行动作拼接。转换/核验及小批量测试见`docs/act_local_smoke.md`。

`teacher_act_history_v1/`只为训练/验证行新增因果100/200ms速度及历史可用比例，图像仍读取原生LeRobot数据；未来教师参考不变，归一化只计算训练行。它不修改真实episode或已冻结划分。

`grasp_sim_v2/`是独立的MuJoCo双相机专家示教，32条训练、8条验证；`grasp_sim_v1/`保留了先前手上相机遮挡的诊断版本，未用于最终训练。`grasp_sim_dagger_v1/`保留V2并新增10条混合策略访问状态的专家纠正记录（包括失败），新行只监督首动作，不把策略未来冒充专家未来。上述均为合成数据，不归入真实教师成功记录。见`docs/act_history_closed_loop.md`。

`visual_goal_v2/`为新分层方案的80条合成训练、16条合成验证演示：保存因果本体/命令历史、由真实渲染RGB提取的几何估计、阶段和末端目标监督，不是原始RGB端到端关节格式。专家真值仅用于监督；评估输入没有真实物块位置。该格式只由`goal_act.py`读取，不能交给旧残差关节训练器。见`docs/visual_goal_act_v2.md`。
