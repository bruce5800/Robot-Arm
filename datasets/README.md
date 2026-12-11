# 验证后的训练数据

存放原始示教的校验与格式转换结果。保留转换配置、来源episode清单、哈希和整episode划分，实际数据默认不进入Git。

`teacher_bc_v1/`为首版教师未来轨迹监督数据：源数据只读、图像引用原始文件、16步未来标签、越界窗口不裁剪而排除。它不是已发送学生动作的数据集，也不包含模型权重。生成和读取见`docs/teacher_bc_v1.md`。

`teacher_bc_v2/`在不修改V1或100条原始episode的前提下，显式引入第二轮已应用的学生范围及ID5独立计圈策略，保留原80/10/10划分、原快照和标定证据。17,478个有效窗口，训练说明见`docs/bc_training_v1.md`。模型及小样本检查权重在`runs/`，不进入数据目录。

`teacher_bc_v3/`保留V2标定与划分，改为每条实际源观测就绪时刻只建立一个锚点，消除观测网格引入的重复配对；未来参考标签仍为+50～800ms。显式保留目标时刻、帧龄、源帧间隔及相机时间差；不是已曝光同步或已训练模型。见`docs/teacher_bc_v3_timing.md`。

`teacher_lerobot_v1/`为V3的原生LeRobotDataset v3适配，train/validation/test分开保存、共16,275窗口，无损图片嵌入Parquet。保留实际观测时间及每行显式未来块；`fps=20`不代表均匀观测。ACT必须使用本项目`ExplicitFutureACTDataset`，禁止默认相邻行动作拼接。转换/核验及小批量测试见`docs/act_local_smoke.md`。
