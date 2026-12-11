# GitHub模仿学习方案调研：当前100条教师双相机演示

调研日期：2026-12-11。依据官方仓库、源码和文档；在线main分支会变化，正式集成前需要锁定版本与commit。本报告没有运行这些方案的本项目对照实验，不把其他平台成绩视作本机械臂的成绩。

## 结论

**建议采用LeRobot的数据/训练接口，以ACT作为下一版成熟基准；保留修正时序后的当前小模型作对照。若历史信息能显著改善阶段判断，再优先对照Diffusion Policy。** SmolVLA预训练微调值得后续试验，但不是这批数据必然能成功的捷径；当前不优先迁移OpenPI。

选择依据是100条同任务演示、双USB相机、自定义六轴Feetech机构、M4 Pro/24GiB本机，以及已经发现的首步偏差和时间条件缺失，不是GitHub星数或模型大小。

## 当前问题与证据

本地来源：[30轮验证报告](../runs/bc_v1_train_30ep_20261211/validation_review/report.md)、`scripts/training/bc_model.py`、`docs/teacher_bc_v1.md`。

- 当前模型约47.7万参数，双路从零训练CNN＋MLP，已经预测16步轨迹，但只有单时刻输入，没有历史、速度或帧龄条件。它不是ACT或预训练机器人策略。
- 最佳验证检查点第4轮，未来参考MAE约4.54°，优于保持当前位置6.87°；但50ms首步2.04°差于保持1.24°，低运动量窗口也有不必要漂移。第30轮整体验证MSE较最佳差约12.1%。
- 肘部MAE约8.14°，且存在预测方向错误。这里是模型的教师未来参考预测误差，不是学生跟随误差，调PID不能把错误目标变成正确目标。
- 约18.6Hz源记录重采样到20Hz，验证中132个额外锚点复用同一组状态/图片，却有不同未来标签。帧龄没有进入输入，是应先隔离检验的因素，不是已经证实的唯一病因。
- 100条教师只读演示可继续用于派生参考轨迹监督，但没有实际发送的学生动作或学生反馈。教师画面/状态到学生部署画面/反馈的分布变化仍需验证。

## 候选方案

### 1. LeRobot＋ACT：优先建立成熟对照

- [LeRobot仓库](https://github.com/huggingface/lerobot)提供标准数据格式、训练工具和自定义Robot接口；ACT和Diffusion可共用这一框架。当前JSONL/NumPy派生数据不是LeRobotDataset，必须做语义明确的适配，不能只改路径。
- [ACT配置源码](https://github.com/huggingface/lerobot/blob/main/src/lerobot/policies/act/configuration_act.py)支持多相机，默认ResNet18/ImageNet视觉初始化、Transformer和CVAE；**预训练视觉骨干不等于已经会控制我们机械臂的策略**。
- [推理/损失实现](https://github.com/huggingface/lerobot/blob/main/src/lerobot/policies/act/modeling_act.py)包含动作队列、L1＋KL训练及可选时间集成。时间集成融合针对同一执行时刻的重叠预测，不等于传感器同步或电机伺服。
- 明确限制：当前源码强制`n_obs_steps=1`，不是把参数调成4就能得到多帧历史。默认`chunk_size=100`、`n_action_steps=100`不宜照搬到我们的20Hz闭环：队列未耗尽前不会重新查询策略。需要明确较短的实际执行段，或验证逐步重规划/集成的延迟。
- 相比现模型，价值是成熟的视觉/序列结构与可比较的工程实现，**不是首次引入动作分块**；我们已经有16步输出。更大模型仍可能过拟合。

### 2. Diffusion Policy：历史与多解动作的针对性候选

- [原作者仓库](https://github.com/real-stanford/diffusion_policy)用于方法与实验参考；其README以Linux/NVIDIA复现实验为主，并明确macOS环境不完整支持基准，因此不建议把原实验环境直接覆盖本机项目。
- 优先考虑[LeRobot的Diffusion实现](https://github.com/huggingface/lerobot/tree/main/src/lerobot/policies/diffusion)，以减少重复迁移数据管线。
- [当前配置源码](https://github.com/huggingface/lerobot/blob/main/src/lerobot/policies/diffusion/configuration_diffusion.py)原生支持观测历史，默认2步；支持多相机，当前默认同样有ImageNet ResNet18初始化。生成式轨迹建模适合作为动作多解问题的候选，但不能据此认定我们目前的误差就是多解导致。
- 默认预测64步、执行32步、DDPM训练时间步100；这些是源码默认，不是本项目推荐值。必须分别设定历史长度、未来时域、闭环重规划长度和去噪步数，测实际推理尾延迟。
- 优势假设：历史可能帮助区分正在抬升、下降、停止等阶段。代价是多次去噪的推理开销与调参；有历史也不会自动补回缺失时间信息或修复错配标签。

### 3. robomimic BC-RNN：用于检验“缺历史”假设

- [仓库](https://github.com/ARISE-Initiative/robomimic)及[BC配置源码](https://github.com/ARISE-Initiative/robomimic/blob/master/robomimic/config/bc_config.py)提供可开启的LSTM/GRU以及GMM等选项。RNN并非默认开启。
- 适合作为因果历史基准，检验同一瞬间画面/位置不足以区分阶段的假设；不能仅靠开启RNN解决不规则时间间隔。
- 对本项目再引入其独立数据格式/训练接口也有成本，故列为参考和备选，不同时维护两套主框架。也可以只在现有轻量模型中做严格受控的历史对照。

### 4. SmolVLA：后续预训练微调候选

- [官方说明](https://huggingface.co/blog/smolvla)与[LeRobot源码](https://github.com/huggingface/lerobot/tree/main/src/lerobot/policies/smolvla)：450M、机器人数据预训练、多相机/状态/语言条件，提供基础权重与微调方法。
- 相比ACT的ImageNet视觉初始化，它提供机器人策略预训练，可能有助于少样本任务；但官方SO100/SO101结果不是自定义六轴、教师只读数据直接迁移的保证。同为Feetech不代表关节顺序、零位、动作单位、几何和相机分布相同。
- 官方展示消费级硬件/Mac可用，不等于已经测过我们的M4 Pro/24GiB双相机训练。需先小批量测内存、算子支持、训练吞吐和实际推理延迟。

### 5. OpenPI：本轮不优先

[官方仓库README](https://github.com/Physical-Intelligence/openpi)给出的要求是NVIDIA GPU，推理显存>8GB、LoRA微调>22.5GB、全量微调>70GB，测试系统Ubuntu22.04且未支持其他系统。这里是OpenPI本身的要求，不泛指其他框架里的同名策略实现。24GiB苹果统一内存不能直接当成24GB CUDA显存套用。

就当前单任务100条数据而言，其平台迁移和训练成本高于先完成ACT/时序对照的价值，不建议现在为它租GPU。

## 换框架之前，必须保留的约束

1. **保持教师目标的干净语义**：可以从教师轨迹派生未来参考，不必把学生跟随误差当监督标签；但不能把它伪称成实际下发过的学生动作。学生反馈作为部署观测与错误目标标签是两回事。
2. **显式规定时间轴**：现标签从+50ms开始，不能误当常见格式中的同帧`action[t]`，也不能重复施加一步偏移。[原始ACT加载器](https://github.com/tonyzhaozh/act/blob/main/utils.py)甚至对真实数据使用了向前一帧的经验对齐；这说明时间语义重要，但这个固定偏移不能照抄给我们的采集链路。
3. **不要复制不适用的数据处理默认值**：原ACT示例还对全部episode计算归一化；本项目应继续坚持训练集独占统计、冻结80/10/10整episode划分，保留10条留测未参与调参。LeRobot适配也必须显式验证划分/统计来源。
4. **不能将拒绝窗口拼成连续时间序列**：多帧历史要从真实源时间构造，只用过去、不跨episode、不跨时间缺口或无效片段；未来标签插值与观测因果性分开验证。
5. **保留ID5独立处理**：这些策略不替我们保证跨零、计圈或绕线安全。现数据没有跨零示范，不能由模型离线误差推定跨零可执行。限位、速度/加速度、反馈超时及计圈必须在独立执行层验证，不自动解锁`verified=false`。

## 推荐实施顺序与验收

1. 先准备新版本数据：实测时间锚点/明确时间条件、统一双相机通道与参考坐标、保留完整来源。原100条演示和V2不覆盖，不急于重采全部。
2. 做LeRobot适配及离线一致性测试，核对每个观测时刻、每步目标时刻、单位、归一化、被拒绝片段与留测隔离。不将本机数据自动上传到Hub。
3. 独立环境锁定依赖，进行ACT小批量MPS训练/推理实测，再决定正式预算；保留原环境和30轮基线。
4. 在同样修正过的时间语义和同一划分上比较ACT与轻量历史/残差基线；若阶段混淆依旧突出，再跑Diffusion。不能把“换模型＋换数据”一次性收益全部归因于模型。
5. 重点比较50ms首步、低运动量漂移、肘部/夹爪、误差尾部、越界率、视觉对照与推理P95/P99延迟。多解生成策略的点对点MAE不是完整任务成绩，最终还需安全的闭环成功率试验。
6. 验证优于旧基线后冻结选择，再评估保留留测；在完成执行层验收之前，不将预测发给机械臂。

[LeRobot硬件指南](https://huggingface.co/docs/lerobot/hardware_guide)列有ACT的Apple Silicon/MPS训练场景，可支持“优先本机小试”的选择，但指南数值是数量级估计，不能替代本机测量。旧小CNN全量30轮约42分钟的耗时，不能外推成ACT、Diffusion或SmolVLA的训练时长。

**本轮范围：完成资料和源码调研；没有安装LeRobot、下载模型、转换数据、重新训练或连接机械臂。**
