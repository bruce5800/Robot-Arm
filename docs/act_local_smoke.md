# LeRobot教师数据适配与本机ACT离线测试

## 数据与时间语义

输入是`teacher_bc_v3`，不是学生反馈/已发送动作。适配入口为`lerobot_teacher_adapter.py`，输出`datasets/teacher_lerobot_v1/`，按冻结的train/validation/test分别保存原生LeRobotDataset v3数据；仅本地保存，不推送Hub。

- 两路图像保持V3已声明的通道、旋转及192×256尺寸，用无损PNG嵌入Parquet，不用MP4重采样不规则观测。
- 使用官方`save_episode(episode_data=...)`批量接口写入真实观测相对时间，而非`add_frame()`自动生成的`frame_index/fps`。原生`timestamp`为float32秒，同时保存int64的实际`anchor_ns`和16个`target_times_ns`，精确时间以纳秒列为准。
- `fps=20`只表示未来标签的名义间距；不代表观测均匀20Hz。保留源episode及源帧索引，没有把被拒绝的片段拼成连续50ms轨迹。
- 原生`action`是该窗口+50ms的六维未来参考；额外`supervision.future_reference`保存该窗口自己的`16×6`未来目标。
- **ACT必须使用`ExplicitFutureACTDataset`适配器，`delta_timestamps=None`**。不能直接使用通用`lerobot-train`默认的按相邻行采样动作块，否则会重新引入时间错误或跨无效片段。该限制在适配清单中显式标记。
- 单独保留来源manifest、训练集归一化、机器人快照和冻结划分；所有文件有内容哈希。训练状态/动作统计只取V3训练窗口，RGB采用固定ImageNet均值/标准差，不用验证/留测统计。

真实数据构造没有恢复相机曝光时刻，也没有加入速度或历史；ACT当前实现仍是单时刻观测。ID5原有独立计圈/跨零保护和未验收状态不变。

## 独立环境

原`.venv`保留，不在其中安装LeRobot。新环境为`.venv-act`，固定LeRobot **0.7.1**（本次PyPI查询可用版本），不采用未发布main代码。仅安装数据/ACT依赖，不安装实机硬件extra。

```bash
.venv/bin/python -m venv .venv-act
.venv-act/bin/python -m pip install -r requirements-act.txt
# 显式联网下载官方ImageNet ResNet18；只下载权重，不上传演示
.venv-act/bin/python scripts/training/cache_act_backbone.py
```

适配、检查和训练脚本强制Hub/datasets离线模式，本地缓存位于`.cache-act/`。预训练骨干必须先显式缓存；训练脚本不在缺缓存时静默改用随机视觉权重。

本次实际解析安装：Python3.12、LeRobot0.7.1、PyTorch2.15.0、torchvision0.29.2、NumPy2.5.5、datasets5.2.0、PyArrow26.0.1。`pip check`通过，完整本机依赖快照为`requirements-act-lock.txt`。ResNet18复用了本机已有官方缓存，复制到独立缓存后核对SHA256为`f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec`，本次没有额外下载该权重。

原生数据集集成测试在该环境6项通过，包括55ms不规则观测间隔和中间无效位置导致的窗口缺口。macOS导入OpenCV/PyAV及系统FFmpeg时出现重复AVFoundation类的第三方警告；没有删除/重命名动态库来隐藏警告，图片格式离线转换/测试继续通过。该环境不用于打开摄像头，原采集环境不受影响。

## 数据转换与逐行核验

```bash
.venv-act/bin/python scripts/training/lerobot_teacher_adapter.py
.venv-act/bin/python scripts/training/check_lerobot_adapter.py --all-images
.venv-act/bin/python -m unittest tests.unit.test_lerobot_adapter -v
```

已有输出拒绝覆盖，复现时使用`--output`指定新目录，并相应修改核验/训练的`--dataset`路径。

核验器逐行对照V3的状态、完整未来块、首步、纳秒时间、源索引和实际相对时间；`--all-images`还逐张核对解码像素。转换/核验可读取test以证明数据构造一致，但不对test进行模型推理、选优或训练。

## 有界小批量训练与推理测试

```bash
.venv-act/bin/python scripts/training/test_act_local.py \
  --output runs/act_local_smoke_20261211
```

配置`configs/act_local_smoke.json`：MPS、8个训练窗口、batch2、40步更新；8个验证窗口只做小范围诊断，留测禁止加载。模型使用官方ACTPolicy、ResNet18/ImageNet视觉初始化、默认Transformer尺寸和CVAE，预测16步，`n_action_steps=1`，不是缩小Transformer来冒充标准ACT速度。

测试记录：

- 每步L1、KL、总loss和梯度范数，检查有限梯度与参数实际更新；小样本拟合指标不作为任务成功证明。
- 检查点保存后严格重载，比较同一观测的输出一致性。检查点额外标`smoke_only=true`、`deployment_ready=false`，保留归一化与机器人快照。
- 推理输入只有当前双相机和参考状态，不含未来目标；8次预热后重复30次batch1单步重规划，分别计时纯模型和本地图像解码＋预处理＋推理＋反归一化。
- MPS同步计时，中位数/P95/P99分开记录。延迟不含真实相机曝光、串口、执行器；不等于机械臂闭环周期。
- 不连接机械臂、不改PID/限位/ID5策略、不启动全量训练；小验证集结果不能与旧30轮全验证结果直接作公平优劣比较。

官方参考：[ACT](https://huggingface.co/docs/lerobot/act)、[LeRobotDataset](https://huggingface.co/docs/lerobot/lerobot-dataset-v3)、[固定版本源码](https://github.com/huggingface/lerobot/tree/v0.7.1)。本项目的实际兼容性和速度以运行产物为准。

## 2026-12-11实际验收结果

### 全量数据适配

| 集合 | 演示数 | 窗口数 | 核对的双相机图像引用 |
| --- | ---: | ---: | ---: |
| train | 80 | 12,919 | 25,838 |
| validation | 10 | 1,609 | 3,218 |
| test（仅数据核验） | 10 | 1,747 | 3,494 |
| 合计 | 100 | 16,275 | 32,550 |

原生数据约2.0GiB。全部数值行和图片像素对照通过，纳秒时间保持int64精确一致；未来参考按float32存储，最大量化差约`1.192e-7 rad`，不是额外时间偏移。图像引用数不等于不同源图片数：同一相机图片可能被不同实测关节记录合法复用。

### 本机ACT小批量测试

运行目录：`runs/act_local_smoke_20261211_mps/`，详细数据见`run_config.json`、`history.json`和`result.json`。

| 项目 | 实测 |
| --- | --- |
| 设备 / 参数量 | M4 Pro MPS / 51,554,182 |
| 小批量更新 | 8个训练窗口，batch2，40步；梯度有限、参数确实更新 |
| 核心测试循环耗时 | 10.25s，不含安装、数据转换、初次模块导入和模型初始化 |
| 单步训练耗时中位数 / P95 | 65.68 / 67.73ms，训练样本已在内存 |
| 首次训练步 | 3.86s，包含冷启动/编译开销，不能据热身结果忽略启动代价 |
| 纯模型batch1推理中位数 / P95 / P99 | 7.91 / 8.09 / 8.32ms |
| 本地解码至反归一化中位数 / P95 / P99 | 13.01 / 14.14 / 14.74ms |
| 内存 | 进程峰值RSS约2.91GiB；释放优化器/重载模型后MPS驱动分配约1.35GiB（不是GPU峰值，不能与RSS直接相加） |
| 保存与重载 | 官方safetensors检查点保存成功，严格加载后输出一致 |

推理为8次预热之后的30次测量，`n_action_steps=1`，每次确实重新查询模型，不是只弹出预先生成的动作队列。这是小规模、已预热的本机基准，不是硬实时保证或实机端到端周期。

训练8窗口的未来参考MAE从20.99°降到4.07°，但其保持当前位置基线为3.62°；8个验证窗口MAE11.51°，保持基线7.50°。**小批量链路跑通，不代表任务学习完成**，不能拿该结果与旧CNN在完整验证集上的成绩直接比较或选择模型。

本机有继续进行ACT训练试验的基础，当前不必因模型大小立即租GPU。正式预算仍应先测实际数据加载、batch4/8与完整验证；不能仅把缓存8窗口的单步速度线性外推成全量训练时长。

### 产物与边界

`data/diagnostics/2026-12-11/lerobot_act_v1/`保留原生格式全量对照、依赖安装/测试记录及原数据保护证据。检查点`checkpoint/LOCAL_OFFLINE_ONLY.json`明确保留`smoke_only=true`、`deployment_ready=false`、原标定和ID5未验收声明。

没有进行完整ACT训练、完整验证选优、留测模型评估或实机推理；没有改PID、限位或绕线策略。原`.venv`、100条原始演示、V1/V2/V3和旧30轮结果保持不变。
