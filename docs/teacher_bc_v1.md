# 首版教师轨迹克隆数据集

> 后续已按第二轮学生标定生成`teacher_bc_v2`，并增加离线BC训练入口和真实数据小样本检查，见`docs/bc_training_v1.md`。本页保留V1数据语义与首次导出记录，V1目录不覆盖。

## 当前边界

入口 `scripts/training/prepare_teacher_dataset.py` 将成功的schema2教师只读演示转成离线派生监督数据；`teacher_dataset.py` 提供可直接供map-style训练加载器使用的NumPy读取器。**这不是已发送学生动作的数据集，不是已训练模型，也不代表学生端已完成部署验收。**

V1生成时只准备和检查数据；后续已安装PyTorch、完成小样本检查及一次30轮正式训练，但未执行实机动作或留测评估。原始episode和V1目录保持不变；后续学生范围的明确应用与V2来源记录另见训练说明。

### 本次导出验收（2026-12-11）

| 集合 | 源episode | 保留16步窗口 |
| --- | ---: | ---: |
| train | 80 | 13,385 |
| validation | 10 | 1,697 |
| test | 10 | 1,853 |
| 合计 | 100 | 16,935 |

18,799个候选窗口中，1,864个因覆盖越界位置而排除；涉及44条源演示、941个不同源样本（肘部之外也有少量腕部/夹爪配置范围问题）。所有100条演示仍有有效窗口，并未删除整条演示。1条partial及2条discarded未导入。

独立核验重算全部16,935个标签窗口，最大数值差约`8.9e-16 rad`；派生窗口引用的31,213张不同图像全部通过哈希/解码。原始100条中全部37,863张图像也已在转换时完整解码。相机派生变换后的取景预览保存在`data/diagnostics/2026-12-11/bc_readiness/derived_dataset_preview.jpg`。

## 生成

当前转换入口已默认采用V3实际观测锚点，需显式提供父划分与标定证据，见[V3时间配对说明](teacher_bc_v3_timing.md)。下列显式V1参数仅用于复现本页历史规则，输出已存在时会拒绝覆盖。

```bash
cd "/Users/lizhuolun/Desktop/机械臂"
.venv/bin/python scripts/training/prepare_teacher_dataset.py \
  --config configs/teacher_bc_v1.json --output datasets/teacher_bc_v1
```

默认源目录 `data/demonstrations/`，输出 `datasets/teacher_bc_v1/`，配置 `configs/teacher_bc_v1.json`。若输出已存在，程序拒绝覆盖；补采或修改转换规则时须指定新版本目录，例如 `--output datasets/teacher_bc_v2`。

本机已有NumPy/OpenCV；新环境需先安装`requirements-training-data.txt`（只安装离线数据依赖，不含PyTorch）。未安装这些可选依赖时，对应转换测试会跳过，而不是访问硬件或阻止基础串口工具测试。

只接受同一任务、完整、成功标记、非诊断的真实教师只读演示。不接收模拟、失败、partial或discarded。读取已有离线校验器后，额外完整解码图像、检查设备身份、记录内容哈希；机器人快照不一致时停止，不静默混合标定。

## 观测与未来标签

- **采样锚点**：从首条记录的`prepared_ns`开始，每50ms一个锚点。源记录实测约18.6Hz；20Hz只是转换网格，不是伪称硬件采集达到了20Hz。
- **因果观测**：只取锚点之前最近一条已准备好的源记录，绝不对输入关节位置做使用未来信息的插值。图像到达时刻也必须不晚于锚点。
- **预测目标**：`+50ms、+100ms、…、+800ms`的16步教师实测轨迹，经时间戳线性插值得到。全部为严格正偏移，不把同帧状态复制为同帧动作。
- **来源角色**：输入状态仍是教师实测位置经标定映射的参考值，不冒充学生反馈；标签是人为定义的未来参考目标，不冒充已发送命令。

设教师读数为`t`，教师/学生零位为`t0/s0`，标定方向/比例为`d/k`，则模型坐标是：

```text
reference_rad = d * k * (t - t0) * 2π / 4096
student_goal_ticks = s0 + reference_rad * 4096 / 2π
```

六维顺序始终为ID1–6；夹爪也保留编码器等效弧度，不把它误称为开口米数。第二条公式只是标定数学关系，**不是已验收的部署命令**。未来执行还需要反馈新鲜度、初始状态、限位、速度/加速度、通信看门狗及停止流程，不能把模型预测直接送入串口。

不需要把学生跟随误差当作目标标签。但推理时若使用学生实测状态，必须转换到同一模型坐标；教师参考状态与学生实测状态之间的分布差异，不能只靠离线训练损失或PID承诺已经消除。

## 超范围与缺口：拒绝窗口，不裁剪

同时检查源教师配置范围和标定后的学生配置范围。只要当前观测至最后一个未来目标之间的**任何源样本**越界，整个16步训练窗口就被排除。不能仅检查16个插值点，否则可能跳过中间的无效位置。

- 不放宽限位，不把越界目标压到边界上。
- 不跨被拒绝片段拼接动作、不跨episode取未来、不复制最后一帧补齐目标。
- 时间戳不递增则报错；跨超过120ms的源时间缺口的窗口被排除。
- 锚点处状态帧龄超过100ms、图像帧龄超过150ms、两路到达时间差超过100ms，也排除窗口。

`quality_report.json`给出每条源episode的越界样本索引、具体关节原因、候选/保留窗口数、拒绝窗口原因。多个窗口可能覆盖同一个越界源样本，不能把两种数量混为一谈。整条源记录仍完整保留；训练集中的一条episode可能只剩若干不连续的有效窗口。

## 相机通道：只在派生读取时变换

根据2026-12-11离线画面抽查，当前源数据中的相机角色与名称相反。转换配置显式声明：

| 训练输出 | 原始通道 | 派生旋转 | 设备唯一ID |
| --- | --- | --- | --- |
| workspace（手外） | wrist | 顺时针180° | `0x11100001e450209` |
| wrist（手上） | workspace | 0° | `0x11200000c456320` |

通过设备ID检查身份，不依赖可能改变的索引。原图不旋转、不覆盖；读取时统一变换为RGB、`CHW`、192×256、float32的`[0,1]`。**部署之前仍须核对实际画面、装配与通道，不把离线推断视为新的硬件标定认证。**

## 划分与归一化

先冻结符合条件的episode清单，再按episode ID时间顺序做80%/10%/10%划分，最后才生成窗口；100条对应80条训练、10条验证、10条留测。不会把同一条演示的相邻帧分进不同集合。

归一化均值/标准差只用**训练集保留窗口**计算：状态和目标分别统计，标准差下限0.01rad。验证与留测不参与统计。时间顺序留后段作验证/留测比随机拆帧严格，但这些演示仍来自同一天/同一配置，不能代表跨天、换光照或换物体泛化。

验证集用于调参和选择模型。留测集在选择完模型之后再做一次离线评估，不反复据其结果调参；数据总量按源episode统计，有效训练量另看窗口数。

## 输出与读取

```text
datasets/teacher_bc_v1/
  dataset.json              # 语义、转换配置、来源与输出哈希、未来偏移
  split_episodes.json        # 冻结的整episode划分
  train.jsonl               # 每行一个观测＋16步未来参考目标
  validation.jsonl
  test.jsonl
  normalization.json        # 仅train统计量
  quality_report.json       # 每条演示的拒绝/保留原因
  robot_snapshot.json       # 源标定快照，不作为硬件解锁配置
```

图像用**相对源文件引用**保存，不复制1.4GB原图。数据集与原始episode须一起保留；只拷贝派生目录不能完整移植。索引与来源快照均保存SHA256；读取图像也校验哈希，来源变化时停止，不静默混入不同数据。

```python
import sys
sys.path.insert(0, 'scripts/training')
from teacher_dataset import TeacherTrajectoryDataset

train = TeacherTrajectoryDataset('datasets/teacher_bc_v1', split='train')
sample = train[0]
# sample['observation.images.workspace']: (3, 192, 256), RGB [0,1]
# sample['observation.images.wrist']:     (3, 192, 256), RGB [0,1]
# sample['observation.reference_state']: (6,), normalized teacher-derived reference
# sample['action']:                      (16, 6), normalized future trajectory
goals_rad = train.denormalize_action(sample['action'])
```

当前输出是项目内的NumPy/JSONL格式，**尚不是LeRobotDataset/ACT的现成格式**。不能仅改目录名就直接调用LeRobot训练。现已提供适配此格式的轻量双相机CNN轨迹BC基线，见`docs/bc_training_v1.md`；先完成小样本检查，再进行正式训练，最后才考虑独立安全执行层。

## 离线测试

```bash
.venv/bin/python scripts/run_tests.py
.venv/bin/python scripts/check_repo.py
.venv/bin/python scripts/training/check_teacher_dataset.py --decode-all-images
```

测试覆盖因果观测、未来目标时间、插值、映射、无跨episode泄漏、训练集独占归一化、越界/时间缺口拒绝、通道旋转、图像完整性及原始数据不变性，不访问硬件。

`check_teacher_dataset.py`独立重算每个窗口的未来插值与坐标，检查因果性、越界/时间缺口、原始/派生文件哈希、训练集归一化；可选`--decode-all-images`核验派生窗口实际引用的所有图像。它只证明离线数据构造符合声明，不能替代模型训练与实机评估。
