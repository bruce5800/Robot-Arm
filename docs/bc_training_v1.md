# 第一版离线克隆学习训练

> 后续时间配对修正已增加`teacher_bc_v3`，见[V3说明](teacher_bc_v3_timing.md)。本页30轮结果及历史训练配置仍对应V2，未自动切换数据或启动下一轮训练。

## 已完成与未完成

2026-12-11已按用户明确请求应用第二轮学生范围，保留ID5独立绕线策略，并生成`datasets/teacher_bc_v2/`。训练入口为轻量**双相机CNN＋六维参考状态MLP、16步未来轨迹回归**基线，不是ACT/VLA，不下载预训练权重，也没有实机推理入口。

已完成真实数据加载、前反向、小样本检查，以及一次完整30轮本机MPS训练与验证复核。**当前模型存在首步误差、后段过拟合及超限预测，不建议直接部署。** 所有检查点仍标记`deployment_ready=false`；烟雾测试权重另标`smoke_only=true`，不与正式训练权重混淆。

### 首次30轮结果

运行目录：`runs/bc_v1_train_30ep_20261211/`，26,010步更新，耗时约41.7分钟。按预先指定的验证归一化MSE选择第4轮`best.pt`，不是默认用第30轮。验证集10条演示、1,731窗口，留测集未评估、机械臂未连接。

最佳模型未来参考MAE约4.54°，保持当前位置基线6.87°；但50ms未来步2.04°差于基线1.24°，13.46%的窗口至少含一处超出软件范围的预测。此处是模型参考轨迹预测误差，不是学生跟随误差或抓取成功率。详细逐轴、未来步、图像置换及时间配对诊断见`runs/bc_v1_train_30ep_20261211/validation_review/report.md`。

下一步优先做实际观测时间配对、历史状态/速度与残差增量预测的受控对照，而不是增加轮数或放宽安全范围。本轮未自动启动下一版训练。

## 已应用的学生标定

来源：`data/diagnostics/student_range/20261211_170102_c9e743f6df/`。应用前的完整配置保存在该目录的`config_applied_backup.json`。当前`configs/robot.local.json`的学生范围为：

| ID | 学生范围 |
| --- | --- |
| 1 | [1020, 3146] |
| 2 | [980, 3165] |
| 3 | [862, 3173] |
| 4 | [878, 3217] |
| 5 | 整圈模角域[0, 4095]＋独立计圈策略 |
| 6 | [2012, 3206] |

六轴`verified=false`。教师范围、双方零位、方向、比例及PID都没有改变。ID5净绕线/连续同方向一圈预算、270°预警、跨零计数、断档/歧义保护，以及必须人工解绕建立参考的声明均保留；`powered_cross_zero_execution_verified=false`，旧运动入口拒绝使能整圈模式。更新JSON没有写舵机EEPROM或连接硬件，**不等于已验证带电运动**。

## 第二版数据集与来源隔离

| 集合 | 源episode | V1窗口 | V2窗口 |
| --- | ---: | ---: | ---: |
| train | 80 | 13,385 | 13,869 |
| validation | 10 | 1,697 | 1,731 |
| test | 10 | 1,853 | 1,878 |
| 合计 | 100 | 16,935 | 17,478 |

V2沿用V1冻结的整episode清单及80/10/10划分，**不重新洗牌留测集**。仅替换派生数据的有效学生范围与ID5策略；100条原始episode及其旧机器人快照、V1派生目录均不覆盖。

转换时逐条确认原快照与这轮标定的基线完全一致，避免偷偷改变零位/映射。`source_robot_snapshot.json`保留旧快照，`robot_snapshot.json`记录有效新范围，`calibration/`保留标定报告、原始故障说明、样本、候选及应用备份，`provenance/`保留父数据集清单。所有来源与产物均有内容哈希。之后修改本机配置不会静默改变已导出数据集。

在18,799个候选窗口中，V2仍排除1,321个覆盖越界位置的窗口，涉及651个源位置样本。教师旧范围超限仍保留为拒绝原因：肘部519、腕俯仰109、夹爪23；新学生范围中肘部仍有16、腕俯仰9个超限样本，原因可能重叠，不能直接相加计算独立样本数。没有为回收它们而扩大未重新确认的教师范围，或把目标裁到边界。

ID5策略随有效机器人快照进入数据集及模型检查点，但它不是训练损失中的“物理刹车”。当前100条教师ID5轨迹没有跨零，继续使用其连续分支的原有标签。若后续源数据跨零，转换器会拒绝普通线性插值，须先实现并审查周期/展开角表示；不能把本数据集误称为已覆盖整圈抓取能力。

## 再现转换与核验

现有输出禁止覆盖。重新生成时换一个新目录；下例只用于再现本次V2，不要覆盖或删除已有V2：

```bash
cd "/Users/lizhuolun/Desktop/机械臂"
.venv/bin/python scripts/training/prepare_teacher_dataset.py \
  --output datasets/teacher_bc_v2_rebuild \
  --student-config configs/robot.local.json \
  --calibration-bundle data/diagnostics/student_range/20261211_170102_c9e743f6df \
  --split-source datasets/teacher_bc_v1

.venv/bin/python scripts/training/check_teacher_dataset.py \
  datasets/teacher_bc_v2 --decode-all-images
```

原采集资格、因果观测、时间网格、未来标签定义与相机变换仍见`docs/teacher_bc_v1.md`。输入是教师派生参考状态，**不是学生反馈**；目标是未来参考轨迹，不冒充已发送学生动作。

V2已独立核验全部17,478个窗口，最大标签数值差约`8.9e-16 rad`，实际引用的32,214张不同图像通过哈希/解码。归一化均值/标准差重新只用V2训练窗口计算，不借用验证或留测信息。

## 本机训练环境

```bash
.venv/bin/python -m pip install -r requirements-training.txt
```

已在本机Python3.12、macOS15.7.3 arm64安装并测试PyTorch2.15.0、NumPy2.5.5、OpenCV5.1.0.95。仅安装训练依赖，无预训练权重下载、数据上传或远端训练费用。`configs/training_environment.local.json`记录实测依赖与设备状态。

`--device auto`优先CUDA、再MPS、最后CPU，以运行进程实际可访问的设备为准。受限环境中MPS可能不可见，明确指定`--device mps`时不可用会报错而不静默改设备。本次批准的本机小样本检查实际使用MPS。MPS机制与设备检查方式见[PyTorch官方说明](https://docs.pytorch.org/docs/stable/notes/mps.html)，安装见[官方安装文档](https://pytorch.org/get-started/locally/)。

## 默认先做小样本检查

双击根目录`启动克隆训练检查.command`，或执行：

```bash
.venv/bin/python scripts/training/train_bc.py --mode overfit
```

默认从train中均匀选择8个窗口，200步反复拟合；验证、留测都不进入优化或选样。配置在`configs/bc_training_v1.json`，默认要求最终归一化MSE不超过初始的20%，检查点须能以`weights_only=True`重载并严格加载全部模型参数。重载机制见[PyTorch说明](https://docs.pytorch.org/docs/stable/notes/serialization.html)。

输出`runs/bc_v1_overfit_<时间戳_随机ID>/`包含选择清单、运行配置、损失记录、`result.json`及`overfit_smoke.pt`。这是加载/梯度/标签维度/拟合能力检查，**小样本损失低不能证明模型理解了视觉、具有泛化能力或能抓取成功**。

本次最终检查保存在`runs/bc_v1_overfit_ready_20261211/`：实际设备MPS，8样本/200步，归一化MSE从约0.97849降至0.003153，检查通过且检查点重载成功。验证/留测未参与此次拟合。对照V1，V2新增543个窗口，原有窗口未丢失，共有窗口的原始参考状态/未来标签逐项保持一致；只有训练集重算后的归一化统计量变化。

## 正式训练入口（已完成一次30轮运行）

```bash
.venv/bin/python scripts/training/train_bc.py \
  --mode train --epochs 30 --device auto
```

默认batch16、AdamW学习率`3e-4`、30轮，随机种子固定；GPU不承诺逐位可复现。两个相机编码器不共享权重，融合参考状态后输出`16×6`归一化未来关节参考值；没有伪造学生误差、输出目标裁剪或运动通信。

正式训练只加载train/validation，按验证集归一化MSE选`best.pt`。记录各轴角度MAE、首/末未来步误差，以及“保持当前参考位置”的对照误差，避免只看一个损失就宣称有效。训练脚本**不加载test做模型选择**，留测集须等架构/超参数选定后再单独评估。

输出为新的`runs/bc_v1_train_<时间戳_随机ID>/`，包括`history.json`、`run_config.json`、`best.pt`、最终摘要；中断/异常写`failed.json`，已保存最优检查点保留。输出目录已存在则拒绝覆盖。当前不支持训练恢复或实机推理，不要把`best.pt`直接接入舵机。

后续依次完成：全量正式训练→验证指标与保持不动对照→冻结模型后留测评估→视觉/状态部署坐标一致性→ID5实际跨零路径及独立安全执行层验收→有人监护的受限实机测试。
