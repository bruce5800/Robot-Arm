# ACT仿真方向测试

入口：`scripts/simulation/act_direction_sim.py`。使用当前仓库的
`apps/student_playground/public/URDF/genkiarm.urdf` 和 STL 构建 MuJoCo 场景，
不打开串口、相机或学生桥接，不更新权重、PID和机械臂配置。

## 运行

```bash
.venv-act/bin/python -m pip install -r requirements-simulation.txt
.venv-act/bin/python scripts/simulation/act_direction_sim.py \
  --run runs/act_v1_full_30ep_20261211 \
  --output runs/act_v1_full_30ep_20261211/simulation_direction_new

# 无图形上下文时只检查数值；输出目录必须不存在
.venv-act/bin/python scripts/simulation/act_direction_sim.py \
  --output /tmp/act_direction_numeric_new --no-render

.venv-act/bin/python -m unittest discover -s tests/unit -p 'test_act_direction_sim.py' -v
```

依赖添加到原有 `.venv-act`，单独固定 MuJoCo 3.4.0，不覆盖原始训练依赖锁。
macOS 的离屏渲染需要可用的系统图形上下文；受限沙箱内可能报
`invalid CoreGraphics connection`，数值检查不依赖图形上下文。

## 映射与验证范围

模型输出已经是教师方向/比例转换后的学生参考角，不能再应用一遍教师方向。
配置位于 `configs/simulation_direction_v1.json`：

```text
student_raw = student_zero + reference_rad × 4096 / (2π)
q_urdf = urdf_sign × (student_raw − encoder_neutral_ticks) × 2π/4096 + urdf_offset_rad
```

2048中位、各轴正号目前是名义映射；软件参考零位与URDF零角不同。
脚本使用训练时冻结的标定快照，不采用当前硬件配置的 `verified` 字段证明方向。
此前人工调整的浏览器显示映射保存在 localStorage，此处没有读到，
所以完整的实物零位、全部轴方向、真实TCP仍未验证。

程序先以50组随机姿态比对独立NumPy正运动学和MuJoCo，
然后六轴分别做+5°的理想伺服响应测试，并检查已知肩/肘增大下压方向和夹爪指尖间距。
动力学使用示意质量、惯量和伺服增益，零重力、关闭接触，**不能用于选择实体PID或估计承重能力**。
ID5在本测试仅做±5°方向探针；它没有替代实机独立计圈保护。
URDF的标称角限不钳制显示，避免掩盖预测偏差；实际标定范围未修改。

## 预测回放与输出

加载并校验 `best.json` 指向的检查点、预测缓存和数据来源哈希，
回放与该检查点对应的完整验证集预测；不执行训练或采样留测集。
本次使用此前已严格重载验证过的第25轮预测缓存。

- `axis_probes.gif`：基准姿态与六轴±5°逐轴对照。
- `good_forecast.gif`：有明显运动的样本中，平均误差最小的预测。
- `worst_forecast.gif`：平均误差最大的预测。
- `result.json`：来源、映射检查、方向统计和所选样本。
- `scene.xml`、`camera.json`、`simulation_source.py`：可复核场景、相机和脚本快照。
- `report.md`：数值结果、局限和动画。

动画蓝色为教师未来参考、橙色为ACT预测；每段固定一个真实观测，
展示未来0.8秒，放慢并倒放便于观察。画面使用固定共同取景，包含所有回放姿态。
反向比例按各预测时刻相对当前姿态的变化比较，教师变化至少1°才纳入。
这不是经过匹配相机、反馈和接触动力学的自主闭环抓取，比例也不是抓取失败率；
多个有效路线可能与某一示教不同向。

本次结果见
[2026-12-12仿真报告](../runs/act_v1_full_30ep_20261211/simulation_direction_20261212_v2/report.md)。
