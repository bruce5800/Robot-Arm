# 学生端可视化与受限单轴控制（活动项目）

默认只读，明确解锁后才允许单轴运动。启动与安全流程见 [学生端使用说明](学生端使用说明.md)。

项目根目录入口：
```bash
.venv/bin/python apps/student_playground/student_bridge.py --help
npm --prefix apps/student_playground run dev
```

默认配置位于 `configs/robot.local.json`。离线测试已迁到 `tests/unit/test_student_bridge.py`，统一运行 `scripts/run_tests.py`；不要启动真实桥接器来跑单元测试。原上游README已保存在整理前快照中。
