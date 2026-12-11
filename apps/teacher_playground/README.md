# 教师端可视化（活动项目）

Python桥接只读教师端，Vite页面显示相对姿态。启动、端口、限制见 [教师端接入说明](教师端接入说明.md)。

项目根目录入口：
```bash
.venv/bin/python apps/teacher_playground/teacher_bridge.py --help
npm --prefix apps/teacher_playground run dev
```

上游Bambot/SO100浏览器项目保留在本目录，原始README已随整理前源码快照保留。旧Web Serial真机入口已在本项目禁用，不能套用上游“键盘同步驱动真机”的说明。
