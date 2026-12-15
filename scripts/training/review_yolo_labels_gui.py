#!/usr/bin/env python3
"""Ultra-fast local Tkinter YOLO bounding-box review & correction GUI.

Shortcuts:
  Space / Right / d : Save & Next image
  Left / a          : Previous image
  1..7              : Set active class (or re-label selected box immediately!)
  Left-click box    : Select box
  Left-drag         : Draw new box with active class
  Right-click box   : Instant delete box
  Backspace / x     : Delete selected box
"""
from __future__ import annotations

import argparse
from pathlib import Path
import tkinter as tk
from tkinter import messagebox

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CLASSES = [
    ("red_cube", "1: 红小方块", "#ef4444", (40, 40, 240)),
    ("red_cylinder", "2: 红圆柱", "#f97316", (20, 115, 250)),
    ("yellow_cube", "3: 黄小方块", "#eab308", (0, 220, 240)),
    ("brown_cube", "4: 棕小方块", "#a8a29e", (140, 150, 170)),
    ("blue_cube", "5: 蓝大方块", "#38bdf8", (245, 190, 50)),
    ("blue_bar", "6: 蓝长方体", "#0284c7", (220, 130, 10)),
    ("tray", "7: 花纹托盘", "#d946ef", (240, 40, 220)),
]


class YOLOReviewApp:
    def __init__(self, root: tk.Tk, dataset_dir: Path):
        self.root = root
        self.dataset_dir = Path(dataset_dir).resolve()
        self.root.title("YOLO 7类标注极速核对工具（Space下一张 | 1-7改类 | 右键删框 | 拖拽画框）")
        self.root.geometry("1160x720")
        self.root.configure(bg="#111827")

        self.items: list[tuple[Path, Path]] = []
        for split in ("train", "val"):
            img_dir = self.dataset_dir / "images" / split
            lbl_dir = self.dataset_dir / "labels" / split
            for p in sorted(img_dir.glob("*.jpg")):
                self.items.append((p, lbl_dir / f"{p.stem}.txt"))
        if not self.items:
            raise RuntimeError(f"未找到图片: {self.dataset_dir}")

        self.idx = 0
        self.active_cls = 0
        self.boxes: list[list[float]] = []  # [cls_id, cx, cy, bw, bh]
        self.selected_box: int | None = None
        self.drag_start: tuple[int, int] | None = None
        self.drag_cur: tuple[int, int] | None = None
        self._photo = None
        self._img_bgr: np.ndarray | None = None
        self._disp_rect = (0, 0, 640, 480)  # ox, oy, dw, dh

        self._build_ui()
        self._bind_keys()
        self._load_index(0)

    def _build_ui(self):
        top = tk.Frame(self.root, bg="#1f2937", padx=12, pady=8)
        top.pack(fill=tk.X)
        self.lbl_prog = tk.Label(top, text="", fg="#f9fafb", bg="#1f2937", font=("PingFang SC", 14, "bold"))
        self.lbl_prog.pack(side=tk.LEFT)
        tk.Label(
            top,
            text="Space/→ 下一张 | ← 上一张 | 点击选框+按1~7改类 | 右键删框 | 拖拽画新框",
            fg="#fde68a",
            bg="#1f2937",
            font=("PingFang SC", 11),
        ).pack(side=tk.RIGHT)

        main = tk.Frame(self.root, bg="#111827", padx=10, pady=8)
        main.pack(fill=tk.BOTH, expand=True)

        self.canvas = tk.Canvas(main, bg="#030712", highlightthickness=0, cursor="crosshair")
        self.canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10))
        self.canvas.bind("<Button-1>", self._on_left_down)
        self.canvas.bind("<B1-Motion>", self._on_left_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_left_up)
        self.canvas.bind("<Button-2>", self._on_right_click)
        self.canvas.bind("<Button-3>", self._on_right_click)
        self.canvas.bind("<Configure>", lambda e: self._render())

        right = tk.Frame(main, bg="#1f2937", width=260, padx=12, pady=10)
        right.pack(side=tk.RIGHT, fill=tk.Y)
        right.pack_propagate(False)

        tk.Label(right, text="当前绘制/改标类别 (1~7)", fg="#f3f4f6", bg="#1f2937", font=("PingFang SC", 12, "bold")).pack(
            anchor=tk.W, pady=(0, 6)
        )
        self.cls_btns: list[tk.Button] = []
        for cid, (_, zh, hex_col, _) in enumerate(CLASSES):
            b = tk.Button(
                right,
                text=zh,
                bg=hex_col,
                fg="#111827",
                font=("PingFang SC", 11, "bold"),
                relief=tk.FLAT,
                pady=5,
                command=lambda c=cid: self._set_class(c),
            )
            b.pack(fill=tk.X, pady=3)
            self.cls_btns.append(b)

        tk.Label(right, text="快捷操作", fg="#f3f4f6", bg="#1f2937", font=("PingFang SC", 12, "bold")).pack(
            anchor=tk.W, pady=(14, 6)
        )
        tk.Button(
            right,
            text="下一张并保存 (Space)",
            bg="#10b981",
            fg="#111827",
            font=("PingFang SC", 12, "bold"),
            relief=tk.FLAT,
            pady=8,
            command=self._next,
        ).pack(fill=tk.X, pady=3)
        tk.Button(
            right,
            text="上一张 (←)",
            bg="#6b7280",
            fg="#111827",
            font=("PingFang SC", 11, "bold"),
            relief=tk.FLAT,
            pady=6,
            command=self._prev,
        ).pack(fill=tk.X, pady=3)
        tk.Button(
            right,
            text="删除选中框 (X / Delete)",
            bg="#f59e0b",
            fg="#111827",
            font=("PingFang SC", 11, "bold"),
            relief=tk.FLAT,
            pady=6,
            command=self._delete_selected,
        ).pack(fill=tk.X, pady=3)
        tk.Button(
            right,
            text="清空当前图全部框",
            bg="#dc2626",
            fg="#b91c1c",
            font=("PingFang SC", 11, "bold"),
            relief=tk.FLAT,
            pady=6,
            command=self._clear_all,
        ).pack(fill=tk.X, pady=3)

        self.lbl_info = tk.Label(
            right,
            text="",
            fg="#93c5fd",
            bg="#111827",
            font=("PingFang SC", 10),
            justify=tk.LEFT,
            wraplength=230,
            padx=8,
            pady=8,
        )
        self.lbl_info.pack(fill=tk.X, pady=(14, 0))
        self._highlight_cls()

    def _bind_keys(self):
        self.root.bind("<space>", lambda e: self._next())
        self.root.bind("<Right>", lambda e: self._next())
        self.root.bind("d", lambda e: self._next())
        self.root.bind("<Left>", lambda e: self._prev())
        self.root.bind("a", lambda e: self._prev())
        self.root.bind("<BackSpace>", lambda e: self._delete_selected())
        self.root.bind("<Delete>", lambda e: self._delete_selected())
        self.root.bind("x", lambda e: self._delete_selected())
        for i in range(1, 8):
            self.root.bind(str(i), lambda e, c=i - 1: self._set_class(c))
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _highlight_cls(self):
        for cid, b in enumerate(self.cls_btns):
            b.configure(bd=3 if cid == self.active_cls else 0, relief=tk.SOLID if cid == self.active_cls else tk.FLAT)

    def _set_class(self, cid: int):
        self.active_cls = cid
        self._highlight_cls()
        if self.selected_box is not None and 0 <= self.selected_box < len(self.boxes):
            self.boxes[self.selected_box][0] = cid
            self._save_current()
            self._render()

    def _load_index(self, idx: int):
        self.idx = max(0, min(len(self.items) - 1, idx))
        img_p, lbl_p = self.items[self.idx]
        self._img_bgr = cv2.imread(str(img_p))
        self.boxes = []
        if lbl_p.exists():
            for line in lbl_p.read_text().splitlines():
                parts = line.strip().split()
                if len(parts) == 5:
                    self.boxes.append([int(parts[0]), float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])])
        self.selected_box = None
        self.lbl_prog.configure(text=f"进度：{self.idx + 1} / {len(self.items)}   ({img_p.name})")
        self._render()

    def _save_current(self):
        _, lbl_p = self.items[self.idx]
        lines = [f"{int(b[0])} {b[1]:.6f} {b[2]:.6f} {b[3]:.6f} {b[4]:.6f}" for b in self.boxes]
        lbl_p.write_text("\n".join(lines) + ("\n" if lines else ""))

    def _next(self):
        self._save_current()
        if self.idx + 1 < len(self.items):
            self._load_index(self.idx + 1)
        else:
            messagebox.showinfo("全部核对完成！", f"已保存全部 {len(self.items)} 张标注！现在可以关闭窗口开始训练 YOLO。")

    def _prev(self):
        self._save_current()
        if self.idx > 0:
            self._load_index(self.idx - 1)

    def _delete_selected(self):
        if self.selected_box is not None and 0 <= self.selected_box < len(self.boxes):
            self.boxes.pop(self.selected_box)
            self.selected_box = None
            self._save_current()
            self._render()

    def _clear_all(self):
        self.boxes = []
        self.selected_box = None
        self._save_current()
        self._render()

    def _canvas_to_norm(self, x: int, y: int) -> tuple[float, float]:
        ox, oy, dw, dh = self._disp_rect
        nx = max(0.0, min(1.0, (x - ox) / max(1.0, dw)))
        ny = max(0.0, min(1.0, (y - oy) / max(1.0, dh)))
        return nx, ny

    def _hit_box(self, nx: float, ny: float) -> int | None:
        best_i, best_area = None, 1e9
        for i, (_, cx, cy, bw, bh) in enumerate(self.boxes):
            if (cx - bw * 0.5) <= nx <= (cx + bw * 0.5) and (cy - bh * 0.5) <= ny <= (cy + bh * 0.5):
                area = bw * bh
                if area < best_area:
                    best_area = area
                    best_i = i
        return best_i

    def _on_left_down(self, event):
        self.drag_start = (event.x, event.y)
        self.drag_cur = (event.x, event.y)

    def _on_left_drag(self, event):
        self.drag_cur = (event.x, event.y)
        self._render()

    def _on_left_up(self, event):
        if self.drag_start is None:
            return
        x0, y0 = self.drag_start
        x1, y1 = event.x, event.y
        self.drag_start = None
        self.drag_cur = None
        if abs(x1 - x0) < 10 and abs(y1 - y0) < 10:
            # Click: select existing box
            nx, ny = self._canvas_to_norm(x1, y1)
            self.selected_box = self._hit_box(nx, ny)
            self._render()
            return
        nx0, ny0 = self._canvas_to_norm(min(x0, x1), min(y0, y1))
        nx1, ny1 = self._canvas_to_norm(max(x0, x1), max(y0, y1))
        bw, bh = nx1 - nx0, ny1 - ny0
        if bw > 0.015 and bh > 0.015:
            self.boxes.append([self.active_cls, (nx0 + nx1) * 0.5, (ny0 + ny1) * 0.5, bw, bh])
            self.selected_box = len(self.boxes) - 1
            self._save_current()
        self._render()

    def _on_right_click(self, event):
        nx, ny = self._canvas_to_norm(event.x, event.y)
        hit = self._hit_box(nx, ny)
        if hit is not None:
            self.boxes.pop(hit)
            self.selected_box = None
            self._save_current()
            self._render()

    def _render(self):
        if self._img_bgr is None:
            return
        bgr = self._img_bgr.copy()
        h, w = bgr.shape[:2]
        for i, (cid, cx, cy, bw, bh) in enumerate(self.boxes):
            cid = int(cid)
            name, _, _, col = CLASSES[cid]
            x1 = int((cx - bw * 0.5) * w)
            y1 = int((cy - bh * 0.5) * h)
            x2 = int((cx + bw * 0.5) * w)
            y2 = int((cy + bh * 0.5) * h)
            thick = 4 if i == self.selected_box else 2
            cv2.rectangle(bgr, (x1, y1), (x2, y2), col, thick)
            cv2.putText(bgr, f"{cid+1}:{name}", (x1, max(16, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2, cv2.LINE_AA)

        cw = max(320, self.canvas.winfo_width())
        ch = max(240, self.canvas.winfo_height())
        scale = min(cw / w, ch / h)
        dw, dh = max(1, int(w * scale)), max(1, int(h * scale))
        ox, oy = (cw - dw) // 2, (ch - dh) // 2
        self._disp_rect = (ox, oy, dw, dh)

        disp = cv2.resize(bgr, (dw, dh), interpolation=cv2.INTER_AREA)
        ok, ppm = cv2.imencode(".ppm", disp)
        if ok:
            self._photo = tk.PhotoImage(data=ppm.tobytes())
            self.canvas.delete("all")
            self.canvas.create_image(ox, oy, image=self._photo, anchor=tk.NW)
            if self.drag_start is not None and self.drag_cur is not None:
                self.canvas.create_rectangle(
                    self.drag_start[0], self.drag_start[1], self.drag_cur[0], self.drag_cur[1], outline="#34d399", width=2, dash=(4, 2)
                )

        sel_txt = f"已选框 #{self.selected_box+1}: {CLASSES[int(self.boxes[self.selected_box][0])][1]}" if self.selected_box is not None else "未选中框（拖拽可画新框）"
        self.lbl_info.configure(text=f"当前图共 {len(self.boxes)} 个框\n{sel_txt}")

    def _on_close(self):
        self._save_current()
        self.root.destroy()


def main():
    parser = argparse.ArgumentParser(description="Fast YOLO 7-class label review GUI.")
    parser.add_argument("--dataset-dir", type=Path, default=ROOT / "datasets/yolo_tabletop")
    args = parser.parse_args()
    root = tk.Tk()
    YOLOReviewApp(root, args.dataset_dir)
    root.mainloop()


if __name__ == "__main__":
    main()
