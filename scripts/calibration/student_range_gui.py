"""Disconnected-by-default UI for calibrate_student_range.py."""
import importlib.util
import json
from pathlib import Path
import tkinter as tk
from tkinter import ttk, messagebox, simpledialog, filedialog

spec = importlib.util.spec_from_file_location('student_range_core', Path(__file__).with_name('calibrate_student_range.py'))
b = importlib.util.module_from_spec(spec)
spec.loader.exec_module(b)


class App:
    def __init__(self, root, args):
        self.root, self.args = root, args
        self.worker, self.bundle = None, None
        self.loaded_provenance = None
        self.circular_id5 = not getattr(args, 'id5_bounded', False)
        self.was_done, self.closing = False, False
        self.config_bytes = args.config.read_bytes()
        self.config = json.loads(self.config_bytes)
        b.validate_config(self.config)
        root.title('学生六轴范围标定 · 手动活动 / 硬件只读')
        width = min(1100, max(700, root.winfo_screenwidth() - 80))
        height = min(710, max(520, root.winfo_screenheight() - 100))
        root.geometry(f'{width}x{height}+30+30')
        root.minsize(min(width, 930), min(height, 600))
        self.margin = tk.StringVar(value=str(args.margin_ticks))
        self.ready = tk.BooleanVar(value=False)
        self.axes = [tk.BooleanVar(value=False) for _ in b.IDS]
        self.status = tk.StringVar(value='未连接。脚本不会使能扭矩或发送运动/PID/EEPROM写入。')
        self.metrics = tk.StringVar(value='样本 0 · 请逐轴手动活动，确认两端后勾选下方轴号')
        self.rotation_status = tk.StringVar(value='ID5整圈模式：0↔4095为正常跨零；先人工解绕，同向/净绕线均以一圈为上限。' if self.circular_id5 else 'ID5按有界轴测量')
        self.path = tk.StringVar(value='尚未保存。保存报告不会自动修改本机配置。')
        style = ttk.Style(root)
        style.theme_use('clam')
        style.configure('Title.TLabel', font=('Helvetica', 18, 'bold'))
        style.configure('Treeview', rowheight=29)
        self.build_ui(width)
        self.margin.trace_add('write', lambda *_: self.invalidate_bundle())
        root.protocol('WM_DELETE_WINDOW', self.close)
        root.bind('<Escape>', lambda _: self.stop())
        root.after(80, self.refresh)
        if getattr(args, 'load_report', None):
            root.after(100, lambda: self.load(args.load_report))

    def build_ui(self, width):
        wrap = min(width - 50, 850)
        body = ttk.Frame(self.root, padding=14)
        body.pack(fill='both', expand=True)
        body.columnconfigure(0, weight=1)
        body.rowconfigure(1, weight=1)
        header = ttk.Frame(body)
        header.grid(row=0, column=0, sticky='ew')
        footer = ttk.Frame(body)
        footer.grid(row=2, column=0, sticky='ew')
        ttk.Label(header, text='学生六轴 · 手动范围测量', style='Title.TLabel').pack(anchor='w')
        hint = ('模拟模式：只生成假读数，不连接硬件，不能应用到真实配置。' if self.args.simulate else
                '只打开学生串口；请先固定底座、支撑臂身、确认扭矩已关闭并退出其他控制程序。')
        ttk.Label(header, text=hint, wraplength=wrap).pack(anchor='w', pady=(7, 3))
        ttk.Label(header, text='缓慢逐轴走到无碰撞、无线缆拉扯的两端；不要强顶机械止挡。单轴极值不是全姿态安全认证。', wraplength=wrap).pack(anchor='w')
        ttk.Label(header, text='配置：' + str(self.args.config), wraplength=wrap).pack(anchor='w', pady=(8, 2))
        ttk.Label(header, text='学生端口：' + self.config['student_port']).pack(anchor='w')
        self.ready_box = ttk.Checkbutton(header, text='已核对学生端、支撑臂身、关闭扭矩并退出串口占用程序；ID5线缆已人工解绕', variable=self.ready)
        self.ready_box.pack(anchor='w', pady=7)
        controls = ttk.Frame(header)
        controls.pack(fill='x')
        self.start_button = ttk.Button(controls, text='开始只读标定', command=self.start)
        self.start_button.pack(side='left')
        self.stop_button = ttk.Button(controls, text='结束采样 / 断开  Esc', command=self.stop, state='disabled')
        self.stop_button.pack(side='left', padx=8)
        self.load_button = ttk.Button(controls, text='载入报告…', command=self.load)
        self.load_button.pack(side='left')
        ttk.Label(controls, text='候选范围每端内缩 / 刻度：').pack(side='left', padx=(12, 4))
        self.margin_box = ttk.Spinbox(controls, from_=0, to=200, width=5, textvariable=self.margin)
        self.margin_box.pack(side='left')
        ttk.Label(header, textvariable=self.metrics).pack(anchor='w', pady=8)
        ttk.Label(header, textvariable=self.rotation_status, wraplength=wrap).pack(anchor='w', pady=(0, 6))
        columns = ('axis', 'current', 'minimum', 'maximum', 'span', 'old', 'candidate')
        table_frame = ttk.Frame(body)
        table_frame.grid(row=1, column=0, sticky='nsew')
        table_frame.columnconfigure(0, weight=1)
        table_frame.rowconfigure(0, weight=1)
        self.table = ttk.Treeview(table_frame, columns=columns, show='headings', height=6, selectmode='none')
        for key, title, col_width in zip(columns, ('关节', '当前', '实测最小', '实测最大', '跨度 / ID5展开°', '旧student_range', '候选范围'), (120, 70, 80, 80, 115, 145, 150)):
            self.table.heading(key, text=title)
            self.table.column(key, width=col_width, anchor='center', minwidth=55)
        scroll = ttk.Scrollbar(table_frame, orient='horizontal', command=self.table.xview)
        vertical = ttk.Scrollbar(table_frame, orient='vertical', command=self.table.yview)
        self.table.configure(xscrollcommand=scroll.set, yscrollcommand=vertical.set)
        self.table.grid(row=0, column=0, sticky='nsew')
        vertical.grid(row=0, column=1, sticky='ns')
        scroll.grid(row=1, column=0, sticky='ew')
        for j in self.config['joints']:
            self.table.insert('', 'end', iid=str(j['id']), values=(f'ID{j["id"]} {j.get("name", "")}', '—', '—', '—', '—', str(j.get('student_range')), '—'))
        confirmed = ttk.Frame(footer)
        confirmed.pack(fill='x', pady=(9, 3))
        ttk.Label(confirmed, text='两端已遍历 / ID5可整圈：').pack(side='left')
        for i, variable in enumerate(self.axes, 1):
            ttk.Checkbutton(confirmed, text=f'ID{i}', variable=variable, command=self.invalidate_bundle).pack(side='left', padx=5)
        ttk.Label(footer, text='实测极值始终保留。0余量不是安全背书；应用候选范围后六轴verified均置false，需另行验收。', wraplength=wrap).pack(anchor='w', pady=(2, 7))
        actions = ttk.Frame(footer)
        actions.pack(fill='x')
        self.save_button = ttk.Button(actions, text='保存报告 / 候选配置', command=self.save, state='disabled')
        self.save_button.pack(side='left')
        self.apply_button = ttk.Button(actions, text='审阅并应用到本机配置…', command=self.apply, state='disabled')
        self.apply_button.pack(side='left', padx=8)
        ttk.Label(footer, textvariable=self.status, wraplength=wrap).pack(anchor='w', pady=(9, 3))
        ttk.Entry(footer, textvariable=self.path, state='readonly').pack(fill='x')

    def invalidate_bundle(self):
        # Previously saved bundles remain on disk, but cannot apply after editing UI choices.
        self.bundle = None
        self.apply_button.configure(state='disabled')

    def start(self):
        if not self.ready.get() and not self.args.simulate:
            messagebox.showwarning('先确认准备条件', '请核对学生端口、支撑臂身、关闭扭矩，并退出采集/遥操作等占用串口的程序。')
            return
        if self.worker is not None and self.worker.snapshot()['count']:
            if not messagebox.askyesno('开始新一轮', '新一轮会清空界面的当前极值（磁盘报告不删除）。未保存的读数将丢失，继续吗？'):
                return
        try:
            b.ensure(self.args.config.read_bytes() == self.config_bytes, '配置在界面打开后发生变化。请重启界面，重新核对显示的学生端口；不会静默连接新端口。')
            b.validate_config(self.config)
            self.circular_id5 = not getattr(self.args, 'id5_bounded', False)
            self.worker = b.CaptureWorker(self.config_bytes, self.args.rate, self.args.simulate, self.circular_id5)
            self.loaded_provenance = None
            self.bundle, self.was_done = None, False
            for v in self.axes:
                v.set(False)
            self.ready_box.configure(state='disabled')
            self.load_button.configure(state='disabled')
            self.start_button.configure(state='disabled')
            self.stop_button.configure(state='normal')
            self.save_button.configure(state='disabled')
            self.apply_button.configure(state='disabled')
            self.path.set('新一轮尚未保存。当前不修改任何配置。')
            self.status.set('模拟采样中，不连接硬件。' if self.args.simulate else '正在只读预检学生端；如果扭矩开启会拒绝开始，不自动卸力。')
            self.worker.start()
        except Exception as exc:
            messagebox.showerror('无法开始', str(exc))
            if self.worker is not None and not self.worker.thread.is_alive():
                self.worker = None
            self.stop_button.configure(state='disabled')
            self.start_button.configure(state='normal')
            self.ready_box.configure(state='normal')
            self.load_button.configure(state='normal')

    def stop(self):
        if self.worker is not None and not self.worker.done.is_set():
            self.worker.stop_event.set()
            self.stop_button.configure(state='disabled')
            self.status.set('正在停止读取并关闭学生串口；不会改变扭矩。')

    def report(self):
        b.ensure(self.worker is not None and self.worker.done.is_set(), '先结束采样并等待串口关闭')
        try:
            margin = int(self.margin.get())
        except ValueError:
            raise ValueError('内缩余量需为整数') from None
        report = b.make_report(self.config_bytes, self.worker.accumulator,
                             source='synthetic' if self.worker.simulate else 'hardware_student_readonly',
                             margin_ticks=margin, confirmed_axes=[i for i, v in enumerate(self.axes, 1) if v.get()],
                             fault=self.worker.fault, snapshot=self.worker.motor_snapshot)
        if self.loaded_provenance is not None:
            report['status'] = 'reprocessed_prefix'
            report['reprocessing'] = dict(self.loaded_provenance)
        return report

    def load(self, path=None):
        if self.worker is not None and not self.worker.done.is_set():
            messagebox.showwarning('先停止采样', '载入报告不会自动替换正在记录的数据，请先结束采样。')
            return
        if self.worker is not None and self.worker.snapshot()['count'] and self.bundle is None:
            if not messagebox.askyesno('本轮尚未保存', '载入报告会替换当前界面里的未保存读数，继续吗？'):
                return
        if path is None:
            path = filedialog.askdirectory(title='选择含report.json的标定报告目录', initialdir=str(self.args.output))
        if not path:
            return
        try:
            folder = Path(path)
            original = json.loads((folder / 'report.json').read_text())
            if original.get('schema_version') == 1 and original.get('status') == 'faulted':
                if not messagebox.askyesno('单独复核ID5跨零', '若唯一故障为ID5正常跨零，可生成新报告并复用此前有效读数；不修改原报告，不补造终止帧。继续吗？'):
                    return
                folder = b.reprocess_legacy_id5_wrap(folder, self.args.output)
            config_bytes, accumulator, report = b.read_bundle(folder)
            b.ensure(config_bytes == self.config_bytes == self.args.config.read_bytes(), '报告的基线配置与当前本机配置不同，不能直接载入应用')
            worker = b.CaptureWorker(config_bytes, self.args.rate, report['source'] == 'synthetic', accumulator.continuous_id5)
            worker.accumulator, worker.fault = accumulator, report.get('error')
            worker.motor_snapshot = report.get('motor_snapshot')
            worker.current = dict(accumulator.summary(), status=report['status'], error=worker.fault)
            worker.done.set()  # No thread start; loading never constructs ReadOnlyStudent.
            self.worker, self.was_done = worker, True
            self.circular_id5 = accumulator.continuous_id5
            self.loaded_provenance = report.get('reprocessing')
            self.margin.set(str(report['margin_ticks']))
            for i, value in enumerate(self.axes, 1):
                value.set(i in report['confirmed_axes'])
            self.bundle = folder
            self.path.set(str(folder))
            self.save_button.configure(state='normal')
            self.apply_button.configure(state='normal' if report['apply_allowed'] else 'disabled')
            self.status.set('已载入报告，仅离线审阅；尚未修改本机配置。' + (' 原采样因ID5跨零停止，新报告仅复用有效前缀。' if self.loaded_provenance else ''))
        except Exception as exc:
            messagebox.showerror('载入失败', str(exc))

    def save(self):
        try:
            report = self.report()
            output = b.save_bundle(self.args.output, self.config_bytes, self.worker.accumulator, report)
            self.bundle = output
            self.path.set(str(output))
            reasons = report['blocking_reasons']
            message = '; '.join(reasons[:2]) + (f'；另有{len(reasons)-2}项，见report.json' if len(reasons) > 2 else '')
            self.status.set('报告与候选配置已保存；本机配置尚未改变。' if report['apply_allowed'] else '仅保存测量报告，不能应用：' + message)
            self.apply_button.configure(state='normal' if report['apply_allowed'] else 'disabled')
        except Exception as exc:
            messagebox.showerror('保存失败', str(exc))

    def apply(self):
        if self.bundle is None:
            return
        try:
            report = self.report()
            b.ensure(report['apply_allowed'], '请先处理报告中的阻止原因并重新保存')
            lines = [f'ID{j["id"]}: {j["old_student_range"]} → {j["candidate_range"]}' for j in report['joints']]
            text = '\n'.join(lines) + '\n\n修改student_range及verified=false；ID5另保存整圈/绕线策略声明。\n不修改零位、方向、比例、教师范围、P或舵机寄存器。\n整圈配置不支持旧运动入口直接执行跨零；保存备份后才替换文件。\n\n确认请准确输入：应用学生范围'
            answer = simpledialog.askstring('审阅范围差异 · 不发送硬件指令', text, parent=self.root)
            if answer is None:
                return
            backup = b.apply_bundle(self.args.config, self.bundle, answer)
            self.apply_button.configure(state='disabled')
            self.status.set('本机student_range已更新；六轴verified=false，禁止直接用于运动。原始示教与旧训练集未改动。')
            messagebox.showinfo('已保存本机配置', f'原配置备份：\n{backup}\n\n这是手动可达范围，不是全姿态/带电安全认证。')
        except Exception as exc:
            messagebox.showerror('没有应用', str(exc))

    def refresh(self):
        if self.worker is not None:
            state = self.worker.snapshot()
            hz = state.get('observed_hz')
            self.metrics.set(f'有效样本 {state["count"]} · {state.get("elapsed_s", 0):.1f}s · 实测 {hz:.1f}Hz' if hz is not None else f'有效样本 {state["count"]} · 正在准备')
            try:
                margin = int(self.margin.get())
            except ValueError:
                margin = -1
            if state['current'] is not None:
                r = state.get('id5_rotation')
                if r:
                    self.rotation_status.set(f'ID5展开角：{r["offset_degrees"]:+.1f}° · 跨零{r["wrap_events"]}次 · ' + (r['fault'] or r['warning'] or '仅相对本轮首帧计数；只读工具不制动'))
                for index, j in enumerate(self.config['joints']):
                    lo, hi = state['minimum'][index], state['maximum'][index]
                    candidate = f'[{lo+margin}, {hi-margin}]' if 0 <= margin <= 200 else '余量无效'
                    span = hi - lo
                    if j['id'] == 5 and self.circular_id5:
                        candidate = '[0, 4095] 整圈'
                        if r:
                            span = f'{(r["observed_offset_range"][1]-r["observed_offset_range"][0])*360/4096:.1f}°'
                    self.table.item(str(j['id']), values=(f'ID{j["id"]} {j.get("name", "")}', state['current'][index], lo, hi, span, str(j.get('student_range')), candidate))
            if self.worker.done.is_set() and not self.was_done:
                self.was_done = True
                self.start_button.configure(state='normal')
                self.ready_box.configure(state='normal')
                self.load_button.configure(state='normal')
                self.stop_button.configure(state='disabled')
                self.save_button.configure(state='normal' if state['count'] else 'disabled')
                self.status.set('故障已停止，现有样本只能保存排查报告：' + self.worker.fault if self.worker.fault else '已结束采样、串口已关闭。确认6轴已遍历两端后保存报告。')
                if self.worker.fault and not self.closing:
                    messagebox.showerror('采样停止', self.worker.fault)
        if self.closing and (self.worker is None or self.worker.done.is_set()):
            self.root.destroy()
            return
        self.root.after(80, self.refresh)

    def close(self):
        if self.closing:
            return
        if self.worker is not None and self.worker.snapshot()['count'] and self.bundle is None:
            if not messagebox.askyesno('退出标定', '本轮尚未保存报告，退出会丢失当前读数。确认退出吗？'):
                return
        self.closing = True
        self.stop()


def launch(args):
    root = tk.Tk()
    App(root, args)
    root.mainloop()
