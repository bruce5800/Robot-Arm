// All hardware operations are read-only and isolated in teacher_bridge.py.
const names = ['Rotation', 'Rotation2', 'Rotation3', 'Rotation4', 'Rotation5', 'Rotation6'];
let latest = null, reference = null, enabled = false;
const storageKey = 'teacher-genkiarm-pose-mapping-v1';
let resumeAutomatically = true;
let savedDirections = names.map(()=>false);
try {
  const saved = JSON.parse(localStorage.getItem(storageKey));
  if (saved && saved.raw?.length===6 && saved.sim?.length===6 &&
      saved.raw.every(p=>Number.isInteger(p)&&p>=0&&p<=4095) &&
      saved.sim.every(Number.isFinite) && saved.reverse?.length===6 &&
      saved.reverse.every(p=>typeof p==='boolean')) {
    reference={raw:saved.raw,sim:saved.sim};
    savedDirections=saved.reverse;
  }
} catch { /* 存储不可用或格式失效时，保留手动对齐入口。 */ }
const panel = document.createElement('section');
panel.style.cssText = 'position:fixed;left:16px;top:16px;z-index:2000;background:#15232ef5;color:#fff;padding:16px;border:1px solid #436478;border-radius:12px;max-width:470px;font:14px system-ui;box-shadow:0 8px 28px #0008';
panel.innerHTML = `<h3 style="margin:0 0 8px">教师端 → 模拟场景（只读）</h3>
<div id="teacherStatus" role="status">等待桥接器…</div>
<p style="margin:8px 0">只读 ID 1–6；不使能扭矩、不控制学生端。</p>
<button id="captureTeacher">对齐当前姿态并保存参考</button>
<button id="pauseTeacher">暂停模拟跟随</button>
<button id="resumeTeacher">按已保存参考恢复</button>
<div id="mappingStatus" style="margin-top:8px"></div>
<table style="width:100%;margin-top:8px"><thead><tr><th>ID</th><th>位置</th><th>相对角</th><th>反向</th></tr></thead><tbody>
${names.map((n,i)=>`<tr><td>${i+1}</td><td id="raw${i}">--</td><td id="angle${i}">--</td><td><input aria-label="ID ${i+1} 模拟反向" type="checkbox" id="reverse${i}"></td></tr>`).join('')}
</tbody></table><p style="margin:8px 0 0">首次逐轴缓慢摆动；方向不一致可勾选反向。<br>场景按 URDF 限位显示，不代表真机安全行程。</p>`;
document.body.append(panel);
const status = panel.querySelector('#teacherStatus');
const mappingStatus = panel.querySelector('#mappingStatus');
function saveReference() {
  if (!reference) return;
  try {
    localStorage.setItem(storageKey,JSON.stringify({...reference,reverse:names.map((_,i)=>panel.querySelector('#reverse'+i).checked)}));
    mappingStatus.textContent='参考已保存在此浏览器；下次打开自动还原当前姿态';
  } catch {
    mappingStatus.textContent='浏览器不允许保存，参考仅在本次页面有效';
  }
}
mappingStatus.textContent=reference ? '已读取姿态参考，等待新鲜六轴数据自动还原' : '首次需对齐一次；编码器不能自动确定模型零位和方向';
names.forEach((_,i)=>{
  const box=panel.querySelector('#reverse'+i);
  box.checked=savedDirections[i];
  box.onchange=saveReference;
});
function pause(message) {
  enabled = false;
  status.textContent = message;
}
panel.querySelector('#pauseTeacher').onclick = () => {
  resumeAutomatically=false;
  pause('模拟跟随已暂停；串口仍只读');
};
panel.querySelector('#resumeTeacher').onclick = () => {
  if (!reference) { pause('没有已保存参考，请先对齐一次'); return; }
  resumeAutomatically=true;
};
panel.querySelector('#captureTeacher').onclick = () => {
  if (!latest || Date.now()-latest.received>500 || !window.robot) {
    pause('尚无新鲜的六轴数据，或模型未加载');
    return;
  }
  if (!names.every(n=>window.robot.joints[n])) {
    pause('模型关节名称不匹配，未启动');
    return;
  }
  reference = {raw:[...latest.positions], sim:names.map(n=>window.robot.joints[n].jointValue[0])};
  enabled = true;
  resumeAutomatically=true;
  saveReference();
};

function show(positions) {
  if (reference && resumeAutomatically && window.robot && names.every(n=>window.robot.joints[n])) enabled=true;
  const clipped=[];
  positions.forEach((p,i)=>{
    panel.querySelector('#raw'+i).textContent = String(p);
    let delta = reference ? p-reference.raw[i] : 0;
    // Shortest relative encoder arc; calibration reference is software-only.
    delta = ((delta+2048)%4096+4096)%4096-2048;
    const direction = panel.querySelector('#reverse'+i).checked ? -1 : 1;
    const radians = direction*delta*2*Math.PI/4096;
    panel.querySelector('#angle'+i).textContent = reference ? (radians*180/Math.PI).toFixed(1)+'°' : '--';
    if (enabled && window.robot && reference) {
      const joint = window.robot.joints[names[i]];
      const desired = reference.sim[i]+radians;
      const target = Math.max(joint.limit.lower, Math.min(joint.limit.upper,desired));
      if (target!==desired) clipped.push(i+1);
      joint.setJointValue(target);
    }
  });
  if (enabled) status.textContent = clipped.length ? '模拟跟随中 · URDF限位：ID '+clipped.join(', ') : '模拟跟随中 · 六轴数据正常';
  else if (!reference) status.textContent='教师端已连通 · 首次请对齐并保存参考';
}

async function poll() {
  try {
    const response = await fetch('/teacher-api/state', {signal:AbortSignal.timeout(1200), cache:'no-store'});
    if (!response.ok) throw new Error('桥接器HTTP '+response.status);
    const data = await response.json();
    if (!data.connected || data.age_ms == null || data.age_ms>500 ||
        !Array.isArray(data.positions) || data.positions.length!==6 ||
        !data.positions.every(p=>Number.isInteger(p)&&p>=0&&p<=4095)) {
      throw new Error(data.error || '数据过期');
    }
    latest = {positions:data.positions,received:Date.now()};
    show(data.positions);
  } catch (error) {
    latest=null;
    pause('未连接/已冻结模拟：'+error.message);
  } finally {
    setTimeout(poll,100);
  }
}
setInterval(()=>{
  if (enabled && (!latest || Date.now()-latest.received>500)) pause('数据过期：已冻结模拟，恢复后按保存参考还原');
},100);
poll();
