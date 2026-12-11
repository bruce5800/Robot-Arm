const names=['Rotation','Rotation2','Rotation3','Rotation4','Rotation5','Rotation6'];
const panel=document.createElement('section');
panel.style.cssText='position:fixed;left:16px;top:16px;z-index:2000;background:#15232ef5;color:white;padding:16px;border:1px solid #436478;border-radius:12px;max-width:540px;max-height:90vh;overflow:auto;font:14px system-ui';
panel.innerHTML=`<h3 style="margin:0 0 8px">学生端 · 实测角度同步模拟</h3>
<div id="status" role="status">等待学生端，只读模式</div><p>模型只跟随真实读回位置，不用指令目标冒充运动结果。</p>
<table style="width:100%"><thead><tr><th>ID</th><th>实测位置</th><th>电压</th><th>扭矩</th><th>模拟反向</th><th>模型偏移°</th></tr></thead><tbody>
${names.map((n,i)=>`<tr><td>${i+1}</td><td id="p${i}">--</td><td id="v${i}">--</td><td id="t${i}">--</td><td><input type="checkbox" id="r${i}" aria-label="ID ${i+1}模拟反向"></td><td><input type="number" id="o${i}" aria-label="ID ${i+1}模型偏移角" value="0" min="-180" max="180" step="1" style="width:60px"></td></tr>`).join('')}
</tbody></table><p>模型映射基于学生零位；方向/几何偏移首次需核对。<br>模拟反向与偏移只影响显示，不影响键盘发给真机的方向。</p>
<details><summary>校准模拟显示（只调整虚拟模型）</summary>
<p>先安全支撑并停止真机。勾选预览后调整下面的六轴模型角度，<br>使虚拟姿态与当前实物一致，再保存。不会写舵机零位或移动真机。</p>
<label><input type="checkbox" id="calibrateView">预览虚拟角度，暂停实测姿态应用</label>
<div>${names.map((_,i)=>`<label style="display:inline-block;margin:4px">ID ${i+1} <input type="number" id="ref${i}" aria-label="ID ${i+1}虚拟参考角度" value="0" step="1" style="width:65px">°</label>`).join('')}</div>
<button id="savePose">保存此实物姿态与虚拟姿态的对应关系</button>
<div id="poseNotice">若连杆长度/轴位置与实物不同，仅调角度不能修复几何模型。</div></details>
<hr><label>控制轴 <select id="axis">${names.map((n,i)=>`<option value="${i+1}">ID ${i+1}</option>`).join('')}</select></label>
<p>解锁无固定时限；可在配置行程与舵机硬件限位交集内点动。<br>其他轴不使能，需要安全支撑肩肘，不能靠程序托住整臂。</p>
<label style="display:block"><input type="checkbox" id="safe">已核对所选ID、固定/支撑臂身、清空行程，可立即断DC电源</label>
<button id="arm">解锁所选轴</button> <button id="stop" style="background:#9f2424;color:white">停止并卸力 / Esc</button>
<p>解锁后：<b>按住空格 + ← / →</b> 低速点动；松键即停止并卸力。<br>数字1–6选择轴。切轴、离开页面或数据异常会停止，重新运动需再解锁。</p>
<div id="motion" role="status">未解锁，不发运动指令</div>
<button id="diagnose">ID 2只读诊断（先停止控制）</button>
<pre id="diagnostic" style="white-space:pre-wrap;max-width:100%"></pre>
<p style="color:#ffd18a">注意：停止卸力可能导致臂身下落；软件不是硬件急停。<br>若无法确认卸力、USB中断或电脑卡死，立即断学生端DC电源。</p>`;
document.body.append(panel);
const $=id=>panel.querySelector('#'+id);
let token=null, lease=null, lastState=null, lastData=0, busy=false, stopping=false;
let cancellationVersion=0;
let referenceRaw=null;
const keys=new Set();
let mapping;
try {
  mapping=JSON.parse(localStorage.getItem('student-sim-map-v1'));
  const raw=JSON.parse(localStorage.getItem('student-sim-reference-v1'));
  if(raw?.length===6&&raw.every(p=>Number.isInteger(p)&&p>=0&&p<=4095)) referenceRaw=raw;
} catch {}
names.forEach((_,i)=>{
  if(mapping?.length===6) {
    $('r'+i).checked=mapping[i]?.reverse===true;
    const offset=Number(mapping[i]?.offset);
    if(Number.isFinite(offset)&&Math.abs(offset)<=180) $('o'+i).value=offset;
  }
  for(const id of ['r'+i,'o'+i]) $(id).onchange=()=>{
    stopMotion('显示映射改变，已停止控制');
    try { localStorage.setItem('student-sim-map-v1',JSON.stringify(names.map((_,j)=>({reverse:$('r'+j).checked,offset:Number($('o'+j).value)||0})))); } catch {}
  };
});

async function command(data,keepalive=false) {
  if(!token) throw new Error('尚无有效学生端连接');
  const res=await fetch('/student-api/command',{
    method:'POST',headers:{'Content-Type':'application/json','X-Control-Token':token},
    body:JSON.stringify(data),keepalive,signal:AbortSignal.timeout(1200)
  });
  const body=await res.json();
  if(!res.ok) throw new Error(body.error||'控制请求失败');
  return body;
}

async function stopMotion(reason='已请求停止') {
  cancellationVersion++;
  const hadLease=lease;
  lease=null; keys.clear();
  $('motion').textContent=reason;
  if(!hadLease||stopping) return;
  stopping=true;
  try {
    await command({action:'stop'},true);
    $('motion').textContent='已停止；请查看扭矩列确认卸力，并安全支撑臂身';
  } catch(e) {
    $('motion').textContent='停止未确认：'+e.message+'；必要时立即断DC电源';
  } finally { stopping=false; }
}
$('stop').onclick=()=>stopMotion('用户停止');
$('diagnose').onclick=async()=>{
  if(lease||busy) { $('diagnostic').textContent='请先停止并确认扭矩关闭'; return; }
  busy=true;
  try {
    const response=await command({action:'diagnose'});
    $('diagnostic').textContent=JSON.stringify(response.diagnostic,null,2);
  } catch(e) { $('diagnostic').textContent=e.message; }
  finally {busy=false;}
};
$('axis').onchange=()=>stopMotion('切换轴后需重新解锁');
$('safe').onchange=()=>{if(!$('safe').checked) stopMotion('安全确认已取消');};
$('calibrateView').onchange=async()=>{
  await stopMotion('模拟校准：已请求真机停止');
  if($('calibrateView').checked) names.forEach((n,i)=>{
    const angle=window.robot?.joints[n]?.jointValue[0];
    if(Number.isFinite(angle)) $('ref'+i).value=(angle*180/Math.PI).toFixed(2);
  });
};
$('savePose').onclick=async()=>{
  await stopMotion('保存显示参考，真机保持停止');
  if(!$('calibrateView').checked||!lastState?.connected||Date.now()-lastData>500||
     lastState.torque?.some(Boolean)) {
    $('poseNotice').textContent='需先开启预览，六轴扭矩关闭且实测数据正常。'; return;
  }
  const angles=names.map((_,i)=>Number($('ref'+i).value));
  if(!angles.every(Number.isFinite)||!names.every((n,i)=>{
    const j=window.robot?.joints[n];
    return j&&angles[i]*Math.PI/180>=j.limit.lower&&angles[i]*Math.PI/180<=j.limit.upper;
  })) { $('poseNotice').textContent='虚拟参考角度超出URDF行程，请先调整。'; return; }
  referenceRaw=[...lastState.positions];
  names.forEach((_,i)=>{$('o'+i).value=angles[i];});
  try {
    localStorage.setItem('student-sim-reference-v1',JSON.stringify(referenceRaw));
    localStorage.setItem('student-sim-map-v1',JSON.stringify(names.map((_,i)=>({reverse:$('r'+i).checked,offset:angles[i]}))));
    $('poseNotice').textContent='已保存本浏览器显示映射；未改硬件零位。逐轴小幅核对方向。';
  } catch { $('poseNotice').textContent='保存被浏览器阻止，映射仅本次有效。'; }
  $('calibrateView').checked=false;
};
function previewPose() {
  if(!$('calibrateView').checked) return;
  names.forEach((n,i)=>{
    const j=window.robot?.joints[n], angle=Number($('ref'+i).value)*Math.PI/180;
    if(j&&Number.isFinite(angle)) j.setJointValue(Math.max(j.limit.lower,Math.min(j.limit.upper,angle)));
  });
}
names.forEach((_,i)=>{$('ref'+i).oninput=previewPose;});
$('arm').onclick=async()=>{
  if(busy||lease||stopping) return;
  if($('calibrateView').checked) { $('motion').textContent='模拟校准期间禁止解锁，请先退出预览'; return; }
  if(!$('safe').checked) { $('motion').textContent='请先核对并勾选安全条件'; return; }
  if(!lastState?.connected||Date.now()-lastData>500) { $('motion').textContent='无新鲜学生端数据，拒绝解锁'; return; }
  busy=true;
  const armVersion=cancellationVersion;
  const selectedAxis=$('axis').value;
  $('arm').disabled=true;
  try {
    const answer=await command({action:'arm',id:Number(selectedAxis),confirmed:true});
    lease=answer.lease;
    $('motion').textContent='已解锁：按住空格 + ←/→，松键即卸力；无固定解锁时限';
    // 授权返回前若页面已失焦，立即请求卸力。
    if(document.hidden||!document.hasFocus()||armVersion!==cancellationVersion||
       !$('safe').checked||$('axis').value!==selectedAxis) await stopMotion('解锁期间已取消或页面失焦');
  } catch(e) { $('motion').textContent=e.message; }
  finally { busy=false; $('arm').disabled=false; }
};

window.addEventListener('keydown',event=>{
  if(event.code==='Escape') { event.preventDefault(); stopMotion(); return; }
  if(/INPUT|SELECT|TEXTAREA/.test(event.target.tagName)) return;
  if(/^Digit[1-6]$/.test(event.code)) {
    $('axis').value=event.code.slice(-1); stopMotion('切轴，请重新解锁'); return;
  }
  if(['Space','ArrowLeft','ArrowRight'].includes(event.code)) {
    event.preventDefault(); keys.add(event.code);
  }
});
window.addEventListener('keyup',event=>{
  keys.delete(event.code);
  if(['Space','ArrowLeft','ArrowRight'].includes(event.code)&&lease) stopMotion('松键停止');
});
window.addEventListener('blur',()=>stopMotion('页面失焦'));
document.addEventListener('visibilitychange',()=>{if(document.hidden) stopMotion('页面已隐藏');});
window.addEventListener('pagehide',()=>stopMotion('页面退出'));

setInterval(async()=>{
  if(!lease||busy||stopping) return;
  if(Date.now()-lastData>500) { stopMotion('数据过期'); return; }
  busy=true;
  const currentLease=lease;
  try {
    const d=Number(keys.has('ArrowRight'))-Number(keys.has('ArrowLeft'));
    await command(keys.has('Space')&&d ? {action:'jog',direction:d,lease:currentLease} : {action:'heartbeat',lease:currentLease});
  } catch(e) { await stopMotion('控制失败：'+e.message); }
  finally { busy=false; }
},100);

async function poll() {
  try {
    const res=await fetch('/student-api/state',{signal:AbortSignal.timeout(1200),cache:'no-store'});
    if(!res.ok) throw new Error('桥接服务HTTP '+res.status);
    const s=await res.json();
    token=s.token;
    if(!s.connected||s.age_ms==null||s.age_ms>500||s.positions?.length!==6) throw new Error(s.error||'学生端数据过期');
    lastState=s; lastData=Date.now();
    if(lease&&s.armed_axis==null&&!busy) lease=null;
    const clipped=[];
    s.positions.forEach((p,i)=>{
      $('p'+i).textContent=p;
      $('v'+i).textContent=s.voltages[i].toFixed(1)+'V';
      $('t'+i).textContent=s.torque[i]?'开启':'关闭';
      const joint=window.robot?.joints[names[i]];
      if(joint&&!$('calibrateView').checked) {
        const delta=p-(referenceRaw?referenceRaw[i]:s.config[i].student_zero);
        const sign=$('r'+i).checked?-1:1;
        const offset=Number($('o'+i).value);
        if(!Number.isFinite(offset)||Math.abs(offset)>180) return;
        const desired=sign*delta*Math.PI*2/4096+offset*Math.PI/180;
        const target=Math.min(joint.limit.upper,Math.max(joint.limit.lower,desired));
        if(target!==desired) clipped.push(i+1);
        joint.setJointValue(target);
      }
    });
    $('status').textContent='学生端实测同步 · '+(s.armed_axis?'ID '+s.armed_axis+'已使能':'只读')+(clipped.length?' · 模型限位ID '+clipped.join(','):'');
    if(!lease&&!busy) $('motion').textContent=s.notice;
  } catch(e) {
    lastState=null;
    $('status').textContent='未连接/模拟已冻结：'+e.message;
    await stopMotion('学生端数据异常');
  } finally {setTimeout(poll,100);}
}
poll();
