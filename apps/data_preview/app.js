'use strict';
const $=id=>document.getElementById(id);
const colors=['#315ee8','#0aa78f','#e5a63b','#a263cf','#eb7186','#4b9cc4'];
const state={episodes:[],detail:null,index:0,token:0,paintToken:0,playing:false,loading:false,selected:new Set([0,1,2,3,4,5]),anchorTime:0,anchorClock:0};
const fmt=(v,d=2)=>Number.isFinite(v)?v.toFixed(d):'—';
const sourceName=s=>({hardware_teacher_only:'教师只读 · 双相机',hardware:'双臂遥操作',synthetic_teacher_only:'模拟 · 教师双相机',synthetic:'模拟数据'}[s]||s||'未知');
const synthetic=e=>String(e.source||'').startsWith('synthetic');
function labelName(e){if(e.status==='discarded')return '已丢弃';if(e.status!=='complete')return e.status==='aborted'?'异常中止':'待审核';return (synthetic(e)?'模拟 · ':'')+(e.success===true?'成功':e.success===false?'失败':'未标注');}
function showError(text){$('global-error').textContent=text;$('global-error').hidden=!text;}
async function api(path,signal){const res=await fetch(path,{cache:'no-store',signal});const data=await res.json();if(!res.ok)throw Error(data.error||`HTTP ${res.status}`);return data;}
function dateName(id){const match=id.match(/^(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})/);return match?`${match[1]}-${match[2]}-${match[3]} ${match[4]}:${match[5]}:${match[6]}`:id;}
function renderList(){
  const query=$('search').value.trim().toLowerCase(),filter=$('filter').value;
  const items=state.episodes.filter(e=>`${e.id} ${e.task}`.toLowerCase().includes(query)).filter(e=>
    filter==='all'||filter==='success'&&e.status==='complete'&&e.success===true||filter==='failure'&&e.status==='complete'&&e.success===false||filter==='pending'&&!['complete','discarded'].includes(e.status)||filter==='discarded'&&e.status==='discarded'||filter==='synthetic'&&synthetic(e));
  $('episode-list').replaceChildren();
  for(const e of items){const button=document.createElement('button');button.className='episode-item'+(state.detail?.id===e.id?' active':'');button.setAttribute('aria-current',state.detail?.id===e.id?'true':'false');
    const title=document.createElement('strong');title.textContent=e.task||'未命名任务';
    const sub=document.createElement('div');sub.className='sub';const a=document.createElement('span');a.textContent=labelName(e);const b=document.createElement('span');b.textContent=`${e.frames??'—'} 帧 · ${fmt(e.duration_s,1)}s`;sub.append(a,b);
    const date=document.createElement('div');date.className='date';date.textContent=dateName(e.id);button.append(title,sub,date);button.title=e.id;button.onclick=()=>loadEpisode(e.id);$('episode-list').append(button);
  }
  if(!items.length){const p=document.createElement('p');p.className='muted';p.textContent='没有匹配的记录';$('episode-list').append(p);}
}
async function catalog(){try{showError('');const data=await api('/api/episodes');state.episodes=data.episodes;$('total-count').textContent=state.episodes.length;$('success-count').textContent=`${state.episodes.filter(e=>e.status==='complete'&&e.success&&!synthetic(e)).length} 条真实成功标注 · ${state.episodes.filter(synthetic).length} 条模拟`;renderList();if(state.episodes.length){const first=state.episodes.find(e=>e.id===state.detail?.id)||state.episodes.find(e=>e.status==='complete'&&!synthetic(e))||state.episodes[0];await loadEpisode(first.id);}}catch(e){showError('无法读取本地记录：'+e.message);}}
function listInfo(id,items){const dl=$(id);dl.replaceChildren();for(const [name,value]of items){const dt=document.createElement('dt'),dd=document.createElement('dd');dt.textContent=name;dd.textContent=value??'—';dl.append(dt,dd);}}
async function loadEpisode(id){
  pause();const token=++state.token;++state.paintToken;state.loading=false;
  try{
    showError('');$('episode-id').textContent='正在加载…';
    const detail=await api('/api/episode?id='+encodeURIComponent(id));if(token!==state.token)return;
    state.detail=detail;state.index=0;$('empty').hidden=true;$('detail').hidden=false;
    const meta=detail.metadata,stats=detail.stats;
    $('task').textContent=meta.task||'未命名任务';$('episode-id').textContent=id;
    $('label').textContent=labelName(meta);$('label').className='badge'+(meta.status!=='complete'?' warn':meta.success===false?' fail':'');
    $('metric-frames').textContent=stats.frames;$('metric-duration').textContent=fmt(stats.duration_s)+' s';$('metric-rate').textContent=fmt(stats.observed_hz)+' Hz';$('metric-source').textContent=sourceName(meta.source);
    $('state-title').textContent=meta.state_role==='teacher'||meta.record_kind==='teacher_readonly'?'教师六轴轨迹':'学生六轴轨迹';
    const warnings=[...detail.warnings];if(meta.status!=='complete')warnings.unshift('这是未完成、异常或丢弃的记录，仅供排查，不作为成功示教。');if(synthetic(meta))warnings.unshift('模拟数据：图像与关节值由程序生成，不是真实示教。');
    $('warnings').textContent=warnings.join('\n');$('warnings').hidden=!warnings.length;
    $('validation-result').textContent='尚未执行离线格式校验。成功标签是人工标注，不等于自动验收。';$('validation-result').className='validation-note';
    listInfo('episode-info',[[ '记录时间',dateName(id)],['任务结果',labelName(meta)],['状态 / Schema',`${meta.status} / ${meta.schema_version}`],['教师演示候选',meta.teacher_demo_eligible?'是，需人工复核':'否'],['学生动作训练候选',meta.training_eligible?'是，需人工复核':'否'],['最大图像帧龄',fmt(stats.max_frame_age_ms,1)+' ms'],['最大双路到达时间差',fmt(stats.max_camera_skew_ms,1)+' ms']]);
    $('timeline').max=Math.max(0,detail.samples.length-1);$('timeline').value=0;
    $('play').disabled=!detail.samples.length||detail.playback_safe===false;$('prev').disabled=!detail.samples.length;$('next').disabled=!detail.samples.length;
    for(const c of ['workspace','wrist']){$(c+'-image').hidden=true;$(c+'-image').removeAttribute('src');$(c+'-error').hidden=false;$(c+'-status').textContent='—';$(c+'-info').textContent='暂无可读图像';}
    $('position').textContent='0 / '+detail.samples.length;$('time').textContent='0.000 / '+fmt(stats.duration_s,3)+' s';$('joint-values').replaceChildren();listInfo('sample-info',[['当前样本','暂无可读样本']]);
    renderList();drawChart();await paint(0,true);
  }catch(e){if(token===state.token)showError('载入失败：'+e.message);}
}
function imageUrl(index,camera){const args=new URLSearchParams({id:state.detail.id,frame:String(index),camera});return '/api/image?'+args;}
async function fetchImage(index,camera){
  if(!state.detail.samples[index]?.images[camera])return {ok:false};
  const image=new Image();image.src=imageUrl(index,camera);
  try{await image.decode();return {ok:true,image};}catch{return {ok:false};}
}
async function paint(index,force=false){
  if(!state.detail?.samples.length)return;if(state.loading&&!force)return;
  index=Math.max(0,Math.min(state.detail.samples.length-1,index));const token=++state.paintToken;const episodeToken=state.token;state.loading=true;
  const row=state.detail.samples[index];const results=await Promise.all(['workspace','wrist'].map(c=>fetchImage(index,c)));
  if(token!==state.paintToken||episodeToken!==state.token)return;
  for(let i=0;i<2;i++){const c=['workspace','wrist'][i],result=results[i],info=row.images[c];
    $(c+'-error').hidden=result.ok;$(c+'-image').hidden=!result.ok;
    if(result.ok)$(c+'-image').src=result.image.src;else $(c+'-image').removeAttribute('src');
    $(c+'-status').textContent=info?'帧 '+info.camera_sequence:'无此视角';
    $(c+'-info').textContent=info?`帧龄 ${fmt(info.age_ms,1)} ms · ${info.reused?'复用上一图像':'独立帧'}${result.ok?'':' · 文件缺失或无法解码'}`:'此数据格式没有保存该路图像';
  }
  state.index=index;state.loading=false;$('timeline').value=index;
  $('position').textContent=`样本 ${index+1} / ${state.detail.samples.length}`;$('time').textContent=`${fmt(row.time_s,3)} / ${fmt(state.detail.stats.duration_s,3)} s`;
  const valueBox=$('joint-values');valueBox.replaceChildren();
  for(let i=0;i<6;i++){const box=document.createElement('div'),label=document.createElement('span'),value=document.createElement('strong');label.textContent='ID '+(i+1);label.style.color=colors[i];value.textContent=Number.isFinite(row.state?.[i])?String(row.state[i]):'无效';box.append(label,value);valueBox.append(box);}
  listInfo('sample-info',[['样本序号 / sequence',`${index+1} / ${row.sequence}`],['状态来源',row.state_role==='teacher'?'教师实测位置':'学生实测位置'],['位置单位','原始编码器刻度（4096 / 圈）'],['双路到达时间差',fmt(row.camera_skew_ms,2)+' ms'],['是否发送学生动作',row.action_sent?'是（不代表已到位）':'否，只读采样'],['下发目标',Array.isArray(row.action)?row.action.join(', '):'未发送'],['教师电压',Array.isArray(row.health?.voltage)?row.health.voltage.map(v=>fmt(v,1)+'V').join(' / '):'未记录']]);
  drawChart();
}
function nearestIndex(t){const rows=state.detail.samples;let l=0,r=rows.length-1;while(l<r){const m=Math.floor((l+r)/2);if(rows[m].time_s<t)l=m+1;else r=m;}if(l>0&&Math.abs(rows[l-1].time_s-t)<Math.abs(rows[l].time_s-t))return l-1;return l;}
function pause(){state.playing=false;$('play').textContent='播放';}
function play(){if(!state.detail?.samples.length||state.detail.playback_safe===false)return;if(state.playing){pause();return;}if(state.index>=state.detail.samples.length-1){paint(0,true);state.anchorTime=0;}else state.anchorTime=state.detail.samples[state.index].time_s;state.anchorClock=performance.now();state.playing=true;$('play').textContent='暂停';requestAnimationFrame(step);}
function step(clock){if(!state.playing||!state.detail)return;const t=state.anchorTime+(clock-state.anchorClock)/1000*Number($('speed').value);const end=state.detail.stats.duration_s;const index=nearestIndex(Math.min(t,end));if(index!==state.index&&!state.loading)paint(index);if(t>=end){if(!state.loading){paint(state.detail.samples.length-1);pause();return;}}requestAnimationFrame(step);}
function seek(index){pause();paint(Number(index),true);}
function drawChart(){
  const canvas=$('chart'),rect=canvas.getBoundingClientRect();if(!rect.width||!state.detail)return;
  const dpr=window.devicePixelRatio||1;canvas.width=Math.round(rect.width*dpr);canvas.height=Math.round(rect.height*dpr);const c=canvas.getContext('2d');c.scale(dpr,dpr);
  const w=rect.width,h=rect.height,p={l:55,r:20,t:16,b:30},rows=state.detail.samples;const relative=$('units').value==='relative';const first=rows[0]?.state;
  const val=(row,j)=>Number.isFinite(row.state?.[j])?relative&&Number.isFinite(first?.[j])?(row.state[j]-first[j])*360/4096:row.state[j]:null;
  let min=Infinity,max=-Infinity;for(const row of rows)for(const j of state.selected){const v=val(row,j);if(v!==null){min=Math.min(min,v);max=Math.max(max,v);}}
  if(!Number.isFinite(min)){min=0;max=1;}if(min===max){min-=1;max+=1;}const margin=(max-min)*.08;min-=margin;max+=margin;
  const duration=Math.max(.001,state.detail.stats.duration_s);const x=t=>p.l+t/duration*(w-p.l-p.r),y=v=>h-p.b-(v-min)/(max-min)*(h-p.t-p.b);
  c.font='12px -apple-system,sans-serif';c.lineWidth=1;
  for(let i=0;i<=4;i++){const v=min+(max-min)*i/4;const yy=y(v);c.strokeStyle='#e9eef5';c.beginPath();c.moveTo(p.l,yy);c.lineTo(w-p.r,yy);c.stroke();c.fillStyle='#8b97aa';c.textAlign='right';c.fillText(v.toFixed(relative?1:0),p.l-9,yy+4);}
  for(let i=0;i<=4;i++){const t=duration*i/4;c.fillStyle='#8b97aa';c.textAlign='center';c.fillText(t.toFixed(1)+'s',x(t),h-8);}
  for(const j of state.selected){c.strokeStyle=colors[j];c.lineWidth=1.7;c.beginPath();let connected=false;for(const row of rows){const v=val(row,j);if(v===null){connected=false;continue;}if(!connected){c.moveTo(x(row.time_s),y(v));connected=true;}else c.lineTo(x(row.time_s),y(v));}c.stroke();}
  const active=rows[state.index];if(active){const xx=x(active.time_s);c.strokeStyle='#152744';c.lineWidth=1;c.setLineDash([4,4]);c.beginPath();c.moveTo(xx,p.t);c.lineTo(xx,h-p.b);c.stroke();c.setLineDash([]);}
}
for(let i=0;i<6;i++){const label=document.createElement('label'),check=document.createElement('input'),line=document.createElement('i');check.type='checkbox';check.checked=true;line.style.background=colors[i];check.onchange=()=>{check.checked?state.selected.add(i):state.selected.delete(i);drawChart();};label.append(check,line,document.createTextNode('ID '+(i+1)));$('legend').append(label);}
$('search').oninput=renderList;$('filter').onchange=renderList;$('reload').onclick=catalog;
$('play').onclick=play;$('prev').onclick=()=>seek(state.index-1);$('next').onclick=()=>seek(state.index+1);$('timeline').oninput=e=>seek(e.target.value);$('units').onchange=drawChart;
$('speed').onchange=()=>{if(state.playing){state.anchorTime=state.detail.samples[state.index].time_s;state.anchorClock=performance.now();}};
$('chart').onclick=event=>{if(!state.detail?.samples.length)return;const rect=event.currentTarget.getBoundingClientRect();const ratio=Math.max(0,Math.min(1,(event.clientX-rect.left-55)/(rect.width-75)));seek(nearestIndex(ratio*state.detail.stats.duration_s));};
$('validate').onclick=async()=>{if(!state.detail)return;const token=state.token;$('validate').disabled=true;$('validation-result').textContent='正在只读检查图像引用、数据维度与时序…';try{const data=await api('/api/validate?id='+encodeURIComponent(state.detail.id));if(token!==state.token)return;$('validation-result').className='validation-note'+(data.errors.length?' error':'');$('validation-result').textContent=data.errors.length?`发现 ${data.errors.length} 个问题：\n`+data.errors.slice(0,15).join('\n'):'格式与时序校验通过。\n仅表示格式检查无错误，不验证画面内容、实际抓取成功或硬件安全。';}catch(e){if(token===state.token)$('validation-result').textContent='检查失败：'+e.message;}finally{$('validate').disabled=false;}};
window.addEventListener('keydown',e=>{if(/INPUT|SELECT|TEXTAREA|BUTTON/.test(e.target.tagName))return;if(e.code==='Space'){e.preventDefault();play();}else if(e.code==='ArrowLeft'){e.preventDefault();seek(state.index-1);}else if(e.code==='ArrowRight'){e.preventDefault();seek(state.index+1);}});
new ResizeObserver(drawChart).observe($('chart'));catalog();
