#!/usr/bin/env python3
"""Recompute the finite multi-position acceptance and publish local artifacts."""
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np
from PIL import Image,ImageDraw,ImageFont,ImageSequence

from grasp_env import ROOT,GraspEnv
from act_direction_sim import reference_to_sim
sys.path.insert(0,str(ROOT/'scripts/training'))
from prepare_teacher_dataset import require,digest
from train_act import atomic_json

BASE=ROOT/'runs/act_multisite_v2_20261212'


def audit(folder,expected):
    r=json.loads((folder/'result.json').read_text())
    require(r['evaluated']==expected and len(r['episodes'])==len(r['planned_cases'])==expected,'评估未完成')
    require(r['successes']==expected and not r['oracle_input'] and not r['expert_fallback'],'有失败或真值/专家输入')
    require(digest(Path(r['checkpoint'])/'model.safetensors')==r['weights_sha256'],'评估权重改变')
    require(r['scene_sha256']==digest(folder/'scene.xml'),'评估场景改变')
    for e in r['episodes']:
        a=np.load(folder/(e['name']+'.npz'),allow_pickle=False)
        physical=(a['hold'][-1]>=1 and a['cube'][-1,2]-e['initial_cube'][2]>.035
                  and np.all(a['pad_force'][-1]>.03) and np.linalg.norm(a['velocity'][-1])<.03)
        require(physical and e['success'],'成功标记不能由物理轨迹重现')
        drop=e['release_control'];require(drop['released'] and drop['cube_z_m']<.014 and drop['drop_m']>.035,'张爪负对照失败')
    return r


def closing_error(env,path,initial_cube):
    import mujoco
    a=np.load(path,allow_pickle=False);q=reference_to_sim(a['state'][:,:6],env.robot,env.mapping)
    indices=np.flatnonzero(q[:,5]<.45);i=int(indices[0]) if len(indices) else len(q)-1
    env.data.qpos[:6]=q[i];mujoco.mj_forward(env.model,env.data)
    before=np.asarray(initial_cube) if i==0 else a['cube'][i-1]
    R=env.data.site_xmat[env.site_id].reshape(3,3)
    return {'height_above_cube_mm':float((env.anchor[2]-before[2])*1000),
            'lateral_y_minus_cube_mm':float((env.anchor[1]-before[1])*1000),
            'tilt_deg':float(np.rad2deg(np.arccos(np.clip(-R[2,2],-1,1))))}


def montage(folder,out):
    names=['wide7_0_0','wide7_0_6','wide7_6_0','wide7_6_6']
    labels=['x=132mm, y=-25mm','x=180mm, y=-25mm','x=132mm, y=25mm','x=180mm, y=25mm']
    clips=[]
    for name in names:
        frames=[];times=[];elapsed=0
        with Image.open(folder/(name+'.gif')) as gif:
            for f in ImageSequence.Iterator(gif):
                frames.append(f.convert('RGB').crop((0,30,256,222)).resize((384,288)))
                elapsed+=f.info.get('duration',100);times.append(elapsed)
        clips.append((frames,np.array(times)))
    try:font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',18)
    except OSError:font=ImageFont.load_default()
    result=[]
    for t in range(0,max(int(x[1][-1]) for x in clips),100):
        canvas=Image.new('RGB',(768,640),(23,29,37));draw=ImageDraw.Draw(canvas)
        for i,(frames,times) in enumerate(clips):
            k=min(int(np.searchsorted(times,t,side='right')),len(frames)-1)
            x=(i%2)*384;y=(i//2)*320;draw.text((x+10,y+6),labels[i],font=font,fill='white');canvas.paste(frames[k],(x,y+30))
        result.append(canvas)
    result[0].save(out/'four_corners.gif',save_all=True,append_images=result[1:],duration=100,loop=0)
    result[-1].save(out/'four_corners.png')


def run():
    out=BASE/'review';require(not out.exists(),'不覆盖报告')
    specs=[('old_regression_v1',10),('dev_grid5',25),('holdout79_v1',79),('expanded25_v1',25),('final_wide79_v1',79)]
    results={name:audit(BASE/name,count) for name,count in specs};final=results['final_wide79_v1']
    source=json.loads((ROOT/'datasets/grasp_sim_v2/dataset.json').read_text())
    require(all(r['scene_sha256']==source['scene_sha256'] for r in results.values()),'物理场景与原基准不一致')
    require(len({r['weights_sha256'] for r in results.values()})==1,'验收中更换了模型')
    plan=json.loads((BASE/'frozen_wide79_cases.json').read_text())
    require(plan==final['planned_cases'],'最终预定位置变化')
    dataset=json.loads((ROOT/'datasets/visual_goal_v2/dataset.json').read_text());seen={e['seed'] for e in dataset['episodes']}
    require(not seen.intersection(e['seed'] for e in plan),'最终种子进入训练/验证')
    for e in plan:
        require(all(np.linalg.norm(np.asarray(e['xy'])-q['initial_xy'])>1e-8 for q in dataset['episodes']),'最终位置与训练位置完全重复')
    negatives={}
    for name in ('negative_blank','negative_phase0'):
        r=json.loads((BASE/name/'result.json').read_text());require(r['evaluated']==1 and r['successes']==0,'负对照出现成功')
        negatives[name]=r['episodes'][0]
    oldfolder=ROOT/'runs/act_history_sim_dagger_v1_20261212/closed_loop_holdout_4000'
    old=json.loads((oldfolder/'result.json').read_text());reg={e['seed']:e for e in results['old_regression_v1']['episodes']}
    env=GraspEnv();comparison=[]
    for e in old['episodes']:
        if e['success']:continue
        before=closing_error(env,oldfolder/f'rollout_{e["seed"]}.npz',e['initial_cube'])
        after=closing_error(env,BASE/'old_regression_v1'/f'old_{e["seed"]}.npz',reg[e['seed']]['initial_cube'])
        comparison.append({'seed':e['seed'],'old':before,'new':after,'new_success':reg[e['seed']]['success']})
    env.close();out.mkdir()
    all_episodes=[e for r in results.values() for e in r['episodes']]
    unique={tuple(np.round(e['initial_cube'][:2],6)) for e in all_episodes}
    summary={'kind':final['kind'],'benchmark_counts':{k:{'successes':v['successes'],'trials':v['evaluated']} for k,v in results.items()},
        'frozen_policy_total_trials':len(all_episodes),'unique_initial_xy_rounded_1um':len(unique),
        'final_grid_successes':sum(e['success'] for e in final['episodes'] if e['name'].startswith('wide7_')),
        'final_random_successes':sum(e['success'] for e in final['episodes'] if e['name'].startswith('wide_random_')),
        'final_seeds_and_positions_not_in_training':True,'workspace_xy_mm':[[132,180],[-25,25]],
        'all_trajectory_success_labels_recomputed':True,'all_release_controls_passed':True,'negative_controls':negatives,
        'old_six_failures_comparison':comparison,'weights_sha256':final['weights_sha256'],'scene_sha256':final['scene_sha256'],
        'raw_image_encoder':False,'perception':'known red25mm cube RGB geometry with exact synthetic calibration',
        'learned_component':'ACT stage selection and camera-relative XY correction','execution':'IK, cartesian interpolation, robot-model gravity feedforward, grip pose latch',
        'hardware_accessed':False,'deployment_ready':False,
        'optional_lost_vision_hold_retest':{'executed':False,'reason':'automatic approval review could not complete because of account usage limit',
            'unverified_change_reverted':True,'current_evaluator_matches_frozen_test_source':True}}
    atomic_json(out/'review.json',summary);montage(BASE/'final_wide79_v1',out)
    for p in ('/tmp/multisite_targeted_tests.log','/tmp/multisite_static.log'):
        if Path(p).exists():shutil.copyfile(p,out/Path(p).name)
    lines=['# 多位置闭环抓取：失败分析、优化与最终验收','',
        '**原6次失败全部修复；最终扩大工作区的49点网格49/49、30个随机新位置30/30，均达到物理抓起和低速双指保持条件。**','',
        '**达标的是新分层方案：已知目标的RGB几何定位＋轻量ACT阶段/修正量预测＋IK执行。原始端到端关节ACT保留为4/10对照，不能把这里的结果说成原模型或实机已达100%。**','',
        '## 原六次为什么失败','',
        '按同一夹爪反馈阈值（角度降到0.45rad以下）对齐，比较该时刻的抓取参考点与物块中心。原轨迹多数在仍高出约20mm时闭合，同时末端倾斜约6～7°，随后单侧碰撞将物块推走。Y为参考点相对物块的世界坐标偏差，新策略保留3mm固定指侧余量。','',
        '| 旧失败种子 | 原闭合高度差/mm | 新闭合高度差/mm | 原倾斜/° | 新倾斜/° | 新结果 |','|---|---:|---:|---:|---:|---|']
    for e in comparison:lines.append(f'| {e["seed"]} | {e["old"]["height_above_cube_mm"]:.2f} | {e["new"]["height_above_cube_mm"]:.2f} | {e["old"]["tilt_deg"]:.2f} | {e["new"]["tilt_deg"]:.2f} | 成功 |')
    lines+=['','直接增加原模型轮次/只看离线误差没有保证空间对齐。新的表示把阶段选择离散化，避免“下降、闭合、抬起”的中间平均动作，同时由几何控制明确保持下向姿态。','',
        '## 改了什么','',
        '1. 双相机按红色像素定位已知25mm方块，利用已知桌面与相机标定拟合水平位置；不读取仿真物块坐标。',
        '2. 轻量ACT（674,950参数）接收36维因果本体/命令历史、10维相机估计特征，学习四个动作阶段和水平修正量；不是原始RGB编码器。',
        '3. 四个阶段对应公开的动作基元：上方对齐、下降、闭合、抬起保持。阶段由ACT输出选择；执行器不会自动推进阶段。',
        '4. 以相机位置锚定水平目标，采用3mm固定指侧余量；模型选择闭合后锁住已选择的抓取XY，防止追随被夹物块形成反馈漂移。锁的是机器人目标，不是物块。',
        '5. 笛卡尔每步最多4mm，保持末端朝下，IK转换为关节目标；加入已知合成机器人模型的重力前馈。机械限位、力矩上限和原物理接触保留。',
        '开发时，新增示教执行器曾因关节插值绕弧误触恢复而仅5/25可行；单加重力前馈仍为5/25。改为笛卡尔小步跟踪后，专家可行性基线25/25。这是执行层诊断，不作为ACT成功结果。','',
        '## 训练与测试隔离','',
        '新分支单独使用80条合成训练、16条合成验证演示，输入是实际渲染图像提取的估计量；物块真值只用于专家动作监督和评分。原100条真实教师记录与旧权重未改写。',
        '轻量ACT训练60轮，按离线验证损失选第59轮；验证首阶段准确率99.75%，水平修正量MAE约0.044mm。后者是修正量预测误差，不是整体视觉定位或实机精度。',
        '所有正向测试使用同一冻结权重，最终位置/种子在测试前写入固定清单，与训练/验证无完全相同的位置或种子；最终测试没有据结果再次调参或训练。','',
        '| 试验组 | 成功/总数 |','|---|---:|']
    for name,r in results.items():lines.append(f'| {name} | {r["successes"]}/{r["evaluated"]} |')
    lines += ['',f'冻结分层策略的正向测试合计{len(all_episodes)}/{len(all_episodes)}次，包含回归和不同初始关节扰动；按1µm舍入有{len(unique)}个不同初始XY。该合计不含旧模型失败、专家开发失败或负对照。','',
        '最终工作区：x=132～180mm、y=−25～25mm，桌面高度固定。有限网格与随机样本通过不构成对连续空间、任意物体和任意扰动的数学保证。','',
        '## 最终79次的物理证据','',
        '保持原判据：自由物块抬升>35mm，两指法向接触力均>0.03N，物块速度<0.03m/s，连续≥1s且结束仍满足；实际通常保持约1.5s。所有结果从保存轨迹重算，所有成功后张爪均自由落回桌面。',
        '重力9.81m/s²、质量20g、摩擦1.2、桌面/手指接触均未放宽。XML物理场景哈希与旧基准完全一致，没有吸附、weld、重置后的物块位姿写入或专家接管。',
        '四个角落的独立试验如下，面板结束后停在最后一帧：','',f'![四角闭环抓取]({out/"four_corners.gif"})','',
        '[最终全部79次结果与轨迹](../final_wide79_v1/result.json)','',
        '关闭RGB时没有有效目标观测，不会由隐藏脚本继续抓取；该负对照存在保持漂移/单侧接触，不能视为稳定保持或安全停机验收。强制阶段始终为“上方对齐”时也无法抓取。两个负对照均0/1，验证必要链路，不证明网络学会了通用图像定位。','',
        '额外的“视觉丢失时保持已知末端目标”复测因自动审批检查遇到账户用量上限而未执行，相关未验证改动已撤回。当前评估代码与完成79/79验收时保存的版本逐字一致；正向验收不依赖该额外测试。','',
        '## 局限与实机边界','',
        '- 明确依赖红色方块、已知尺寸、桌面平面与准确的合成相机标定；未验证任意颜色、遮挡、物体姿态和形状。',
        '- 本次是单物块抓起保持，未做放置、持续多目标或突发外力扰动验收。',
        '- 运动学、惯量、摩擦、伺服和相机未做实物辨识，连杆自碰撞仍关闭；保持不可直接部署。',
        '- 改进同时包含感知先验、动作表示和执行器，不能把收益全部归于ACT训练。',
        '- 20Hz为仿真控制时间，不承诺实体墙钟实时性能。','',
        f'权重：`{final["checkpoint"]}`。',f'权重SHA256：`{final["weights_sha256"]}`。',f'物理场景SHA256：`{final["scene_sha256"]}`。','',
        '完整复现命令见[分层方案说明](../../../docs/visual_goal_act_v2.md)。']
    (out/'report.md').write_text('\n'.join(lines)+'\n');shutil.copyfile(__file__,out/'report_source.py')
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':run()
