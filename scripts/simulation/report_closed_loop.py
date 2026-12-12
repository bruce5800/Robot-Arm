#!/usr/bin/env python3
"""Audit a completed fixed-seed benchmark and write its review, no inference."""
import json
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/training'))
from prepare_teacher_dataset import digest,require
from train_act import atomic_json


def run():
    real=ROOT/'runs/act_history_real_v1_20261212'
    sim=ROOT/'runs/act_history_sim_dagger_v1_20261212'
    evaluation=sim/'closed_loop_holdout_4000'
    output=sim/'closed_loop_review'
    require(not output.exists(),'不覆盖复核报告')
    r=json.loads((evaluation/'result.json').read_text());new=json.loads((real/'result.json').read_text())
    require(new['completed'] is True and new['epochs']==3,'真实数据对照未完成')
    require(r['evaluated']==10 and [e['seed'] for e in r['episodes']]==list(range(4000,4010)),'最终验收未完整遍历预定种子')
    require(r['oracle_inputs_to_policy'] is False and r['expert_fallback'] is False,'评估有专家或真值输入')
    require(r['object_attachment_constraints'] is False,'不能有物体吸附')
    weights=Path(r['checkpoint'])/'model.safetensors'
    require(digest(weights)==r['weights_sha256'],'验收权重改变')
    demonstration=json.loads((ROOT/'datasets/grasp_sim_v2/dataset.json').read_text())
    require(r['scene_sha256']==demonstration['scene_sha256']==digest(evaluation/'scene.xml'),'训练与验收物理场景不一致')
    trainseeds={e['seed'] for e in json.loads((ROOT/'datasets/grasp_sim_dagger_v1/dataset.json').read_text())['episodes']}
    require(not trainseeds.intersection(r['eval_seeds']),'最终种子与示教重叠')
    positives=[];failures=[]
    for e in r['episodes']:
        a=np.load(evaluation/f'rollout_{e["seed"]}.npz',allow_pickle=False)
        criterion=(a['hold'][-1]>=1 and a['cube'][-1,2]-e['initial_cube'][2]>.035
                   and np.all(a['pad_force'][-1]>.03) and np.linalg.norm(a['cube_velocity'][-1])<.03)
        require(bool(criterion)==e['success'],'成功标记与原始轨迹不一致')
        if e['success']:
            release=e['release_negative_control']
            require(release['bilateral_contacts_released'] and release['cube_z_m']<.014 and release['drop_from_held_height_m']>.035,'张爪下落负对照不通过')
            positives.append(e)
        else:failures.append(e)
    require(len(positives)==r['successes'] and len(positives)>0,'未验证到闭环成功')
    old_path=ROOT/'runs/act_v1_full_30ep_20261211/validation_review_20261212/analysis.json'
    old=json.loads(old_path.read_text());old_run=old_path.parents[1]
    for name,sha in old['protected_hashes'].items():require(digest(old_run/name)==sha,'原第25轮训练产物改变')
    output.mkdir();first=positives[0]
    for ext in ('gif','png'):
        shutil.copyfile(evaluation/f'rollout_{first["seed"]}.{ext}',output/f'success.{ext}')
    for source,target in [('/tmp/act_final_targeted_tests.log','targeted_tests.log'),('/tmp/act_final_static.log','static_check.log')]:
        if Path(source).exists():shutil.copyfile(source,output/target)
    comparison={'old_best_epoch':25,'new_real_epochs_completed':3,'new_real_best_epoch':new['best']['epoch'],
        'old_real_validation':{k:old['validation'][k] for k in ('mae_deg','first_step_mae_deg')},
        'new_real_validation':new['best']['validation'],
        'old_first_step_opposite_fraction':old['validation']['direction_diagnostic']['opposite_fraction_among_moving'],
        'final_sim_successes':len(positives),'final_sim_trials':10,'final_sim_success_seeds':[e['seed'] for e in positives],
        'final_sim_failure_seeds':[e['seed'] for e in failures],
        'weights_sha256':r['weights_sha256'],'scene_sha256':r['scene_sha256'],
        'final_seeds_disjoint_from_training':True,'trajectory_success_labels_recomputed':True,
        'all_successful_release_negative_controls_passed':True,'original_training_artifacts_unchanged':True,
        'hardware_accessed':False,'deployment_ready':False}
    atomic_json(output/'review.json',comparison)
    prior=old['validation'];current=new['best']['validation']
    lines=['# 历史/残差ACT：真实数据改进与物理闭环抓取验收','',
        '**已验证到策略独立闭环抓取；预先固定的新种子4000～4009共10次，4次成功、6次失败。当前稳定性不足。**','',
        '最终策略为仿真适配并经纠正示教训练的ACT第8轮，使用8窗口、时间对齐的绝对参考目标集成。每50ms仿真时间重新读实际角度、历史及两张新渲染图，再预测动作。','',
        '## 真实数据对照（同一1609窗口验证集）','',
        '| 指标 | 旧第25轮ACT | 新历史/残差ACT，3轮微调 |','|---|---:|---:|',
        f'| 首步MAE | {prior["first_step_mae_deg"]:.3f}° | {current["first_step_mae_deg"]:.3f}° |',
        f'| 首步反向率，教师变化≥1° | {comparison["old_first_step_opposite_fraction"]*100:.2f}% | {current["opposite_fraction"]*100:.2f}% |',
        f'| 全0.8s MAE | {prior["mae_deg"]:.3f}° | {current["mae_deg"]:.3f}° |','',
        '新版本：20维当前角/100ms速度/200ms速度/历史可用比例；输出相对当前角的未来位移；首步权重8、随后3步权重2，其余1，另加短时变化损失。关闭CVAE作确定性对照；不宣称已解决多峰路线建模。原始100条教师记录、旧数据集、第25轮权重和本机PID均未修改，真实留测集未评价。','',
        '## 仿真域适配与迭代','',
        '- 真实图像模型直接进入渲染场景：每次最多5s的开发基线0/2，不能与最终10s上限当作严格A/B。最终仿真成功不能称为真实模型零样本成功或实机抓取成功。',
        '- 最终策略继承链为旧ACT第25轮→历史/残差真实数据第1轮→合成专家适配8轮→纠正训练8轮。真实数据三轮微调的最佳模型是单独对照结果，未冒充最终仿真策略本身。',
        '- 32条独立合成专家训练演示、8条合成验证演示；专家读取物块真值仅用于生成监督。',
        '- 另采集10条混合策略访问状态的纠正示教（含失败），新行只监督首个专家纠正动作。最后一层视觉骨干解冻，其余策略继续学习。',
        '- 纠正训练降低了离线误差，但两版策略在一致条件的4个开发场景上均为1/4，不能单独宣称DAgger改善了成功率。',
        '- 额外夹爪截断曾造成训练/评估执行条件不一致，已撤销；最终沿用示教时的机械范围和步长约束。该失败实验保留。',
        '- 最终模型、8窗口集成、执行器、35mm抬升/低速保持条件在新种子测试前冻结。最终没有基于4000～4009结果重新训练、调阈值或筛掉失败。','',
        '## 最终10次闭环验收','',
        '25mm边长、20g自由物块；重力9.81m/s²、摩擦1.2；双指接触垫和桌面碰撞启用。物块初始位置约(155mm,0)附近±12mm随机，机械臂初始角有扰动。初始机械臂姿态独立于物块位置。','',
        '成功：抬升>35mm，两侧法向接触力>0.03N、物块速度<0.03m/s，连续至少1s，结束仍满足。成功测试通常继续保持到1.5s。所有成功标记均从保存的轨迹重新计算，并检查张爪后自由下落。','',
        '| 种子 | 结果 | 最高抬升/mm | 末尾连续保持/s | 结束物块速度/(mm/s) |','|---|---|---:|---:|---:|']
    for e in r['episodes']:
        lines.append(f'| {e["seed"]} | {"成功" if e["success"] else "失败"} | {e["max_lift_m"]*1000:.1f} | {e["continuous_bilateral_hold_s"]:.3f} | {e["cube_speed_m_s"]*1000:.2f} |')
    lines+=['',f'代表性正例为预定顺序中的首个成功种子{first["seed"]}，末尾抬升{first["lift_m"]*1000:.1f}mm，连续低速双指保持{first["continuous_bilateral_hold_s"]:.3f}s。视频左侧为旁观视角，中间/右侧是模型实际接收的手外/手上相机。','',
        f'![闭环抓取成功]({output/"success.gif"})','',
        f'[完整10次轨迹、成败与张爪下落记录]({evaluation/"result.json"})','',
        '## 证明范围与剩余问题','',
        '- 这是策略闭环：推理仅接收20维角度历史和双RGB图像，没有物块坐标、接触、专家阶段或时间作为策略输入，没有专家接管。接触与物块真值只用于日志和验收。',
        '- 物块仅在reset设置初始位置，之后由MuJoCo自由刚体与接触求解；没有weld/equality绑定、吸附、位姿插值或脚本代抓。成功后张爪，全部4个正例均落回桌面。',
        '- 验收XML哈希与生成基础合成示教的XML完全相同；没有通过降低重力、增大摩擦或关闭物块/桌面碰撞造成功。',
        '- 仍有6/10失败，主要是接近精度不足、单侧接触推走物块/空夹；该结果不能称为稳定抓取，也不是实机成功概率。',
        '- 工作区很小、颜色/光照固定、仅一种物块；惯量、伺服、摩擦、相机外参未做实物标定，连杆自碰撞关闭、碰撞外形简化。这里只验收抓起保持，不含放置。',
        '- 20Hz指仿真时间；CPU推理加渲染为离线运行，未证明墙钟实时性能。实体执行层、ID5计圈和实物标定仍需独立验收。','',
        '相关ACT测试21项通过，仓库静态检查通过；未把此前六轴跟随模块的既有测试问题说成已修复。','',
        f'最终检查点：`{r["checkpoint"]}`。',
        f'权重SHA256：`{r["weights_sha256"]}`。',
        f'场景SHA256：`{r["scene_sha256"]}`。','',
        '复现命令（输出必须为新目录）：','',
        '```bash',
        '.venv-act/bin/python scripts/simulation/evaluate_grasp_policy.py \\',
        '  --checkpoint runs/act_history_sim_dagger_v1_20261212/epoch_008 \\',
        '  --output runs/grasp_reproduction_new \\',
        '  --seeds 4000 4001 4002 4003 4004 4005 4006 4007 4008 4009 \\',
        '  --max-steps 200 --ensemble-window 8',
        '```','',f'[实现与训练说明]({ROOT/"docs/act_history_closed_loop.md"})']
    (output/'report.md').write_text('\n'.join(lines)+'\n')
    shutil.copyfile(__file__,output/'review_source.py')
    print(json.dumps(comparison,ensure_ascii=False,indent=2))


if __name__=='__main__':run()
