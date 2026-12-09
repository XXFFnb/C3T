"""Paired descriptive statistics, supplement-ready figures and evidence-only report."""
import argparse
import json
from pathlib import Path
from .common import (ROOT, PACKAGE, DEFAULT, METHODS, LABELS, PAIRS, MAIN, TOP3, ORIGIN, BASE,
                     require, read, write, sha, csv_write, rows, setup, guard)

CORE = ('R_sign','R_align','delta_norm_mean','signed_q_mean','polarity_violation_rate','Task_Accuracy')


def moments(x):
    import numpy as np
    return float(np.mean(x)),float(np.std(x,ddof=1)) if len(x)>1 else None


def group_means(values, labels, rivals):
    import numpy as np
    i,j,k = np.nonzero(values['mask'])
    group = {'concept':k,'true_class':labels[i],'rival_class':rivals[i,j],'rival_rank':j+1,
             'class_pair':labels[i]*200+rivals[i,j]}
    result = {}
    for kind, code in group.items():
        ids = np.unique(code)
        counts = np.bincount(code)
        sums = {name:np.bincount(code,weights=v[values['mask']],minlength=len(counts))
                for name,v in [('R_sign',(values['signed_q']>0).astype(float)),('R_align',values['alignment']),
                               ('delta_norm_mean',values['delta_norm']),('signed_q_mean',values['signed_q'])]}
        result[kind]={int(g):dict(valid_triples=int(counts[g]),**{n:float(a[g]/counts[g]) for n,a in sums.items()}) for g in ids}
    return result


def collect(out):
    import numpy as np
    from .metrics import summary
    seal=read(out/'COMPLETE.json')
    require(seal['status']=='COMPLETE' and seal['CUDA_initialized'] is False and seal['input_hashes_unchanged'], 'complete CPU evaluation')
    data={}
    for key,digest in seal['artifact_sha256'].items():
        require(sha(out/key)==digest, 'geometry seal '+key)
        with np.load(out/key,allow_pickle=False) as packed:
            data[key.removesuffix('.npz')]={k:packed[k] for k in packed.files}
    base=data['seed0_B']
    for seed in range(4):
        for arm in METHODS:
            current=data[f'seed{seed}_{arm}']
            require(np.array_equal(current['image_ids'],base['image_ids']) and np.array_equal(current['labels'],base['labels']), 'image pairing')
            for name in ('mask','rivals','semantic_sign'):
                require(np.array_equal(current[name],data[f'seed{seed}_B'][name]),'shared fixed coordinates '+name)
    partition={'VAL1198':np.arange(1198),'VAL1197':np.flatnonzero(base['image_ids'][:1198]!='3310'),
               'TRAIN_L600':np.arange(1198,1798)}
    require(len(partition['VAL1197'])==1197,'explicit known duplicate exclusion')
    seeds,groups,images=[],[],[]
    group_cache={}
    for part,index in partition.items():
        for ref,top in [('fixed_B_Top1',1),('fixed_B_Top3',3)]:
            for seed in range(4):
                for arm in METHODS:
                    v=data[f'seed{seed}_{arm}']
                    view={k:v[k][index,:top] for k in ('mask','signed_q','alignment','delta_norm','v_norm','defined','zero_delta','zero_v')}
                    item=dict(partition=part,reference=ref,seed=seed,method=arm,images=len(index),**summary(view))
                    task_logits=v['historical_VAL_logits'] if part.startswith('VAL') else v['logits']
                    item['Task_Accuracy']=float((task_logits[index].argmax(1)==v['labels'][index]).mean())
                    item['CPU_Task_Accuracy']=float((v['logits'][index].argmax(1)==v['labels'][index]).mean())
                    item['task_source']='historical_saved_GPU_predictions' if part.startswith('VAL') else 'CPU_in_sample_forward'
                    # Norm among all image-concept pairs, independent of how many rivals have opposite slots.
                    item['all_image_concept_delta_norm_mean']=float(v['all_context_delta_norm'][index].mean())
                    seeds.append(item)
                    labels,rivals=v['labels'][index],v['rivals'][index,:top]
                    grouped=group_means(view,labels,rivals)
                    group_cache[part,ref,seed,arm]=grouped
                    for kind,mapping in grouped.items():
                        for group_id,stats in mapping.items():
                            groups.append(dict(partition=part,reference=ref,seed=seed,method=arm,
                                               group_type=kind,group_id=group_id,**stats))
                    # Retain per-image paired coordinates, without treating images x seeds as independent trials.
                    if part!='VAL1197':
                        for row,old_index in enumerate(index):
                            n=int(view['mask'][row].sum())
                            images.append(dict(partition=part,reference=ref,seed=seed,method=arm,
                                image_id=str(v['image_ids'][old_index]),true_class=int(labels[row]),
                                excluded_from_VAL1197=bool(part=='VAL1198' and str(v['image_ids'][old_index])=='3310'),
                                valid_triples=n,
                                R_sign=float((view['signed_q'][row][view['mask'][row]]>0).mean()) if n else None,
                                R_align=float(view['alignment'][row][view['mask'][row]].mean()) if n else None,
                                delta_norm_mean=float(view['delta_norm'][row][view['mask'][row]].mean()) if n else None,
                                CPU_task_correct=bool(v['logits'][old_index].argmax()==labels[row]),
                                historical_task_correct=bool(v['historical_VAL_logits'][old_index].argmax()==labels[row])
                                    if part=='VAL1198' else None))
    lookup={(r['partition'],r['reference'],r['seed'],r['method']):r for r in seeds}
    paired=[];group_paired=[]
    for part in partition:
        for ref in ('fixed_B_Top1','fixed_B_Top3'):
            for seed in range(4):
                for new,old in PAIRS:
                    a,b=lookup[part,ref,seed,new],lookup[part,ref,seed,old]
                    require(a['valid_triples']==b['valid_triples'],'paired denominators')
                    paired.append(dict(partition=part,reference=ref,seed=seed,comparison=f'{new}-{old}',
                        valid_triples=a['valid_triples'],**{m:a[m]-b[m] for m in CORE},
                        accuracy_up_sign_down=bool(a['Task_Accuracy']>b['Task_Accuracy'] and a['R_sign']<b['R_sign']),
                        accuracy_up_alignment_down=bool(a['Task_Accuracy']>b['Task_Accuracy'] and a['R_align']<b['R_align'])))
                    ga,gb=group_cache[part,ref,seed,new],group_cache[part,ref,seed,old]
                    for kind in ga:
                        require(set(ga[kind])==set(gb[kind]),'paired subgroup support')
                        for gid in ga[kind]:
                            av,bv=ga[kind][gid],gb[kind][gid]
                            require(av['valid_triples']==bv['valid_triples'],'paired subgroup denominator')
                            group_paired.append(dict(partition=part,reference=ref,seed=seed,comparison=f'{new}-{old}',
                                group_type=kind,group_id=gid,valid_triples=av['valid_triples'],
                                **{m:av[m]-bv[m] for m in ('R_sign','R_align','delta_norm_mean','signed_q_mean')}))
    aggregate=[]
    for part in partition:
        for ref in ('fixed_B_Top1','fixed_B_Top3'):
            for arm in METHODS:
                rr=[lookup[part,ref,s,arm] for s in range(4)]
                item=dict(partition=part,reference=ref,method=arm,seeds=4,
                          valid_triples_min=min(x['valid_triples'] for x in rr),valid_triples_max=max(x['valid_triples'] for x in rr))
                for m in CORE+('R_align_defined_only','all_image_concept_delta_norm_mean'):
                    item[m+'_mean'],item[m+'_sample_SD']=moments([x[m] for x in rr])
                aggregate.append(item)
    pair_aggregate=[]
    for part in partition:
        for ref in ('fixed_B_Top1','fixed_B_Top3'):
            for new,old in PAIRS:
                rr=[r for r in paired if (r['partition'],r['reference'],r['comparison'])==(part,ref,f'{new}-{old}')]
                item=dict(partition=part,reference=ref,comparison=f'{new}-{old}',seeds=4)
                for m in CORE:
                    item[m+'_mean'],item[m+'_sample_SD']=moments([x[m] for x in rr])
                    item[m+'_positive_seeds']=sum(x[m]>0 for x in rr)
                item['accuracy_up_sign_down_seeds']=sum(x['accuracy_up_sign_down'] for x in rr)
                item['accuracy_up_alignment_down_seeds']=sum(x['accuracy_up_alignment_down'] for x in rr)
                pair_aggregate.append(item)
    # Across-seed subgroup deltas use each seed once; absent groups are explicitly counted.
    buckets={}
    for r in group_paired:
        key=tuple(r[k] for k in ('partition','reference','comparison','group_type','group_id'))
        buckets.setdefault(key,[]).append(r)
    group_aggregate=[]
    for key,rr in buckets.items():
        item=dict(zip(('partition','reference','comparison','group_type','group_id'),key))
        item.update(seeds_observed=len(rr),valid_triples_min=min(r['valid_triples'] for r in rr),
                    valid_triples_max=max(r['valid_triples'] for r in rr))
        for m in ('R_sign','R_align','delta_norm_mean','signed_q_mean'):
            item[m+'_mean'],item[m+'_sample_SD']=moments([r[m] for r in rr])
            item[m+'_negative_seeds']=sum(r[m]<0 for r in rr)
        group_aggregate.append(item)
    sensitivity=[]
    for r in seeds:
        if r['partition']!='VAL1198':continue
        drop=lookup['VAL1197',r['reference'],r['seed'],r['method']]
        sensitivity.append(dict(seed=r['seed'],method=r['method'],reference=r['reference'],excluded_val_id=3310,
                                removed_valid_triples=r['valid_triples']-drop['valid_triples'],
                                **{m:drop[m]-r[m] for m in CORE}))
    tables=dict(per_seed=seeds,summary=aggregate,paired_per_seed=paired,paired_summary=pair_aggregate,
                subgroups_per_seed=groups,subgroup_paired_per_seed=group_paired,subgroup_paired_summary=group_aggregate,
                per_image=images,duplicate_sensitivity=sensitivity)
    for name,content in tables.items():csv_write(out/(name+'.csv'),content)
    return data,tables


def figures(out,data,tables):
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,
                         'pdf.fonttype':42,'svg.fonttype':'none','savefig.bbox':'tight'})
    folder=out/'figures';folder.mkdir(exist_ok=True)
    colors=dict(zip(METHODS,['#4c78a8','#f2a541','#54a24b','#b279a2']))
    titles={'fixed_B_Top1':'Fixed B Top-1 rivals','fixed_B_Top3':'Fixed B Top-3 rivals'}
    ticklabels=['B','C','C3T\nTop-1','C3T\nTop-3']
    def save(fig,name):
        for suffix in ('pdf','svg'):
            fig.savefig(folder/(name+'.'+suffix))
        fig.savefig(folder/(name+'.png'),dpi=140)
        plt.close(fig)
    fig,axes=plt.subplots(3,2,figsize=(6.9,6.8),layout='constrained')
    specs=[('R_sign',100,'Polarity sign agreement (%)'),('R_align',1,'Directional alignment'),
           ('delta_norm_mean',1,r'Mean $\|\Delta\|_2$')]
    for col,ref in enumerate(titles):
        rr=[r for r in tables['per_seed'] if r['partition']=='VAL1198' and r['reference']==ref]
        for row,(metric,scale,label) in enumerate(specs):
            ax=axes[row,col]
            for seed in range(4):
                vals=[next(r[metric]*scale for r in rr if r['seed']==seed and r['method']==arm) for arm in METHODS]
                ax.plot(range(4),vals,c='.78',lw=.6,zorder=1)
            for j,arm in enumerate(METHODS):
                vals=np.array([r[metric]*scale for r in rr if r['method']==arm])
                ax.errorbar(j,vals.mean(),yerr=vals.std(ddof=1),fmt='o',color=colors[arm],capsize=3,zorder=3)
                ax.scatter(j+np.linspace(-.09,.09,4),vals,c=colors[arm],s=12,alpha=.6,zorder=2)
            ax.set_xticks(range(4),ticklabels);ax.set_ylabel(label)
            ax.grid(axis='y',alpha=.2)
            if row==0:ax.set_title(titles[ref])
    fig.suptitle('CUB VAL1198: same triples for all methods; mean ± sample SD (4 FT seeds)',fontsize=10)
    save(fig,'heldout_polarity_overview')
    fig,axes=plt.subplots(2,2,figsize=(6.9,4.8),layout='constrained')
    comparisons=[f'{a}-{b}' for a,b in PAIRS]
    names=['Top-1 − B','Top-3 − B','Top-1 − C','Top-3 − C']
    for col,ref in enumerate(titles):
        for row,(metric,scale,label) in enumerate(specs[:2]):
            ax=axes[row,col];ax.axvline(0,c='.45',lw=.8)
            for j,comp in enumerate(comparisons):
                vals=np.array([r[metric]*scale for r in tables['paired_per_seed']
                               if (r['partition'],r['reference'],r['comparison'])==('VAL1198',ref,comp)])
                ax.errorbar(vals.mean(),j,xerr=vals.std(ddof=1),fmt='o',c=colors[comp[0]],capsize=3)
                ax.scatter(vals,j+np.linspace(-.09,.09,4),s=12,c=colors[comp[0]],alpha=.65)
            ax.set_yticks(range(4),names);ax.invert_yaxis();ax.grid(axis='x',alpha=.2)
            ax.set_xlabel('Δ '+('sign agreement (pp)' if metric=='R_sign' else 'directional alignment'))
            if row==0:ax.set_title(titles[ref])
    fig.suptitle('Paired changes on VAL1198; each dot is one FT seed',fontsize=10)
    save(fig,'heldout_paired_changes')
    fig,axes=plt.subplots(1,3,figsize=(7.1,2.65),layout='constrained')
    for ax,(metric,label) in zip(axes,[('signed_q',r'Signed sensitivity $tq$'),
                                    ('alignment',r'$t\cos(v,\Delta)$'),('delta_norm',r'$\|\Delta\|_2$')]):
        arrays={arm:[data[f'seed{s}_{arm}'][metric][:1198][data[f'seed{s}_{arm}']['mask'][:1198]]
                     for s in range(4)] for arm in METHODS}
        grid=np.unique(np.concatenate([np.quantile(a,np.linspace(0,1,513)) for aa in arrays.values() for a in aa]+[np.array([0.])]))
        for arm in METHODS:
            cdf=np.mean([np.searchsorted(np.sort(a),grid,side='right')/len(a) for a in arrays[arm]],axis=0)
            ax.plot(grid,cdf,c=colors[arm],lw=1.4,label=LABELS[arm])
        if metric=='signed_q':ax.set_xscale('symlog',linthresh=.1)
        if metric=='alignment':ax.set_xlim(-1,1)
        ax.set_xlabel(label);ax.set_ylim(0,1);ax.grid(alpha=.2)
    axes[0].set_ylabel('Mean within-seed empirical CDF')
    axes[-1].legend(fontsize=7,loc='lower right')
    fig.suptitle('VAL1198, fixed B Top-3: full distribution ranges, equal seed weights',fontsize=10)
    save(fig,'heldout_geometry_distributions')


def display(mean,sd,scale=1,digits=4):
    return f'{mean*scale:.{digits}f} ± {sd*scale:.{digits}f}'


def md_table(headers,content):
    def cell(value):return str(value).replace('|',r'\|')
    return '\n'.join(['| '+' | '.join(map(cell,headers))+' |','| '+' | '.join('---' for _ in headers)+' |']+
                     ['| '+' | '.join(map(cell,r))+' |' for r in content])


def latex(out,tables):
    summary=tables['summary'];paired=tables['paired_summary']
    chunks=['% Auto-generated from the sealed CPU evaluation; no result selection.',
            '% Requires \\usepackage{booktabs}. SD is sample SD across FT0--FT3, not an image-level SE.']
    def value(r,metric,scale=1,digits=4):
        return '$'+display(r[metric+'_mean'],r[metric+'_sample_SD'],scale,digits).replace(' ± ',r' \pm ')+'$'
    for part in ('VAL1198','VAL1197'):
        chunks.extend([r'\begin{table}[t]',r'\centering',r'\small',r'\begin{tabular}{llrrrr}',r'\toprule',
                       r'Reference & Method & $R_{\rm sign}$ (\%) & $R_{\rm align}$ & $\|\Delta\|_2$ & Task (\%) \\',r'\midrule'])
        for ref in ('fixed_B_Top1','fixed_B_Top3'):
            for arm in METHODS:
                r=next(x for x in summary if (x['partition'],x['reference'],x['method'])==(part,ref,arm))
                chunks.append(' & '.join(['B Top-'+('1' if ref.endswith('1') else '3'),LABELS[arm],
                              value(r,'R_sign',100,2),value(r,'R_align'),value(r,'delta_norm_mean',1,3),value(r,'Task_Accuracy',100,2)])+r' \\')
            if ref.endswith('1'):chunks.append(r'\midrule')
        chunks.extend([r'\bottomrule',r'\end{tabular}',
            r'\caption{Held-out polarity on CUB '+part+r'. Mean $\pm$ sample SD over four FT seeds of StageA0 at fixed epoch 20. '
            r'Each seed shares its B-selected rivals and TRAIN-L600-only semantic mask across methods. '
            r'Zero-norm slots remain in the denominator (alignment set to zero). '+
            (r'VAL1197 explicitly removes VAL image 3310, a byte duplicate of TRAIN image 3340. ' if part=='VAL1197' else '')+
            r'No VAL concept annotations or TEST data are used.}',r'\label{tab:polarity-'+part.lower()+r'}',r'\end{table}',''])
    chunks.extend([r'\begin{table}[t]',r'\centering',r'\small',r'\begin{tabular}{llrrcc}',r'\toprule',
        r'Reference & Pair & $\Delta R_{\rm sign}$ (pp) & $\Delta R_{\rm align}$ & Sign $+$ & Align $+$ \\',r'\midrule'])
    for ref in ('fixed_B_Top1','fixed_B_Top3'):
        for a,b in PAIRS:
            r=next(x for x in paired if (x['partition'],x['reference'],x['comparison'])==('VAL1198',ref,f'{a}-{b}'))
            chunks.append(' & '.join(['B Top-'+('1' if ref.endswith('1') else '3'),LABELS[a]+' $-$ '+LABELS[b],
                value(r,'R_sign',100,2),value(r,'R_align'),str(r['R_sign_positive_seeds'])+'/4',str(r['R_align_positive_seeds'])+'/4'])+r' \\')
        if ref.endswith('1'):chunks.append(r'\midrule')
    chunks.extend([r'\bottomrule',r'\end{tabular}',r'\caption{Within-seed paired polarity differences on VAL1198. '
        r'Positive seed counts accompany mean $\pm$ sample SD; seeds share validation images and are not independent image samples.}',
        r'\label{tab:polarity-paired}',r'\end{table}',''])
    # Keep the six-column tables inside the two-column CVPR supplement's full text width.
    text='\n'.join(chunks)+'\n'
    text=text.replace(r'\begin{table}',r'\begin{table*}').replace(r'\end{table}',r'\end{table*}')
    text=text.replace(r'\begin{tabular}',r'\resizebox{\textwidth}{!}{%'+'\n'+r'\begin{tabular}')
    text=text.replace(r'\end{tabular}',r'\end{tabular}'+'\n'+'}')
    text=text.replace(r'\usepackage{booktabs}',r'\usepackage{booktabs,graphicx}')
    (out/'supplement_tables.tex').write_text(text)


def protocol_crosscheck(out,tables):
    """Compare available original GPU geometry on the identical fixed Top-1 coordinates."""
    original=MAIN/'evaluation/VAL_context_direction_norm_summary.csv'
    require(sha(original)==read(MAIN/'FINAL_VAL_COMPLETE.json')['artifact_sha256'][original.name], 'original geometry CSV seal')
    old={(int(r['finetune_seed']),r['model']):r for r in rows(original) if r['scope']=='fixed_B_rival'}
    result=[]
    for r in tables['per_seed']:
        if r['partition']!='VAL1198' or r['reference']!='fixed_B_Top1' or r['method']=='M':continue
        before=old[r['seed'],r['method']]
        require(r['valid_triples']==int(before['eligible_slots']), 'original fixed Top1 mask replay')
        item=dict(seed=r['seed'],method=r['method'],valid_triples=r['valid_triples'])
        for metric,oldname in [('R_sign','aligned_fraction'),('R_align','signed_cosine_mean'),
                               ('delta_norm_mean','selected_difference_norm_mean'),('signed_q_mean','signed_q_mean')]:
            item[metric+'_historical_GPU']=float(before[oldname])
            item[metric+'_CPU']=r[metric]
            item[metric+'_CPU_minus_historical_GPU']=r[metric]-float(before[oldname])
        result.append(item)
    csv_write(out/'historical_GPU_geometry_crosscheck.csv',result)
    return result


def report(out,data,tables,crosscheck):
    import numpy as np
    summary=tables['summary'];paired=tables['paired_summary'];seed_rows=tables['per_seed']
    protocol=read(out/'PROTOCOL.json');replay=read(out/'REPLAY_AUDIT.json')
    def main(part,ref,arm):return next(r for r in summary if (r['partition'],r['reference'],r['method'])==(part,ref,arm))
    def pair(part,ref,a,b):return next(r for r in paired if (r['partition'],r['reference'],r['comparison'])==(part,ref,f'{a}-{b}'))
    def val(r,m,scale=1,digits=4):return display(r[m+'_mean'],r[m+'_sample_SD'],scale,digits)
    refs=('fixed_B_Top1','fixed_B_Top3')
    def refname(ref):return '固定 B Top-'+('1' if ref.endswith('1') else '3')
    all_supported=all(pair('VAL1198',ref,a,b)[m+'_mean']>0 for ref in refs for a,b in PAIRS for m in ('R_sign','R_align'))
    all_seeds_supported=all(pair('VAL1198',ref,a,b)[m+'_positive_seeds']==4 for ref in refs for a,b in PAIRS for m in ('R_sign','R_align'))
    verdict=('四种子均支持方向机制：' if all_seeds_supported else '平均结果支持方向机制，但存在种子退化：') if all_supported else '结果不能全面支持方向机制：'
    verdict+=('两种固定参考下，Top-1/Top-3 相对 B 和 C 的平均 R_sign 与 R_align 均提高。' if all_supported
              else '至少一个预设配对的平均 R_sign 或 R_align 未提高；下表完整保留该结果。')
    path=str(out.relative_to(ROOT))
    lines=['# CUB Held-out Concept Polarity Analysis (P0)','',verdict,'',
        '**状态：已完成 CPU 只读评估；无训练、无 GPU 执行、未打开 TEST、未读取 VAL 概念标注。** '
        '本分析是既有终点的事后机制评价，不是新数据集上的独立泛化验证。','',
        '## 1. 冻结的评估协议','',
        '- CUB-200-2011；StageA0；FT0–FT3；四组固定 epoch20 / 1500 updates 终点。D = C3T Top-1；M = C3T Top-3。'
        '这里是 CUB 的既有预算，不是 AwA2 的 9320 updates。',
        '- 对每个 seed，从**历史 B 的同一 VAL 图像 logits**选最高的 1/3 个非真实类；按分数降序、完全相同时类别编号升序。'
        '四种方法共享 rivals、image order、类别属性与 mask。Top-1 是固定 Top-3 的第一列。未用各模型动态 rival 替换主评价。',
        '- 仅从原始合法 TRAIN-L600 的 112 维二元标签重建属性参考。每类 3 张，有限且二元且全体一致才可靠。'
        '重建结果与原训练参考逐元素一致（22400/22400 类别-概念槽可靠）。未索引 TRAIN-U 概念标签。',
        '- 这些是预处理后的**类级属性代理**；同类三票一致不代表三份独立图像属性证据。VAL 仅使用图像、任务类别标签和输出。',
        '- 对同一个 (image i, rival r, concept k)，使用该方法自身的线性 task head 块 W、正负 contexts；无概念干预。'
        'contexts 的 FP32 正负端点分别转为 FP64 后相减，几何点积/范数在 FP64 计算。',
        '- 主指标按有效三元组微平均，每个 seed 单独计算；四 seed 等权均值与**样本 SD（ddof=1）**。'
        '不同 seed 使用同一组验证图像，不把 4×1198 当作独立验证样本，不报告伪独立的显著性检验。',
        '- 未利用 VAL 选择 checkpoint、rival 规则、概念子集、阈值或展示的方法。所有预设配对均报告。','',
        r'\[v_{i,k}=W_{y,k}-W_{r,k},\quad \Delta_{i,k}=e^+_{i,k}-e^-_{i,k},\quad '
        r'q_{i,k}=v_{i,k}^{\mathsf T}\Delta_{i,k},\quad t_{i,k}=a_{y,k}-a_{r,k}.\]','',
        r'\[\mathcal M=\{(i,r,k):\operatorname{reliable}_{y,k}\land\operatorname{reliable}_{r,k}'
        r'\land t_{i,k}\in\{-1,+1\}\},\quad R_{\rm sign}=|\mathcal M|^{-1}\sum_{\mathcal M}{\bf1}[tq>0].\]','',
        r'\[R_{\rm align}=|\mathcal M|^{-1}\sum_{\mathcal M} t\cos(v,\Delta).\]','',
        '严格极性违反率 = mean[tq<0]；不一致率 = mean[tq≤0]，二者分别保存。'
        '**零范数有效槽不删除**：cos 定义为 0 后保留主分母，并另报 zero-Delta、zero-v、任一为零、defined-only alignment。'
        'Delta 范数主表与 R_sign 使用同一有效三元组权重，另存不受 rival 重复次数影响的全体 image-concept 范数均值。','',
        '## 2. 四种子主要结果（mean ± sample SD）','',
        'R_sign 和违反率为百分比；Task 为历史 GPU 预测的 Overall Accuracy（仅用于交叉核对）；R_align、范数保留原单位。','']
    for part in ('VAL1198','VAL1197'):
        lines+=['### '+part,'',md_table(['参考','方法','Task (%)','R_sign (%)','R_align','mean ||Delta||','违反率 (%)','有效三元组范围'],[
            [refname(ref),LABELS[a],val(main(part,ref,a),'Task_Accuracy',100,4),val(main(part,ref,a),'R_sign',100,4),
             val(main(part,ref,a),'R_align'),val(main(part,ref,a),'delta_norm_mean',1,4),
             val(main(part,ref,a),'polarity_violation_rate',100,4),
             f"{main(part,ref,a)['valid_triples_min']}–{main(part,ref,a)['valid_triples_max']}"] for ref in refs for a in METHODS]),'']
    lines+=['## 3. FT0–FT3 明细','',
        '主结果同时列出两个分区；每行分母在同 seed 的四种方法间完全相同。','',
        md_table(['分区','参考','FT','方法','有效槽','Task (%)','R_sign (%)','R_align','mean ||Delta||','违反率 (%)'],[
          [r['partition'],refname(r['reference']),r['seed'],LABELS[r['method']],r['valid_triples'],
           f"{100*r['Task_Accuracy']:.4f}",f"{100*r['R_sign']:.4f}",f"{r['R_align']:.6f}",
           f"{r['delta_norm_mean']:.6f}",f"{100*r['polarity_violation_rate']:.4f}"]
          for r in seed_rows if r['partition'].startswith('VAL')]),'',
        '## 4. 同种子配对比较','',
        'R_sign 与 Task 差值单位为 pp。正向种子计数分别对应 R_sign / R_align；范数差值不是方向改善的替代指标。','',
        md_table(['分区','参考','配对','ΔTask pp','ΔR_sign pp','ΔR_align','Δ||Delta||','正向种子 sign/align'],[
          [r['partition'],refname(r['reference']),LABELS[r['comparison'][0]]+' − '+LABELS[r['comparison'][2]],
           val(r,'Task_Accuracy',100,4),val(r,'R_sign',100,4),val(r,'R_align'),val(r,'delta_norm_mean'),
           f"{r['R_sign_positive_seeds']}/4 ; {r['R_align_positive_seeds']}/4"] for r in paired if r['partition'].startswith('VAL')]),'',
        '每个 seed 的完整配对差值：','',
        md_table(['分区','参考','FT','配对','ΔTask pp','ΔR_sign pp','ΔR_align','Δ||Delta||'],[
          [r['partition'],refname(r['reference']),r['seed'],r['comparison'],f"{100*r['Task_Accuracy']:+.4f}",
           f"{100*r['R_sign']:+.4f}",f"{r['R_align']:+.6f}",f"{r['delta_norm_mean']:+.6f}"]
          for r in tables['paired_per_seed'] if r['partition'].startswith('VAL')]),'']
    trade=[r for r in tables['paired_per_seed'] if r['partition'].startswith('VAL') and
           (r['accuracy_up_sign_down'] or r['accuracy_up_alignment_down'])]
    lines+=['**Task 提高但极性下降的检查：** '+('未在预设的主配对/分区/seed 中出现。' if not trade else
        '存在以下情况，不能只展示分类收益： '+ '; '.join(f"{r['partition']}/{r['reference']}/FT{r['seed']}/{r['comparison']} "
        f"ΔTask={100*r['Task_Accuracy']:+.4f} pp, Δsign={100*r['R_sign']:+.4f} pp, Δalign={r['R_align']:+.6f}" for r in trade)),'',
        '## 5. 分布、零范数与尺度解释','']
    zero_names=('zero_delta_slots','zero_v_slots','zero_either_slots','exact_zero_signed_q')
    lines+=[md_table(['参考','方法','zero Delta','zero v','zero either','tq=0'],[
        [refname(ref),LABELS[a]]+[sum(r[n] for r in seed_rows if (r['partition'],r['reference'],r['method'])==('VAL1198',ref,a))
                                for n in zero_names] for ref in refs for a in METHODS]),'',
        '上表为四次 seed 计算的槽计数之和，用于检查数值边界，不作为独立样本数。'
        '每个 seed 的均值、总体分布 SD、min/p01/p05/p25/p50/p75/p95/p99/max 均在 per_seed.csv；'
        '覆盖 signed tq、alignment、Delta norm。完整逐槽数据保存在 sealed NPZ。','',
        'R_sign 与 R_align 对 Delta 的严格正标量放大不变（CPU 测试已验证）。'
        +('两项方向指标同时提高，排除了“只有 Delta 范数放大”的充分解释。' if all_supported else
          '方向结果不一致，不能用 signed tq 或 Delta 范数的增长代替方向机制证据。')+
        '但 W 和 contexts 共同适应，且当前比较不是因果分解，因此不能把收益全部归因于某一个分支。','',
        '![Polarity and norm overview]('+path+'/figures/heldout_polarity_overview.svg)','',
        '![Full geometry distributions]('+path+'/figures/heldout_geometry_distributions.svg)','',
        'CDF 为四个 seed 各自 ECDF 的等权均值，完整横轴范围；不是合并图像后的独立抽样置信带。'
        '敏感度横轴使用 symlog，仅改变显示坐标，不改变任何统计值。','']
    sensitivity=tables['duplicate_sensitivity']
    max_sens={m:max(abs(r[m]) for r in sensitivity) for m in CORE}
    changed_conclusion=[]
    for ref in refs:
        for a,b in PAIRS:
            for metric in ('R_sign','R_align'):
                if np.sign(pair('VAL1198',ref,a,b)[metric+'_mean'])!=np.sign(pair('VAL1197',ref,a,b)[metric+'_mean']):
                    changed_conclusion.append(ref+'/'+a+'-'+b+'/'+metric)
    lines+=['## 6. 已知重复图像敏感性','',
        '明确删除 **VAL image_id=3310**，它与 **TRAIN image_id=3340**（零基 class_id=57）字节完全相同；SHA256：'
        '`96c64ec1d30fa7071f3809feea6caadd89b941ea5cbcde7133af4c89e27583a4`。'
        '原始划分和旧结果均未改写。VAL1198 不是内容独立的划分；VAL1197 仅去除这一已知重复，不声称排除了所有潜在相似图像。','',
        f"去除后跨方法/seed/参考的最大绝对变化：R_sign {100*max_sens['R_sign']:.6f} pp；"
        f"R_align {max_sens['R_align']:.8f}；mean ||Delta|| {max_sens['delta_norm_mean']:.8f}；"
        f"Task {100*max_sens['Task_Accuracy']:.6f} pp。",'',
        '预设配对平均方向是否翻转：'+('否。' if not changed_conclusion else '是：'+', '.join(changed_conclusion)),'',
        '## 7. 稳定性、竞争类与概念退化','',
        '稳定性由相对同一对照 C 的配对 SD 和正向种子数量描述；不把绝对指标更高自动等同于更稳定。','',
        md_table(['参考','配对','ΔR_sign sample SD (pp)','ΔR_align sample SD','正向 sign/align'],[
            [refname(ref),a+'-C',f"{100*pair('VAL1198',ref,a,'C')['R_sign_sample_SD']:.6f}",
             f"{pair('VAL1198',ref,a,'C')['R_align_sample_SD']:.8f}",
             f"{pair('VAL1198',ref,a,'C')['R_sign_positive_seeds']}/4 ; {pair('VAL1198',ref,a,'C')['R_align_positive_seeds']}/4"]
            for ref in refs for a in ('D','M')]),'']
    for ref in refs:
        ds,ms=pair('VAL1198',ref,'D','C'),pair('VAL1198',ref,'M','C')
        relation=[]
        for metric in ('R_sign','R_align'):
            relation.append(metric+' 的 Top-3 配对 SD '+('较小' if ms[metric+'_sample_SD']<ds[metric+'_sample_SD'] else '未更小'))
        lines += [refname(ref)+'：'+'；'.join(relation)+'。']
    lines+=['','分组是事后描述，未用于选择概念、阈值、checkpoint 或重新训练。'
        '以下数量仅统计四个 seed 均有有效槽的分组，负值为四 seed 平均配对差；未做多重比较后的显著性声明。','']
    group_rows=tables['subgroup_paired_summary']
    counts=[]
    for ref in refs:
        for a,b in PAIRS:
            for kind in ('concept','true_class','rival_class','class_pair','rival_rank'):
                rr=[r for r in group_rows if (r['partition'],r['reference'],r['comparison'],r['group_type'],r['seeds_observed'])==
                    ('VAL1198',ref,a+'-'+b,kind,4)]
                counts.append([refname(ref),a+'-'+b,kind,len(rr),sum(r['R_sign_mean']<0 for r in rr),
                               sum(r['R_align_mean']<0 for r in rr),sum(r['R_sign_mean']<0 and r['R_align_mean']<0 for r in rr)])
    lines += [md_table(['参考','配对','分组','有四 seed 支持','sign 下降','align 下降','两项均降'],counts),'']
    concepts=read(ORIGIN/'concept_order.json')['slots']
    failures=[]
    for kind in ('concept','rival_class','class_pair'):
        candidates=[r for r in group_rows if r['partition']=='VAL1198' and r['group_type']==kind
                    and r['comparison'] in ('D-C','M-C') and (r['R_sign_mean']<0 or r['R_align_mean']<0)]
        candidates.sort(key=lambda r:(r['R_sign_mean'],r['R_align_mean']))
        for r in candidates[:8]:
            group_id=r['group_id']
            name=(str(group_id)+': '+concepts[group_id]['name'] if kind=='concept' else
                  f'y={group_id//200}, r={group_id%200}' if kind=='class_pair' else 'r='+str(group_id))
            failures.append([refname(r['reference']),r['comparison'],kind,name,r['seeds_observed'],
                             f"{r['valid_triples_min']}–{r['valid_triples_max']}",
                             f"{100*r['R_sign_mean']:+.4f}",f"{r['R_align_mean']:+.6f}"])
    lines+=['**退化案例（各分组类型按 ΔR_sign 最差列出至多 8 项，非完整筛选后的主结果）：**','',
        md_table(['参考','配对','类型','ID/名称','seed数','槽数/seed','Δsign pp','Δalign'],failures)
        if failures else '未发现上述分组中的负平均配对差。','',
        '稀有 class-pair 可能只有很少三元组或仅在部分 seed 出现，不能把这些局部极值当作可靠群体结论。'
        '全部正/负组均保存于 subgroup_paired_summary.csv 和逐 seed CSV，未只导出有利组。','',
        '## 8. TRAIN-L 只读对照（不作为 held-out 证据）','',
        'TRAIN-L600 使用相同固定 epoch20 的 B 自身 TRAIN-L logits 选参考 rivals，四方法共享该参考和相同属性规则。'
        '因此 TRAIN/VAL 的三元组内容不同，跨分区数值不是同一坐标下的因果泛化差值。','',
        md_table(['参考','方法','R_sign (%)','R_align','mean ||Delta||'],[
            [refname(ref),LABELS[a],val(main('TRAIN_L600',ref,a),'R_sign',100,4),val(main('TRAIN_L600',ref,a),'R_align'),
             val(main('TRAIN_L600',ref,a),'delta_norm_mean')] for ref in refs for a in METHODS]),'']
    only_train=[]
    for ref in refs:
        for a,b in PAIRS:
            for metric in ('R_sign','R_align'):
                if pair('TRAIN_L600',ref,a,b)[metric+'_mean']>0 and pair('VAL1198',ref,a,b)[metric+'_mean']<=0:
                    only_train.append(ref+'/'+a+'-'+b+'/'+metric)
    lines+=['“仅 TRAIN-L 改善而 VAL 不改善”的预设比较：'+('未出现。' if not only_train else '; '.join(only_train)),'',
        '## 9. CPU 数值重放审计与局限','',
        'CPU 使用固定 ResNet34 权重和原 RGB → CenterCrop299 → ToTensor → Normalize(mean=.5,std=2)；'
        '复用原 DINO 特征。16 个终点的冻结 backbone/fc 张量哈希完全一致，池化特征只提取一次。'
        '独立模块形式与函数形式的 adapter/context/probability/head 算术已在 CPU 逐元素核对，q 的 margin 导数也通过有限差分核对。','',
        '**未声称重现历史 GPU 的逐位结果。** 原 GPU logit 容差 atol=3e-4/rtol=1e-5、概率 atol=3e-6 在 CPU 未通过；'
        '保留原容差及失败标志，未扩大容差后宣称通过。CPU/GPU 的最大 logit 差：'
        f"{max(r['max_abs_logits'] for r in replay.values()):.8f}，概率差："
        f"{max(r['max_abs_probabilities'] for r in replay.values()):.8f}。"
        '冻结卷积的后端数值差异与此相容，但本分析未单独定位具体 CUDA kernel，因此不把差异原因当成已证明结论。','',
        md_table(['终点','CPU/GPU 判定差数','图像ID','历史预测→CPU预测'],[
            [key,r['changed_task_predictions'],','.join(r['changed_task_image_ids']) or '—',
             ', '.join(str(a)+'→'+str(b) for a,b in zip(r['historical_changed_predictions'],r['CPU_changed_predictions'])) or '—']
            for key,r in replay.items()]),'',
        '主表 Task 保留历史保存预测的准确率；CPU_Task_Accuracy 单独在 per_seed.csv。'
        '主极性几何统一为 CPU 计算，固定 rivals 严格来自历史 B，避免后端边界变化改变比较坐标。'
        '这种结果可检验在统一 CPU 路径下的机制，但不是历史 GPU 几何的完全精确复现。','',
        '对原已存 B/C/D 固定 Top-1 几何（相同分母）的交叉核对：最大绝对差 '
        f"R_sign={100*max(abs(r['R_sign_CPU_minus_historical_GPU']) for r in crosscheck):.6f} pp，"
        f"R_align={max(abs(r['R_align_CPU_minus_historical_GPU']) for r in crosscheck):.8f}；"
        '完整结果在 historical_GPU_geometry_crosscheck.csv；原记录没有满足本次两种共享参考的全部 Top-3 几何，不能填造。','',
        '- 这是四个训练随机种子在同一划分上的描述性结果，不能作为四份独立 held-out 图像证据。',
        '- 类级属性只能衡量相对于 TRAIN-L 语义代理的极性，不证明每张图像属性的真实性、概念概率校准或因果干预收益。',
        '- q 是在 contexts/head 固定时，margin 对概念概率的局部解析敏感度；不包含改变图像引起的其他概念及 context 联动。',
        '- 这里只比较终点，不能推断整个训练过程中监督覆盖、梯度冲突或学习轨迹。',
        '- 未增加其他模型、阈值、最佳 epoch 或动态 rival 主比较；不以机制分析直接驱动再调参。','',
        '## 10. 结论与交付','',verdict,'',
        '该结论限于以上两个固定 B rival 协议、合法类级语义参考及统一 CPU 后端。'
        '局部退化、种子差异、数值重放偏差和已知重复敏感性均与有利结果一起报告。','',
        '数据与审计来源：','',
        '- `'+str(MAIN.relative_to(ROOT))+'/evaluation/checkpoint_identities.json`、`VAL_predictions.npz`、'
        '`VAL_context_direction_norm_summary.csv`、`split_access_and_duplicate_sensitivity_audit.json`。',
        '- `'+str(TOP3.relative_to(ROOT))+'/evaluation/checkpoint_identities.json`、`predictions_and_geometry.npz`、`image_manifest.csv`。'
        '后一 NPZ 的 concept_truth 成员未读取，访问成员清单另存。',
        '- `'+str(ORIGIN.relative_to(ROOT))+'/TRAIN_manifest.csv`、`TRAIN_L_attribute_members.csv`、`TRAIN_L_attributes.npz`、`concept_order.json`。',
        '- `SSCBM_CLEAN_STAGEA_SEED0_NUMERIC_REPAIR_PROVENANCE.json` 中的合法 L_membership；'
        '`data/CUB_200_2011/class_attr_data_10/train.pkl` 仅索引 L 的 attribute_label。',
        '- `'+str(BASE.relative_to(ROOT))+'/evaluation/VAL_DINO_features.npz` 与 `TRAIN_DINO_views.npz`（TRAIN-L primary）。',
        '- 16 个终点的精确路径、SHA 和训练审计 SHA 在 `'+path+'/COMPLETE.json` 的 checkpoint_identities；'
        '全部输入哈希在 `INPUT_SHA256.json`，完成时逐一重算确认未变。','',
        '交付目录：`'+path+'`。','',
        '- `per_seed.csv`、`summary.csv`：两种固定参考、两个 VAL 分区及 TRAIN-L 的全部 seed/均值/样本 SD/分布分位数。',
        '- `paired_per_seed.csv`、`paired_summary.csv`：四个预设配对的逐 seed 差值、mean ± sample SD、正向种子数。',
        '- `subgroups_per_seed.csv`、`subgroup_paired_per_seed.csv`、`subgroup_paired_summary.csv`：完整概念、真实类、竞争类、类对、rival rank 明细。',
        '- `per_image.csv`、`duplicate_sensitivity.csv`、`historical_GPU_geometry_crosscheck.csv`：样本与审计交叉检查。',
        '- `seed{0..3}_{B,C,D,M}.npz`：配对几何、共同 rivals/mask 和显式零范数标志；均有完成凭证绑定。',
        '- `figures/*.pdf` / `*.svg`：overview、paired changes、full geometry distributions；PNG 仅作预览。',
        '- `supplement_tables.tex`、`supplement_analysis.tex`：从上述真实结果生成的英文 LaTeX。',
        '- `PROTOCOL.json`、`ATTRIBUTE_AUDIT.json`、`REPLAY_AUDIT.json`、`ACCESSED_NPZ_MEMBERS.json`、`COMPLETE.json`、`SUMMARY_COMPLETE.json`。','',
        '复现命令（项目根目录，CPU；第二条仅重做统计与图表）：','',
        '```bash',"CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \\",
        '  .venv/bin/python -B -m cub_heldout_polarity.evaluate --threads 4 --batch-size 16',
        "CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \\",
        '  .venv/bin/python -B -m cub_heldout_polarity.summarize','```','']
    text='\n'.join(lines)+'\n'
    (out/'CUB_HELDOUT_POLARITY_REPORT.md').write_text(text)
    (ROOT/'CUB_HELDOUT_POLARITY_REPORT.md').write_text(text)
    english=[r'% Auto-generated; all comparisons and limitations are retained.',
        r'\paragraph{Held-out polarity protocol.} We evaluate the fixed epoch-20 checkpoints of B, C, C3T Top-1 and C3T Top-3 '
        r'for FT0--FT3 initialized from StageA0. For each seed, the saved B logits define fixed non-ground-truth Top-1 and Top-3 rivals '
        r'on CUB VAL1198, shared by all methods. Semantic signs and reliability masks are constructed exclusively from the legal TRAIN-L600 '
        r'class-level proxy annotations (three unanimous binary contributors per class); no validation concept annotations or TEST data are read. '
        r'We average over the same valid image--rival--concept triples within each seed, and report the unweighted four-seed mean and sample SD. '
        r'Zero-norm vectors remain in the denominator with zero alignment and are counted explicitly. '
        r'The four seeds share validation images and are not treated as independent held-out image samples.','',
        r'\paragraph{Results and paired comparisons.}']
    for ref in refs:
        pieces=[]
        for a,b in PAIRS:
            r=pair('VAL1198',ref,a,b)
            pieces.append(LABELS[a]+' versus '+LABELS[b]+': $\\Delta R_{\\rm sign}='+
                val(r,'R_sign',100,2).replace(' ± ',r'\pm ')+r'$ pp and $\Delta R_{\rm align}='+
                val(r,'R_align').replace(' ± ',r'\pm ')+r'$ ('+str(r['R_sign_positive_seeds'])+r'/4 and '+
                str(r['R_align_positive_seeds'])+r'/4 positive seeds, respectively)')
        english.append('With fixed B Top-'+('1' if ref.endswith('1') else '3')+' rivals, '+'; '.join(pieces)+'.')
    english+=['',r'\paragraph{Scale and robustness.} '+
        ('The average sign and normalized alignment improve in every prespecified comparison under both fixed references. '
         if all_supported else 'Not every prespecified average sign/alignment comparison improves; the tables retain all unfavorable outcomes. ')+
        r'Both metrics are invariant to strictly positive rescaling of the context difference, so increases in its norm alone cannot explain '
        r'a simultaneous directional improvement. This is an endpoint association, not a causal attribution to the context branch: the task head also co-adapts. '
        r'We additionally evaluate VAL1197 after explicitly excluding validation image 3310, a byte-identical duplicate of training image 3340 (class 57). '
        'The largest per-seed/method/reference change is '+f"{100*max_sens['R_sign']:.4f}"+r' pp in sign agreement and '+
        f"{max_sens['R_align']:.6f}"+r' in alignment. '+('No prespecified mean paired directional contrast changes sign.' if not changed_conclusion else
        'Some prespecified mean paired directional contrasts change sign, as detailed in the report.'),'',
        r'\paragraph{Numerical and semantic limitations.} All geometry uses a common read-only CPU forward path with the original checkpoint tensors '
        r'and cached DINO features; rivals and reported validation task accuracies retain the historical GPU predictions. '
        r'CPU replay does not satisfy the original GPU-to-GPU numerical tolerance; '+str(sum(r['changed_task_predictions'] for r in replay.values()))+
        r' image--checkpoint task predictions differ across the 16 endpoints. '
        r'The original predictions, tolerances and failure flags remain unchanged and are disclosed. '
        r'Local concept/rival-class regressions and all subgroup supports are exported, without using them to select a subset. '
        r'The semantic reference is a class-level proxy, not independent image-level truth; TRAIN-L diagnostics are in-sample and do not substitute for held-out evidence. '
        r'No checkpoint, threshold or hyperparameter is chosen using this analysis.','']
    (out/'supplement_analysis.tex').write_text('\n'.join(english))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,default=DEFAULT)
    parser.add_argument('--tables-only',action='store_true',help='collect CSVs without producing final report/figures')
    args=parser.parse_args();out=args.run_dir.resolve();setup(out)
    inputs=[ORIGIN/'concept_order.json',MAIN/'evaluation/VAL_context_direction_norm_summary.csv',MAIN/'FINAL_VAL_COMPLETE.json',
            ROOT/'CUB_HELDOUT_POLARITY_REPORT.md']
    with guard(out,inputs,[],publish_report=True) as audit:
        data,tables=collect(out)
        for r in tables['paired_summary']:
            if r['partition']=='VAL1198':
                print(r['reference'],r['comparison'],'sign_pp=',round(100*r['R_sign_mean'],6),
                      'alignment=',round(r['R_align_mean'],8),'positive_seeds=',r['R_sign_positive_seeds'],r['R_align_positive_seeds'],flush=True)
        if args.tables_only:return
        crosscheck=protocol_crosscheck(out,tables)
        figures(out,data,tables)
        latex(out,tables)
        report(out,data,tables,crosscheck)
        audit.clean()
        artifacts={str(p.relative_to(out)):sha(p) for p in out.glob('*.csv')}
        artifacts.update({str(p.relative_to(out)):sha(p) for p in (out/'figures').iterdir() if p.is_file()})
        artifacts.update({str(p.relative_to(out)):sha(p) for p in out.glob('*.tex')})
        artifacts['CUB_HELDOUT_POLARITY_REPORT.md']=sha(out/'CUB_HELDOUT_POLARITY_REPORT.md')
        source={str(p.relative_to(ROOT)):sha(p) for p in PACKAGE.glob('*.py')}
        # Derived reports are regenerable; evaluation PROTOCOL/INPUT/COMPLETE seals stay immutable.
        summary_seal=dict(status='COMPLETE',artifact_sha256=artifacts,source_sha256=source,
            root_report_sha256=sha(ROOT/'CUB_HELDOUT_POLARITY_REPORT.md'),TEST_opened=False,GPU_used=False,
            sd_ddof=1,independent_seed_images_claimed=False)
        temp=out/'SUMMARY_COMPLETE.new.json'
        temp.write_text(json.dumps(summary_seal,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
        temp.replace(out/'SUMMARY_COMPLETE.json')
        print('REPORT',ROOT/'CUB_HELDOUT_POLARITY_REPORT.md',flush=True)


if __name__=='__main__':
    main()
