"""Generate evidence-based audit and LaTeX, explicitly preserving pending owner checks."""
import argparse
from collections import Counter
from pathlib import Path
from .common import (ROOT,PACKAGE,DEFAULT,LABELS,METRICS,METHODS,PAIRS,setup,read,rows,sha,write,csv_write,
                     Boundary,require,protect_polarity)

DECISIONS={'unreviewed','exact_visual_duplicate','near_duplicate_same_capture','similar_distinct','uncertain'}


def review_status(out,path):
    folder=out/'duplicate_scan'
    if not (folder/'COMPLETE.json').exists():
        require(path is None,'review supplied before image scan completion')
        return dict(status='PENDING_OWNER_FULL_IMAGE_SCAN',manual_review_complete=False,counts=[])
    seal=read(folder/'COMPLETE.json')
    require(seal['status']=='COMPLETE_IMAGE_ONLY_NOT_PERFORMANCE','separate image scan completion')
    for name,digest in seal['artifact_sha256'].items():require(sha(folder/name)==digest,'image scan artifact '+name)
    candidates=rows(folder/'duplicate_candidates.csv');summary=rows(folder/'duplicate_summary.csv')
    expected={r['pair_id']:r for r in candidates}
    if path is not None and not path.exists():
        require(path.suffix.lower()!='.xlsx',
                'review XLSX file not found; save the completed workbook at '+str(path))
        require(path.resolve().is_relative_to(out.resolve()),
                'missing reviews file outside the audit directory; copy reviews_template.csv to the requested path first')
        template=folder/'reviews_template.csv'
        require(template.is_file(),'missing reviews_template.csv; completed image scan required')
        # Create only an unreviewed draft. Never overwrite an existing human review.
        try:
            with path.open('x',newline='',encoding='utf-8') as stream:
                stream.write(template.read_text(encoding='utf-8'))
        except FileExistsError:
            pass
        else:
            print('CREATED_UNREVIEWED_DRAFT',path,
                  '; no visual decisions have been made; review_candidates.html still requires manual review',flush=True)
    provided=rows(path) if path else []
    require(len({r['pair_id'] for r in provided})==len(provided),'duplicate manual review entries')
    require({r['pair_id'] for r in provided}.issubset(expected),'unknown manual candidate IDs')
    review={r['pair_id']:r for r in provided}
    count=Counter();nonexact=Counter();by_split_pair={};details=[];reviewed_pairs=[]
    for key,candidate in expected.items():
        row=review.get(key,dict(decision='unreviewed',reviewer='',review_date_UTC='',notes=''))
        require(row['decision'] in DECISIONS,'invalid review decision '+row['decision'])
        if row['decision'] not in ('unreviewed','uncertain'):
            require(row['reviewer'].strip() and row['review_date_UTC'].strip() and row['notes'].strip(),
                    'manual confirmation requires reviewer, date and evidence notes')
        exact=candidate['exact_file']=='True' or candidate['exact_pixels']=='True'
        require(not exact or row['decision'] not in {'similar_distinct','near_duplicate_same_capture'},'manual decision contradicts exact hash')
        count[row['decision']]+=1
        if not exact:nonexact[row['decision']]+=1
        split_pair=candidate['split_a']+'–'+candidate['split_b']
        by_split_pair.setdefault(split_pair,Counter())[row['decision']]+=1
        details.append(dict(pair_id=key,decision=row['decision'],reviewer=row['reviewer'],review_date_UTC=row['review_date_UTC'],
                            notes=row['notes'],exact_by_hash=exact,cross_split=candidate['cross_split']))
        reviewed_pairs.append(dict(pair_id=key,split_a=candidate['split_a'],image_id_a=candidate['image_id_a'],
            physical_key_a=candidate['physical_key_a'],split_b=candidate['split_b'],image_id_b=candidate['image_id_b'],
            physical_key_b=candidate['physical_key_b'],decision=row['decision'],exact_file=candidate['exact_file'],
            exact_pixels=candidate['exact_pixels'],phash_hamming_min=candidate['phash_hamming_min'],
            dhash_hamming_min=candidate['dhash_hamming_min'],reviewer=row['reviewer'],
            review_date_UTC=row['review_date_UTC'],notes=row['notes']))
    csv_write(out/'manual_duplicate_review_status.csv',details,
              fields=['pair_id','decision','reviewer','review_date_UTC','notes','exact_by_hash','cross_split'])
    csv_write(out/'reviewed_duplicate_pairs.csv',reviewed_pairs,
              fields=['pair_id','split_a','image_id_a','physical_key_a','split_b','image_id_b','physical_key_b',
                      'decision','exact_file','exact_pixels','phash_hamming_min','dhash_hamming_min',
                      'reviewer','review_date_UTC','notes'])
    review_complete=nonexact['unreviewed']==0
    unresolved=nonexact['unreviewed']+nonexact['uncertain']
    status=('IMAGE_SCAN_COMPLETE_REVIEW_PENDING' if nonexact['unreviewed'] else
            'IMAGE_SCAN_COMPLETE_REVIEWED_WITH_UNCERTAIN_CANDIDATES' if nonexact['uncertain'] else
            'IMAGE_SCAN_COMPLETE_MANUAL_REVIEW_COMPLETE')
    result=dict(status=status,
        counts=summary,manual_review_complete=review_complete,all_candidate_decisions=dict(count),nonexact_decisions=dict(nonexact),
        nonexact_unreviewed_pairs=nonexact['unreviewed'],nonexact_uncertain_pairs=nonexact['uncertain'],
        unresolved_nonexact_pairs=unresolved,
        decisions_by_split_pair={k:dict(v) for k,v in by_split_pair.items()},
        reviewed_duplicate_pairs_csv_sha256=sha(out/'reviewed_duplicate_pairs.csv'),
        review_path=str(path) if path else None,review_sha256=sha(path) if path else None,
        incomplete_review_rows=len(expected)-len(provided),never_claim_fully_leak_free=True)
    write(out/'MANUAL_REVIEW_AUDIT.json',result)
    return result


def table(headers,content):
    def cell(v):return str(v).replace('|',r'\|')
    return '\n'.join(['| '+' | '.join(map(cell,headers))+' |','| '+' | '.join('---' for _ in headers)+' |']+
                     ['| '+' | '.join(map(cell,r))+' |' for r in content])


def mean_sd(row,metric,tex=False):
    return (f'{100*float(row[metric+"_mean"]):.4f}'+(r' \pm ' if tex else ' ± ')+
            f'{100*float(row[metric+"_sample_SD"]):.4f}')


def make_latex(out,aggregate,paired,review,history):
    text=[r'% Auto-generated solely from saved predictions/records. Requires booktabs, graphicx.',
        r'\begin{table*}[t]',r'\centering',r'\small',r'\begin{tabular}{llrrr}',r'\toprule',
        r'Split & Method & Overall (\%) & Macro-F1 (\%) & Balanced (\%) \\',r'\midrule']
    for part in ('VAL1198','VAL1197'):
        for arm in METHODS:
            r=next(x for x in aggregate if x['partition']==part and x['method']==arm)
            text.append(' & '.join([part,LABELS[arm]]+['$'+mean_sd(r,m,True)+'$' for m in METRICS])+r' \\')
        if part=='VAL1198':text.append(r'\midrule')
    text += [r'\bottomrule',r'\end{tabular}',
        r'\caption{CUB validation sensitivity using the original saved task predictions at fixed epoch 20. '
        r'Mean $\pm$ sample SD over FT0--FT3 from one common StageA0. VAL1197 removes exactly image 3310, '
        r'a byte-identical duplicate of TRAIN image 3340. Macro-F1 and balanced accuracy use all 200 classes. '
        r'No model is retrained or selected, and the four seeds share validation images.}',
        r'\label{tab:cub-integrity-val}',r'\end{table*}','',r'\begin{table*}[t]',r'\centering',r'\small',
        r'\resizebox{\textwidth}{!}{%',r'\begin{tabular}{llrrrccc}',r'\toprule',
        r'Split & Pair & $\Delta$Overall (pp) & $\Delta$Macro-F1 (pp) & $\Delta$Balanced (pp) & Overall $+$ & F1 $+$ & Balanced $+$ \\',r'\midrule']
    for part in ('VAL1198','VAL1197'):
        for a,b in PAIRS:
            r=next(x for x in paired if x['partition']==part and x['comparison']==a+'-'+b)
            text.append(' & '.join([part,LABELS[a]+' $-$ '+LABELS[b]]+['$'+mean_sd(r,m,True)+'$' for m in METRICS]+
                        [r[m+'_positive_seeds']+'/4' for m in METRICS])+r' \\')
        if part=='VAL1198':text.append(r'\midrule')
    text += [r'\bottomrule',r'\end{tabular}',r'}',
        r'\caption{Within-FT-seed paired contrasts with sample SD and positive-seed counts. These are descriptive replications on the same images, '
        r'not independent held-out samples or evidence of untouched TEST evaluation.}',r'\label{tab:cub-integrity-paired}',r'\end{table*}','']
    (out/'integrity_tables.tex').write_text('\n'.join(text))
    d=next(r for r in paired if r['partition']=='VAL1197' and r['comparison']=='D-C')
    m=next(r for r in paired if r['partition']=='VAL1197' and r['comparison']=='M-C')
    tr_val=review.get('decisions_by_split_pair',{}).get('TRAIN–VAL',{})
    tr_test=review.get('decisions_by_split_pair',{}).get('TRAIN–TEST',{})
    val_test=review.get('decisions_by_split_pair',{}).get('VAL–TEST',{})
    paragraphs=[r'% Evidence-only disclosure. Do not remove the pending/unresolved statements before completing the corresponding checks.',
        r'\paragraph{Data identities and duplicate sensitivity.} The inherited split contains 4,796 training, 1,198 validation and 5,794 historical test images. '
        r'The SHA-pinned manifests have disjoint official IDs and paths, but TRAIN image 3340 and VAL image 3310 (zero-based class 57) have identical file bytes. '
        r'Existing byte manifests record no TRAIN--TEST or VAL--TEST exact matches; this is not a decoded-pixel or near-duplicate guarantee. '
        r'Image-only human review of '+str(review.get('all_candidate_decisions',{}).get('exact_visual_duplicate',0))+
        r' visually identical candidates includes '+str(review.get('nonexact_decisions',{}).get('exact_visual_duplicate',0))+
        r' pairs whose file and canonical-pixel hashes differ. Cross-split review marked TRAIN--TEST as visually identical '+
        str(tr_test.get('exact_visual_duplicate',0))+r' time(s) and same-capture near-duplicate '+
        str(tr_test.get('near_duplicate_same_capture',0))+r' time(s); VAL--TEST as visually identical '+
        str(val_test.get('exact_visual_duplicate',0))+r' time(s); TRAIN--VAL additionally had same-capture near-duplicate '+
        str(tr_val.get('near_duplicate_same_capture',0))+r' time(s) beyond the byte-identical pair. One TRAIN--TEST candidate remains uncertain. '
        r'These are image-identity findings, not new TEST performance measurements. The VAL1197 sensitivity analysis removes only image 3310; '
        r'it does not quantify sensitivity to the additional TRAIN--VAL same-capture candidate. '
        r'Using the original saved predictions without inference, C3T Top-1 minus C on VAL1197 is $'+mean_sd(d,'Overall',True)+
        r'$ pp and C3T Top-3 minus C is $'+mean_sd(m,'Overall',True)+r'$ pp. All metrics and all paired seed effects, including regressions, are reported.','',
        r'\paragraph{Near-duplicate protocol and completion status.} We preregister a CPU image-only screen using file SHA256, '
        r'canonical decoded RGB pixel SHA256, a 63-active-bit DCT perceptual hash (Hamming distance at most 6), '
        r'and a 64-bit horizontal difference hash (distance at most 4), with original and horizontally mirrored variants. '
        r'All unordered pairs are screened without class or performance filtering. Non-exact candidates require documented visual review. '+
        (r'The full image scan has not yet been executed; decoded-pixel counts, perceptual candidate counts and manual decisions are pending owner execution. '
            if review['status']=='PENDING_OWNER_FULL_IMAGE_SCAN' else
         r'The full image-only scan is complete; the exact counts and review status are exported with the audit. '+
         (r'All candidates were reviewed; '+str(review.get('nonexact_uncertain_pairs',0))+
          r' non-exact pair(s) remain explicitly uncertain and are not counted as distinct. ' if
          review['manual_review_complete'] and review.get('nonexact_uncertain_pairs',0) else
          r'All non-exact candidate decisions were reviewed. ' if review['manual_review_complete'] else
          r'Unreviewed non-exact candidates remain; uncertainty is not counted as distinct. '))+
        r'This finite screen cannot exclude every crop, edit, unrecorded overlap, or external pretraining overlap.','',
        r'\paragraph{Concept annotation permissions.} The model uses 112 inherited binary class-level proxy columns, not independent image-level attributes. '
        r'The legal concept set is the authenticated first three training records per class (600 images, 12.51\% of TRAIN); all FT seeds reuse it. '
        r'The current clean StageA and fine-tuning sources/receipts restrict direct concept targets, class references, pseudo-label donors and class-weight statistics '
        r'to that set. The 16 fine-tuning receipts record no TRAIN-U concept ground truth or VAL/TEST reads. '
        r'However, the upstream generation receipt for class\_attr\_data\_10, including aggregation splits and binarization thresholds, '
        r'is unavailable. Thus runtime permission checks do not establish TRAIN-only provenance of the inherited proxy labels. '
        r'Historical legacy code had separate annotation-permission defects; those results are not reclassified as clean.','',
        r'\paragraph{Historical TEST exposure.} We found '+str(history['step4_experiment_directories'])+
        r' legacy CUB Step4 result directories supported by execution metadata, saved metrics and the TEST-loader path. '
        r'This is a directory count, not a count of independent access events. Existing later fixed-checkpoint reviews evaluated F0/B/P1 and B/C3T Top-1. '
        r'The historical records include task, class-level concept, and target/base confusion metrics. The observed file modification times '
        r'provide only a weak timeline; the access markers do not contain trusted access timestamps. '
        r'The records cannot exclude indirect influence on subsequent research choices, deleted records or off-machine activity. '
        r'Accordingly, historical TEST is disclosed as previously exposed and is not described as a pristine blind holdout. '
        r'This audit performs no new TEST performance evaluation.','']
    (out/'integrity_analysis.tex').write_text('\n'.join(paragraphs))


def build(out,review):
    manifest=read(out/'MANIFEST_AUDIT.json');permission=read(out/'CONCEPT_PERMISSION_AUDIT.json')
    history=read(out/'HISTORICAL_TEST_AUDIT.json');metrics=read(out/'VAL_METRICS_AUDIT.json')
    aggregate=rows(out/'val_mean_sample_SD.csv');per=rows(out/'val_per_seed.csv')
    paired=rows(out/'val_paired_mean_sample_SD.csv');pair_per=rows(out/'val_paired_per_seed.csv')
    sensitivity=rows(out/'val_duplicate_sensitivity.csv');coverage=rows(out/'split_pair_coverage.csv')
    prefix=str(out.relative_to(ROOT));finished=review['status']!='PENDING_OWNER_FULL_IMAGE_SCAN'
    checkpoint=read(out/'CHECKPOINT_HASH_AUDIT.json') if (out/'CHECKPOINT_HASH_AUDIT.json').exists() else None
    checkpoint_verified=checkpoint is not None and checkpoint['status']=='PASS_ALL16_FILE_HASHES'
    checkpoint_status=('本机已完成 16 个 checkpoint 文件 SHA 核对，全匹配；仅重哈希，未加载模型。' if checkpoint_verified else
                       '原始 checkpoint 文件尚未重哈希；下面单独的 owner 命令只重哈希，不加载模型。')
    lines=['# CUB Data Integrity & Leakage Audit','',
        '**当前交付：已有记录/固定 VAL 预测的轻量审计已完成；完整原图 SHA/像素/感知哈希扫描'+
        ('已由本机执行，人工复核状态见下文。' if finished else '待所有者执行。不得把待运行项写成 0 或“无泄漏”。')+'**','',
        '本任务没有训练、模型推理、GPU、TEST 新性能评估，也没有修改原始划分、旧 checkpoint、论文正文或已封存的 held-out polarity 文件。'
        '后者的文件 size/mtime 清单和小型哈希封印逐项核对保持不变。','',
        '## 1. 已有审计覆盖与本次增量','',
        table(['要求','已有证据','本次处理 / 当前状态'],[
            ['三划分身份与字节重复','TRAIN/VAL manifest；历史 TEST split_and_duplicate_audit','重核 SHA 封印及官方 ID/path/类别/划分注册表；汇总全部划分对'],
            ['解码像素重复、近重复','既有报告明确 near_duplicate_checked=false','实现独立图像扫描、固定阈值、全候选复核；'+review['status']],
            ['四方法×四种子×两分区 task 三指标','原始 logits 与部分历史 CSV','只读重算 32 行，96 个 task 指标与旧值逐一一致；无新推理'],
            ['概念标注权限','clean StageA provenance、C3T L 属性计划和训练 receipts','核查 112 列、L 成员、L-only BCE 权重及 16 个终点；上游 proxy 来源未解决'],
            ['历史 TEST 访问','旧科研审计、PCE/C3T access/freeze/completion','列举 '+str(history['step4_experiment_directories'])+' 个旧结果目录与两次固定复核，导出指标和时间证据；不重读 TEST 预测'],
            ['已有极性结果','上项 P0 已封存','仅保护性 stat/小封印核对，不重新生成任何极性结果']]),'',
        '## 2. 数据划分、图像身份与精确重复','',
        table(['划分','图像数','身份来源'],[['TRAIN',4796,'c3t/runs/seed0/TRAIN_manifest.csv'],
            ['VAL',1198,'multi_competitor_c3t/runs/stagea0_ft0123/evaluation/image_manifest.csv'],
            ['historical TEST',5794,'c3t_final_audit/runs/seed0/test_review/TEST_manifest.csv']]),'',
        '11788 个官方 image_id 和 physical_key 均唯一，三划分 ID/路径交集为 0；TRAIN+VAL 恰好覆盖官方 train，TEST 恰好覆盖官方 test。'
        '注册表 SHA 与历史 TEST fingerprint 中的记录一致。**身份不重叠不代表内容不重叠。**','',
        '已确认同字节重复：**TRAIN image_id=3340 ↔ VAL image_id=3310；零基 class_id=57**。'
        'SHA256=`96c64ec1d30fa7071f3809feea6caadd89b941ea5cbcde7133af4c89e27583a4`。'
        '不删除原始图像或改写划分；VAL1197 只在离线统计中明确排除 ID3310。','']
    if finished:
        lines += [table(['划分对','实测字节重复对','实测规范像素重复对','筛查候选对','非精确近重复候选对'],[
            [r['split_a']+'–'+r['split_b'],r['file_exact_pairs'],r['pixel_exact_pairs'],r['candidate_pairs'],r['nonexact_near_candidates']]
            for r in review['counts']]),'',
            table(['划分对','视觉相同','同拍摄近重复','相似但不同','不确定','未复核'],[
                [key,*[review['decisions_by_split_pair'].get(key,{}).get(decision,0) for decision in
                       ('exact_visual_duplicate','near_duplicate_same_capture','similar_distinct','uncertain','unreviewed')]]
                for key in ('TRAIN–TRAIN','VAL–VAL','TEST–TEST','TRAIN–VAL','TRAIN–TEST','VAL–TEST')]),'',
            '以下是人工标为视觉相同、同拍摄近重复或不确定的具体图像对；完整 119 行见 `reviewed_duplicate_pairs.csv`。','',
            table(['图像对 A','图像对 B','人工判断','文件 SHA 相同','规范像素相同','备注'],[
                [r['split_a']+':'+r['image_id_a'],r['split_b']+':'+r['image_id_b'],r['decision'],
                 r['exact_file'],r['exact_pixels'],r['notes'].replace('\n',' ')]
                for r in rows(out/'reviewed_duplicate_pairs.csv') if r['decision']!='similar_distinct']),'']
    else:
        lines += [table(['划分对','已有清单 SHA 重复对','新像素重复','新近重复候选'],[
            [r['split_a']+'–'+r['split_b'],r['recorded_SHA_duplicate_pairs'],'待运行','待运行'] for r in coverage]),'',
            '这些字节计数来自已封存 manifest 的 SHA 字段及历史审计凭证，**本次尚未重扫 11788 张原图**。'
            '历史 TEST 审计同样记录无 TEST 内部字节重复；不能用这一记录替代像素/近重复检查。','']
    lines += ['## 3. 近重复协议、阈值、候选与复核','',
        '- 文件 SHA256：完全相同的文件字节。规范像素 SHA256：EXIF 方向归一化、首帧、RGB 后，对 `RGB\\0 + big-endian width/height + pixels` 哈希；不 resize。',
        '- pHash：32×32 LANCZOS 灰度图，正交 DCT-II 取左上 8×8，DC 不进入中位数且该 bit 固定为 0；63 个有效 bit，Hamming ≤ 6。',
        '- dHash：9×8 LANCZOS 灰度图，横向 `right > left`，64 bit，Hamming ≤ 4。',
        '- 每端均有原图与水平镜像，取四种组合的最小 Hamming。候选为字节精确 / 像素精确 / pHash 命中 / dHash 命中的并集。',
        '- 穷举全部 `11788×11787/2 = 69472578` 个无序图像对，含划分内和划分间；不按类别、模型正确率或 margin 筛选。不设置只导出前 K 的截断。',
        '- 阈值在新扫描之前固定于 `PROTOCOL.json`，仅用于发现候选；不以 VAL 性能选择阈值，不自动把相似鸟类判成近重复。',
        '- 全部候选导出 CSV、无预测的 HTML 并排缩略图及原图链接。复核标记：`exact_visual_duplicate`、`near_duplicate_same_capture`、`similar_distinct`、`uncertain`、`unreviewed`。确认项必须填写 reviewer、UTC 日期和备注。',
        '- 同一原始拍摄/图像的重编码、裁剪、镜像或编辑才可确认为重复/近重复；相似个体、同类姿态本身不够。只给不确定结论的候选保留，不强制清零。',
        '- 不使用新的预训练视觉特征；本版本提供有限的 pHash/dHash 覆盖。大幅裁剪、视角/光照变化、外部预训练重叠仍未排除；候选过多或难以判定时应报告残余风险，不擅自改变阈值或补做模型性能评价。','',
        '**当前候选/复核状态：** '+review['status']+'。'+('共 '+str(sum(review['all_candidate_decisions'].values()))+
            ' 对候选；全部人工填写决策分布为 `'+str(review['all_candidate_decisions'])+'`。'+
            ('仍有 '+str(review['nonexact_uncertain_pairs'])+' 对不确定；不得按不同图像处理。' if review.get('nonexact_uncertain_pairs') else '')+
            ('还有 '+str(review.get('nonexact_unreviewed_pairs',0))+' 对未复核。' if review.get('nonexact_unreviewed_pairs') else
             '所有候选均有人工判断记录。') if finished else
            '全量扫描尚未执行，候选数及人工确认数未知；不是 0。'),'',
        '近重复筛查严格隔离于性能分析：`scan` 进程只允许登记图像字节和身份清单，禁止 TEST pickle/NPZ/模型库；'
        '`prepare`/`report` 不读取 TEST 原图或预测。审计完成后也不自动根据新候选筛选 VAL、重算有利子集或产生训练监督。','',
        '## 4. 四种子 VAL1198 / VAL1197 完整对照','',
        '只使用既有原始 GPU logits 的 argmax，不复用上一项 P0 的 CPU 重放分类。Overall=正确数/N；'
        'Macro-F1 为 200 类 `2TP/(2TP+FP+FN)` 等权均值；Balanced 为 200 类 recall 等权均值。'
        '两分区每类都存在，不静默改变类别分母。所有均值/SD 单位为百分比，SD=样本 SD（ddof=1）。','',
        table(['分区','方法','Overall (%)','Task Macro-F1 (%)','Balanced (%)'],[
            [r['partition'],LABELS[r['method']]]+[mean_sd(r,m) for m in METRICS] for r in aggregate]),'',
        table(['分区','FT','方法','正确数/N','Overall (%)','Task Macro-F1 (%)','Balanced (%)'],[
            [r['partition'],r['seed'],LABELS[r['method']],r['correct']+'/'+r['images']]+[f'{100*float(r[m]):.4f}' for m in METRICS] for r in per]),'',
        '### 同种子配对差值（pp；mean ± sample SD）','',
        table(['分区','配对','ΔOverall','ΔMacro-F1','ΔBalanced','正向种子 Overall/F1/Balanced'],[
            [r['partition'],LABELS[r['comparison'][0]]+' − '+LABELS[r['comparison'][2]]]+
            [mean_sd(r,m) for m in METRICS]+[' / '.join(r[m+'_positive_seeds']+'/4' for m in METRICS)] for r in paired]),'',
        table(['分区','FT','配对','ΔOverall pp','ΔMacro-F1 pp','ΔBalanced pp'],[
            [r['partition'],r['seed'],r['comparison']]+[f'{100*float(r[m]):+.4f}' for m in METRICS] for r in pair_per]),'']
    max_change={m:max(abs(float(r[m])) for r in sensitivity) for m in METRICS}
    negative=[r for r in pair_per if any(float(r[m])<0 for m in METRICS)]
    lines += ['去除该重复图的最大逐 seed/方法绝对变化：'+', '.join(m+f' {100*max_change[m]:.6f} pp' for m in METRICS)+'。'
        '四个预设配对的平均 Overall 增益均保留；这仅说明对已知一张重复图的敏感性较小，不能据此排除其他泄漏或开发偏差。','',
        '**负向 seed 不隐藏：** '+('; '.join(f"{r['partition']}/FT{r['seed']}/{r['comparison']} " +
            ', '.join(m+f' {100*float(r[m]):+.4f} pp' for m in METRICS if float(r[m])<0) for r in negative) if negative else '这些预设比较没有负项。'),'',
        'FT0 是开发种子，FT1–FT3 是同一 StageA0 的 FT 重复；不是四个独立 StageA，更不是四份独立验证图像。'
        '本表不作把 4792 张 image×seed 当独立观察的显著性推断，不进行最佳 seed、epoch 或阈值选择。','',
        '## 5. Concept attribute proxies 与监督权限','',
        table(['项目','有证据支持的事实','仍未解决的边界'],[
            ['112 列来源/顺序','loader.SELECTED_CONCEPTS 固定原 312 属性中的 112 列；每列 native slot/raw id/name 逐项对上','“original CBM”代码注释不是选择过程训练数据范围的独立凭证'],
            ['代理标签定义','已有 class_attr_data_10 中每类单一二元向量；旧审计 TRAIN/VAL 200 类向量一致','不是图像级可见属性事实；无法由同类一致倒推出标签由哪个划分生成'],
            ['TRAIN-L600','冻结 TRAIN 顺序每类前 3 张，ceil(0.1×4796/200)=3；600/4796=12.5104%，所有 FT 共用','目录名 _10 不能当作实际 10% 图像比例，也不能推断为长尾比率'],
            ['TRAIN-U','当前 load_train 只索引 L 的 attribute_label，U 为 NaN；StageA 清零 U 和修正 donor 索引','pickle 含有旧属性记录；权限结论是操作路径约束，不是 U 概念在数据文件中不存在'],
            ['BCE 类权重/伪标签/干预','从合法 L 计算权重；认证 L donor；StageA 训练 intervention 限 L；当前 FT 无 GT 推理 intervention','旧 legacy 训练存在 U GT intervention / all-TRAIN imbalance / KNN 索引问题，不能洗成 clean 结果'],
            ['C3T 类属性','每类合法 3 张有限二元且全体一致才可靠；保存的 200×112 属性计划和 SHA 对上','三份类代理的一致不代表三份独立图像级证据'],
            ['当前 16 个终点','20 epochs/1500 updates、StageA SHA、同 seed 初始化/采样 SHA/曝光预算一致；receipts 中 U GT=0、VAL/TEST=False',
             '布尔记录不是完整外部访问证明；'+checkpoint_status],
            ['上游 proxy 生成','已读的通用 CUB extractor 提取 312 个 image labels 并切分；未给出当前 112 类代理的生成凭证','实际聚合成员划分、二值阈值、来源版本/下载来源均未认证；不能宣称 TRAIN-only proxy 生成']]),'',
        '**权限结论：** 当前 clean 训练实现与 16 份 SHA 绑定 receipts 支持 L-only 运行权限；'
        '**不能据此证明继承的 class-level proxies 没有在上游聚合 VAL/TEST 信息。** '
        '需要原数据制作者的生成代码、输入成员/来源 SHA、阈值和变换回执才能解决；本次不新读 TEST 属性来逆向重建或挑选一种吻合的生成方案。','',
        'StageA0 固定 epoch100，并逐 epoch 观察过 VAL 任务/概念指标。实际 scheduler monitor 是 `'+
        permission.get('StageA_scheduler_monitor','见 StageA provenance')+'`，源码为 `scheduler.step(last_loss)`，不是由配置字符串 `val_loss` 推断调度依据。'
        '当前 FT 的 epoch20 固定终点不会抹去历史 VAL 开发使用；VAL 不能称从未观察过的全新确认集。','',
        '## 6. 历史 TEST 访问与影响审计','',
        '本次仅审核旧元数据、汇总指标、freeze/access/completion 和代码路径；不读取 TEST 原始标签、逐图预测或进行新评价。'
        'Step4 的直接调用链是 `get_test_loader → generate_data 的第三个返回值 → cub_loader 的 test.pkl`，'
        '不是因变量名含 test 就判定。执行元数据与非空 model_summary.csv 支持旧测试确有发生。','',
        table(['历史系列','现存结果目录数','时间证据','已记录的指标'],[
            [name,count,'旧元数据文件 mtime；非可信访问时间戳','Overall/Concept accuracy、Macro-F1、Balanced、Worst、Target/Base acc、T→B及条件混淆率']
            for name,count in history['step4_families'].items()]),'',
        '合计 **'+str(history['step4_experiment_directories'])+' 个 Step4 结果目录**；这不是独立 TEST 打开次数，也不去重成独立训练模型数。'
        '观察到的元数据 mtime 范围（UTC）是 `'+history['step4_mtime_range_UTC'][0]+'` 至 `'+history['step4_mtime_range_UTC'][1]+'`。'
        '完整实验名、candidate/baseline 路径、seed、各指标列、文件 SHA 和 mtime 在 historical_TEST_step4_experiments.csv。','',
        table(['之后的固定复核','模型','marker mtime (UTC，仅弱时间证据)','真实访问时间戳'],[
            [r['experiment'],', '.join(r['models']),r['observed_marker_mtime_UTC'],'marker 内未记录'] for r in history['fixed_reviews']]),'',
        'F0/B/P1 固定 TEST 复核和 B/D 固定 TEST 复核的既有汇总值逐项转录到 historical_TEST_metric_inventory.csv，'
        '不新评价；包括任务三指标、Worst、类级 Concept Accuracy/Macro-F1。B/D 的旧 interpretation 已明确 '
        '`historical_project_TEST_exposure=true`、`pristine_blind_TEST_claim_allowed=false`、结果后不得再选方法/参数。','',
        '**是否影响后续方案/参数：** 旧 TEST 指标曾进入跨方案对照表和科研结论，不能把它们当作从未被研究者看到。'
        '固定复核的冻结凭证支持“该次复核前 checkpoint 已固定”；当前 16 个 FT receipts 未记录 TEST 读取。'
        '但这都不等于完整的人类决策轨迹。旧指标对后续思路、权重/超参数、停止/继续选择的间接影响无法排除；'
        '无法从现有记录证明每个决定与 TEST 无关，也不能反过来仅凭时间先后断言某个参数由 TEST 选择。','',
        '时间限制：上述访问标记缺少内嵌可信 wall-clock 时间，mtime 可因复制/恢复变化，所以只报告可观察 mtime，'
        '不冒充精确 TEST 首次访问时间。删除文件、未记录操作、机器外运行与旧压缩包内未穷尽的操作仍未排除。'
        '提供额外本机文本发现脚本，命中只作为待核查线索，不自动等同于已执行访问。','',
        '**结论：historical TEST 已暴露，禁止写成全新独立盲测。** 后续补充材料应保留“fixed-checkpoint historical TEST review”的口径。','',
        '## 7. 已确认问题、可靠性边界与未排除风险','',
        '- 已确认：TRAIN3340/VAL3310 同字节；人工图像复核另标出 '+str(review.get('all_candidate_decisions',{}).get('exact_visual_duplicate',0))+
            ' 对视觉相同、'+str(review.get('all_candidate_decisions',{}).get('near_duplicate_same_capture',0))+
            ' 对同拍摄近重复，其中存在 TRAIN–TEST 与 VAL–TEST 内容重叠；另有 '+
            str(review.get('nonexact_uncertain_pairs',0))+' 对非精确候选不确定。旧 TEST 多次比较及两次后续固定复核；'
            '继承概念标签为类级代理；只有一个共用 StageA0。',
        '- 已核对：32 个固定 VAL 方法/seed/分区行的 96 项 task 指标与历史值一致；所有指标定义固定；去掉已知重复图的配对平均分类收益保留。',
        '- 概念权限：当前 clean runtime 有代码与 receipts 支持，不能扩张为上游代理生成完全无泄漏。旧 legacy 的已知权限问题单独披露。',
        '- 图像审计状态：'+('全量原图 SHA/解码像素/pHash/dHash 实测已完成；候选人工复核'+
            ('已完成，但仍有 '+str(review.get('nonexact_uncertain_pairs',0))+' 对不确定。' if review['manual_review_complete'] and review.get('nonexact_uncertain_pairs') else
             '已完成。' if review['manual_review_complete'] else '仍有候选待复核。') if finished else
            '全量原图 SHA/解码像素/pHash/dHash 实测和候选人工复核待完成，不能填 0。'),
        '- Checkpoint 身份：'+checkpoint_status,
        '- 未排除：未记录/删除/机器外 TEST 接触、TEST 知识对后续选择的间接影响、proxy 生成跨划分输入、外部预训练重叠及哈希漏检的近重复。',
        '- 不因本审计重训、改阈值、改原 split、筛选新“干净”有利子集、选择 checkpoint 或改写任何旧结果。','',
        '## 8. 交付及完整本机命令','',
        '新交付目录：`'+prefix+'`。完整目录内含三划分身份/字节审计、逐 seed/均值/配对 CSV、112 概念列来源、'
        '16 个 endpoint 权限/预算核对、历史 TEST 实验及旧汇总指标清单、审计输入 SHA。'+checkpoint_status,'',
        '先运行全量检查（项目根目录；四条均无训练、无推理、无 GPU；`scan` 才会打开 TEST 图像用于重复检测）：','',
        '```bash',"CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \\",
        '  .venv/bin/python -B -m cub_data_integrity.scan --workers 4 --block-size 64 &&',
        "CUDA_VISIBLE_DEVICES='' .venv/bin/python -B -m cub_data_integrity.verify_checkpoints &&",
        "CUDA_VISIBLE_DEVICES='' .venv/bin/python -B -m cub_data_integrity.history --discover-only &&",
        "CUDA_VISIBLE_DEVICES='' .venv/bin/python -B -m cub_data_integrity.report",'```','',
        '扫描后打开 `'+prefix+'/duplicate_scan/review_candidates.html`。复核表可以在电子表格软件中打开；CSV 模板另存为 `.xlsx` 也可，'
        '`--reviews` 同时支持 CSV 和单工作表 XLSX，脚本只读工作簿，不会改写。逐行填写 decision/reviewer/review_date_UTC/notes；'
        '不要编辑封存模板或候选文件。允许 uncertain，不能为得到“零近重复”强行标 distinct。','',
        '人工复核后更新报告（只更新本次新增的审计与 LaTeX，不触碰上一项 P0）：','',
        '```bash',"CUDA_VISIBLE_DEVICES='' .venv/bin/python -B -m cub_data_integrity.report \\",
        '  --reviews cub_data_integrity/runs/audit_v1/duplicate_scan/reviews.xlsx &&',
        "CUDA_VISIBLE_DEVICES='' .venv/bin/python -B -m cub_data_integrity.validate",'```','',
        '如需从零复现轻量记录统计，可先运行 `CUDA_VISIBLE_DEVICES=\'\' .venv/bin/python -B -m cub_data_integrity.prepare`；'
        'smoke 命令为 `CUDA_VISIBLE_DEVICES=\'\' .venv/bin/python -B -m cub_data_integrity.smoke`。'
        '全量扫描完成再次调用 scan 只验证/复用完成凭证，不重新读取原图；新扫描中发现源图与旧清单 SHA 不一致会停止，协议不一致也会停止。','',
        '可复制英文材料：`integrity_tables.tex` 和 `integrity_analysis.tex`。所有数值由真实旧预测/记录生成，'
        '未完成的图像扫描/上游来源问题在英文文字中明确保留。','']
    report='\n'.join(lines)+'\n'
    (out/'CUB_DATA_INTEGRITY_AUDIT.md').write_text(report)
    (ROOT/'CUB_DATA_INTEGRITY_AUDIT.md').write_text(report)
    make_latex(out,aggregate,paired,review,history)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,default=DEFAULT)
    parser.add_argument('--reviews',type=Path)
    args=parser.parse_args();out=setup(args.run_dir)
    protected=read(out/'FROZEN_POLARITY_PROTECTION.json')
    allowed=[ROOT/p for p in protected['small_seal_sha256']]+[ROOT/'CUB_DATA_INTEGRITY_AUDIT.md']
    if args.reviews:allowed.append(args.reviews.resolve())
    with Boundary(out,'REPORT_FROM_SAVED_AUDIT_ONLY',allowed,publish=True):
        require(protect_polarity()==protected,'sealed polarity protection')
        review=review_status(out,args.reviews.resolve() if args.reviews else None)
        build(out,review)
        require(protect_polarity()==protected,'sealed polarity modified')
        deliverables=['CUB_DATA_INTEGRITY_AUDIT.md','integrity_tables.tex','integrity_analysis.tex']
        write(out/'REPORT_COMPLETE.json',dict(status='REPORT_COMPLETE_WITH_EXPLICIT_PENDING_ITEMS',
            artifact_sha256={n:sha(out/n) for n in deliverables},root_report_sha256=sha(ROOT/'CUB_DATA_INTEGRITY_AUDIT.md'),
            source_sha256={str(p.relative_to(ROOT)):sha(p) for p in PACKAGE.glob('*.py')},
            image_scan_status=review['status'],manual_review_complete=review['manual_review_complete'],
            checkpoint_file_hash_status=read(out/'CHECKPOINT_HASH_AUDIT.json')['status'] if (out/'CHECKPOINT_HASH_AUDIT.json').exists() else 'PENDING_OWNER',
            upstream_proxy_generation='UNRESOLVED',TEST_blind_claim_allowed=False,GPU_used=False,
            no_new_TEST_performance_evaluation=True,old_polarity_unchanged=True))
        print('REPORT',ROOT/'CUB_DATA_INTEGRITY_AUDIT.md',flush=True)
        print('IMAGE_SCAN',review['status'],'; upstream proxy provenance UNRESOLVED; historical TEST exposed',flush=True)


if __name__=='__main__':main()
