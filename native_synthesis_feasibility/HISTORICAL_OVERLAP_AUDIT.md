# 历史重合性静态审查

审查结论：**在下列当前可读实现及已有数值中，没有找到“同类两张真实图＋native z局部插值＋当前线性margin贡献选槽＋原生概念模块梯度连接”四项同时成立的实质等价可信负面实验。可准备一次不训练的诊断；不能因此宣称新颖性。** 本文只记录重合关系，不开启历史方案复跑。助手未运行任何程序。

| 已审查实现 | 同类真实donor约束 | 直接局部混合native z | 本次d选槽 | 原生模块梯度 | 对本次的重合判断 |
|---|---|---|---|---|---|
| 原Step2离线D-CGFS | 无；异类Target/Base | 混contexts并保留base p，另有空间融合 | 类级GT gap | 保存后synthetic CE主要到head | 不等价；确有已确认失败路径 |
| Phase2 matched controls | 仍依原Target/Base | 原空间路线 | 原D/随机D/随机pair | 原detached路线 | 不等价；不能再用相同修复重跑 |
| Phase3A/3A.1 online | 仍异类、沿用物理源行 | 混contexts＋spatial预测p | 原GT-gap D或控制 | 已接通contexts/prob及spatial FC | 梯度连接已做过；本次不能把接通梯度称为贡献 |
| Feature mixup baseline | batch随机perm，不限制同类 | 混p与正负contexts后重新相乘 | 无Top-K或margin选择 | 存在在线路径 | 不等价于直接z插值 |
| NACR / Concept-Faithful | 样本与类原型对比 | masked z归一化后余弦对比 | GT原型绝对gap Top10 | 有 | native、rival及概念mask都非新内容，但没有本次同类插值 |
| CW | 无donor | 不合成 | margin q25＋概念距离选择样本 | F0原梯度 | 真实margin使用已做过；重加权负面结果不是本次插值结果 |
| synthesis_gradient_final | 原异类pair | 重建原base-p head输入 | 对原候选作梯度分析 | 被测CE只有head | 不等价；其NO-GO不被撤回 |

## 原始源码证据

1. **原合成与标签**：step2_synthesize_data.py::run_synthesis，1171–1184行提取target/base各自contexts及p，只在D替换正负contexts；1192–1214行的evaluate_fused_features把base p传入predict_from_features；1290行明确synthetic_labels=target_labels。1143–1147、1163–1165、1262–1268行的generic_mix清空D、随机空间mask和固定alpha。它不是同类native z插值。

2. **接通梯度已验证**：models/dcgfs_modules.py::differentiable_synthetic_forward，154–173行重跑两幅源图，188–202行mixed contexts并改用synthetic_concept_probs进入任务头。这是spatial推断p路线，不是直接对原native z做槽插值。step3_balance_training.py 1023–1050行进入on_the_fly路径；1096–1107行是合成BCE与prototype loss。不能再把“online、概念模块收到CE梯度”作为未试过的机制。

3. **最接近的feature mixup**：step3_balance_training.py::run_feature_mixup_loss，634–651行：
~~~python
lam = np.random.beta(alpha, alpha) if alpha > 0 else 1.0
perm = torch.randperm(imgs.size(0), device=imgs.device)
mixed_pos = lam * pos_emb + (1 - lam) * pos_emb[perm]
mixed_neg = lam * neg_emb + (1 - lam) * neg_emb[perm]
mixed_c_sem = lam * c_sem + (1 - lam) * c_sem[perm]
_, logits = model.predict_from_features(mixed_feat, mixed_pos, mixed_neg, mixed_c_sem)
soft_targets = lam * hard_onehot + (1 - lam) * hard_onehot[perm]
~~~
这没有同类限制、固定K或d选择。更关键的是mix(p)·mix(context)包含交叉项，通常不等于mix(p·context)，所以不能把此函数当作本次直接z插值的等价实验。961–962行确实接入feature_mixup训练分支。

4. **NACR**：nacr/data.py::build_frozen_train，221–254行从TRAIN提取native类原型、五个非真rivals，并按合法L的类级概念原型gap绝对值选10槽；不是W差向量与同类donor位移的内积。nacr/native.py::rival_contrast，112–128行以及nacr_concept_faithful/native.py对应函数，对masked native z与六个类原型做归一化相似度CE，不构造本次synthetic z。F0监督的主/副视图差别必须保留版本区分。

5. **CW**：concept_consistent_reweight/weights.py::build_weight_plan，24–45行使用当前真实类margin、每类q25、真实/竞争概念原型距离，形成1/2任务CE权重；没有donor或特征混合。其STATIC_REVIEW.md第11–14行与此源码一致。

6. **native可实现性**：models/sscbm.py::compute_concept_embedding，184–204行原式组合p和正负contexts；::predict_task_from_concept_embedding，206–214行flatten后原c2y_model。concept_consistent_reweight/native.py::restore_clean，9–39行严格确认完整state和原3584→200线性头；::configure_student 42–49行确认原生可训练范围；::native_forward 62–83行只对骨干no_grad。CleanSSCBM::_forward，clean_baseline/sscbm.py 59–77行在推理时去掉GT intervention。无需修改历史模型即可在原task输入空间进行本次诊断。

## 已有数值支持什么

- Phase2原梯度表：diagnostic_results/phase2_cub/gradient_path_audit_seed*.csv；synthesis_gradient_final/reference/PHASE2_MECHANISM_DIAGNOSTICS.md 18–28行总结synthetic task只到head、synthetic concept/prototype无有效梯度。matched_control_commands.sh 5–16行确认同一legacy checkpoint及异类pair。
- Phase3A报告synthesis_gradient_final/reference/PHASE3A_SYNTHESIS_GRADIENT_REPAIR_RESULTS.md 181–193行记录repaired梯度PASS但NO-GO。Phase3A.1实际diagnostic_results/phase3a1_cub/paired_control_effects_pp.csv第2行：Selected−RandomConcept Overall=-0.0241629pp，区间[-0.4298106,+0.3814848]；并非接通后指导机制稳定有效。
- Phase3A.1 generic_mix实际checkpoint sidecar：checkpoints/phase3a1_cub_seed0_generic_mix.pt.step3_protocol_config.json第7–12、28–38行记录旧checkpoint、on_the_fly/aligned_pool、关闭合成concept/prototype等。配合参考报告PHASE3A1_CAUSAL_DECOMPOSITION_RESULTS.md第6–9行，其空D、原base contexts和随机空间mask与本次不同。
- 历史feature mixup已有数值：diagnostic_results/problem6_strong_baseline/overall_comparison.csv第7行Overall=0.6668967898，第3行Fine-tune=0.6675871591。它说明该历史mixup没有显示明显优势，但不是clean同类native插值的公平负面证据。禁止与clean72–74%跨协议比较。
- Concept-Faithful NACR实际nacr_concept_faithful/runs/seed0/final_metrics.csv第3–5行：F0=0.7395659432，FR与FN均0.7404006678。不能把主视图概念协议产生的F0收益归于判别对比项，更不能据此虚构合成收益。
- CW实际concept_consistent_reweight/runs/seed0_fp32_audit_repair/RESULTS.md第10–18行记录F0/RW/CW Overall都73.9566，CW−F0 Macro-F1仅0.0147pp。该报告对“不同样本选择未产生独立有意义收益”的描述有现存数值支持。
- 原合成梯度最终NO-GO：synthesis_gradient_final/FINAL_REPORT.md第25、60–64、82、118–121行明确被测对象为原detached/base-p候选，非目标伤害、base类损害及TRAIN局部一阶边界。本次不能把它改写成所有native同类插值已被否定。
- FM/FI停止依据：image_specific_concept_pilot/runs/seed0_retry1/evaluation/decision.json第14–19行记录FI−FM=-0.584307pp、纠正18/新增25，结论NO_VERIFIED_TASK_BENEFIT_STOP_NO_SEARCH；该分支不再继续。

没有声称已经穷尽已删除文件或不可读取压缩包中的所有实验。本次审查足以区分所读实现，不构成文献新颖性检索。若后续独立研究者找到四项同时成立且协议可信的历史负面结果，应停止本候选，而非通过改名继续。
