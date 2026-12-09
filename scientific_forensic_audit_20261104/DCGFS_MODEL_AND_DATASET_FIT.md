# D-CGFS：基础模型、数据集与研究问题适配审计

2026-11-04。依据当前源码、IDE可读归档与既有文本数值；没有运行任何程序。路径相对于 `/home/ubuntu/PycharmProjects/SSCBM-D-CGFS`。论文 DOCX/PDF 无法通过 IDE 读取，故本文判断的是实际实现与可读初稿材料的适配，不能冒充对原论文全文的逐句评议。

## 1. 是否选错 SSCBM：先给判断

**B 有直接结构依据，C 有已确认实现/协议依据；但“C 就能解释全部失败”已被修复实验削弱。A 不能直接成立；对“另一模型是否更适合”的比较仍属 D。**【源码确认】【既有实验支持】【证据不足】

| 选项 | 裁定 | 依据 |
| --- | --- | --- |
| A. SSCBM适合，只有合成设计不适合 | 不能把“基础模型适合”当作已证事实；可以确认当前合成设计与它的 native 路径不适配。 | 未有同条件普通CNN/其他CBM对照；F0在SSCBM上有实际改善，只能说明此模型仍有可利用的 native 学习能力。 |
| B. SSCBM内部结构使当前机制很难有效 | **支持，限定当前机制。** | 分类直接使用概率加权 contexts；空间 F 不是 native head 输入；离线混合不能自动保持 p/context 联合一致性。 |
| C. 理论可行，主要是实现或训练协议问题 | 实现/权限/BN问题确定存在；理论全链仍未经证明，不能断言修复就会成功。 | detached BCE/proto 无参数梯度；Stage3冻结参数但BN仍train；Phase3A在线接通后仍无稳定优势。 |
| D. 证据不足 | **适用于模型家族优劣和换backbone收益。** | 没有控制模型容量、初始化、数据、预算及合成定义的跨架构实验，无法判断“换ResNet/CNN就会好”。 |

## 2. 原始 SSCBM 与扩展的实际结构

| 用户问题 | 源码结论与关键片段 |
| --- | --- |
| 视觉 backbone | 实验配置 `configs/CUB-200-2011.yaml:L44` 为 resnet34；`models/construction.py:construct_model:L75–81` 解析resnet34；`dataset_specs.py:build_sscbm:L128–134` 亦明确传resnet34。类构造默认resnet50不代表这些实验真的用了resnet50。 |
| 1000维输出是什么 | 使用完整ResNet34，native context输入为其1000维fc输出；`concept_consistent_reweight/native.py:restore_clean:L32–37` 强制 `pre_concept_model.fc.out_features==1000` 和原Linear3584→200。 |
| ResNet50在哪 | `data/cub_loader.py:nearest_neighbors_resnet:L838–879` 用ImageNet ResNet50构建邻居pseudo；它不是最终task backbone，也不是Stage3训练模块。 |
| native p如何来 | `models/sscbm.py:SSCBM._forward:L259–269`：`context=context_gen(pre_c)`，`prob=prob_gen(context)`，再sigmoid。 |
| positive/negative contexts | `SSCBM.__init__:L75–106` 每概念Linear1000→64+LeakyReLU；`_forward:L292–294` 分成两个32维向量。它们是从全图特征产生的learned contexts，不是每个概念裁出的独立局部视觉patch。 |
| native logits | `SSCBM.compute_concept_embedding:L201–204`：`e+*p+e-*(1-p)`；`predict_task_from_concept_embedding:L213–214`：flatten→原c2y。 |
| spatial branch | `SSCBM.unlabeled_image_encoder:L141–154` 复用共享conv/layers1–4，再Linear512→32；`predict_concepts_from_feature_embedding:L227–235` 计算F与z点积并平均池化sigmoid得到q。不能把注释中的“backbone512/7×7”当作实际投影后张量。 |
| 它与native的有效训练连接 | StageA U BCE(q,pseudo)通过F更新空间projection与共享卷积，通过z更新context/p；`CleanSSCBM._run_step:L87–105`。**训练连接存在，但F/q不是native logits前向祖先。** |
| Stage1更新范围 | clean `stagea_seed0.py:fresh_model:L173–184`：`assert all(p.requires_grad...)`；SGD全网络，训练BN更新。legacy的模块结构同类，但监督权限不同。 |
| Stage3原始更新范围 | `step3_balance_training.py:hybrid_balance_train:L802–807,L853,L923` 冻结pre_concept_model参数，其他参数入Adam，随后model.train。真实CE可更新context/prob/head；缓存合成CE只更新head。 |
| 不直接参与native推理的可训练模块 | 空间fc受StageA空间loss或在线合成loss训练，但native y不依赖它；KNN encoder不是主模型。热图/定位/融合/质量过滤也不是最终native推理输入。 |
| synthetic features是否原生格式 | 真正进入head的z_s形状确为[B,112×32]；但来自“D Target contexts + 非D Base contexts + 全部Base p”的跨图混合。**形状兼容已确认，同一真实图像形成的联合分布兼容性尚未证明。** |
| 普通CNN feature synthesis有何不同 | 直接在普通CNN最后分类向量合成时，变化向量本身可成为head输入；此实现主要混合空间F，而native head吃的是另一条context/p向量。区别在依赖链和语义约束，不是名称或backbone深浅。 |

**原始实现旁证**：`clean_baseline/reference/official/models/sscbm.py:SSCBM._forward:L242–262` 直接写出：

```python
c_embedding = contexts[:,:,:emb_size]*probs.unsqueeze(-1) + contexts[:,:,emb_size:]*(1-probs.unsqueeze(-1))
c_pred = c_embedding.view((-1, emb_size*n_concepts))
y = self.c2y_model(c_pred)
image_feature = self.unlabeled_image_encoder(x)
# 此后才计算空间heatmap和q
```

当前模型把这段拆成共享函数，native结构本身不是D-CGFS凭空新增。官方PDF未读出，不能由该源码进一步推断原论文的全部贡献或官方报告精度。【源码确认】【证据不足】

## 3. 不能混同的五种对象

| 对象 | 含义 | 已知证据的边界 |
| --- | --- | --- |
| native p | 112个sigmoid概率；可与概念标签对比、干预 | p更准确不保证context/head对所有竞争类的margin改善。 |
| e+/e− | 每图每概念各32维、含全图判别信息的contexts | 类别可以通过contexts变化而改变，即使p不变；尚无证据它们是相互独立的语义因子。 |
| F / q | 空间projection特征/与z池化得到的辅助概念概率 | 热图响应或q-prototype几何不能当作native z几何。 |
| z_native | 同一图像p与同一图像contexts组合，是head实际输入 | 理解分类必须同时看p、contexts、head；不是只对112个概率作线性分类。 |
| z_synthetic | Base p与跨图contexts组合，默认不含F_s | Target上下文确实搬入D，但保持Base概率/非D上下文是否仍允许硬Target标签，无语义保证。 |

`step2_synthesize_data.py:run_synthesis:L1181–1184` 明确“非判别概念继续保留基座”；`step3_balance_training.py:predict_synthetic_with_task_concepts:L692–724` 明确保留Base概率再入head。因此不能用“D区域换成Target”推出“整张合成表示属于Target”。【源码确认】【合理推测】

## 4. 四数据集：任务究竟是什么

下表区分**源码定义**、**已有数量记录**和**尚无证据**。不根据数据集通用规模、目录尾缀或CSV行号自行计算样本数/分布；没有现成可信计数回执的项保留为空缺。

| 数据集 | 模型类别/概念 | 实际split来源与规模证据 | task labels / concept-L | 类别频数、不平衡与属性粒度 | 适配裁定 |
| --- | --- | --- | --- | --- | --- |
| CUB | 200 /112；emb32 | TRAIN4796、VAL1198，`clean_baseline/evidence/input_provenance.json:L29198–29210`；TEST5794，历史 `paper_tables/cub_global_analysis.md:L51` 与 `run_logs/phase1_cub_protocol_fixed_gpu/seed0_step3_dcgfs.log:L192` 记录。未重新读取test。 | 全TRAIN类别标签均合法；first3/class=600概念L，4196概念U；实际L比例.1251042535而非精确.1。 | 已有统计每类16–29，完整200类频数在 `clean_baseline/runs/stagea_seed0_numeric_repair/train_class_counts.csv`。现有StageA结果L32记录class-level binary attrs；loader本身只读取预处理标签，不能证明逐图可见性。 | 适合概念标注稀缺的细粒度分类；不能作为已经实施IR10类别长尾/类别标签半监督的证据。 |
| AwA2 | 50 /85；emb16 | `data/awa2_loader.py:load_data:L200–215` 按全体图像随机80/10/余数划分，非class-disjoint。**当前可读证据未确认实际N、各split精确数量/逐类频数/实际IR。** | 类别标签在每条样本中可用；概念L为ceil(r×TRAIN/50)每类顺序前若干，少数类不足则受实际数限制。 | `_get_concept_vector:L62–64` 直接 `l2c_dct[label,:]`，class-level确定；`label_based_neighbors:L66–92` 默认用同类合法L的同一属性向量。 | 可检验类属性模型；已知y时类属性可由同类L传递，不能称任务标签不足；自然频数是否构成所称长尾尚无证据。 |
| PBC/WBCAtt | 5 /31；emb32 | `data/pbc_loader.py:generate_data:L234–237` 指向pbc_attr_v1_train/val/test.csv；真实CSV在 `data/PBC/PBC_dataset_normal_DIB/`。**没有本轮可据以引用的既有split总量、逐类频数、IR回执。** | 每条row label完整；概念L按ceil(r×TRAIN/5)每类顺序前若干。 | `PBCDataset.__init__:L34–46` 11种形态学字段展开31维；逐row属性，不能自动当class-constant。旧五seedOverall约99.63–99.65，几近饱和。 | 任务难度/剩余错误数不利于验证细小弱类恢复机制；这不是数据集本身“选错”的实验定论。 |
| 7pt | 5诊断组 /19；emb32 | `data/pt_loader.py:Derm7ptDataset.__init__:L27–29` 按case_num与meta各index文件过滤；`generate_data:L298–301` 指定train/valid/test。**现成精确样本数、逐类频数、IR尚无证据。** | task诊断全部有标签；概念L名义上同样每类顺序quota；实际membership还有索引问题，不能声称已达到名义比例。 | 七种临床概念展开19维，逐病例属性；`__init__:L38–60`。旧五seedOverall65.62 vs61.42，但Macro45.79 vs48.70、Balanced45.45 vs52.39、Worst11.11 vs30.65。 | 可以研究概念诊断；旧结果体现整体与少数类指标冲突，不支持“平衡改善”；数据协议需单独认证。 |

所有“尚无证据”是**没有足够可引用的现成计数/执行回执**，不是声称文件不存在。未用代码遍历或运算来补造统计。

## 5. CUB：半监督与长尾定义的实质偏差

`data/cub_loader.py:CUBDataset.__init__:L812–822`：

```python
each_class_num = math.ceil(labeled_ratio * len(self.data) / N_CLASSES)
for idx, img_data in enumerate(self.data):
    class_label = img_data['class_label']
    if labeled_count[class_label] < each_class_num:
        self.l_choice[idx] = True
```

这只选择**概念监督权限**，没有删除其余图像的task labels。调用前的 `random.seed(seed)` 不会让原本顺序遍历随机化；不同fine-tuning随机种子不能冒充不同L集合或独立StageA初始化。【源码确认】

`clean_baseline/sscbm.py:CleanSSCBM._run_step:L88–105` 中task CE用所有y，native BCE只在l，U使用合法邻居pseudo。clean `concept_consistent_reweight/data.py:load_train:L95–118` 明确U属性存NaN、只抽取600合法L，并确认seed0为first3/class。【源码确认】

因此当前准确任务名是：**概念标注稀缺条件下、类别标签完整的细粒度分类及弱类表现分析**。称“semi-supervised concepts”可以；称“多数图像类别无标签的半监督分类”不符合代码。错误率高的weak class与数据少的tail class不是同义词。【源码确认】

`class_attr_data_10` 只是所用split目录名。当前真实每类16–29不能被解读为类别IR10。`prepare_imbalance_splits.py:build_long_tail_train_split:L53–77` 确实实现指数抽样：

```python
keep_ratio = (1.0 / float(imbalance_ratio)) ** (class_id / (N_CLASSES - 1))
keep_count = max(1, min(len(items), int(round(max_count * keep_ratio))))
```

但主配置 `configs/CUB-200-2011.yaml:L8–11` 与历史 `checkpoints/phase1_protocol_fixed/cub_seed0_dcgfs.pt.step3_protocol_config.json:L14`、clean/F0 protocol均指向原class_attr_data_10，**没有它们实际切换到IR10/50/100生成目录的执行证据**。脚本存在不等于实验执行。此结论限定这些已核查主运行；不能断言项目历史从未生成过任意长尾文件。【源码确认】【证据不足】

`data/cub_loader.py:find_class_imbalance:L1090–1096` 统计的是概念各列negative/positive比例；`generate_data:L1118–1119` 将其用于weight_loss。它不把类别分布改成长尾。`configs/AwA2.yaml:L15` 的 `use_imbalance:True` 在当前 `awa2_loader.generate_data:L224–278` 中没有对应task重采样分支；真正用来生成损失权重的键是weight_loss，且维度是85个属性。【源码确认】

类级属性还意味着：同类别三张L若已给出相同类属性，合成没有增加新的GT类属性知识；它改变的是表示组合/曝光和优化。这个设定不排除概念学习价值，但削弱“通过合成补充未知目标概念信息”的论证。所有逐图可见性、部位定位准确性仍需要独立标注证据，本项目现有类级GT不能提供。【既有实验支持】【合理推测】【证据不足】

## 6. 其他loader的具体取证发现

### AwA2：同类标签邻居与split随机性

`data/awa2_loader.py:label_based_neighbors:L69–92` 以已知类别标签选同类L，取同一class attribute向量；`configs/AwA2.yaml:L22` 默认 `use_resnet_neighbors:false`。不能把这写成与CUB完全相同的图像KNN概念pseudo协议。【源码确认】

`load_data:L202–215` 会按seed改变图像split。若checkpoint训练seed与评估seed/数据顺序未同时固定，便存在版本不匹配风险；没有逐运行匹配回执时不能认定已经泄露，也不能保证五seed只改变初始化。【源码确认】【证据不足】

### PBC：概念编码轴由各split自己构建

`PBCDataset.__init__:L44–46` 对当前CSV每列 `sorted(self.data[column].unique())` 独立建立编码。若某split缺少取值，维度或类别槽可能偏移；源码没有在此处复用统一mapping。**这是条件性协议风险，尚无现成证据表明这些实际CSV确实发生了槽错位，不能据此解释已观察分数。**【源码确认】【证据不足】

### 7pt：已定位到索引命名空间混用

`Derm7ptDataset.__init__:L28–29` 对full_meta过滤后 `.copy()`，没有reset_index；L70–75用 `iterrows()` 的原DataFrame索引写 `l_choice[idx]`；`nearest_neighbors_resnet:L179–182` 却按 `range(len(features))` 查询；`__getitem__:L199–207` 用 `iloc[idx]` 配同一个 `l_choice[idx]`。

```python
self.data = self.full_meta[self.full_meta['case_num'].isin(self.split_indexes)].copy()
# iterrows 的 idx 是保留下来的原索引
self.l_choice[idx] = True
# __getitem__ 的 idx 是位置
row = self.data.iloc[idx]
l = self.l_choice[idx]
```

索引空间不一致是源码确定的缺陷；实际标注权限错分数量、对7pt既有收益的影响尚无回执，不做重算。邻居local→global转换在该loader L189已有，不能把CUB KNN遗漏映射缺陷原样套给7pt。【源码确认】【证据不足】

此外，`__getitem__:L211–216` 图像读取异常时替换黑图；`nearest_neighbors_resnet:L152–162` 同样如此。实际异常频率/黑图数量尚无证据。它们属于数据完整性边界，不是已确认的D-CGFS失败原因。【源码确认】【证据不足】

## 7. 问题定义与实验是否一致

| 所声称的问题 | 实际证据 | 是否覆盖 |
| --- | --- | --- |
| 概念标签稀缺 | CUB合法600-L，U概念GT隔离 | 是，clean版本明确；legacy存在权限问题。 |
| task labels半监督 | 全TRAIN task CE、标签完整 | 否。 |
| 严格类别长尾/IR10 | 主运行自然CUB每类16–29，未见相应IR重采样配置 | 否，不能借目录名成立。 |
| 弱类因缺少关键概念而错 | VAL低acc选择与GT概率oracle | 仅部分固定错误敏感性，未完成可学习原因识别。 |
| 弱类相对Base修复 | 旧Base联合选择；clean报告组初始T→B=0 | 不等同全200类真实竞争边界。 |
| 不损害其他类的公平提升 | 7pt平衡指标恶化；clean一阶Base受损；Phase3控制不稳 | 当前证据不支持。 |
| SSCBM比其他基础模型更适合合成 | 没有同条件跨架构证据 | 尚无证据。 |

初稿材料 `paper_draft_materials.md:L51,L79–87` 把弱类、稀缺证据与类别不均衡并列；若原论文也如此定义，则与实际主实验覆盖范围不一致。**由于原论文不可读，该“若”不能删去。**【源码确认】【证据不足】

## 8. 可以下的结论

1. **CUB没有被证明“选错”。** 它适合已有概念稀缺细粒度任务，但无法替代真正的长尾/类别标签半监督验证；任务问题定义选宽了，是已可指出的偏差。【源码确认】【既有实验支持】
2. **SSCBM没有被证明是错误的模型家族。** 已证实的是当前合成设计混淆了两种表示，且在缓存路径中把监督限制在head；不是“ResNet34一定不如另一个backbone”。【源码确认】【证据不足】
3. **模型/数据适配问题不能替实现缺陷背锅，也不能因实现缺陷存在就把修复收益当作必然。** online修复、合法clean局部分析与F0对照给出的边界各不相同。【既有实验支持】
4. 尚缺的跨架构因果比较、真实IR操纵、逐图概念可见性、其他数据集权限/频数认证及独立StageA多seed，只能通过未来独立证据解决；本轮不设计或启动这些实验。【证据不足】
