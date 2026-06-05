import json
from pathlib import Path


DATA_PATH = Path("data/chunks.jsonl")


FAQ_CHUNKS = [
    {
        "id": "faq_deepmd_force_loss_001",
        "category": "DeepMD",
        "topic": "force loss 不下降的排查",
        "source_type": "diagnostic_faq",
        "source_path": "/public/home/tht/work/graduation/forcefield/{5.6,5.11}/input.json;/public/home/tht/work/graduation/forcefield/{5.6,5.11}/lcurve.out",
        "tags": ["DeepMD", "force loss", "lcurve", "RMSE", "training", "data quality"],
        "text": "如果 DeepMD force loss 或 force RMSE 长时间不下降，优先把它当成数据质量、训练/验证分布差异、loss 权重和结构异常共同排查。已有 5.6 系列 input.json 使用 se_e2_a、rcut=6.0、start_pref_f=1000、limit_pref_f=1，训练到 120w/140w 时 force train RMSE 继续下降但 validation RMSE 稳在约 6.8e-02 eV/A，说明继续加步数不一定改善泛化。排查步骤：看 lcurve 中 train/val force RMSE 是否分叉；检查是否混入高力、坏接触、Gaussian fmax 被门控的结构；确认训练/验证切分是否覆盖同类 system；再考虑调 loss 权重、扩充高温/接触修复数据或降低异常样本权重。",
    },
    {
        "id": "faq_deepmd_overfit_001",
        "category": "DeepMD",
        "topic": "训练集下降但验证集不下降",
        "source_type": "diagnostic_faq",
        "source_path": "/public/home/tht/work/graduation/forcefield/5.6/lcurve.out",
        "tags": ["DeepMD", "overfit", "validation", "train RMSE", "generalization"],
        "text": "如果 DeepMD 训练集 RMSE 下降、验证集 RMSE 不明显下降，通常是过拟合或训练/验证分布不一致。5.6 系列中 80w 到 140w 的 train force RMSE 可从约 4.02e-02 降到 2.72e-02 eV/A，但 validation force RMSE 在 6.36e-02 到 6.79e-02 eV/A 附近，说明单纯延长训练对验证集收益有限。建议检查验证集是否包含训练集中少见的表面配体、Cd-H/H-H 接触、壳层缺陷或高温构型；优先扩充这些覆盖不足的构型，而不是只增加训练步数。",
    },
    {
        "id": "faq_deepmd_energy_force_tradeoff_001",
        "category": "DeepMD",
        "topic": "能量误差低但力误差高",
        "source_type": "diagnostic_faq",
        "source_path": "/public/home/tht/work/graduation/forcefield/5.6/lcurve.out;/public/home/tht/work/graduation/forcefield/5.6/test.sh",
        "tags": ["DeepMD", "energy RMSE", "force RMSE", "loss weight", "dp test"],
        "text": "能量 RMSE 很低但力 RMSE 偏高时，不代表模型已经足够好。已有测试中能量 RMSE/Natoms 可到约 1.3e-03 eV，而 force RMSE 仍可能在 3e-02 到 7e-02 eV/A 区间。对于分子动力学和 DP-GEN 主动学习，力的质量更直接影响轨迹稳定性和 model deviation。排查时应优先看 force train/val RMSE、最大力异常样本、Gaussian 力单位转换是否正确，以及训练集中是否有足够的局部畸变和表面接触结构。",
    },
    {
        "id": "faq_deepmd_choose_checkpoint_001",
        "category": "DeepMD",
        "topic": "如何选择 80w/120w/140w/160w 模型",
        "source_type": "diagnostic_faq",
        "source_path": "/public/home/tht/work/graduation/forcefield/5.6/{80w,120w,140w,160w}/lcurve.out;/public/home/tht/work/graduation/forcefield/5.6/160w/test.sh",
        "tags": ["DeepMD", "checkpoint", "dp test", "lcurve", "model selection"],
        "text": "选择 DeepMD checkpoint 不应只看训练步数。5.6 系列中 160w 的 dp test 表现较好，Energy RMSE/Natoms 约 1.305941e-03 eV，Force RMSE 约 3.041688e-02 eV/A；120w force RMSE 约 3.364924e-02 eV/A，80w 约 3.872203e-02 eV/A。若验证集 lcurve 已平台化，应结合独立 dp test、MD 稳定性和 DP-GEN model deviation 分布选模型；若更长步数只降低 train RMSE 而 val/test 不降，应优先补数据。",
    },
    {
        "id": "faq_deepmd_data_split_001",
        "category": "DeepMD",
        "topic": "训练/验证切分导致回答或模型不稳",
        "source_type": "diagnostic_faq",
        "source_path": "/public/home/tht/work/graduation/forcefield/02_split_data.py",
        "tags": ["DeepMD", "data split", "train", "validation", "dpdata"],
        "text": "当前数据切分策略是每个 system 前 90% 帧作为训练集、后 10% 帧作为验证集。这种切法简单，但如果轨迹前后分布不同，验证集可能集中在高温、坏接触或后期畸变构型上，导致 validation force RMSE 偏高。改进时可按 system、温度、构型类型和力大小分层切分，保证 train/val 都覆盖核心、壳层、表面配体、缺陷和高力样本。",
    },
    {
        "id": "faq_deepmd_freeze_compress_test_001",
        "category": "DeepMD",
        "topic": "freeze、compress 和 test 的顺序",
        "source_type": "diagnostic_faq",
        "source_path": "/public/home/tht/work/graduation/forcefield/{freeze.sh,compress.sh,test.sh,de_patch.py}",
        "tags": ["DeepMD", "freeze", "compress", "dp test", "graph.pb"],
        "text": "DeepMD 训练完成后，常规顺序是先 freeze 生成 graph.pb，再 compress 生成 graph-compress.pb，最后用 test.sh 或 de_patch.py test 在独立数据集上评估。不要只看训练 lcurve 就认定模型可用；压缩模型也需要单独 dp test，因为 graph-compress.pb 可能在速度和精度之间有细微差异。测试时记录 Energy RMSE/Natoms、Force RMSE 和使用的数据集路径，方便不同模型横向比较。",
    },
    {
        "id": "faq_dpgen_candidate_few_001",
        "category": "DP-GEN",
        "topic": "candidate 构型太少怎么办",
        "source_type": "diagnostic_faq",
        "source_path": "/public/home/tht/work/graduation/dp-gen-finetune/param.json;/public/home/tht/work/graduation/dp-gen-finetune/iter.*/01.model_devi/*/model_devi.out",
        "tags": ["DP-GEN", "candidate", "model deviation", "f_trust", "threshold"],
        "text": "DP-GEN candidate 太少时，优先检查 model_devi_f_trust_lo 和 model_devi_f_trust_hi 是否过窄、模型是否已经对当前探索空间过于一致、MD 步数和温度是否不足。已有 finetune 参数中 f_trust_lo=0.12、f_trust_hi=0.45，candidate 只来自 model deviation 落在阈值区间的帧。可尝试适度降低 lo 或提高 hi、增加 model_devi_jobs 的温度/体系覆盖、增加 nsteps 或降低 model_devi_skip，让更多不确定但未失败的结构进入 FP。",
    },
    {
        "id": "faq_dpgen_candidate_many_001",
        "category": "DP-GEN",
        "topic": "candidate 或 failed 太多怎么办",
        "source_type": "diagnostic_faq",
        "source_path": "/public/home/tht/work/graduation/dp-gen-finetune/param.json;/public/home/tht/work/graduation/ht-gen-contact-fix-moredata-fp24-20260601/param.json",
        "tags": ["DP-GEN", "failed", "candidate", "ratio_failed", "Gaussian", "bad contact"],
        "text": "candidate 或 failed 太多通常说明模型在当前探索空间不稳，或者初始构型中坏接触过多。先看 model_devi.out 中最大力偏差分布：如果大量帧超过 hi 阈值，会进入 failed 而不是 candidate。处理思路是收窄探索空间、降低温度或步数、修复 Cd-H/H-H 等接触、提高初始模型质量；如果只是阈值过严，可适度提高 f_trust_hi。ratio_failed=0.95 表示允许较高失败比例，但这不是解决数据质量问题的根本办法。",
    },
    {
        "id": "faq_dpgen_fp_failed_001",
        "category": "DP-GEN",
        "topic": "FP Gaussian 任务大量失败",
        "source_type": "diagnostic_faq",
        "source_path": "/public/home/tht/work/graduation/dp-gen-finetune/g16_wrap.sh;/public/home/tht/work/graduation/dp-gen-finetune/dpgen_patch.py",
        "tags": ["DP-GEN", "FP", "Gaussian", "SCF", "Normal termination", "walltime"],
        "text": "DP-GEN 的 FP Gaussian 任务大量失败时，应先区分是 SCF 不收敛、墙时间超时、坏接触导致高力，还是 dpdata 解析失败。g16_wrap.sh 已设置 MIN_DIST 门控、G16_WALL 墙时间和 FMAX_LIMIT 高力门控；dpgen_patch 会跳过没有 Normal termination、无法解析或空 system 的输出。排查时看 Gaussian log 是否 Normal termination、是否被 Aborted-by-walltime 或 Aborted-by-fmax-gate 改写，再决定是放宽计算设置、延长墙时间，还是清洗构型。",
    },
    {
        "id": "faq_dpgen_empty_system_001",
        "category": "DP-GEN",
        "topic": "空 system 或 dpdata dump 报错",
        "source_type": "diagnostic_faq",
        "source_path": "/public/home/tht/work/graduation/dp-gen-finetune/dpgen_patch.py",
        "tags": ["DP-GEN", "dpdata", "empty system", "dump", "post_fp"],
        "text": "如果 DP-GEN post_fp 阶段出现 empty system 或 dpdata dump 的 reshape 空数组错误，通常是该批 FP 样本全部失败或被门控跳过。补丁逻辑是在 energies 长度为 0 时写入 _SKIPPED_EMPTY_SYSTEM 标记并跳过 dump，避免空 system 拖死主流程。根因仍需回到 FP 失败原因：坏接触、SCF 不收敛、超时、高力门控或 Gaussian log 无法被 dpdata 解析。",
    },
    {
        "id": "faq_dpgen_threshold_001",
        "category": "DP-GEN",
        "topic": "model deviation 阈值怎么调",
        "source_type": "diagnostic_faq",
        "source_path": "/public/home/tht/work/graduation/dp-gen-finetune/param.json",
        "tags": ["DP-GEN", "model_devi_f_trust_lo", "model_devi_f_trust_hi", "active learning"],
        "text": "model deviation 阈值的作用是把帧分成 accurate、candidate 和 failed。lo 以下通常认为模型可信，lo 到 hi 之间进入 candidate，hi 以上认为风险太大。已有 finetune 配置使用 model_devi_f_trust_lo=0.12、model_devi_f_trust_hi=0.45。candidate 太少时可降低 lo 或提高 hi；failed 太多时可提高 hi、降低探索强度或先补更接近当前结构域的数据；accurate 太多且模型仍不稳时，说明探索空间可能太保守或模型间差异不足。",
    },
    {
        "id": "faq_dpgen_iter_diagnosis_001",
        "category": "DP-GEN",
        "topic": "如何判断 DP-GEN 一轮迭代效果",
        "source_type": "diagnostic_faq",
        "source_path": "/public/home/tht/work/graduation/dp-gen-finetune/iter.*/01.model_devi/task.*/model_devi.out;/public/home/tht/work/graduation/dp-gen-finetune/iter.*/00.train/*/lcurve.out",
        "tags": ["DP-GEN", "iteration", "lcurve", "candidate", "model_devi"],
        "text": "判断 DP-GEN 一轮是否有效，至少看三类指标：训练 lcurve 是否收敛且四个模型差异合理；model_devi.out 中 accurate/candidate/failed 比例是否平衡；FP 返回的数据是否成功加入下一轮训练。如果 candidate 为 0，主动学习没有补充新信息；如果 failed 占绝大多数，探索空间过激或结构质量差；如果新增数据后验证 RMSE 无改善，可能需要扩充不同类型构型或清理异常标签。",
    },
    {
        "id": "faq_gaussian_scf_001",
        "category": "Gaussian",
        "topic": "Gaussian SCF 不收敛怎么办",
        "source_type": "diagnostic_faq",
        "source_path": "/public/home/tht/work/graduation/dp-gen-finetune/g16_wrap.sh;/public/home/tht/work/graduation/data/02_optmization/opt.py",
        "tags": ["Gaussian", "SCF", "YQC", "QC", "maxcyc", "Normal termination"],
        "text": "Gaussian SCF 不收敛时，先确认 route 是否使用了更稳健的 scf 设置。DP-GEN FP 中常用 force b3lyp/genecp scf=(yqc,maxcyc=512) int=ultrafine nosymm；优化脚本也使用 scf=(qc,...) 和较高 maxcycle。若仍失败，检查结构是否有过近原子、异常配体接触或电荷/自旋设置错误。对于 DP-GEN，wrapper 会把没有 Normal termination 的任务跳过，避免失败样本污染后处理。",
    },
    {
        "id": "faq_gaussian_restart_001",
        "category": "Gaussian",
        "topic": "Gaussian opt 失败如何重启",
        "source_type": "diagnostic_faq",
        "source_path": "/public/home/tht/work/graduation/data/02_optmization/restart_failed.sh;/public/home/tht/work/graduation/data/02_optmization/opt.py",
        "tags": ["Gaussian", "opt", "restart", "chk", "oldchk"],
        "text": "Gaussian opt 失败重启的核心是复用 chk 并让 route 进入 restart。做法是检查 log 是否缺少 Normal termination，复制原 chk 为 restart chk，在 com 文件第一行加入 %oldchk=xxx_restart.chk，并把 route 改为 opt=(restart,calcfc,...) 或同等重启设置，然后重新 sbatch。若失败来自坏接触或高力结构，重启前应先修结构，否则只是重复失败。",
    },
    {
        "id": "faq_gaussian_force_unit_001",
        "category": "Gaussian",
        "topic": "Gaussian 力单位和符号怎么处理",
        "source_type": "diagnostic_faq",
        "source_path": "/public/home/tht/work/graduation/dp-gen-finetune/g16_wrap.sh",
        "tags": ["Gaussian", "force", "Hartree/Bohr", "eV/A", "fort.7", "unit conversion"],
        "text": "Gaussian 输出力用于 DeepMD/DP-GEN 标签时，必须注意单位和符号。wrapper 从 fort.7 读取力，并取负号作为 -dE/dx；Hartree/Bohr 到 eV/A 的换算系数是 27.2113862459 / 0.52917721092。如果力方向或单位错，DeepMD 的 force loss 会异常，模型可能看似训练但物理上不可用。若出现整体 force RMSE 异常高，应把单位转换作为第一批排查项。",
    },
    {
        "id": "faq_gaussian_fmax_gate_001",
        "category": "Gaussian",
        "topic": "为什么要设置 fmax 高力门控",
        "source_type": "diagnostic_faq",
        "source_path": "/public/home/tht/work/graduation/dp-gen-finetune/g16_wrap.sh",
        "tags": ["Gaussian", "fmax", "gate", "high force", "DP-GEN"],
        "text": "fmax 高力门控用于阻止明显异常的 Gaussian FP 样本进入训练集。wrapper 默认 FMAX_LIMIT=10.0 eV/A，若 Gaussian 正常结束但最大力超过阈值，会把 Normal termination 改写为 Aborted-by-fmax-gate，让 DP-GEN 跳过该样本。这样可以减少坏接触、高能畸变或标签异常对 DeepMD force loss 的污染。若大量样本被 fmax gate 拦截，应回头修初始结构和探索参数。",
    },
    {
        "id": "faq_gaussian_basis_001",
        "category": "Gaussian",
        "topic": "CdSe/CdS Gaussian 基组如何配置",
        "source_type": "diagnostic_faq",
        "source_path": "/public/home/tht/work/graduation/dp-gen-finetune/custom_basis.txt;/public/home/tht/work/graduation/dp-gen-finetune/g16_wrap.sh",
        "tags": ["Gaussian", "GenECP", "LANL2DZ", "Cd", "Se", "S", "basis"],
        "text": "CdSe/CdS 体系的 Gaussian FP 使用自定义 GenECP 基组。S 使用显式 S/SP/D 分段基组，C/O/H 使用 6-31G*，Se 和 Cd 使用 LANL2DZ，并在文件末尾给出 Se、Cd 的 LANL2DZ ECP 段。route 通常配合 b3lyp/genecp、force、scf=(yqc,maxcyc=512)、int=ultrafine 和 nosymm。若基组段缺失或元素顺序不一致，Gaussian 可能直接失败或产生不可用标签。",
    },
    {
        "id": "faq_datagen_bad_contact_001",
        "category": "DataGeneration",
        "topic": "生成结构出现坏接触怎么办",
        "source_type": "diagnostic_faq",
        "source_path": "/public/home/tht/work/graduation/data/01_generate_struture/generate.py;/public/home/tht/work/graduation/ht-gen/contact_fix_small_inorganic_base/README.md",
        "tags": ["DataGeneration", "bad contact", "collision", "Cd-H", "H-H", "ligand"],
        "text": "生成结构出现坏接触时，不要直接送入 DP-GEN 或 Gaussian。已有生成脚本包含 COLLISION_THR=1.9、BRIDGE_PROB=0.3、BRIDGE_DIST_RANGE=(3.6,5.2) 等避障和桥连参数；contact-fix 数据集专门处理 Cd-H、H-H 等表面接触问题。排查应看最小原子间距、Cd-O 配位、配体锚定位置和氢原子接触；必要时先做 contact-fix 或几何优化，再进入 DeepMD/DP-GEN 数据流。",
    },
    {
        "id": "faq_datagen_ligand_anchor_001",
        "category": "DataGeneration",
        "topic": "配体锚定和 Cd-O 截断",
        "source_type": "diagnostic_faq",
        "source_path": "/public/home/tht/work/graduation/data/02_optmization/coreshell.py",
        "tags": ["DataGeneration", "ligand", "Cd-O", "surface Cd", "optimization"],
        "text": "配体相关结构需要重点检查 Cd-O 锚定。coreshell.py 中使用 CD_O_CUTOFF=2.8 A 识别配体锚定的表面 Cd，这类规则会影响表面配位、坏接触筛查和后续优化。若 RAG 问到配体、表面 Cd 或乙酸根/甲酸根结构，应检索 DataGeneration 和 Optimization 类别，而不是只看 DeepMD lcurve。",
    },
    {
        "id": "faq_optimization_filter_001",
        "category": "Optimization",
        "topic": "优化数据如何筛选",
        "source_type": "diagnostic_faq",
        "source_path": "/public/home/tht/work/graduation/data/02_optmization/rename.py;/public/home/tht/work/graduation/data/02_optmization/opt.py",
        "tags": ["Optimization", "Gaussian opt", "filter", "atom count", "rename"],
        "text": "优化数据进入知识库或训练集前应筛选结构规模、命名、收敛状态和异常接触。rename.py 中存在 MIN_ATOMS、MAX_ATOMS、COPY_FILES 等规则，用于整理目标结构；opt.py 负责生成 Gaussian 优化输入和提交脚本。若优化任务失败，先按 Normal termination、chk、route、结构坏接触分层排查，再决定是否纳入数据。",
    },
    {
        "id": "faq_strain_ref_001",
        "category": "Strain",
        "topic": "strain 分析中的 opt_ref 作用",
        "source_type": "diagnostic_faq",
        "source_path": "/public/home/tht/work/graduation/strain_opt_ref_work/README.md;/public/home/tht/work/graduation/strain_pipeline(1)/README.md",
        "tags": ["Strain", "opt_ref", "reference", "CdSe", "CdS"],
        "text": "strain workflow 中 opt_ref.xyz 的作用是提供物理合理的参考结构，用于把目标结构的应变分解到层、壳或局部环境上。如果参考结构不合理，strain 结果会受尺度、取向或缺陷匹配影响。相关脚本会从 raw XYZ 和 reference-like opt_ref 构建分析输入，并输出 layers、strain 等结果。问到应变异常时，应同时检查参考结构、目标结构优化状态和 layer split 配置。",
    },
    {
        "id": "faq_rag_unknown_001",
        "category": "RAG",
        "topic": "为什么 RAG 回答不知道",
        "source_type": "diagnostic_faq",
        "source_path": "G:/rag/app.py;G:/rag/data/chunks.jsonl",
        "tags": ["RAG", "不知道", "retrieval", "context", "prompt", "knowledge base"],
        "text": "RAG 回答“不确定”或“不知道”通常不是大模型不会，而是检索上下文没有给出足够证据。当前提示词要求只根据参考资料回答，因此如果召回 chunk 只是参数片段、日志摘要或与问题不匹配，模型会保守拒答。改进方向包括：增加诊断型 FAQ chunk；给 chunk 加同义问法和 tags；把 source_path、topic、现象、原因、排查步骤写完整；对常见问题建立 query-friendly 的知识块；必要时放宽 top_k 或选择更精确的 category。",
    },
    {
        "id": "faq_rag_expand_001",
        "category": "RAG",
        "topic": "如何扩充科研 RAG 数据",
        "source_type": "diagnostic_faq",
        "source_path": "G:/rag/README.md;G:/rag/rag流程.md",
        "tags": ["RAG", "data expansion", "chunks", "FAQ", "evaluation"],
        "text": "扩充科研 RAG 数据时，不应只增加原始日志数量。更有效的结构是三层：第一层保留原始脚本、参数和日志摘要；第二层写诊断 FAQ，把常见问法映射到现象、原因、排查和修改建议；第三层建立评估问题集，检查每类问题能否召回正确来源。每个 chunk 应包含 category、topic、tags、source_path 和自洽正文，正文里写足同义词，例如 force loss、force RMSE、力误差、不收敛、candidate、failed、SCF 等。",
    },
    {
        "id": "faq_rag_category_001",
        "category": "RAG",
        "topic": "什么时候应该选择类别过滤",
        "source_type": "diagnostic_faq",
        "source_path": "G:/rag/app.py",
        "tags": ["RAG", "category", "filter", "retrieval"],
        "text": "类别过滤可以提高精度，也可能漏召回。问题很明确时，例如 Gaussian SCF、DeepMD lcurve、DP-GEN candidate，可以选择对应类别；问题跨流程时，例如 force loss 不下降，可能同时涉及 DeepMD、Gaussian 标签质量和 DataGeneration 坏接触，此时用 All 更稳。若模型回答不知道，先把类别切回 All，提高 top_k，再看检索来源是否真的覆盖问题。",
    },
    {
        "id": "faq_workflow_forcefield_001",
        "category": "DeepMD",
        "topic": "力场训练整体闭环",
        "source_type": "diagnostic_faq",
        "source_path": "/public/home/tht/work/graduation/forcefield;/public/home/tht/work/graduation/dp-gen-finetune",
        "tags": ["DeepMD", "DP-GEN", "Gaussian", "force field", "workflow"],
        "text": "本项目的力场训练闭环可以理解为：先由生成/优化脚本产生 CdSe/CdS 和配体结构；用 Gaussian 产生能量和力标签；用 DeepMD 训练、freeze、compress、test；再用 DP-GEN 做 model deviation 探索，把 candidate 送回 Gaussian FP 补数据。任何一环出问题都会表现为回答或模型不稳：生成结构坏会导致 Gaussian 高力失败，Gaussian 标签异常会导致 DeepMD force loss 异常，DeepMD 模型不稳会导致 DP-GEN failed 比例高。",
    },
]


def load_existing(path):
    rows = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def main():
    rows = load_existing(DATA_PATH)
    existing_ids = {row["id"] for row in rows}
    new_rows = [row for row in FAQ_CHUNKS if row["id"] not in existing_ids]

    if not new_rows:
        print("No new FAQ chunks to append.")
        return

    with DATA_PATH.open("a", encoding="utf-8", newline="\n") as f:
        for row in new_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Appended {len(new_rows)} FAQ chunks to {DATA_PATH}.")
    print(f"Total chunks: {len(rows) + len(new_rows)}")


if __name__ == "__main__":
    main()
