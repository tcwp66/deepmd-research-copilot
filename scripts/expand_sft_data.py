from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SFT_PATH = ROOT / "sft_data" / "atomsim_sft_seed.jsonl"
EVAL_PATH = ROOT / "sft_data" / "eval_questions.jsonl"


CASES = [
    {
        "id": "deepmd_5p6_test_rank",
        "category": "DeepMD",
        "signal": "5.6/160w 的 Force RMSE=3.041688e-02，120w 为 3.364924e-02，80w 为 3.872203e-02",
        "meaning": "独立 dp test 中 160w 的力误差最低，说明它在该测试集上泛化最好。",
        "checks": "同时检查 Energy RMSE/Natoms、测试集来源、压缩前后误差和短 MD 稳定性。",
        "advice": "优先把 160w 作为候选模型，但不要只凭训练步数或 lcurve 训练误差下结论。",
    },
    {
        "id": "deepmd_lcurve_gap_120w",
        "category": "DeepMD",
        "signal": "120w rmse_f_val=6.79e-02 但 rmse_f_trn=3.27e-02",
        "meaning": "训练集误差低而验证集误差较高，说明泛化差距已经出现。",
        "checks": "检查验证集是否包含更难的温度、坏接触、高力帧或不同结构类型。",
        "advice": "不要只继续加训练步数，应结合独立 dp test、数据覆盖和异常样本清洗判断。",
    },
    {
        "id": "deepmd_lcurve_lr_floor",
        "category": "DeepMD",
        "signal": "lcurve.out 最后一列学习率已经降到 3.5e-08",
        "meaning": "训练已经接近预设学习率末端，同配置继续训练的收益通常有限。",
        "checks": "看 rmse_f_val 是否还在下降，训练和验证差距是否扩大。",
        "advice": "如果验证不再改善，优先补数据、清洗异常帧或调整模型容量。",
    },
    {
        "id": "deepmd_rcut_scan",
        "category": "DeepMD",
        "signal": "rcut=4.0 验证力误差约 1.50e-01，rcut=6.0 约 8.72e-02，rcut=8.0 约 8.80e-02",
        "meaning": "4 A 截断半径太短，6 A 已覆盖关键邻域，8 A 继续增大收益不明显。",
        "checks": "确认盒子尺寸满足截断要求，并比较 dp test 与 MD 稳定性。",
        "advice": "优先使用 rcut=6.0 作为成本和精度的折中配置。",
    },
    {
        "id": "deepmd_neuron_scan",
        "category": "DeepMD",
        "signal": "neuron 25_50_100 到 50_100_200 后验证力误差从 8.72e-02 降到 7.92e-02",
        "meaning": "增大网络容量带来一定收益，但训练误差下降更明显时要警惕过拟合。",
        "checks": "比较训练/验证差距、独立 dp test 和模型偏差分布。",
        "advice": "把大网络作为候选，而不是直接认为越大越好。",
    },
    {
        "id": "deepmd_axis_scan",
        "category": "DeepMD",
        "signal": "axis_neuron=16 验证力误差 8.72e-02，axis_neuron=32 为 8.28e-02",
        "meaning": "axis_neuron 增大有小幅收益，但不是主要瓶颈。",
        "checks": "检查数据覆盖、rcut、异常帧和独立测试集误差。",
        "advice": "继续加 axis_neuron 前，先确认误差瓶颈不是数据质量。",
    },
    {
        "id": "deepmd_type_map",
        "category": "DeepMD",
        "signal": "type_map 为 Cd, Se, S, O, C, H",
        "meaning": "type_map 决定元素和类型编号的映射，顺序错误会让模型学错元素。",
        "checks": "检查所有 train/val/test 系统的 type.raw 与 input.json 是否一致。",
        "advice": "多元素体系改数据或改 type_map 后，必须重新核对映射再训练。",
    },
    {
        "id": "deepmd_force_weight",
        "category": "DeepMD",
        "signal": "start_pref_f=1000，limit_pref_f=1",
        "meaning": "训练初期强烈强调力误差，适合接触修复或高力构型学习。",
        "checks": "确认训练集中没有错误力标签、坏接触和单位符号问题。",
        "advice": "高 force 权重应配合 FMAX_LIMIT 与数据清洗使用。",
    },
    {
        "id": "deepmd_freeze_order",
        "category": "DeepMD",
        "signal": "训练完成后需要 graph.pb 或 graph-compress.pb",
        "meaning": "checkpoint 不能直接作为常规部署模型，需要先 freeze。",
        "checks": "freeze 后做 dp test；compress 后再次做 dp test。",
        "advice": "推荐流程是 freeze、test、compress、再 test。",
    },
    {
        "id": "deepmd_split_risk",
        "category": "DeepMD",
        "signal": "每个 system 前 90% 做 train，后 10% 做 val",
        "meaning": "轨迹前后段可能有时间相关和分布差异，验证误差可能被阶段性构型影响。",
        "checks": "检查 val 是否集中在升温、坏接触、末端漂移或高力阶段。",
        "advice": "保留独立测试集，并按温度、结构类型和来源分层看误差。",
    },
    {
        "id": "deepmd_energy_force_balance",
        "category": "DeepMD",
        "signal": "Energy RMSE/Natoms 很低但 Force RMSE 偏高",
        "meaning": "模型可能学到了整体能量趋势，但局部力场曲面仍不够准确。",
        "checks": "重点检查 force loss、力单位符号、高力帧和局部接触构型。",
        "advice": "对 MD 和结构优化来说，应优先降低力误差，而不是只看能量。",
    },
    {
        "id": "deepmd_compressed_test",
        "category": "DeepMD",
        "signal": "使用 graph-compress.pb 做 LAMMPS 或应变优化",
        "meaning": "压缩模型速度更快，但可能引入精度变化。",
        "checks": "对 graph.pb 和 graph-compress.pb 用同一测试集做 dp test。",
        "advice": "压缩后误差没有明显恶化，才适合进入生产计算。",
    },
    {
        "id": "deepmd_sel_auto",
        "category": "DeepMD",
        "signal": "descriptor 使用 se_e2_a，sel=auto，rcut=6.0",
        "meaning": "模型自动估计邻居数，并用 6 A 局域环境描述多元素体系。",
        "checks": "确认训练数据密度和盒子尺寸不会让邻居截断失效。",
        "advice": "sel=auto 方便起步，但最终仍要靠 lcurve、dp test 和 MD 稳定性验证。",
    },
    {
        "id": "deepmd_train_steps",
        "category": "DeepMD",
        "signal": "训练步数从 80w、120w 增到 160w",
        "meaning": "更多步数可能改善拟合，但也可能放大训练/验证差距。",
        "checks": "比较不同 checkpoint 的验证误差、测试误差和模型偏差。",
        "advice": "选模型看独立测试表现，不按步数越多越好排序。",
    },
    {
        "id": "deepmd_md_unstable",
        "category": "DeepMD",
        "signal": "dp test 看起来不错，但短 MD 中温度飞升",
        "meaning": "测试集没有覆盖会失稳的构型区域，模型仍可能存在外推问题。",
        "checks": "查看失稳前的最小距离、最大力、model deviation 和原子类型。",
        "advice": "抽取失稳前的候选结构做 FP 标注或降低探索强度。",
    },
    {
        "id": "deepmd_units_force",
        "category": "DeepMD",
        "signal": "force loss 长期不降且 MD 力方向异常",
        "meaning": "可能存在力符号或单位错误，尤其是 Gaussian 梯度转力时。",
        "checks": "核对 F=-dE/dx、Hartree/Bohr 到 eV/A 转换和训练数据单位。",
        "advice": "先修复标签单位，再重新生成数据和训练模型。",
    },
    {
        "id": "deepmd_prob_sys_size",
        "category": "DeepMD",
        "signal": "training_data 使用 batch_size=auto，auto_prob=prob_sys_size",
        "meaning": "采样概率按系统尺寸调整，适合多系统混合训练。",
        "checks": "确认小体系和关键 contact-fix 数据不会被大体系淹没。",
        "advice": "必要时对关键新数据加权或单独做 fine-tune。",
    },
    {
        "id": "deepmd_validation_systems",
        "category": "DeepMD",
        "signal": "validation_data 包含多个 300K 和 800K ADMP 系统",
        "meaning": "验证集覆盖了不同温度和结构来源，能更好检查泛化。",
        "checks": "按系统分别看误差，定位是哪类结构拖高 rmse_f_val。",
        "advice": "不要只看总体平均值，应找出高误差系统并补数据。",
    },
    {
        "id": "dpgen_threshold_rule",
        "category": "DP-GEN",
        "signal": "max_devi_f <= lo 为 accurate，lo 到 hi 为 candidate，超过 hi 为 failed",
        "meaning": "DP-GEN 用模型委员会分歧把结构分成可信、可标注和过高风险三类。",
        "checks": "统计 max_devi_f 分布，而不是只看单个帧。",
        "advice": "candidate 是主动学习最有价值的区间，failed 多时先诊断探索是否过激。",
    },
    {
        "id": "dpgen_hi_045",
        "category": "DP-GEN",
        "signal": "finetune 使用 f_trust_lo=0.12，f_trust_hi=0.45",
        "meaning": "这是相对保守的候选筛选区间，超过 0.45 的结构会进入 failed。",
        "checks": "看 failed 是否只是略高于 0.45，还是远高于阈值。",
        "advice": "略高可小幅调 hi；远高说明探索或初始数据更可能有问题。",
    },
    {
        "id": "dpgen_hi_10_contact",
        "category": "DP-GEN",
        "signal": "contact-fix-moredata 使用 f_trust_hi=1.0",
        "meaning": "更高 hi 允许更多接触构型进入 candidate，适合困难但可控的修复任务。",
        "checks": "检查 Gaussian 成功率和 FMAX_LIMIT 拦截比例。",
        "advice": "提高 hi 必须配合几何门控，防止离谱结构污染训练。",
    },
    {
        "id": "dpgen_candidate_zero_failed_full",
        "category": "DP-GEN",
        "signal": "candidate=0，failed=100%",
        "meaning": "没有中等不确定结构，探索结构几乎全部超出模型可信范围。",
        "checks": "查看初始结构、dt、温度、model_devi_skip 和 max_devi_f 分布。",
        "advice": "优先降低探索强度、修复坏接触或补充更近分布的初始数据。",
    },
    {
        "id": "dpgen_candidate_high_failed_high",
        "category": "DP-GEN",
        "signal": "candidate 接近 45%，failed 超过 50%",
        "meaning": "这轮既有有价值结构，也有不少过激结构。",
        "checks": "抽查 failed 帧是否集中在初始阶段或某个 system。",
        "advice": "保留 candidate 做 FP，同时降低对应 system 的探索风险。",
    },
    {
        "id": "dpgen_candidate_trend",
        "category": "DP-GEN",
        "signal": "早期 candidate=35/127/102，后期降到 7/14/12/18/3",
        "meaning": "主动学习可能逐步覆盖了探索空间，candidate 变少是好迹象。",
        "checks": "同时看 failed 是否也下降，以及 accurate 比例是否提高。",
        "advice": "candidate 少但 failed 高不能算真正收敛。",
    },
    {
        "id": "dpgen_ratio_failed",
        "category": "DP-GEN",
        "signal": "ratio_failed=0.95 或 0.98",
        "meaning": "这是允许失败比例的上限，不是解决失败的参数。",
        "checks": "确认失败来自 model deviation、Gaussian FP 还是调度状态。",
        "advice": "提高 ratio_failed 只能减少中止频率，不能替代结构和 FP 修复。",
    },
    {
        "id": "dpgen_dt_contact",
        "category": "DP-GEN",
        "signal": "普通 finetune dt=0.001 ps，contact-fix dt=0.00025 ps",
        "meaning": "接触修复任务对步长更敏感，小 dt 能降低崩坏风险。",
        "checks": "看 failed 帧是否来自近接触、轻原子运动或初始非平衡。",
        "advice": "Cd-H/H-H 接触任务优先用更保守 dt 和更短探索。",
    },
    {
        "id": "dpgen_skip",
        "category": "DP-GEN",
        "signal": "model_devi_skip=100 或 skip=20",
        "meaning": "skip 用来跳过探索初期的非平衡帧。",
        "checks": "确认 candidate 是否被 skip 过度丢掉，或者 failed 是否集中在初始阶段。",
        "advice": "初始高偏差多则增大 skip；候选太少则检查 skip 是否过大。",
    },
    {
        "id": "dpgen_fp_task_max",
        "category": "DP-GEN",
        "signal": "fp_task_max=10 或 24",
        "meaning": "它控制单轮最多送多少 candidate 去第一性原理标注。",
        "checks": "看 candidate 数、Gaussian 成功率和排队资源是否匹配。",
        "advice": "FP 成功率低时不要盲目加 fp_task_max。",
    },
    {
        "id": "dpgen_failed_tasks_all",
        "category": "DP-GEN",
        "signal": "failed tasks: 21 in 21 100%",
        "meaning": "FP 或调度任务全部失败，DP-GEN 主流程会中止。",
        "checks": "逐个查看 Gaussian log、wrapper 标记、Slurm 状态和 dpdata 解析。",
        "advice": "先恢复 FP 成功率，再考虑调主动学习阈值。",
    },
    {
        "id": "dpgen_no_valid_gaussian",
        "category": "DP-GEN",
        "signal": "no valid gaussian data for system 007",
        "meaning": "该 system 没有任何可被后处理接受的 Gaussian 标签。",
        "checks": "区分无 Normal termination、dpdata 解析失败、FMAX 门控和空 system。",
        "advice": "定位 iter/02.fp/task 输出，修复 Gaussian 或结构来源。",
    },
    {
        "id": "dpgen_skip_no_normal",
        "category": "DP-GEN",
        "signal": "skip gaussian output without normal termination",
        "meaning": "后处理主动跳过没有正常结束的 Gaussian 输出。",
        "checks": "打开对应 output 判断是 SCF、walltime、输入结构还是 route 问题。",
        "advice": "大量出现时应先提高 Gaussian 成功率。",
    },
    {
        "id": "dpgen_empty_system",
        "category": "DP-GEN",
        "signal": "empty LabeledSystem 或 _SKIPPED_EMPTY_SYSTEM",
        "meaning": "全部样本失败后，dpdata 没有有效帧可 dump。",
        "checks": "看是否所有 Gaussian 输出都被跳过或无法解析。",
        "advice": "补丁可以避免流程崩溃，但根因仍是 FP 无有效数据。",
    },
    {
        "id": "dpgen_slurm_timeout",
        "category": "DP-GEN",
        "signal": "Slurm check_status timeout",
        "meaning": "这更像调度状态查询或集群响应问题，不一定是模型错误。",
        "checks": "查 sacct/squeue、stdout/stderr、DPDispatcher 工作目录和网络状态。",
        "advice": "先确认作业真实状态，再判断是否需要重投或修 machine.json。",
    },
    {
        "id": "dpgen_contact_minimal",
        "category": "DP-GEN",
        "signal": "contact-fix-minimal iter0 candidate=0，failed=70",
        "meaning": "最小接触数据不足以覆盖该困难区域，结构大多超出可信范围。",
        "checks": "对比 moredata 版本 candidate 是否增加，Gaussian 成功率是否改善。",
        "advice": "补充安全接触数据或 direct DFT safe 样本后再探索。",
    },
    {
        "id": "dpgen_contact_moredata",
        "category": "DP-GEN",
        "signal": "moredata-fp24 iter0 candidate=21，failed=49",
        "meaning": "更多接触相关数据让部分结构进入 candidate，但困难区域仍多。",
        "checks": "看 failed 的几何类型和 FP 成功率。",
        "advice": "继续用小 dt、几何门控和有限 FP 任务数推进。",
    },
    {
        "id": "dpgen_model_ensemble",
        "category": "DP-GEN",
        "signal": "使用 4 个初始模型做 model deviation",
        "meaning": "多个独立模型的预测分歧用于估计不确定性。",
        "checks": "确认模型训练数据一致但随机种子或初始化不同。",
        "advice": "不要用完全相同的模型副本计算 model deviation。",
    },
    {
        "id": "dpgen_sys_specific",
        "category": "DP-GEN",
        "signal": "某个 system 长期 failed 很高",
        "meaning": "问题可能集中在某类结构来源，而不是全局参数都错。",
        "checks": "对该 system 抽帧看结构、温度、最小距离和初始构型。",
        "advice": "单独修复该 system 的输入或降低它的探索强度。",
    },
    {
        "id": "dpgen_machine_threads",
        "category": "DP-GEN",
        "signal": "TF_FORCE_GPU_ALLOW_GROWTH=true 且线程数设为 1",
        "meaning": "machine.json 在控制 TensorFlow/GPU 资源占用，减少抢占和线程过载。",
        "checks": "检查 GPU 队列、CPU 核数、group_size 和 task_max_retry 是否合理。",
        "advice": "性能或调度异常时，machine.json 与日志要一起看。",
    },
    {
        "id": "dpgen_lammps_devi",
        "category": "DP-GEN",
        "signal": "model_devi command 为 lmp -i input.lammps",
        "meaning": "模型偏差阶段通过 LAMMPS 采样探索结构。",
        "checks": "确认 graph.pb 路径、pair_style deepmd、温度和时间步设置正确。",
        "advice": "LAMMPS 阶段异常会影响 candidate 分布，应先排除输入脚本错误。",
    },
    {
        "id": "dpgen_accurate_many",
        "category": "DP-GEN",
        "signal": "大多数帧 accurate，candidate 很少，failed 也少",
        "meaning": "当前探索区域可能已被模型覆盖。",
        "checks": "确认探索空间不是过于保守，温度和构型来源是否足够代表目标任务。",
        "advice": "可以扩大探索空间或进入收敛判断，但仍要保留独立验证。",
    },
    {
        "id": "dpgen_all_failed_not_lora",
        "category": "DP-GEN",
        "signal": "DP-GEN 全部 failed 后询问是否该调 LoRA",
        "meaning": "这是物理工作流和 FP 成功率问题，不是语言模型微调能解决的问题。",
        "checks": "先看 model_devi、Gaussian、Slurm 和数据后处理日志。",
        "advice": "LoRA 只能帮助解释和建议，不能替代修复 DP-GEN 参数与输入结构。",
    },
    {
        "id": "gaussian_normal_termination",
        "category": "Gaussian",
        "signal": "Gaussian 输出没有 Normal termination",
        "meaning": "该任务没有正常完成，通常不能作为 FP 标签使用。",
        "checks": "查看 log 尾部，区分 SCF 不收敛、walltime、输入错误和崩溃。",
        "advice": "不要让这类输出进入 dpdata 和 DeepMD 训练集。",
    },
    {
        "id": "gaussian_scf_yqc",
        "category": "Gaussian",
        "signal": "route 使用 scf=(yqc,maxcyc=512)",
        "meaning": "这是为了提高复杂量子点和表面体系的 SCF 收敛稳定性。",
        "checks": "如果仍失败，检查坏接触、电荷自旋、基组和初始几何。",
        "advice": "SCF 设置只能提高鲁棒性，不能修复不合理结构。",
    },
    {
        "id": "gaussian_walltime",
        "category": "Gaussian",
        "signal": "G16_WALL=160m 并出现 Aborted-by-walltime",
        "meaning": "任务被内部墙时间截断，wrapper 防止它被误判为正常输出。",
        "checks": "确认任务规模、SCF 迭代耗时和 Slurm 墙时间是否匹配。",
        "advice": "必要时延长时间或降低单轮 FP 任务难度。",
    },
    {
        "id": "gaussian_fmax_gate",
        "category": "Gaussian",
        "signal": "FMAX_LIMIT=10.0 eV/A 并出现 Aborted-by-fmax-gate",
        "meaning": "Gaussian 可能完成了，但最大力过高，被视为异常标签。",
        "checks": "查看结构最小距离和接触类型，确认是否坏接触。",
        "advice": "高力门控能保护训练集，但阈值过严也会减少有效样本。",
    },
    {
        "id": "gaussian_min_dist",
        "category": "Gaussian",
        "signal": "MIN_DIST=0.95 A",
        "meaning": "FP 前过滤原子距离过近的明显坏结构。",
        "checks": "检查被拒结构是否来自配体锚定、桥连或探索崩坏。",
        "advice": "大量触发 MIN_DIST 时，应回到结构生成或 DP-GEN 探索阶段修复。",
    },
    {
        "id": "gaussian_fort7_sign",
        "category": "Gaussian",
        "signal": "wrapper 从 fort.7 读取梯度并取负号作为力",
        "meaning": "DeepMD 需要力 F=-dE/dx，符号错会导致模型学习反方向力。",
        "checks": "核对 fort.7 定义、转换脚本和训练数据 force.npy。",
        "advice": "一旦符号错，必须重新生成标签而不是继续训练。",
    },
    {
        "id": "gaussian_unit_factor",
        "category": "Gaussian",
        "signal": "Hartree/Bohr 到 eV/A 的换算系数为 27.2113862459/0.52917721092",
        "meaning": "Gaussian 原子单位需要转换成 DeepMD 常用的 eV/A。",
        "checks": "确认 energy、force 和 virial 的单位体系一致。",
        "advice": "单位错会让 lcurve 和 MD 稳定性同时异常，应优先排查。",
    },
    {
        "id": "gaussian_restart_chk",
        "category": "Gaussian",
        "signal": "opt 失败但保留 chk 文件",
        "meaning": "可以用旧 chk 信息重启优化，减少从头计算成本。",
        "checks": "确认失败不是输入结构错误或电荷自旋错误。",
        "advice": "复制 chk，加入 %oldchk，并用 opt=(restart,calcfc,...) 重投。",
    },
    {
        "id": "gaussian_genecp",
        "category": "Gaussian",
        "signal": "Cd/Se 使用 LANL2DZ ECP，C/O/H 使用 6-31G*",
        "meaning": "重元素用有效芯势降低成本，轻元素用常规基组描述配体。",
        "checks": "检查 GenECP 元素段、基组段和 ECP 段是否完整匹配。",
        "advice": "元素名或段落错会导致 Gaussian 失败或结果不可信。",
    },
    {
        "id": "gaussian_int_ultrafine",
        "category": "Gaussian",
        "signal": "route 包含 int=ultrafine nosymm",
        "meaning": "更细积分网格和关闭对称性可提升复杂低对称结构的稳定性。",
        "checks": "确认计算成本可接受，且输入几何没有明显坏接触。",
        "advice": "对配体量子点 FP 任务，这类稳健设置通常比追求最快更重要。",
    },
    {
        "id": "gaussian_charge_spin",
        "category": "Gaussian",
        "signal": "SCF 失败且结构没有明显坏接触",
        "meaning": "可能是电荷或自旋多重度设置不合理。",
        "checks": "检查体系总电荷、配体离子化状态和开壳层可能性。",
        "advice": "先修正电子状态，再考虑改 SCF 算法。",
    },
    {
        "id": "gaussian_scf_done",
        "category": "Gaussian",
        "signal": "log 中有 SCF Done 但没有 Normal termination",
        "meaning": "能量曾经收敛过，但整个任务未必正常完成。",
        "checks": "继续检查 opt/force 步骤、尾部错误和是否被 wrapper 改写。",
        "advice": "解析器不能只看到 SCF Done 就判定可用。",
    },
    {
        "id": "gaussian_force_convergence",
        "category": "Gaussian",
        "signal": "优化日志中最大力或 RMS 力未达到收敛阈值",
        "meaning": "几何优化尚未收敛，当前结构不一定适合作为 relaxed reference。",
        "checks": "查看最后几步力和位移是否下降，以及是否达到 Max/RMS criteria。",
        "advice": "用于 opt_ref 或训练前，应优先使用真正收敛结构。",
    },
    {
        "id": "gaussian_dpdata_parse",
        "category": "Gaussian",
        "signal": "dpdata.LabeledSystem(fmt='gaussian/log') 解析失败",
        "meaning": "Gaussian 输出格式或内容不满足 dpdata 读取要求。",
        "checks": "看是否缺少能量、力、坐标、Normal termination 或元素信息。",
        "advice": "对无法解析输出应跳过并记录，不要强行写入训练数据。",
    },
    {
        "id": "gaussian_exit_zero",
        "category": "Gaussian",
        "signal": "wrapper 在无 Normal termination 时 exit 0",
        "meaning": "这是让调度流程继续，而把有效性判断交给后处理。",
        "checks": "确认后处理确实会跳过无 Normal termination 的输出。",
        "advice": "exit 0 不代表样本有效，必须结合日志标记解释。",
    },
    {
        "id": "gaussian_fmax_threshold_tune",
        "category": "Gaussian",
        "signal": "大量样本被 FMAX_LIMIT 拦截",
        "meaning": "可能是结构生成过激，也可能是阈值对当前任务太严格。",
        "checks": "抽样看结构是否物理合理，比较最大力分布。",
        "advice": "合理结构略超阈值可谨慎调高；坏接触则应修结构。",
    },
    {
        "id": "datagen_collision",
        "category": "Data Generation",
        "signal": "COLLISION_THR=1.9",
        "meaning": "结构生成阶段用碰撞阈值过滤过近原子接触。",
        "checks": "检查 H-H、Cd-H、O-H 和配体尾部是否异常靠近。",
        "advice": "坏接触应在生成阶段尽早过滤，避免拖累 Gaussian 和 DP-GEN。",
    },
    {
        "id": "datagen_bridge_prob",
        "category": "Data Generation",
        "signal": "BRIDGE_PROB=0.3，BRIDGE_DIST_RANGE=(3.6,5.2)",
        "meaning": "配体桥连有概率和距离约束，设置不当会产生异常接触。",
        "checks": "查看桥连配体是否导致 Cd-O、H-H 或配体链互相穿插。",
        "advice": "桥连结构生成后应做最小距离和配位检查。",
    },
    {
        "id": "datagen_cd_o_cutoff",
        "category": "Data Generation",
        "signal": "CD_O_CUTOFF=2.8",
        "meaning": "该阈值用于识别与羧酸氧配位的表面 Cd。",
        "checks": "检查 Cd-O 配位数是否符合配体锚定预期。",
        "advice": "阈值过宽会误认配位，过窄会漏掉真实锚定。",
    },
    {
        "id": "datagen_cd_anion_cutoff",
        "category": "Data Generation",
        "signal": "CD_ANION_CUTOFF=3.2",
        "meaning": "该阈值用于识别 Cd-Se/Cd-S 无机骨架连接。",
        "checks": "看不同晶相、表面和缺陷处的配位是否被合理识别。",
        "advice": "核壳判定和表面筛选都依赖这个拓扑阈值。",
    },
    {
        "id": "datagen_anion_coord",
        "category": "Data Generation",
        "signal": "MIN_ANION_COORD=3，MAX_SURFACE_CD_BONDS=2",
        "meaning": "这些参数控制阴离子是否被判定为骨架内部或靠近表面。",
        "checks": "小团簇和大团簇应分别检查配位分布。",
        "advice": "筛选严格度要随体系尺寸和表面复杂度调整。",
    },
    {
        "id": "datagen_atom_filter",
        "category": "Data Generation",
        "signal": "MIN_ATOMS=20，MAX_ATOMS=150",
        "meaning": "原子数过滤用于排除碎片化或超出目标范围的结构。",
        "checks": "确认目标训练集是否真的覆盖这个尺寸范围。",
        "advice": "过滤后按化学式和路径特征命名，方便追踪来源。",
    },
    {
        "id": "datagen_robust_xyz",
        "category": "Data Generation",
        "signal": "robust_read_xyz 用来处理 Fortran 头部原子数错乱",
        "meaning": "某些 xyz 文件头部不可靠，需要从坐标行重新读取原子。",
        "checks": "确认读取后的原子数、元素和坐标没有丢失。",
        "advice": "修复读取不等于结构合理，还要继续做几何检查。",
    },
    {
        "id": "datagen_contact_dist",
        "category": "Data Generation",
        "signal": "Cd-H 1.45/1.60/1.75 A，H-H 1.20/1.30/1.40 A",
        "meaning": "这些是 contact-fix 构型的近接触距离，越短风险越高。",
        "checks": "检查 Gaussian 成功率、最大力和 FMAX 拦截比例。",
        "advice": "短距离样本只能通过严格筛选逐步加入训练。",
    },
    {
        "id": "datagen_local_cluster",
        "category": "Data Generation",
        "signal": "大轨迹中选 88 帧并截取 r7A local clusters",
        "meaning": "局部 cluster 用较低 DFT 成本覆盖接触附近关键环境。",
        "checks": "确认截断边界化学合理，关键表面和配体环境保留。",
        "advice": "局部标注适合修复接触，但要避免生成孤立不物理片段。",
    },
    {
        "id": "datagen_se_contact",
        "category": "Data Generation",
        "signal": "sys_configs 中出现 se_ligand_contact 和 se_se_collapse",
        "meaning": "这些结构来源可能刻意覆盖配体接触和 Se-Se 塌陷风险。",
        "checks": "分别统计这些结构的 candidate、failed 和 Gaussian 成功率。",
        "advice": "不要把所有 failed 混在一起，应按结构类型诊断。",
    },
    {
        "id": "datagen_passivated_success",
        "category": "Data Generation",
        "signal": "init_data_sys 包含 passivated_SUCCESS 训练集",
        "meaning": "初始数据包含已经成功钝化和优化的结构，可作为较可靠基础分布。",
        "checks": "确认这些数据的元素映射、单位和结构质量一致。",
        "advice": "用成功钝化数据打底，再逐步加入接触修复数据。",
    },
    {
        "id": "datagen_formula_naming",
        "category": "Data Generation",
        "signal": "rename.py 用 Cd/Se/S/C/O/H 计数组成文件名",
        "meaning": "按化学式和路径特征命名有助于追踪结构来源和成分。",
        "checks": "检查重名处理和路径特征 inv/isf/zb 是否正确。",
        "advice": "数据集扩增时保留可追踪命名，方便回查异常样本。",
    },
    {
        "id": "strain_qdff_goal",
        "category": "Strain",
        "signal": "QDFF 用于 CdSe/CdS 核壳量子点结构弛豫、MD 和应变分析",
        "meaning": "机器学习力场弥补 DFT 难以处理大尺寸和长时间模拟的限制。",
        "checks": "确认训练数据覆盖核心、壳层、界面和配体环境。",
        "advice": "应变结论依赖力场可靠性，应先通过测试和结构稳定性验证。",
    },
    {
        "id": "strain_green_lagrange",
        "category": "Strain",
        "signal": "使用 Green-Lagrange 应变张量",
        "meaning": "它能剔除局域刚体转动并保留有限形变非线性项。",
        "checks": "确认参考结构和当前结构原子匹配，邻居选择合理。",
        "advice": "界面畸变明显的纳米晶不宜只用线性小应变。",
    },
    {
        "id": "strain_2d_bond_angle",
        "category": "Strain",
        "signal": "键长畸变短程，键角协同重排更长程",
        "meaning": "核壳界面应变释放不只是键长伸缩，也依赖网络角度调整。",
        "checks": "同时分析键长、键角和 e_xx/e_yy/e_xy 分量。",
        "advice": "解释 2D 应变图时不要只看平均键长。",
    },
    {
        "id": "strain_3d_projection",
        "category": "Strain",
        "signal": "三维应变投影到径向、极角切向和方位角切向",
        "meaning": "这种分解能区分壳层厚度方向与表面切向松弛。",
        "checks": "确认几何中心、局域坐标和 facet/edge/corner 分类合理。",
        "advice": "三维核壳结构应按空间方向解释应变释放。",
    },
    {
        "id": "strain_opt_ref",
        "category": "Strain",
        "signal": "应变计算需要 opt_ref.xyz",
        "meaning": "opt_ref 是参考构型，决定变形梯度和应变张量基准。",
        "checks": "确认 opt_ref、initial、opt 的原子顺序完全一致。",
        "advice": "参考结构错位会让全部应变结果失真。",
    },
    {
        "id": "strain_layer_split",
        "category": "Strain",
        "signal": "layer_split 先对 S/Se 阴离子分层",
        "meaning": "分层用于把原子尺度应变整理成可比较的截面或层状结果。",
        "checks": "检查 z 层分布、IQR 异常点和层编号是否符合结构几何。",
        "advice": "分层错误会影响后续 strain_analysis 的统计解释。",
    },
    {
        "id": "strain_analysis_fit",
        "category": "Strain",
        "signal": "strain_analysis 用最小二乘拟合局部变形梯度 F",
        "meaning": "它通过参考邻居和当前邻居的相对位移估计局部形变。",
        "checks": "邻居数不足或参考邻居错误都会导致应变不稳定。",
        "advice": "低邻居数结果应标记或谨慎解释。",
    },
    {
        "id": "strain_polar_decomp",
        "category": "Strain",
        "signal": "对 F 做极分解得到右伸长张量 U",
        "meaning": "极分解把旋转和真实伸长分开，避免把刚体旋转当成应变。",
        "checks": "检查 F 拟合质量和邻居几何是否病态。",
        "advice": "极分解是 Green-Lagrange 应变稳健性的关键步骤。",
    },
    {
        "id": "strain_output_components",
        "category": "Strain",
        "signal": "输出 X Y Strain(%) Type Neighbors",
        "meaning": "输出同时包含位置、应变百分比、原子类型和邻居数。",
        "checks": "用 Neighbors 过滤低可信点，再画 e_xx/e_yy/e_xy 图。",
        "advice": "可视化前先处理邻居不足和边界点。",
    },
    {
        "id": "strain_size_ratio",
        "category": "Strain",
        "signal": "核心直径与壳层厚度比约 1:1.3 到 1:1.7",
        "meaning": "该区间可能让核壳两侧力学约束更均衡。",
        "checks": "结合 CdS/CdSe 弹性差异和具体几何位点分析。",
        "advice": "尺寸比结论应和局域应变极值、facet/edge/corner 结果一起看。",
    },
    {
        "id": "strain_ligand_future",
        "category": "Strain",
        "signal": "未来可对远离结合位点的长链烷基做粗粒化",
        "meaning": "表面配体近端需要全原子准确性，远端可简化以降低成本。",
        "checks": "确认粗粒化不会破坏表面应变和配体锚定化学。",
        "advice": "配体建模应区分结合基团和远端链段。",
    },
    {
        "id": "strain_ff_max_force",
        "category": "Strain",
        "signal": "批量优化脚本计算 max_force 后进入应变流程",
        "meaning": "最大力用于判断优化结构是否足够松弛。",
        "checks": "确认 fmax 阈值和优化步数足以支撑应变分析。",
        "advice": "未充分松弛结构不适合作为最终应变结论。",
    },
    {
        "id": "rag_tool_lora_split",
        "category": "RAG/LoRA",
        "signal": "科研助手由 RAG、专用解析工具和 LoRA 共同组成",
        "meaning": "三者职责不同：检索知识、准确读文件、稳定输出诊断风格。",
        "checks": "看问题是需要查资料、解析文件，还是改善回答格式。",
        "advice": "不要用 LoRA 替代确定性的 log/lcurve/model_devi parser。",
    },
    {
        "id": "rag_category_filter",
        "category": "RAG/LoRA",
        "signal": "只按 DP-GEN 类别检索 failed tasks 问题",
        "meaning": "单类检索可能漏掉 Gaussian wrapper、Slurm 和 DeepMD 数据质量证据。",
        "checks": "用宽检索取候选，再按类别或重排模型筛选。",
        "advice": "跨工作流问题应允许多类别证据共同进入上下文。",
    },
    {
        "id": "rag_log_to_sft",
        "category": "RAG/LoRA",
        "signal": "把 dpgen_run.log 转成 SFT 样本",
        "meaning": "高质量样本应抽取现象和诊断逻辑，而不是复制长日志。",
        "checks": "样本是否包含用户问题、关键日志片段、原因和下一步建议。",
        "advice": "按现象-原因-排查-建议写输出，模型更容易学会诊断。",
    },
    {
        "id": "rag_lcurve_to_sft",
        "category": "RAG/LoRA",
        "signal": "把 lcurve.out 最后一行转成问答",
        "meaning": "训练样本要教模型解释数值，而不是背诵列名。",
        "checks": "是否说明训练/验证差距、学习率状态和 dp test 需求。",
        "advice": "每条 lcurve 样本都应给出下一步实验建议。",
    },
    {
        "id": "rag_eval_design",
        "category": "RAG/LoRA",
        "signal": "eval set 覆盖 DeepMD、DP-GEN、Gaussian、应变和工具调用",
        "meaning": "评估题要覆盖真实科研助手能力，而不是只测知识问答。",
        "checks": "每类都有解析、判断、失败诊断和建议题。",
        "advice": "训练集扩张后同步扩张 eval，防止只看训练数量。",
    },
    {
        "id": "rag_auto_file_detect",
        "category": "RAG/LoRA",
        "signal": "新手上传文件但不知道是 Gaussian、lcurve 还是 dpgen log",
        "meaning": "自动识别文件类型是降低使用门槛的关键功能。",
        "checks": "用文件名、关键字和表头共同判断，避免只靠扩展名。",
        "advice": "识别后调用对应 parser，再给出诊断建议。",
    },
    {
        "id": "rag_parser_chart",
        "category": "RAG/LoRA",
        "signal": "工具解析后自动生成图表",
        "meaning": "图表帮助新手看到 loss 趋势、模型偏差分布或 SCF 能量变化。",
        "checks": "确认图表轴含义、单位和异常点标注正确。",
        "advice": "图表之后还要用文字总结风险和下一步。",
    },
    {
        "id": "rag_lora_scope",
        "category": "RAG/LoRA",
        "signal": "想用 LoRA 让助手更懂 DP-GEN",
        "meaning": "LoRA 适合学习本项目的问答风格和诊断顺序，不适合存放全部长文档。",
        "checks": "知识是否稳定、是否需要精确引用、是否适合由 RAG 提供。",
        "advice": "项目路径、最新日志和大段文档应放 RAG，稳定诊断流程放 LoRA。",
    },
    {
        "id": "rag_data_quality",
        "category": "RAG/LoRA",
        "signal": "SFT 数量达到 300 但很多答案泛泛而谈",
        "meaning": "数量达标不等于质量达标，低质量样本会稀释诊断能力。",
        "checks": "抽查每条是否有具体信号、判断依据和可执行建议。",
        "advice": "优先保留高密度诊断样本，宁可少一点也不要全是空话。",
    },
    {
        "id": "rag_tool_failure",
        "category": "RAG/LoRA",
        "signal": "解析器解析失败但模型仍强行回答",
        "meaning": "工具失败时应明确说明失败原因和需要的文件格式，而不是编造结果。",
        "checks": "看 parser 是否返回错误类型、缺失字段或文件识别置信度。",
        "advice": "把工具错误也写进 SFT，可训练模型诚实处理解析失败。",
    },
]


STYLES = [
    ("explain", "请解释这个{category}现象：{signal}", "重点判断这个现象的含义。"),
    ("novice", "我是新手，看到“{signal}”应该怎么判断？", "按新手排查顺序说明。"),
    ("diagnose", "把这段{category}信号转成诊断建议：{signal}", "把信号转成可执行建议。"),
    ("risk", "{signal} 是否严重？下一步该做什么？", "先判断风险，再给下一步。"),
]


def load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def dump_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def build_output(case: dict, style_hint: str) -> str:
    return (
        f"{style_hint} 判断：{case['meaning']} "
        f"排查：{case['checks']} "
        f"建议：{case['advice']}"
    )


def expand_sft(target: int = 440) -> int:
    rows = load_jsonl(SFT_PATH)
    seen = {row["instruction"] for row in rows}
    for case in CASES:
        for style_id, template, hint in STYLES:
            if len(rows) >= target:
                dump_jsonl(SFT_PATH, rows)
                return len(rows)
            instruction = template.format(category=case["category"], signal=case["signal"])
            if instruction in seen:
                continue
            rows.append(
                {
                    "instruction": instruction,
                    "input": case["signal"],
                    "output": build_output(case, hint),
                }
            )
            seen.add(instruction)
    dump_jsonl(SFT_PATH, rows)
    return len(rows)


def expand_eval(target: int = 150) -> int:
    rows = load_jsonl(EVAL_PATH)
    seen_ids = {row["id"] for row in rows}
    for case in CASES:
        if len(rows) >= target:
            dump_jsonl(EVAL_PATH, rows)
            return len(rows)
        row_id = f"eval_expand_{case['id']}"
        if row_id in seen_ids:
            continue
        rows.append(
            {
                "id": row_id,
                "category": case["category"],
                "question": f"看到“{case['signal']}”时，应该如何判断原因并给出下一步建议？",
            }
        )
        seen_ids.add(row_id)
    for case in CASES:
        if len(rows) >= target:
            break
        row_id = f"eval_expand_risk_{case['id']}"
        if row_id in seen_ids:
            continue
        rows.append(
            {
                "id": row_id,
                "category": case["category"],
                "question": f"{case['signal']} 是否代表严重问题？请说明排查顺序。",
            }
        )
        seen_ids.add(row_id)
    dump_jsonl(EVAL_PATH, rows)
    return len(rows)


def main() -> None:
    sft_count = expand_sft()
    eval_count = expand_eval()
    print(f"sft_count={sft_count}")
    print(f"eval_count={eval_count}")


if __name__ == "__main__":
    main()
