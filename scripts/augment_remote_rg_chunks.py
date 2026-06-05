import json
from pathlib import Path


DATA_PATH = Path("data/chunks.jsonl")


REMOTE_RG_CHUNKS = [
    {
        "id": "remote_rg_contact_fix_small_001",
        "category": "DataGeneration",
        "topic": "small contact-fix priority v4 数据集",
        "source_type": "remote_rg",
        "source_path": "/public/home/tht/work/graduation/ht-gen/contact_fix_small_inorganic_base/README.md",
        "tags": ["contact-fix", "Cd-H", "H-H", "priority", "small structures", "DFT"],
        "text": "服务器 contact_fix_small_inorganic_base README 说明，该目录生成 DFT 可标注的小体系 contact-fix 构型，不基于 3956 原子大 MD 体系，而基于 ht-gen/selected_sources 的小基底。推荐优先使用 priority/priority_small_contact_fix_v4.xyz。目标覆盖 Cd-H 1.45/1.60/1.75 A 和 H-H 1.20/1.30/1.40 A；更新批次包括 hh_rotated_ch_variants 和 hh_probe_added_formate_variants。成功 FP 标签建议加入 80w + htgen-fmax10 trainset，并对 contact-fix 微调给予 4-8 倍权重。",
    },
    {
        "id": "remote_rg_contact_fix_large_001",
        "category": "DataGeneration",
        "topic": "大体系轨迹 contact-fix 帧选择",
        "source_type": "remote_rg",
        "source_path": "/public/home/tht/work/graduation/ht-gen/contact_fix_cdH_HH_from_80w_htgen_finetune20w/README.md",
        "tags": ["contact-fix", "large model", "Cd-H", "H-H", "NVE", "selected frames"],
        "text": "服务器 contact_fix_cdH_HH_from_80w_htgen_finetune20w README 指向 80w-htgen-finetune-20w-fmax10 的 faults_zb_3Lcds@3Lcdse 大体系 NVE 轨迹。该批数据筛出 Cd-H 约 1.408 A 以及 H-H 约 1.17-1.30 A 的短接触帧；selected_contact_fix_frames.xyz 含 88 帧，full_frames/frame_XXX.xyz 保存单帧，lists/selected_frames_manifest.csv 记录帧信息，local_clusters_r7A/ 保存 7 A 局部簇用于降低 FP 成本。priority_28_contact_fix_frames.xyz 是优先 FP 的 27 帧批次。",
    },
    {
        "id": "remote_rg_contact_fix_direct_dft_001",
        "category": "Gaussian",
        "topic": "contact-fix safe6 直接 DFT 标注",
        "source_type": "remote_rg",
        "source_path": "/public/home/tht/work/graduation/ht-gen-contact-fix-direct-dft-safe6/README.md",
        "tags": ["Gaussian", "direct DFT", "contact-fix", "safe6", "fmax", "DP-GEN"],
        "text": "ht-gen-contact-fix-direct-dft-safe6 README 说明该目录直接提交 6 个 predicted-safe 小结构的 Gaussian force 计算。选择直接 DFT 而不是 DP-GEN exploration 的原因是：DP-GEN model deviation 在 f_hi=0.70 下把 Cd-H contact 结构标为 failed；fmax 预测筛选出 6 个原始组成且 fmax < 7 eV/A 的结构；直接 FP 可避免产生大量高力 exploration 帧。提交命令为 bash submit_all.sh，监控命令为 bash monitor.sh。",
    },
    {
        "id": "remote_rg_contact_fix_minimal_dpgen_001",
        "category": "DP-GEN",
        "topic": "minimal contact-fix DP-GEN 设置",
        "source_type": "remote_rg",
        "source_path": "/public/home/tht/work/graduation/ht-gen-contact-fix-moredata-fp24-20260601/README.md",
        "tags": ["DP-GEN", "contact-fix", "minimal", "model_devi", "f_trust", "NVE"],
        "text": "Minimal Contact-Fix DP-GEN Task 是从 ht-gen 隔离出来的小任务，用于给 10 个 mild Cd-H/H-H contact-fix 结构做 DFT 标注。设置为 3 个短 NVE model_devi jobs，温度 300/350/400 K，dt=0.25 fs，nsteps=50，skip=20，trj_freq=5，预计有效 screening frames 为 180，fp_task_max=10，f_trust 范围 0.10-0.70 eV/A。该设置适合先小规模测试 contact-fix 可标注性。",
    },
    {
        "id": "remote_rg_deepmd_rcut_scan_001",
        "category": "DeepMD",
        "topic": "rcut 超参数扫描结果",
        "source_type": "remote_rg",
        "source_path": "/public/home/tht/work/graduation/forcefield/rcut/{4.0,5.0,6.0,7.0,8.0}/lcurve.out",
        "tags": ["DeepMD", "rcut", "hyperparameter", "lcurve", "force RMSE"],
        "text": "服务器 rcut 扫描在 100000 step 的 lcurve 最后一行显示，force val/train RMSE 随 rcut 增大明显改善：rcut=4.0 为 1.50e-01/1.15e-01 eV/A，5.0 为 1.04e-01/8.27e-02，6.0 为 8.72e-02/6.97e-02，7.0 为 8.83e-02/6.73e-02，8.0 为 8.80e-02/6.67e-02。结论是 4-5 A 明显不足，6 A 后验证力误差改善有限，7-8 A 没有显著优于 6 A。",
    },
    {
        "id": "remote_rg_deepmd_neuron_scan_001",
        "category": "DeepMD",
        "topic": "fitting/descriptor neuron 扫描结果",
        "source_type": "remote_rg",
        "source_path": "/public/home/tht/work/graduation/forcefield/neuron/{10_20_40,25_50_100,50_100_200}/lcurve.out",
        "tags": ["DeepMD", "neuron", "hyperparameter", "lcurve", "force RMSE"],
        "text": "服务器 neuron 扫描在 100000 step 的 lcurve 结果显示，10_20_40 的 force val/train RMSE 为 1.05e-01/9.56e-02 eV/A，25_50_100 为 8.72e-02/6.97e-02，50_100_200 为 7.92e-02/5.43e-02。更大的网络在该短程测试上降低了训练和验证力误差，但也需要结合训练耗时、过拟合和独立 dp test 判断是否值得采用。",
    },
    {
        "id": "remote_rg_deepmd_axis_neuron_scan_001",
        "category": "DeepMD",
        "topic": "axis_neuron 扫描结果",
        "source_type": "remote_rg",
        "source_path": "/public/home/tht/work/graduation/forcefield/axis_neuron/{4,8,16,32}/lcurve.out",
        "tags": ["DeepMD", "axis_neuron", "hyperparameter", "lcurve", "force RMSE"],
        "text": "服务器 axis_neuron 扫描在 100000 step 的 lcurve 结果显示，axis_neuron=4 的 force val/train RMSE 为 1.01e-01/8.67e-02 eV/A，8 为 9.56e-02/7.81e-02，16 为 8.72e-02/6.97e-02，32 为 8.28e-02/5.82e-02。增大 axis_neuron 可降低误差，但验证改善幅度小于训练改善幅度，选择时应警惕过拟合并结合独立测试集。",
    },
    {
        "id": "remote_rg_deepmd_test_70_160w_001",
        "category": "DeepMD",
        "topic": "5.6 系列 70w-160w dp test 对比",
        "source_type": "remote_rg",
        "source_path": "/public/home/tht/work/graduation/forcefield/5.6/{70w,80w,120w,160w}/test_nohup.out",
        "tags": ["DeepMD", "dp test", "checkpoint", "Force RMSE", "Energy RMSE"],
        "text": "5.6 系列在同一 50 帧测试集上的 dp test 结果为：70w Energy RMSE/Natoms=1.494653e-03 eV，Force RMSE=4.077479e-02 eV/A；80w 为 1.329189e-03 和 3.872203e-02；120w 为 1.341395e-03 和 3.364924e-02；160w 为 1.305941e-03 和 3.041688e-02。该测试说明 160w 在这组测试上力误差最低，70w 明显偏弱。",
    },
    {
        "id": "remote_rg_dpgen_htgen_late_iter_001",
        "category": "DP-GEN",
        "topic": "ht-gen 后期迭代 candidate 与 FP 失败",
        "source_type": "remote_rg",
        "source_path": "/public/home/tht/work/graduation/ht-gen/dpgen_run.log",
        "tags": ["DP-GEN", "ht-gen", "candidate", "failed tasks", "Gaussian", "late iteration"],
        "text": "ht-gen/dpgen_run.log 的后期迭代显示，iter.000017-000019 中部分 system candidate 比例较高，例如 system 017 可达 63.64%，system 013 可达 72.73%，但 FP 阶段出现大量 skip gaussian output without normal termination 和 no valid gaussian data。日志中 failed tasks 比例约 59.26%、62.50% 到 72.41%。这说明 ht-gen 后期探索能找到不确定结构，但 Gaussian FP 成功率成为瓶颈，需要结合几何门控、SCF 设置和 contact-fix 数据清洗。",
    },
    {
        "id": "remote_rg_dpgen_no_valid_gaussian_001",
        "category": "DP-GEN",
        "topic": "no valid gaussian data 的含义",
        "source_type": "remote_rg",
        "source_path": "/public/home/tht/work/graduation/ht-gen/dpgen_run.log",
        "tags": ["DP-GEN", "Gaussian", "no valid gaussian data", "Normal termination", "post_fp"],
        "text": "DP-GEN 日志中的 no valid gaussian data for system 表示该 system 的 FP 输出没有可被后处理接受的 Gaussian 数据。ht-gen 后期日志中多次出现 skip gaussian output without normal termination，随后 no valid gaussian data for system 007/011/013/015 等。这类信息应和 g16_wrap 的 Normal termination 检查、walltime、fmax gate 和 SCF 不收敛一起排查；它不是 embedding 或 RAG 问答问题，而是 FP 数据生产失败。",
    },
    {
        "id": "remote_rg_strain_pipeline_001",
        "category": "Strain",
        "topic": "11.5L CdSe@13L CdS strain pipeline",
        "source_type": "remote_rg",
        "source_path": "/public/home/tht/work/graduation/strain_pipeline(1)/README.md",
        "tags": ["Strain", "Green-Lagrange", "layer split", "polar decomposition", "opt_ref"],
        "text": "strain_pipeline(1) README 描述了 11.5L CdSe @ 13L CdS 的应变分析流程：输入 initial.xyz、relaxed opt.xyz 和 rigid-reference opt_ref.xyz，输出每层 2D Green-Lagrange strain maps，包括 εxx、εyy、εxy。Step 1 用 src/layer_split.py 只保留 S/Se 阴离子并沿 Z 切层，使用 IQR 自动检测层阈值，并把 initial 的索引映射到 opt/opt_ref；Step 2 用 strain_analysis.py 做面内邻居搜索、最小二乘位移梯度、F=I+∇u、polar(F)=R·U，再计算 E=0.5(UᵀU-I)。",
    },
    {
        "id": "remote_rg_strain_reference_001",
        "category": "Strain",
        "topic": "opt_ref 工作区目的",
        "source_type": "remote_rg",
        "source_path": "/public/home/tht/work/graduation/strain_opt_ref_work/README.md",
        "tags": ["Strain", "opt_ref", "reference", "large model", "fmax"],
        "text": "strain_opt_ref_work README 说明该工作区用于构建物理合理的 opt_ref.xyz，并在隔离 workspace 中重跑 strain analysis。输入包括 large-model source XYZ 和 force-field 优化得到的 optimized_xyz。计划流程是：生成保持原子顺序的 opt_ref.xyz；准备 strain-pipeline 兼容的 data/<system> 文件夹；复用或重新生成 fmax <= 0.05 的 opt.xyz；用新的 opt_ref 零点运行 layer slicing 和 strain analysis。该目录刻意与原 strain_pipeline(1)/work_ff_strain 分离。",
    },
    {
        "id": "remote_rg_rag_server_mining_001",
        "category": "RAG",
        "topic": "用 ripgrep 从服务器挖掘 RAG 材料",
        "source_type": "remote_rg",
        "source_path": "/public/home/tht/work/graduation",
        "tags": ["RAG", "ripgrep", "server mining", "rg", "knowledge base"],
        "text": "本轮服务器挖掘使用 ripgrep 定位 README、param.json、input.json、lcurve.out、test_nohup.out、dpgen_run.log、g16_wrap.sh 等高价值文件，而不是整目录读取。有效模式包括搜索 model_devi_f_trust、candidate、failed tasks、Normal termination、FMAX_LIMIT、start_pref_f、rcut、Force RMSE、Green-Lagrange 等关键词。适合 RAG 的新增数据应优先整理为实验结论、失败诊断、参数设置和工作流说明四类 chunk。",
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
    new_rows = [row for row in REMOTE_RG_CHUNKS if row["id"] not in existing_ids]

    if not new_rows:
        print("No new remote rg chunks to append.")
        return

    with DATA_PATH.open("a", encoding="utf-8", newline="\n") as f:
        for row in new_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Appended {len(new_rows)} remote rg chunks to {DATA_PATH}.")
    print(f"Total chunks: {len(rows) + len(new_rows)}")


if __name__ == "__main__":
    main()
