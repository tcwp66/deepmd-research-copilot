# SFT Data Sources

This seed set combines server-mined workflow evidence with official DeePMD-kit documentation.

## Server Evidence

Remote root:

```text
/public/home/tht/work/graduation
```

High-value logs and scripts inspected with `rg`:

- `forcefield/5.6/{70w,80w,120w,160w}/lcurve.out`
- `forcefield/rcut/{4.0,6.0,8.0}/lcurve.out`
- `dp-gen-finetune/dpgen_run.log`
- `ht-gen/dpgen_run.log`
- `ht-gen-contact-fix-moredata-fp24-20260601/dpgen_run.log`
- `dp-gen-finetune/g16_wrap.sh`
- `ht-gen-contact-fix-moredata-fp24-20260601/g16_wrap.sh`
- `dp-gen-finetune/dpgen_patch.py`

Useful mined signals:

- DeepMD 5.6 final `rmse_f_val/rmse_f_trn` ranged around `6.00e-02/3.59e-02` to `6.79e-02/3.27e-02`.
- rcut scan showed `rcut=4.0` force validation RMSE around `1.50e-01`, while `rcut=6.0` and `8.0` were around `8.72e-02` and `8.80e-02`.
- DP-GEN logs showed common candidate/failed patterns such as candidate `0 in 11` with failed `11 in 11`, and candidate `7 in 11 63.64%`.
- FP failure logs included `skip gaussian output without normal termination`, `no valid gaussian data`, `failed tasks`, and `find too many unsuccessfully terminated jobs`.
- Gaussian wrapper rules included `MIN_DIST=0.95`, `FMAX_LIMIT=10.0`, `G16_WALL=160m`, and replacement of `Normal termination` with gate-specific abort markers.

## Official Documentation

- DeePMD-kit quick start explains that `lcurve.out` contains step, validation/training loss, energy RMSE, force RMSE, and learning rate.
- DeePMD-kit usage docs explain `dp freeze -o graph.pb` and `dp test -m graph.pb -s /path/to/system -n 30`.
- DeePMD-kit model-deviation docs explain model deviation as an ensemble disagreement signal and give the `dp model-devi` command.
- DeePMD-kit FAQ lists practical troubleshooting topics such as net size, parallelism, rcut vs half box size, sel, early MD temperature instability, LAMMPS integration, model compatibility, and low precision.

## Second Expansion

Additional samples were generated from a focused `rg` pass over local chunks, FAQ augmentation scripts, and server-mined workflow notes. The expansion emphasizes diagnostic reasoning rather than raw log memorization.

Newly emphasized categories:

- DeepMD checkpoint selection from 5.6 `70w/80w/120w/160w` runs, including independent `dp test` Force RMSE comparisons.
- DeepMD training interpretation: low final learning rate, train/validation gap, `type_map`, `se_e2_a`, `rcut`, `axis_neuron`, `neuron`, force-loss weighting, freeze/compress/test order.
- DP-GEN active-learning diagnosis: `f_trust_lo/hi`, `model_devi_skip`, `dt`, `ratio_failed`, `fp_task_max`, Slurm status timeout, candidate trend across iterations, contact-fix minimal vs moredata behavior.
- Gaussian FP reliability: SCF `yqc`, GenECP setup, force sign and unit conversion from `fort.7`, opt restart, `MIN_DIST`, `FMAX_LIMIT`, `G16_WALL`, and wrapper abort markers.
- Contact-fix and structure generation: Cd-H/H-H near-contact datasets, local cluster FP strategy, bad-contact screening, Cd-O/Cd-anion cutoffs, and atom-count filters.
- Strain workflow: QDFF motivation, Green-Lagrange strain, 3D radial/tangential decomposition, `opt_ref.xyz`, `layer_split`, and `strain_analysis`.
- RAG/LoRA workflow: category-filter risks, converting logs into diagnostic SFT samples, and separating tool parsing, retrieval, and LoRA behavior shaping.

Official DeePMD-kit references checked during this expansion:

- Quick start `lcurve.out` columns: https://docs.deepmodeling.com/projects/deepmd/en/stable/getting-started/quick_start.html
- Freeze a model: https://docs.deepmodeling.com/projects/deepmd/en/master/freeze/freeze.html
- Test a model: https://docs.deepmodeling.com/projects/deepmd/en/master/test/test.html
- Calculate model deviation: https://docs.deepmodeling.com/projects/deepmd/en/latest/test/model-deviation.html

## Third Expansion to 300+ Samples

The dataset was expanded with `scripts/expand_sft_data.py` to reach a LoRA-ready seed scale:

- SFT result: 435 JSONL rows.
- Eval result: 150 JSONL rows.
- Generation method: deterministic case expansion, not random text generation.
- Each case stores a concrete signal, interpretation, checks, and advice.
- Each case is rendered into several realistic user question styles: explanation, novice guidance, diagnostic conversion, and risk/next-step assessment.

Case sources were selected from `rg` searches over:

- `data/chunks.jsonl`
- `scripts/augment_faq_chunks.py`
- `scripts/augment_remote_rg_chunks.py`
- `README.md`
- `sft_data/atomsim_sft_seed.jsonl`

The third expansion adds stronger coverage for:

- DeepMD: checkpoint ranking, lcurve train/validation gap, low learning rate, rcut/neuron/axis scans, type mapping, force weighting, compressed model testing, train/validation split risk, MD instability, and unit/sign errors.
- DP-GEN: threshold classification, hi/lo tuning, candidate-zero/failed-full cases, candidate trends, ratio_failed, dt/skip, fp_task_max, Slurm timeout, empty systems, no valid Gaussian data, contact-fix minimal vs moredata, ensemble requirements, and LAMMPS model-deviation setup.
- Gaussian: Normal termination, SCF yqc, walltime aborts, FMAX gate, MIN_DIST gate, fort.7 sign, unit conversion, restart with chk, GenECP, int=ultrafine/nosymm, charge/spin checks, SCF Done vs full termination, force convergence, dpdata parse failures, and wrapper exit behavior.
- Data generation: collision threshold, bridge settings, Cd-O/Cd-anion cutoffs, anion coordination filters, atom-count filters, robust xyz reading, contact-fix distances, local clusters, structure-type diagnosis, passivated-success data, and formula-based naming.
- Strain workflow: QDFF motivation, Green-Lagrange tensor, 2D bond-angle strain release, 3D strain projection, opt_ref, layer_split, least-squares deformation gradient, polar decomposition, output neighbor filtering, size ratio interpretation, ligand modeling, and max-force checks.
- RAG/LoRA/tool workflow: separating retrieval, parser tools and LoRA; category-filter risk; converting logs into SFT; lcurve SFT construction; eval design; automatic file detection; chart-assisted diagnosis; LoRA scope; data quality; and parser failure honesty.
