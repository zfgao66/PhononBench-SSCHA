# PhononBench-SSCHA 使用说明

本数据集配套论文 *Recovering Candidate Superconducting Hydrides Missed by Harmonic Screening*。作者依次为 Ze-Feng Gao、Lei Wang 和 Zhong-Yi Lu。论文引用的是 [v1.0.0 公开版本](https://github.com/zfgao66/PhononBench-SSCHA/releases/tag/v1.0.0)。

## 安装与预测

在仓库根目录运行下面的命令。6 个示例均使用 300 GPa 下预先计算的力响应，CPU 即可运行。

```bash
conda env create -f environment.yml
conda activate phononbench-sscha
python -m phononbench_sscha.inference --case CaNap300_5M
python -m phononbench_sscha.inference --case all
```

[模型说明](model.md)列出了每个算例的最低频率。CaNa₂H₂₄ 的谐波最低值为 −17.9035 THz，修正值为 +0.3907 THz，程序会建议进一步做显式 SSCHA。新结构需要先计算谐波力常数和量子位移的力响应。

## 复现论文

```bash
python scripts/reproduce_figures.py
python scripts/reproduce_screening.py
python -m unittest discover -s tests -v
```

上述命令可直接重画[正文三幅图](../figures)，重建候选清单，并运行测试。下载核心包后，还可以运行 `python -m phononbench_sscha.fit` 重拟合冻结系数，或用 `python -m phononbench_sscha.verify_paths` 检查全部 230 条色散预测。

在 300 GPa 的 207 个独立 Γ 点任务中，191 个有收敛参考。通过 SSCHA 判据的 133 个结构里，有 47 个被谐波筛掉，涉及 41 种金属对。这一比例只对应这个结构族的 Γ 点。色散组的 99 个收敛任务来自 168 个谐波未通过的结构，其中 92 个也在 Γ 点组中。两组不可相加。

[原虚频波矢对照](../screening/candidate_frequencies.csv)给出 82 条候选记录。带有 `sscha0`、`sscha1` 和 `sschaC` 前缀的列分别对应 1024 构型固定质心、2048 构型固定质心和 2048 构型弛豫质心。空值表示缺少该结果。KYH₁₉ 表中 K 点取自插值，另有三倍胞[直接计算](../data/figures/KYH19_K.csv)。在[Γ 点子空间表](../benchmark/gamma_sectors.csv)中，`mixing` 表示两个对角分块分别通过，但完整矩阵仍有虚频。当前版本的下载命令支持断点续传，重复运行同一命令即可。

## 先按研究问题选文件

- **查候选材料和预测温度**　从[生成结构表](../screening/generated.csv)、[原型替换表](../screening/substitutions.csv)和 [PBE 波矢表](../screening/pbe_wavevectors.csv)开始。下载[材料清单与 CIF](https://github.com/zfgao66/PhononBench-SSCHA/releases/download/v1.0.0/Material-catalog.zip)后，通过表内的 `cif_in_catalog` 定位结构，用 `cif_sha256` 核对几何构型。
- **查看声子数据集**　[基准索引](../benchmark/index.csv)包含 549 条任务，对应 326 个结构编号，其中 394 条有收敛参考结果。可从[输入表](../benchmark/inputs.csv)读取不带目标标签的记录。完整矩阵、力探针和目标数据在[核心包](https://github.com/zfgao66/PhononBench-SSCHA/releases/download/v1.0.0/PhononBench-SSCHA.zip)中。
- **复算模型**　解压[模型示例](https://github.com/zfgao66/PhononBench-SSCHA/releases/download/v1.0.0/PhononBench-SSCHA-model.zip)，按包内说明安装依赖，在解压目录运行 `python src/predict.py --case CaNap300_5M`。示例使用已保存的力，可以在 CPU 上运行。
- **复核筛选流程**　[筛选总表](../screening/all_structures.csv)共 2,276 条。按结构编号、压力和几何哈希连接结果。换压和重新弛豫可能改变同一化学式的判断。

## 怎样理解结果

82 条生成结构记录涉及 63 个化学式。模型保留的条件是谐波最低频率小于 −0.10 THz，修正后不低于 −0.10 THz。81 条记录的最低值严格转正，另有一条在容差内仍略小于零。原型替换的 24 条记录另表列出。

WC 和 JLU 是两套高压读出模型在指定结构上预测的温度，单位为 K。PBE 表的局部正曲率只涉及表内给出的波矢、超胞和电子网格。全布里渊区动力学稳定性、热力学稳定性和超导转变都需要各自的物理证据。

## 两种立方候选的第一性原理复核

[复核总表](../epc/results/summary.csv)按新弛豫的 PBE 几何列出 LiH₆（160 GPa）和 SrH₁₀（300 GPa）的温度模型输出、量子压力和独立收敛检查。[分波矢结果](../epc/results/sampled_sectors.csv)给出普通与交叉两种估计的点区间。原有的单点 PBE 数据使用早期几何与采样参数，按结构编号和 CIF 哈希分开查阅。

在各自最密的网格上，当展宽为 0.020 Ry 时，谐波虚频子空间占[质量加权电子响应总迹](../epc/results/electronic_trace.csv)的 42.85% 和 10.40%。这项投影没有除以声子频率的平方，无法据此确定电声耦合常数或转变温度。[温度模型训练集对照](../screening/temperature_overlap.csv)也说明 SrH₁₀ 有同成分、同压、同空间群的 WC 训练记录。

```bash
python -m pip install -r epc/requirements.txt
python epc/reproduce.py --check
```

两套 PBE 输入和受力随源码提供。重建 Hessian、复算优化与温度模型的方法见[计算说明](../epc/README.md)。

## 下载与校验

直接下载 GitHub 的源码包可以取得主要表格、脚本、6 组力响应和 LaSc₂H₂₄ 的 Γ 点示例。大型数据文件单列在版本发布页。解压源码包后，在含 README.md 的目录中运行以下命令。

```bash
python scripts/download.py --list
python scripts/download.py --group core
python scripts/download.py --group catalog
```

下载器使用标准库并核对 SHA-256。默认目录是 `downloads/`。全部 24 个压缩包合计 10.40 GB，按需下载即可。完整计算数据中的三个 Benchmark 压缩包需要解压到同一空目录，其他文件按[复现指南](reproduce.md)和包内说明组织。原始大文件保留在 v1.0.0，含本次复核的代码和数据请引用 v1.1.0，并遵守各上游来源的许可和署名要求。

立方 LiH₆ 的新样本含 768 对独立位移。在静态 160 GPa 体积下，Γ、N、H 的 PBE 谐波最低频率为 −16.59、−35.31、−17.30 THz，[普通 SSCHA](../epc/results/sampled_sectors.csv) 给出 +19.49、+8.87、+11.23 THz。[再优化后](../epc/results/Li160/refit_intervals.csv)相应值为 +19.10、+9.38、+10.96 THz。独立试探分布在 N 点仍有两组残差，可检出的残差使结构级判定保留为未定。

在 [LiH₆ 条件配对结果](../epc/results/Li160/conditional_gaps.csv) 中，选择 `mesh=q2`、`interpolation=direct`、`approximation=refit_ordinary`、`width_Ry=0.02` 和 `normalization=Nq-1`。λ 为 8.751，μ* 为 0.10 和 0.13 时各向同性 Eliashberg 解为 405.6 和 392.0 K。这个体积的变分压力为 177.84 GPa。检查[插值结果](../epc/results/Li160/refit_meshes.csv)可见，6³ 网格上直接插值完整矩阵给出正频率，改为插值非谐修正时有 136 个波矢出现虚频。此时不计算配对温度。上述条件解不能确认全区动力学稳定性或收敛的材料临界温度。

## Γ 点抽样区间

[191 个结构的检验](../benchmark/gamma_intervals.csv)使用最终的独立受力样本。把正负位移按对分成八组，逐组删除后重算两种乘积及其残差修正。在四种抽样下限都为正的 124 个结构中，谐波检验会遗漏 38 个。点区间只反映固定分布的抽样误差，不能覆盖变分优化和势函数误差。
