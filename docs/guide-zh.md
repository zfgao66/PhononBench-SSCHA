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

## 下载与校验

直接下载 GitHub 的源码包可以取得主要表格、脚本、6 组力响应和 LaSc₂H₂₄ 的 Γ 点示例。大型数据文件单列在版本发布页。解压源码包后，在含 README.md 的目录中运行以下命令。

```bash
python scripts/download.py --list
python scripts/download.py --group core
python scripts/download.py --group catalog
```

下载器使用标准库并核对 SHA-256。默认目录是 `downloads/`。全部 24 个压缩包合计 10.40 GB，按需下载即可。完整计算数据中的三个 Benchmark 压缩包需要解压到同一空目录，其他文件按[复现指南](reproduce.md)和包内说明组织。引用时请标明 v1.0.0，并遵守各上游来源的许可和署名要求。
