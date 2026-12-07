# Robust Multimodal Semantic Communication

缺模态鲁棒的多模态语义通信研究。我们关心两种不同的整路缺失：发送端原本没有某个模态，以及该模态已发送但未被接收。两种情况消耗的通信预算不同，应在性能评估中分别报告。

## 实验结论

| 数据与场景 | 结论 | 记录 |
| --- | --- | --- |
| CMU-MOSEI：缺失与低 SNR | 盲补的特征重构误差增加，但平均任务性能没有反转；源缺失时的开发集网格分配未赢固定加码；整路擦除时的联合摘要未赢等预算文本重复。 | [快速证伪](docs/icme2027-mosei-pilot.md) · [B/D 决策](docs/icme2027-branch-bd-decision.md) |
| MM-IMDb 子集：图文链路擦除 | 图文有互补，但文本单路明显更强；联合摘要在平均及最差擦除场景均未稳定赢过简单重复。 | [同预算对照](docs/icme2027-mmimdb-d.md) |
| UPMC Food-101 子集：原始标题 | 同预算联合摘要在两种擦除平均 Top-1 上领先对称重复 **0.99 pp**（95% 配对区间 **[+0.54, +1.42]**），最差的文本擦除组则为 **−0.07 pp**（**[−0.69, +0.53]**）。保留为平均性能对照，不作为最差组鲁棒性的主贡献。 | [无信道体检](docs/icme2027-upmc-food101.md) · [最终链路对照](docs/icme2027-upmc-food101-d.md) |

## 文件入口

- [汇总结果与文件索引](results/README.md)：包含分 SNR 指标、预算和已计算的配对置信区间。
- [实验脚本](experiments/)和[测试](tests/)：在项目根目录运行 `python -m unittest discover -s tests -v`；各报告列出实验命令和输入口径。
- [第一轮文献与开源基线调研](icme2027-landscape.md) · [离线 HTML](icme2027-landscape.html) · [研究支线比较](docs/icme2027-idea-branches.md)。

代码与指标是等预算 AWGN pilot，不是正式基准或论文主张。数据集、权重、特征缓存和逐样本预测不随仓库发布。复跑需自行准备各报告列出的数据、缓存和模型；已测环境为 Python 3.11、NumPy 和 PyTorch CUDA 版，特征提取另用 Transformers、TorchVision、Pillow（MM-IMDb 另用 PyArrow）。
