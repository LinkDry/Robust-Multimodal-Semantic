# Robust Multimodal Semantic Communication

缺模态鲁棒的多模态语义通信研究。我们关心两种不同的整路缺失：发送端原本没有某个模态，以及该模态已发送但未被接收。两种情况消耗的通信预算不同，应在性能评估中分别报告。

## 实验结论

| 数据与场景 | 结论 | 记录 |
| --- | --- | --- |
| CMU-MOSEI：缺失与低 SNR | 盲补的特征重构误差增加，但平均任务性能没有反转；源缺失时的开发集网格分配未赢固定加码；整路擦除时的联合摘要未赢等预算文本重复。 | [快速证伪](docs/icme2027-mosei-pilot.md) · [B/D 决策](docs/icme2027-branch-bd-decision.md) |
| MM-IMDb 子集：图文链路擦除 | 图文有互补，但文本单路明显更强；联合摘要在平均及最差擦除场景均未稳定赢过简单重复。 | [同预算对照](docs/icme2027-mmimdb-d.md) |
| UPMC Food-101 锁定测试集：原始标题 | 完整测试划分的 22,716 条经跨切分图像去重后保留 **22,614 条**，训练和验证仍是冻结子集。AWGN 4+4 定向摘要相对同配比对称重复的平均擦除 Top-1 提升 **3.77 pp**（配对 95% CI **[3.59, 3.95]**），但 4+4 通用头加三状态训练在消融中表现更高。 | [终审报告](docs/icme2027-final-audit.md) · [锁定版结果](results/upmc-food101/final/) |

## 文件入口

- [汇总结果与文件索引](results/README.md)：包含分 SNR 指标、预算和已计算的配对置信区间。
- [论文图表（矢量 PDF 和 300 DPI PNG）](figures/) · [图注与复现命令](docs/icme2027-figures.md) · [数据划分审计](docs/icme2027-dataset-split-audit.md)。
- [实验脚本](experiments/)和[测试](tests/)：在项目根目录运行 `python -m unittest discover -s tests -v`；各报告列出实验命令和输入口径。
- [第一轮文献与开源基线调研](icme2027-landscape.md) · [离线 HTML](icme2027-landscape.html) · [研究支线比较](docs/icme2027-idea-branches.md)。

代码与指标来自同预算 AWGN 和理想接收端 CSI 的 Rayleigh 仿真实验，不是实际链路测量。数据集、权重、特征缓存和逐样本预测不随仓库发布。复跑需自行准备各报告列出的数据、缓存和模型；已测环境为 Python 3.11、NumPy 和 PyTorch CUDA 版，特征提取另用 Transformers、TorchVision、Pillow（MM-IMDb 另用 PyArrow），制图用 Matplotlib。
