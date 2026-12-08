# 公开实验快照

这里只保存公开报告对应的**汇总**指标、配置和已计算的区间；不包含任何数据集、特征、权重或逐样本预测。报告中 `runs/` 路径指本地复跑输出，不是公开下载目录。

| 实验 | 表格 / 配置 |
| --- | --- |
| CMU-MOSEI 缺失与 AWGN | [分条件指标](mosei-pilot/metrics.csv) · [汇总](mosei-pilot/summary.json) |
| CMU-MOSEI 支线 B | [TF-IDF](mosei-b/tfidf/) · [冻结 BERT](mosei-b/bert/) |
| CMU-MOSEI 支线 D | [TF-IDF](mosei-d/tfidf/) · [冻结 BERT](mosei-d/bert/) |
| MM-IMDb | [无信道](mmimdb/health/) · [链路](mmimdb/link/) · [配对区间](mmimdb/bootstrap.json) |
| UPMC Food-101 | [原始标题体检](upmc-food101/health-raw.json) · [去词诊断](upmc-food101/health-redacted.json) · [逐 SNR 链路表](upmc-food101/link.csv) · [汇总及配对区间](upmc-food101/link.json) |
| UPMC Food-101 收尾实验 | [AWGN 配比前沿](upmc-food101/pareto/summary.csv) · [Rayleigh 分条件与区间](upmc-food101/rayleigh/) · [AWGN 三项消融](upmc-food101/ablation/) |
| UPMC Food-101 论文锁定版（22,614 测试） | [汇总、分 SNR、消融和区间](upmc-food101/final/) · [终审](../docs/icme2027-final-audit.md) · [论文图](../figures/) |
| 数据划分审计 | [UPMC Food-101](dataset-split-audit/upmc-splits.csv) · [MM-IMDb](dataset-split-audit/mmimdb-splits.csv) |

MM-IMDb 和 UPMC Food-101 的先导结果使用报告定义的配对子集；Food-101 `final/` 使用完整测试成员经过去重后的 22,614 条，但训练和验证仍是冻结子集。不同实验的指标单位按列名和对应报告解读。
