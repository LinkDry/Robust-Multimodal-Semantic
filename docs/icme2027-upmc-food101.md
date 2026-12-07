# UPMC Food-101：最终体检与支线 D 自动续跑结果

**后续更新：** 用户将均衡门槛放宽后，原始标题设置已完成四条线；见 [同预算最终判决](icme2027-upmc-food101-d.md)。下文保留首轮 10 pp 门槛的原始记录。

**首轮决定：10 pp 门槛未触发支线 D。** 2026-12-08 的原样标题体检显示明显互补，但两路 Top-1 相差 11.32 pp，超过首轮预先设定的 10 pp 上限。本轮体检未运行链路；后续链路结果单列，不回填为首轮结果。

| 测试标题 | 图像 Top-1 | 文本 Top-1 | 图文 Top-1 | 单路差距 | 融合相对强单路（95% CI） |
|---|---:|---:|---:|---:|---:|
| 原样（主口径） | 66.20% | 77.52% | 86.55% | 11.32 pp | +9.03 pp [7.91, 10.19] |
| 全类词表去直称（诊断） | 66.20% | 22.20% | 69.29% | 44.00 pp | +3.09 pp [2.02, 4.21] |

配对区间按测试样本重抽样 2,000 次，条件于三个训练种子；不覆盖重复抽取区段或模型配置的不确定性。测试原始标题 **70.91%** 直接包含目标类别词或词组（有限词表、无近义词扩展）。对所有样本统一用全部 101 个类别词组去直称，不读取单样本真标签做删除；去词结果显示分数对显式命名高度敏感，但没有把去词版本用作主门槛。原样标题的良好融合不应描述为无增量或单路完全支配。

**数据。** 使用 [UPMC 图像归档镜像](https://huggingface.co/datasets/kkim0451/UPMC-Food101/tree/a417bd8f3056ff3d49a207eae3956d7fc3abe350)及 [MemPrompt 的配对、标签和切分](https://github.com/zhao-yh20/MemPrompt/tree/c2a64515d923ca7e4b1fc7d5ead5d84190d22e47/datasets/Food101)。在作者使用的 train/val/test 中抽取固定种子、分层的 ZIP 局部区段子集（101 类，每类 72/12/32 条）；验证成员路径、字节长度和 CRC，不使用图像文件名或类别字段作模型输入。排除 28 个跨切分精确重复图像哈希（57 行），保留 **7,244 / 1,201 / 3,214** 条。统计限于该子集，并非全量基准。

**资源。** 冻结 OpenAI CLIP ViT-B/32 图像编码器 + BERT-small 512 维文本；RTX 5060 Ti FP16、batch 48 特征提取峰值 **492 MiB 已分配 / 532 MiB 预留**，无信道头训练峰值预留 144 MiB。编号、预算和自动分支实现见 `experiments/upmc_food101.py`；固定种子 11/29/47，开发集按交叉熵选模。没有启动链路训练。

```powershell
python -X utf8 -m unittest discover -s tests -v
python -X utf8 -m experiments.upmc_food101 cache --root runs/upmc-food101 --clip runs/upmc-food101/clip/ViT-B-32.pt --bert runs/bert-check/model --output runs/upmc-food101/cache
python -X utf8 -m experiments.upmc_food101 run --cache runs/upmc-food101/cache --output runs/upmc-food101/reproduce
python -X utf8 -m experiments.upmc_food101 run --cache runs/upmc-food101/cache --output runs/upmc-food101/reproduce-redacted --redacted
```
