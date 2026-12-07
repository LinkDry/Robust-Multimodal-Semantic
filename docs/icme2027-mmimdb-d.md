# MM-IMDb 双链路整路擦除：支线 D 决策

**不推进当前联合摘要。** 图像对剧情文本有增量价值，但两路并不均衡；联合摘要在平均擦除和最差擦除上未打赢强重复基线。

## 数据和无信道体检

下载 [MM-IMDb 图文镜像](https://huggingface.co/datasets/pranavmr/MM-IMDb/tree/9684dc8600b50879c507c6246b4d622817d66530) 约 1.93 GB，四片 SHA-256 已核。对照[带 ID 的文本镜像](https://huggingface.co/datasets/zera09/mm-imdb)与 [MemPrompt 的划分](https://github.com/zhao-yh20/MemPrompt/blob/c2a6451/datasets/mmimdb/split.json)，两者 train/dev/test 电影 ID 及顺序一致。图文镜像没有电影 ID，使用规范化剧情全文和 23 类目标标签的组合做唯一匹配。不猜配：未匹配 6,067，歧义 20，最终 **19,872 / 25,959** 部电影，train/dev/test **11,881 / 1,970 / 6,021**。这是官方划分结构下的可交叉验证子集，不是全量官方基准；选择偏差可能影响绝对值。

图像 [DeiT-tiny](https://huggingface.co/facebook/deit-tiny-patch16-224) 192 维 CLS；文本冻结 BERT-small 512 维均值池化，最长 256 WordPiece。两路独立 FP16 提取，训练统计标准化。缓存约 28.0 MiB，四片提取约 60 秒（不含下载/模型加载），实测最高 PyTorch 预留 **622 MiB**；链路模型训练峰值预留 **150 MiB**。仅引用修正 ViT 加载类后、无缺失权重的 `cache-verified`；早期 `cache` 不使用。

| 输入 | Macro-F1 (%) | Micro-F1 (%) |
|---|---:|---:|
| 图像 | 29.60 | 44.73 |
| 文本 | 53.35 | 60.54 |
| 图文 | 55.64 | 62.26 |

图文相对文本 +2.28 / +1.72 pp；电影级配对 95% 区间 [1.72, 2.83] / [1.37, 2.11]。文本对图像单路领先 23.76 / 15.81 pp，**有互补，但不势均力敌**。不将这个结果外推到其它图像骨干或完整 MM-IMDb。

## 链路比较

3 个训练种子 (11, 29, 47)，3 个匹配噪声抽样，−6/0/6/12 dB，已知擦除掩码；每种方法实际发 **16 个复数据符号、总能量 16**，无导频或反馈，擦除后仍记已发送。各路 8/8；涉及捎带的一路固定 `6 本地 + 2 附带` 符号及同样能量划分。单路重复仅将独立压缩的文本证据放入图像路，对称重复互换两路压缩证据，联合摘要把相同的 2 复符号任务摘要分别捎带在两路上。解码器结构固定；开发集选模及全局多标签阈值，不接触测试标签。

单元格为 **Macro-F1 / Micro-F1 (%)**，先平均各训练种子与噪声、再等权平均四档 SNR；不做种子预测集成。

| 方法 | 无擦除 | 擦除图像 | 擦除文本（最差） | 两擦除平均 |
|---|---:|---:|---:|---:|
| 仅掩码 | 44.01 / 53.61 | 41.63 / 51.19 | 24.21 / 40.90 | 32.92 / 46.04 |
| 单路文本重复 | 44.08 / 53.69 | 41.61 / 51.53 | 35.79 / 48.21 | 38.70 / 49.87 |
| 对称简单重复 | 43.17 / 52.73 | 41.56 / 51.63 | 35.86 / 47.48 | 38.71 / 49.56 |
| 联合任务摘要 | 43.90 / 53.67 | 41.97 / 52.04 | 35.29 / 47.36 | 38.63 / 49.70 |

- 平均两擦除，联合对称差 **−0.08 / +0.15 pp**（95% 区间 [−0.29,+0.11] / [−0.02,+0.29]），联合减单路差 **−0.07 / −0.17 pp**（[−0.27,+0.13] / [−0.33,−0.01]）。无稳定的优势。
- 最差为擦除文本。联合低于单路 **0.50 / 0.85 pp**、低于对称 **0.57 / 0.12 pp**；在四档 SNR 的 Macro 均输给两种重复。最极端的文本擦除 −6 dB 各方法为 `19.21/36.85`, `24.53/38.08`, `24.54/37.12`, `24.44/37.79`；12 dB 为 `27.07/43.01`, `43.26/54.44`, `43.30/53.93`, `42.48/53.22`。联合无擦除时相对掩码 −0.10 / +0.06 pp，没有明显掉点，但未达主判据。
- 1,000 次按电影配对重抽样，区间条件于固定训练种子与测试条件，未调整多重比较。完整逐 SNR 表在 `runs/mmimdb/link/metrics.csv`，配对区间见 `runs/mmimdb/bootstrap.json`，153 行 F1 已从原始预测复算。

**去留：** 当前证据支持让某一路携带另一模态证据，但不支持联合摘要优于简单重复。先停该原型。如继续，应先筛查另一个更均衡的任务，或预先选定强图像表征并重做无信道体检；不能把这轮写成“均衡模态条件下证明联合摘要无效”。

```powershell
python -X utf8 -m unittest discover -s tests -v
python -X utf8 -m experiments.mmimdb_d cache --root runs/mmimdb --vision runs/mmimdb/deit --text runs/bert-check/model --output runs/mmimdb/cache-verified
python -X utf8 -m experiments.mmimdb_d run --phase health --cache runs/mmimdb/cache-verified --output runs/mmimdb/health-reproduce
python -X utf8 -m experiments.mmimdb_d run --phase link --cache runs/mmimdb/cache-verified --output runs/mmimdb/link-reproduce
```
