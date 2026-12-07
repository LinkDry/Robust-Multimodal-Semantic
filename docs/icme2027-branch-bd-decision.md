# ICME 2027：B/D 同预算去留决策

**建议停 B 的动态调度，不把 D 的三模态联合摘要定为主攻。** D 证明了联合发端能用跨链路保护挽回文本整路擦除的大部分损失，但当前联合摘要没有赢过同样受保护的文本证据。保留文本重复作为后续强基线，不恢复低 SNR 开关线。

## 决策表

表中为 Acc-2（非中性，%）/ MAE（全部片段）。B 对三种源缺失和 7 个 per-outage SNR 条件取宏平均，D 对文本链路擦除的四档 SNR 取宏平均。均使用 4,654 个测试片段、三训练种子，共用各自协议的噪声，不跨场景比较分数。

| 支线 / 文本 | 第一对照 | 最强简单对照 | 网格 / 联合 | 候选 − 最强简单对照 |
| --- | ---: | ---: | ---: | ---: |
| B / TF-IDF | Equal 71.12 / 0.74959 | Fixed 71.34 / 0.74545 | Dev-grid 71.32 / 0.74546 | −0.020 pp / +0.000006 |
| B / 冻结 BERT | Equal 73.75 / 0.71632 | Fixed 74.04 / 0.71179 | Dev-grid 74.03 / 0.71189 | −0.015 pp / +0.000102 |
| D / TF-IDF | Mask 62.63 / 0.8443 | Text-repeat 76.72 / 0.6903 | Joint 76.94 / 0.6863 | +0.223 pp / −0.0040 |
| D / 冻结 BERT | Mask 62.53 / 0.8413 | Text-repeat 79.27 / 0.6659 | Joint 78.67 / 0.6648 | −0.604 pp / −0.0012 |

- **B。** TF-IDF 中网格较等分 +0.203 pp，换 BERT +0.276 pp；网格较固定的 95% Acc-2 视频簇配对区间分别为 [−0.113,+0.071]、[−0.055,+0.030] pp。固定优先级为文本 > 音频 > 视觉（由 train/dev 单模态探针确定），只在文本仍可用时收益较明显。缺文本时都约 62.85%，接近非中性样本的多数类基线。网格看不到测试标签，但发端免费知道测试链路档位，是乐观的**逐状态静态查表**，不是严格全局上界或逐样本 oracle。三种方法每样本 16 复数据符号、总能量 16；无导频/反馈支出，加入支出只会抬高动态分配门槛。
- **D。** 擦除文本后，等预算文本重复相对掩码提升 **14.08 / 16.75 pp**（TF-IDF / BERT）。联合减重复的 Acc-2 视频簇 95% 配对区间为 **[−0.069,+0.516] / [−1.040,−0.186] pp**；联合在 BERT 四档 SNR 全部落后重复，MAE 改善的区间 [−0.0059,+0.0035] 包含零。无擦除时 BERT 的 Acc-2：掩码 78.62%、重复 79.64%、联合 79.35%；本任务未见保护相对掩码有损，但不意味着保住了原有非文本信息。所有方法 24 复数据符号/能量 24（每路 8/8），擦除一路仍计已发送、只剩 16 可见；保护方案是 `6 local + 2 shared`，文本重复是同尺寸的学习型文本证据复制。两种保护都让共享槽占音视频链路的大部分能量，主增益应归于不等保护，不归于联合融合。这个原型在三路联合可见及接收端已知擦除掩码的假设下成立。
- **TF-IDF 排查。** BERT 使 B 等分平均 Acc-2 从 71.12% 到 73.75%，也让 D 的文本擦除重复基线从 76.72% 到 79.27%；但两条方法的增量都没变成稳定优势。B 缺文本组看不到 BERT，因此不能用文本表示解释该组的饱和。这个对照替换的是一套冻结文本表示（含池化和训练统计缩放），不是分离证明某一种语言能力所致。

## BERT 缓存及复跑

Google BERT-small `google/bert_uncased_L-4_H-512_A-8`，版本 `606e4d55252882ac25ba1f1d1a182075830f5a90`，权重 SHA-256 `a8c37082c47a788354dffd42a26fd83f81bde8bb3010b68b30b4d9506e3b7c28`。冻结 4 层网络，最长 96 WordPiece，FP16、batch 64、平均池化至 512 维。RTX 5060 Ti 上全量 22,840 片段缓存约 22.1 秒（不含权重下载和加载），缓存 23.27 MiB；PyTorch 峰值 155 MiB allocated / 276 MiB reserved。BERT 特征实验训练峰值预留 B 254 MiB、D 244 MiB，不含 CUDA 驱动与其它进程。

```powershell
python -X utf8 -m experiments.bert_text_cache --data runs/pilot/data --model runs/bert-check/model --output runs/bert-check/reproduce.npz
python -X utf8 -m experiments.branch_b --data runs/pilot/data --bert-cache runs/bert-check/mosei-bert-small.npz --output runs/branch-b/reproduce-bert
python -X utf8 -m experiments.branch_d --data runs/pilot/data --bert-cache runs/bert-check/mosei-bert-small.npz --output runs/branch-d/reproduce-bert
```

逐条件公开汇总：[B](../results/mosei-b/) · [D](../results/mosei-d/)。本地临时版 `tfidf-v1` 不入结论。方法与结果详见 [B 报告](branch-b-results.md) 与 [D 报告](branch-d-results.md)。区间按固定训练种子与条件的预测对测试视频配对重抽样，不衡量训练总体不确定性；结果限于当前数据、AWGN、预算及原型容量。原始数据和逐样本预测不随仓库发布。
