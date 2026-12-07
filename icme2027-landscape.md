# 缺模态鲁棒的多模态语义通信：ICME 2027 第一轮摸底

**核查日期：2026 年 12 月 7 日。** [官方日期](https://2027.ieeeicme.org/about/important-dates)列出 regular paper 截止日为 **2026 年 12 月 30 日**；[作者须知](https://2027.ieeeicme.org/authors/initial-author-instructions)规定 6 页含图和参考文献。

**建议：先跑 T-DeepSC / CMU-MOSEI 单任务，再做 UPMC Food-101 图文分类的冻结特征收发机。** 如果还没准备好 VQAv2 区域特征，VQA 放在备选；LAM-MSC 留作生成式相关工作，不做主定量对照。不能写“首次结合缺模态与语义通信”，可以验证的是：**同等信道使用量下，同时遇到一路完全不可用和另一路低 SNR 时，接收端是否应根据可观测可靠性，在原样融合、补偿和忽略之间切换？**

## 1. 论文：哪些先例直接重合？

窗口是 2024-01-01 至 2026-12-07。检索使用 `multimodal/multi-modal/cross-modal semantic communication` 与 `missing/incomplete modalities`、`modality completion/erasure/dropout`、`arbitrary modality combinations` 等交叉组合，并查了 DOI、作者公开稿与 GitHub。第一轮非系统综述；未找到代码或实验不等于不存在。

| 论文 / 出处 | 核心方法 | 与目标的重合和证据边界 |
|---|---|---|
| Zhu 等，[Hashing-Based Multi-Modal Semantic Communication](https://doi.org/10.1109/WCNC57260.2024.10570632)，IEEE WCNC 2024 | 自注意力细粒度融合、二值语义哈希、显式模态补全；摘要报告两个多模态数据集及多种信道条件。 | **直接重合：输入缺模态。** DOI/会议信息已核，方法据作者摘要；未核到全文中的数据集名字、缺失位置和联合评测细节，未定位作者代码。 |
| Chen 等，[Grasp: Refining Semantic Graphs into Purified Knowledge for Cross-Modal Communication](https://cis.temple.edu/~jiewu/research/publications/Publication_files/3774904.3792238.pdf)，ACM WWW 2026 | 语义分块图和 GNN、互信息解耦与跨模态对齐、共享 VQ 码本；按解调置信度做软恢复，再用跨模态注意力补证据。 | **最接近：**§3.4.2 明示低 SNR 或缺模态，且已有置信度恢复。全文 §4 / Fig. 2–5 的 CMU-MOSEI、VQAv2、MM-IMDb 主要是 AWGN/Rayleigh 的 SNR 扫描和模块消融，本轮未找到按整路 mask、缺失率和 SNR 交叉报告的结果；未定位作者代码。 |
| Zhao 等，[Composable Multimodal Semantic Communication: A Lightweight Large AI Model Approach](https://doi.org/10.1109/TCOMM.2026.3707756)，IEEE TCOM 2026 | 以文本作桥、用可学习权重组合任意图像/音频/视频输入；冻结 LLM 与视觉提示增强语义，接收端扩散生成。 | **紧邻的源端任意输入组合先例。** 摘要有任意/典型组合实验，不能据此认定有整路链路中断、缺失掩码与 SNR 的任务级交叉测试。未定位作者代码。 |

相邻但不混为一谈：[Bridge，IJCAI 2026](https://www.ijcai.org/proceedings/2026/465) 解耦模态私有/共享特征，用对比对齐和量化抗噪，侧重跨 SNR 语义一致性与重建；[SyncSC，IEEE TWC 2025](https://arxiv.org/abs/2408.04535) 用包级 FEC 和文本丢包隐藏保障音视频同步，包级擦除不是发送端没有整路输入；[DMSC，IEEE TWC 2026](https://doi.org/10.1109/TWC.2026.3707164) 已覆盖共享/独有/协同语义和按信道/服务切换的传输模式，不宜把“按信道切换”本身写成创新。[HSL，2026 年 11 月预印本](https://arxiv.org/abs/2611.34184)直接做缺模态 MSA 和分层回补，但不是带信道和传输预算的收发机。

## 2. 公开代码、数据规模与 16 GB 难度

“16 GB”是**分工作负载的可行性评估**，不是实测最低显存。对主要仓库做了浅克隆和源码检查；本机 RTX 5060 Ti（16,311 MiB）用已装 PyTorch `2.14.0+cu130` 跑通一个 CUDA 矩阵乘法，未下载训练集或权重、未跑模型训练、未测峰值。优先复用支持 `sm_120` 的独立现代环境，不照装旧 CUDA/PyTorch；先从单批前反向测 `max_memory_allocated` / `max_memory_reserved`。依赖里有私有路径和网络下载，不要将“仓库可读”写成“原结果可复现”。

| 基线 / 已检查版本 | 任务与数据规模 | 16 GB 可行性 | 改造性 |
|---|---|---|---|
| [T-DeepSC](https://github.com/zhang-guangyi/t-udeepsc/tree/6752594/TDeepSC) `6752594` | 三模态 MSA：MOSI 2,199、MOSEI 约 2.35 万片段（配置默认 MOSEI）；VQAv2：443,757 train / 214,354 val 问题，官方另有 447,793 test，仓库方案另使用 VG；另有 CIFAR-10、SST-2 的单模态分支。 | **MSA 中低**：预提取音视频特征、冻结 BERT 或渐进解冻、AMP、microbatch 8 起测。**VQA 中高**：先用已有 region features 和小 batch，主要额外成本是区域特征下载/预处理及 VG 对齐。 | **高**。任务专用收发机；在编码前处理源缺失，在 `*_channel_to_decoder` 后、`cat` 前处理接收端缺失/门控。 |
| [U-DeepSC](https://github.com/zhang-guangyi/t-udeepsc/tree/6752594/UDeepSC) `6752594` | 同类 VQA/MSA 与图像、文本分类/重建；仓库无原生 Food-101。 | **单任务中，原多任务中高**：单卡脚本存在但别按文件名相信任务数；先按实际配置启用 `msa`、缩小 batch。未核全部论文配置的复现与峰值。 | **高**。`transmit`/`_select_modal_features`/`_decode` 边界明确；能跑单模态任务不代表多模态任务能接收缺一路输入。 |
| [LAMMSC 可访问实现](https://github.com/plus1-top/LAMMSC) `fe2c26e` | 图/音/视频 ↔ 文本的生成与重建；[论文](https://arxiv.org/html/2309.01249v2)（IEEE Communications Magazine 2025）报告 VOC2012 17,125 图、LibriSpeech 约 1,000 小时、UCF101 约 13.3k 视频；无 VQA、MOSI/MOSEI 或 Food-101 分类入口。 | **高**：不保证整套 CoDi 路径 ≤16 GB；FP16、单输出、分阶段加载/CPU offload 只作为推理试验方案。外部 LKB 服务、各权重是独立复现障碍。 | **低**（判别任务）。文本中间表示和扩散重建，与下游任务判别基线不是同一比较对象。 |
| [DPL](https://github.com/OverfitFlow/DPL) `2036c2b`，CVPR 2026 | UPMC Food-101 约 9.1 万图文对；另有 MM-IMDb、Hateful Memes。 | **仅头部低**：冻结/缓存双编码器特征后训练小头，原 CLIP 图像管线未实测。 | **高**。按缺失模式取类别原型，直接替换接收端分类头；不是潜变量补全。 |
| [SMCIR](https://github.com/js257/SMCIR) `a080d77`，AAAI 2026 | MOSI 2,199 / MOSEI 约 2.35 万片段。 | **模块低，原模型中**：BERT-base + 对齐特征，原峰值未知。注意 CPU/GPU 搬运，不要只报显存。 | **中**。迁移按样本诊断和选择性补偿；原生成路径依赖文本引导，不直接覆盖整路缺文本。 |
| [MemPrompt](https://github.com/zhao-yh20/MemPrompt) `c2a6451`，IJCAI 2025 | Food-101 约 9.1 万图文对；另有 MM-IMDb、Hateful Memes。 | **仅检索模块低，整 ViLT 中**：小 batch + AMP 起测，冻结参数不等于无激活开销。 | **中高**。可提取小型 top-k 提示记忆；直接移植整套 ViLT 多层插入较重。 |
| [MU_SC_for_VQA](https://github.com/dimlight13/MU_SC_for_VQA) `7c40d8b`，第三方 | CLEVR v1.0：10 万图、约 86.5 万问；非 VQAv2。 | **高（复现风险）**：旧 TensorFlow GPU 环境，原仓库也未报告复现到论文精度。 | **低**。不建议当正式强对照或混用 VQA 数据口径。 |

**数据口径。** [MOSI](https://arxiv.org/abs/1606.06259)、[MOSEI](https://aclanthology.org/P18-1208/)、[VQAv2 官方下载页](https://visualqa.org/download.html)、[UCF101](https://arxiv.org/abs/1212.0402)、[CLEVR](https://cs.stanford.edu/people/jcjohns/clevr/)。Food-101 明确用**带文本的 UPMC**，不是只含图像的 ETH Food-101。本地数过 MemPrompt 的 `split.json`：61,142/6,846/22,716 条，合计 90,704；按 `write_food101.py` 跳过无文本条目后元数据口径 90,688，不是实测文件齐全的样本数。

### 关键入口和环境陷阱

- **T/U-DeepSC**：[论文](https://arxiv.org/abs/2209.07689)，IEEE TCOM 2024。入口 `TDeepSC/tdeepsc_main.py`、`UDeepSC/udeepsc_main.py`；配套 `datasets.py`、`engine.py`、`model.py`、`model_util.py`（`Channels`）、`channel.py`（含功率归一化）。README 推荐 Python 3.8.5；当前 `requirements.txt` 实际存在，但 `transformer==4.26.1`、把标准库 `pickle` 当依赖、`torch==1.8.0` 等不宜照装。需要 BERT 权重路径、预处理 pickle、VQAv2 的 2048-D bottom-up `.npz`。`UDeepSC` 可用 `MSA_DATA_DIR` 和 `BERT_ROOT`；`TDeepSC` 有硬编码权重位置。当前 MSA 输入层写死 visual/acoustic 特征维度 35/74，切 MOSI 时要先验形状。Windows 原生 checkout 的 `TDeepSC/Readme.md` 与 `TDeepSC/readme.md` 会撞名；留在 Bash/WSL 流程更省事。本文把检视到的模拟分支称为模拟基线，不把它当成论文中的动态特征选择、量化和统一码本的完整复现。提交里 T 的 MSA forward 调 Rayleigh，U 的 `transmit` 调 AWGN；公平横比应显式统一信道或分开报。
- **LAMMSC**：实际可访问的实现以 `LAM-MSC.py` 为图像演示，`MMA.py` 调 CoDi，`LKB.py` 依赖旧 LangChain/OpenAI 客户端，`SCwithCGE.py` 需要文本语义信道 checkpoint，`CGE.py` 单独做信道估计。`CoDi/requirement.txt` 中包括 `transformers==4.26.0`、Lightning 1.9，CoDi README 示例使用 PyTorch 1.12.1/CUDA 11.6 并列出 FP16 权重。README 指向的 `jiangfeibo/LAMMSC` 本次 `git ls-remote` 为 `Repository not found`，不能把可访问实现视作未经验证的一键官方环境。

## 3. 最值得拆的三个模块

1. **DPL（CVPR 2026）**：[论文](https://cvpr.thecvf.com/virtual/2026/poster/38915)；`DPL_NoPrompt/clip/modules/missing_aware_head.py`。类别原型按当前可用模态分解，改在接收后的 latent 上打分，首选 Food-101 强基线。连续置信度扩展需另做；对 MSA 回归不要直接塞 101 类分类头。仓库顶层说明发布仍在逐步补齐，原环境使用旧 Lightning，存在完整复现摩擦。
2. **SMCIR（AAAI 2026）**：[论文](https://doi.org/10.1609/aaai.v40i24.39102)；`models/singleTask/way/c_model.py` 中 `DMFD`/`CMCG`。DMFD 参考熵、相似度及互信息做样本级诊断，CMCG 用跨模态证据回补；适合 MSA 对照。源代码诊断含 NumPy/SciPy/sklearn 与 `.cpu().detach()`，不能原样当可微低延迟路由；原数据注入包含序列位置级遮挡，不能换名当整路擦除协议。可用接收端真正能取得的导频估计或置信度替代，移除恒有文本的假设。
3. **MemPrompt（IJCAI 2025）**：[论文](https://ijcai.org/proceedings/2025/274)；`src/modules/memory_prompt_module.py::PromptMemory`。用可用模态为 query 检索 top-k，并用共享提示补偿，适合局部替代接收端的缺失 token；不要把 ViLT 的整套多层提示搬进收发机。原 README 标注 Python 3.7.13/PyTorch 1.10/CUDA 11.3。

授权：此处把“可公开读源码”和“有明确可再分发许可”分开。上述三个审查版本未见仓库级 LICENSE；对外发布前单独确认许可或按论文独立重实现。需要明确 MIT 代码的附加备选是 [CMAD / ICCV 2025](https://github.com/YetZzzzzz/CMAD)（已查 `efc812b` 的 MIT LICENSE）；其教师-学生训练成本更高，适合作为 MOSEI 蒸馏对照而不是第一个移植项。

## 4. 六页内的最小实验

- **先区分两种整路缺失。** 源端没有该模态时跳过编码且不发该路符号；链路丢失时先记已发的符号，再在接收端整路擦除。低 SNR 只作用于仍在的路；合成全零不等于擦除，不应把全零送入功率归一化。按样本显式 mask；可观测 mask、估计 SNR 与仿真 oracle 分开报告。
- **通信对照必须公平。** 所有方法同 split、同编码器与噪声种子、同总发射功率和复信道使用预算；如果按可用路重分配，给基线相同机会。分别记已发送与成功接收 channel uses，存在发端 mask/预算反馈或导频时计入开销。残余模态质量门控应使用接收端可得信息，而非注入噪声的真值。
- **先问方法值不值得继续。** 第一阶段：MOSEI 全模态、每种 drop-one（包含缺文本）、only-one，AWGN SNR `{-6, 0, 6, 12}` dB；先对比 mask-only + modality dropout、无 SNR 门控、无补偿，再对比联合方法。主指标按 mask 报 Acc-2/MAE 和 worst-mask；另报同预算的参数量和峰值显存。若相对 mask-only 没有稳定增益，不加复杂生成器；若有，再做 Rayleigh 和 Food-101（Acc/最差组合），VQA 只在特征已准备时追加。
- **投稿定位。** 标题/摘要可强调“任务导向、失效位置区分、固定符号预算下的可靠性感知接收”，而不是“首次缺模态”或“首次置信度恢复”。强对照用同一收发机上的 DPL 风格原型头，而非直接引用其他信道、特征与缺失分布下的绝对数字。
