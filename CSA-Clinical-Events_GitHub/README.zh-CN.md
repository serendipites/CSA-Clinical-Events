# 中文临床事件抽取的组合式跨度对齐

本文以 CSA 为主要方法，GPLinker 为主要实现，MedEventGP 用于更换关联机制后的稳健性检验。代码中架构 `v5` 表示 MedEventGP，术语策略 `v5` 表示原有 11 条映射，两者是不同的实验因素。

## 无需病历的复现

在仓库根目录使用 Python 3.13 运行。第一条命令仅依赖标准库。重绘还需安装微软雅黑或 Noto Sans CJK SC 等中文字体。

```shell
python -I -B reproduce.py
python -m pip install -r requirements-figures.txt
python -I -B reproduce.py --figures
```

结果位于 `build/`，包含 9 张主表、3 张补充表和中英文图 1 至图 6、图 S1。程序复核 114 个合成用例，从 50 次训练、7,941 轮记录和 35 组外部结果重建表格，核对主表 335 个数据单元格。随机种子均值、样本标准差和子组召回率根据汇总输入计算。逐文档自助法区间采用已保存的统计值。原始 109 个字面缺失事件分布于 71 篇文档，5.32% 至约 38% 的变化只对应这个子组。

表 7 和表 8 基于 `aggregates/replay_seeds.csv` 的 40 行内部汇总计数，规则清单为表 9。使用获准的内部校准集和预测可按英文说明重新生成汇总。

## 获得数据使用许可后的训练

数据版本、权重来源、目录结构和全部实验参数见 [英文说明](README.md)。将三个固定版本 CHIP-CDEE 文件放入 `private/raw`，MC-BERT 放入 `private/mcbert`。使用支持 bfloat16 的 CUDA 环境，先按英文说明安装匹配的 PyTorch，再执行下列命令。

```shell
python -m pip install -r requirements.txt
python -B experiment.py prepare
python -B experiment.py audit
python -B experiment.py smoke
python -B experiment.py train
python -B experiment.py summarize
```

前两步检验原始文件、划分指纹、术语规则与监督覆盖。单轮试跑与正式训练隔离。正式训练由两个架构、五种术语策略、五个随机种子构成，可从零运行。原文复用 15 次历史训练，另完成 35 次新增训练。历史共用源码的组合指纹与当前构建有差异，重新训练不保证逐位相同。`private/` 下的新增结果不会改变论文汇总快照。

## 外部分析

`experiment.py cohort` 从获准使用的 C-EMRs 原始包重建队列。`experiment.py external --reference private/reference.json` 还需要单独保管的事件参考标签和训练所得的相应冻结模型。公开数据只有诊断标签，无法据此还原人工审核过程。论文的 400 篇记录按每类诊断 40 篇抽样，采用 Qwen 提出候选、人工确认的参考集，未用于模型训练、规则筛选或选轮。该项分析为事后分析。两名标注者另行在线下独立标注，由第三人仲裁，纸质记录由作者保管。表 5、表 6 和图 6 外部结果采用模型辅助参考集；使用纸质仲裁版需另行重新评分。代码包不含纸质记录，不能重算线下一致性指标。

不得将病历、逐篇统计、标注库、预测或权重加入公开仓库。使用者应自行确认数据使用许可和机构伦理要求。论文中针对两种架构的观察不适用于临床诊疗决策。
