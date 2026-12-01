# FlashRAG 的跨文档证据检索

这个分支面向一种常见的问答：设计书写着“项目使用 H7”，采购记录写着“H7 的供应商是青岚”，用户却只知道项目名。首轮检索如果找到设计书，就可以沿着 H7 去找采购记录，把两段原文一起交给生成器。

FlashRAG 是用于搭建、复现和评测检索增强生成（RAG）方法的 Python 工具包。它提供检索器、重排器、生成器、评测器和可组合的流水线。这个分支在标准文本流水线的检索与提示词构造之间加入可选的**共享实体扩展**。原始工具包、作者和论文见 [FlashRAG 上游](https://github.com/RUC-NLPIR/FlashRAG)。

## 从 LightRAG 借鉴了什么

LightRAG 将实体、关系与原文片段关联起来，检索时可以结合图谱和原文向量。本分支借鉴其中“从关联回到原文”的设计，用领域词表把提及同一型号、组织或项目的段落连接起来。图只有“段落—实体”这一种边，路径形如 `设计书 → H7 → 采购记录`。边表示这两个段落提到了同一实体，供应关系仍须由采购记录的正文证明。[LightRAG](https://github.com/HKUDS/LightRAG) · [核心接口文档](https://github.com/HKUDS/LightRAG/blob/main/docs/ProgramingWithCore.md)

已有的 FlashRAG 检索器继续负责初步排序。本分支的扩展可以访问同一语料里未进入首轮排名的段落。建图和扩展仅使用 Python 标准库，实体识别依赖用户提供的名称与别名。LightRAG 的 LLM 关系抽取、高低层关键词检索和图数据库均不在本次实现范围内。

## 三条命令复现实验

在仓库根目录使用 Python 3.9 或更高版本。离线示例需要 Python 自带的 SQLite 启用 FTS5，不需要 GPU、模型权重或 API Key。

```bash
python -c "import sqlite3; sqlite3.connect(':memory:').execute('CREATE VIRTUAL TABLE t USING fts5(x)')"
python -m examples.entity_evidence.demo
python -m unittest discover -s tests -p test_entity_evidence.py -v
```

示例使用七段人工编写的原文。两组共用相同的 SQLite FTS5 BM25 初排，每题最多交付两段。判定标准是人工指定的必要原文 ID 是否全部出现在前两位。以下是实际运行结果。

| 查询 | 必要证据 | BM25 前两段 | BM25 + 实体扩展前两段 |
|---|---|---|---|
| Starling battery supplier | design + purchase | meeting、design | meeting、design |
| Aster camera manufacturer | optic + lens | optic、optics-notes | **optic、lens** |
| Workshop hours | hours | **hours** | **hours** |

基线找齐 1/3，扩展后找齐 2/3。Aster 题的日志显示 `optic → L9 optical unit → lens`。Starling 题里第一名是会议纪要，只有第二名设计书提到 H7；默认只从第一名扩展，所以两组都遗漏采购记录。这三题演示的是召回机制。公开数据集上的召回率、生成答案质量、耗时和内存仍需独立评测。

## 如何接入自己的 FlashRAG 实验

1. 准备同一份文本语料和上游检索索引。JSONL 每行至少包含唯一的 `id` 和字符串 `contents`。名称和正文可沿用 FlashRAG 的“标题、换行、正文”格式。数字 ID 与其字符串形式视为同一 ID。
2. 写一份 UTF-8 JSON 词表。键是规范实体名，值是别名数组；规范名本身也参与匹配。例如 `{"海岳七型电池模组": ["H7", "海岳七型"]}`。应优先选能够区分文档的型号、项目名和产品名。同一个别名分给两个实体会触发错误。
3. 在已有且可以运行的 `SequentialPipeline` YAML 配置中添加下列配置。路径相对于启动程序的工作目录解析。完整检索和生成仍使用原实验的模型、索引与运行依赖。[上游安装说明](README_zh.md)

```yaml
corpus_path: examples/entity_evidence/corpus.jsonl
retrieval_topk: 2
entity_evidence:
  glossary_path: examples/entity_evidence/entities.json
  seed_count: 1
  max_degree: 32
```

上面的文件对应离线示例。接入自己的实验时，应把 `corpus_path` 和 `glossary_path` 都改成自己的路径，并确保首轮检索索引与语料版本一致。删除 `entity_evidence` 或设成 `null` 即运行原始基线。

## 排名和输出怎样读

- **建索引。** 启用后在流水线初始化时扫描一次 JSONL，记录哪些段落提及哪些实体。大小写统一匹配，同一位置优先匹配较长别名，ASCII 标识符设有边界，因此 H7 不会误匹配 H70。出现于超过 `max_degree` 段原文的实体跳过扩展，以减少泛词造成的误召回。
- **扩展。** 从初排前 `seed_count` 个不同段落出发，通过共享实体找其他段落。每条路径的权重为 `1 / (起点名次 × (实体关联段落数 − 1))`。同一目标的路径权重相加，再按分数排列图候选。
- **融合。** 初排名次和图候选名次各贡献 `1 / (60 + 名次)`，在两路均出现的段落累加，按融合分数保留前 `retrieval_topk` 段。融合分数相同时优先初排名次靠前者，再按字符串 ID 打破并列。
- **检查证据。** `dataset[i].direct_ranking` 记录首轮 ID 和原始分数；`retrieval_result` 保存送入后续步骤的原文及来源字段；每段的 `entity_evidence.via` 列出起始段 ID 和实体名。开启功能后，`doc_scores` 对应融合分数；首轮检索器分数可从 `direct_ranking` 读取。

段落的共现可能来自同名实体，保留路径方便人工检查。索引驻留内存，适合先在小、中型领域语料上验证。默认一跳扩展，未收录的别名、没有共享名称的隐含关系都可能导致漏检。若评测真实收益，可固定语料、检索器、生成器和段落预算，分别报告多段证据找齐率、答案指标与资源开销。

## 改动清单

| 位置 | 用途 |
|---|---|
| [实体证据模块](flashrag/entity_evidence.py) | 词表匹配、图索引、一跳扩展、排名融合和证据来源 |
| [标准流水线](flashrag/pipeline/pipeline.py) | 根据配置启用扩展，并把最终证据交给原有提示词、精炼器或 FiD 步骤 |
| [基础配置](flashrag/config/basic_config.yaml) | 提供默认关闭的 `entity_evidence` 配置项 |
| [离线示例与数据](examples/entity_evidence/) | 七段语料、两个领域实体和三个有明确证据要求的问题 |
| [回归测试](tests/test_entity_evidence.py) | 验证别名、去重、分数、来源、边界条件以及开关前后的流水线行为 |

流水线测试执行真实的 `SequentialPipeline.run`，注入轻量检索器和生成器以验证送入提示词的证据。七项新增测试均通过。在同一 Python 3.10 环境运行全量测试发现时，原版与本分支均有相同的 23 个测试模块加载失败，涉及缺少 FAISS、Transformers 等依赖及上游测试替身之间的干扰。完整大模型推理和大语料评测尚未运行。

## 项目归属

开发基线为上游提交 [c6d3081](https://github.com/RUC-NLPIR/FlashRAG/commit/c6d308133ac9391c39223c6669fa91c107ab29aa)。英文和中文 README 均提供本说明的入口。

本分支基于 [RUC-NLPIR/FlashRAG](https://github.com/RUC-NLPIR/FlashRAG)，保留上游的 [MIT 许可证](LICENSE) 和原作者信息。实体证据模块是本分支新增的实现，设计参考 [HKUDS/LightRAG](https://github.com/HKUDS/LightRAG)。
