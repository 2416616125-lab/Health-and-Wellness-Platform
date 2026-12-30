# 岭康大健康循证智库

企业内部咨询人员使用这个工作台查图谱、论文和已发布 FAQ。页面提供带出处的参考答复，可点选有歧义的产品名、展开 PDF 页码或图谱记录，核对后复制正文。管理员和维护人员分别管理资料、索引和发布流程。

**交付状态**　当前为本机内部试用，尚未完成面向公众的上线验收。咨询人员需核对依据后使用参考答复。个人诊断和处方由医疗专业人员评估。

| 你要做什么 | 从哪里开始 |
| --- | --- |
| 了解项目 | [公开项目说明](docs/public/README.md)，含角色分工、问答链路和数据边界。 |
| 本地运行和验证 | [本机启动](#本机启动)、[本地文献检索](#本地文献检索)和[验证与文档维护](#验证与文档维护)。 |
| 修改代码或文档 | [协作说明](agent.md)给出按任务选读的文档、验证方式和同步规则。 |

## 本机启动

模型驱动的 Agent 是默认问答链路。回退和离线运行方式见 [旧版问答与回滚](#旧版问答与回滚)。

在项目根目录使用 Conda 的 `test` 环境（Python 3.13.18）安装并启动服务。默认链路需要在本地 `.env` 配置 `DEEPSEEK_API_KEY`，并启动 Neo4j Desktop 的 `test` 数据库及 Redis。

本机可设置 `DEEPSEEK_API_KEY_SOURCE=dotenv`，让模型使用项目文件中的凭据。默认值 `environment` 优先使用进程环境变量。显式传入空的 `DEEPSEEK_API_KEY` 仍可启动不调用模型的离线流程。

本机网络允许直连 DeepSeek 时，可用 `DEEPSEEK_TRUST_ENV=false` 跳过进程和系统代理设置。默认继承运行环境的网络设置。直连仍验证 TLS 证书。

```sh
conda activate test
python -m pip install -e '.[retrieval]'
# 首次配置时创建 .env，保留已有配置
test -f .env || cp .env.example .env
# 在本地 .env 填好 Neo4j 连接信息及 DeepSeek 密钥后启动
python -m uvicorn health_qa.main:app --host 127.0.0.1 --port 8000
```

应用源码和配置模板随仓库提供。启动问答前，请准备可访问的 Neo4j 知识库和获准使用的资料。文献检索的准备步骤见[本地文献检索](#本地文献检索)。打开[本地咨询首页](http://127.0.0.1:8000/)提交库中已有主题的问题，可以展开引用核对来源。脚本可用以下命令查看就绪状态和完整 JSON。单次问答无需会话标识。

```sh
curl -sS http://127.0.0.1:8000/health/ready
curl -sS http://127.0.0.1:8000/api/v1/qa -H 'Content-Type: application/json' -d '{"question":"高血压有哪些症状？"}'
```

`/health/ready` 仅探测 Neo4j。若就绪但问答仍报 503，分别核对模型凭据、连接及维护台依赖状态。

### Redis 短期记忆

服务默认连接 `redis://127.0.0.1:6379/0`。本机可以使用 Docker Desktop 启动专用 Redis 容器。已有容器可以直接启动。

```sh
docker volume create health-qa-redis-data
docker run -d --name health-qa-redis --restart unless-stopped \
  --mount type=volume,source=health-qa-redis-data,target=/data \
  -p 127.0.0.1:6379:6379 redis:7.4-alpine \
  redis-server --dir /data --save '' --appendonly yes --appendfsync always \
  --maxmemory 128mb --maxmemory-policy noeviction
```

可用 `REDIS_URL` 和 `REDIS_MEMORY_PREFIX` 指定连接和键前缀。新提问或答复写入会刷新短期记忆的 3 天闲置期限。每个会话最多保留 12 轮近期原文，受 12,000 字符总预算限制。Redis 通过数据卷上的 AOF 恢复未过期会话，重启期间经过的时间计入闲置期限。Redis 暂不可用时仍可提交完整问题。

### 内部账号与工作台

在项目根目录用维护命令创建需要的账号。下列用户名可替换，每条命令会提示输入并确认密码。

```sh
python scripts/accounts.py ops-staff administrator
python scripts/accounts.py support-staff maintainer
```

账号默认保存在 `storage/internal_accounts.sqlite3`，可用 `INTERNAL_ACCOUNTS_PATH` 指定其他位置。首页右上角的「后台登录」进入 [内部工作台登录](http://127.0.0.1:8000/login)，登录后按角色进入管理或维护页。服务启动时移除旧咨询人员账号，历史问答与已提交的反馈继续保存在原数据库中。当前按本机单进程运行，登录有效期为 8 小时，服务重启后需重新登录。

本机演示可在 `.env` 设置 `INTERNAL_DEMO_ACCOUNTS_ENABLED=true`。通过环回地址访问登录页时，管理和维护两个测试账号的按钮会显示在输入框下方，点击后填入账号和密码，再点击「登录」进入对应的工作台。测试密码在启动时随机生成。正式环境使用默认值 `false`。

打开 [岭康大健康循证智库](http://127.0.0.1:8000/) 即可免登录提问，也可在新咨询中选择亚健康或保健品相关示例。答复以专业、自然的大健康咨询口吻说明可核实的信息。点击引用编号可查看原文片段和 PDF 页码。答复底部的复制图标可直接复制正文，悬停操作栏可查看答复时间。点击省略号可反馈答案不准确，并选填留言。维护人员可在「答复反馈」查看对应问答。展开任一出处，可用「复制依据」复制该条来源和片段。

咨询页使用 `POST /api/v1/consult/sessions/{session_id}/stream` 接收 NDJSON 事件。模型处理、检索和审查期间显示进度，正文通过审查后分段显示，结束时附带可点击的出处。脚本可调用 `POST /api/v1/qa` 获取完整 JSON。

默认 Agent 可以结合当前咨询理解追问。例如先问「高血压有哪些症状？」，再问「那它怎么预防？」。点击「新咨询」开始独立会话，提交问题后可以在左侧列表重新打开。问答和出处按浏览器访客存入 `storage/consultations.sqlite3`。同一浏览器保留访客 Cookie 时可在刷新与重启后打开历史。清理站点数据或换浏览器后会从新的会话列表开始。可用 `CONSULTATION_DATABASE_PATH` 指定位置。近期 Redis 快照有效时，Agent 使用该会话的短期记忆继续追问。遇到待确认的产品候选，可以点击选项继续。点击 `[G1]` 可展开对应图谱依据。

`GET /health` 检查进程，`GET /health/ready` 检查 Neo4j 只读连接。维护账号可以在工作台查看 `GET /health/dependencies` 的 Redis 连通状态及其他依赖状态。Milvus Lite 和 DeepSeek 的 `not_checked` 表示尚无运行结果。

系统管理人员在 `/admin` 查看 PDF 和原文片段，上传 20 MB 以内的 PDF，提交入库任务，编辑资料显示名称、分类和来源，新增待审核 FAQ。目录默认读取 `data/`，编辑项写入 `storage/document_catalog.sqlite3`。可通过 `LITERATURE_DOCUMENTS_PATH` 和 `DOCUMENT_CATALOG_PATH` 配置路径。同名文件保留原件。两个角色都可启停资料，停用影响后续文献与派生 FAQ 的咨询检索。

维护台的「资料分析」展示 BM25 片段、FAQ 状态和最近入库任务。维护人员可建立文献索引、独立重建 BM25、运行检索回归，以及手工创建、生成、修订、发布或停用 FAQ。修订已发布 FAQ 会重新进入待审核。检索回归默认使用 `tests/fixtures/literature_retrieval_eval.json`，可通过 `LITERATURE_EVALUATION_PATH` 配置。

在「运行概览」可以刷新近期维护任务并展开任务详情，包括检索回归结果。「咨询页设置」管理通知和示例问题，「操作记录」可查看近期变更。「应用日志」显示当前服务进程最近的脱敏告警和错误。

要连接 Neo4j Desktop，启动其本地实例，将 `.env.example` 复制为 `.env`，填入该实例的账号和密码，然后重启 API。默认连接 `bolt://127.0.0.1:7687` 上的 `test` 数据库。尚未配置密码时，`/health/ready` 返回 HTTP 503 和 `neo4j_not_configured`。

系统管理人员可在 [知识图谱](http://127.0.0.1:8000/admin#graph) 按类型和名称查找实体，查看双向关联，编辑实体和关系，并查看最近的操作记录。删除实体前需要先解除其关联。配置 `NEO4J_ADMIN_USERNAME`、`NEO4J_ADMIN_PASSWORD` 为目标库单独授权的读写账号，重启 API 后可编辑。仅在使用本机 Neo4j Desktop 开发且已有账号具备写权限时，可设置 `NEO4J_ADMIN_USE_LOCAL_ACCOUNT=true` 复用该账号。生产部署应关闭本机复用，并为咨询连接使用只读账号。

无需登录，可在浏览器的 `/docs` 中打开 `POST /api/v1/qa`，提交形如 `{"question":"高血压有哪些症状？"}` 的请求。请将示例中的疾病名称换成库中实际存在的名称。返回的 `status` 为 `ok`、`clarification_required`、`insufficient_information`、`consultation_boundary` 或 `service_unavailable`。`clarification_required` 可包含待确认的产品名称，`consultation_boundary` 表示该请求触及个人诊疗等咨询边界。服务不可用对应 HTTP 503，空白提问对应 HTTP 422。

请求可以附带 UUID v4 格式的 `session_id`。脚本需保存并回送服务设置的访客 Cookie，才能继续同一咨询。同一会话内符合条件的固定图谱问答可以去重，并在成功后复用 60 秒。未传会话标识仍可以正常问答。

图谱可按疾病、症状、药品、检查、食品和厂商等对象查询。例如「心电图这项检查与哪些疾病有关？」从检查反查疾病。验证多跳时，可选库中已有的实体和关系，检查后一步查询是否沿用了前一步实际查到的对象，以及每步是否有可展开的出处。

### 厂商数据维护

在项目根目录的 Conda `test` 环境中预览原始数据的修复范围。使用 `--apply` 将结果同步到 `.env` 配置的 Neo4j 数据库。

```sh
python scripts/sync_producers.py /path/to/medical.json
python scripts/sync_producers.py /path/to/medical.json --apply
```

脚本处理原导入产生同名占位关系的药品。厂商候选关系附有 `medical.json` 原文，缺少线索的关系指向「资料不足」状态。脚本在同一事务内核对写入结果，可以重复执行。原始建图脚本也调用同一修复逻辑，运行前需在其 Python 环境中安装本项目。

## 本地文献检索

在 `test` 环境中执行。首次使用需要把 BAAI/bge-m3 官方模型权重和配置下载到 `models/bge-m3`。索引和检索时在本地运行模型。将下面的 `data/example.pdf` 和检索问句换成你获准使用的文献及对应问题。

```sh
python -m pip install -e '.[retrieval]'
hf download BAAI/bge-m3 pytorch_model.bin config.json config_sentence_transformers.json modules.json sentence_bert_config.json sentencepiece.bpe.model special_tokens_map.json tokenizer.json tokenizer_config.json 1_Pooling/config.json --revision 5617a9f61b028005a4858fdac845db406aefb181 --local-dir models/bge-m3
python scripts/literature.py index 'data/example.pdf'
python scripts/literature.py search '这项研究如何测量高血压患者的睡眠质量？'
```

Milvus Lite 的索引保存在 `storage/literature.db`。检索命中会显示原文片段、PDF 文件名、从 1 开始的 PDF 页码和余弦相似度。入库要求可可靠提取的文字层。PDF 按坐标识别单栏、双栏和跨栏区域，清理页眉、页脚、期刊版次及参考文献区。区域内每片最多 420 字符，保留 60 字符重叠；双栏之间独立切片。重复导入同一版 PDF 会更新相同片段。

### Agent 的混合文献检索

默认 Agent 的文献工具使用 BGE-M3 向量召回、SQLite FTS5 的 BM25 召回、加权 RRF 和本地交叉编码器重排。先准备重排模型并从已有向量库生成词法索引。 [BAAI 官方重排模型](https://huggingface.co/BAAI/bge-reranker-base)

```sh
hf download BAAI/bge-reranker-base config.json model.safetensors sentencepiece.bpe.model special_tokens_map.json tokenizer.json tokenizer_config.json --revision 2cfc18c9415c912f9d8155881c133215df768a70 --local-dir models/bge-reranker-base
python scripts/literature.py build-lexical
python scripts/literature.py search '这项研究如何测量高血压患者的睡眠质量？' --hybrid
python scripts/literature.py evaluate tests/fixtures/literature_retrieval_eval.json
```

默认词法数据库为 `storage/literature_lexical.sqlite3`。现有导入命令会同步重建该索引。重建或导入前先停止占用同一 Milvus Lite 索引的进程。检索参数使用 `LITERATURE_DENSE_WEIGHT`、`LITERATURE_LEXICAL_WEIGHT`、`LITERATURE_CANDIDATES_PER_ROUTE` 和 `LITERATURE_RERANK_POOL` 配置。任一路不可用时降级到可用召回。重排不可用时保留融合排名，Agent 提示部分查询能力不可用。

可选的后台预热默认关闭。在 `.env` 设置 `LITERATURE_PREWARM_ENABLED=true` 并重启，启用了新版 Agent 且配置模型的服务会在后台运行一次本地检索，提前加载向量模型、索引和重排器。预热不调用 DeepSeek。预热还在运行时可以访问咨询页，提前到达的文献首问可能等待共享检索资源。预热失败后，普通文献请求仍可正常尝试按需加载。

可用 `python scripts/literature.py index-dir data` 批量导入目录中的 PDF。命令按文件内容去除完全相同的副本，并跳过索引中已有的片段。读取失败的文件会列出，其他可读取的 PDF 会继续处理。

更改 PDF 提取或切片规则后，使用 `--database` 和 `--lexical` 指向空的目标路径，从原 PDF 全量重建两套索引。核对文件和检索结果后，应在服务停机期间一起替换两套索引，并复核现有 FAQ 的片段引用。

也可以在 FastAPI 的 `/docs` 中调用 `POST /api/v1/qa`，提交 `{"question":"这项研究如何测量高血压患者的睡眠质量？"}`。单次文献工具查询最多返回 3 个片段。API 的 `sources` 返回文件名、PDF 页码、原文及可用的向量、融合与重排分数。服务首次收到文献查询时加载本地模型。需要重新索引时，先停止占用该 Milvus Lite 数据库的 API 进程。

## 旧版问答与回滚

显式使用 `QA_AGENT_ENABLED=false` 重启后，以下旧版规则和降级流程适用。

问答入口使用 LangGraph 编排。明确的文献请求进入 Milvus Lite 检索，例如「有没有关于高血压患者睡眠质量的研究？」。疾病与症状问答走 Neo4j 查询。第一版路由使用固定规则，在应用层编排两个查询能力。

输入「你好」直接得到回复。只输入疾病名时默认查简介，只输入症状名时默认查关联疾病。同名条目优先按疾病查。开放式健康问题可以直接提问，例如「最近总感觉身体不舒服，应该注意什么？」会自动检索文献；依据不足时会明确提示。

在本地 `.env` 配置 `DEEPSEEK_API_KEY` 并重启 API 后，文献检索命中时会把问题和最多 3 段原文发送至 DeepSeek，默认模型为 `deepseek-flash`。回答中的 `[1]` 对应 `sources` 的第一项，文件名和页码由本地索引返回。模型不可用时可以继续查看原文片段。配置项 `DEEPSEEK_MODEL` 可覆盖默认型号。

DeepSeek 生成摘要草稿后，再用一次请求逐条核查陈述是否得到引用片段支持。程序在本地检查核查返回的引文确实出现在对应片段中。通过核查的陈述才出现在摘要中。如果没有陈述通过，接口提示依据不足并返回原文片段。摘要或核查服务出错时，接口保留原文片段供查看。

一条请求可以包含两种查询，用问号或分号分开。例如「高血压有哪些症状？另外，查文献：这项研究如何测量高血压患者的睡眠质量？」。LangGraph 分别执行图谱查询和文献检索，回答用「知识图谱」和「文献」标明来源。一路不可用或没有足够信息时，另一路的结果仍会返回。文献引用继续对应 `sources` 中的原文和页码。

需要让后一次查询使用前一次结果时，可以问「先查头晕目眩对应哪些疾病？再查这些疾病与睡眠质量有关的研究」。系统先从图谱读取症状关联，最多取前 3 个按名称排序的候选疾病检索文献，并在回答中列出实际使用的候选名称。图谱不可用或没有候选时，会说明为何无法继续这条依赖查询。

图谱单独查询遇到服务故障时，会尝试改查文献。文献不可用或依据不足，而问题也符合固定图谱问法时，会尝试图谱查询。摘要或依据检查失败时，已检索到的原文及页码仍可查看。


## 验证与文档维护

在激活的项目环境运行 `python -m unittest discover -s tests/unit -q`。端到端验证需另行配置实际依赖与测试资料，并覆盖角色权限、引用准确性、依赖故障和高风险咨询边界。记录样本、运行条件和实际结果。

公开可读的项目介绍维护在 [公开项目说明](docs/public/README.md)。完整需求、内部验收、测试输出和原文资料由本地工作区保管。
