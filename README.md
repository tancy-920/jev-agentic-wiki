# Wiki · 从一个问题读到论文原文

**为什么 GQA 能省显存，分页缓存又解决了什么问题？** 在 Wiki 里，先读一条带出处的回答，再顺着关联图谱打开相关词条。也可以在安卓手机上导入自己的 PDF，逐页核对原文，把整理好的关系笔记留在本机。

[**在线体验**](https://tancy-920.github.io/jev-agentic-wiki/#examples) · [**下载安卓 1.0.8**](https://github.com/tancy-920/jev-agentic-wiki/releases/download/android-v1.0.8/Wiki-1.0.8-personal.apk) · [校验与更新说明](https://github.com/tancy-920/jev-agentic-wiki/releases/tag/android-v1.0.8) · [配置模型](#model-setup) · [下载与安装](#downloads)

Wiki is a local-first reading assistant for desktop and Android. Follow a question from an answer to its sources, explore 36 linked Transformer articles, or turn selected PDF passages into notes you can verify and edit.

## 先试一题 · 20 秒演示

[![从 KV Cache 显存优化示例打开引文，进入增量解码词条，沿着关联图谱读到 GQA](showcase/wiki-tour.gif)](https://tancy-920.github.io/jev-agentic-wiki/#examples)

1. 打开[示例问题](https://tancy-920.github.io/jev-agentic-wiki/#examples)，点 **KV Cache 显存优化**。示例回放无需安装或填写密钥。
2. 展开 **引用与完整词条**，切换参考资料，核对回答中关于缓存容量的解释。
3. 在 **继续探索相关 Wiki** 中点 **KV Cache 增量解码**，再点图谱里的 **GQA 分组查询注意力**。也可以从[知识探索](https://tancy-920.github.io/jev-agentic-wiki/#wiki)直接搜索 GQA。

The browser demo replays ten recorded questions. It makes no model requests. For new questions, use the local desktop app or Android with your own provider.

## 安卓上手 · 从 PDF 到原文

| 打开资料 | 查看本机结构图 | 对照重新解析的结果 |
| :---: | :---: | :---: |
| ![安卓资料详情和原件书签入口](showcase/android-document.png) | ![结构图按页分支及定位原文入口](showcase/android-outline.png) | ![同一份 PDF 的两页均核对一致](showcase/android-compare.png) |

*Android 15 模拟器实拍，使用 Wiki 1.0.8 签名包和两页测试 PDF。图中的本机结构图无需模型。*

- **离线阅读**　安装后进入 **资料库 → 导入**，选择 PDF，打开 **查看本机结构图**。展开分支，点 **定位原文** 可以回到对应段落。
- **核对版本**　点 **重新解析 PDF**，按页检查差异。有变化时可另存为新版本。旧图谱、书签和引文仍关联原条目，请保留它。
- **整理关系笔记**　[配置模型](#model-setup) 后，点 **生成关系笔记**。只确认允许交给服务商的选段，逐条核对引文、修订后再保存。

## Downloads

- **在线体验**：[打开网页演示](https://tancy-920.github.io/jev-agentic-wiki/#examples)。无需安装或 API 密钥，可回放已录制的问题，不能生成新答案。
- **Android**：[下载 Wiki 1.0.8 APK](https://github.com/tancy-920/jev-agentic-wiki/releases/download/android-v1.0.8/Wiki-1.0.8-personal.apk)，支持 Android 10 及以上的 64 位设备。版本说明和 SHA-256 校验文件见 [Android 发布页](https://github.com/tancy-920/jev-agentic-wiki/releases/tag/android-v1.0.8)。
- **Windows / macOS / Linux**：按[桌面安装指南](#desktop-setup)克隆 `main` 分支，用 Python 3.11 或更高版本启动；这不是 `.exe` 安装包。另有[包含新版模型配置界面的桌面指南（固定修订）](https://github.com/tancy-920/jev-agentic-wiki/blob/553b6ed7ceada8860d17b1ffd17e1de1a75401b2/README.md#desktop-setup)。

> Android 1.0.8 发布页的 `Source code (zip)` 和 `Source code (tar.gz)` 是旧标签的源码快照，不是 APK、不含 Android 工程，也不含较新的桌面模型配置界面。要在电脑上使用，请走上面的桌面安装入口。

## Model setup

### Android · 安卓应用

Install the signed APK on a 64-bit ARM or x86 device. Open **设置 → 对话模型 → 切换模型或添加其他服务 → ＋ 添加服务**. Enter the provider name, trusted HTTPS base URL, protocol, model ID and your own API key. Tap **保存服务**, then select the model. Keys are encrypted on the device. Never enter a different provider’s key in the preset service.

Install the APK from [Downloads](#downloads), not an auto-generated source archive.

### Desktop · 电脑端研究对话

Complete the [local setup](#desktop-setup) first, including the original snapshots for live questions. Start the local app with the command below.

```bash
python -m streamlit run frontend/app.py --server.address 127.0.0.1
```

Open **研究对话 → 开始对话 → 使用自己的模型接口**. Enter the HTTPS base URL, model ID and key. Check the destination and request limit before clicking **授权并开始**. The key is used for this local backend session only. The provider address and model ID appear in local records. Use **结束本次 API 授权** to close the session before switching providers. Closing a browser tab alone does not end it.

| Protocol | Example base URL | Request path |
| --- | --- | --- |
| Chat Completions | `https://api.example.com/v1` | `/v1/chat/completions` |
| Responses | `https://api.example.com/v1` | `/v1/responses` |
| Messages | `https://api.example.com` | `/v1/messages` |

Replace the example host with your provider’s address. The model must support the requested structured output. Compatibility varies by provider. The desktop research setting does not configure the separate Task Workbench or GitHub Pages demo.

**Privacy.** No API credit is included. Online requests can send your questions and authorized context to the provider and incur charges. Use a trusted private computer. Never put a key in the URL, model name, GitHub issues or screenshots. Desktop and Android use independent settings.

## Explore the Transformer Wiki

The current Wiki contains 36 complete Markdown articles and 141 directed topic links. The frozen research corpus is described separately below. Topics include

- **Model architecture and training:** Transformer, BERT, T5, encoders and decoders, self-attention and cross-attention, causal masking, MLM and the forward computation flow.
- **Core components:** residual connections, LayerNorm, RMSNorm, BatchNorm, GELU, GLU/SwiGLU, embeddings, and BPE, SentencePiece and WordPiece tokenization.
- **Positional encoding:** RoPE/RoFormer, ALiBi and position representations.
- **Efficient inference and serving:** FlashAttention/FlashAttention-2, MQA/GQA, KV Cache, PagedAttention, continuous batching and Prefill/Decode.
- **Implementation and measurement:** official PyTorch, Hugging Face Transformers and Tensor2Tensor implementations, plus mygpt code and performance experiments.

Representative papers include *Attention Is All You Need*, *BERT*, *Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer*, *RoFormer*, *FlashAttention*, *GQA* and *Efficient Memory Management for Large Language Model Serving with PagedAttention*. Click the static demo below to search and browse Wiki articles, inspect source information, follow related topics and explore ten recorded example questions. No installation or local deployment is required.

[Try it — no installation required](https://tancy-920.github.io/jev-agentic-wiki/) · [Reproduction guide](experiments/wiki_graph_value/README.md) · [MIT License](LICENSE) · [Publication contents](PUBLICATION.md)

## Local workspaces

- **Task Workbench** organizes diagram tasks with source previews, saved results and desktop/mobile SVG views.
- **Knowledge Wiki** provides a dedicated conversation entry and links to the complete articles.
- **Personal Graph** imports local material for review, saves confirmed graphs and exports them to PDF. Automatic recognition requires the appropriate local importer.

Install the workspace dependencies with `python -m pip install -e ".[agent,workspace]"`. Then restore the verified originals using the instructions below and run:

```bash
python scripts/run_task_workspace.py --diagram-pilot --with-personal-graph
```

Open the complete loopback URL printed in the terminal. To enable the full-article browser linked from the workspaces, run this in a second terminal:

```bash
python -m streamlit run frontend/app.py --server.address 127.0.0.1 --server.port 8502 --server.baseUrlPath jev-wiki
```

This release includes the workspace code and marked offline rehearsals. Live workspace model access requires a separately configured gateway and approved local setup. GitHub Pages hosts the static Wiki demo.

### StartLux-powered JEV decisions

JEV is the Task Workbench decision layer. Its first-step routing has been tested with [StartLux Decision](https://github.com/StartLuxLabs/StartLux-Decision), using the hosted model `startlux-decision-27b-autothink`.

When the local host supplies an authorized StartLux decision adapter, the Workbench can route a public request to flow-diagram preparation, comparison-diagram preparation, or the full planner. The host checks the returned scores, honors the user's requested scope, and sends uncertain requests to the full planner. Source selection, diagram generation, and verification use the existing Workbench tools.

The standard launcher runs the full planner unless the JEV adapter is configured by the host. Live routing has been tested on development prompts. End-to-end delivery and latency for the new route are still under evaluation.

## Results at a glance

The table highlights measured benefits from two experiments. Scope and other comparison results are discussed in Limitations below.

| Experiment | Baseline → modified system | Measured effect | Data |
|---|---|---|---|
| A · Answer coverage | Original-document RAG → complete-article Wiki | Mean per-question coverage **66.67% → 76.67%** (+10 percentage points), six development questions | [JSON](experiments/wiki_graph_value/results/bench_wiki_vs_rag.json) |
| A · Integration questions | Same comparison, four-question subset | **75% → 90%** coverage (+15 pp) | Same JSON |
| A · Generation input | Same six paired questions | Mean paired input-token reduction **59.89%** | Same JSON, per-question usage |
| A · Warm local retrieval | Dense + BM25 + reranker → article matching | Per-question median **539–689 ms → 1.45–1.84 ms** | [30 samples per arm/question](experiments/wiki_graph_value/data/retrieval/) |
| B · Concept exploration | Wiki keyword recommendations → Wiki + Graph RAG | Target-topic coverage in six recommendations **24% → 52%** (+28 pp) | [JSON](experiments/wiki_graph_value/results/bench_graph_navigation.json) |

Coverage is calculated from evaluation items for each question, then averaged. Input-token reduction is calculated for paired questions. Warm retrieval timing measures the local retrieval stage. Headline results are traceable to committed JSON, archived answers and scoring rules. See Limitations for experimental scope and applicable conditions.

## Purpose

The primary contribution is an inspectable evidence trail for two different roles:

- **Wiki as answer context:** retrieve coherent, complete knowledge units instead of assembling isolated original-document chunks.
- **Lightweight Graph RAG as knowledge navigation:** suggest related articles from a starting concept, especially when a reader has not yet formulated a detailed query.

The published Wiki and Graph RAG experiments evaluate evidence organization and navigation. The Task Workbench has a separate JEV decision step for routing diagram requests.

## System and setup

```text
Original sources ── offline curation ── 36 complete Markdown Wiki articles
                                         │ titles, aliases, article content
                                         ▼
Question ── lightweight article matching ── complete articles ── LLM answer
                                         │
                                         └── 141 directed related-topic links
                                             └── reading/navigation suggestions

Separate RAG baseline:
Question ── dense + BM25 ── fusion + cross-encoder ── original chunks ── LLM
```

The ordinary Wiki path bypasses dense chunk retrieval, BM25 and cross-encoder reranking. This project's lightweight Graph RAG organizes complete articles through `related` links, uses article matching to provide answer context, and provides reading navigation through directed links and multi-hop paths.

The frozen corpus contains 56 source records and 1,145 chunks, plus 35 complete Wiki articles. Experiment A shares source provenance, neutral plans, DeepSeek Flash/none, temperature 0, a 2,048-token output cap and a 24,000-character evidence cap. Evidence organization and retrieval are the tested changes.

Experiment B runs entirely offline on eight tasks with six distinct entry queries. Both arms have six recommendation slots; the graph arm preserves the first three keyword recommendations, then prioritizes related nodes within three hops. Reference targets are used for scoring, never ranking. After excluding the opened starting concept, there are 25 target occurrences; the counting unit is a target occurrence.

## A — Complete Wiki articles versus original-document RAG

| Question | Original RAG supported items | Wiki supported items | Input tokens: RAG → Wiki |
|---|---:|---:|---:|
| N01 | 4/4 | 4/4 | 7,306 → 1,838 |
| N02 | 4/4 | 4/4 | 7,232 → 3,260 |
| N03 | 3/5 | 4/5 | 6,691 → 3,679 |
| N04 | 0/4 | 0/4 | 8,071 → 3,467 |
| N05 | 4/4 | 4/4 | 7,046 → 1,998 |
| N06 | 2/5 | 4/5 | 8,259 → 3,647 |

Coverage is averaged over questions, rather than pooling all items. Token reduction is the mean of `(RAG input − Wiki input) / RAG input` for each pair. Exact questions, responses, quotes, source evidence and scoring records are included in the [experiment data](experiments/wiki_graph_value/data/).

The frozen study used 18 physical requests across planning, generation and product checks. The published fixed-context generation subset has 14 slots and 13 distinct request contracts. Identical requests were reused and are not independent observations. Token usage follows the corresponding physical request, including replayed slots. Unknown monetary cost is `null`.

## B — Lightweight Graph RAG for topic navigation

| Query condition | Keyword-only hits | Graph-assisted hits | Interpretation |
|---|---:|---:|---|
| Starting title and aliases | 6/25 (24%) | 13/25 (52%) | Graph links expand discovery from a sparse entry point |
| Starting title, permuted graph | — | 6/25 (24%) | One fixed topology-preserving semantic permutation; diagnostic only |

For entry exploration, five tasks improve and three tie. With no edges, the graph implementation falls back exactly to keyword-only recommendations. Three-hop graph reachability is 766/1,190 ordered distinct-node pairs (64.37%), describing the structural coverage of the topic network.

Lightweight Graph RAG supports further reading from a starting concept: readers can follow related links to discover relevant knowledge and combine this with keyword search to build an understanding of a topic.

## Reproduce the experiments

Python 3.11 or newer. No API key or third-party Python package is needed for the default reproduction:

```bash
python -S experiments/wiki_graph_value/reproduce.py
python -S experiments/wiki_graph_value/benchmark_retrieval.py --check-inputs
python -S -m unittest discover -s experiments/wiki_graph_value/tests -v
```

This checks file hashes, recomputes archived coverage/token/timing metrics, and reruns navigation rankings, paths, empty-graph and permutation controls. Reproduction uses frozen inputs, scoring records and experimental rules. Outputs are written to an ignored `outputs/` directory.

To rebuild local embeddings and reranking from the published text, follow the [retrieval reproduction instructions](experiments/wiki_graph_value/README.md#rebuild-retrieval-without-an-llm-api). To rerun fixed-context generation, follow the explicit [paid benchmark-live instructions](experiments/wiki_graph_value/README.md#optional-paid-generation-rerun). You supply your own DeepSeek key and finite request cap; new answers require fresh source and scoring checks. Provider updates can change outputs even at temperature 0.

## Try the application

[Open the static demo](https://tancy-920.github.io/jev-agentic-wiki/) to use Wiki search, article navigation, formulas and ten example questions directly in your browser. No installation, local deployment or API key is required. Accessing the webpage requires an internet connection; browsing makes no model API calls. The static demo does not generate answers to new questions. The interface and knowledge content are currently in Chinese; this README documents the experiments in English.

### Desktop setup

Use Python 3.11 or later and Git. To try the recorded questions locally, run the commands below in a terminal.

```bash
git clone https://github.com/tancy-920/jev-agentic-wiki.git
cd jev-agentic-wiki
python -m venv .venv
```

Activate the environment with `.venv\Scripts\Activate.ps1` in Windows PowerShell or `source .venv/bin/activate` on macOS and Linux. Then run the following commands from the project folder.

```bash
python -m pip install -e ".[agent,workspace]"
python -m streamlit run frontend/app.py --server.address 127.0.0.1
```

Visit [离线模拟](http://127.0.0.1:8501/?mode=simulate) to check the installation. This mode needs no API key, original snapshots or neural weights. Stop the local server with Ctrl+C before preparing the source files.

For **new live questions**, restore the original source snapshots listed in the published corpus catalog. They are not bundled as downloaded PDFs. Preserve the listed filenames and SHA256 values in a local snapshot directory, then run:

```bash
python scripts/prepare_local_workspace.py --list-snapshots
python scripts/prepare_local_workspace.py --snapshots /path/to/verified/snapshots
```

The helper validates every original snapshot and the published normalized spans before installing the local corpus. An unavailable or changed original is an explicit setup failure; it is not silently accepted.

**Restore the 16 mygpt snapshots from a pinned revision.** In the [source catalog](experiments/wiki_graph_value/data/corpus/sources.jsonl), use the path after `/mygpt/` in each mygpt origin to find the file at [mygpt revision `eb6a502`](https://github.com/tancy-920/mygpt/tree/eb6a5021ef8e647a6b263aa04ad11cf806bc491b), not on the current default branch. Copy the Git blob bytes of `README.md`, `model.py`, `paged_kv.py`, `train.py`, `sample.py`, `bench.py`, and `requirements.txt` unchanged. For the nine catalogued `results/*.json` files only, convert line endings to CRLF in the snapshot copies; do not reformat the JSON. In the snapshot directory, keep each catalog `snapshot` basename exactly as written (including repeated extensions) and compare its SHA-256 to `snapshot_sha256`.

**Restore the 16 raw-GitHub snapshots.** For each catalog row whose `origin` starts with `https://raw.githubusercontent.com/`, download that exact versioned URL as bytes. The files come from Hugging Face Transformers, PyTorch, Tensor2Tensor and TensorFlow. Save each under its catalog `snapshot` basename in the snapshot directory, not its upstream filename. Verify the result against `snapshot_sha256`. On Windows, use a binary download (for example, `curl.exe --fail --location --output <snapshot-name> <origin-url>`), then `Get-FileHash -Algorithm SHA256 <snapshot-name>`. Do not convert line endings for these 16 files; their original Git blob bytes match the published digests.

Together these two verified recipes cover 32 of the 56 catalogued originals. Live mode still needs the other 24 (19 PDFs and five curated excerpt JSON files); the excerpt snapshots are not raw downloads of the linked pages. A partial restore is not a complete live installation. Once you have the full set, use `python scripts/prepare_local_workspace.py --snapshots /path/to/verified/snapshots --check-only` to verify without installing them.

Restart Streamlit with the same command. Use the [session form](#model-setup) or turn off **使用自己的模型接口** to use the existing file configuration. For the default file configuration, copy `.env.example` to `.env.local` and set your own `DEEPSEEK_API_KEY`. In the live UI, explicitly authorize a bounded session (20 or 40 physical requests) before sending a question. Selecting the interface or setting a key alone does not enable model calls. Optional automatic answer depth additionally requires your own JEV credentials and explicit transmission permission. Failures consume the request budget; transport retries are disabled. The inherited weekday Beijing-time 09:00–12:00 and 14:00–18:00 request restrictions remain in effect.

The Wiki path does not need neural retrieval weights. The source-RAG option additionally needs the pinned embedding/reranking models. Install the experiment's `requirements-retrieval.txt` and cache its two pinned models, then run `python scripts/prepare_local_workspace.py --build-source-index --device cpu` (or `cuda`). This builds a new index and rebinds the current local article manifest to its descriptor; it never rewrites the frozen experimental artifact. New local indexes/timings are not historical benchmark runs. Never commit `.env.local`, session authorization files, generated indexes or weights.

The live application's **conversation memory** panel lets you inspect and clear remembered user conditions, corrections and unresolved questions. Recent context is bounded to 32 turns, with up to six relevant messages per request; a separate bounded task memory retains attributed user wording beyond that window. Previous answers and memory are not technical evidence. Clearing context prevents future reuse, including after a controlled backend restart; it does not delete chat displays or reproducibility receipts.

You can explicitly save communication preferences (detail, explanation order, follow-up questions and encouragement) for later local sessions. These choices are stored in ignored `.local/chat-preferences.json`, shared by this local workspace rather than a user account. They are not inferred personal profiles. View, change or clear them in the same panel. A current instruction overrides older preferences. **Temporary conversation** skips reading and accumulating conversation/task memory and saved preferences; API receipts and displayed messages are still retained. Memory management itself makes no model requests. No cross-device synchronization or automatic free-text long-term memory is provided.

## Build the static demo

Node.js 22 and Python 3.11+:

```bash
npm --prefix hosted-demo ci --ignore-scripts
python scripts/build_static_demo.py
python scripts/build_static_demo.py --check
python -m http.server 8510 --directory hosted-demo/dist
```

The static export shares example selection and answer formatting with the local UI. Source changes require a rebuild and redeployment. Editing local files does not automatically change the published site.

## Repository layout

```text
experiments/wiki_graph_value/  Frozen JSON, inputs, scoring records, standalone reproduction
src/jev_rag/                   Local orchestration, Wiki, retrieval and provider adapters
frontend/                     Streamlit application and recorded demo fixtures
knowledge/llm_wiki/            Current complete articles and topic links
hosted-demo/assets/            Static UI source, local fonts and dependency licenses
scripts/                      Curated build, restore and live-session entrypoints
configs/                      Current application and baseline configuration
PUBLICATION.md                Included files, exclusions and publication boundaries
```

## Limitations

- Current results come from six QA development questions and eight navigation tasks. The navigation tasks contain six distinct entry queries, and two tasks share the same entry and targets. The sample is small; the effects need further testing on a broader range of independent tasks.
- Answer quality still has room for improvement: both arms failed to locate the required actual function body in N04, and the N06 Wiki answer made an unsupported converse inference about memory reduction. The complete quality/efficiency acceptance condition has not yet been met. Per-question data and failure records are preserved in the [experiment data](experiments/wiki_graph_value/data/).
- The current benefit of lightweight Graph RAG is concentrated in concept-entry exploration. For complete-question search, target coverage fell from 96% to 84%, showing that related-topic recommendations need to be coordinated with direct matching. Historical QA comparisons have not established stable overall gains; the [historical experiment records](experiments/wiki_graph_value/data/history/) remain available. The current implementation centers on navigation through article links.
- Warm retrieval timing is hardware-dependent and excludes cold loading and model generation. Wiki authoring/maintenance cost, full end-to-end latency and monetary savings were not measured. Actual-user completion time and click efficiency also remain to be tested.
- Default offline results are recalculations over frozen records. New retrieval runs may change rankings across devices; provider updates may change generated outputs and scores, even at temperature 0.

## License

The project's own code and documentation are available under the [MIT License](LICENSE), allowing use, modification and distribution subject to the terms in the license file.

Third-party papers, documentation excerpts, code, fonts and dependencies retain their respective copyrights and licenses. The MIT License does not change ownership or rights in those materials. Downloaded original PDFs and model weights are excluded from the release.
