# 视频比对数据基础服务

这个项目把视频拆成可用于比对的基础数据，并与预先入库的参考视频查重。抽取口径参考飞书文章《小说/视频在视频库比对查重》的视频查重章节。

- FFmpeg/FFprobe：读取媒体元数据，默认每秒抽取 1 帧画面。
- 画面：记录精确 MD5、64 位 dHash 和水平镜像 dHash。JPEG 可按配置保留。配置 Milvus 和模型后可索引视觉向量。
- 独立分析命令可提取 16 kHz 单声道音频和内嵌字幕，并按 30 秒窗口、17 秒步长汇总字幕。
- 可追溯性：输出文件 SHA-256、模型/工具配置、覆盖率、警告、耗时和相对产物路径，支持按文件版本与模型版本做增量重建。

工作台的查重和入库只抽取画面。工作台可使用 MySQL、S3 兼容对象存储和 Milvus，也可以单机使用 SQLite 和本地媒体。配置 Milvus 后，dHash、SSCD 和 ISC21 通过各自的索引召回画面，服务根据匹配帧的时间戳确认片段。完全相同的文件使用 SHA-256 判定。上面的音频和文字抽取可通过独立的 `video-data analyze` 命令使用。

## 命令行字幕和对白工具

- 当前版本索引带起止时间的内嵌字幕。通过 OpenCC 统一简繁用于搜索，证据展示原文。
- SQLite FTS5 使用字符三元组找字面接近的片段，并存放原文与起止时间。本地 `BAAI/bge-small-zh-v1.5` 把每段对白编码为 512 维 FP32 向量。Milvus 在独立的 BGE 集合中使用 HNSW 和余弦相似度召回对白，再按片段键关联 SQLite 中的原文与时间。匹配的对白按双方的时间顺序和时间偏移分组，弱语义单句不会独立成为片段命中。
- 安装 `pip install -e '.[api,bge,milvus]'`，设置官方模型目录 `BGE_MODEL_DIR` 和 Milvus 地址 `MILVUS_URI`。可通过 `TEXT_INDEX_PATH` 指定 SQLite 索引路径，`BGE_MIN_SCORE` 的初始值为 0.73。只配置 `TEXT_INDEX_PATH` 会运行 FTS5。11434 使用 `data/video-dialogue.sqlite3`。
- `video-data index-text` 可索引已有分集的历史文本。旧 SQLite 向量在 Milvus 确认可读后才清理，迁移可重跑。Milvus 暂不可用时仍可进行字面检索。
- MySQL 文字索引使用 `FULLTEXT … WITH PARSER ngram`，查询和 FTS5 共用三字符查询词及字面复核规则。使用 `video-data compare-text <任务ID> <任务ID>` 可在已有文本数据的待检任务上比较候选、字面复核命中、最终证据和双方时间。此命令共用同一次 Milvus BGE 检索，并保留工作台原有报告。

## 连接配置

初次配置时，在项目根目录执行 `cp config.example.yaml config.yaml`，再编辑 `config.yaml`。`config.yaml` 由 Git 忽略，也可设置 `VIDEO_DATA_CONFIG` 指向其他文件。API 和 CLI 在启动时读取。填写的字段优先，`null` 继续从现有环境变量取值。密码和 Milvus token 建议继续用环境变量提供。S3 仍沿用原来的环境变量。容器启动时从只读挂载的配置文件读取，容器内的连接地址使用对应服务名或可访问地址。

MySQL 也支持单行 DSN，例如 `dsn: "video_app:demo_password@tcp(127.0.0.1:3306)/ai_video?charset=utf8mb4"`，放在 `mysql:` 下。DSN 和分字段同时填写时，分字段的非空值优先。服务启动前需要建好数据库，推荐使用 `utf8mb4` 和 InnoDB。业务表、视图和 ngram 索引由应用初始化。

Milvus 的 `uri` 接受 `http://host:19530` 或 `host:19530`。鉴权可填写 `milvus.token`，也可同时填写 `milvus.user` 和 `milvus.password`。同时填写时以 `token` 为准。

```yaml
mysql:
  host: 127.0.0.1
  port: 13306
  database: video_compare
  user: video_app
  password: null
milvus:
  uri: "http://127.0.0.1:19530"
  database: default
  token: null
  collection_prefix: vvv
text_search:
  lexical_mode: shadow
```

### OCR 和 ASR 发布开关

工作台和 API 始终按纯视觉模式运行。独立命令行工具也默认关闭 OCR 与 ASR，文字检索只使用内嵌字幕。下方识别设置适用于在 `src/video_compare_data/config.py` 中开启对应发布开关后的独立命令行工具。

### 阿里云百炼 OCR

把以下配置合并到 `config.yaml`，将 Base URL 替换为百炼控制台提供的 OpenAI 兼容地址。

```yaml
ocr:
  backend: bailian
  base_url: "https://WORKSPACE_ID.cn-beijing.maas.aliyuncs.com/compatible-mode/v1"
  model: qwen3.5-ocr
  api_key: "YOUR_DASHSCOPE_API_KEY"
```

在同一文件的 `ocr.api_key` 填写对应地域和工作空间的 API Key。服务启动时读取，修改后重启服务。填写真实密钥后请限制文件读取权限，并避免将配置提交到版本库。

启用后，服务将每张 OCR 抽帧单独发送到百炼，按原帧时间戳保存返回文字。该接口的文本结果将置信度和文字框留空。API 请求失败时会记录 OCR 状态和警告，其他抽取阶段继续执行。macOS 可配置 `vision` 使用本地 Apple Vision。

### 字幕区域与重配乐对白

独立分析命令支持 `--ocr-region`、`--ocr-light-text` 和 `--separate-bgm`。字幕区域使用原画面左上角为原点，按 `x,y,宽,高` 的比例填写。

使用 `--ocr-region auto` 可用本地 Apple Vision 从全片分散的最多 12 张画面抽帧中定位字幕。检测到稳定位置后只识别带边距的字幕带，并沿用普通 OCR 的抽帧间隔。检测不出稳定位置时回退到全帧。`manifest.json` 中的 `timings.ocr_region_detect_s`、`timings.ocr_recognize_s`、`ocr.region`、`ocr.fallback_reason` 和 `ocr.recognition_frame_count` 可用于对比。

```yaml
ocr:
  region: "0.08,0.68,0.84,0.25"
  scan_interval_s: 0.5
  light_text: false
asr:
  separate_bgm: false
  auto_bgm: true
  bgm_model_dir: "data/models/sherpa-onnx-zipformer-small-audio-tagging-2024-04-15"
  separation_model: "data/models/UVR-MDX-NET-Inst_HQ_4.onnx"
```

有字幕区域时先从原尺寸帧裁剪，再缩放。OpenCV 比较相邻字幕区域，对画面相近的帧复用 OCR，并定期重新识别。Vision 将选中的帧分批后交给最多 8 个原生进程，按原帧顺序合并结果。API 进程内的任务共享此并发限制。默认裁剪帧置信度阈值为 30%，全帧为 35%。`light_text` 用于白色或低饱和浅色字，深色字幕使用原图。

通过 `pip install -e '.[media-enhance]'` 安装 OpenCV 和 sherpa-onnx。独立分析启用 `asr.auto_bgm` 时，仅在需要 ASR 的视频上对 16 kHz 音轨做自动判定。将 [Zipformer small 的 INT8 模型和标签](https://huggingface.co/k2-fsa/sherpa-onnx-zipformer-small-audio-tagging-2024-04-15/tree/main) 放在 `asr.bgm_model_dir`。命中持续的音乐和对白重叠才运行 [Inst_HQ_4 分离模型](https://github.com/k2-fsa/sherpa-onnx/releases/tag/source-separation-models)。使用 `--separate-bgm` 时强制分离，使用 `--no-separate-bgm` 时直接使用原声。判定或分离失败时回退到已校准的原声。报告分别记录 `bgm_detection_s`、`bgm_separation_s` 和 `asr_s`。

## MySQL、对象存储与回放

- MySQL 以自增主键记录作品、分集、媒体资产、查重任务和命中。现有 API 使用公开任务 ID。每条命中关联两份具体媒体版本，保存双方的毫秒时间范围、评分和证据。
- 原片写入 S3 兼容对象存储。媒体资产记录桶、不可变对象键、可用的版本 ID、媒体信息和稳定播放路径。流程中的原片暂存用于抽取，抽取和存储成功后会清理暂存文件。抽取清单和抽帧供复核与回填。
- 双屏弹窗在打开后才加载原视频。播放器按 `#t=开始,结束` 和各媒体的起止时间控制播放。服务用 HTTP Range 转发对象数据。浏览器无法解码原片时，按需用 FFmpeg 生成兼容片段。
- 使用 `pip install -e '.[api,milvus,sscd,storage]'`。设置 `MYSQL_DATABASE`、`MYSQL_HOST`、`MYSQL_PORT`、`MYSQL_USER`、`MYSQL_PASSWORD`、`S3_MEDIA_BUCKET` 和 S3 凭据。私有 S3 兼容服务另设 `S3_ENDPOINT_URL`。迁移时先等待旧任务完成，再用同样的环境执行 `video-data migrate-storage`。该命令复制原数据并保留旧文件和公开 ID。随后执行 `video-data index-visual` 回填参考画面。

本机 11434 部署使用 MySQL 8.4、RustFS 1.0.7 和 Milvus 2.6.27，三个存储服务都仅通过回环地址访问。服务启动脚本在 `data/run/start-video-data.sh`，本机凭据保存在权限受限的 `data/run/storage.env`。

### 离线建库与 M3U8 回放

使用目标参考库的连接配置执行 `video-data import-reference-streams <元数据.csv>`。命令按 CSV 中的 `短剧ID` 和 `分集JSON[].sort` 保存 `m3u8_url`，可重复执行，也可在分析分集前执行。带来源短剧 ID 的本地参考分集登记入库后即自动关联。

入库时仍从移动硬盘读取 MP4。已经关联 M3U8 的分集在线播放时优先使用 HLS。查重取帧、兼容播放和下载可按需读取同一 M3U8。下载包和兼容播放的临时 MP4 随请求结束清理。分集的原片路径供离线处理使用，离线补建画面索引可执行 `video-data index-visual --offline-media`。抽取清单及各检索索引仍由现有目录和连接配置管理。

ISC21 使用 MPS 补建时，可在 `index-visual` 加上 `--fuse-isc21-mps`，融合卷积与批归一化以缩短推理时间。此选项默认关闭，开启后向量可能出现微小的 FP32 舍入差异。

已有 dHash 和 SSCD 索引时，使用 `video-data index-isc21` 只补缺失的 ISC21 索引。命令使用现有参考库、模型和原片配置，优先读取登记的原片，完成标记支持中断后续跑。续跑沿用原库的 `MILVUS_URI`、`MILVUS_DB`、`MILVUS_COLLECTION_PREFIX`、`ISC21_MODEL` 和 `SSCD_FRAME_STRIDE`。Apple Silicon 可用 `ISC21_DEVICE=mps video-data index-isc21 --fuse-isc21-mps` 开启同一项 MPS 优化。

## Milvus 视觉索引

下载官方 `sscd_disc_mixup` TorchScript 权重到本地。Docker 模式把 Milvus 数据写入独立卷，参考库继续使用 `./data`。

```bash
mkdir -p data/models
curl --fail --location \
  https://dl.fbaipublicfiles.com/sscd-copy-detection/sscd_disc_mixup.torchscript.pt \
  --output data/models/sscd_disc_mixup.torchscript.pt
docker compose -f compose.yaml -f compose.visual.yaml up --build -d
docker compose -f compose.yaml -f compose.visual.yaml exec video-data video-data index-visual
```

也可连接已有的 Milvus Standalone 或 Distributed 服务，用以下命令启动本地 API。仅启用 dHash 时可省略 `SSCD_MODEL` 和 `sscd` 安装项。Milvus Lite 缺少二进制向量支持。

```bash
python -m pip install -e '.[api,milvus,sscd]'
export MILVUS_URI=http://127.0.0.1:19530
export SSCD_MODEL="$PWD/data/models/sscd_disc_mixup.torchscript.pt"
video-data index-visual
video-data-api
```

- dHash 索引存参考侧原始指纹。查询侧用原始和镜像指纹检索同一个集合。SSCD 使用 `FLOAT_VECTOR` 保存模型输出的 FP32 向量，按余弦相似度检索。Mixup 默认使用 512 维，使用 `sscd_disc_large` 权重时设置 `SSCD_DIMENSIONS=1024`。模型文件哈希和非默认维度参与 SSCD 集合命名。启用 MySQL 时，帧记录包含自增媒体资产 ID 和毫秒时间戳。查询侧检查原始方向和三个直角旋转。
- 默认二进制索引为 `BIN_IVF_FLAT`，浮点索引为 HNSW。 `MILVUS_DHASH_INDEX=BIN_FLAT` 可用于精确二进制搜索，需使用新的 `MILVUS_COLLECTION_PREFIX`。 `MILVUS_TOP_K` 默认 40， `SSCD_MIN_SCORE` 默认 0.75。近似检索和 Top K 都可能丢失候选，阈值应根据实际视频验证。
- 新分集提交后写入 dHash 和所有已启用的视觉向量索引。查询补齐 dHash，并使用已建成的向量索引。用 `video-data index-visual` 回填历史分集的向量，缺少帧图时从原视频重新抽帧。使用 `--rebuild` 可重写已有索引记录。如果更换一套短剧库，给它分配独立的 `MILVUS_COLLECTION_PREFIX`。外部 Milvus 可通过 `MILVUS_TOKEN` 和 `MILVUS_DB` 配置连接。
- `SSCD_DEVICE=mps` 可在支持 Metal 的 Apple 芯片上加速推理。`SSCD_IMAGE_SIZE` 和 `SSCD_FRAME_STRIDE` 的默认值分别为 `320` 和 `1`。改变尺寸或采样间隔会启用另一个 SSCD 集合，需重新回填，dHash 集合继续使用。
- `SSCD_PREPROCESS=crop_and_fit` 逐帧裁掉黑边，并按比例缩放后用中性色填充到模型输入尺寸。建库和查询使用相同的预处理及独立 SSCD 集合。默认 `square` 使用原有的方形缩放。
- 安装 `visual-geometry` 并将 `SSCD_GEOMETRY_MIN_SCORE` 设为低于 `SSCD_MIN_SCORE` 的值，可对较弱的 SSCD 候选执行局部特征匹配与仿射验证。须有多个画面支持同一时间对齐才会加入结果，直接命中的画面和文字仍按原来的规则处理。
- 未配置 Milvus 时使用本地画面指纹。单路向量检索失败时，查重继续使用其余可用的视觉通道，并在报告中标记。配置 Milvus 时，命中的画面支持 0.5～2.5 倍固定变速的时间拟合及对齐预览。

启用 ISC21 时，从 [ISC21 官方仓库](https://github.com/lyakaap/ISC21-Descriptor-Track-1st#usage) 获取 `isc_ft_v107.pth.tar`，再导出一次 TorchScript。

```bash
python -m pip install 'timm>=1,<2'
python -m video_compare_data.export_isc21 data/models/isc_ft_v107.pth.tar data/models/isc_ft_v107.torchscript.pt
export ISC21_MODEL="$PWD/data/models/isc_ft_v107.torchscript.pt"
```

ISC21 使用 512×512 输入和 256 维向量，采样步长沿用 `SSCD_FRAME_STRIDE`，设备默认沿用 `SSCD_DEVICE`，也可用 `ISC21_DEVICE` 单独设置。它通过自己的 Milvus 集合按余弦相似度召回，与 SSCD 分别验证时序，再合并同源且重叠的片段。查重报告的 `visual_models` 列出实际执行检索的向量模型。

## 快速开始

系统要求为 Python 3.10+、FFmpeg/FFprobe。

安装项目后可运行命令行核心：

```bash
python3 -m pip install -e .
python3 -m video_compare_data analyze input.mp4 \
  --output data/demo
```

安装成命令并启动 HTTP 服务：

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e '.[api]'
video-data-api
```

打开 [视频查重工作台](http://127.0.0.1:8000/) 后，在「短剧库」中入库视频。作品资料包括剧名、演员、简介、封面、完结状态、当前集数。入库表单另有「上传的是哪一集」，用于标记实际视频。同一剧名的分集归为一部作品。当前集数留空时显示已入库的分集数量。短剧库支持剧名、简介、演员的多关键词联合搜索，作品详情支持分集播放和打包下载。视频处理完成后，可以通过工作台上传待检样片。部署在 11434 端口时，从同一局域网使用 `http://服务主机的IP:11434/`。原始抽取页在 `/extraction`，Swagger 接口文档在 `/docs`。

提交任务：

```bash
curl -F 'video=@input.mp4' http://127.0.0.1:8000/v1/jobs
curl http://127.0.0.1:8000/v1/jobs/<job_id>
curl http://127.0.0.1:8000/v1/jobs/<job_id>/manifest
```

HTTP 上传会先落盘，再以后台任务处理，避免把长视频整体读入内存。默认任务目录为 `data/jobs`，默认单文件上限为 2 GiB。

## 本机依赖

macOS 示例：

```bash
brew install ffmpeg
```

启用 ASR 的版本需要安装相应的 Whisper 后端。启用 Vision OCR 的版本需要系统 Vision 框架和 Swift 工具链。本地 Vision 使用准确模式，默认识别简体中文和英语。首次识别时编译 Swift 辅助程序，后续任务复用用户缓存中的可执行文件。

Linux Docker 镜像包含 FFmpeg。

## 配置

核心参数可通过环境变量设置。OCR 和 ASR 参数在对应发布开关开启后生效。

| 环境变量 | 默认值 | 说明 |
|---|---:|---|
| `VISUAL_FPS` | `1` | 画面检索抽帧频率 |
| `OCR_INTERVAL_S` | `3` | OCR 抽帧间隔 |
| `TEXT_WINDOW_S` | `30` | 文字窗口长度 |
| `TEXT_STRIDE_S` | `17` | 文字窗口步长 |
| `ASR_BACKEND` | `none` | `whisper`、`whisper.cpp` 或 `none` |
| `ASR_POLICY` | `never` | 开关开启时默认 `if_no_subtitle`，也可设为 `always` 或 `never` |
| `ASR_MODEL` | `base` | Python Whisper 模型 |
| `ASR_LANGUAGE` | `zh` | Whisper 语言，`auto` 表示自动检测 |
| `WHISPER_CPP_COMMAND` | `whisper-cli` | whisper.cpp 命令或可执行文件路径 |
| `WHISPER_CPP_MODEL` | — | whisper.cpp 后端使用的本地 GGML 模型文件 |
| `OCR_BACKEND` | `none` | `vision`、`bailian` 或 `none`。旧配置值 `tesseract` 使用相应平台的兼容设置。 |
| `OCR_LANGUAGES` | `zh-Hans+en-US` | Vision 语言代码，以 `+` 分隔 |
| `OCR_VISION_WORKERS` | `8` | 每个任务使用的 Vision 进程数上限，可设为 1–8 |
| `OCR_MIN_CONFIDENCE` | `35` | Vision 全帧置信度阈值，0–100 |
| `OCR_CROP_MIN_CONFIDENCE` | `30` | Vision 裁剪帧置信度阈值，0–100 |
| `KEEP_FRAMES` | `true` | 是否保留 JPEG 抽帧。11434 设置为 `false`，由 FFmpeg 和 OCR 临时使用帧图，原文、指纹和时间戳保留。SSCD 在需要时从原片临时补抽帧。 |
| `JOBS_DIR` | `data/jobs` | HTTP 任务根目录 |
| `JOBS_SCRATCH_DIR` | 未设置 | 启用 MySQL 和对象存储时的原片上传暂存目录，可指向 RAM 盘。任务状态和分析产物仍写入 `JOBS_DIR`。 |
| `LOCAL_MEDIA_DIR` | 未设置 | 批量入库登记已有原片时允许访问的根目录。原片版本通过文件大小和修改时间检查。 |
| `REFERENCE_DB` | `data/reference-library.sqlite3` | 本地参考库，默认与任务根目录同一父目录 |
| `MAX_UPLOAD_BYTES` | `2147483648` | HTTP 上传大小上限 |

## 输出结构

```text
output/
├── manifest.json
├── audio/mono_16k.wav
├── asr/mono_16k.json
├── subtitles/subtitle_stream_*.vtt
└── frames/
    ├── visual/visual_*.jpg
    └── ocr/ocr_*.jpg
```

`manifest.json` 主要字段：

- `media`：容器、时长、码率、视频/音频/字幕流、帧率、分辨率、旋转信息。
- `visual.frames[]`：采样时间、JPEG 路径、MD5、原画 dHash、镜像 dHash。
- `subtitles.segments[]`、`asr.segments[]`、`ocr.segments[]`：统一的起止时间和文字；ASR 可包含词级时间。
- `text_timeline[]`：按时间排序后的三路文字证据。
- `text_windows.windows[]`：30/17 秒检索窗口、规范化文字、字符 SimHash 和来源段 ID。
- `coverage`：画面/OCR 采样覆盖率与各文字通道的时间覆盖率。
- `warnings`：模型缺失、语言包回退、字幕转换失败、采样不足等可审核警告。
- `comparison_contract`：下游 SSCD、文本检索和时间对齐直接使用的字段。

时间戳以秒表示。固定网格抽帧的时间为 `frame_index / sampling_fps`；正式的双侧边界精排仍应在候选区间做密采样，并用 SSCD 锚点或词/字级对齐细化。

## API

- `GET /healthz`：检查 FFmpeg 和 FFprobe 可用性，并报告工作台的抽取模式。
- `POST /v1/jobs`：上传 `video` 并返回任务 ID。指定 `library_title` 时按剧名入库。指定 `library_series_id` 时直接添加到已有作品，可通过 `library_title`、`library_metadata`、`library_cover` 同步修改资料。两种方式的 `library_episode` 均可选。
  - 查重和参考视频入库使用画面指纹与视觉向量。内嵌字幕和 WAV 抽取可通过独立的 `video-data analyze` 命令使用。
- `GET /v1/jobs/{job_id}`：查询 `queued/running/completed/failed`。
- `GET /v1/jobs/{job_id}/manifest`：读取完成后的数据清单。
- `GET /v1/jobs/{job_id}/artifacts/{path}`：下载输出目录内的单个产物。
- `GET /v1/library`：读取库内清单和画面、文字特征覆盖。
- `GET /v1/series?q=…&page=…`：检索短剧，每页 30 部。
- `GET /v1/series/{series_id}`：读取作品与分集。作品的 `created_at` 是首次入库时间，`updated_at` 是最近一次新增分集或编辑资料的时间。
- `PUT /v1/series/{series_id}`：通过 multipart 保存剧名、作品资料与可选的新封面。`PATCH` 支持 JSON 更新文字资料。
- `GET /v1/library/{video_id}/media`：播放已入库分集，支持 Range 请求。
- `GET /v1/media/{job_id}`：按不可变媒体资产读取原片，支持 HTTP Range 和 HEAD。
- `GET /v1/series/{series_id}/download?episodes=…`：下载同一作品的分集，多个 ID 用逗号分隔。
- `GET /v1/jobs/{job_id}/comparison`：读取本次查重证据。使用 `POST` 可对已完成的查询重新检索。
- `GET /v1/jobs/{job_id}/matches/{index}/{side}.mp4`：获取一侧的 25 fps 等长对照片段。

当前后台任务由单进程 FastAPI 承载，适合基础验证。生产环境应把 `_run_job` 接到已有队列，并为解码、ASR、OCR、SSCD 和预览转码设置独立资源池、并发配额、重试和幂等键。

## 验证

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
python3 -m compileall -q src tests
```

集成测试会用 FFmpeg 生成 2 秒合成视频，真实执行探测、音频抽取、画面抽帧和 dHash 生成，不需要 ASR/OCR 模型。

