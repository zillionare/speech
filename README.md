# Speech Studio

基于 FastAPI + React 的语音工作台：声音克隆、单人旁白、多角色播客、在线演播（真人 + AI）
以及导出。生产部署默认使用 **yovoice / IndexTTS-2.5**；仓库里同时保留 VibeVoice、Qwen、
OmniVoice、MiniMax 等引擎实现，可通过配置切换。

## 核心特性

- `voices/<speaker>.wav + <speaker>.txt` 管理参考音频与转写稿
- 零样本音色克隆；参考转写稿会作为 `referenceText` 发送给 IndexTTS
- 多角色剧本：`Aaron: 台词`、`宽粉: 台词`
- Live Studio：真人段落录音、AI 段落预生成、抢话重叠、整场导出
- 停顿按标点分层，可全局调节；语速按角色设置（0.5–2.0）
- 内置 Web 工作台与 HTTP API，FastAPI 文档位于 `/docs`

## 安装

要求 Python 3.11–3.13。建议在仓库根目录创建虚拟环境：

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

如果只使用远程 yovoice 引擎，`vibevoice-mlx` 等本地推理依赖不是必需的；但
`requirements.txt` 与应用启动路径仍会引用它们，首次部署建议完整安装。

## 配置

默认配置在 `config.yaml`。使用 yovoice 时，关键字段如下：

```yaml
model:
  tts_provider: yovoice
  yovoice_base_url: http://127.0.0.1:8080
  yovoice_model_id: index-2.5-q8

voices:
  base_dir: ./voices
  default_voice: Aaron

server:
  host: 0.0.0.0
  port: 8123

performance:
  pauses:
    style: natural
    comma_ms: 260
    colon_ms: 330
    semicolon_ms: 400
    period_ms: 530
    question_ms: 580
    ellipsis_ms: 750
    paragraph_extra_ms: 150
    speaker_change_ms: 450
    section_ms: 800
    jitter: 0.06
    max_ms: 1200
    max_beat_chars: 40
```

`yovoice_api_token` 不写入 `config.yaml`。把它放到同目录的 `.speech-secrets.yaml`：

```yaml
yovoice_api_token: "你的 token"
```

```bash
chmod 600 .speech-secrets.yaml
```

## 启动

前台运行：

```bash
python run.py start --no-daemon
```

后台运行：

```bash
python run.py start --daemon
python run.py status
python run.py restart
python run.py stop
```

启动后访问：

- Web 工作台：`http://127.0.0.1:8123/`
- API 文档：`http://127.0.0.1:8123/docs`
- 健康检查：`http://127.0.0.1:8123/health`

如果配置了 `server.ssl_certfile` / `server.ssl_keyfile`，协议会自动变成 `https`。

## 准备参考音色

每个音色由两个文件组成：

```text
voices/
  Aaron.wav
  Aaron.txt
  宽粉.wav
  宽粉.txt
```

- `.wav`：5–15 秒、单人、吐字清晰、底噪低；上传时会自动下混、降噪、裁掉首尾静音，
  并把过长句内停顿压短（否则 IndexTTS 会复刻参考音频的断句节奏）。
- `.txt`：这段参考音频的逐字转写。它非常重要：服务会把它作为 `referenceText`
  随 `/v1/generate` 一起发送，帮助模型对齐音色与韵律。
- 没有 `.txt` 时会自动创建一个空文件，此时请求不发送 `referenceText`，克隆效果通常会变差。

也可以在 Web 工作台上传音频并填写转写稿，或使用接口：

```bash
BASE=https://192.168.2.102:8443   # 本地开发改成 http://127.0.0.1:8123

curl -k -X POST "$BASE/api/voices" \
  -F "speaker=宽粉" \
  -F "transcript=欢迎收听本期的量化好声音，我是宽粉。" \
  -F "audio_file=@voices/宽粉.wav"

# 之后修改转写稿
curl -k -X PUT "$BASE/api/voices/宽粉.normal/transcript" \
  -H "Content-Type: application/json" \
  -d '{"transcript":"欢迎收听本期的量化好声音，我是宽粉。"}'
```

上传接口返回的 `speaker` 可能是带 `.normal` 后缀的规范名，例如 `宽粉.normal`。

## 使用示例

### 1. 生成单人旁白

```bash
curl -k -X POST "$BASE/api/generate" \
  -H "Content-Type: application/json" \
  -d '{
    "text": "欢迎收听本期的《量化好声音》，我是宽粉。今天我们的选题是：大语言模型和 Agent 进入量化交易领域，到底走到了哪一步？",
    "voice": "宽粉",
    "output_format": "wav"
  }'
```

返回示例：

```json
{
  "request_id": "5f2c1a9b7d30",
  "filename": "20261024-221500-5f2c1a9b7d30.wav",
  "audio_url": "/api/outputs/20261024-221500-5f2c1a9b7d30.wav",
  "duration_seconds": 8.42,
  "generation_seconds": 5.18,
  "segment_count": 2
}
```

试听或下载：

```bash
curl -k -o out.wav "$BASE/api/outputs/20261024-221500-5f2c1a9b7d30.wav"
open out.wav
```

### 2. 多角色对话

文本使用 `角色名: 台词`，每行一段；空行会被视为段落边界。

```bash
curl -k -X POST "$BASE/api/generate" \
  -H "Content-Type: application/json" \
  -d '{
    "text": "宽粉: 欢迎收听本期的《量化好声音》。\nAaron: 对，我们考察了 6、7 个相关联的项目。\n宽粉: 那我们就先从系统结构拆起。",
    "voice_mapping": {"宽粉": "宽粉", "Aaron": "Aaron"},
    "output_format": "wav"
  }'
```

找不到角色对应音色时回退到 `voices.default_voice`。角色名匹配不区分大小写。

### 3. OpenAI 兼容接口

只需要一段音频字节时，可以用兼容端点：

```bash
curl -k -X POST "$BASE/v1/audio/speech" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "index-2.5-q8",
    "input": "这是一段兼容 OpenAI 语音接口的测试。",
    "voice": "Aaron",
    "response_format": "wav"
  }' -o speech.wav
```

多角色版本是 `POST /v1/audio/podcast`，请求字段相同，额外支持 `voice_mapping`。

### 4. Live Studio（真人 + AI）

在工作台首页新建 Live Studio 会话，粘贴带角色名的剧本，并指定哪些角色由真人演播。
例如把 `宽粉` 设为真人后，`Aaron` 的段落会预生成，轮到 `宽粉` 时由麦克风录音。

也可以先创建会话：

```bash
curl -k -X POST "$BASE/api/live/start" \
  -H "Content-Type: application/json" \
  -d '{
    "title": "量化好声音试播",
    "text": "宽粉: 大家好，我是宽粉。\nAaron: 今天我们来聊一聊 Agent 交易。\n宽粉: 先从系统结构拆起。",
    "live_speakers": ["宽粉"]
  }'
```

返回的 `session_id` 用于 WebSocket 驱动与 `/api/live/{session_id}/audio/...` 试听。
日常使用建议直接在 Web 工作台操作，抢话、暂停、继续和导出都由前端驱动。

### 5. IndexTTS 发音控制

IndexTTS-2.5 支持在文本里写拼音、英文 CMU 音素和日语假名标注。标注会原样送给模型，
适合处理多音字和人名：

```text
他在银<行|XING2>里<行|HANG2>走了半天，发现这笔业务办不<行|HANG2>。
He had a <minute|M IH1 . N AH0 T> to examine the <minute|M AY0 . N UW1 T> details.
```

完整合法拼音表见 IndexTTS 模型目录的 `pinyin.vocab`。官方中文 README 还有情感参考音频、
8 维情感向量、`emo_alpha`、`duration_factor` 等示例：
<https://github.com/index-tts/index-tts/blob/main/docs/README_zh.md>。

本项目的 HTTP 适配层把语速映射为 `speed`（见下一节）；情感、参考音频等高级参数在
Web 工作台的合成设置里配置。

## 语速

语速按角色保存在 `settings.speed`，范围为 `0.5–2.0`：

- `1.0`：原速
- `>1.0`：更快
- `<1.0`：更慢

Live Studio 创建会话、读取会话、单段重生成都会读取角色当前语速。IndexTTS 原生支持
`speed`，因此不会做变调式的 `atempo`；其它引擎会退回 ffmpeg 变速并保持音高。

> 注意：IndexTTS 官方 Python 接口使用 `duration_factor`，语义与 `speed` 相反
> （`duration_factor > 1` 表示更慢）。本项目配置里统一使用 `speed`。

## 停顿

停顿分两层：

1. **句间停顿**：按句末标点（`。！？；…`）和角色切换计算，由 `pause_plan.py` 生成。
2. **句内停顿**：整句先合成一次，再由 `pause_align.py` 在逗号、冒号、省略号位置插入静音。

这样做是为了保留整句的语法上下文和语调，**不会**把意群拆成多个片段分别送进模型。
插入点会吸附到低能量音节谷，已有静音会从目标值中扣除，避免二次叠加。

标点层级：`逗号 < 冒号 < 分号 < 句号 < 问号 < 省略号`。`style` 可选
`natural` / `compact` / `relaxed` / `fixed`；`fixed` 关闭自动停顿，回退到固定段间隔。

`v0.9.1`、`nof1.ai`、`3.5`、`10:30` 这类数字、版本号和域名里的点/冒号不会被误判为句末
或停顿点。单句超过 160 字时才会在逗号/冒号处切一刀，避免模型读失控长句。

## 引擎

`model.tts_provider` 支持：

| 值 | 说明 |
|---|---|
| `yovoice` | 远程 yovoice / IndexTTS-2.5，生产默认 |
| `omnivoice` | 远程 OmniVoice |
| `qwen` | 远程 Qwen-TTS |
| `minimax` | MiniMax 云端 |
| `local` | 本地 VibeVoice MLX |

yovoice 适配器会先上传参考音频拿到 `voiceId`，之后复用缓存；每次生成发送
`text`、`modelId`、`voiceId`，有参考转写时再发送 `referenceText`。

## API

- `GET /health`
- `GET /api/config`
- `GET /api/voices`
- `POST /api/voices`（multipart：`speaker`、`transcript`、`audio_file`）
- `PUT /api/voices/{speaker}/transcript`
- `POST /api/voices/{speaker}/cache`
- `DELETE /api/voices/{speaker}`
- `POST /api/generate`
- `POST /api/generate/stream`
- `GET /api/generations`
- `GET /api/outputs/{filename}`
- `GET /v1/voices`
- `GET /v1/voices/details`
- `POST /v1/audio/speech`
- `POST /v1/audio/podcast`
- `POST /api/live/start`
- `WS /ws/live/{session_id}`
- `GET /api/live/{session_id}`
- `GET /api/live/{session_id}/audio/{filename}`
- `POST /api/live/{session_id}/export`

更多参数与响应结构以 `/docs` 的 OpenAPI 为准。

## 部署

开发机部署到 pro（默认 `quantide@192.168.2.102`）：

```bash
scripts/deploy_app.sh              # 构建前端 + 同步 + 重启
scripts/deploy_app.sh --skip-web   # 前端未改动时只同步后端
```

部署脚本会：

- 同步源码到 `~/apps/speech-studio`
- 生成自签证书
- 从 `~/.yovoice-token` 写入 `.speech-secrets.yaml`
- 用 `scripts/pro_config.py` 切换为 `tts_provider: yovoice`
- 重启服务并检查 `/health`

部署完成后的地址通常是 `https://192.168.2.102:8443/`。

## 目录结构

```text
tts_service/
  server.py             FastAPI 路由与 Live Studio
  config.py             配置模型（含 PauseSettings）
  pause_plan.py         句间停顿计划、句末切分
  pause_align.py        句内标点静音插入
  engines/
    base.py             生成主流程、多角色拼接
    yovoice_remote.py    IndexTTS 远程适配器
  sample_manager.py     参考音频与转写稿管理
web/                    React 工作台
voices/                 参考音频 + .txt
outputs/                生成结果与 Live Studio 会话
config.yaml
run.py
scripts/
```

## 当前限制

- 句内停顿是后处理插入的静音，不是模型原生韵律；极短停顿可能听不出，建议按实际试听调参。
- 参考音频质量直接决定克隆效果；`.txt` 与音频不匹配会降低对齐质量。
- Live Studio 的实时 BGM、自动附和等能力仍在后续阶段。
- 浏览器访问自签 HTTPS 时需要手动信任证书，或用 `curl -k`。
