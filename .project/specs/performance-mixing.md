# 表演力增强：停顿 / 抢话重叠 / 附和 / 音效（设计规格）

> 本文把用户确认的六个决策固化下来，作为实施依据。
> 代码落点以当前仓库为准；P0 已实施（见 §15），P1–P3 按分期推进。

## 0. 背景

当前在线演播与播客存在三个听感问题：

1. **句间无停顿**：所有边界只用一个 `segment_gap_seconds`，`speaker_gap_seconds` 未参与计算；
   演播里 AI 段之间实际是 0 间隔（`ended` 立即 `ai_finished`，下一段已 prefetch）。
2. **换人/接话生硬**：AI 说完立刻开麦；人说完要等下一段 TTS 生成，空档无遮盖。
3. **没有 BGM / 氛围 / 音效**：只有播客里“整段前/整段后”拼一段 BGM，没有垫底、ducking、cue。

## 1. 已确认决策

| # | 决策 |
|---|---|
| 1 | 抢话 = **真重叠**：AI 继续说，音量自动放低，真人同时接话 |
| 2 | 接受 **AI 按句合成**（换取停顿与打断的精细控制） |
| 3 | 停顿风格先做 **natural（自然）** 预设 |
| 4 | BGM/音效 **实时可听**，演播时要求戴耳机 |
| 5 | 需要真重叠（同 1） |
| 6 | 没有音效资源：由我们提供 **内置 starter pack**（本地生成 + 本机 TTS），并支持上传 |

## 2. 核心模型：Performance Timeline

所有新能力共用一个可序列化的时间轴模型，避免各写一套：

```
Speech     某段音频：source=tts|live，speaker，text，file，duration_ms
Pause      边界停顿：duration_ms + reason(punctuation|speaker|paragraph|manual)
Cue        BGM/氛围/音效：asset，anchor(segment, offset_ms)，gain，loop，fade，duck
Overlay    抢话人声：挂在某个 AI 段上，offset_ms（相对该段音频起点），duration_ms，duck_db
Backchannel 附和：挂在地人段上，offset_ms，asset（某个 AI 音色的“嗯/对/哈”）
```

- **演播**：服务端按段下发 `pause` / `cue` / `overlay` 元数据；客户端用同一个
  `AudioContext` 时钟边播边算（人类段时长不可预知）。
- **导出**：服务端拥有全部真实时长，用同一份计划离线重渲染 → 播放与成品一致。
- **原则**：麦克风永远只录人声；BGM/附和/音效在导出时按时间轴重新混入，保证音质与可复现。

## 3. SPEC-PM-001 停顿计划（Pause Plan）

### 3.1 配置

```yaml
performance:
  pauses:
    style: natural            # compact | natural | relaxed
    comma_ms: 160
    semicolon_ms: 240
    period_ms: 380
    question_ms: 440
    ellipsis_ms: 650
    paragraph_extra_ms: 200
    speaker_change_ms: 500
    section_ms: 1200
    jitter: 0.12              # ±12%，按 session/project id 固定种子
    max_ms: 1600
    max_beat_chars: 40        # 单句超过该长度时在逗号处再切
```

### 3.2 规则

- 标点基础值取上表；`。` 前句 >40 字时 ×1.15；≤6 字短句连读 ×0.7；排比/列举 ×0.8（P1）。
- 换角色：`max(标点值, speaker_change_ms)`，再叠加段落结束值。
- 人工覆盖优先：`（停顿 1 秒）`、`[pause=0.8]`、`<break time="800ms"/>`；
  解析后从 TTS 文本剔除，只留 pause 事件。
- 段落级 `pre_pause/post_pause`（播客已有）继续可用，优先级最高。
- 抖动按 `hash(session_id) + boundary_index` 生成，导出可复现。

### 3.3 落点

- 新增 `tts_service/pause_plan.py`：`plan_pauses(segments, config, seed) -> list[PauseSpec]`。
- 替换 `engines/base.py::_compute_gaps` 的固定值（保留旧参数作为 fallback）。
- **段内**停顿：由按句合成时直接烘进 WAV（见 PM-002）。
- **段间**停顿：演播由客户端调度；导出由混音器插静音。两者共用同一 `pause_after_ms`。

### 3.4 验收

- 同一段文本在 natural 预设下的边界停顿符合规则表，抖动在 ±12% 内且可复现。
- 演播中 AI→AI、AI→真人、真人→AI 三种边界的间隔可测，且导出与演播一致（±50ms）。

## 4. SPEC-PM-002 AI 按句合成

- AI 段仍以“说话人段落”为单位展示；生成时拆句：
  - 复用/新增 `split_sentences(text)`（`。！？；…` 边界）。
  - 每句 `generate_single`，必要时对首尾静音做裁剪（阈值 -45dB，保留 20–40ms）。
  - 按计划停顿拼接（10ms 淡入淡出防爆音），再 `normalize_wav_loudness`。
- 每段最终仍是一个 `seg_XXXX.wav`，协议不变；prefetch 复用同一条路径。
- 若某段只有一句，退化为单次生成。
- 代价：单段生成调用次数增加，靠 prefetch（会话开始即预取）吸收。

## 5. SPEC-PM-003 Web Audio 播放与统一时钟

把 AI 播放从 `<audio>` 元素迁到 Web Audio，理由：重叠混音需要精确 offset、duck 渐变、
音效/BGM 调度与麦克风共用时钟。

- `LiveDriver` 持有 `AudioContext`（48kHz）：
  - `decodeAudioData(WAV)` → `AudioBufferSourceNode` → `GainNode` → destination。
  - 记录 `segmentStartedAt = ctx.currentTime`，`playbackOffsetMs = (ctx.currentTime - segmentStartedAt) * 1000`。
  - `onended` → `ai_finished`；手动停止时保留 offset。
  - `Pause` 用 `ctx.suspend()/resume()`；麦克风采集也用同一 context，发送前重采样到 16k。
- 预览（`<audio>`）可保持现状，不强行迁移。
- 兼容：若 `AudioContext` 不可用，回退旧的 `<audio>` 路径（抢话重叠降级为不可用并提示）。

## 6. SPEC-PM-004 抢话 / 真重叠

### 6.1 交互

- 演播控制条新增 **“抢话”**（按住说话 / 可设为切换），快捷键可配（默认 `T`）。
- 抢话期间：
  - 麦克风保持开启，滚动保留 500ms 预滚；
  - AI 播放音量在 80ms 内降到 `duck_db`（默认 -12dB）；
  - 松开或静音 500ms 自动结束，AI 音量在 250ms 内恢复；
  - 人类说话与 AI 播放**同时存在**，形成真重叠。
- 若 AI 段已播完而人类仍在说：会话暂停推进，等 overlay 结束后再进入下一段。

### 6.2 协议

客户端 → 服务端：

```json
{"type":"overlay_start","index":3,"offset_ms":2450,"preroll_ms":500}
{"type":"overlay_end","index":3,"duration_ms":1800}
{"type":"backchannel","segment":4,"asset":"backchannel/aaron/en_01.wav","offset_ms":3200}
```

服务端 → 客户端：

```json
{"type":"overlay_saved","index":3,"overlay_id":"ov_01","offset_ms":2450,"duration_ms":1800}
```

- 服务端在 overlay 模式下只缓存 PCM、不送 ASR、不做对齐；结束后写
  `seg_XXXX_overlay_YY.wav` 并写入 `meta.json`。
- `offset_ms` 由客户端按 AudioContext 时钟上报（±50ms），服务端不重算播放时钟。

### 6.3 导出

- 时间轴位置 = AI 段起点 + `offset_ms`；人声 overlay 与 AI 原音 `amix`。
- AI 音量包络：overlay 区间内 -12dB，前后 50ms 斜坡；不做全段截断。
- 若 overlay 超出 AI 段时长，段有效时长取两者最大值，后续 pause 顺延。

### 6.4 边界情况

- 外放会串音：UI 明确要求戴耳机；`echoCancellation` 保持开启，但不承诺外放可用。
- 抢话时正在 PAUSED：禁止，按钮置灰。
- 同一 AI 段允许多个 overlay（顺序不重叠）；重叠请求时忽略新的。
- 抢话不改变剧本段位：overlay 是即兴插话，不等于“接管下一段台词”。

## 7. SPEC-PM-005 附和音轨（Backchannel）

### 7.1 素材

- 每个 AI 音色预生成 3–4 个短附和：`嗯` / `对` / `是啊` / `哦？` / `哈哈`，
  存 `assets/backchannel/<voice>/`，用现成 TTS + 响度归一。
- 只使用当前在场 AI 角色的音色；不跨角色混用。

### 7.2 手工（v1 必做）

- 演播页“附和”音效板：点击/快捷键立即播放（-18dB），并上报 `backchannel` 事件。
- 段落后台记录 `offset_ms`；导出时按时间轴重新放置到该人声段上。
- 提供“附和音轨”编辑视图：可试听、拖动、删除（导出前可改）。

### 7.3 自动（v2，开关，默认关）

- 触发条件（保守）：人类段已连续说话 ≥4s、检测到 ≥250ms 停顿、距上次附和时间 ≥10s、
  当前段不是最后 2s；强度档 off/low/medium 控制概率。
- 依据：服务端已有 RMS/静音统计；ASR partial 有标点时优先在句末触发。
- 自动触发同样写 `backchannel` 事件，可在时间轴上人工删改后再导出。

## 8. SPEC-PM-006 BGM / 氛围 / 音效

### 8.1 资产库

```
assets/
  music/       BGM（可循环，有循环点）
  ambience/    氛围（可循环，雨声/咖啡馆/人群）
  sfx/         一次性音效（掌声/叮/翻页/转场）
  backchannel/ 各音色附和
```

- API：`GET /api/assets?type=...`、`POST /api/assets`（上传）、`DELETE /api/assets/{id}`；
  元数据含时长、循环点、LUFS、标签、来源、许可。
- 复用 `music_manager` 的 ACE-Step 生成作为 BGM 来源之一。

### 8.2 内置 starter pack（解决“没有素材”）

- 新增 `scripts/make_asset_pack.py`，全部本地生成、无版权风险：
  - **程序化**：ding、whoosh、page-turn、pop、applause、transition riser；
    雨声、咖啡馆、人群、房间底噪（可循环，首尾交叉淡化）；
  - **本机 TTS**：各 AI 音色的“嗯/对/是啊/哈哈”；
  - **音乐**：优先 ACE-Step 生成短 loop；不可用时生成简单和弦 pad 作为占位并标注。
- 统一转 48k/24-bit WAV，BGM/氛围归一至 -20 LUFS，SFX 峰值 -12dBFS。
- 后续如需真实掌声/笑声，可上传或用 CC0 包替换，接口不变。

### 8.3 剧本标注

```markdown
Aaron: 这件事真的太离谱了。[笑]
Bowen: 你先别笑，[pause=0.6] 我还没说完。
[掌声]
::: bgm asset=music/soft-piano loop gain=-22 duck=-10 fade=2 :::
[氛围:ambience/cafe]
```

- 锚点：`{segment, offset_ms}` 或 `before/after segment`；人类段时长变化时仍然正确。
- cue 在切段前剥离，禁止被朗读（加回归测试）。
- 转场 cue 可锚定“章节/段落边界”。

### 8.4 演播端

- 客户端音频图：`musicGain`（循环）、`ambienceGain`、`sfxGain`、`backchannelGain`。
- 状态切换 duck：AI_SPEAKING/RECORDING 时 BGM/氛围降 6–10dB，PAUSED 回升。
- 音效板：掌声、笑声、叮、翻页、转场；手动触发写入会话日志（导出可选包含）。
- 页面提示：BGM 实时可听，但**麦克风只录人声**，请戴耳机。

### 8.5 导出

- 由时间轴生成 ffmpeg filter graph：
  - BGM：`-stream_loop -1` + `atrim` + `afade` + `volume`；
  - ducking：`sidechaincompress`（key=人声总线，threshold -20dB，ratio 8，attack 20ms，release 300ms）；
  - SFX/附和：`adelay` 精确落点 + `volume`；
  - 总线 `amix` → `loudnorm I=-16 TP=-1.5`。
- 输出 `final.wav`，章节切分沿用 `_write_chapters_m4a`。

## 9. SPEC-PM-007 导出多轨混音

- 新增 `tts_service/mixer.py`：
  - 输入：segments（含真实时长）、pause plan、overlays、backchannels、cues；
  - 输出：`MixPlan`（事件列表，毫秒精度）+ `render(plan, out_path)`。
- 先做“语音 + pause + overlay + duck”最小闭环，再接 BGM/SFX。
- 演播的 `finished` 合并音频同样走 `mixer`，保证与导出同源。
- 章节时间轴按混音后的真实边界重算。

## 10. 数据模型（meta.json 扩展）

```jsonc
{
  "segments": [
    {
      "index": 3, "source": "tts", "speaker": "Aaron",
      "text": "……", "audio_filename": "seg_0003.wav",
      "duration_ms": 6120, "pause_after_ms": 420,
      "overlays": [
        {"id": "ov_01", "file": "seg_0003_overlay_01.wav",
         "offset_ms": 2450, "duration_ms": 1800, "duck_db": -12}
      ]
    },
    {
      "index": 4, "source": "live", "speaker": "Bowen",
      "audio_filename": "seg_0004.wav", "duration_ms": 15320,
      "backchannels": [
        {"asset": "backchannel/aaron/en_01.wav", "offset_ms": 3200, "gain_db": -18}
      ]
    }
  ],
  "pauses": [{"after_index": 3, "ms": 420, "reason": "speaker"}],
  "cues": [
    {"asset": "music/soft-piano.wav", "type": "bgm",
     "anchor": {"segment": 0, "offset_ms": 0},
     "end_anchor": {"segment": 12, "offset_ms": 0},
     "loop": true, "gain_db": -22, "duck_db": -10, "fade_in_s": 2}
  ]
}
```

## 11. UI 清单

- 演播控制条：抢话（按住/切换 + 快捷键）、附和板、音效板、混音设置。
- 段落行：显示“已打断（overlay）/附和”徽标；可试听与编辑。
- 混音面板：人声 / BGM / 氛围 / 音效 / 附和 五条轨道，音量、duck、淡入淡出。
- 资源库：分类、试听、上传、拖入段落/时间轴，显示许可与时长。
- 设置：停顿风格（compact/natural/relaxed）、换人停顿、duck 深度、附和强度、耳机提示。

## 12. 分期

| 阶段 | 范围 | 依赖 |
|---|---|---|
| P0 | Pause Plan + 按句合成 + 演播段间停顿调度 + 导出插停顿 | 无 |
| P1 | Web Audio 播放/统一时钟 + 抢话重叠（duck + overlay 录制）+ 混音器 v1 + 抢话 UI | P0 |
| P2 | 附和音轨（手工板 + 时间轴 + 导出）；自动触发（开关，默认关） | P1 |
| P3 | 资产库 + starter pack + cue 解析 + BGM/氛围实时播放 + soundboard + 导出 ducking | P1 |

## 13. 验收要点

1. 自然停顿：句号/逗号/换人/段落四类边界可测，风格预设可切换，导出与演播一致。
2. 重叠：抢话期间 AI 降 -12dB 且不断音，人声干净（耳机条件下），导出为双轨混合。
3. 附和：手工触发 ≤50ms 内出声，导出位置与触发位置一致；自动模式可关。
4. BGM：演播实时可听、状态切换自动 duck；导出 music 不串入人声；成品 -16 LUFS。
5. 回归：普通演播/播客流程、ASR 自动完成、章节导出不受影响。

## 14. 待确认（实施前）

1. 抢话 overlay 的语义：即兴插话（不占剧本段位）——确认？
2. “AI 继续说”持续到本段结束；人声先停则 AI 恢复原音量——确认？
3. 附和 v1 先做手工音轨/音效板，自动触发作为后续开关——确认？

## 15. 实施记录

### P0（已完成）

- `tts_service/pause_plan.py`：`split_beats` / `pause_after_text` / `intra_pauses` /
  `plan_boundary_pauses`，实现标点、句长、换人、风格系数、±jitter、clamp。
- `config.performance.pauses`（`PauseSettings`），`config.yaml` 已带 natural 默认值；
  `style: fixed` 时计划值全 0，回退旧的统一 `segment_gap_seconds`。
- `engines/base.py::generate_single_with_pauses`：按句 `generate_single` → 裁首尾静音
  （-45dB、保留 30ms）→ 按计划插静音 → 内存拼 WAV；非 WAV 输出最后统一转码。
  所有引擎的 `generate_dialogue`（含短文本快路径、tagged 段）都走该入口。
- 演播：`/api/live/start` 写入 `pause_before_ms`；驱动在 `segment_start` 后 sleep；
  帧内附 `pause_before_ms` / `pause_after_ms`；`_merge_live_audio` 与
  `_live_segment_timeline` 用同一值插停顿，final.wav 与详情页时间戳一致。
  编辑台词（PATCH）后重新规划整场停顿。
- 播客：`PodcastManager` 接受 `pause_settings`；merge 用计划值，`gap_seconds` 作为下限，
  手动 `pre_pause/post_pause` 继续叠加；单段重生成也按句合成。
- 验证：`tests/unit/test_pause_plan.py`、离线/演播回归、pro 实机探针；
  3 句旁白 `segment_count=3`，final 时长 = 各段 + 计划停顿（误差 < 1ms）。

### P1（已完成）

- `tts_service/mixer.py`（新增）：`build_mix_plan` / `duck_envelope` / `render_mix` /
  `write_mix_wav`。语音 + 计划停顿 + overlay + duck 的最小闭环：缺失音频跳过且不消耗
  停顿；overlay 超出段时长时延长有效时长，后续停顿顺延；峰值 >0.999 时整体缩放。
- 导出与时间轴同源：`_merge_live_audio` 与 `_live_segment_timeline` 都走 `build_mix_plan`，
  `final.wav`、章节时间戳、详情 `total_seconds` 一致。
- 服务端抢话协议：`overlay_start` / `overlay_end`，PCM 在 overlay 模式下只进
  `overlay_state.pcm`，不送 ASR/对齐；结束写 `seg_XXXX_overlay_YY.wav`（16k mono）并回
  `overlay_saved`（含 `audio_url`），空录音回 `overlay_discarded`。
  `ai_finished` 在 overlay 未结束前暂存，`overlay_end` 后再返回给驱动，实现“AI 播完等
  人说完”。pause/restart 会丢弃未完成的 overlay；restart 同时删除从该段起的 overlay 文件。
- 客户端 `LiveDriver`：
  - 播放与采集共用同一个 48kHz `AudioContext`；`decodeAudioData` → `AudioBufferSourceNode`
    → `GainNode`。`onended` 才发 `ai_finished`；暂停时记录 offset，继续时从同一 offset 重建
    source。进度由 Web Audio 时钟每 100ms 回调 `onPlaybackProgress` 驱动时间轴走针。
  - 抢话：`canInterrupt` 仅允许 `AI_SPEAKING` 且 AI 正在播；`startOverlay` 上报当前
    offset、80ms 内 duck 到 -12dB、开麦；`endOverlay`/`abortOverlay` 上报并在 250ms 内恢复。
    麦克风授权期间松手、麦克风失败都会立刻收尾，避免留下空 overlay 或一直 duck。
  - `AudioContext` 不可用或解码失败时回退 `<audio>`，抢话按钮自动不可用并提示。
- UI：控制条新增“抢话”按钮（按住，或快捷键 `T`；`PAUSED`/非 AI 段置灰），抢话时按钮
  高亮并提示松开；段落显示 `抢话 ×N` 徽标。文案已加到 en / zh-CN / zh-TW。
- 验证：`tests/unit/test_mixer.py`（9 项：停顿、缺失音频、overlay 延长、duck 包络、
  渲染电平、PCM16 输出）；`tests/e2e/test_live_studio_flow.py` 新增抢话用例
  （overlay_start → PCM → overlay_end → overlay_saved → 导出时长 = 延长段 + 停顿 + 次段）；
  `pytest tests/unit tests/int` 241 项、`tests/e2e` 23 项通过；`tsc -b`、`npm run build`、
  `eslint` 通过。
- 实机验证（pro）：
  - WebSocket 探针两种顺序均通过：`ai_finished` 在 `overlay_end` 前（服务端暂扣后推进）
    与之后；导出时长 = `max(段音频, overlay 末尾) + 计划停顿 + 次段`（1.068 / 0.296 / 0.998
    → 2.494s，误差 <1ms），`total_seconds` 与导出 WAV 一致，overlay 区间能量明显存在。
  - Playwright（假麦克风、zh-CN）真机点按“抢话”：AI 播报中按钮可用 → 按住后麦克风开启、
    按钮变“松开结束” → 松开后段落出现“抢话 ×1”徽标；详情 `overlays=[{offset_ms:59,
    duration_ms:726, duck_db:-12}]`，导出 200。若在音频尚未开始时按下，按钮保持禁用
    （`onPlaybackActive` 门控）。
  - Playwright 暂停/继续：AI 播放中暂停约 1.2s 后继续，演出正常走到 `FINISHED`，导出
    10.481s（等于两段音频之和，暂停不进入导出），无重复 `ai_finished` 或卡死。

### P1 与规格的差异

- 暂停不用 `ctx.suspend()`，而是停掉 `AudioBufferSourceNode` 并记录 offset，继续时按
  offset 重建 source；效果等价，且不会连带挂起麦克风与其他节点。
- `preroll_ms` 目前固定发 0：不在 AI 说话期间常开麦克风做 500ms 滚动预滚，避免热麦。
  抢话从按下瞬间开始录。
- 松开即结束，暂未实现“静音 500ms 自动结束”；作为 P2 的可选交互。
- 外放串音无法从软件层彻底解决：UI 已提示戴耳机，`echoCancellation` 保持开启。

### 语速与停顿分层（已完成）

- 语速：作品段落新增 `PodcastSegment.speed`（0.5–2.0），草稿 → 段落按
  「演绎快照 → 说话人 settings → 草稿」取 `speed`，`project_to_draft` 回写到说话人
  settings；`PodcastManager.regenerate_segment` → `generate_single_with_pauses(speed=…)`。
  在线演播厅同样生效：`_live_speed()` 按角色名/绑定音色查角色 settings，创建会话与每次
  `get_live_session` 装载都会刷新 `seg["speed"]`，预生成与单段重生成都传入该值。
- 引擎：`BaseEngine.supports_speed=False`；`YovoiceRemoteEngine` 置 True，把 `speed`
  放进 `/v1/generate` 的 payload（IndexTTS 原生 `--speed`）。其它引擎退化为
  ffmpeg `atempo`（保持音高）逐段变速，避免影响已插入的停顿。
- 切分（方案 B，已放弃意群切分）：`pause_plan.split_sentences` 只按**句末标点**切
  （`。！？；…`），句内逗号 / 冒号 / 省略号不再单独送进引擎。每句话整句合成一次，
  模型因此能看到完整句子的语法与重音；停顿由 `pause_align.insert_inner_pauses`
  在合成后插入，位置按字符权重估算，再吸附到最近的**真实静音段**（相对峰值
  −38dB、≥60ms），只延长已有静音并从目标停顿里扣除，绝不切在音节内部
  （见“句内停顿不得切词”）。句末标点的停顿仍由
  句与句之间的 `intra_pauses` 提供。`v0.9.1`、`nof1.ai`、`3.5` 这类数字/域名里的
  点不会误切；超过 160 字的失控长句才回退到逗号/冒号处切一刀。
  单句无句内标点（或 `style=fixed`）仍是一次调用，不裁剪引擎自带的留白。
- 层级：`comma_ms < colon_ms < semicolon_ms < period_ms < question_ms < ellipsis_ms`；
  冒号单独一层（引出解释/列举时比逗号更长），校验强制 `colon_ms > comma_ms`。
- 角色试听改走 `generate_single_with_pauses`，使用角色 settings 的 `speed` 与
  `config.performance.pauses`，不再是一段平铺直叙。
- 修复：`YovoiceRemoteEngine._call_remote` 之前读取了参考音频转写稿却从未发送；
  现在会随 `/v1/generate` 传 `referenceText`（为空则不发），与 IndexTTS 的调用
  约定一致，有助于音色/韵律对齐。
- 参考音频断句（次要因素，非“卡顿”根因）：IndexTTS 会复刻参考音频的停顿节奏。
  默认 `Aaron.wav` 内部有 6 段 120–310ms 静音，会带来额外断点。上传前由
  `_smooth_reference_pauses` 把内部 ≥120ms 的静音压到 40ms（保留首尾），不改动
  语音内容与转写稿。**注意**：线上这一段用的是 `Elyn`，用户已确认“卡顿”与本条无关。
- 实测（pro，整句 62 字，IndexTTS 2.5）：单次调用 5.96s，音频内部 ≥50ms 停顿 0 处，
  证明停顿必须由后处理插入。逐分句方案是 22 次调用、约 108s；方案 B 把这段降到
  5 次调用。
- 单测：`tests/unit/test_pause_plan.py`（只切句末、数字/域名不误切、长句安全阀、
  整句一次调用 + 句内只在真实静音处延长）与 `tests/unit/test_pause_align.py`
  （标点层级、数字/URL 跳过、真实静音延长、连续语音不切词、词内噪声不算停顿）。

#### 句内停顿不得切词（2026-10，修正“卡顿”）

- 现象：用户指出句间停顿“处理很好”，但句内有卡顿——“过去”、“TradingAgents”结尾。
- 根因：旧实现用 `_valleys` 找“相对局部峰值的低能量谷”（ratio 0.01–0.04），
  这种相对判定会把**音节内部**的低声区当成停顿点：塞音闭塞、擦音（`ts`）、
  音节间下沉都在 −15 ~ −25dB，相对峰值却很低。插进去的是纯零数组，等于把字切断。
- 证据（whisper 词级时间戳 + 包络/F0 复测，22050Hz 线上音频）：
  - “过去”前 11.284s 被插入 140ms 纯零，静音落在“因为”内 / “过去”之前；
  - “TradingAgents”结尾 21.262s 被插入 200ms 纯零，正好切在词尾擦音 `ts` 中间；
  - 原始合成音频里这两处根本没有 ≥60ms 静音：`raw_s2` 真实静音 0 处，
    `raw_s3` 只有逗号后的 1 处 70ms。旧算法却在 −16.8dB（F0 236Hz，仍在发声）
    的 1.322s 与 −15~−25dB 无 F0 的 5.797s 处下手。
- 修复：`pause_align` 改为 `_quiet_runs`——以**相对整条 clip 峰值的绝对阈值
  −38dB** 找静音段，要求 ≥60ms（3 个连续 5ms 帧），搜索窗口 ±0.35s，只在静音段
  **中心**延长，延长量 = 目标 − 已有；找不到静音就**跳过**该标点，不再“退而求其次
  插在最安静的帧”。
- 效果：`audition_fixed.wav`（同一段，26.67s）内插由 9 处降到 2 处（184/175ms，
  均在真实静音里），“过去”和“Agents”附近零插入；4 个句间停顿 529/677/536/485ms
  保持不变。
- 代价：逗号停顿从“几乎每处都有”变成“只在该处真有停顿时才有”。要两者兼得需
  引入词级对齐（whisper word timestamps）后再插静音，暂未实施。
- 回归保护：`test_short_closures_are_never_cut`（11 个 30ms 间隔 → 插入 0）、
  `test_noise_inside_a_word_is_not_a_pause`（词内 200ms 低电平噪声 → 插入 0）、
  `test_no_pause_is_cut_into_continuous_speech`（无真静音 → 时长不变）。

#### 术语：ZSD（零值拼接断字）

后续讨论统一用这个叫法，别再说“卡顿”“jitter”这类模糊词。

- **中文**：零值拼接断字。
- **英文缩写**：**ZSD** = *zero-fill splice dropout*。
- **定义**：在后处理阶段把一段**纯零样本**当作停顿插进已合成的语音，且插入边界落在
  发声段内部（浊音/擦音），导致音节被截断、或一个擦音被拆成两段。
- **两个子类型**：
  - **ZSD-V**（voiced）：边界落在浊音里 → 听成“字被吃掉半截”。
    例：11.124s，“因为”的尾部被 167ms 零值切开。
  - **ZSD-F**（fricative）：边界夹在两个擦音之间 → 听成同一个音重复了一次、
    像口吃。例：21.260s，Agents 的 `/s/` 与 Star 的 `/s/` 被 214ms 零值隔开，
    听感是“Agents-s … s-tar”。
- **判定特征**（可自动检测）：≥40ms 连续 `sample == 0`，且紧邻 20ms 内满足
  `RMS > 0.004`（有能量）或 `过零率 < 0.4`（浊音）；纯句间停顿不算。
- **不是这些**（容易混）：
  - *click / pop*（爆音）：边界有电平突变，本案例边界样本≈0，实测无爆音；
  - *network dropout*（网络丢音）：随机发生、跨整段，不会每次都同一点；
  - *jitter*：时间/时长抖动，只改停顿长短（本项目 `jitter=0.06`），不移动插入点；
  - *model glitch / repetition*：模型自身重复，换 seed 会消失；ZSD 换 seed 仍在原标点。
- 根因不是“算法随机”，而是 `_expected_times` 的**字符权重估位误差**（拉丁字母按
  0.32/字母，`TradingAgents` 估 4.2 个音节单位、实际约 3 个），再被旧 `_valleys`
  的“相对低能量谷”挑中擦音/闭塞。故 ZSD 是**确定性**的，所以每次卡在同一处。

### 与规格的差异 / 后续

- 演播段间停顿仍由**服务端 sleep** 实现；P1 的 Web Audio 时钟只用于播放进度、暂停 offset
  与抢话 offset，尚未把停顿调度迁到客户端。
- 段落额外停顿、章节暂停、手工 `（停顿 1 秒）` / `<break>` 语法尚未解析（P3）。
- 首尾静音裁剪阈值是相对峰值 -45dB；若某引擎底噪更高则不裁剪（宁长勿短）。
- P2 起点：附和音轨（手工板 + 时间轴 + 导出）、自动触发开关。
- P3 起点：资产库 + `scripts/make_asset_pack.py` + cue 解析 + BGM/氛围实时播放 +
  soundboard + 导出 ducking。
