# 情绪与语调演绎：分层表演模型（设计规格）

> 目的：让长播客不再是“一种语调念到底”，并且双主持人在同一段里情绪/韵律能对上。
> 本文只给设计与原理，P0 尚未实施。

## 0. 背景：问题拆成三层

用户的原话是“长时间播客不可能只用一种语调，真人的语调/停顿起伏都比较大，双人播客会在情绪和语调上对不上”。把它拆成可测量的三层，避免只调一个形容词：

| 层 | 声学对应 | 现有手段 |
|---|---|---|
| 情绪色彩（像不像在“演”） | 音高上下限、重音位置、音色明暗 | IndexTTS `emotionText` / `emotions[8]` / `emotionVoiceId` / `emotionStrength` |
| 语速（赶不赶） | 音节时长、句内密度 | `speed`（IndexTTS 原生） |
| 呼吸（停不停） | 静音长度、停顿分布 | `pause_plan` + `pause_align` |

三者必须一起动。只加情绪不加语速，会像“用平铺的节奏硬挤表情”；只加停顿不加情绪，会像“播音腔念稿”。这是本设计的第一条原理。

## 1. 现状盘点（先说清楚哪些已经有、哪些被丢掉了）

已经有的：

- 引擎能力：`yovoice serve` 的 `/v1/generate` 完整支持 `emotionVoiceId / emotionText / inferEmotion / emotionStrength / emotions[8] / randomEmotion / speed / seed / temperature …`（八维顺序：高兴、愤怒、悲伤、害怕、厌恶、低落、惊讶、平静）。
- 界面能力：`web/src/features/create/inspector.tsx` 已有 12 个情绪预设、八维滑杆、情绪描述、强度滑杆、情绪参考音色；角色库沿用同一套 settings。

被丢掉的（真正的缺口）：

- `YovoiceRemoteEngine._call_remote` 的 payload 只有 `text / modelId / voiceId / referenceText / speed`，**所有情绪字段在服务端被静默丢弃**，界面调了也不生效。
- `PodcastSegment` 只有 `speed / speed_modifier`，没有情绪字段；演播厅会话段同理，只刷新 `speed`。
- `seed` 默认 `None`，每次重生成都换随机种子 → 同一句“重新生成”后像换了个人，长文一致性无从谈起。

## 2. 原理

### 2.1 IndexTTS 的情绪是三选一，不是叠加

- **文本描述**（`emotionText`）：模型理解语义后自己决定怎么演，最自然，粒度最粗（整句一个味道）。
- **八维向量**（`emotions`）：显式可控，但维度之间不独立：`happy` 和 `sad` 同时给会互相抵消，`surprised` 给多会抢重音。实践上“一主一辅”最稳。
- **情绪参考音频**（`emotionVoiceId`）：从另一条录音里“借演绎”，音色和情绪会部分耦合，最像真人，但需要每个角色准备多条参考。

`emotionStrength` 是“演技力度”：0 ≈ 中性，0.5 ≈ 明显，>0.8 逐渐夸张并伴随音色漂移。安全区 **0.3–0.7**。

### 2.2 双人“对不上”不是音色问题，是韵律基线差

两个人音色不同是应该的；听感“对不上”通常是一个人在兴奋（F0 跨度大、语速快、停顿短），另一个人还在平铺（跨度小、语速慢、停顿长）。所以一致性不能靠“把两人调成同一个情绪向量”，而要靠：

> **同一场共享韵律基线（场色），各自再叠加角色偏移。**

### 2.3 长文一致性靠两件事：固定 seed + 参数随段落盘

模型对同一文本不是确定性的。重生成某一段时，若 seed 变了、情绪参数没存，听起来就像换人。所以每个段必须记住“当时是怎么演的”，重生成默认复用。

### 2.4 情绪会改语速，进而改停顿落点

`pause_align` 现在用 ±0.35s 窗口找真实静音。语速 0.9 后句子变长、标点的实际位置后移。窗口必须随语速缩放（`_MAX_SEARCH_S / speed`），否则会开始漏插或错插。

## 3. 分层模型

```
Show（整场）       : 情绪基调、seed 策略、停顿风格
└ Act（场/章节）   : 共享韵律基线（速度系数、停顿系数、情绪偏移）——一致性锚
  └ Segment（段）  : 情绪预设/向量、强度、语速、停顿系数、locked
Character（角色）  : 基线（baseEmotion、baseSpeed、baseStrength、basePauseScale）
```

有效参数（高优先级覆盖低）：

```
segment override  >  act baseline + offset  >  character base  >  show default
speed = clamp(char.baseSpeed * act.speedScale * seg.speed, 0.5, 2.0)
strength = clamp(char.baseStrength + act.strengthOffset + seg.strengthDelta, 0.0, 0.8)
emotion = seg.vector ?? seg.preset ?? (char.baseEmotion + act.emotionOffset)
```

要点：

- **场是唯一的共享层**：同场两人用同一个 `act.speedScale / act.pauseScale`，音色与情绪各自保留。这样“一个人兴奋、一个人平铺”会被场基线拉回同一节奏区间。
- **段可锁定**：人工调好的句子打 `locked`，自动标注和“按场统一”都不覆盖。
- **角色基线跟着角色走**：宽粉偏“温和”，Aaron 偏“干脆”，是角色设定，不是每场重调。

## 4. 演绎预设（给主播用的词汇，不是滑杆）

把 12 个情绪预设再包一层“说话方式”预设，每个预设 = `(主情绪, 强度, 语速系数, 停顿系数)`：

| 预设 | 向量（主/辅） | 强度 | 语速 | 停顿 |
|---|---|---|---|---|
| 讲解 explain | calm 0.45 | 0.55 | 0.98 | 1.1 |
| 叙述 narrate | calm 0.35 + happy 0.1 | 0.5 | 1.0 | 1.15 |
| 强调 emphasize | calm 0.4 + surprised 0.25 | 0.6 | 0.92 | 1.2 |
| 提问 ask | surprised 0.3 + calm 0.2 | 0.55 | 1.0 | 1.2 |
| 总结 conclude | calm 0.5 + melancholy 0.1 | 0.5 | 0.95 | 1.25 |
| 转场 transition | calm 0.4 | 0.45 | 1.02 | 1.1 |
| 兴奋 excited | happy 0.55 + surprised 0.15 | 0.65 | 1.08 | 0.85 |
| 压低 low-key | melancholy 0.3 + calm 0.3 | 0.5 | 0.94 | 1.3 |
| 自嘲 ironic | happy 0.25 + melancholy 0.2 | 0.5 | 1.0 | 1.1 |

UI 只需要让用户选“这一段是讲解 / 强调 / 提问”，滑杆放在高级设置里。滑杆越多，用户越会调出怪音。

## 5. 参数落点（引擎映射）

| 本系统 | yovoice `/v1/generate` | 其它引擎降级 |
|---|---|---|
| emotionText | `emotionText` | qwen/omnivoice `instructions` |
| emotions[8] | `emotions` | 不支持 → 只用情绪参考音频 |
| strength | `emotionStrength` | minimax `emotion` |
| inferEmotion | `inferEmotion` | — |
| emotionVoiceId | `emotionVoiceId` | — |
| speed | `speed`（原生，保音高） | ffmpeg `atempo`（保音高） |
| seed | `seed` | 忽略并提示不可复现 |

传参位置：`PodcastSegment.performance` / 演播段 `seg["performance"]` → `generate_single_with_pauses(..., performance=...)` → `engine.generate_single(..., performance=...)` → 各引擎 payload。不要继续在 `speed` 上打补丁。

## 6. 自动标注：把稿子变成“表演谱”

用现有的 qwen（或任意 LLM）对整篇稿做一次只读批注：

```
输入：完整稿 + 角色列表 + 每个角色的基线
输出：{
  acts: [{startSeg, endSeg, label, speedScale, pauseScale, emotionOffset}],
  segments: [{index, preset, strength, speed, emphasisWords[], reason}]
}
```

- 只生成初稿，必须人工确认；“重新标注”不清除 `locked` 段。
- 分场优先用已有章节标记；没有章节就按话题转折（LLM 判断）切 3–6 个场。
- 明确的验收信号：同一篇稿标注前后，全场 F0 跨度的标准差应上升（起伏更大），而同场内两人 F0 跨度差应下降（更齐）。

## 7. 一致性闸门（可测，不靠耳朵）

每段合成后计算四个指标：

- F0 中位数（音高基线）
- F0 的 90–10 分位跨度（起伏大小）
- 语速 = 汉字数 / 语音时长（排除插入的静音）
- 停顿密度 = 每分钟 ≥60ms 静音段数

判定：

- 与角色基线比：`|ΔF0中位数| > 25Hz` 或 语速偏离 `> 20%` → 标记“**漂移**”
- 同场两人比：F0 跨度差 `> 40%` 或 语速差 `> 25%` → 标记“**对不上**”

UI 用黄标提示，提供两个动作：只重生成该段（沿用 seed 池换一个），或“按场统一”（把该段拉回场基线）。

## 8. seed 策略

- 生成时若 `seed` 为空：随机生成一个 32 位整数，**回写**到该段 settings 与 meta.json。
- 重生成默认沿用同一 seed；用户点“换一种演法”时换 seed 并记录，可对比保留。
- 导出时把每段的 performance + seed 写进 `performance.json`，保证成片可复现。

## 9. 分期与验收

| 阶段 | 内容 | 验收 |
|---|---|---|
| P0 | 打通管道：performance 字段 + 引擎透传 + seed 回写 | 同一句只改 `emotionText`（“兴奋” vs “低沉”），时长/F0 跨度显著不同；不改则与现在一致 |
| P1 | 角色基线 + 段级预设 UI（演播厅每段一个“演绎”按钮） | 两人同场选同一预设后，F0 跨度差从 >40% 降到 <20% |
| P2 | 情绪场 + LLM 自动标注 + 一致性闸门 | 全场 F0 跨度标准差上升 ≥20%，无段被标“漂移” |
| P3 | 情绪参考音频库（每角色 3–5 条）+ A/B 打分 | 情绪参考优先于文本描述时，主观偏好 ≥70% |

P0 是修 bug（现在设了不生效），可以先做；P1/P2 才是“情绪微调”的主体。

## 10. 风险与边界

- **音色漂移**：强度 >0.8 或八维给太满时，克隆音色会跑。上限压到 0.8，并在闸门里检测。
- **吐字不清**：`happy` 给太多会吃掉辅音。默认主情绪 ≤0.55。
- **情绪参考会带口音/噪声**：参考音频必须和音色参考同语言、同录音条件，否则“借来的演绎”会带杂质。
- **成本**：情绪参考音频每条要额外上传并缓存；`emotionVoiceId` 与 `voiceId` 分离后，缓存键要带两个 id。
- **与停顿修复的交互**：语速变化后 `pause_align` 的搜索窗口需按 `1/speed` 缩放；这是 P0 必须一起改的一行。
- **不做的事**：不做逐字情绪（模型不支持，且会让重音碎掉）；不做自动改稿（语义变化必须人来定）。
