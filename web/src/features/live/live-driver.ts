// 在线演播驱动：与后端 /ws/live/{session_id} 的帧协议，以及麦克风采集。
// 服务器 → 客户端：JSON 文本帧；audio 帧之后紧接一帧携带完整 WAV 的二进制帧（可能先于 JSON 头到达，需缓冲）。
// 客户端 → 服务器：控制 JSON 帧；录音/抢话期间发送 PCM16 单声道 16kHz 的二进制帧。
// P1：AI 播放与麦克风采集共用同一个 AudioContext（48kHz），播放走 AudioBufferSourceNode；
// 抢话时 AI 下行 duck 到 -12dB，人声作为 overlay 轨单独送到服务端，导出时再混回本段。
import type { TranslatorFn } from '@astryxdesign/core/i18n';
import type { LiveAsrStatus, LiveLongPause } from './live-api';

const SAMPLE_RATE = 48000;
const DUCK_DB = -12;
const DUCK_DOWN_MS = 80;
const DUCK_UP_MS = 250;
const PROGRESS_INTERVAL_MS = 100;

export interface LiveSegmentStartFrame {
  index: number;
  source: string;
  speaker: string;
  text: string;
  resolved_voice: string;
}

export interface LiveRecordStartFrame {
  index: number;
  target_text: string;
  asr_enabled: boolean;
  asr_ready: boolean;
}

export interface LiveSegmentDoneFrame {
  index: number;
  source: string;
  audio_url: string | null;
  // 服务端回写的最终文本（现场演绎按识别结果通过时，会与脚本不同）。
  text?: string;
  // 句内 >1.2s 的长停顿：只做提示，是否压缩由用户确认。
  long_pauses?: LiveLongPause[];
}

export interface LiveOverlayFrame {
  index: number;
  overlay_id: string;
  offset_ms: number;
  duration_ms: number;
  audio_url?: string;
}

export interface LiveDriverCallbacks {
  onState: (state: string) => void;
  onSegmentStart: (frame: LiveSegmentStartFrame) => void;
  onRecordStart: (frame: LiveRecordStartFrame) => void;
  onAsrProgress: (status: LiveAsrStatus) => void;
  onAsrPartial: (text: string) => void;
  onAlignment: (ratio: number, matched: number, total: number) => void;
  onSegmentDone: (frame: LiveSegmentDoneFrame) => void;
  // 后台预生成完成（只更新行状态，不弹提示）。
  onSegmentPrefetched?: (frame: LiveSegmentDoneFrame) => void;
  onFinished: (audioUrl: string | null) => void;
  onError: (message: string) => void;
  // discard=false 表示只重播：本地不要清空已有音频。
  onRestart: (toIndex: number, discard: boolean) => void;
  onHint: (message: string, isError?: boolean) => void;
  onMicChange: (active: boolean) => void;
  // AI 播放进度（Web Audio 时钟），用于时间轴走针。
  onPlaybackProgress?: (index: number, offsetSeconds: number) => void;
  // AI 是否真的在出声（用于禁用抢话按钮：状态先到、音频后到）。
  onPlaybackActive?: (active: boolean, index: number) => void;
  // 抢话开始/结束（UI 按钮态）。
  onOverlayChange?: (active: boolean, index: number) => void;
  // 服务端已保存一条抢话录音。
  onOverlaySaved?: (frame: LiveOverlayFrame) => void;
}

// 服务器下发的 JSON 帧字段（仅列出会用到的）。
interface LiveFrame {
  type: string;
  state?: string;
  index?: number;
  source?: string;
  speaker?: string;
  text?: string;
  resolved_voice?: string;
  target_text?: string;
  asr_enabled?: boolean;
  asr_ready?: boolean;
  reason?: string;
  ratio?: number;
  matched?: number;
  total?: number;
  audio_url?: string | null;
  long_pauses?: LiveLongPause[];
  message?: string;
  to_index?: number;
  discard?: boolean;
  status?: string;
  progress?: number;
  error?: string;
  offset_ms?: number;
  duration_ms?: number;
  overlay_id?: string;
}

export interface LiveDriverOptions {
  sessionId: string;
  audio: HTMLAudioElement;
  translate: TranslatorFn;
  // 由页面在每次渲染刷新，避免驱动持有陈旧的闭包。
  callbacks: { current: LiveDriverCallbacks | null };
  // 选定的输入设备；缺省（或空串）时用系统默认麦克风。
  micDeviceId?: string;
}

export class LiveDriver {
  private ws: WebSocket | null = null;
  private serverState = 'IDLE';
  private currentIndex = -1;
  private micEnabled = false;
  private micDeviceId = '';
  private mediaStream: MediaStream | null = null;
  // 播放与采集共用的单一 AudioContext（48kHz，采集端再降采样到 16k 上行）。
  private audioCtx: AudioContext | null = null;
  private scriptProcessor: ScriptProcessorNode | null = null;
  private audioWorkletNode: AudioWorkletNode | null = null;
  private captureSource: MediaStreamAudioSourceNode | null = null;
  private captureSink: GainNode | null = null;
  private audioWorkletReady = false;
  // 某些来源（例如带自签名证书的局域网 IP）会拒绝加载 blob 形式的 worklet，
  // 一旦失败就固定退回 ScriptProcessor，避免每段录音都重试导致延迟。
  private workletUnavailable = false;
  private pendingWavBlob: ArrayBuffer | null = null;
  private pendingAudioIndex: number | null = null;
  private micPermissionGranted = false;
  private pauseRequested = false;

  // ── 播放状态（Web Audio 时钟）──
  private playbackSource: AudioBufferSourceNode | null = null;
  private playbackGain: GainNode | null = null;
  private playbackBuffer: AudioBuffer | null = null;
  private playbackIndex = -1;
  // 播放起点对应的音频内偏移（秒）；暂停/继续用它续播。
  private playbackOffsetBase = 0;
  // ctx.currentTime 与偏移的对应关系：offset = ctx.currentTime - playbackStartedAt + base。
  private playbackStartedAt = 0;
  private progressTimer: number | null = null;

  // ── 抢话状态 ──
  private overlayActive = false;
  private overlayIndex = -1;
  private overlayStartedAt = 0;

  private readonly sessionId: string;
  private readonly audio: HTMLAudioElement;
  private readonly translate: TranslatorFn;
  private readonly callbacks: { current: LiveDriverCallbacks | null };

  constructor(options: LiveDriverOptions) {
    this.sessionId = options.sessionId;
    this.audio = options.audio;
    this.translate = options.translate;
    this.callbacks = options.callbacks;
    this.micDeviceId = options.micDeviceId ?? '';
  }

  /** 切换输入设备；正在录音时先关麦，下一段录音会用新设备。 */
  setMicDevice(deviceId: string): void {
    const next = deviceId || '';
    if (next === this.micDeviceId) return;
    this.micDeviceId = next;
    if (this.micEnabled) this.stopMic();
  }

  /** 构造 getUserMedia 的音频约束，统一带上已选设备。 */
  private micConstraints(sampleRate: number, extra: MediaTrackConstraints = {}): MediaStreamConstraints {
    const audio: MediaTrackConstraints = { channelCount: 1, sampleRate: { ideal: sampleRate }, ...extra };
    if (this.micDeviceId) {
      audio.deviceId = { exact: this.micDeviceId };
    }
    return { audio };
  }

  get state(): string {
    return this.serverState;
  }

  isOpen(): boolean {
    return !!this.ws && this.ws.readyState === WebSocket.OPEN;
  }

  isOverlayActive(): boolean {
    return this.overlayActive;
  }

  connect(startIndex: number | null = null): void {
    // 重录会复用同一个驱动实例重连；先把上一条连接关掉，避免两条 WS 抢同一会话。
    if (this.ws) {
      this.ws.onclose = null;
      this.ws.close();
      this.ws = null;
    }
    const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
    // 显式传入起点（含 0）才是“重录”：服务端据此丢掉该段及之后的旧音频。
    const query = startIndex === null ? '' : `?start_index=${Math.max(0, startIndex)}`;
    const url = `${proto}//${location.host}/ws/live/${this.sessionId}${query}`;
    const ws = new WebSocket(url);
    ws.binaryType = 'arraybuffer';
    ws.onopen = () => this.callbacks.current?.onHint(this.translate('@yovoice.live.connected'));
    ws.onmessage = (event: MessageEvent) => this.onMessage(event);
    ws.onerror = () => this.callbacks.current?.onHint(this.translate('@yovoice.live.connectError'), true);
    ws.onclose = () => {
      // ERROR 时保留服务端下发的具体错误信息，不要用“连接已断开”覆盖。
      if (this.serverState !== 'FINISHED' && this.serverState !== 'ERROR') {
        this.callbacks.current?.onHint(this.translate('@yovoice.live.disconnected'));
      }
      this.stopMic();
      this.stopPlayback();
    };
    this.ws = ws;
  }

  close(): void {
    this.abortOverlay();
    this.stopMic();
    this.stopPlayback();
    if (this.ws) {
      // 主动关闭时不提示“连接已断开”。
      this.ws.onclose = null;
      this.ws.close();
      this.ws = null;
    }
    const ctx = this.audioCtx;
    this.audioCtx = null;
    if (ctx) void ctx.close().catch(() => undefined);
  }

  send(frame: Record<string, unknown>): void {
    if (this.isOpen()) this.ws?.send(JSON.stringify(frame));
  }

  // 在用户手势内预热 AudioContext：后续 AI 播放与麦克风采集都复用这个时钟。
  async prepareAudio(): Promise<void> {
    const ctx = this.ensureAudioCtx();
    if (!ctx) return;
    if (ctx.state !== 'running') await ctx.resume().catch(() => undefined);
  }

  // 请求麦克风权限，并在用户手势内预先创建/恢复 AudioContext，
  // 这样后续 RECORDING/抢话无需再等待一次点击即可开始采集。
  async requestMicPermission(): Promise<void> {
    if (this.micPermissionGranted) {
      await this.prepareAudio();
      return;
    }
    if (!window.isSecureContext) throw new Error('not a secure context');
    const probe = await navigator.mediaDevices.getUserMedia(this.micConstraints(16000));
    probe.getTracks().forEach(track => track.stop());
    this.micPermissionGranted = true;
    await this.prepareAudio();
  }

  // 暂停/继续：暂停时结束抢话、关麦并停住 AI 播放，恢复时从同一偏移续播。
  togglePause(): void {
    if (!this.isOpen()) return;
    const shouldResume = this.serverState === 'PAUSED' || this.pauseRequested;
    if (shouldResume) {
      this.pauseRequested = false;
      this.resumePlayback();
      this.send({ type: 'resume' });
    } else {
      this.pauseRequested = true;
      this.abortOverlay();
      this.stopMic();
      this.pausePlayback();
      this.send({ type: 'pause' });
    }
  }

  // 从某段重新开始：结束抢话、停麦、停播后通知服务器。
  // discard=false 表示只重播、保留已有音频（重新生成某条后从该段再放一遍）。
  requestRestart(index: number, discard = true): void {
    if (!this.isOpen()) return;
    this.abortOverlay();
    this.stopMic();
    this.stopPlayback();
    this.send({ type: 'restart_from', index, discard });
  }

  // 手动结束当前真人段（ASR 未启用或提前说完时使用）。
  // adoptAsr=true：用 ASR 识别结果覆盖原稿（现场演绎）。
  // keepScript=true：保留原稿，只收下录音。
  sendRecordDone(adoptAsr = false, keepScript = false): void {
    if (this.currentIndex < 0) return;
    this.send({
      type: 'record_done',
      index: this.currentIndex,
      adopt_asr: adoptAsr,
      keep_script: keepScript,
    });
  }

  // 立刻关麦：用户点「结束录音」后不该再往服务端推流。
  stopMicrophone(): void {
    this.stopMic();
  }

  // ── 抢话（真重叠）──

  canInterrupt(): boolean {
    return this.isOpen()
      && this.serverState === 'AI_SPEAKING'
      && !this.overlayActive
      && !!this.audioCtx
      && this.playbackSource !== null
      && this.playbackIndex >= 0;
  }

  // 按下抢话：记录 AI 当前偏移、duck AI、开麦并把 PCM 送上 overlay 轨。
  async startOverlay(): Promise<boolean> {
    if (!this.canInterrupt()) {
      if (this.serverState === 'AI_SPEAKING' && !this.overlayActive) {
        this.callbacks.current?.onHint(this.translate('@yovoice.live.interruptUnavailable'));
      }
      return false;
    }
    const index = this.playbackIndex;
    const offsetMs = Math.max(0, Math.round(this.currentOffsetSeconds() * 1000));
    this.overlayActive = true;
    this.overlayIndex = index;
    this.overlayStartedAt = performance.now();
    this.send({ type: 'overlay_start', index, offset_ms: offsetMs, preroll_ms: 0 });
    this.duck(true);
    this.callbacks.current?.onOverlayChange?.(true, index);
    this.callbacks.current?.onHint(this.translate('@yovoice.live.interruptActive'));
    await this.startMic();
    if (!this.overlayActive) {
      // 用户在授权麦克风期间已经松手，别把麦留在开启状态。
      this.stopMic();
      return false;
    }
    if (!this.micEnabled) {
      // 麦克风没起来：立刻收尾，别让服务端留一段空 overlay。
      this.send({ type: 'overlay_end', index, duration_ms: 0 });
      this.finishOverlayState();
      return false;
    }
    return true;
  }

  // 松开抢话：结束 overlay 轨，AI 恢复正常音量；AI 已播完时服务端会在收到后端后推进。
  endOverlay(): void {
    if (!this.overlayActive) return;
    const index = this.overlayIndex;
    const durationMs = Math.max(0, Math.round(performance.now() - this.overlayStartedAt));
    this.send({ type: 'overlay_end', index, duration_ms: durationMs });
    this.finishOverlayState();
  }

  // 暂停/重开/关闭时静默收尾；服务端在 pause/restart 时也会丢弃 overlay。
  abortOverlay(): void {
    if (!this.overlayActive) return;
    const index = this.overlayIndex;
    const durationMs = Math.max(0, Math.round(performance.now() - this.overlayStartedAt));
    this.send({ type: 'overlay_end', index, duration_ms: durationMs });
    this.finishOverlayState();
  }

  private finishOverlayState(): void {
    this.overlayActive = false;
    const index = this.overlayIndex;
    this.overlayIndex = -1;
    this.duck(false);
    this.callbacks.current?.onOverlayChange?.(false, index);
    // 抢话结束而服务端还没进入下一段（AI_SPEAKING）时，及时关麦。
    if (this.serverState !== 'RECORDING') this.stopMic();
  }

  private onMessage(event: MessageEvent): void {
    if (event.data instanceof ArrayBuffer) {
      // WAV 二进制帧：先缓冲，等 audio 头就位后再播放（两者顺序不固定）。
      this.pendingWavBlob = event.data;
      if (this.pendingAudioIndex !== null) {
        const index = this.pendingAudioIndex;
        this.pendingAudioIndex = null;
        void this.playAiAudio(index);
      }
      return;
    }
    if (typeof event.data !== 'string') return;
    let frame: LiveFrame;
    try { frame = JSON.parse(event.data) as LiveFrame; } catch { return; }

    switch (frame.type) {
      case 'state': {
        const state = frame.state ?? 'IDLE';
        this.serverState = state;
        if (state === 'RECORDING') void this.startMic();
        else this.stopMic();
        if (state === 'PAUSED' || state === 'ERROR' || state === 'IDLE') {
          // 服务端已丢弃 overlay（pause/restart）或会话结束，客户端保持同步。
          if (this.overlayActive) this.finishOverlayState();
        }
        this.callbacks.current?.onState(state);
        break;
      }
      case 'segment_start': {
        this.currentIndex = frame.index ?? -1;
        this.callbacks.current?.onSegmentStart({
          index: frame.index ?? 0,
          source: frame.source ?? 'tts',
          speaker: frame.speaker ?? '',
          text: frame.text ?? '',
          resolved_voice: frame.resolved_voice ?? '',
        });
        break;
      }
      case 'audio': {
        this.pendingAudioIndex = frame.index ?? 0;
        if (this.pendingWavBlob) {
          const index = this.pendingAudioIndex;
          this.pendingAudioIndex = null;
          void this.playAiAudio(index);
        }
        break;
      }
      case 'record_start':
        this.callbacks.current?.onRecordStart({
          index: frame.index ?? 0,
          target_text: frame.target_text ?? '',
          asr_enabled: !!frame.asr_enabled,
          asr_ready: !!frame.asr_ready,
        });
        this.callbacks.current?.onHint(this.translate('@yovoice.live.recordHint'));
        break;
      case 'record_auto_done':
        this.callbacks.current?.onHint(this.translate('@yovoice.live.recordAutoDone'));
        this.stopMic();
        break;
      case 'restart': {
        const to = frame.to_index ?? 0;
        this.currentIndex = to;
        this.stopMic();
        this.stopPlayback();
        this.callbacks.current?.onRestart(to, frame.discard !== false);
        break;
      }
      case 'overlay_started': {
        // 服务端已接受抢话；本地状态在 startOverlay 时已置位。
        break;
      }
      case 'overlay_saved': {
        this.callbacks.current?.onOverlaySaved?.({
          index: frame.index ?? 0,
          overlay_id: frame.overlay_id ?? '',
          offset_ms: frame.offset_ms ?? 0,
          duration_ms: frame.duration_ms ?? 0,
          audio_url: frame.audio_url ?? undefined,
        });
        this.callbacks.current?.onHint(this.translate('@yovoice.live.interruptSaved'));
        break;
      }
      case 'overlay_discarded': {
        this.callbacks.current?.onHint(this.translate('@yovoice.live.interruptDiscarded'));
        break;
      }
      case 'asr_progress':
        this.callbacks.current?.onAsrProgress(frame as LiveAsrStatus);
        break;
      case 'asr_unavailable':
        this.callbacks.current?.onAsrProgress({ status: 'disabled', progress: 0, message: frame.reason });
        break;
      case 'asr_partial':
        this.callbacks.current?.onAsrPartial(frame.text ?? '');
        break;
      case 'alignment':
        this.callbacks.current?.onAlignment(Number(frame.ratio ?? 0), frame.matched ?? 0, frame.total ?? 0);
        break;
      case 'segment_done':
        this.callbacks.current?.onSegmentDone({
          index: frame.index ?? 0,
          source: frame.source ?? 'tts',
          audio_url: frame.audio_url ?? null,
          text: typeof frame.text === 'string' ? frame.text : undefined,
          long_pauses: frame.long_pauses,
        });
        break;
      case 'segment_prefetched':
        // 后台预生成完成：只把该行点亮成“已生成/可试听”，不提示、不切段。
        this.callbacks.current?.onSegmentPrefetched?.({
          index: frame.index ?? 0,
          source: frame.source ?? 'tts',
          audio_url: frame.audio_url ?? null,
          long_pauses: frame.long_pauses,
        });
        break;
      case 'finished':
        this.abortOverlay();
        this.stopPlayback();
        this.serverState = 'FINISHED';
        this.callbacks.current?.onFinished(frame.audio_url ?? null);
        break;
      case 'error':
        this.abortOverlay();
        this.stopMic();
        this.stopPlayback();
        this.serverState = 'ERROR';
        this.callbacks.current?.onError(frame.message ?? '');
        break;
    }
  }

  // ── AI 播放（Web Audio，失败时回退 <audio>）──

  private ensureAudioCtx(): AudioContext | null {
    if (this.audioCtx) return this.audioCtx;
    const Ctor: typeof AudioContext | undefined = typeof AudioContext !== 'undefined'
      ? AudioContext
      : (globalThis as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
    if (!Ctor) return null;
    try {
      this.audioCtx = new Ctor({ sampleRate: SAMPLE_RATE, latencyHint: 'interactive' });
    } catch {
      this.audioCtx = new Ctor({ latencyHint: 'interactive' });
    }
    return this.audioCtx;
  }

  private async playAiAudio(index: number): Promise<void> {
    if (!this.pendingWavBlob) return;
    const raw = this.pendingWavBlob;
    this.pendingWavBlob = null;
    this.stopSource(true);
    this.playbackIndex = index;
    this.playbackOffsetBase = 0;
    const ctx = this.ensureAudioCtx();
    if (!ctx) { this.playViaElement(index, raw); return; }
    try {
      if (ctx.state === 'suspended') await ctx.resume().catch(() => undefined);
      const buffer = await ctx.decodeAudioData(raw.slice(0));
      // 解码期间可能已切到下一段、重开或被关闭。
      if (this.playbackIndex !== index) return;
      this.playbackBuffer = buffer;
      this.callbacks.current?.onHint(this.translate('@yovoice.live.playing', { n: index + 1 }));
      if (this.pauseRequested || this.serverState === 'PAUSED') {
        this.callbacks.current?.onHint(this.translate('@yovoice.live.pausedHint'));
        this.relayProgress(index, 0);
        return;
      }
      this.startSourceAt(0);
    } catch (error) {
      console.warn('Web Audio 解码失败，退回 <audio> 播放', error);
      this.playbackBuffer = null;
      this.playViaElement(index, raw);
    }
  }

  // 从给定偏移开始播放当前 buffer；替换旧 source 时不会误发 ai_finished。
  private startSourceAt(offsetSeconds: number): void {
    const ctx = this.audioCtx;
    const buffer = this.playbackBuffer;
    if (!ctx || !buffer) return;
    this.stopSource(false);
    const maxOffset = Math.max(0, buffer.duration - 0.01);
    const offset = Math.min(Math.max(0, offsetSeconds), maxOffset);
    const source = ctx.createBufferSource();
    source.buffer = buffer;
    const gain = ctx.createGain();
    gain.gain.value = this.overlayActive ? duckGain() : 1;
    source.connect(gain).connect(ctx.destination);
    source.onended = () => {
      if (this.playbackSource !== source) return;
      this.playbackSource = null;
      this.playbackGain = null;
      source.disconnect();
      gain.disconnect();
      this.stopProgressTimer();
      this.relayProgress(this.playbackIndex, buffer.duration);
      this.callbacks.current?.onPlaybackActive?.(false, this.playbackIndex);
      this.send({ type: 'ai_finished', index: this.playbackIndex });
    };
    this.playbackSource = source;
    this.playbackGain = gain;
    this.playbackOffsetBase = offset;
    this.playbackStartedAt = ctx.currentTime;
    source.start(0, offset);
    this.startProgressTimer();
    this.relayProgress(this.playbackIndex, offset);
    this.callbacks.current?.onPlaybackActive?.(true, this.playbackIndex);
  }

  private stopSource(clearBuffer: boolean): void {
    const source = this.playbackSource;
    const wasPlaying = source !== null;
    const index = this.playbackIndex;
    this.playbackSource = null;
    if (source) {
      try { source.stop(); } catch { /* 已停止 */ }
      source.disconnect();
    }
    if (this.playbackGain) { this.playbackGain.disconnect(); this.playbackGain = null; }
    this.stopProgressTimer();
    if (wasPlaying) this.callbacks.current?.onPlaybackActive?.(false, index);
    if (clearBuffer) {
      this.playbackBuffer = null;
      this.playbackOffsetBase = 0;
      this.playbackStartedAt = 0;
    }
  }

  private pausePlayback(): void {
    if (!this.playbackSource) {
      if (!this.audio.paused) {
        this.audio.pause();
        this.callbacks.current?.onPlaybackActive?.(false, this.playbackIndex);
      }
      return;
    }
    this.playbackOffsetBase = this.currentOffsetSeconds();
    this.stopSource(false);
    this.relayProgress(this.playbackIndex, this.playbackOffsetBase);
  }

  private resumePlayback(): void {
    const ctx = this.ensureAudioCtx();
    if (!ctx) {
      void this.audio.play().catch(() => undefined);
      return;
    }
    void ctx.resume().catch(() => undefined);
    if (this.playbackBuffer && !this.playbackSource) {
      this.startSourceAt(this.playbackOffsetBase);
    } else if (!this.playbackBuffer && this.audio.src && this.audio.paused) {
      // 回退 <audio> 路径的续播。
      void this.audio.play()
        .then(() => this.callbacks.current?.onPlaybackActive?.(true, this.playbackIndex))
        .catch(() => undefined);
    }
  }

  private stopPlayback(): void {
    this.stopSource(true);
    this.playbackIndex = -1;
    this.audio.pause();
    this.audio.removeAttribute('src');
    this.audio.load();
  }

  private currentOffsetSeconds(): number {
    if (this.playbackSource && this.audioCtx) {
      return Math.max(0, this.audioCtx.currentTime - this.playbackStartedAt + this.playbackOffsetBase);
    }
    return this.playbackOffsetBase;
  }

  private startProgressTimer(): void {
    this.stopProgressTimer();
    this.progressTimer = window.setInterval(() => {
      if (!this.playbackSource) return;
      this.relayProgress(this.playbackIndex, this.currentOffsetSeconds());
    }, PROGRESS_INTERVAL_MS);
  }

  private stopProgressTimer(): void {
    if (this.progressTimer !== null) {
      window.clearInterval(this.progressTimer);
      this.progressTimer = null;
    }
  }

  private relayProgress(index: number, offsetSeconds: number): void {
    if (index < 0) return;
    const duration = this.playbackBuffer?.duration;
    const value = duration ? Math.min(offsetSeconds, duration) : offsetSeconds;
    this.callbacks.current?.onPlaybackProgress?.(index, Math.max(0, value));
  }

  // AI 音量：抢话时压低，松开后线性恢复。
  private duck(active: boolean): void {
    const target = active ? duckGain() : 1;
    const gain = this.playbackGain;
    const ctx = this.audioCtx;
    if (gain && ctx) {
      const now = ctx.currentTime;
      const ramp = (active ? DUCK_DOWN_MS : DUCK_UP_MS) / 1000;
      gain.gain.cancelScheduledValues(now);
      gain.gain.setValueAtTime(gain.gain.value, now);
      gain.gain.linearRampToValueAtTime(target, now + ramp);
    }
    // 回退路径没有 GainNode，只能直接改元素音量。
    this.audio.volume = target;
  }

  private playViaElement(index: number, raw: ArrayBuffer): void {
    const blob = new Blob([raw], { type: 'audio/wav' });
    const url = URL.createObjectURL(blob);
    const player = this.audio;
    player.pause();
    player.src = url;
    player.volume = this.overlayActive ? duckGain() : 1;
    this.callbacks.current?.onHint(this.translate('@yovoice.live.playing', { n: index + 1 }));
    const onEnded = () => {
      player.removeEventListener('ended', onEnded);
      URL.revokeObjectURL(url);
      this.callbacks.current?.onPlaybackActive?.(false, index);
      this.send({ type: 'ai_finished', index });
    };
    player.addEventListener('ended', onEnded);
    if (this.pauseRequested || this.serverState === 'PAUSED') {
      this.callbacks.current?.onHint(this.translate('@yovoice.live.pausedHint'));
    } else {
      void player.play()
        .then(() => this.callbacks.current?.onPlaybackActive?.(true, index))
        .catch(() => this.send({ type: 'ai_finished', index }));
    }
  }

  // ── 麦克风采集 ──

  private async startMic(): Promise<void> {
    if (this.micEnabled) return;
    try {
      this.mediaStream = await navigator.mediaDevices.getUserMedia(
        this.micConstraints(SAMPLE_RATE, { echoCancellation: true, noiseSuppression: true }),
      );
      const ctx = this.ensureAudioCtx();
      if (!ctx) throw new Error('AudioContext unavailable');
      if (ctx.state !== 'running') await ctx.resume().catch(() => undefined);
      this.captureSource = ctx.createMediaStreamSource(this.mediaStream);
      this.captureSink = ctx.createGain();
      this.captureSink.gain.value = 0;
      this.micEnabled = true;

      if (ctx.audioWorklet && !this.workletUnavailable) {
        if (!this.audioWorkletReady) {
          try {
            const moduleUrl = this.workletModuleUrl();
            await ctx.audioWorklet.addModule(moduleUrl);
            URL.revokeObjectURL(moduleUrl);
            this.audioWorkletReady = true;
          } catch (error) {
            // 退回到 ScriptProcessorNode：功能等价，只是延迟略高。
            this.workletUnavailable = true;
            console.warn('AudioWorklet 不可用，改用 ScriptProcessor 采集麦克风', error);
          }
        }
      }
      if (ctx.audioWorklet && this.audioWorkletReady) {
        const node = new AudioWorkletNode(ctx, 'cap', { numberOfInputs: 1, numberOfOutputs: 1, outputChannelCount: [1] });
        node.port.onmessage = (event: MessageEvent) => {
          const data = event.data as { buffer?: ArrayBuffer; sampleRate?: number } | null;
          if (data?.buffer) this.sendPcm16(new Int16Array(data.buffer), data.sampleRate || (this.audioCtx?.sampleRate ?? SAMPLE_RATE));
        };
        this.audioWorkletNode = node;
        this.captureSource.connect(node);
        node.connect(this.captureSink).connect(ctx.destination);
      } else {
        const processor = ctx.createScriptProcessor(2048, 1, 1);
        processor.onaudioprocess = (event: AudioProcessingEvent) => {
          if (!this.micEnabled) return;
          this.sendFloatPcm(event.inputBuffer.getChannelData(0), this.audioCtx?.sampleRate ?? SAMPLE_RATE);
        };
        this.scriptProcessor = processor;
        this.captureSource.connect(processor);
        processor.connect(this.captureSink).connect(ctx.destination);
      }
      this.callbacks.current?.onMicChange(true);
      this.callbacks.current?.onHint(this.translate('@yovoice.live.micOn'));
    } catch (error) {
      this.micEnabled = false;
      this.callbacks.current?.onHint(this.translate('@yovoice.live.micError', { reason: (error as Error).message }), true);
    }
  }

  private stopMic(): void {
    if (!this.micEnabled && !this.mediaStream && !this.audioWorkletNode && !this.scriptProcessor) return;
    this.micEnabled = false;
    if (this.scriptProcessor) { this.scriptProcessor.onaudioprocess = null; this.scriptProcessor.disconnect(); this.scriptProcessor = null; }
    if (this.audioWorkletNode) { this.audioWorkletNode.port.onmessage = null; this.audioWorkletNode.disconnect(); this.audioWorkletNode = null; }
    if (this.captureSource) { this.captureSource.disconnect(); this.captureSource = null; }
    if (this.captureSink) { this.captureSink.disconnect(); this.captureSink = null; }
    if (this.mediaStream) { this.mediaStream.getTracks().forEach(track => track.stop()); this.mediaStream = null; }
    this.callbacks.current?.onMicChange(false);
  }

  private workletModuleUrl(): string {
    const source = `
      class P extends AudioWorkletProcessor {
        constructor() { super(); this.b = new Int16Array(1024); this.o = 0; }
        process(inputs) {
          const i = inputs[0] && inputs[0][0]; if (!i) return true;
          for (let j = 0; j < i.length; j++) {
            this.b[this.o++] = Math.max(-1, Math.min(1, i[j])) * 32767;
            if (this.o === this.b.length) {
              const c = this.b; this.b = new Int16Array(1024); this.o = 0;
              this.port.postMessage({ buffer: c.buffer, sampleRate }, [c.buffer]);
            }
          }
          return true;
        }
      }
      registerProcessor("cap", P);
    `;
    const url = URL.createObjectURL(new Blob([source], { type: 'application/javascript' }));
    return url;
  }

  private sendFloatPcm(samples: Float32Array, sampleRate: number): void {
    const out = sampleRate !== 16000 ? this.downsample(samples, sampleRate, 16000) : samples;
    const pcm = new Int16Array(out.length);
    for (let i = 0; i < out.length; i++) pcm[i] = Math.max(-1, Math.min(1, out[i])) * 0x7fff;
    this.sendPcm16(pcm, 16000);
  }

  private sendPcm16(samples: Int16Array, sampleRate: number): void {
    if (!this.micEnabled || !this.isOpen()) return;
    if (sampleRate === 16000) { this.ws?.send(samples.buffer); return; }
    const floats = new Float32Array(samples.length);
    for (let i = 0; i < samples.length; i++) floats[i] = samples[i] / 32768;
    this.sendFloatPcm(floats, sampleRate);
  }

  private downsample(buffer: Float32Array, fromRate: number, toRate: number): Float32Array {
    if (fromRate === toRate) return buffer;
    const ratio = fromRate / toRate;
    const newLen = Math.round(buffer.length / ratio);
    const result = new Float32Array(newLen);
    let offset = 0;
    for (let i = 0; i < newLen; i++) {
      const next = Math.round((i + 1) * ratio);
      let acc = 0;
      let count = 0;
      for (let j = offset; j < next && j < buffer.length; j++) { acc += buffer[j]; count++; }
      result[i] = count > 0 ? acc / count : 0;
      offset = next;
    }
    return result;
  }
}

// -12dB ≈ 0.251；单独抽出来，duck 包络与回退播放共用。
function duckGain(): number {
  return Math.pow(10, DUCK_DB / 20);
}
