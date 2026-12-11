// 在线演播（Live Studio）的 REST 接口封装与共享类型。
// 请求与页面同源，直接用 fetch；WebSocket 协议与麦克风采集见 live-driver.ts。

export type LiveSegmentSource = 'tts' | 'live';
export type LiveSegmentStatus = 'pending' | 'generating' | 'generated' | 'recorded' | 'missing' | 'error';

// 抢话（真重叠）：人在 AI 说话时插话，服务端把这段人声单独存成 overlay 音轨。
// offset_ms 是相对本段 AI 音频起点的偏移，导出时按该位置混回。
export interface LiveOverlay {
  id: string;
  file?: string;
  audio_url?: string;
  offset_ms: number;
  duration_ms: number;
  duck_db?: number;
  gain_db?: number;
}

// 句内长静音（>1.2s）：只做提示，压缩必须由用户确认后再调用。
export interface LiveLongPause {
  start_ms: number;
  duration_ms: number;
}

export interface LiveSegment {
  index: number;
  text: string;
  speaker: string;
  resolved_voice: string;
  source: LiveSegmentSource;
  status: LiveSegmentStatus;
  audio_url?: string | null;
  start_seconds?: number;
  pause_before_ms?: number;
  pause_after_ms?: number;
  overlays?: LiveOverlay[];
  long_pauses?: LiveLongPause[];
}

// Markdown 的 #/## 标题：作为章节起点，不参与朗读。
export interface LiveChapter {
  title: string;
  level: number;
  before_index: number;
  start_seconds?: number;
}

export interface LiveSession {
  session_id: string;
  title: string;
  created_at: string;
  segment_count: number;
  has_final: boolean;
  first_text: string;
}

// ASR 状态：/api/live/start 返回的 asr 字段与 ws 的 asr_progress / asr_unavailable 同构。
export interface LiveAsrStatus {
  status?: string;
  progress?: number;
  message?: string;
  error?: string;
  enabled?: boolean;
  ready?: boolean;
}

export interface LiveSessionDetail {
  session_id: string;
  title: string;
  created_at?: string;
  state?: string;
  segments: LiveSegment[];
  chapters?: LiveChapter[];
  total_seconds?: number;
  missing_voices?: string[];
  voice_bindings?: Record<string, string>;
  has_final?: boolean;
  final_audio_url?: string | null;
  m4a_audio_url?: string | null;
  chapters_json_url?: string | null;
  chapters_cue_url?: string | null;
}

export interface LiveStartResult {
  session_id: string;
  title: string;
  segments: LiveSegment[];
  chapters?: LiveChapter[];
  total_seconds?: number;
  live_speakers: string[];
  missing_voices?: string[];
  // 新建时的人工音色绑定（角色名小写 → 音色名）。
  voice_bindings?: Record<string, string>;
  asr_required: boolean;
  asr: LiveAsrStatus;
}

export interface LiveExportResult {
  session_id: string;
  filename: string;
  audio_url: string;
  duration_seconds?: number;
  chapters?: LiveChapter[];
  m4a_filename?: string | null;
  m4a_audio_url?: string | null;
  chapters_filename?: string;
  chapters_url?: string | null;
  cue_filename?: string;
  cue_url?: string | null;
}

// 后端出错时返回 {detail: "..."}；其余情况按 HTTP 状态码报错。
async function request<T>(input: string, init?: RequestInit): Promise<T> {
  const response = await fetch(input, init);
  const body: unknown = await response.json().catch(() => undefined);
  if (!response.ok) {
    const detail = body && typeof body === 'object' && 'detail' in body ? String((body as { detail: unknown }).detail) : '';
    throw new Error(detail || `HTTP ${response.status}`);
  }
  return body as T;
}

export function startLiveSession(
  text: string,
  title: string,
  liveSpeakers: string[] = [],
  voiceBindings: Record<string, string> = {},
  excludedSpeakers: string[] = [],
): Promise<LiveStartResult> {
  return request<LiveStartResult>('/api/live/start', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      text, title, live_speakers: liveSpeakers, voice_bindings: voiceBindings,
      excluded_speakers: excludedSpeakers,
    }),
  });
}

export interface LiveScriptSpeaker {
  name: string;
  segments: number;
  is_live: boolean;
  resolved_voice: string;
  has_voice: boolean;
}

export interface LiveScriptAnalysis {
  is_tagged: boolean;
  speakers: LiveScriptSpeaker[];
  // 既不是真人角色、也没有匹配到音色的角色名。
  unknown: string[];
  chapters: number;
  segment_count: number;
}

/** 解析剧本但不创建会话：新建对话框用它列出识别到的角色，允许用户划掉误识别。 */
export function analyzeLiveScript(
  text: string,
  liveSpeakers: string[] = [],
  excludedSpeakers: string[] = [],
): Promise<LiveScriptAnalysis> {
  return request<LiveScriptAnalysis>('/api/live/analyze', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ text, live_speakers: liveSpeakers, excluded_speakers: excludedSpeakers }),
  });
}

// 供“角色 → 音色”下拉使用：读取当前音色库里的 speaker 名称。
export function listAvailableVoices(): Promise<string[]> {
  return request<{ voices: { speaker: string }[] }>('/api/voices')
    .then(payload => (payload.voices ?? []).map(voice => voice.speaker));
}

export function listLiveSessions(): Promise<LiveSession[]> {
  return request<LiveSession[]>('/api/live/sessions');
}

export function getLiveSession(sessionId: string): Promise<LiveSessionDetail> {
  return request<LiveSessionDetail>(`/api/live/${sessionId}`);
}

export function prefetchLiveTts(sessionId: string): Promise<unknown> {
  return request(`/api/live/${sessionId}/prefetch`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({}),
  });
}

export function stopLiveSession(sessionId: string): Promise<unknown> {
  return request(`/api/live/${sessionId}/stop`, { method: 'POST' });
}

export function deleteLiveSession(sessionId: string): Promise<unknown> {
  return request(`/api/live/${sessionId}`, { method: 'DELETE' });
}

export function exportLiveSession(sessionId: string): Promise<LiveExportResult> {
  return request<LiveExportResult>(`/api/live/${sessionId}/export`, { method: 'POST' });
}

// from = 客户端以为的“当前文本”。服务端据此拒绝过期/错位的写回（乐观并发），
// 避免把一段的文字写进另一段（表现为整句重复）。
export function updateLiveSegment(
  sessionId: string,
  index: number,
  text: string,
  from?: string,
): Promise<unknown> {
  return request(`/api/live/${sessionId}/segment/${index}`, {
    method: 'PATCH',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(from === undefined ? { text } : { text, from }),
  });
}

export interface LiveManualRecordResult {
  session_id: string;
  index: number;
  audio_url: string;
  text: string;
  session: LiveSessionDetail;
}

// 手动录音：整段音频一次上传，服务端不跑 ASR、不改稿。
export function saveManualRecording(
  sessionId: string,
  index: number,
  base64: string,
): Promise<LiveManualRecordResult> {
  return request<LiveManualRecordResult>(`/api/live/${sessionId}/segment/${index}/manual-record`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ base64 }),
  });
}

export interface LiveCompressPausesResult {
  index: number;
  audio_filename: string;
  audio_url: string;
  duration_seconds: number;
  removed_ms: number;
  long_pauses: LiveLongPause[];
}

// 人工确认后压缩该段的句内长停顿。
export function compressLivePauses(
  sessionId: string,
  index: number,
): Promise<LiveCompressPausesResult> {
  return request(`/api/live/${sessionId}/segment/${index}/compress-pauses`, {
    method: 'POST',
  });
}

// 只重新生成指定的 AI 段：改完某一句后补这一条，不影响其他段。
export interface LiveSegmentGenerateResult {
  session_id: string;
  index: number;
  status: LiveSegmentStatus;
  audio_filename?: string | null;
  audio_url: string | null;
  duration_seconds: number;
  start_seconds: number;
  total_seconds: number;
  long_pauses?: LiveLongPause[];
}

export function generateLiveSegment(
  sessionId: string,
  index: number,
  engine?: string,
): Promise<LiveSegmentGenerateResult> {
  return request<LiveSegmentGenerateResult>(`/api/live/${sessionId}/segment/${index}/generate`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(engine ? { engine } : {}),
  });
}
