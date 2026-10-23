// 在线演播页：中间分段列表（支持就地编辑）、录音提词器与底部状态栏。
// 会话列表已移到侧栏“在线演播”二级菜单，通过 live-sessions-store 共享。
// UI 只负责状态与渲染，帧协议、麦克风采集与 AI 播放都在 live-driver.ts。
import { Fragment, useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Button } from '@astryxdesign/core/Button';
import { DropdownMenu } from '@astryxdesign/core/DropdownMenu';
import { HStack, VStack } from '@astryxdesign/core/Layout';
import { TextArea } from '@astryxdesign/core/TextArea';
import { TextInput } from '@astryxdesign/core/TextInput';
import { useTranslator } from '@astryxdesign/core/i18n';
import { Download, Mic, Pause, Play, Plus, Square, Volume2 } from 'lucide-react';
import { AppDialog } from '../../shared/ui/app-dialog';
import {
  deleteLiveSession, exportLiveSession, getLiveSession, listLiveSessions, prefetchLiveTts,
  startLiveSession, updateLiveSegment,
  type LiveAsrStatus, type LiveChapter, type LiveSegment, type LiveSegmentStatus, type LiveSession, type LiveSessionDetail,
} from './live-api';
import { LiveDriver, type LiveDriverCallbacks } from './live-driver';
import { registerLiveSessionActions, setLiveSessions } from './live-sessions-store';

const PREVIEW_FILENAME = 'live-studio.wav';
const CHAPTER_FILENAME = 'live-studio.m4a';

function formatTimestamp(seconds: number): string {
  const total = Math.max(0, Math.round(seconds));
  const hours = Math.floor(total / 3600);
  const minutes = Math.floor((total % 3600) / 60);
  const rest = total % 60;
  const pad = (value: number): string => String(value).padStart(2, '0');
  return hours > 0 ? `${hours}:${pad(minutes)}:${pad(rest)}` : `${pad(minutes)}:${pad(rest)}`;
}

function download(url: string, filename: string): void {
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = filename;
  anchor.rel = 'noopener';
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
}

// 从脚本里抽出出现过的说话人（忽略大小写去重），供新建时选择“真人演播角色”。
function extractSpeakers(text: string): string[] {
  const seen = new Map<string, string>();
  for (const line of text.split(/\r?\n/)) {
    const match = line.match(/^([^:\n]{1,80}):\s*(.+)$/);
    if (!match) continue;
    const name = match[1].trim();
    const key = name.toLowerCase();
    if (!seen.has(key)) seen.set(key, name);
  }
  return [...seen.values()];
}

export function LiveStudio({ active = true }: { active?: boolean }) {
  const t = useTranslator();

  const [sessions, setSessions] = useState<LiveSession[]>([]);
  const [sessionId, setSessionId] = useState<string | null>(null);
  const [segments, setSegments] = useState<LiveSegment[]>([]);
  const [selectedIndex, setSelectedIndex] = useState<number | null>(null);
  // 就地编辑：仅用户点击段落时进入，服务端切段只更新选中项。
  const [editingIndex, setEditingIndex] = useState<number | null>(null);
  const [editText, setEditText] = useState('');
  const [runState, setRunState] = useState('IDLE');
  const [hint, setHint] = useState('');
  const [hintIsError, setHintIsError] = useState(false);
  const [asrStatus, setAsrStatus] = useState<LiveAsrStatus>({});
  const [asrPartial, setAsrPartial] = useState('');
  // 录音段的完整台词：列表里的段落会折叠，这里独立展示，保证真人演播能看全。
  const [recordScript, setRecordScript] = useState<{ index: number; text: string } | null>(null);
  const [alignment, setAlignment] = useState<number | null>(null);
  const [micActive, setMicActive] = useState(false);
  // 抢话（真重叠）：按住“抢话”时 AI 继续低声说，人声录成 overlay 轨。
  const [interruptActive, setInterruptActive] = useState(false);
  // AI 是否真的在出声；状态 AI_SPEAKING 会早于音频到达，抢话按钮要以它为准。
  const [playbackActive, setPlaybackActive] = useState(false);
  const [previewMode, setPreviewMode] = useState(false);
  const [starting, setStarting] = useState(false);
  const [exporting, setExporting] = useState(false);
  const [hasFinal, setHasFinal] = useState(false);
  const [newOpen, setNewOpen] = useState(false);
  const [newTitle, setNewTitle] = useState('');
  const [newText, setNewText] = useState('');
  const [creating, setCreating] = useState(false);
  const [createError, setCreateError] = useState('');
  const [newLiveSpeaker, setNewLiveSpeaker] = useState('');
  const [missingVoices, setMissingVoices] = useState<string[]>([]);
  const [chapters, setChapters] = useState<LiveChapter[]>([]);
  const [totalSeconds, setTotalSeconds] = useState(0);
  const [playheadSeconds, setPlayheadSeconds] = useState(0);
  const activeAudioIndexRef = useRef<number | null>(null);
  const [exportFiles, setExportFiles] = useState<{ cue?: string | null; json?: string | null } | null>(null);

  const driverRef = useRef<LiveDriver | null>(null);
  const importInputRef = useRef<HTMLInputElement>(null);
  const playbackRef = useRef<HTMLAudioElement>(null);
  const previewRef = useRef<HTMLAudioElement>(null);
  const handlersRef = useRef<LiveDriverCallbacks | null>(null);
  const segmentsRef = useRef<LiveSegment[]>([]);
  const selectedIndexRef = useRef<number | null>(null);
  const editTextRef = useRef('');
  const editAreaRef = useRef<HTMLTextAreaElement | null>(null);
  const editTimer = useRef<number | null>(null);
  const previewActiveRef = useRef(false);
  const previewQueueRef = useRef<LiveSegment[]>([]);
  const previewIndexRef = useRef(0);
  const runStateRef = useRef('IDLE');

  useEffect(() => { segmentsRef.current = segments; }, [segments]);
  useEffect(() => { selectedIndexRef.current = selectedIndex; }, [selectedIndex]);
  useEffect(() => { runStateRef.current = runState; }, [runState]);

  // 侧栏二级菜单共享会话列表；增删与切换仍由本页处理。
  useEffect(() => { setLiveSessions(sessions, sessionId); }, [sessions, sessionId]);
  const liveActionsRef = useRef<{ open: (sid: string) => void; remove: (sid: string) => void }>({
    open: () => undefined,
    remove: () => undefined,
  });
  useEffect(() => registerLiveSessionActions({
    open: sid => liveActionsRef.current.open(sid),
    remove: sid => liveActionsRef.current.remove(sid),
  }), []);

  // 就地编辑：进入编辑时聚焦并把光标放到末尾，内容变化时自动撑高。
  useEffect(() => {
    const element = editAreaRef.current;
    if (!element) return;
    element.style.height = 'auto';
    element.style.height = `${element.scrollHeight}px`;
  }, [editText, editingIndex]);
  useEffect(() => {
    if (editingIndex === null) return;
    const element = editAreaRef.current;
    if (!element) return;
    element.focus();
    element.setSelectionRange(element.value.length, element.value.length);
  }, [editingIndex]);

  const closeDriver = useCallback(() => { driverRef.current?.close(); driverRef.current = null; }, []);

  // 停止试听：清空队列、复位播放元素。
  const stopPreview = useCallback(() => {
    previewActiveRef.current = false;
    const element = previewRef.current;
    if (element) { element.pause(); element.removeAttribute('src'); element.load(); element.onended = null; element.onerror = null; }
    previewQueueRef.current = [];
    previewIndexRef.current = 0;
    setPreviewMode(false);
    setHint(t('@yovoice.live.previewStopped'));
  }, [t]);

  // 载入会话：断开旧驱动、停播试听，再取详情并复位界面。
  const loadSession = useCallback(async (sid: string) => {
    closeDriver();
    stopPreview();
    try {
      const data = await getLiveSession(sid);
      const first = data.segments[0];
      setSessionId(data.session_id);
      setSegments(data.segments);
      setMissingVoices(data.missing_voices ?? []);
      setChapters(data.chapters ?? []);
      setTotalSeconds(data.total_seconds ?? 0);
      setPlayheadSeconds(0);
      setExportFiles(null);
      setSelectedIndex(first ? first.index : null);
      setEditingIndex(null);
      setEditText(first ? first.text : '');
      editTextRef.current = first ? first.text : '';
      setHasFinal(!!data.has_final);
      setAsrStatus({});
      setAsrPartial('');
      setRecordScript(null);
      setAlignment(null);
      setMicActive(false);
      setStarting(false);
      setInterruptActive(false);
      setPlaybackActive(false);
      if (data.state === 'FINISHED' || data.has_final) {
        setRunState('FINISHED');
        setHint(t('@yovoice.live.sessionFinished'));
      } else {
        setRunState('IDLE');
        setHint(t('@yovoice.live.loaded', { count: data.segments.length }));
      }
      setHintIsError(false);
    } catch (error) {
      setHint(t('@yovoice.live.loadFailed', { reason: (error as Error).message }));
      setHintIsError(true);
    }
  }, [closeDriver, stopPreview, t]);

  // 首屏：非安全上下文先提示麦克风，再列出会话并打开最新一条。
  useEffect(() => {
    if (!window.isSecureContext) {
      setHint(t('@yovoice.live.insecure', { host: location.hostname || 'localhost' }));
      setHintIsError(true);
    }
    let cancelled = false;
    void (async () => {
      const list = await listLiveSessions().catch(() => [] as LiveSession[]);
      if (cancelled) return;
      setSessions(list);
      if (list.length > 0) void loadSession(list[0].session_id);
    })();
    return () => { cancelled = true; };
  }, [loadSession, t]);

  // 卸载时收尾，避免遗留连接、采集与播放。
  useEffect(() => () => { driverRef.current?.close(); driverRef.current = null; previewRef.current?.pause(); }, []);

  const driving = runState === 'AI_SPEAKING' || runState === 'RECORDING' || runState === 'PAUSED';
  const previewable = segments.some(segment => !!segment.audio_url);

  function ensureDriver(): LiveDriver | null {
    if (!sessionId || !playbackRef.current) return null;
    if (!driverRef.current) {
      driverRef.current = new LiveDriver({ sessionId, audio: playbackRef.current, translate: t, callbacks: handlersRef });
    }
    return driverRef.current;
  }

  function resetFrom(index: number): void {
    setSegments(list => list.map(segment => segment.index >= index ? { ...segment, status: 'pending', audio_url: null } : segment));
    setSelectedIndex(index);
    setEditingIndex(null);
    const segment = segmentsRef.current.find(item => item.index === index);
    const text = segment ? segment.text : '';
    setEditText(text);
    editTextRef.current = text;
    setAsrPartial('');
  }

  function requestRestart(index: number): void {
    const driver = driverRef.current;
    if (!driver || !driver.isOpen()) return;
    driver.requestRestart(index);
    resetFrom(index);
    setHint(t('@yovoice.live.restarting', { n: index + 1 }));
    setHintIsError(false);
  }

  // 点击分段：演播中点击其他段即从该段重录，否则选中该段并直接在原位置编辑。
  function selectSegment(index: number, fromServer = false): void {
    if (!fromServer && driving && index !== selectedIndex) { requestRestart(index); return; }
    // 切换到别的段前先把未同步的编辑写回，避免丢失。
    if (index !== selectedIndexRef.current) flushEditSync();
    setSelectedIndex(index);
    const segment = segmentsRef.current.find(item => item.index === index);
    const text = segment ? segment.text : '';
    setEditText(text);
    editTextRef.current = text;
    if (editTimer.current !== null) { window.clearTimeout(editTimer.current); editTimer.current = null; }
    setAsrPartial('');
    // 服务端自动切段只做高亮，用户点击才进入编辑。
    setEditingIndex(fromServer ? null : index);
  }

  // 编辑防抖 2 秒后同步，失焦立即同步。
  function scheduleEditSync(value: string): void {
    editTextRef.current = value;
    if (editTimer.current !== null) window.clearTimeout(editTimer.current);
    editTimer.current = window.setTimeout(() => { editTimer.current = null; flushEditSync(); }, 2000);
  }

  function flushEditSync(): void {
    if (editTimer.current !== null) { window.clearTimeout(editTimer.current); editTimer.current = null; }
    const index = selectedIndexRef.current;
    if (index === null || !sessionId) return;
    const text = editTextRef.current.trim();
    const segment = segmentsRef.current.find(item => item.index === index);
    if (!segment || segment.text === text) return;
    setSegments(list => list.map(item => item.index === index ? { ...item, text } : item));
    void updateLiveSegment(sessionId, index, text).catch(() => undefined);
    setHint(t('@yovoice.live.segmentUpdated', { n: index + 1 }));
    setHintIsError(false);
  }

  async function refreshSessions(): Promise<LiveSession[]> {
    const list = await listLiveSessions().catch(() => [] as LiveSession[]);
    setSessions(list);
    return list;
  }

  function clearSession(): void {
    setSessionId(null);
    setSegments([]);
    setMissingVoices([]);
    setChapters([]);
    setTotalSeconds(0);
    setPlayheadSeconds(0);
    activeAudioIndexRef.current = null;
    setExportFiles(null);
    setSelectedIndex(null);
    setEditingIndex(null);
    setEditText('');
    editTextRef.current = '';
    setRunState('IDLE');
    setAsrStatus({});
    setAsrPartial('');
    setAlignment(null);
    setMicActive(false);
    setHasFinal(false);
    setInterruptActive(false);
    setPlaybackActive(false);
  }

  async function handleDelete(sid: string): Promise<void> {
    try {
      await deleteLiveSession(sid);
      const list = await refreshSessions();
      if (sid === sessionId) {
        closeDriver();
        stopPreview();
        if (list.length > 0) void loadSession(list[0].session_id);
        else { clearSession(); setHint(t('@yovoice.live.allDeleted')); }
      } else {
        setHint(t('@yovoice.live.deleted'));
      }
      setHintIsError(false);
    } catch (error) {
      setHint(t('@yovoice.live.deleteFailed', { reason: (error as Error).message }));
      setHintIsError(true);
    }
  }

  async function handleCreate(): Promise<void> {
    const text = newText.trim();
    if (!text) { setCreateError(t('@yovoice.live.needScript')); return; }
    setCreating(true);
    setCreateError('');
    try {
      const data = await startLiveSession(text, newTitle.trim(), newLiveSpeaker ? [newLiveSpeaker] : []);
      closeDriver();
      stopPreview();
      const first = data.segments[0];
      setSessionId(data.session_id);
      setSegments(data.segments);
      setMissingVoices(data.missing_voices ?? []);
      setChapters(data.chapters ?? []);
      setTotalSeconds(data.total_seconds ?? 0);
      setPlayheadSeconds(0);
      setExportFiles(null);
      setSelectedIndex(first ? first.index : null);
      setEditingIndex(null);
      setEditText(first ? first.text : '');
      editTextRef.current = first ? first.text : '';
      setHasFinal(false);
      setAsrStatus(data.asr ?? {});
      setAsrPartial('');
      setAlignment(null);
      setRunState('IDLE');
      setInterruptActive(false);
      setPlaybackActive(false);
      setNewOpen(false);
      setNewText('');
      setNewTitle('');
      setNewLiveSpeaker('');
      setHint(t('@yovoice.live.created', { count: data.segments.length }));
      setHintIsError(false);
      void refreshSessions();
    } catch (error) {
      setCreateError((error as Error).message);
    } finally {
      setCreating(false);
    }
  }

  // 侧栏二级菜单通过仓库转发打开/删除操作，始终落到当前页面实例。
  liveActionsRef.current = { open: sid => void loadSession(sid), remove: sid => void handleDelete(sid) };

  async function handleStart(): Promise<void> {
    if (!sessionId) return;
    if (runState === 'FINISHED') { setHint(t('@yovoice.live.alreadyFinished')); setHintIsError(true); return; }
    // 在用户手势内预热 AudioContext：AI 播放与麦克风采集共用同一个 48kHz 时钟。
    await ensureDriver()?.prepareAudio();
    // 音色/角色可能刚补上：开始前向服务端重新确认一次，避免旧的“缺少音色”挡住演播。
    const latest = await getLiveSession(sessionId).catch(() => null);
    const missing = latest ? (latest.missing_voices ?? []) : missingVoices;
    if (latest) {
      setMissingVoices(missing);
      applyTimeline(latest);
    }
    if (missing.length > 0) { setHint(t('@yovoice.live.blockedByMissing', { names: missing.join('、') })); setHintIsError(true); return; }
    const driver = ensureDriver();
    if (!driver) return;
    // 含真人段时先申请权限，并在用户手势内预热 AudioContext。
    if (segments.some(segment => segment.source === 'live')) {
      setHint(t('@yovoice.live.requestMic'));
      setHintIsError(false);
      try { await driver.requestMicPermission(); }
      catch (error) { setHint(t('@yovoice.live.micDenied', { reason: (error as Error).message })); setHintIsError(true); return; }
    }
    setStarting(true);
    void prefetchLiveTts(sessionId).catch(() => undefined);
    driver.connect();
  }

  function handleTogglePause(): void {
    driverRef.current?.togglePause();
  }

  // 抢话（真重叠）：按下开始、松开结束，AI 继续以 -12dB 播放。
  const handleInterruptStart = useCallback((): void => {
    if (runStateRef.current !== 'AI_SPEAKING') return;
    void driverRef.current?.startOverlay();
  }, []);

  const handleInterruptEnd = useCallback((): void => {
    driverRef.current?.endOverlay();
  }, []);

  // 快捷键：按住 T 抢话；输入框内与带修饰键时不触发。
  useEffect(() => {
    const isTyping = (target: EventTarget | null): boolean => {
      const element = target as HTMLElement | null;
      if (!element) return false;
      return element.tagName === 'INPUT' || element.tagName === 'TEXTAREA' || element.isContentEditable;
    };
    const onKeyDown = (event: KeyboardEvent): void => {
      if (event.key.toLowerCase() !== 't' || event.repeat || event.metaKey || event.ctrlKey || event.altKey) return;
      if (isTyping(event.target) || runStateRef.current !== 'AI_SPEAKING') return;
      event.preventDefault();
      handleInterruptStart();
    };
    const onKeyUp = (event: KeyboardEvent): void => {
      if (event.key.toLowerCase() !== 't' || isTyping(event.target)) return;
      handleInterruptEnd();
    };
    // 切走窗口时可能收不到 keyup，主动收尾，避免 AI 一直保持低声。
    const onBlur = (): void => handleInterruptEnd();
    window.addEventListener('keydown', onKeyDown);
    window.addEventListener('keyup', onKeyUp);
    window.addEventListener('blur', onBlur);
    return () => {
      window.removeEventListener('keydown', onKeyDown);
      window.removeEventListener('keyup', onKeyUp);
      window.removeEventListener('blur', onBlur);
    };
  }, [handleInterruptEnd, handleInterruptStart]);

  function handleFinishRecording(): void {
    driverRef.current?.sendRecordDone();
  }

  function playPreviewSegment(): void {
    if (!previewActiveRef.current || previewIndexRef.current >= previewQueueRef.current.length) { stopPreview(); return; }
    const segment = previewQueueRef.current[previewIndexRef.current];
    setHint(t('@yovoice.live.previewSegment', { n: segment.index + 1 }));
    const element = previewRef.current;
    if (!element) { stopPreview(); return; }
    element.src = segment.audio_url ?? '';
    element.onended = () => { if (!previewActiveRef.current) return; previewIndexRef.current += 1; playPreviewSegment(); };
    element.onerror = () => { if (!previewActiveRef.current) return; previewIndexRef.current += 1; playPreviewSegment(); };
    void element.play().catch(() => stopPreview());
  }

  function startPreview(): void {
    const list = segments.filter(segment => !!segment.audio_url).sort((a, b) => a.index - b.index);
    if (list.length === 0) { setHint(t('@yovoice.live.noPreview')); setHintIsError(true); return; }
    previewActiveRef.current = true;
    previewQueueRef.current = list;
    previewIndexRef.current = 0;
    setPreviewMode(true);
    setHint(t('@yovoice.live.previewing'));
    setHintIsError(false);
    playPreviewSegment();
  }

  function handleTogglePreview(): void {
    if (previewMode) stopPreview();
    else startPreview();
  }

  async function handleExport(): Promise<void> {
    if (!sessionId) return;
    setExporting(true);
    setHint(t('@yovoice.live.exporting'));
    setHintIsError(false);
    try {
      const data = await exportLiveSession(sessionId);
      // 优先下载带章节轨道的 M4A；ffmpeg 不可用时退回 WAV。
      if (data.m4a_audio_url) download(data.m4a_audio_url, CHAPTER_FILENAME);
      else download(data.audio_url, PREVIEW_FILENAME);
      setExportFiles({ cue: data.cue_url ?? null, json: data.chapters_url ?? null });
      setChapters(data.chapters ?? []);
      setHasFinal(true);
      setHint(t('@yovoice.live.exported'));
    } catch (error) {
      setHint(t('@yovoice.live.exportFailed', { reason: (error as Error).message }));
      setHintIsError(true);
    } finally {
      setExporting(false);
    }
  }

  function statusLabel(status: LiveSegmentStatus): string {
    switch (status) {
      case 'generating': return t('@yovoice.live.status.generating');
      case 'generated': return t('@yovoice.live.status.generated');
      case 'recorded': return t('@yovoice.live.status.recorded');
      case 'missing': return t('@yovoice.live.status.missing');
      case 'error': return t('@yovoice.live.status.error');
      default: return t('@yovoice.live.status.pending');
    }
  }

  function stateLabel(state: string): string {
    switch (state) {
      case 'AI_SPEAKING': return t('@yovoice.live.state.aiSpeaking');
      case 'RECORDING': return t('@yovoice.live.state.recording');
      case 'PAUSED': return t('@yovoice.live.state.paused');
      case 'FINISHED': return t('@yovoice.live.state.finished');
      case 'ERROR': return t('@yovoice.live.state.error');
      default: return t('@yovoice.live.state.idle');
    }
  }

  // 抢话轨标记：让用户知道本段除了 AI 声还有自己插入的人声。
  function overlayBadge(segment: LiveSegment) {
    const count = segment.overlays?.length ?? 0;
    if (count === 0) return null;
    return <span className="seg-tag overlay" data-testid={`live-seg-overlay-${segment.index}`}>{t('@yovoice.live.overlayBadge', { count })}</span>;
  }

  // 把详情里的时间轴信息合并进当前状态（不改动本地状态与选中项）。
  const applyTimeline = useCallback((data: LiveSessionDetail): void => {
    setTotalSeconds(data.total_seconds ?? 0);
    setChapters(data.chapters ?? []);
    if (data.segments) {
      const starts = new Map(data.segments.map(item => [item.index, item.start_seconds ?? 0] as const));
      setSegments(list => list.map(item => ({ ...item, start_seconds: starts.get(item.index) ?? item.start_seconds })));
    }
  }, []);

  // 演播中每 5 秒刷新一次时间轴，让进度条随音频生成增长。
  useEffect(() => {
    if (!sessionId || (runState !== 'AI_SPEAKING' && runState !== 'RECORDING')) return;
    const timer = window.setInterval(() => {
      void getLiveSession(sessionId).then(applyTimeline).catch(() => undefined);
    }, 5000);
    return () => window.clearInterval(timer);
  }, [applyTimeline, sessionId, runState]);

  // 重新拉取会话：用户刚在角色库/音色库补了音色时，这里能把“缺少音色”及时清掉。
  const refreshSession = useCallback(async (sid: string): Promise<void> => {
    try {
      const data = await getLiveSession(sid);
      setMissingVoices(data.missing_voices ?? []);
      setTotalSeconds(data.total_seconds ?? 0);
      setChapters(data.chapters ?? []);
      const remote = new Map(data.segments.map(item => [item.index, item] as const));
      const busy = ['AI_SPEAKING', 'RECORDING', 'PAUSED'].includes(runStateRef.current);
      setSegments(list => list.map(item => {
        const next = remote.get(item.index);
        if (!next) return item;
        // 演播中只补字段，避免覆盖驱动写入的本地状态；空闲时以服务端为准，但保留正在编辑的文本。
        return busy
          ? { ...item, resolved_voice: next.resolved_voice, start_seconds: next.start_seconds }
          : { ...next, text: item.text };
      }));
    } catch {
      // 刷新失败不影响当前演播，下次进入页面或点击开始演播时会再校验。
    }
  }, []);

  // 从角色库/音色库回到在线演播时刷新一次，新建的角色不必重建会话。
  useEffect(() => {
    if (!active || !sessionId) return;
    if (runState === 'AI_SPEAKING' || runState === 'RECORDING' || runState === 'PAUSED') return;
    void refreshSession(sessionId);
  }, [active, refreshSession, runState, sessionId]);

  // 窗口重新获得焦点时也刷新一次（在别的标签页补完音色再回来）。
  useEffect(() => {
    if (!sessionId) return;
    const handler = () => { if (document.visibilityState === 'visible') void refreshSession(sessionId); };
    window.addEventListener('focus', handler);
    document.addEventListener('visibilitychange', handler);
    return () => { window.removeEventListener('focus', handler); document.removeEventListener('visibilitychange', handler); };
  }, [refreshSession, sessionId]);

  // 把某个 audio 元素的播放进度换算成时间轴上的绝对秒数。
  function syncPlayhead(index: number | null, element: HTMLAudioElement | null): void {
    if (!element || !Number.isFinite(element.currentTime)) return;
    const base = index === null
      ? 0
      : segmentsRef.current.find(item => item.index === index)?.start_seconds ?? 0;
    setPlayheadSeconds(Math.max(0, base + element.currentTime));
  }

  // 每次渲染刷新回调，驱动始终拿到最新的状态闭包。
  handlersRef.current = {
    onState: state => {
      setRunState(state);
      setStarting(false);
      if (state !== 'AI_SPEAKING') {
        setInterruptActive(false);
        setPlaybackActive(false);
      }
    },
    onSegmentStart: frame => {
      activeAudioIndexRef.current = frame.index;
      const base = segmentsRef.current.find(item => item.index === frame.index)?.start_seconds ?? 0;
      setPlayheadSeconds(base);
      setSegments(list => list.map(item => item.index === frame.index ? { ...item, status: frame.source === 'live' ? 'pending' : 'generating' } : item));
      selectSegment(frame.index, true);
    },
    onRecordStart: frame => {
      setRecordScript({ index: frame.index, text: frame.target_text });
      setAsrPartial('');
      setAlignment(null);
    },
    onAsrProgress: status => setAsrStatus(status),
    onAsrPartial: text => setAsrPartial(text),
    onAlignment: ratio => setAlignment(ratio),
    onSegmentDone: frame => {
      const status: LiveSegmentStatus = frame.source === 'live' ? (frame.audio_url ? 'recorded' : 'missing') : 'generated';
      setSegments(list => list.map(item => item.index === frame.index ? { ...item, status, audio_url: frame.audio_url } : item));
      setHint(t('@yovoice.live.segmentDone', { n: frame.index + 1 }));
      setHintIsError(false);
    },
    onFinished: audioUrl => {
      setRunState('FINISHED');
      setInterruptActive(false);
      setPlaybackActive(false);
      setRecordScript(null);
      setHasFinal(!!audioUrl);
      if (sessionId) void getLiveSession(sessionId).then(applyTimeline).catch(() => undefined);
      setHint(t('@yovoice.live.allDone'));
      setHintIsError(false);
    },
    onError: message => {
      const index = selectedIndexRef.current;
      if (index !== null) setSegments(list => list.map(item => item.index === index ? { ...item, status: 'error' } : item));
      setHint(message);
      setHintIsError(true);
      setStarting(false);
    },
    onRestart: toIndex => {
      resetFrom(toIndex);
      setHint(t('@yovoice.live.restarted', { n: toIndex + 1 }));
      setHintIsError(false);
    },
    onHint: (message, isError) => { setHint(message); setHintIsError(!!isError); },
    onMicChange: active => setMicActive(active),
    // Web Audio 时钟推进时间轴走针；fallback <audio> 仍走元素 onTimeUpdate。
    onPlaybackProgress: (index, offsetSeconds) => {
      const base = segmentsRef.current.find(item => item.index === index)?.start_seconds ?? 0;
      setPlayheadSeconds(Math.max(0, base + offsetSeconds));
    },
    onPlaybackActive: active => setPlaybackActive(active),
    onOverlayChange: active => setInterruptActive(active),
    onOverlaySaved: frame => {
      setSegments(list => list.map(item => item.index === frame.index
        ? {
            ...item,
            overlays: [...(item.overlays ?? []), {
              id: frame.overlay_id,
              audio_url: frame.audio_url,
              offset_ms: frame.offset_ms,
              duration_ms: frame.duration_ms,
            }],
          }
        : item));
    },
  };

  const asrState = asrStatus.status ?? 'idle';
  const showAsr = !(asrState === 'disabled' || asrState === 'ready' || asrState === 'idle' || (asrStatus.enabled === false && asrState === 'idle'));
  const asrProgress = Math.max(0, Math.min(100, Number(asrStatus.progress ?? 0) * 100));
  const speakerOptions = useMemo(() => extractSpeakers(newText), [newText]);
  const chapterGroups = useMemo(() => {
    const groups = new Map<number, LiveChapter[]>();
    for (const chapter of chapters) {
      const list = groups.get(chapter.before_index) ?? [];
      list.push(chapter);
      groups.set(chapter.before_index, list);
    }
    return groups;
  }, [chapters]);
  const canStart = !!sessionId && segments.length > 0 && (runState === 'IDLE' || runState === 'ERROR') && !starting;
  const canExport = !!sessionId && (runState === 'FINISHED' || hasFinal) && !exporting;
  const stateClass = runState === 'AI_SPEAKING' ? 'generated' : runState === 'RECORDING' ? 'recorded' : runState === 'FINISHED' ? 'generated' : runState === 'ERROR' ? 'error' : 'pending';

  return <VStack className="live-page" gap={0}>
    <HStack className="live-header" gap={2} vAlign="center">
      <h2 className="grow">{t('@yovoice.nav.live')}</h2>
      <Button size="sm" variant="primary" icon={<Plus />} label={t('@yovoice.live.new')} data-testid="live-new" onClick={() => setNewOpen(true)} />
    </HStack>

    <HStack className="live-toolbar" gap={2} vAlign="center" wrap="wrap">
      <Button size="sm" variant="primary" icon={<Play />} label={t('@yovoice.live.start')} data-testid="live-start" isDisabled={!canStart} isLoading={starting} onClick={() => void handleStart()} />
      <Button size="sm" icon={runState === 'PAUSED' ? <Play /> : <Pause />} label={runState === 'PAUSED' ? t('@yovoice.live.resume') : t('@yovoice.live.pause')} data-testid="live-pause" isDisabled={!driving} onClick={handleTogglePause} />
      <Button
        size="sm"
        icon={<Mic />}
        variant={interruptActive ? 'primary' : 'secondary'}
        label={interruptActive ? t('@yovoice.live.interruptActiveButton') : t('@yovoice.live.interrupt')}
        data-testid="live-interrupt"
        isDisabled={runState !== 'AI_SPEAKING' || (!playbackActive && !interruptActive)}
        onPointerDown={event => { event.preventDefault(); handleInterruptStart(); }}
        onPointerUp={handleInterruptEnd}
        onPointerLeave={handleInterruptEnd}
        onPointerCancel={handleInterruptEnd}
      />
      {runState === 'AI_SPEAKING' && (playbackActive || interruptActive) ? <span className="eyebrow live-interrupt-tip" data-testid="live-interrupt-tip">{interruptActive ? t('@yovoice.live.interruptActive') : t('@yovoice.live.interruptHold')}</span> : null}
      {runState === 'RECORDING' ? <Button size="sm" icon={<Square />} label={t('@yovoice.live.finishRecording')} data-testid="live-finish-record" onClick={handleFinishRecording} /> : null}
      <Button size="sm" icon={<Volume2 />} label={previewMode ? t('@yovoice.live.previewStop') : t('@yovoice.live.preview')} data-testid="live-preview" isDisabled={!previewMode && !previewable} onClick={handleTogglePreview} />
      <Button size="sm" icon={<Download />} label={t('@yovoice.live.export')} data-testid="live-export" isDisabled={!canExport} isLoading={exporting} onClick={() => void handleExport()} />
    </HStack>

    {missingVoices.length > 0 ? <p className="live-warning error" data-testid="live-missing-voices">{t('@yovoice.live.missingVoices', { names: missingVoices.join('、') })}</p> : null}

    {exportFiles && (exportFiles.cue || exportFiles.json) ? <HStack className="live-export-files" gap={2} vAlign="center" wrap="wrap" data-testid="live-chapter-files">
      <span className="eyebrow">{t('@yovoice.live.chapterFiles')}</span>
      {exportFiles.cue ? <a href={exportFiles.cue} download="chapters.cue" data-testid="live-download-cue">chapters.cue</a> : null}
      {exportFiles.json ? <a href={exportFiles.json} download="chapters.json" data-testid="live-download-chapters">chapters.json</a> : null}
    </HStack> : null}

    <HStack className="live-body" gap={0}>
      <VStack className="live-stage" gap={0}>
        {chapters.length > 0 && totalSeconds > 0 ? (
          <VStack className="live-timeline" gap={0} data-testid="live-timeline">
            <div className="live-timeline-track" data-testid="live-timeline-track">
              <div
                className="live-timeline-fill"
                data-testid="live-timeline-fill"
                style={{ width: `${Math.min(100, Math.max(0, (playheadSeconds / totalSeconds) * 100))}%` }}
              />
              {chapters.map((chapter, position) => {
                const ratio = Math.min(1, Math.max(0, (chapter.start_seconds ?? 0) / totalSeconds));
                const alignment = ratio < 0.08 ? 'start' : ratio > 0.92 ? 'end' : 'middle';
                return (
                  <div
                    key={`${chapter.title}-${position}`}
                    className={`live-timeline-marker ${alignment} level-${chapter.level}`}
                    style={{ left: `${ratio * 100}%` }}
                    title={`${chapter.title} · ${formatTimestamp(chapter.start_seconds ?? 0)}`}
                    data-testid={`live-timeline-marker-${position}`}
                  >
                    <span className="live-timeline-tick" />
                    <span className="live-timeline-label">{chapter.title}</span>
                  </div>
                );
              })}
            </div>
            <div className="live-timeline-meta">
              <span className="eyebrow" data-testid="live-timeline-clock">{formatTimestamp(playheadSeconds)} / {formatTimestamp(totalSeconds)}</span>
              <span className="eyebrow">{t('@yovoice.live.chapterCount', { count: chapters.length })}</span>
            </div>
          </VStack>
        ) : null}
        <VStack className="live-segments" gap={1}>
          {segments.map(segment => (
            <Fragment key={segment.index}>
              {(chapterGroups.get(segment.index) ?? []).map((chapter, position) => (
                <HStack key={`chapter-${position}`} className={`live-chapter level-${chapter.level}`} gap={2} vAlign="center" data-testid={`live-chapter-${segment.index}`}>
                  <span>{chapter.title}</span>
                  {chapter.start_seconds != null ? <span className="eyebrow">{formatTimestamp(chapter.start_seconds)}</span> : null}
                </HStack>
              ))}
              <HStack className={`live-seg-row ${segment.index === selectedIndex ? 'selected' : ''} ${segment.index === editingIndex ? 'editing' : ''}`} gap={2} vAlign="center">
                {segment.index === editingIndex ? (
                  <HStack className="live-seg-main editing" gap={2} vAlign="start">
                    <span className="seg-num">{String(segment.index + 1).padStart(2, '0')}</span>
                    <span className="seg-speaker">{segment.speaker || t('@yovoice.live.narrator')}</span>
                    <span className={`seg-tag ${segment.source}`}>{segment.source === 'live' ? t('@yovoice.live.source.live') : t('@yovoice.live.source.ai')}</span>
                    <textarea
                      ref={editAreaRef}
                      className="seg-edit"
                      rows={1}
                      value={editText}
                      data-testid={`live-seg-edit-${segment.index}`}
                      onChange={event => { setEditText(event.target.value); scheduleEditSync(event.target.value); }}
                      onBlur={() => { flushEditSync(); setEditingIndex(null); }}
                      onKeyDown={event => {
                        if (event.key === 'Escape') {
                          const original = segmentsRef.current.find(item => item.index === segment.index)?.text ?? '';
                          if (editTimer.current !== null) { window.clearTimeout(editTimer.current); editTimer.current = null; }
                          editTextRef.current = original;
                          setEditText(original);
                          event.currentTarget.blur();
                        } else if ((event.metaKey || event.ctrlKey) && event.key === 'Enter') {
                          event.currentTarget.blur();
                        }
                      }}
                    />
                    {overlayBadge(segment)}
                    <span className={`seg-status live-seg-status ${segment.status}`}>{statusLabel(segment.status)}</span>
                  </HStack>
                ) : (
                  <button type="button" className="live-seg-main" data-testid={`live-segment-${segment.index}`} onClick={() => selectSegment(segment.index)}>
                    <span className="seg-num">{String(segment.index + 1).padStart(2, '0')}</span>
                    <span className="seg-speaker">{segment.speaker || t('@yovoice.live.narrator')}</span>
                    <span className={`seg-tag ${segment.source}`}>{segment.source === 'live' ? t('@yovoice.live.source.live') : t('@yovoice.live.source.ai')}</span>
                    {overlayBadge(segment)}
                    <span className="seg-text">{segment.text}</span>
                    <span className={`seg-status live-seg-status ${segment.status}`}>{statusLabel(segment.status)}</span>
                  </button>
                )}
                {segment.audio_url ? <audio className="live-seg-audio" controls preload="none" src={segment.audio_url} data-testid={`live-segment-audio-${segment.index}`} onTimeUpdate={event => syncPlayhead(segment.index, event.currentTarget)} /> : null}
              </HStack>
            </Fragment>
          ))}
        </VStack>
        {runState === 'RECORDING' && recordScript ? (
          <VStack className="live-teleprompter" gap={1} key={recordScript.index} data-testid="live-teleprompter">
            <span className="eyebrow">{t('@yovoice.live.teleprompter', { n: recordScript.index + 1 })}</span>
            <p className="live-teleprompter-text">{recordScript.text}</p>
          </VStack>
        ) : null}
      </VStack>
    </HStack>

    <VStack className="live-status" gap={2}>
      <HStack gap={2} vAlign="center">
        <span className={`seg-status live-state ${stateClass}`}>{stateLabel(runState)}</span>
        {micActive ? <span className="live-mic">{t('@yovoice.live.micActive')}</span> : null}
      </HStack>
      <p className={`live-hint ${hintIsError ? 'error' : ''}`} data-testid="live-hint">{hint}</p>
      {showAsr ? <VStack className="live-asr" gap={1}>
        <span className="live-asr-track"><span className={`live-asr-fill ${asrState === 'error' ? 'error' : ''}`} style={{ width: `${asrProgress}%` }} /></span>
        <small className={asrState === 'error' ? 'error' : 'muted'}>{asrStatus.message || t('@yovoice.live.asr.preparing')}</small>
      </VStack> : null}
      {asrPartial ? <p className="live-partial" data-testid="live-asr-partial">{asrPartial}</p> : null}
      {alignment !== null ? <small className="muted live-alignment">{t('@yovoice.live.alignment', { percent: Math.round(alignment * 100) })}</small> : null}
    </VStack>

    <audio ref={playbackRef} hidden onTimeUpdate={event => syncPlayhead(activeAudioIndexRef.current, event.currentTarget)} />
    <audio ref={previewRef} hidden onTimeUpdate={event => syncPlayhead(null, event.currentTarget)} />

    {newOpen ? <AppDialog title={t('@yovoice.live.newTitle')} busy={creating} error={createError} onClose={() => setNewOpen(false)} actions={<>
      <Button label={t('@yovoice.action.cancel')} isDisabled={creating} onClick={() => setNewOpen(false)} />
      <Button variant="primary" label={t('@yovoice.live.create')} isLoading={creating} isDisabled={!newText.trim()} data-testid="live-create" onClick={() => void handleCreate()} />
    </>}>
      <TextInput label={t('@yovoice.live.titleLabel')} value={newTitle} onChange={setNewTitle} />
      <HStack gap={2} vAlign="center" wrap="wrap">
        <Button size="sm" variant="secondary" label={t('@yovoice.live.importFile')} data-testid="live-import" onClick={() => importInputRef.current?.click()} />
        <input
          ref={importInputRef}
          type="file"
          accept=".txt,.md,.markdown,text/plain"
          hidden
          data-testid="live-import-input"
          onChange={async event => {
            const file = event.target.files?.[0];
            event.target.value = '';
            if (!file) return;
            const content = await file.text();
            setNewText(content);
            if (!newTitle.trim()) setNewTitle(file.name.replace(/\.[^.]+$/, ''));
          }}
        />
        <HStack gap={1} vAlign="center" className="grow">
          <span className="eyebrow">{t('@yovoice.live.liveRole')}</span>
          <DropdownMenu
            hasChevron
            button={{ size: 'sm', variant: 'secondary', label: newLiveSpeaker || t('@yovoice.live.liveRoleNone') }}
            items={[
              { label: t('@yovoice.live.liveRoleNone'), onClick: () => setNewLiveSpeaker('') },
              ...speakerOptions.map(name => ({ label: name, onClick: () => setNewLiveSpeaker(name) })),
            ]}
          />
        </HStack>
      </HStack>
      <TextArea label={t('@yovoice.live.scriptLabel')} placeholder={t('@yovoice.live.scriptPlaceholder')} value={newText} onChange={setNewText} />
    </AppDialog> : null}
  </VStack>;
}
