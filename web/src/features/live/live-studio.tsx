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
import { Check, Download, Mic, Pause, Play, Plus, RefreshCw, Square, Timer, Undo2, Volume2, X } from 'lucide-react';
import { AppDialog } from '../../shared/ui/app-dialog';
import { toBase64 } from '../../shared/lib/sound';
import { Selector } from '../../shared/selector';
import {
  analyzeLiveScript, compressLivePauses, deleteLiveSession, exportLiveSession, generateLiveSegment, getLiveSession,
  listAvailableVoices, listLiveSessions,
  prefetchLiveTts, saveManualRecording, startLiveSession, updateLiveSegment,
  type LiveAsrStatus, type LiveChapter, type LiveScriptAnalysis, type LiveSegment, type LiveSegmentStatus, type LiveSession, type LiveSessionDetail,
} from './live-api';
import { LiveDriver, type LiveDriverCallbacks } from './live-driver';
import { registerLiveSessionActions, setLiveSessions } from './live-sessions-store';

const PREVIEW_FILENAME = 'live-studio.wav';
const CHAPTER_FILENAME = 'live-studio.m4a';
const MIC_STORAGE_KEY = 'yovoice-live-mic-device';

// 输入设备列表：权限授予前 label 为空、deviceId 也是空串，此时无法区分设备，
// 先过滤掉；授权后由调用方刷新一次，得到可用的 ID 与名称。
function listMicDevices(): Promise<MediaDeviceInfo[]> {
  if (!navigator.mediaDevices?.enumerateDevices) return Promise.resolve([]);
  return navigator.mediaDevices.enumerateDevices()
    .then(devices => devices.filter(device => device.kind === 'audioinput' && !!device.deviceId))
    .catch(() => []);
}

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

// 音色库里普通音色叫 “Elyn.normal”，绑定时显示成 “Elyn” 更容易认。
function displayVoiceName(name: string | undefined): string {
  return (name ?? '').replace(/\.normal$/i, '');
}

export function LiveStudio({ active = true }: { active?: boolean }) {
  const t = useTranslator();

  const [sessions, setSessions] = useState<LiveSession[]>([]);
  const [sessionId, setSessionId] = useState<string | null>(null);
  const [segments, setSegments] = useState<LiveSegment[]>([]);
  const [selectedIndex, setSelectedIndex] = useState<number | null>(null);
  // 就地编辑：仅用户点击段落时进入，服务端切段只更新选中项。
  // 段号与文本放在同一个状态里，避免“编辑器显示 A 段、写回却落到 B 段”。
  const [editing, setEditing] = useState<{ index: number; text: string } | null>(null);
  const editingIndex = editing ? editing.index : null;
  const editText = editing ? editing.text : '';
  const [runState, setRunState] = useState('IDLE');
  const [hint, setHint] = useState('');
  const [hintIsError, setHintIsError] = useState(false);
  const [asrStatus, setAsrStatus] = useState<LiveAsrStatus>({});
  const [asrPartial, setAsrPartial] = useState('');
  // 录音段的完整台词：列表里的段落会折叠，这里独立展示，保证真人演播能看全。
  const [recordScript, setRecordScript] = useState<{ index: number; text: string } | null>(null);
  const [alignment, setAlignment] = useState<number | null>(null);
  const [micActive, setMicActive] = useState(false);
  // 手动录音：完全绕开 ASR 与自动收段。点一下开始录，再点一下停止并保存。
  const [manualRecordingIndex, setManualRecordingIndex] = useState<number | null>(null);
  const [manualSavingIndex, setManualSavingIndex] = useState<number | null>(null);
  const manualRecorderRef = useRef<MediaRecorder | null>(null);
  const manualChunksRef = useRef<Blob[]>([]);
  const manualStreamRef = useRef<MediaStream | null>(null);
  // 输入设备：默认用系统麦克风（空串），用户选择后跨会话记住。
  const [micDevices, setMicDevices] = useState<MediaDeviceInfo[]>([]);
  const [micDeviceId, setMicDeviceId] = useState<string>(() => {
    try { return localStorage.getItem(MIC_STORAGE_KEY) ?? ''; } catch { return ''; }
  });
  // 抢话（真重叠）：按住“抢话”时 AI 继续低声说，人声录成 overlay 轨。
  const [interruptActive, setInterruptActive] = useState(false);
  // AI 是否真的在出声；状态 AI_SPEAKING 会早于音频到达，抢话按钮要以它为准。
  const [playbackActive, setPlaybackActive] = useState(false);
  const [previewMode, setPreviewMode] = useState(false);
  const [starting, setStarting] = useState(false);
  const [exporting, setExporting] = useState(false);
  // 单段重新生成：记录正在补的那一条，避免重复点击与并发请求。
  const [regeneratingIndex, setRegeneratingIndex] = useState<number | null>(null);
  // 句内长停顿：先弹确认，用户同意后才压缩。
  const [pauseConfirmIndex, setPauseConfirmIndex] = useState<number | null>(null);
  const [compressingIndex, setCompressingIndex] = useState<number | null>(null);
  // 正在试听/播放的单段（每段的三角键与“已生成”状态合并后由它驱动图标）。
  const [playingAudioIndex, setPlayingAudioIndex] = useState<number | null>(null);
  // 最近一次文本同步：点击“重新生成该条”前先等它落库，避免旧文本被重新朗读。
  const editSyncRef = useRef<Promise<unknown> | null>(null);
  const [hasFinal, setHasFinal] = useState(false);
  const [newOpen, setNewOpen] = useState(false);
  const [newTitle, setNewTitle] = useState('');
  const [newText, setNewText] = useState('');
  const [creating, setCreating] = useState(false);
  const [createError, setCreateError] = useState('');
  const [newLiveSpeaker, setNewLiveSpeaker] = useState('');
  // 新建时的角色 → 音色绑定（键统一小写）。空表示沿用角色库/音色库的默认解析。
  const [voiceBindings, setVoiceBindings] = useState<Record<string, string>>({});
  // 后端解析出的剧本角色；用户划掉的误识别名字单独记一份。
  const [scriptAnalysis, setScriptAnalysis] = useState<LiveScriptAnalysis | null>(null);
  const [excludedSpeakers, setExcludedSpeakers] = useState<string[]>([]);
  const [voiceChoices, setVoiceChoices] = useState<string[]>([]);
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
  // 每段一个隐藏的 audio，三角键直接控制它；不再渲染浏览器原生播放器。
  const segmentAudioRefs = useRef(new Map<number, HTMLAudioElement>());
  const handlersRef = useRef<LiveDriverCallbacks | null>(null);
  const segmentsRef = useRef<LiveSegment[]>([]);
  const selectedIndexRef = useRef<number | null>(null);
  const editTextRef = useRef('');
  // 正在编辑的段号与它对应的文本必须成对保存：否则切换段/客户端自动推进时，
  // 防抖或失焦触发的一次写回会把这一段的文字写进另一段（表现为整句重复）。
  const editTargetRef = useRef<number | null>(null);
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

  // 列举输入设备。devicechange 时也刷新，插拔 USB 麦克风不必重开页面。
  const refreshMicDevices = useCallback(() => {
    void listMicDevices().then(setMicDevices);
  }, []);
  useEffect(() => {
    refreshMicDevices();
    navigator.mediaDevices?.addEventListener?.('devicechange', refreshMicDevices);
    return () => { navigator.mediaDevices?.removeEventListener?.('devicechange', refreshMicDevices); };
  }, [refreshMicDevices]);

  // 选中的设备若已拔掉（列表里找不到），回退到系统默认，避免开始演播时报 OverconstrainedError。
  useEffect(() => {
    if (!micDeviceId || micDevices.length === 0) return;
    if (micDevices.some(device => device.deviceId === micDeviceId)) return;
    setMicDeviceId('');
  }, [micDeviceId, micDevices]);

  const chooseMicDevice = useCallback((deviceId: string) => {
    setMicDeviceId(deviceId);
    try { localStorage.setItem(MIC_STORAGE_KEY, deviceId); } catch { /* 存储不可用时只在本次生效 */ }
    driverRef.current?.setMicDevice(deviceId);
  }, []);

  const micOptions = useMemo(() => [{
    value: '',
    label: t('@yovoice.live.micDefault'),
  }, ...micDevices.map((device, index) => ({
    value: device.deviceId,
    label: device.label || t('@yovoice.live.micUnnamed', { n: index + 1 }),
  }))], [micDevices, t]);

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
    segmentAudioRefs.current.forEach(element => element.pause());
    setPlayingAudioIndex(null);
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
      beginEdit(first ? first.index : null, first ? first.text : '');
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

  // GENERATING：这一段还没生成好，前台在等后台；仍算“演播中”，避免误点成重连。
  const driving = runState === 'AI_SPEAKING' || runState === 'RECORDING' || runState === 'PAUSED'
    || runState === 'GENERATING';
  const previewable = segments.some(segment => !!segment.audio_url);

  function ensureDriver(): LiveDriver | null {
    if (!sessionId || !playbackRef.current) return null;
    if (!driverRef.current) {
      driverRef.current = new LiveDriver({ sessionId, audio: playbackRef.current, translate: t, callbacks: handlersRef, micDeviceId });
    }
    return driverRef.current;
  }

  // 编辑状态只有一个入口：段号与文本同时写入，任何时刻都不会错位。
  function beginEdit(index: number | null, text = '', openEditor = false): void {
    editTextRef.current = text;
    editTargetRef.current = index;
    setEditing(index === null || !openEditor ? null : { index, text });
  }

  // 编辑器里的每次输入：只有当前行自己的输入才生效。
  function setEditValue(index: number, value: string): void {
    if (editTargetRef.current !== null && editTargetRef.current !== index) return;
    editTextRef.current = value;
    editTargetRef.current = index;
    setEditing(current => (current && current.index === index ? { ...current, text: value } : current));
  }

  function resetFrom(index: number, keepAudio = false): void {
    // 先把正在编辑的内容写回它自己的段，再切段：切段会重置 editTextRef，
    // 顺序反了会丢掉这次编辑。
    flushEditSync();
    if (editTimer.current !== null) { window.clearTimeout(editTimer.current); editTimer.current = null; }
    // 重演会清掉这一段的音频，正在试听的三角键也要一起复位。
    segmentAudioRefs.current.forEach(element => element.pause());
    setPlayingAudioIndex(null);
    if (!keepAudio) {
      setSegments(list => list.map(segment => segment.index >= index ? { ...segment, status: 'pending', audio_url: null } : segment));
      // 服务端同时会删掉合并产物（final.wav / m4a / 章节），旧下载入口必须一起失效。
      setHasFinal(false);
      setExportFiles(null);
    }
    setSelectedIndex(index);
    const segment = segmentsRef.current.find(item => item.index === index);
    beginEdit(index, segment ? segment.text : '');
    setAsrPartial('');
  }

  function requestRestart(index: number, keepAudio = false): void {
    const driver = driverRef.current;
    if (!driver || !driver.isOpen()) return;
    driver.requestRestart(index, !keepAudio);
    resetFrom(index, keepAudio);
    setHint(t('@yovoice.live.restarting', { n: index + 1 }));
    setHintIsError(false);
  }

  // 点击分段：演播中点击其他段即从该段重录，否则选中该段并直接在原位置编辑。
  function selectSegment(index: number, fromServer = false): void {
    if (!fromServer && driving && index !== selectedIndex) { requestRestart(index); return; }
    // 切换到别的段前先把未同步的编辑写回，避免丢失（写回的是原来那一段）。
    if (index !== selectedIndexRef.current) flushEditSync();
    setSelectedIndex(index);
    const segment = segmentsRef.current.find(item => item.index === index);
    beginEdit(index, segment ? segment.text : '', !fromServer);
    if (editTimer.current !== null) { window.clearTimeout(editTimer.current); editTimer.current = null; }
    setAsrPartial('');
  }

  // 编辑防抖 2 秒后同步，失焦立即同步。index 必须跟着文本一起带过来，
  // 避免“文字是上一段的、段号已经是下一段的”这种错位写回。
  function scheduleEditSync(index: number, value: string): void {
    if (editTargetRef.current !== null && editTargetRef.current !== index) return;
    editTextRef.current = value;
    editTargetRef.current = index;
    if (editTimer.current !== null) window.clearTimeout(editTimer.current);
    editTimer.current = window.setTimeout(() => { editTimer.current = null; flushEditSync(index); }, 2000);
  }

  // targetIndex 由调用方显式给出（失焦时就是那一行自己的段号）；不给则用
  // 当前编辑目标。目标与文本不匹配时宁可不写，也不能写串段。
  function flushEditSync(targetIndex?: number): void {
    if (editTimer.current !== null) { window.clearTimeout(editTimer.current); editTimer.current = null; }
    const index = targetIndex ?? editTargetRef.current;
    if (index === null || index === undefined || !sessionId) return;
    if (editTargetRef.current !== null && editTargetRef.current !== index) return;
    const text = editTextRef.current.trim();
    const segment = segmentsRef.current.find(item => item.index === index);
    if (!segment || segment.text === text) return;
    // AI 段改词后旧音频作废：本地先回到「待播」，行尾会出现单条重新生成按钮。
    setSegments(list => list.map(item => item.index === index
      ? {
        ...item,
        text,
        ...(item.source === 'tts' ? { status: 'pending' as const, audio_url: null } : {}),
      }
      : item));
    // 带上“客户端以为的当前文本”：服务端据此拒绝过期/错位的写回，
    // 宁可不写，也不能把一段的文字写到另一段上。
    editSyncRef.current = updateLiveSegment(sessionId, index, text, segment.text)
      .then(() => {
        setHint(t('@yovoice.live.segmentUpdated', { n: index + 1 }));
        setHintIsError(false);
      })
      .catch(() => {
        setHint(t('@yovoice.live.segmentConflict', { n: index + 1 }));
        setHintIsError(true);
        // 写回被拒：以服务端为准把这一行恢复回去，避免界面继续显示错文本。
        void getLiveSession(sessionId).then(data => {
          const server = data.segments.find(item => item.index === index);
          if (!server) return;
          setSegments(list => list.map(item => item.index === index
            ? { ...item, text: server.text, status: server.status, audio_url: server.audio_url }
            : item));
          applyTimeline(data);
        }).catch(() => undefined);
      });
  }

  // 文本改动作废音频后（状态回到「待播」），只补这一条的音频，不整场重来。
  // 演播中也可以补：这一段已经播过（或正在播）时，生成完从这一段重演，
  // 否则新音频永远听不到。
  async function handleRegenerateSegment(index: number): Promise<void> {
    if (!sessionId || regeneratingIndex !== null) return;
    setRegeneratingIndex(index);
    setHint(t('@yovoice.live.regenerating', { n: index + 1 }));
    setHintIsError(false);
    segmentAudioRefs.current.get(index)?.pause();
    try {
      // 刚失焦触发的文本同步可能还在路上：等它落库，否则会按旧文本重新朗读。
      if (editSyncRef.current) {
        await editSyncRef.current;
        editSyncRef.current = null;
      }
      const data = await generateLiveSegment(sessionId, index);
      setSegments(list => list.map(item => item.index === index ? {
        ...item,
        status: data.status,
        audio_url: data.audio_url,
        start_seconds: data.start_seconds,
        long_pauses: data.long_pauses ?? [],
      } : item));
      setTotalSeconds(data.total_seconds);
      const current = activeAudioIndexRef.current;
      if (driving && current !== null && index <= current) {
        // 演播已经走过这一段：从这里重播（保留刚生成的音频，不再删一遍）。
        requestRestart(index, true);
        setHint(t('@yovoice.live.regeneratedRestart', { n: index + 1 }));
      } else {
        setHint(t('@yovoice.live.regenerated', { n: index + 1 }));
      }
    } catch (error) {
      setHint(t('@yovoice.live.regenerateFailed', { n: index + 1, reason: (error as Error).message }));
      setHintIsError(true);
    } finally {
      setRegeneratingIndex(null);
    }
  }

  // 句内长停顿：只提示，用户确认后才调用压缩。
  async function handleCompressPauses(index: number): Promise<void> {
    if (!sessionId || compressingIndex !== null) return;
    setPauseConfirmIndex(null);
    setCompressingIndex(index);
    setHint(t('@yovoice.live.compressing', { n: index + 1 }));
    setHintIsError(false);
    segmentAudioRefs.current.get(index)?.pause();
    try {
      const data = await compressLivePauses(sessionId, index);
      setSegments(list => list.map(item => item.index === index ? {
        ...item,
        status: 'generated',
        audio_url: data.audio_url,
        long_pauses: data.long_pauses ?? [],
      } : item));
      setHint(t('@yovoice.live.pausesCompressed', {
        n: index + 1,
        s: (data.removed_ms / 1000).toFixed(1),
      }));
      setHintIsError(false);
    } catch (error) {
      setHint(t('@yovoice.live.compressFailed', {
        n: index + 1,
        reason: (error as Error).message,
      }));
      setHintIsError(true);
    } finally {
      setCompressingIndex(null);
    }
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
    beginEdit(null, '');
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

  // 新建时的“角色 → 音色”绑定：空字符串表示回到自动解析。
  function setVoiceBinding(name: string, voice: string): void {
    const key = name.trim().toLowerCase();
    if (!key) return;
    setVoiceBindings(prev => {
      const next = { ...prev };
      if (voice) next[key] = voice;
      else delete next[key];
      return next;
    });
  }

  async function handleCreate(): Promise<void> {
    const text = newText.trim();
    if (!text) { setCreateError(t('@yovoice.live.needScript')); return; }
    setCreating(true);
    setCreateError('');
    try {
      const data = await startLiveSession(text, newTitle.trim(), newLiveSpeaker ? [newLiveSpeaker] : [], voiceBindings, excludedSpeakers);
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
      beginEdit(first ? first.index : null, first ? first.text : '');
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
      setScriptAnalysis(null);
      setExcludedSpeakers([]);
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
      // 授权后才拿得到带 deviceId/label 的设备列表，这时刷新才能让下拉真正可选。
      refreshMicDevices();
    }
    setStarting(true);
    void prefetchLiveTts(sessionId).catch(() => undefined);
    driver.connect();
  }

  // 真人段重录：演播中直接 restart_from；未演播（含已结束）则从这里重开一条
  // WS，服务端只丢弃这一段及之后的音频，前面的成果保留。
  async function handleRerecordSegment(index: number): Promise<void> {
    if (!sessionId) return;
    if (driving) {
      driverRef.current?.requestRestart(index);
      return;
    }
    if (starting) return;
    setStarting(true);
    try {
      const driver = ensureDriver();
      if (!driver) return;
      // 麦克风权限必须在这个点击手势里申请，否则连上后进不了 RECORDING。
      await driver.prepareAudio();
      if (segmentsRef.current.some(item => item.source === 'live' && item.index >= index)) {
        setHint(t('@yovoice.live.requestMic'));
        setHintIsError(false);
        try {
          await driver.requestMicPermission();
        } catch (error) {
          setHint(t('@yovoice.live.micDenied', { reason: (error as Error).message }));
          setHintIsError(true);
          return;
        }
        refreshMicDevices();
      }
      // 后面还有没配好音色的 AI 段时先拦住，免得演到一半报错。
      const latest = await getLiveSession(sessionId).catch(() => null);
      if (latest) {
        setMissingVoices(latest.missing_voices ?? []);
        applyTimeline(latest);
        if (latest.segments.some(item => item.index >= index && item.status === 'missing')) {
          const names = latest.segments
            .filter(item => item.index >= index && item.status === 'missing')
            .map(item => item.speaker || '—');
          setHint(t('@yovoice.live.blockedByMissing', { names: [...new Set(names)].join('、') }));
          setHintIsError(true);
          return;
        }
      }
      resetFrom(index);
      setHint(t('@yovoice.live.restarting', { n: index + 1 }));
      setHintIsError(false);
      driver.connect(index);
    } catch (error) {
      setHint((error as Error).message);
      setHintIsError(true);
    } finally {
      setStarting(false);
    }
  }

  function handleTogglePause(): void {
    driverRef.current?.togglePause();
  }

  // ── 手动录音 ──
  // 演播里遇到的情况太多：ASR 不准、正文与台词差太多、只想快速补一段。
  // 手动模式完全不跑识别，点一下开始录、再点一下停止并直接保存，原稿不动。
  async function handleManualRecord(index: number): Promise<void> {
    if (!sessionId) return;
    if (manualRecordingIndex === index) {
      manualRecorderRef.current?.stop();
      return;
    }
    if (manualRecordingIndex !== null) {
      setHint(t('@yovoice.live.manualBusy'));
      setHintIsError(true);
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: micDeviceId ? { deviceId: { exact: micDeviceId } } : true,
      });
      manualStreamRef.current = stream;
      manualChunksRef.current = [];
      const recorder = new MediaRecorder(stream);
      recorder.ondataavailable = event => { if (event.data.size) manualChunksRef.current.push(event.data); };
      recorder.onstop = () => {
        stream.getTracks().forEach(track => track.stop());
        manualStreamRef.current = null;
        manualRecorderRef.current = null;
        setManualRecordingIndex(null);
        const blob = new Blob(manualChunksRef.current, { type: recorder.mimeType || 'audio/webm' });
        manualChunksRef.current = [];
        if (!blob.size) { setHint(t('@yovoice.live.manualEmpty')); setHintIsError(true); return; }
        setManualSavingIndex(index);
        void toBase64(blob)
          .then(base64 => saveManualRecording(sessionId, index, base64))
          .then(result => {
            setSegments(result.session.segments);
            applyTimeline(result.session);
            setHint(t('@yovoice.live.manualSaved', { n: index + 1 }));
            setHintIsError(false);
          })
          .catch(error => { setHint((error as Error).message); setHintIsError(true); })
          .finally(() => setManualSavingIndex(null));
      };
      manualRecorderRef.current = recorder;
      recorder.start();
      setManualRecordingIndex(index);
      setHint(t('@yovoice.live.manualRecording', { n: index + 1 }));
      setHintIsError(false);
    } catch (error) {
      setHint(t('@yovoice.live.micDenied', { reason: (error as Error).message }));
      setHintIsError(true);
    }
  }

  // 卸载时停止手动录音，避免麦克风一直开着。
  useEffect(() => () => {
    manualRecorderRef.current?.stop();
    manualStreamRef.current?.getTracks().forEach(track => track.stop());
  }, []);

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

  // keepScript=true：保留原稿，只收下这段录音（不改写文本）。
  function handleFinishRecording(adoptAsr = false, keepScript = false): void {
    // 立刻关麦：否则服务端在收段过程中还会继续收到帧，
    // 用户听感上就是“点了按钮还要等好几秒”。
    driverRef.current?.stopMicrophone();
    driverRef.current?.sendRecordDone(adoptAsr, keepScript);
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

  // 单段播放：三角键就是“已生成”的指示器，没有音频时禁用。
  function toggleSegmentAudio(index: number): void {
    const element = segmentAudioRefs.current.get(index);
    if (!element) return;
    if (playingAudioIndex === index) { element.pause(); return; }
    if (previewMode) stopPreview();
    if (playingAudioIndex !== null) segmentAudioRefs.current.get(playingAudioIndex)?.pause();
    element.currentTime = 0;
    setHint(t('@yovoice.live.previewSegment', { n: index + 1 }));
    setHintIsError(false);
    void element.play().catch(() => undefined);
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
      case 'GENERATING': return t('@yovoice.live.status.generating');
      case 'RECORDING': return t('@yovoice.live.state.recording');
      case 'PAUSED': return t('@yovoice.live.state.paused');
      case 'FINISHED': return t('@yovoice.live.state.finished');
      case 'ERROR': return t('@yovoice.live.state.error');
      default: return t('@yovoice.live.state.idle');
    }
  }

  // “已生成/已录制”不再单独显示：三角键可用本身就是就绪信号，
  // 其余状态（待播/生成中/未录制/错误）仍保留文字，说明三角键为什么被禁用。
  function statusBadge(segment: LiveSegment) {
    if (segment.audio_url && (segment.status === 'generated' || segment.status === 'recorded')) return null;
    return <span className={`seg-status live-seg-status ${segment.status}`}>{statusLabel(segment.status)}</span>;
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
      const busy = ['AI_SPEAKING', 'RECORDING', 'PAUSED', 'GENERATING'].includes(runStateRef.current);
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
    if (runState === 'AI_SPEAKING' || runState === 'RECORDING' || runState === 'PAUSED'
      || runState === 'GENERATING') return;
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
      setSegments(list => list.map(item => item.index === frame.index
        ? {
          ...item,
          status,
          audio_url: frame.audio_url,
          long_pauses: frame.long_pauses ?? [],
          // 真人段“按识别结果通过”时，服务端会用 ASR 文本回写原稿；
          // AI 段的文本由编辑器负责，这里不覆盖，避免和未落库的改动打架。
          ...(frame.source === 'live' && frame.text ? { text: frame.text } : {}),
        }
        : item));
      setHint(t('@yovoice.live.segmentDone', { n: frame.index + 1 }));
      setHintIsError(false);
    },
    // 后台预生成完成：静默点亮该行（等人录音时后面的 AI 段也会陆续变“已生成”）。
    onSegmentPrefetched: frame => {
      setSegments(list => list.map(item => item.index === frame.index
        ? { ...item, status: 'generated', audio_url: frame.audio_url, long_pauses: frame.long_pauses ?? [] }
        : item));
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
    onRestart: (toIndex, discard) => {
      resetFrom(toIndex, !discard);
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
  const speakerOptions = useMemo(
    () => (scriptAnalysis?.speakers ?? []).filter(item => !excludedSpeakers.includes(item.name)).map(item => item.name),
    [scriptAnalysis, excludedSpeakers],
  );
  // 被划掉的候选：只在确实识别到、且用户还能撤销时才显示。
  const excludedCandidates = useMemo(
    () => excludedSpeakers.filter(name => (scriptAnalysis?.speakers ?? []).some(item => item.name === name)),
    [excludedSpeakers, scriptAnalysis],
  );
  // 没有匹配音色、也不是真人角色的角色：创建后用默认声音朗读。
  const unmatchedSpeakers = useMemo(
    () => (scriptAnalysis?.speakers ?? [])
      .filter(item => !item.has_voice && !item.is_live && !excludedSpeakers.includes(item.name))
      .map(item => item.name),
    [scriptAnalysis, excludedSpeakers],
  );
  // 新建对话框里可供绑定的 TTS 角色（真人角色由录音提供，不绑定音色）。
  const bindableSpeakers = useMemo(
    () => speakerOptions.filter(name => name.toLowerCase() !== newLiveSpeaker.toLowerCase()),
    [speakerOptions, newLiveSpeaker],
  );
  useEffect(() => {
    void listAvailableVoices().then(setVoiceChoices).catch(() => undefined);
  }, []);
  // 剧本变化时向后端拿角色列表（防抖 400ms）。角色只由后端定义一次，
  // 前端不再自己用正则猜，避免两边判定不一致。
  useEffect(() => {
    if (!newOpen) return;
    const text = newText.trim();
    if (!text) { setScriptAnalysis(null); return; }
    let alive = true;
    const timer = window.setTimeout(() => {
      void analyzeLiveScript(text, newLiveSpeaker ? [newLiveSpeaker] : [], excludedSpeakers)
        .then(result => { if (alive) setScriptAnalysis(result); })
        .catch(() => { if (alive) setScriptAnalysis(null); });
    }, 400);
    return () => { alive = false; window.clearTimeout(timer); };
  }, [newOpen, newText, newLiveSpeaker, excludedSpeakers]);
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
      {/* 从选中的那一段重开演播：服务端只丢弃该段及之后的音频，前面的成果保留。 */}
      {selectedIndex !== null && runState !== 'RECORDING' ? <Button
        size="sm"
        icon={<RefreshCw />}
        label={t('@yovoice.live.restartFromSegment', { n: selectedIndex + 1 })}
        data-testid="live-restart-from"
        tooltip={t('@yovoice.live.restartFromSegmentHint')}
        isDisabled={starting || !sessionId}
        isLoading={starting}
        onClick={() => void handleRerecordSegment(selectedIndex)}
      /> : null}
      <Button size="sm" icon={runState === 'PAUSED' ? <Play /> : <Pause />} label={runState === 'PAUSED' ? t('@yovoice.live.resume') : t('@yovoice.live.pause')} data-testid="live-pause" isDisabled={!driving || runState === 'GENERATING'} onClick={handleTogglePause} />
      <Button
        size="sm"
        icon={<Mic />}
        variant={interruptActive ? 'primary' : 'secondary'}
        label={interruptActive ? t('@yovoice.live.interruptActiveButton') : t('@yovoice.live.interrupt')}
        data-testid="live-interrupt"
        tooltip={t('@yovoice.live.interruptTooltip')}
        isDisabled={runState !== 'AI_SPEAKING' || (!playbackActive && !interruptActive)}
        onPointerDown={event => { event.preventDefault(); handleInterruptStart(); }}
        onPointerUp={handleInterruptEnd}
        onPointerLeave={handleInterruptEnd}
        onPointerCancel={handleInterruptEnd}
      />
      {runState === 'AI_SPEAKING' && (playbackActive || interruptActive) ? <span className="eyebrow live-interrupt-tip" data-testid="live-interrupt-tip">{interruptActive ? t('@yovoice.live.interruptActive') : t('@yovoice.live.interruptHold')}</span> : null}
      {runState === 'RECORDING' ? <Button size="sm" icon={<Square />} label={t('@yovoice.live.finishRecording')} data-testid="live-finish-record" onClick={() => handleFinishRecording()} /> : null}
      {runState === 'RECORDING' ? (
        <Button
          size="sm"
          icon={<Mic />}
          label={t('@yovoice.live.finishWithAsr')}
          data-testid="live-finish-record-adopt"
          tooltip={t('@yovoice.live.finishWithAsrHint')}
          isDisabled={!asrPartial.trim()}
          onClick={() => handleFinishRecording(true)}
        />
      ) : null}
      {runState === 'RECORDING' ? (
        <Button
          size="sm"
          variant="secondary"
          icon={<Check />}
          label={t('@yovoice.live.finishKeepScript')}
          data-testid="live-finish-record-keep"
          tooltip={t('@yovoice.live.finishKeepScriptHint')}
          onClick={() => handleFinishRecording(false, true)}
        />
      ) : null}
      <Button size="sm" icon={<Volume2 />} label={previewMode ? t('@yovoice.live.previewStop') : t('@yovoice.live.preview')} data-testid="live-preview" isDisabled={!previewMode && !previewable} onClick={handleTogglePreview} />
      <Button size="sm" icon={<Download />} label={t('@yovoice.live.export')} data-testid="live-export" isDisabled={!canExport} isLoading={exporting} onClick={() => void handleExport()} />
      {/* 多麦克风时选输入设备；只有默认设备时隐藏，避免工具栏多一个无意义的控件。
          用麦克风图标代替文字标签，否则窄屏下标签与下拉会折成两行。 */}
      {micDevices.length > 1 ? <Selector
        label={t('@yovoice.live.micLabel')}
        isLabelHidden
        startIcon={<Mic />}
        data-testid="live-mic-device"
        size="sm"
        width="13rem"
        value={micDeviceId}
        options={micOptions}
        onChange={chooseMicDevice}
      /> : null}    </HStack>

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
                      onChange={event => { setEditValue(segment.index, event.target.value); scheduleEditSync(segment.index, event.target.value); }}
                      onBlur={() => { flushEditSync(segment.index); setEditing(null); }}
                      onKeyDown={event => {
                        if (event.key === 'Escape') {
                          const original = segmentsRef.current.find(item => item.index === segment.index)?.text ?? '';
                          if (editTimer.current !== null) { window.clearTimeout(editTimer.current); editTimer.current = null; }
                          setEditValue(segment.index, original);
                          event.currentTarget.blur();
                        } else if ((event.metaKey || event.ctrlKey) && event.key === 'Enter') {
                          event.currentTarget.blur();
                        }
                      }}
                    />
                    {overlayBadge(segment)}
                    {statusBadge(segment)}
                  </HStack>
                ) : (
                  <button type="button" className="live-seg-main" data-testid={`live-segment-${segment.index}`} onClick={() => selectSegment(segment.index)}>
                    <span className="seg-num">{String(segment.index + 1).padStart(2, '0')}</span>
                    <span className="seg-speaker">{segment.speaker || t('@yovoice.live.narrator')}</span>
                    <span className={`seg-tag ${segment.source}`}>{segment.source === 'live' ? t('@yovoice.live.source.live') : t('@yovoice.live.source.ai')}</span>
                    {overlayBadge(segment)}
                    <span className="seg-text">{segment.text}</span>
                    {statusBadge(segment)}
                  </button>
                )}
                {segment.audio_url ? (
                  <audio
                    hidden
                    preload="none"
                    ref={element => {
                      if (element) segmentAudioRefs.current.set(segment.index, element);
                      else segmentAudioRefs.current.delete(segment.index);
                    }}
                    src={segment.audio_url}
                    data-testid={`live-segment-audio-${segment.index}`}
                    onTimeUpdate={event => syncPlayhead(segment.index, event.currentTarget)}
                    onPlay={() => setPlayingAudioIndex(segment.index)}
                    onPause={() => setPlayingAudioIndex(current => (current === segment.index ? null : current))}
                    onEnded={() => setPlayingAudioIndex(current => (current === segment.index ? null : current))}
                  />
                ) : null}
                {segment.long_pauses?.length ? (
                  <button
                    type="button"
                    className="live-seg-pause-warn"
                    data-testid={`live-segment-long-pause-${segment.index}`}
                    aria-label={t('@yovoice.live.longPauseCount', { n: segment.long_pauses.length })}
                    title={t('@yovoice.live.longPauseHint', {
                      list: segment.long_pauses.map(pause => `${(pause.duration_ms / 1000).toFixed(1)}s`).join(' / '),
                    })}
                    disabled={compressingIndex !== null}
                    onClick={() => setPauseConfirmIndex(segment.index)}
                  >
                    {compressingIndex === segment.index
                      ? <RefreshCw size={13} className="spin" />
                      : <Timer size={13} />}
                    <span>{segment.long_pauses.length}</span>
                  </button>
                ) : null}
                {segment.source === 'live' && !segment.audio_url ? null : (
                  <button
                    type="button"
                    className="live-seg-play"
                    data-testid={`live-segment-play-${segment.index}`}
                    aria-label={playingAudioIndex === segment.index ? t('@yovoice.live.pauseSegment') : t('@yovoice.live.playSegment')}
                    title={segment.audio_url
                      ? playingAudioIndex === segment.index ? t('@yovoice.live.pauseSegment') : t('@yovoice.live.playSegment')
                      : statusLabel(segment.status)}
                    disabled={!segment.audio_url}
                    onClick={() => toggleSegmentAudio(segment.index)}
                  >
                    {playingAudioIndex === segment.index
                      ? <Pause size={14} fill="currentColor" />
                      : <Play size={14} fill="currentColor" />}
                  </button>
                )}
                {segment.source === 'live' ? (
                  <button
                    type="button"
                    className={`live-seg-regen ${manualRecordingIndex === segment.index ? 'is-recording' : ''}`}
                    data-testid={`live-segment-rerecord-${segment.index}`}
                    aria-pressed={manualRecordingIndex === segment.index}
                    aria-label={manualRecordingIndex === segment.index
                      ? t('@yovoice.live.manualStop')
                      : t('@yovoice.live.manualRecord')}
                    title={manualRecordingIndex === segment.index
                      ? t('@yovoice.live.manualStopHint')
                      : t('@yovoice.live.manualRecordHint')}
                    disabled={manualSavingIndex !== null || starting}
                    onClick={() => void handleManualRecord(segment.index)}
                  >
                    {manualSavingIndex === segment.index
                      ? <RefreshCw size={14} className="spin" />
                      : manualRecordingIndex === segment.index
                        ? <Square size={14} fill="currentColor" />
                        : <Mic size={14} />}
                  </button>
                ) : (
                  <button
                    type="button"
                    className="live-seg-regen"
                    data-testid={`live-segment-regenerate-${segment.index}`}
                    aria-label={t('@yovoice.live.regenerate')}
                    title={segment.status === 'missing'
                      ? t('@yovoice.live.regenerateMissing', { name: segment.speaker || '—' })
                      : driving
                        ? t('@yovoice.live.regenerateDriving')
                        : t('@yovoice.live.regenerateHint')}
                    disabled={segment.status === 'missing' || regeneratingIndex !== null}
                    onClick={() => void handleRegenerateSegment(segment.index)}
                  >
                    <RefreshCw size={14} className={regeneratingIndex === segment.index ? 'spin' : undefined} />
                  </button>
                )}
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

    {pauseConfirmIndex !== null ? (
      <AppDialog
        title={t('@yovoice.live.longPauseTitle')}
        onClose={() => setPauseConfirmIndex(null)}
        actions={<>
          <Button label={t('@yovoice.action.cancel')} onClick={() => setPauseConfirmIndex(null)} />
          <Button
            variant="primary"
            label={t('@yovoice.live.longPauseConfirm')}
            data-testid="live-compress-pauses"
            onClick={() => void handleCompressPauses(pauseConfirmIndex)}
          />
        </>}
      >
        <p>{t('@yovoice.live.longPauseBody', {
          n: pauseConfirmIndex + 1,
          list: (segments.find(item => item.index === pauseConfirmIndex)?.long_pauses ?? [])
            .map(pause => `${(pause.duration_ms / 1000).toFixed(1)}s`)
            .join(' / '),
        })}</p>
      </AppDialog>
    ) : null}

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
      {/* 识别到的角色：可划掉误识别（正文里的冒号、论文标题等），也可撤销。 */}
      {speakerOptions.length > 0 || excludedCandidates.length > 0 ? <VStack gap={2} data-testid="live-detected-speakers">
        <span className="eyebrow">{t('@yovoice.live.detectedSpeakers')}</span>
        <small className="live-binding-tip">{t('@yovoice.live.detectedSpeakersHint')}</small>
        <HStack gap={2} wrap="wrap">
          {speakerOptions.map(name => {
            const item = scriptAnalysis?.speakers.find(entry => entry.name === name);
            return <HStack key={name} gap={1} vAlign="center" className="live-detected-row">
              <span className="live-binding-name">{name}</span>
              <small className="muted">{t('@yovoice.live.speakerSegments', { count: item?.segments ?? 0 })}</small>
              <Button
                size="sm"
                variant="ghost"
                isIconOnly
                icon={<X size={14} />}
                label={t('@yovoice.live.notASpeaker', { name })}
                data-testid={`live-exclude-speaker-${name}`}
                onClick={() => setExcludedSpeakers(list => [...list, name])}
              />
            </HStack>;
          })}
          {excludedCandidates.map(name => <HStack key={`excluded-${name}`} gap={1} vAlign="center" className="live-detected-row is-excluded">
            <span className="live-binding-name">{name}</span>
            <small className="muted">{t('@yovoice.live.excludedSpeaker')}</small>
            <Button
              size="sm"
              variant="ghost"
              isIconOnly
              icon={<Undo2 size={14} />}
              label={t('@yovoice.live.undoExclude', { name })}
              data-testid={`live-undo-exclude-${name}`}
              onClick={() => setExcludedSpeakers(list => list.filter(entry => entry !== name))}
            />
          </HStack>)}
        </HStack>
      </VStack> : null}
      {unmatchedSpeakers.length > 0 ? <p className="live-warning" data-testid="live-unmatched-speakers">
        {t('@yovoice.live.unmatchedSpeakers', { names: unmatchedSpeakers.join('、') })}
      </p> : null}
      {bindableSpeakers.length > 0 ? (
        <VStack gap={2} data-testid="live-voice-bindings">
          <span className="eyebrow">{t('@yovoice.live.voiceBindings')}</span>
          <small className="live-binding-tip">{t('@yovoice.live.voiceBindingsHint')}</small>
          {bindableSpeakers.map(name => (
            <HStack key={name} gap={2} vAlign="center" wrap="wrap">
              <span className="live-binding-name">{name}</span>
              <DropdownMenu
                hasChevron
                button={{
                  size: 'sm',
                  variant: 'secondary',
                  label: displayVoiceName(voiceBindings[name.toLowerCase()])
                    || t('@yovoice.live.voiceBindingAuto'),
                }}
                items={[
                  { label: t('@yovoice.live.voiceBindingAuto'), onClick: () => setVoiceBinding(name, '') },
                  ...voiceChoices.map(voice => ({
                    label: displayVoiceName(voice),
                    onClick: () => setVoiceBinding(name, voice),
                  })),
                ]}
              />
            </HStack>
          ))}
        </VStack>
      ) : null}
    </AppDialog> : null}
  </VStack>;
}
