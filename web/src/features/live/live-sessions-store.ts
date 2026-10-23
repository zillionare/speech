// 演播会话的外部小仓库：让侧栏二级菜单与在线演播页共享同一份会话列表。
// 页面负责取数/增删，侧栏只读取快照并转发点击，避免把整套演播状态提到顶层。
import { useSyncExternalStore } from 'react';
import type { LiveSession } from './live-api';

export interface LiveSessionsSnapshot {
  sessions: LiveSession[];
  activeId: string | null;
}

let snapshot: LiveSessionsSnapshot = { sessions: [], activeId: null };
const listeners = new Set<() => void>();

function emit(): void {
  for (const listener of listeners) listener();
}

function subscribe(listener: () => void): () => void {
  listeners.add(listener);
  return () => { listeners.delete(listener); };
}

function getSnapshot(): LiveSessionsSnapshot {
  return snapshot;
}

// 页面在会话列表或当前会话变化时推送一次；引用不变时跳过，避免多余渲染。
export function setLiveSessions(sessions: LiveSession[], activeId: string | null): void {
  if (snapshot.sessions === sessions && snapshot.activeId === activeId) return;
  snapshot = { sessions, activeId };
  emit();
}

export function useLiveSessions(): LiveSessionsSnapshot {
  return useSyncExternalStore(subscribe, getSnapshot, getSnapshot);
}

export interface LiveSessionActions {
  open: (sessionId: string) => void;
  remove: (sessionId: string) => void;
}

let actions: LiveSessionActions | null = null;

// 演播页挂载时注册实际操作，卸载时清空，侧栏点击始终转发到当前页面实例。
export function registerLiveSessionActions(next: LiveSessionActions | null): void {
  actions = next;
}

export function openLiveSession(sessionId: string): void {
  actions?.open(sessionId);
}

export function removeLiveSession(sessionId: string): void {
  actions?.remove(sessionId);
}
