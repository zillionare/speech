import { useState, type ReactNode } from 'react';
import { ResizeHandle, type ResizableProps } from '@astryxdesign/core/Resizable';
import { Button } from '@astryxdesign/core/Button';
import { HStack, VStack } from '@astryxdesign/core/Layout';
import { useTranslator } from '@astryxdesign/core/i18n';
import { AudioLines, ChevronRight, Mic, Music, Pencil, Radio, Settings2, Trash2 } from 'lucide-react';
import { projectKind, type Draft, type State } from '../shared/workbench';
import { overflowTitle } from '../shared/ui/overflow-title';
import { UpdateSidebarCard } from '../features/update/update-notice';
import { openLiveSession, removeLiveSession, useLiveSessions } from '../features/live/live-sessions-store';

function formatLiveDate(value: string): string {
  return value ? value.slice(5, 16).replace('T', ' ') : '';
}

// 侧栏：新建入口、作品类型、声音库、最近作品、创作助手与设置。
export function SidebarNav(props: {
  page: string;
  setPage: (id: string) => void;
  newDraft: ReactNode;
  state: State;
  draft: Draft;
  selectDraft: (item: Draft) => void;
  removeDraft: (item: Draft) => void;
  resizable: ResizableProps;
}) {
  const t = useTranslator();
  const { page, setPage, newDraft, state, draft, selectDraft, removeDraft, resizable } = props;
  const [recentOpen, setRecentOpen] = useState(() => localStorage.getItem('yovoice-recent-open') !== 'false');
  const [liveOpen, setLiveOpen] = useState(() => localStorage.getItem('yovoice-live-sessions-open') !== 'false');
  const live = useLiveSessions();
  const projectActive = page === 'create' || page === 'history';
  return <VStack as="nav" className="sidebar" aria-label={t('@yovoice.nav.main')} gap={6} data-testid="sidebar">
    {newDraft}
    <VStack className="sidebar-destinations" gap={2}>
      {(['text', 'story', 'music'] as const).map(kind => {
        // 编曲生成并入音乐生成：两类作品都高亮「音乐生成」。
        const group = (k: string) => k === 'score' ? 'music' : k;
        const selected = group(page) === kind || (projectActive && group(projectKind(draft)) === kind);
        return <Button key={kind} data-testid={`nav-${kind}`} label={t(`@yovoice.project.${kind}`)} variant="ghost" icon={kind === 'text' ? <Mic /> : kind === 'story' ? <Pencil /> : <Music />} className={`nav-item ${selected ? 'selected' : ''}`} aria-current={selected ? 'page' : undefined} onClick={() => setPage(kind)} />;
      })}
      <Button data-testid="nav-characters" label={t('@yovoice.nav.characters')} variant="ghost" icon={<AudioLines />} className={`nav-item ${page === 'characters' || page === 'voices' ? 'selected' : ''}`} aria-current={page === 'characters' || page === 'voices' ? 'page' : undefined} onClick={() => setPage('characters')} />
      <Button data-testid="nav-live" label={t('@yovoice.nav.live')} variant="ghost" icon={<Radio />} className={`nav-item ${page === 'live' ? 'selected' : ''}`} aria-current={page === 'live' ? 'page' : undefined} onClick={() => setPage('live')} />
      {live.sessions.length > 0 ? <details className="sidebar-live" open={liveOpen} data-testid="sidebar-live-sessions">
        <summary onClick={event => { event.preventDefault(); const open = !liveOpen; setLiveOpen(open); localStorage.setItem('yovoice-live-sessions-open', String(open)); }}>
          <ChevronRight aria-hidden />{t('@yovoice.live.sessions', { count: live.sessions.length })}
        </summary>
        <VStack className="sidebar-live-list" gap={1}>
          {live.sessions.map(session => <HStack key={session.session_id} className={`sidebar-live-row ${page === 'live' && session.session_id === live.activeId ? 'current' : ''}`} gap={0} vAlign="center">
            <button type="button" className="sidebar-live-link" data-testid={`sidebar-live-session-${session.session_id}`} title={session.title || session.first_text || session.session_id} aria-current={page === 'live' && session.session_id === live.activeId ? 'page' : undefined} onClick={() => { setPage('live'); openLiveSession(session.session_id); }}>
              <span className="sidebar-live-title">{session.title || session.first_text || session.session_id}</span>
              <span className="sidebar-live-meta">{formatLiveDate(session.created_at)} · {t('@yovoice.live.segmentCount', { count: session.segment_count })}{session.has_final ? ` · ${t('@yovoice.live.finishedMark')}` : ''}</span>
            </button>
            <Button className="sidebar-live-delete" label={t('@yovoice.action.delete')} icon={<Trash2 />} isIconOnly size="sm" variant="ghost" data-testid={`sidebar-live-delete-${session.session_id}`} onClick={() => removeLiveSession(session.session_id)} />
          </HStack>)}
        </VStack>
      </details> : null}
    </VStack>
    <details className="recent-projects" open={recentOpen}>
      <summary onClick={event => { event.preventDefault(); const open = !recentOpen; setRecentOpen(open); localStorage.setItem('yovoice-recent-open', String(open)); }}><ChevronRight aria-hidden />{t('@yovoice.nav.recent')}</summary>
      <VStack className="project-list" gap={1}>{[...state.drafts].sort((a, b) => (b.updatedAt ?? '').localeCompare(a.updatedAt ?? '')).slice(0, 5).map(item => <HStack key={item.id} className={`project-row ${item.id === draft.id && page === 'create' ? 'current' : ''}`} gap={0}>
        <Button label={item.id === draft.id ? draft.title : item.title} variant="ghost" size="sm" className="project-link grow" onPointerEnter={overflowTitle} aria-current={item.id === draft.id && page === 'create' ? 'page' : undefined} onClick={() => selectDraft(item)} />
        <Button className="project-quick-delete" label={t('@yovoice.nav.deleteProject', { title: item.id === draft.id ? draft.title : item.title })} icon={<Trash2 />} isIconOnly size="sm" variant="ghost" onClick={() => removeDraft(item.id === draft.id ? draft : item)} />
      </HStack>)}</VStack>
    </details>
    <VStack className="sidebar-bottom" gap={3}><UpdateSidebarCard />
      <Button data-testid="nav-settings" label={t('@yovoice.nav.settings')} icon={<Settings2 size={18} />} variant="ghost" className={`nav-item ${page === 'settings' ? 'selected' : ''}`} onClick={() => setPage('settings')} /></VStack>
    <ResizeHandle label={t('@yovoice.nav.resize')} direction="horizontal" position="overlay" pillPlacement="center" resizable={resizable} isAlwaysVisible={false} />
  </VStack>;
}
