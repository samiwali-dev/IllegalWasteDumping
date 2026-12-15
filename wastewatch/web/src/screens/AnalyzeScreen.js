// Video analysis: queue a job (upload or validation sample), follow its progress, then review the
// whole-timeline result with the player, the score timeline, every event and its evidence.
import React, { useCallback, useEffect, useRef, useState } from 'react';
import { Image, Platform, Pressable, View } from 'react-native';
import * as DocumentPicker from 'expo-document-picker';
import { useAuth } from '../auth';
import { absolute } from '../api';
import { localName, useI18n } from '../i18n';
import Timeline from '../components/Timeline';
import VideoPlayer from '../components/VideoPlayer';
import { InterpretationChip, KindChip, StatusChip, VerdictChip, fmtDate, vocabNote } from '../components/Status';
import { Bars, Button, Card, Chip, Col, Empty, ErrorText, Field, Grid, H2, KV, Muted, Notice, PageHead, Progress, Row, Segmented, Stat, T, num, pct, useTheme } from '../ui';

const MODELS = ['svm', 'mlp', 'movinet_clip', 'movinet_window'];
const ACTIVE = 'queued running'.split(' ');

export default function AnalyzeScreen({ go, params }) {
  const c = useTheme();
  const { t, lang } = useI18n();
  const { api, base, can } = useAuth();
  const [samples, setSamples] = useState([]);
  const [filter, setFilter] = useState('all');
  const [picked, setPicked] = useState(null);
  const [mode, setMode] = useState('balanced');
  const [models, setModels] = useState(MODELS);
  const [sourceName, setSourceName] = useState('');
  const [zone, setZone] = useState('');
  const [history, setHistory] = useState([]);
  const [current, setCurrent] = useState(params?.id || null);
  const [job, setJob] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');

  const loadHistory = useCallback(() => api.analyses().then(setHistory).catch(() => {}), [api]);
  useEffect(() => {
    api.samples().then(r => setSamples(r.samples)).catch(e => setError(e.message));
    api.settings().then(r => setMode(r.values['analysis.default_mode'])).catch(() => {});
    loadHistory();
  }, [api]);
  useEffect(() => { if (params?.id) setCurrent(params.id); }, [params?.id]);

  // Poll the selected job while it is queued or running.
  useEffect(() => {
    if (!current) { setJob(null); return; }
    let live = true, timer;
    const tick = async () => {
      try {
        const j = await api.analysis(current);
        if (!live) return;
        setJob(j);
        if (ACTIVE.includes(j.status)) timer = setTimeout(tick, 1000);
        else loadHistory();
      } catch (e) { if (live) setError(e.message); }
    };
    tick();
    return () => { live = false; clearTimeout(timer); };
  }, [current, api]);

  const pickFile = async () => {
    const res = await DocumentPicker.getDocumentAsync({ type: ['video/*'], copyToCacheDirectory: true });
    if (!res.canceled && res.assets?.length) { setPicked({ kind: 'file', asset: res.assets[0] }); setError(''); }
  };
  const submit = async () => {
    if (!picked) return;
    setBusy(true); setError('');
    try {
      const chosen = models.length === MODELS.length ? null : models;
      const j = picked.kind === 'sample' ? await api.submitSample(picked.id, mode, chosen) : await api.submitUpload(picked.asset, mode, chosen, sourceName, zone);
      setCurrent(j.id); setJob(j); loadHistory();
    } catch (e) { setError(e.message); } finally { setBusy(false); }
  };
  const cancel = async () => { try { await api.cancelAnalysis(current); } catch (e) { setError(e.message); } };
  const toggleModel = m => setModels(ms => (ms.includes(m) ? (ms.length > 1 ? ms.filter(x => x !== m) : ms) : [...ms, m]));
  const shown = samples.filter(s => filter === 'all' || (filter === 'dumping' ? s.label === 1 : s.label === 0));

  return (
    <View>
      <PageHead eyebrow={t('analyzeEyebrow')} title={t('analyzeTitle')} subtitle={t('analyzeSub')} />
      <Col gap={20}>
        {can('reviewer') ? (
          <Grid min={360}>
            <Card title={t('chooseSource')} subtitle={t('chooseSourceSub')}>
              <Row>
                <Button onPress={pickFile} icon="⇪">{t('uploadVideo')}</Button>
                {picked ? <Chip tone="brand">{picked.kind === 'sample' ? picked.id : picked.asset.name}</Chip> : <Muted>{t('noVideo')}</Muted>}
              </Row>
              {picked?.kind === 'file' ? (
                <Grid min={160} gap={10}>
                  <Field label={t('sourceName')} value={sourceName} onChangeText={setSourceName} placeholder={t('sourceNamePh')} />
                  <Field label={t('zone')} value={zone} onChangeText={setZone} placeholder={t('zonePh')} />
                </Grid>
              ) : null}
              <Row justify="space-between">
                <T size={12.5} weight="600">{t('samples')}</T>
                <Segmented small value={filter} onChange={setFilter} options={[['all', t('all')], ['dumping', t('dumping')], ['normal', t('noDumping')]]} />
              </Row>
              <View style={{ maxHeight: 180, overflow: 'scroll' }}>
                <Row gap={6}>
                  {shown.map(s => (
                    <Pressable key={s.video_id} onPress={() => setPicked({ kind: 'sample', id: s.video_id })} accessibilityRole="button"
                      style={({ hovered }) => [{ paddingHorizontal: 9, paddingVertical: 5, borderRadius: 4, borderWidth: 1, borderColor: c.line, backgroundColor: c.card },
                        picked?.id === s.video_id && { borderColor: c.brand, backgroundColor: c.brandSoft }, hovered && { backgroundColor: c.soft }]}>
                      <T size={11.5} mono>{`${s.video_id.replace('.mp4', '')} · ${s.duration.toFixed(0)}s`}</T>
                      <View style={{ height: 2, marginTop: 3, backgroundColor: s.label ? c.danger : c.lineStrong }} />
                    </Pressable>
                  ))}
                </Row>
              </View>
              <Muted>{t('samplesNote')}</Muted>
            </Card>
            <Card title={t('analysisSettings')}>
              <T size={12.5} weight="600">{t('scanMode')}</T>
              <Segmented value={mode} onChange={setMode} options={[['fast', t('mode_fast')], ['balanced', t('mode_balanced')], ['high', t('mode_high')]]} />
              <Muted>{t(`mode_${mode}_desc`)}</Muted>
              <T size={12.5} weight="600">{t('modelsToRun')}</T>
              <Row gap={6}>
                {MODELS.map(m => (
                  <Pressable key={m} onPress={() => toggleModel(m)} accessibilityRole="checkbox" accessibilityState={{ checked: models.includes(m) }}
                    style={{ paddingHorizontal: 10, paddingVertical: 6, borderRadius: 4, borderWidth: 1, borderColor: models.includes(m) ? c.brand : c.lineStrong, backgroundColor: models.includes(m) ? c.brandSoft : c.card }}>
                    <T size={12}>{`${models.includes(m) ? '☑' : '☐'} ${t(`model_${m}`)}`}</T>
                  </Pressable>
                ))}
              </Row>
              <Muted>{t('modelsNote')}</Muted>
              <ErrorText>{error}</ErrorText>
              <Button primary onPress={submit} busy={busy} disabled={!picked}>{t('startAnalysis')}</Button>
            </Card>
          </Grid>
        ) : <Notice tone="info">{t('viewerCannotSubmit')}</Notice>}

        {job ? <JobView job={job} onCancel={cancel} api={api} base={base} go={go} /> : null}

        <Card title={t('analysisHistory')} right={<Button small ghost onPress={loadHistory}>{t('refresh')}</Button>}>
          {!history.length ? <Empty title={t('noAnalyses')} /> : history.map(h => (
            <Pressable key={h.id} onPress={() => setCurrent(h.id)} style={({ hovered }) => [{ paddingVertical: 8, paddingHorizontal: 6, borderBottomWidth: 1, borderBottomColor: c.line, borderRadius: 4 },
              current === h.id && { backgroundColor: c.brandSoft }, hovered && { backgroundColor: c.soft }]}>
              <Row justify="space-between">
                <View style={{ flexShrink: 1 }}>
                  <T size={13} weight="600">{`${h.video_name} · ${t(`mode_${h.mode}`)}`}</T>
                  <Muted>{`${h.id} · ${h.source_name || '—'} · ${fmtDate(h.created_at, lang)}`}</Muted>
                </View>
                <Row gap={6}>
                  {h.decision ? <Chip tone={h.decision.littering_candidate ? 'danger' : 'ok'}>{h.decision.littering_candidate ? t('candidateFound') : t('noCandidate')}</Chip> : null}
                  <Chip tone={h.status === 'done' ? 'muted' : h.status === 'failed' ? 'danger' : 'info'}>{t(`job_${h.status}`)}</Chip>
                </Row>
              </Row>
            </Pressable>
          ))}
        </Card>
      </Col>
    </View>
  );
}

function JobView({ job, onCancel, api, base, go }) {
  const { t } = useI18n();
  if (job.status !== 'done') {
    return (
      <Card title={`${job.video_name} · ${job.id}`} right={<Chip tone={job.status === 'failed' ? 'danger' : 'info'}>{t(`job_${job.status}`)}</Chip>}>
        {job.status === 'queued' ? <Muted>{`${t('queuePosition')}: ${job.queue_position ?? '—'}`}</Muted> : null}
        {ACTIVE.includes(job.status) ? (
          <>
            <Row justify="space-between"><T size={13}>{t(`stage_${job.stage}`)}</T><T size={13} mono>{`${Math.round(job.progress * 100)}%`}</T></Row>
            <Progress value={job.progress} />
            <Row><Button danger small onPress={onCancel}>{t('cancel')}</Button></Row>
          </>
        ) : null}
        {job.error ? <Notice tone="danger" title={t('analysisFailed')}>{job.error}</Notice> : null}
      </Card>
    );
  }
  return <Result job={job} api={api} base={base} go={go} />;
}

function Result({ job, api, base, go }) {
  const c = useTheme();
  const { t, lang } = useI18n();
  const r = job.result;
  const player = useRef(null);
  const [time, setTime] = useState(null);
  const [dlError, setDlError] = useState('');
  const d = r.decision;
  const tracks = r.events.filter(e => e.located?.trajectory).map(e => ({ trajectory: e.located.trajectory, color: e.verdict === 'littering_candidate' ? '#FF2D20' : '#F2B84B',
    label: e.item ? localName(e.item, lang) : '' }));
  const seek = s => { player.current?.seek(s); setTime(s); };
  const download = (fmt) => api.download(`/api/analyses/${job.id}/export.${fmt}`, `${job.id}.${fmt}`).catch(e => setDlError(e.message));
  return (
    <Col gap={16}>
      <Card tone={d.littering_candidate ? 'dangerSoft' : 'okSoft'}>
        <Row justify="space-between">
          <View style={{ gap: 4, flexShrink: 1 }}>
            <H2 tone={d.littering_candidate ? 'danger' : 'ok'}>{d.littering_candidate ? t('verdictDumping') : t('verdictNone')}</H2>
            <Muted>{`${job.video_name} · ${t(`mode_${r.mode}`)} · ${t('hybridProb')} ${num(d.video_probability, 2)} (${t('threshold')} ${d.threshold}) · ${t(`fusion_${d.fusion}`)}`}</Muted>
          </View>
          <Row gap={6}>
            <Button small onPress={() => download('pdf')}>PDF</Button>
            <Button small onPress={() => download('csv')}>CSV</Button>
            <Button small onPress={() => download('json')}>JSON</Button>
          </Row>
        </Row>
        <ErrorText>{dlError}</ErrorText>
        <Muted>{t('reviewNote')}</Muted>
      </Card>
      <Grid min={420}>
        <Card title={t('videoAndTimeline')} subtitle={t('videoAndTimelineSub')}>
          {job.video_url ? <VideoPlayer ref={player} src={absolute(base, job.video_url)} frameSize={[r.video.width, r.video.height]} tracks={tracks} onTime={setTime} /> :
            <Notice tone="info">{t('videoNotKept')}</Notice>}
          <Timeline points={r.timeline} duration={r.video.duration} threshold={0.35} events={r.events} playhead={time} onSeek={job.video_url ? seek : undefined} label={t('timeline')} />
          <Muted>{t('timelineLegend')}</Muted>
        </Card>
        <Col gap={16}>
          <Card title={t('coverage')} subtitle={t('coverageSub')}>
            <Row gap={8}>
              <Stat value={`${r.video.duration.toFixed(1)} s`} label={t('duration')} />
              <Stat value={r.coverage.frames_decoded} label={t('framesDecoded')} />
              <Stat value={r.coverage.windows} label={t('windowsScored')} />
              <Stat value={`${r.coverage.hop_seconds} s`} label={t('hop')} />
            </Row>
            <KV k={t('framesInWindows')} v={pct(r.coverage.fraction_of_frames_in_windows)} mono />
            <KV k={t('resolution')} v={`${r.video.width}×${r.video.height} · ${r.video.fps} fps`} mono />
            <KV k={t('engine')} v={r.engine_version} mono />
          </Card>
          <Card title={t('models')} subtitle={t('modelsSub')}>
            <Bars rows={Object.entries(r.models).map(([k, v]) => ({ label: t(`model_${k}`), value: v.score, color: v.score >= 0.5 ? c.danger : c.lineStrong }))} max={1} format={v => num(v, 2)} labelWidth={150} />
            <KV k={t('hybridProb')} v={num(d.video_probability, 3)} mono />
            {r.errors?.length ? <Notice tone="warn" title={t('partialErrors')}>{r.errors.join('\n')}</Notice> : null}
          </Card>
        </Col>
      </Grid>
      <H2>{`${t('events')} (${r.events.length})`}</H2>
      {!r.events.length ? <Empty title={t('noEvents')}>{t('noEventsBody')}</Empty> : r.events.map((e, i) => <EventCard key={i} e={e} n={i + 1} r={r} base={base} seek={job.video_url ? seek : null} go={go} />)}
    </Col>
  );
}

function EventCard({ e, n, r, base, seek, go }) {
  const c = useTheme();
  const { t, lang } = useI18n();
  const m = e.media || {};
  return (
    <Card title={`${t('event')} ${n} · ${e.start.toFixed(1)}–${e.end.toFixed(1)} s`}
      right={<Row gap={6}><VerdictChip verdict={e.verdict} /><KindChip kind={e.kind} /><InterpretationChip value={e.interpretation} />{e.status ? <StatusChip status={e.status} /> : null}</Row>}>
      <Grid min={300}>
        <Col gap={8}>
          <KV k={t('eventProb')} v={num(e.probability, 3)} mono />
          <KV k={t('peak')} v={`${e.peak_time.toFixed(1)} s (${num(e.peak_score, 2)})`} mono />
          {e.located ? <KV k={t('releaseAt')} v={`${e.located.release_time.toFixed(1)} s`} mono /> : null}
          {e.located?.owner ? <KV k={t('droppedBy')} v={t(`owner_${e.located.owner.kind}`)} /> : null}
          {e.kind ? <Muted>{t('kindNote')}</Muted> : null}
          <KV k={t('item')} v={e.item ? `${localName(e.item, lang)} · ${localName(e.item, lang, 'bin')}${e.item.confidence != null ? ` (${pct(e.item.confidence)})` : ''}${vocabNote(e.item.source, t)}` : '—'} />
          {e.item?.below_threshold ? <Muted>{t('belowThreshold')}</Muted> : null}
          {e.video_level ? <Notice tone="warn">{t('videoLevelEvent')}</Notice> : null}
          {e.merged_peaks?.length > 1 ? <Muted>{`${t('mergedPeaks')}: ${e.merged_peaks.map(p => `${p.toFixed(1)} s`).join(', ')}`}</Muted> : null}
          <Muted>{e.locator_method === 'default_weights' ? t('locatorDefaultNote') : ''}</Muted>
          <Row gap={6}>
            {seek ? <Button small onPress={() => seek(e.located?.release_time ?? e.peak_time)}>{t('jumpTo')}</Button> : null}
            {e.incident_id ? <Button small primary onPress={() => go('incidents', { id: e.incident_id })}>{t('openIncident')}</Button> : null}
          </Row>
        </Col>
        {m.annotated ? <Image source={{ uri: absolute(base, m.annotated) }} style={{ width: '100%', aspectRatio: r.video.width / r.video.height, borderRadius: 4, backgroundColor: c.dark }} resizeMode="contain" accessibilityLabel={t('evidence')} /> :
          <Muted>{e.verdict === 'dismissed' ? t('dismissedNoEvidence') : t('noEvidence')}</Muted>}
      </Grid>
      {m.crop || m.trajectory || m.clip ? (
        <Row gap={10} align="flex-start">
          {m.crop ? <Image source={{ uri: absolute(base, m.crop) }} style={{ width: 120, height: 120, borderRadius: 4, backgroundColor: c.dark }} resizeMode="contain" accessibilityLabel={t('crop')} /> : null}
          {m.trajectory ? <Image source={{ uri: absolute(base, m.trajectory) }} style={{ width: 213, height: 120, borderRadius: 4, backgroundColor: c.dark }} resizeMode="contain" accessibilityLabel={t('trajectory')} /> : null}
          {m.clip && Platform.OS === 'web' ? React.createElement('video', { src: absolute(base, m.clip), controls: true, muted: true, loop: true, style: { width: 213, height: 120, background: '#000', borderRadius: 4 } }) : null}
        </Row>
      ) : null}
    </Card>
  );
}
