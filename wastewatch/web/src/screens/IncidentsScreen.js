// Incident management: search and filter stored incidents, open one, inspect its evidence and
// make a human review decision (with optional corrections). Nothing here is decided automatically.
import React, { useCallback, useEffect, useState } from 'react';
import { Image, Platform, Pressable, View } from 'react-native';
import { useAuth } from '../auth';
import { absolute } from '../api';
import { localName, useI18n } from '../i18n';
import Evidence from '../components/Evidence';
import VideoPlayer from '../components/VideoPlayer';
import { INTERPRETATIONS, InterpretationChip, KindChip, STATUSES, StatusChip, VerdictChip, fmtDate, vocabNote } from '../components/Status';
import { Button, Card, Chip, Col, Empty, ErrorText, Field, Grid, H2, KV, Muted, Notice, PageHead, Row, Segmented, T, Toggle, num, pct, useTheme } from '../ui';

export default function IncidentsScreen({ go, params }) {
  const { t } = useI18n();
  const [selected, setSelected] = useState(params?.id || null);
  useEffect(() => { if (params?.id) setSelected(params.id); }, [params?.id]);
  return (
    <View>
      <PageHead eyebrow={t('incidentsEyebrow')} title={t('incidentsTitle')} subtitle={t('incidentsSub')} />
      {selected ? <IncidentDetail id={selected} onBack={() => setSelected(null)} go={go} /> : <IncidentList onOpen={setSelected} />}
    </View>
  );
}

function IncidentList({ onOpen }) {
  const c = useTheme();
  const { t, lang } = useI18n();
  const { api } = useAuth();
  const [status, setStatus] = useState('');
  const [origin, setOrigin] = useState('');
  const [q, setQ] = useState('');
  const [dateFrom, setDateFrom] = useState('');
  const [dateTo, setDateTo] = useState('');
  const [minConf, setMinConf] = useState('');
  const [unique, setUnique] = useState(true);
  const [sort, setSort] = useState('newest');
  const [page, setPage] = useState(1);
  const [data, setData] = useState(null);
  const [error, setError] = useState('');

  const filters = { status, origin, q: q.trim(), date_from: dateFrom, date_to: dateTo, min_confidence: minConf, unique };
  const load = useCallback(() => {
    setError('');
    api.incidents({ ...filters, sort, page, per_page: 20 }).then(setData).catch(e => setError(e.message));
  }, [api, status, origin, q, dateFrom, dateTo, minConf, unique, sort, page]);
  useEffect(() => { load(); }, [load]);
  useEffect(() => { setPage(1); }, [status, origin, q, dateFrom, dateTo, minConf, unique, sort]);

  const exportAs = fmt => {
    const qs = Object.entries(filters).filter(([, v]) => v !== '' && v != null).map(([k, v]) => `${k}=${encodeURIComponent(v)}`).join('&');
    api.download(`/api/incidents/export.${fmt}${qs ? `?${qs}` : ''}`, `incidents.${fmt}`).catch(e => setError(e.message));
  };
  const pages = data ? Math.max(1, Math.ceil(data.total / data.per_page)) : 1;

  return (
    <Col gap={16}>
      <Card title={t('filters')} right={<Row gap={6}><Button small onPress={() => exportAs('csv')}>CSV</Button><Button small onPress={() => exportAs('json')}>JSON</Button></Row>}>
        <Segmented small value={status} onChange={setStatus} options={[['', t('all')], ...STATUSES.map(s => [s, t(`status_${s}`)])]} />
        <Grid min={170} gap={10}>
          <Field label={t('search')} value={q} onChangeText={setQ} placeholder={t('searchPh')} />
          <Field label={t('dateFrom')} value={dateFrom} onChangeText={setDateFrom} placeholder="2026-01-31" />
          <Field label={t('dateTo')} value={dateTo} onChangeText={setDateTo} placeholder="2026-12-31" />
          <Field label={t('minConfidence')} value={minConf} onChangeText={setMinConf} placeholder="0.5" keyboardType="numeric" />
        </Grid>
        <Row justify="space-between">
          <Segmented small value={origin} onChange={setOrigin} options={[['', t('allSources')], ['video', t('origin_video')], ['live', t('origin_live')]]} />
          <Segmented small value={sort} onChange={setSort} options={[['newest', t('sort_newest')], ['oldest', t('sort_oldest')], ['confidence', t('sort_confidence')], ['status', t('sort_status')]]} />
        </Row>
        <Toggle label={t('hideDuplicates')} value={unique} onChange={setUnique} />
      </Card>
      <ErrorText>{error}</ErrorText>
      {data == null ? <Muted>{t('loading')}</Muted> : !data.items.length ? <Empty title={t('noMatches')}>{t('noMatchesBody')}</Empty> : (
        <Card pad={false}>
          {data.items.map(r => (
            <Pressable key={r.id} onPress={() => onOpen(r.id)} accessibilityRole="button"
              style={({ hovered }) => [{ flexDirection: 'row', gap: 12, alignItems: 'center', padding: 12, borderBottomWidth: 1, borderBottomColor: c.line }, hovered && { backgroundColor: c.soft }]}>
              {r.media?.crop ? <Image source={{ uri: absolute(api.base, r.media.crop) }} style={{ width: 54, height: 54, borderRadius: 4, backgroundColor: c.dark }} /> :
                <View style={{ width: 54, height: 54, borderRadius: 4, backgroundColor: c.soft }} />}
              <View style={{ flex: 1, gap: 2 }}>
                <Row gap={8}>
                  <T size={13.5} weight="700">{localName({ name_ar: r.item_name_ar, name_en: r.item_name_en }, lang) || t('unknownItem')}</T>
                  <InterpretationChip value={r.interpretation} />
                  {r.duplicate_of ? <Chip tone="faint">{t('duplicate')}</Chip> : null}
                </Row>
                <Muted numberOfLines={1}>{`${r.id} · ${r.source_name || '—'}${r.zone ? ` · ${r.zone}` : ''} · ${fmtDate(r.detected_at, lang)}`}</Muted>
              </View>
              <View style={{ alignItems: 'flex-end', gap: 4 }}>
                <StatusChip status={r.status} />
                <T size={12} mono tone="muted">{num(r.confidence, 2)}</T>
              </View>
            </Pressable>
          ))}
          <Row justify="space-between" style={{ padding: 12 }}>
            <Muted>{`${data.total} ${t('results')} · ${t('page')} ${data.page}/${pages}`}</Muted>
            <Row gap={6}>
              <Button small disabled={page <= 1} onPress={() => setPage(p => p - 1)}>{t('previous')}</Button>
              <Button small disabled={page >= pages} onPress={() => setPage(p => p + 1)}>{t('next')}</Button>
            </Row>
          </Row>
        </Card>
      )}
    </Col>
  );
}

function IncidentDetail({ id, onBack, go }) {
  const c = useTheme();
  const { t, lang } = useI18n();
  const { api, base, can } = useAuth();
  const [inc, setInc] = useState(null);
  const [catalog, setCatalog] = useState([]);
  const [error, setError] = useState('');
  const [note, setNote] = useState('');
  const [item, setItem] = useState('');
  const [interp, setInterp] = useState('');
  const [busy, setBusy] = useState('');
  const [itemQuery, setItemQuery] = useState('');

  const load = useCallback(() => api.incident(id).then(setInc).catch(e => setError(e.message)), [api, id]);
  useEffect(() => { load(); api.catalog().then(r => setCatalog(r.items)).catch(() => {}); }, [load]);

  const decide = async status => {
    setBusy(status); setError('');
    try {
      await api.review(id, { status, note, corrected_item_id: item || null, corrected_interpretation: interp || null });
      setNote(''); setItem(''); setInterp('');
      await load();
    } catch (e) { setError(e.message); } finally { setBusy(''); }
  };
  const remove = async () => {
    if (Platform.OS === 'web' && !window.confirm(t('confirmDelete'))) return;
    try { await api.deleteIncident(id); onBack(); } catch (e) { setError(e.message); }
  };
  if (!inc) return <Col><Row><Button small onPress={onBack}>{`← ${t('back')}`}</Button></Row>{error ? <Notice tone="danger">{error}</Notice> : <Muted>{t('loading')}</Muted>}</Col>;

  const m = inc.media || {};
  const what = { name_ar: inc.item_name_ar, name_en: inc.item_name_en };
  const d = inc.details || {};
  const itemName = x => (lang === 'ar' ? x.ar : x.en);
  const matches = catalog.filter(x => !itemQuery || `${x.en} ${x.ar}`.toLowerCase().includes(itemQuery.toLowerCase())).slice(0, 12);
  return (
    <Col gap={16}>
      <Row justify="space-between">
        <Button small onPress={onBack}>{`← ${t('back')}`}</Button>
        <Row gap={6}>
          <Button small onPress={() => api.download(`/api/incidents/${id}/report.pdf`, `${id}.pdf`).catch(e => setError(e.message))}>{t('downloadPdf')}</Button>
          {inc.analysis_id ? <Button small onPress={() => go('analyze', { id: inc.analysis_id })}>{t('openAnalysis')}</Button> : null}
          {can('admin') ? <Button small danger onPress={remove}>{t('delete')}</Button> : null}
        </Row>
      </Row>
      <Card>
        <Row justify="space-between">
          <View style={{ gap: 4, flexShrink: 1 }}>
            <H2>{localName({ name_ar: inc.item_name_ar, name_en: inc.item_name_en }, lang) || t('unknownItem')}</H2>
            {d.item_source === 'yolo_world' ? <Muted>{vocabNote(d.item_source, t).slice(3)}</Muted> : null}
            <Muted>{`${inc.id} · ${inc.source_name || '—'}${inc.zone ? ` · ${inc.zone}` : ''} · ${fmtDate(inc.detected_at, lang)}`}</Muted>
          </View>
          <Row gap={6}><StatusChip status={inc.status} /><VerdictChip verdict={d.verdict} /><KindChip kind={d.kind} /><InterpretationChip value={inc.interpretation} /></Row>
        </Row>
        {inc.duplicate_of ? <Notice tone="info">{`${t('duplicateOf')} ${inc.duplicate_of}`}</Notice> : null}
        {d.video_level ? <Notice tone="warn">{t('videoLevelEvent')}</Notice> : null}
        {(d.locator?.owner || d.owner) ? <Muted>{`${t('droppedBy')}: ${t(`owner_${(d.locator?.owner || d.owner).kind}`)}`}</Muted> : null}
        {d.kind ? <Muted>{t('kindNote')}</Muted> : null}
      </Card>
      <Grid min={420}>
        <Col gap={16}>
          <Card title={t('evidence')} subtitle={inc.evidence?.privacy_masking ? `${t('privacyMasked')} (${inc.evidence.masked_regions ?? 0})` : t('privacyOff')}>
            <Evidence uri={absolute(base, m.snapshot)} box={inc.box} frameSize={inc.frame_size} what={inc.box ? what : null} caption={inc.video_time != null ? `${t('releaseAt')} ${inc.video_time.toFixed(1)} s` : ''} />
            <Row gap={10} align="flex-start">
              {m.crop ? <Image source={{ uri: absolute(base, m.crop) }} style={{ width: 120, height: 120, borderRadius: 4, backgroundColor: c.dark }} resizeMode="contain" accessibilityLabel={t('crop')} /> : null}
              {m.trajectory ? <Image source={{ uri: absolute(base, m.trajectory) }} style={{ width: 213, height: 120, borderRadius: 4, backgroundColor: c.dark }} resizeMode="contain" accessibilityLabel={t('trajectory')} /> : null}
            </Row>
            {m.clip && Platform.OS === 'web' ? React.createElement('video', { src: absolute(base, m.clip), controls: true, muted: true, style: { width: '100%', background: '#000', borderRadius: 4 } }) : null}
            {inc.evidence?.error ? <Notice tone="warn">{inc.evidence.error}</Notice> : null}
          </Card>
          {inc.video_url ? (
            <Card title={t('fullVideo')}>
              <VideoPlayer src={absolute(base, inc.video_url)} frameSize={inc.frame_size} tracks={d.trajectory ? [{ trajectory: d.trajectory, color: '#FF2D20' }] : []} />
            </Card>
          ) : null}
        </Col>
        <Col gap={16}>
          <Card title={t('aiAssessment')} subtitle={t('aiAssessmentSub')}>
            <KV k={t('eventProb')} v={num(inc.confidence, 3)} mono />
            <KV k={t('windowScore')} v={num(inc.action_score, 3)} mono />
            <KV k={t('eventSpan')} v={inc.start_time != null ? `${inc.start_time.toFixed(1)}–${inc.end_time.toFixed(1)} s` : '—'} mono />
            <KV k={t('releaseAt')} v={inc.video_time != null ? `${inc.video_time.toFixed(1)} s` : '—'} mono />
            <KV k={t('itemConfidence')} v={inc.item_confidence == null ? t('notIdentified') : pct(inc.item_confidence)} mono />
            <KV k={t('scanMode')} v={inc.mode ? t(`mode_${inc.mode}`) : '—'} />
            <KV k={t('engine')} v={inc.engine_version} mono />
            {d.locator ? <KV k={t('locatorScore')} v={num(d.locator.score, 3)} mono /> : null}
            <Muted>{t('locatorUnvalidated')}</Muted>
          </Card>
          <Card title={t('reviewDecision')} subtitle={t('reviewDecisionSub')}>
            {can('reviewer') ? (
              <>
                <Field label={t('reviewNoteLabel')} value={note} onChangeText={setNote} multiline placeholder={t('reviewNotePh')} />
                <T size={12.5} weight="600">{t('correctItem')}</T>
                <Field value={itemQuery} onChangeText={setItemQuery} placeholder={t('searchItems')} />
                <Row gap={6}>
                  {matches.map(x => (
                    <Pressable key={x.id} onPress={() => setItem(item === x.id ? '' : x.id)} style={{ paddingHorizontal: 8, paddingVertical: 4, borderRadius: 4, borderWidth: 1, borderColor: item === x.id ? c.brand : c.line, backgroundColor: item === x.id ? c.brandSoft : c.card }}>
                      <T size={12}>{itemName(x)}</T>
                    </Pressable>
                  ))}
                </Row>
                <T size={12.5} weight="600">{t('correctInterpretation')}</T>
                <Segmented small value={interp} onChange={setInterp} options={[['', t('keep')], ...INTERPRETATIONS.map(k => [k, t(`interp_${k}`)])]} />
                <ErrorText>{error}</ErrorText>
                <Row gap={8}>
                  <Button primary busy={busy === 'verified'} onPress={() => decide('verified')}>{t('markVerified')}</Button>
                  <Button busy={busy === 'false_positive'} onPress={() => decide('false_positive')}>{t('markFalsePositive')}</Button>
                  <Button busy={busy === 'uncertain'} onPress={() => decide('uncertain')}>{t('markUncertain')}</Button>
                  <Button busy={busy === 'resolved'} onPress={() => decide('resolved')}>{t('markResolved')}</Button>
                </Row>
                <Muted>{t('noAutoEnforcement')}</Muted>
              </>
            ) : <Muted>{t('viewerCannotReview')}</Muted>}
          </Card>
          <Card title={t('reviewHistory')}>
            {!inc.history?.length ? <Muted>{t('noReviewsYet')}</Muted> : inc.history.map(h => (
              <View key={h.id} style={{ paddingVertical: 6, borderBottomWidth: 1, borderBottomColor: c.line, gap: 2 }}>
                <Row gap={6}>
                  <T size={12.5} weight="700">{h.username || '—'}</T>
                  <Muted>{fmtDate(h.created_at, lang)}</Muted>
                </Row>
                <Row gap={6}>
                  {h.from_status ? <StatusChip status={h.from_status} /> : null}<T size={12}>→</T><StatusChip status={h.to_status} />
                  {h.corrected_item_id ? <Chip tone="info">{`${t('item')}: ${(catalog.find(x => x.id === h.corrected_item_id) && itemName(catalog.find(x => x.id === h.corrected_item_id))) || h.corrected_item_id}`}</Chip> : null}
                  {h.corrected_interpretation ? <Chip tone="info">{t(`interp_${h.corrected_interpretation}`)}</Chip> : null}
                </Row>
                {h.note ? <T size={12.5}>{h.note}</T> : null}
              </View>
            ))}
          </Card>
        </Col>
      </Grid>
    </Col>
  );
}
