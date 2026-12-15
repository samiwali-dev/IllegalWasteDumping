// Datasets and training center: what data exists (and what is missing), and real training jobs
// launched as server processes with their live log. No simulated progress.
import React, { useEffect, useRef, useState } from 'react';
import { Platform, View } from 'react-native';
import { useAuth } from '../auth';
import { useI18n } from '../i18n';
import { Bars, Button, Card, Chip, Col, ErrorText, Grid, KV, Muted, Notice, PageHead, Progress, Row, Stat, T, useTheme, MONO } from '../ui';

export default function DatasetsScreen() {
  const c = useTheme();
  const { t } = useI18n();
  const { api, can, base } = useAuth();
  const [ds, setDs] = useState(null);
  const [tr, setTr] = useState(null);
  const [error, setError] = useState('');
  const [busy, setBusy] = useState('');
  const timer = useRef(null);

  const loadTraining = () => api.training().then(r => {
    setTr(r);
    clearTimeout(timer.current);
    if (r.current?.state === 'running') timer.current = setTimeout(loadTraining, 2000);
  }).catch(e => setError(e.message));
  useEffect(() => { api.datasets().then(setDs).catch(e => setError(e.message)); loadTraining(); return () => clearTimeout(timer.current); }, [api]);

  const start = async job => {
    if (Platform.OS === 'web' && !window.confirm(t('confirmTraining'))) return;
    setBusy(job); setError('');
    try { await api.startTraining(job); await loadTraining(); } catch (e) { setError(e.message); } finally { setBusy(''); }
  };
  const mv = ds?.mivia, lab = ds?.labels_v4, taco = ds?.taco;
  const cur = tr?.current;
  return (
    <View>
      <PageHead eyebrow={t('datasetsEyebrow')} title={t('datasetsTitle')} subtitle={t('datasetsSub')} />
      <Col gap={16}>
        <ErrorText>{error}</ErrorText>
        {mv ? (
          <Card title={mv.name} subtitle={mv.task}>
            <Grid min={220} gap={12}>
              {'fit validation'.split(' ').map(k => (
                <View key={k} style={{ padding: 12, borderRadius: 6, backgroundColor: c.raised, borderWidth: 1, borderColor: c.line, gap: 4 }}>
                  <T weight="700">{t(`split_${k}`)}</T>
                  <KV k={t('videos')} v={mv.splits[k].videos} mono />
                  <KV k={t('dumping')} v={mv.splits[k].dumping} mono />
                  <KV k={t('noDumping')} v={mv.splits[k].normal} mono />
                  <KV k={t('durationRange')} v={`${mv.splits[k].duration_s.min}–${mv.splits[k].duration_s.max} s`} mono />
                  <KV k={t('totalMinutes')} v={mv.splits[k].duration_s.total_min} mono />
                </View>
              ))}
              <View style={{ padding: 12, borderRadius: 6, backgroundColor: c.warnSoft, borderWidth: 1, borderColor: c.line, gap: 4 }}>
                <T weight="700">{t('split_test')}</T>
                <KV k={t('videos')} v={mv.splits.test.videos} mono />
                <Muted>{t('testLocked')}</Muted>
              </View>
            </Grid>
            <KV k={t('splitRule')} v={mv.split_rule} />
            <KV k={t('annotations')} v={mv.annotations} />
          </Card>
        ) : null}
        <Grid min={380}>
          {lab ? (
            <Card title={t('labelsTitle')} subtitle={t('labelsSub')} right={can('reviewer') && Platform.OS === 'web' ? <Button small onPress={() => window.open(`${base}/label/`, '_blank')}>{t('openLabeller')}</Button> : null}>
              <Row gap={8}><Stat value={lab.labelled} label={t('labelled')} /><Stat value={lab.target} label={t('labelTarget')} /><Stat value={lab.visible} label={t('objectVisible')} /></Row>
              <Progress value={lab.target ? lab.labelled / lab.target : 0} />
              <Muted>{t('labelsWhy')}</Muted>
            </Card>
          ) : null}
          {taco ? (
            <Card title={taco.name} subtitle={`${taco.images} ${t('images')} · ${taco.train} ${t('split_fit')} / ${taco.val} ${t('split_validation')}`}>
              <Bars rows={Object.entries(taco.boxes.train).slice(0, 12).map(([k, v]) => ({ label: k, value: v }))} format={v => String(v)} />
              <Muted>{t('tacoNote')}</Muted>
            </Card>
          ) : null}
        </Grid>
        {ds?.gaps ? (
          <Card title={t('dataGaps')} subtitle={t('dataGapsSub')}>
            {ds.gaps.map((g, i) => <Row key={i} align="flex-start" wrap={false} gap={8}><T tone="warn">•</T><T size={13} style={{ flex: 1 }}>{g}</T></Row>)}
            <Muted>{t('englishTechnical')}</Muted>
          </Card>
        ) : null}

        <Card title={t('trainingCenter')} subtitle={t('trainingCenterSub')}>
          <Notice tone="info">{t('noAutoRetrain')}</Notice>
          {tr?.jobs.map(j => (
            <Row key={j.id} justify="space-between" style={{ paddingVertical: 8, borderBottomWidth: 1, borderBottomColor: c.line }}>
              <View style={{ flexShrink: 1 }}>
                <T size={13} weight="600">{j.title}</T>
                <Muted>{`${t('estimated')} ${j.minutes} min · ${j.gpu ? 'GPU' : 'CPU'}`}</Muted>
              </View>
              {can('admin') ? <Button small busy={busy === j.id} disabled={cur?.state === 'running'} onPress={() => start(j.id)}>{t('run')}</Button> : null}
            </Row>
          ))}
          {!can('admin') ? <Muted>{t('adminOnlyTraining')}</Muted> : null}
        </Card>
        {cur && cur.state !== 'idle' ? (
          <Card title={cur.title} right={<Row gap={6}><Chip tone={cur.state === 'running' ? 'info' : cur.state === 'succeeded' ? 'ok' : 'danger'}>{t(`train_${cur.state}`)}</Chip>
            {cur.state === 'running' && can('admin') ? <Button small danger onPress={() => start('stop')}>{t('stop')}</Button> : null}</Row>}>
            <Muted>{`${t('started')} ${cur.started}${cur.exit_code != null ? ` · ${t('exitCode')} ${cur.exit_code}` : ''}`}</Muted>
            <View style={{ backgroundColor: c.dark, borderRadius: 4, padding: 12, maxHeight: 320, overflow: 'scroll' }}>
              <T size={11.5} tone="#D5E2DC" mono style={{ fontFamily: MONO }} selectable>{(cur.log_tail || []).join('\n') || '…'}</T>
            </View>
          </Card>
        ) : null}
      </Col>
    </View>
  );
}
