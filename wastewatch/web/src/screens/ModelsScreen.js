// Model reports and comparison. Every number comes from /api/evaluation (saved validation scores,
// training logs, benchmark output). Components without an honest measurement show "Not evaluated".
import React, { useEffect, useState } from 'react';
import { Pressable, View } from 'react-native';
import { useAuth } from '../auth';
import { useI18n } from '../i18n';
import { Heat, LineChart } from '../components/Charts';
import { Bars, Card, Chip, Col, Grid, H2, KV, Muted, Notice, PageHead, Row, Segmented, T, num, pct, useTheme } from '../ui';

const COLS = [['accuracy', 'accuracy'], ['precision', 'precision'], ['recall', 'recall'], ['macro_f1', 'macroF1'], ['auc', 'auc'], ['fpr', 'falseAlarmRate']];

const SPLIT_METRICS = [['macro_f1', 'macroF1'], ['accuracy', 'accuracy'], ['auc', 'auc'], ['precision', 'precision'], ['recall', 'recall']];
const SPLITS = [['fit', 'splitFit'], ['validation', 'splitValidation'], ['test', 'splitTest']];

// Every model on the three kinds of data, one metric at a time; values come from saved reports only.
function SplitsCard({ data }) {
  const c = useTheme();
  const { t } = useI18n();
  const [metric, setMetric] = useState('macro_f1');
  if (!data) return null;
  const fmt = v => (v == null ? '—' : metric === 'auc' ? num(v, 3) : pct(v));
  return (
    <Card title={t('splitsTitle')} subtitle={t('splitsSub')} pad={false}
      right={<Segmented small value={metric} onChange={setMetric} options={SPLIT_METRICS.map(([k, l]) => [k, t(l)])} />}>
      <View style={{ overflow: 'scroll' }}>
        <View style={{ minWidth: 620 }}>
          <Row wrap={false} gap={0} style={{ paddingHorizontal: 16, paddingVertical: 8, backgroundColor: c.raised, borderTopWidth: 1, borderBottomWidth: 1, borderColor: c.line }}>
            <T size={12} weight="700" style={{ flex: 2.4 }}>{t('model')}</T>
            {SPLITS.map(([k, label]) => (
              <T key={k} size={12} weight="700" style={{ flex: 1, textAlign: 'right' }}>
                {`${t(label)}${data.columns[k]?.n ? ` (${data.columns[k].n})` : ''}`}
              </T>
            ))}
          </Row>
          {data.rows.map(r => (
            <View key={r.id} style={[{ flexDirection: 'row', paddingHorizontal: 16, paddingVertical: 10, borderBottomWidth: 1, borderColor: c.line, alignItems: 'center' }, r.final && { backgroundColor: c.brandSoft }]}>
              <View style={{ flex: 2.4 }}>
                <T size={13} weight={r.final ? '800' : '600'}>{r.final ? t('splitFinalDecision') : t(`model_${r.id}`)}</T>
                {r.note ? <Muted>{t('splitHybridNote')}</Muted> : null}
              </View>
              {SPLITS.map(([k]) => <T key={k} size={13} mono weight={r.final ? '800' : '400'} style={{ flex: 1, textAlign: 'right' }}>{fmt(r[k]?.[metric])}</T>)}
            </View>
          ))}
        </View>
      </View>
      <View style={{ padding: 16, gap: 6 }}>
        {SPLITS.map(([k, label]) => (
          <Muted key={k}>{`${t(label)}: ${data.columns[k]?.available ? t(`${label}About`) : t('splitMissing')}`}</Muted>
        ))}
        {data.test_timing ? <Muted>{t('splitTiming', { caught: data.test_timing.caught, err: data.test_timing.median_error_s })}</Muted> : null}
      </View>
    </Card>
  );
}

export default function ModelsScreen() {
  const c = useTheme();
  const { t } = useI18n();
  const { api } = useAuth();
  const [ev, setEv] = useState(null);
  const [sel, setSel] = useState('hybrid');
  const [curve, setCurve] = useState('roc');
  const [error, setError] = useState('');
  useEffect(() => { api.evaluation().then(setEv).catch(e => setError(e.message)); }, [api]);
  if (error) return <Notice tone="danger">{error}</Notice>;
  if (!ev) return <Muted>{t('loading')}</Muted>;

  const palette = { svm: '#8A938F', mlp: c.sand, movinet_clip: c.info, movinet_window: '#7C3AED', hybrid: c.brand };
  const models = ev.classification;
  const m = models.find(x => x.id === sel) || models[0];
  const best = k => Math.max(...models.map(x => x.metrics?.[k] ?? -1));
  const det = ev.detection[0];
  const bench = ev.benchmark;
  return (
    <View>
      <PageHead eyebrow={t('modelsEyebrow')} title={t('modelsTitle')} subtitle={t('modelsPageSub')} />
      <Col gap={16}>
        {ev.notes.map((n, i) => <Notice key={i} tone={i ? 'warn' : 'info'}>{n}</Notice>)}
        <SplitsCard data={ev.splits} />
        <Card title={t('comparisonTitle')} subtitle={models[0]?.data} pad={false}>
          <View style={{ overflow: 'scroll' }}>
            <View style={{ minWidth: 720 }}>
              <Row wrap={false} gap={0} style={{ paddingHorizontal: 16, paddingVertical: 8, backgroundColor: c.raised, borderTopWidth: 1, borderBottomWidth: 1, borderColor: c.line }}>
                <T size={12} weight="700" style={{ flex: 2.4 }}>{t('model')}</T>
                {COLS.map(([k, label]) => <T key={k} size={12} weight="700" style={{ flex: 1, textAlign: 'right' }}>{t(label)}</T>)}
              </Row>
              {models.map(x => (
                <Pressable key={x.id} onPress={() => setSel(x.id)} accessibilityRole="button"
                  style={({ hovered }) => [{ flexDirection: 'row', paddingHorizontal: 16, paddingVertical: 10, borderBottomWidth: 1, borderColor: c.line, alignItems: 'center' },
                    sel === x.id && { backgroundColor: c.brandSoft }, hovered && sel !== x.id && { backgroundColor: c.soft }]}>
                  <View style={{ flex: 2.4, flexDirection: 'row', alignItems: 'center', gap: 8 }}>
                    <View style={{ width: 10, height: 10, borderRadius: 2, backgroundColor: palette[x.id] }} />
                    <View><T size={13} weight="600">{t(`model_${x.id}`)}</T><Muted>{x.family}</Muted></View>
                  </View>
                  {COLS.map(([k]) => {
                    const v = x.metrics?.[k];
                    const isBest = k !== 'fpr' && v != null && v === best(k);
                    return <T key={k} size={13} mono weight={isBest ? '800' : '400'} tone={isBest ? 'brand' : undefined} style={{ flex: 1, textAlign: 'right' }}>{v == null ? '—' : k === 'auc' ? num(v, 3) : pct(v)}</T>;
                  })}
                </Pressable>
              ))}
            </View>
          </View>
          <View style={{ padding: 16 }}><Muted>{t('comparisonNote')}</Muted></View>
        </Card>

        <H2>{t(`model_${m.id}`)}</H2>
        <Grid min={380}>
          <Card title={t('aboutModel')}>
            <KV k={t('task')} v={m.task} />
            <KV k={t('architecture')} v={m.architecture} />
            <KV k={t('evaluationData')} v={m.data} />
            {m.selected ? <KV k={t('selectedParams')} v={Object.entries(m.selected).filter(([, v]) => typeof v !== 'object').map(([k, v]) => `${k}=${typeof v === 'number' ? +v.toFixed(4) : v}`).join(', ')} mono /> : null}
            <View style={{ gap: 4 }}><T size={12.5} weight="700" tone="ok">{t('strengths')}</T><T size={13}>{m.strengths}</T></View>
            <View style={{ gap: 4 }}><T size={12.5} weight="700" tone="warn">{t('limitations')}</T><T size={13}>{m.limitations}</T></View>
            <Muted>{t('englishTechnical')}</Muted>
          </Card>
          <Card title={t('confusionMatrix')} subtitle={`${t('threshold')} ${m.metrics.threshold}`}>
            <Heat values={[[m.confusion.tp, m.confusion.fn], [m.confusion.fp, m.confusion.tn]]} cell={78} format={v => String(v)}
              rowLabels={[t('actualDumping'), t('actualNormal')]} colLabels={[t('predDumpingShort'), t('predNormalShort')]} />
            <Row gap={8}>
              <Chip tone="danger">{`${t('falseAlarmRate')} ${pct(m.metrics.fpr)}`}</Chip>
              <Chip tone="warn">{`${t('missRate')} ${pct(m.metrics.fnr)}`}</Chip>
            </Row>
            {m.comparison ? (
              <View style={{ gap: 4 }}>
                <T size={12.5} weight="700">{t('fusionComparison')}</T>
                {Object.entries(m.comparison).map(([k, v]) => <KV key={k} k={t(`cmp_${k}`)} v={`F1 ${num(v.macro_f1, 3)} · AUC ${num(v.auc, 3)}`} mono />)}
              </View>
            ) : null}
          </Card>
        </Grid>
        <Grid min={380}>
          <Card title={curve === 'roc' ? t('rocCurve') : t('prCurve')} right={<Segmented small value={curve} onChange={setCurve} options={[['roc', t('rocShort')], ['pr', t('prShort')]]} />}>
            <LineChart diagonal={curve === 'roc'} ariaLabel={t('rocCurve')}
              xLabel={curve === 'roc' ? t('fprAxis') : t('recall')} yLabel={curve === 'roc' ? t('tprAxis') : t('precision')}
              series={models.map(x => ({ points: x.curves?.[curve] || [], color: palette[x.id], label: t(`model_${x.id}`), dashed: x.id !== sel }))} />
            <Muted>{t('curvesNote')}</Muted>
          </Card>
          <Card title={t('trainingHistory')}>
            {m.history?.length ? (
              <LineChart xDomain={[1, m.history.length]} yDomain={[0, 1]} xLabel={t('epoch')}
                series={[{ points: m.history.map(h => [h.epoch, h.val_macro_f1]), color: c.brand, label: t('valF1') },
                  { points: m.history.map(h => [h.epoch, h.val_auc]), color: c.info, label: t('valAuc') }]} />
            ) : <Muted>{t('noHistory')}</Muted>}
          </Card>
        </Grid>

        <H2>{t('wasteDetector')}</H2>
        <Grid min={380}>
          <Card title={det.title} subtitle={det.data}>
            <Row gap={8}>
              <Chip tone="brand">{`mAP50 ${num(det.metrics.map50, 3)}`}</Chip>
              <Chip tone="brand">{`mAP50-95 ${num(det.metrics.map50_95, 3)}`}</Chip>
              <Chip>{`${t('precision')} ${pct(det.metrics.precision)}`}</Chip>
              <Chip>{`${t('recall')} ${pct(det.metrics.recall)}`}</Chip>
            </Row>
            <T size={12.5} weight="700">{t('perClassMap')}</T>
            <Bars rows={Object.entries(det.per_class).sort((a, b) => b[1] - a[1]).map(([k, v]) => ({ label: k, value: v }))} max={1} format={v => num(v, 2)} />
            <T size={13}>{det.limitations}</T>
          </Card>
          <Card title={t('trainingHistory')}>
            <LineChart xDomain={[1, det.history.length]} yDomain={[0, Math.max(...det.history.map(h => h.map50)) * 1.15]} xLabel={t('epoch')}
              series={[{ points: det.history.map(h => [h.epoch, h.map50]), color: c.brand, label: 'mAP50' }, { points: det.history.map(h => [h.epoch, h.map50_95]), color: c.info, label: 'mAP50-95' }]} />
          </Card>
        </Grid>

        <H2>{t('scanModesTitle')}</H2>
        {bench?.status === 'not_evaluated' ? <Notice tone="warn" title={t('notEvaluated')}>{bench.reason}</Notice> : (
          <Card subtitle={bench.protocol} pad={false}>
            <View style={{ overflow: 'scroll' }}>
              <View style={{ minWidth: 720, padding: 16, gap: 6 }}>
                <Row wrap={false} gap={0}>
                  {['mode', 'auc', 'macroF1', 'whenMedian', 'within2s', 'windowsPerVideo', 'framesInWindows', 'secPerVideo', 'realtimeFactor'].map(k => <T key={k} size={11.5} weight="700" style={{ flex: 1 }}>{t(k)}</T>)}
                </Row>
                {Object.entries(bench.modes).map(([k, v]) => (
                  <Row key={k} wrap={false} gap={0} style={{ paddingVertical: 6, borderTopWidth: 1, borderColor: c.line }}>
                    <T size={13} weight="600" style={{ flex: 1 }}>{t(`mode_${k}`)}</T>
                    {[num(v.classification.auc, 3), num(v.classification.macro_f1, 3), `${v.when.median_error_s} s`, pct(v.when.within_2s), v.coverage.windows_per_video,
                      pct(v.coverage.frames_in_windows), `${v.cost.seconds_per_video} s`, `×${v.cost.realtime_factor}`].map((x, i) => <T key={i} size={13} mono style={{ flex: 1 }}>{x}</T>)}
                  </Row>
                ))}
                <Muted>{t('benchmarkNote')}</Muted>
              </View>
            </View>
          </Card>
        )}

        <H2>{t('historicalTitle')}</H2>
        {ev.historical.map(h => (
          <Card key={h.id} title={h.title} subtitle={h.data}>
            <Row gap={8}>
              <Chip>{`F1 ${num(h.metrics.macro_f1, 3)}`}</Chip><Chip>{`AUC ${num(h.metrics.auc, 3)}`}</Chip>
              <Chip>{`${t('precision')} ${pct(h.metrics.precision)}`}</Chip><Chip>{`${t('recall')} ${pct(h.metrics.recall)}`}</Chip>
              {h.metrics.timing_median_error_s != null ? <Chip>{`${t('timeErr')} ${h.metrics.timing_median_error_s} s`}</Chip> : null}
            </Row>
            <Muted>{h.limitations}</Muted>
          </Card>
        ))}

        <H2>{t('notEvaluatedTitle')}</H2>
        <Grid min={300}>
          {ev.not_evaluated.map(n => (
            <Card key={n.id} title={n.title} right={<Chip tone="warn">{t('notEvaluated')}</Chip>}><T size={13}>{n.reason}</T></Card>
          ))}
        </Grid>
      </Col>
    </View>
  );
}
