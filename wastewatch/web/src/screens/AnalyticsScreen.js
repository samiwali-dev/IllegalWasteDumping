// Environmental analytics over stored incidents only (no demo data). Empty periods say so.
import React, { useEffect, useState } from 'react';
import { View } from 'react-native';
import { useAuth } from '../auth';
import { useI18n } from '../i18n';
import { Columns, Legend } from '../components/Charts';
import { STATUS_TONE } from '../components/Status';
import { Bars, Card, Col, Empty, Grid, Muted, Notice, PageHead, Row, Segmented, Stat, T, pct, useTheme } from '../ui';

export default function AnalyticsScreen() {
  const c = useTheme();
  const { t, lang } = useI18n();
  const { api } = useAuth();
  const [days, setDays] = useState('30');
  const [data, setData] = useState(null);
  const [catalog, setCatalog] = useState(null);
  const [error, setError] = useState('');

  useEffect(() => { setData(null); api.analytics(Number(days)).then(setData).catch(e => setError(e.message)); }, [api, days]);
  useEffect(() => { api.catalog().then(setCatalog).catch(() => {}); }, [api]);

  const tot = data?.totals;
  const bin = id => catalog?.bins?.[id];
  const binName = id => (bin(id) ? (lang === 'ar' ? bin(id).ar : bin(id).en) : id);
  return (
    <View>
      <PageHead eyebrow={t('analyticsEyebrow')} title={t('analyticsTitle')} subtitle={t('analyticsSub')}
        right={<Segmented value={days} onChange={setDays} options={[['1', t('last24h')], ['7', t('last7d')], ['30', t('last30d')], ['365', t('last365d')]]} />} />
      {error ? <Notice tone="danger">{error}</Notice> : null}
      {!data ? <Muted>{t('loading')}</Muted> : (
        <Col gap={16}>
          <Notice tone="info">{t('analyticsDataNote')}</Notice>
          <Row gap={10}>
            <Stat value={tot.detected} label={t('detected')} />
            <Stat value={tot.pending} label={t('status_pending')} tone="info" />
            <Stat value={tot.uncertain} label={t('status_uncertain')} tone="warn" />
            <Stat value={tot.verified} label={t('status_verified')} tone="danger" />
            <Stat value={tot.false_positive} label={t('status_false_positive')} />
            <Stat value={tot.resolved} label={t('status_resolved')} tone="ok" />
            <Stat value={tot.duplicates} label={t('duplicatesLinked')} />
            <Stat value={tot.review_precision == null ? '—' : pct(tot.review_precision)} label={t('reviewPrecision')} hint={t('reviewPrecisionHint')} />
          </Row>
          {!tot.detected ? <Empty title={t('noDataPeriod')}>{t('noDataPeriodBody')}</Empty> : (
            <>
              <Grid min={380}>
                <Card title={t('byDay')}>
                  <Columns data={data.by_day.map(d => ({ label: d.date.slice(5), value: d.count }))} labelEvery={Math.ceil(data.by_day.length / 8)} />
                </Card>
                <Card title={t('byHour')} subtitle={data.peak_hour != null ? `${t('peakHour')}: ${String(data.peak_hour).padStart(2, '0')}:00 UTC` : t('utcNote')}>
                  <Columns data={data.by_hour.map(h => ({ label: String(h.hour), value: h.count }))} labelEvery={3} />
                </Card>
              </Grid>
              <Grid min={320}>
                <Card title={t('topItems')}>
                  <Bars rows={data.items.slice(0, 10).map(i => ({ label: lang === 'ar' ? i.name_ar : i.name_en, value: i.count }))} />
                </Card>
                <Card title={t('byBin')}>
                  <Bars rows={data.bins.map(b => ({ label: binName(b.bin), value: b.count, color: bin(b.bin)?.color }))} />
                </Card>
                <Card title={t('byInterpretation')}>
                  <Bars rows={Object.entries(data.interpretations).map(([k, v]) => ({ label: t(`interp_${k}`), value: v }))} />
                </Card>
              </Grid>
              <Card title={t('zonesTitle')} subtitle={`${t('priorityRule')}: ${data.priority_rule}`}>
                {!data.zones.length ? <Muted>{t('noZones')}</Muted> : (
                  <Bars rows={data.zones.map(z => ({ label: z.zone || z.source || '—', value: z.priority, color: c.sand }))} format={v => v.toFixed(1)} labelWidth={180} />
                )}
                <Muted>{t('noMapNote')}</Muted>
              </Card>
            </>
          )}
        </Col>
      )}
    </View>
  );
}
