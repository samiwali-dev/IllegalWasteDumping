// AI Lab: look inside the models for one validation video. Frames the classical models sample, the
// optical flow they measure, the motion grid that becomes the SVM features, each model's real score,
// and a 2-D illustration of where this video sits among the 80 validation videos.
import React, { useEffect, useState } from 'react';
import { Image, View } from 'react-native';
import { useAuth } from '../auth';
import { useI18n } from '../i18n';
import { Heat, Legend, Scatter } from '../components/Charts';
import { Bars, Button, Card, Chip, Col, ErrorText, Grid, Loading, Muted, Notice, PageHead, Row, Segmented, T, num, useTheme } from '../ui';

const PIPE = [['labStep1', 'labStep1Body'], ['labStep2', 'labStep2Body'], ['labStep3', 'labStep3Body'], ['labStep4', 'labStep4Body'], ['labStep5', 'labStep5Body']];

export default function LabScreen() {
  const c = useTheme();
  const { t } = useI18n();
  const { api } = useAuth();
  const [samples, setSamples] = useState([]);
  const [filter, setFilter] = useState('1');
  const [vid, setVid] = useState(null);
  const [data, setData] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  useEffect(() => { api.samples().then(r => setSamples(r.samples)).catch(e => setError(e.message)); }, [api]);

  const open = async id => {
    setVid(id); setBusy(true); setError(''); setData(null);
    try { setData(await api.labFeatures(id)); } catch (e) { setError(e.message); } finally { setBusy(false); }
  };
  const colors = [c.info, c.danger];
  return (
    <View>
      <PageHead eyebrow={t('labEyebrow')} title={t('labTitle')} subtitle={t('labSub')} />
      <Col gap={16}>
        <Card title={t('labPipeline')}>
          <Grid min={180} gap={10}>
            {PIPE.map(([k, b], i) => (
              <View key={k} style={{ padding: 12, borderRadius: 6, backgroundColor: c.raised, borderWidth: 1, borderColor: c.line, gap: 4, minHeight: 110 }}>
                <T size={11} weight="800" tone="brand">{`0${i + 1}`}</T>
                <T weight="700" size={13}>{t(k)}</T>
                <Muted>{t(b)}</Muted>
              </View>
            ))}
          </Grid>
        </Card>
        <Card title={t('labPick')} right={<Segmented small value={filter} onChange={setFilter} options={[['1', t('dumping')], ['0', t('noDumping')]]} />}>
          <Row gap={6}>
            {samples.filter(s => String(s.label) === filter).map(s => (
              <Button key={s.video_id} small primary={vid === s.video_id} onPress={() => open(s.video_id)}>{s.video_id.replace('.mp4', '')}</Button>
            ))}
          </Row>
          {busy ? <Loading label={t('labComputing')} /> : null}
          <ErrorText>{error}</ErrorText>
        </Card>
        {data ? (
          <>
            <Card title={t('labFrames')} subtitle={t('labFramesSub')}>
              <Image source={{ uri: data.frames_strip }} style={{ width: '100%', aspectRatio: 6, borderRadius: 4, backgroundColor: c.dark }} resizeMode="contain" accessibilityLabel={t('labFrames')} />
              <Row gap={8}>
                <Chip tone={data.label ? 'danger' : 'muted'}>{data.label ? t('dumping') : t('noDumping')}</Chip>
                {data.event_time != null ? <Chip>{`${t('annotatedTime')} ${data.event_time} s`}</Chip> : null}
              </Row>
            </Card>
            <Grid min={380}>
              <Card title={t('labFlow')} subtitle={t('labFlowSub')}>
                <Image source={{ uri: data.flow_picture }} style={{ width: '100%', aspectRatio: 2, borderRadius: 4, backgroundColor: c.dark }} resizeMode="contain" accessibilityLabel={t('labFlow')} />
                <Muted>{`${t('framePair')} ${data.flow_pair.join(' → ')}`}</Muted>
              </Card>
              <Card title={t('labGrid')} subtitle={data.motion_unit}>
                <Row gap={14} align="flex-start">
                  {data.motion_grid.map((g, i) => (
                    <View key={i} style={{ gap: 4 }}>
                      <T size={11.5} tone="muted">{`${t('timeBin')} ${i + 1}`}</T>
                      <Heat values={g} max={Math.max(...data.motion_grid.flat(2))} cell={30} format={v => (v * 10).toFixed(0)} />
                    </View>
                  ))}
                </Row>
                <Muted>{t('labGridNote')}</Muted>
              </Card>
            </Grid>
            <Grid min={380}>
              <Card title={t('labScores')} subtitle={t('labScoresSub')}>
                <Bars rows={Object.entries(data.scores).map(([k, v]) => ({ label: t(`model_${k}`), value: v, color: v >= 0.5 ? c.danger : c.lineStrong }))} max={1} format={v => num(v, 3)} labelWidth={150} />
                <Muted>{`${t('featureDims')}: SVM ${data.feature_dims.svm} · MLP ${data.feature_dims.mlp}`}</Muted>
              </Card>
              <Card title={t('labProjection')} subtitle={data.projection.note}>
                <Scatter points={data.projection.proj_points} field={data.projection.grid} highlight={data.projection.this} colors={colors} ariaLabel={t('labProjection')} />
                <Legend items={[[t('noDumping'), colors[0]], [t('dumping'), colors[1]], [t('thisVideo'), c.text]]} />
                <Muted>{`${t('explainedVariance')}: ${data.projection.explained_variance.map(v => `${(v * 100).toFixed(0)}%`).join(' + ')}`}</Muted>
              </Card>
            </Grid>
            <Notice tone="info">{t('labHonesty')}</Notice>
          </>
        ) : null}
      </Col>
    </View>
  );
}
