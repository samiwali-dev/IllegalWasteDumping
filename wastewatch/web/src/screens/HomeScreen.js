// Overview: what the platform does, the live state of the server, and recent incidents.
import React, { useEffect, useState } from 'react';
import { Pressable, View } from 'react-native';
import { useAuth } from '../auth';
import { useI18n, localName } from '../i18n';
import { StatusChip, fmtDate } from '../components/Status';
import { Button, Card, Chip, Col, Empty, Grid, H2, Muted, Notice, PageHead, Row, T, useTheme, Wave } from '../ui';

const STEPS = [['stepIngest', 'stepIngestBody', '⇪'], ['stepWhen', 'stepWhenBody', '◷'], ['stepWhere', 'stepWhereBody', '⌖'], ['stepWhat', 'stepWhatBody', '◇'], ['stepReview', 'stepReviewBody', '✓']];

export default function HomeScreen({ go }) {
  const c = useTheme();
  const { t, lang } = useI18n();
  const { api, health, user, can } = useAuth();
  const [recent, setRecent] = useState(null);
  const [error, setError] = useState('');

  useEffect(() => {
    api.incidents({ per_page: 5, unique: true }).then(r => setRecent(r.items)).catch(e => setError(e.message));
  }, [api]);

  return (
    <View>
      <PageHead eyebrow={t('homeEyebrow')} title={t('homeTitle')} subtitle={t('homeSub')}
        right={<Row>
          {can('reviewer') ? <Button primary onPress={() => go('analyze')}>{t('navAnalyze')}</Button> : null}
          <Button onPress={() => go('incidents')}>{t('navIncidents')}</Button>
        </Row>} />
      <Col gap={20}>
        {error ? <Notice tone="danger">{error}</Notice> : null}
        <View style={{ alignItems: 'center', gap: 8, marginTop: 18 }}>
          <H2 style={{ textAlign: 'center' }}>{t('howItWorks')}</H2>
          <Muted style={{ textAlign: 'center' }}>{t('howItWorksSub')}</Muted>
        </View>
        <Grid min={190}>
          {STEPS.map(([k, b, icon], i) => (
            <Card key={k} icon={icon} title={`${i + 1}. ${t(k)}`} style={{ height: '100%' }}>
              <Muted style={{ fontSize: 13.5, lineHeight: 21 }}>{t(b)}</Muted>
            </Card>
          ))}
        </Grid>
        <Wave />
        <Grid min={340}>
          <Col gap={16}>
            <Card title={t('systemState')}>
              <Row gap={8}>
                <Chip tone={health ? 'ok' : 'danger'}>{health ? t('connected') : t('notConnected')}</Chip>
                {health ? <Chip tone="muted">{health.device === 'cuda' ? 'GPU · CUDA' : 'CPU'}</Chip> : null}
                {health ? <Chip tone="muted">{`${t('engine')} ${health.engine_version}`}</Chip> : null}
              </Row>
              {health ? (
                <Row gap={6}>
                  {Object.entries(health.models).map(([k, ok]) => <Chip key={k} tone={ok ? 'brand' : 'danger'}>{`${t(`model_${k}`)} ${ok ? '✓' : '✗'}`}</Chip>)}
                  <Chip tone={health.waste_detector ? 'brand' : 'danger'}>{`${t('wasteDetector')} ${health.waste_detector ? '✓' : '✗'}`}</Chip>
                  <Chip tone={health.locator_trained ? 'brand' : 'warn'}>{health.locator_trained ? t('locatorTrained') : t('locatorDefault')}</Chip>
                </Row>
              ) : null}
              <Muted>{`${t('signedInAs')} ${user.guest ? t('guestName') : user.display_name || user.username} · ${t(`role_${user.role}`)}`}</Muted>
            </Card>
          </Col>
          <Col gap={16}>
            <Card title={t('recentIncidents')} right={<Button small ghost onPress={() => go('incidents')}>{t('viewAll')}</Button>}>
              {recent == null ? <Muted>{t('loading')}</Muted> : !recent.length ? <Empty title={t('noIncidentsYet')}>{t('noIncidentsYetBody')}</Empty> :
                recent.map(r => (
                  <Pressable key={r.id} onPress={() => go('incidents', { id: r.id })} style={({ hovered }) => [{ paddingVertical: 8, borderBottomWidth: 1, borderBottomColor: c.line }, hovered && { backgroundColor: c.soft }]}>
                    <Row justify="space-between" wrap={false}>
                      <View style={{ flexShrink: 1 }}>
                        <T size={13} weight="600" numberOfLines={1}>{`${localName({ name_ar: r.item_name_ar, name_en: r.item_name_en }, lang) || t('unknownItem')} · ${r.source_name || '—'}`}</T>
                        <Muted>{`${r.id} · ${fmtDate(r.detected_at, lang)}`}</Muted>
                      </View>
                      <StatusChip status={r.status} />
                    </Row>
                  </Pressable>
                ))}
            </Card>
          </Col>
        </Grid>
        <Notice tone="warn" title={t('responsibleUse')}>{t('responsibleUseBody')}</Notice>
      </Col>
    </View>
  );
}
