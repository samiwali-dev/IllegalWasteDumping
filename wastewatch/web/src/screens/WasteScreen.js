// Waste photo sorting: each detected item gets a name, a bin and a confidence; the catalogue marks
// which items were learned from labelled data and which come from an open-vocabulary prompt.
import React, { useEffect, useState } from 'react';
import { ActivityIndicator, Image, Pressable, View } from 'react-native';
import * as DocumentPicker from 'expo-document-picker';
import { useAuth } from '../auth';
import { fileToDataUri } from '../api';
import { localName, useI18n } from '../i18n';
import { Button, Card, Chip, Col, ErrorText, Grid, Muted, PageHead, Row, Stat, T, pct, useTheme } from '../ui';
import { vocabNote } from '../components/Status';

const BIN_ORDER = ['recyclable', 'organic', 'general', 'hazardous'];

export default function WasteScreen() {
  const c = useTheme();
  const { t, lang } = useI18n();
  const { api } = useAuth();
  const [catalog, setCatalog] = useState(null);
  const [photo, setPhoto] = useState(null);
  const [result, setResult] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');

  useEffect(() => { api.catalog().then(setCatalog).catch(() => setCatalog(null)); }, [api]);

  const choose = async () => {
    setError('');
    const res = await DocumentPicker.getDocumentAsync({ type: ['image/*'], copyToCacheDirectory: true });
    if (res.canceled || !res.assets?.length) return;
    try {
      const uri = await fileToDataUri(res.assets[0]);
      setPhoto({ name: res.assets[0].name, uri }); setResult(null); setBusy(true);
      setResult(await api.classifyWaste(uri));
    } catch (e) { setError(`${t('errorPrefix')}: ${e.message}`); } finally { setBusy(false); }
  };

  const bins = catalog?.bins || {};
  return (
    <View>
      <PageHead eyebrow={t('wasteEyebrow')} title={t('wasteTitle')} subtitle={t('wasteSub')} right={<Button primary onPress={choose} disabled={busy}>{t('choosePhoto')}</Button>} />
      <Col gap={16}>
        <Grid min={380}>
          <Card title={photo?.name || t('noPhoto')}>
            {photo ? (
              <View style={{ aspectRatio: 4 / 3, backgroundColor: c.dark, borderRadius: 4, overflow: 'hidden' }}>
                <Image source={{ uri: result?.annotated_data_uri || photo.uri }} style={{ width: '100%', height: '100%' }} resizeMode="contain" accessibilityLabel={t('itemsFound')} />
                {busy ? <View style={{ position: 'absolute', top: 0, left: 0, right: 0, bottom: 0, alignItems: 'center', justifyContent: 'center', backgroundColor: 'rgba(8,14,12,.55)', gap: 8 }}><ActivityIndicator color="#fff" /><T tone="#fff">{t('identifying')}</T></View> : null}
              </View>
            ) : (
              <Pressable onPress={choose} accessibilityRole="button" style={{ minHeight: 260, borderRadius: 6, borderWidth: 2, borderStyle: 'dashed', borderColor: c.lineStrong, alignItems: 'center', justifyContent: 'center' }}>
                <Muted>{t('choosePhoto')}</Muted>
              </Pressable>
            )}
            <ErrorText>{error}</ErrorText>
            {result ? <Muted>{`${t('detectorBackend')}: ${result.backend} · ${result.seconds} s`}</Muted> : null}
          </Card>
          <Card title={t('itemsFound')} right={result ? <Chip>{result.detections.length}</Chip> : null}>
            {result && !result.detections.length ? <Muted>{t('noItems')}</Muted> : null}
            {result?.detections.map((d, i) => (
              <Row key={i} justify="space-between" wrap={false} style={{ borderBottomWidth: 1, borderBottomColor: c.line, paddingBottom: 8 }}>
                <View style={{ flexShrink: 1 }}>
                  <T size={13.5} weight="600">{localName(d, lang)}</T>
                  <Muted>{`${localName(d, lang === 'ar' ? 'en' : 'ar')} · ${pct(d.confidence)}${vocabNote(d.source, t)}`}</Muted>
                </View>
                <Chip color={d.bin_color}>{localName(d, lang, 'bin')}</Chip>
              </Row>
            ))}
            {result ? <Row gap={8}>{BIN_ORDER.map(k => <Stat key={k} value={result.summary.bins[k]?.count ?? 0} label={lang === 'ar' ? bins[k]?.ar : bins[k]?.en} tone={bins[k]?.color} />)}</Row> : null}
            {result ? <Muted>{t('wasteNote')}</Muted> : !photo ? <Muted>{t('wasteHint')}</Muted> : null}
          </Card>
        </Grid>
        <Card title={t('binGuide')} subtitle={t('binGuideSub')}>
          <Grid min={200} gap={12}>
            {catalog ? BIN_ORDER.map(k => (
              <View key={k} style={{ borderTopWidth: 4, borderTopColor: bins[k]?.color, backgroundColor: c.raised, borderRadius: 6, padding: 12, gap: 4 }}>
                <T weight="700" tone={bins[k]?.color}>{lang === 'ar' ? bins[k]?.ar : bins[k]?.en}</T>
                {catalog.items.filter(i => i.bin === k).map(i => (
                  <Row key={i.id} justify="space-between" wrap={false}>
                    <T size={13}>{lang === 'ar' ? i.ar : i.en}</T>
                    <T size={10.5} tone={i.support === 'trained' ? 'brand' : 'faint'}>{i.support === 'trained' ? t('supportTrained') : t('supportOpen')}</T>
                  </Row>
                ))}
              </View>
            )) : <Muted>{t('loading')}</Muted>}
          </Grid>
          <Muted>{t('supportNote')}</Muted>
        </Card>
      </Col>
    </View>
  );
}
