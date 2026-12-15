// Sign-in, with the server address (needed on phones, where the app is not served by the server).
import React, { useState } from 'react';
import { Platform, View } from 'react-native';
import { useAuth } from '../auth';
import { cleanBase } from '../api';
import { useI18n } from '../i18n';
import { Button, Card, Col, ErrorText, Eyebrow, Field, H1, Muted, Row, T, useTheme } from '../ui';

export default function LoginScreen({ onCancel }) {
  const c = useTheme();
  const { t } = useI18n();
  const { login, base, setBase, health } = useAuth();
  const [username, setUsername] = useState('');
  const [password, setPassword] = useState('');
  const [address, setAddress] = useState(base);
  const [showServer, setShowServer] = useState(Platform.OS !== 'web');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');

  const submit = async () => {
    setError('');
    if (!username || !password) { setError(t('loginMissing')); return; }
    setBusy(true);
    try {
      if (cleanBase(address) !== base) setBase(cleanBase(address));
      await login(username.trim(), password);
    } catch (e) {
      setError(e.status === 401 ? t('loginFailed') : e.status === 429 ? t('loginThrottled') : `${t('errorPrefix')}: ${e.message}`);
    } finally { setBusy(false); }
  };

  return (
    <View style={{ flex: 1, alignItems: 'center', justifyContent: 'center', padding: 20, minHeight: 560 }}>
      <View style={{ width: '100%', maxWidth: 420, gap: 20 }}>
        <Col gap={6}>
          <Eyebrow>{t('brandSub')}</Eyebrow>
          <H1>{t('brand')}</H1>
          <Muted>{t('loginSub')}</Muted>
        </Col>
        <Card>
          <Field label={t('username')} value={username} onChangeText={setUsername} autoFocus onSubmitEditing={submit} />
          <Field label={t('password')} value={password} onChangeText={setPassword} secure onSubmitEditing={submit} />
          {showServer ? <Field label={t('serverAddress')} value={address} onChangeText={setAddress} hint={t('serverHint')} /> : null}
          <ErrorText>{error}</ErrorText>
          <Button primary onPress={submit} busy={busy}>{t('signIn')}</Button>
          {onCancel ? <Button ghost onPress={onCancel}>{t('continueAsGuest')}</Button> : null}
          <Row justify="space-between">
            <Row gap={6}>
              <View style={{ width: 8, height: 8, borderRadius: 4, backgroundColor: health ? c.ok : c.lineStrong }} />
              <Muted>{health ? t('connected') : t('notConnected')}</Muted>
            </Row>
            {!showServer ? <Button ghost small onPress={() => setShowServer(true)}>{t('changeServer')}</Button> : null}
          </Row>
        </Card>
        <T size={12} tone="faint">{t('firstAdminHint')}</T>
      </View>
    </View>
  );
}
