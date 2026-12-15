// Settings & system: analysis/privacy/live settings (validated by the server), account and users,
// diagnostics (resources, models, storage), retention and the audit log.
import React, { useEffect, useState } from 'react';
import { View } from 'react-native';
import { useAuth } from '../auth';
import { cleanBase } from '../api';
import { useI18n } from '../i18n';
import { fmtDate } from '../components/Status';
import { Button, Card, Chip, Col, ErrorText, Field, Grid, KV, Muted, Notice, PageHead, Progress, Row, Segmented, Stat, T, Toggle, useTheme } from '../ui';

const GROUPS = ['analysis', 'evidence', 'privacy', 'live', 'waste'];

export default function SettingsScreen({ themeMode, setThemeMode }) {
  const { t } = useI18n();
  const { can } = useAuth();
  const [tab, setTab] = useState('settings');
  const tabs = [['settings', t('tabSettings')], ['account', t('tabAccount')], ['system', t('tabSystem')], ...(can('admin') ? [['users', t('tabUsers')], ['audit', t('tabAudit')]] : [])];
  return (
    <View>
      <PageHead eyebrow={t('settingsEyebrow')} title={t('settingsTitle')} subtitle={t('settingsSub')} />
      <Col gap={16}>
        <Segmented value={tab} onChange={setTab} options={tabs} />
        {tab === 'settings' ? <SettingsTab themeMode={themeMode} setThemeMode={setThemeMode} /> : null}
        {tab === 'account' ? <AccountTab /> : null}
        {tab === 'system' ? <SystemTab /> : null}
        {tab === 'users' ? <UsersTab /> : null}
        {tab === 'audit' ? <AuditTab /> : null}
      </Col>
    </View>
  );
}

function SettingsTab({ themeMode, setThemeMode }) {
  const { t } = useI18n();
  const { api, can, base, setBase } = useAuth();
  const [data, setData] = useState(null);
  const [draft, setDraft] = useState({});
  const [error, setError] = useState('');
  const [saved, setSaved] = useState(false);
  const [busy, setBusy] = useState(false);
  const [address, setAddress] = useState(base);
  useEffect(() => { api.settings().then(r => { setData(r); setDraft(r.values); }).catch(e => setError(e.message)); }, [api]);
  const admin = can('admin');
  const save = async () => {
    setBusy(true); setError(''); setSaved(false);
    const changes = {};
    for (const [k, v] of Object.entries(draft)) {
      const sc = data.schema[k];
      let val = v;
      if (sc.type === 'float' || sc.type === 'int') { val = Number(v); if (Number.isNaN(val)) { setError(`${k}: ${t('notANumber')}`); setBusy(false); return; } }
      if (val !== data.values[k]) changes[k] = val;
    }
    try { const r = await api.saveSettings(changes); setData(r); setDraft(r.values); setSaved(true); } catch (e) { setError(e.message); } finally { setBusy(false); }
  };
  return (
    <Col gap={16}>
      <Card title={t('appearance')}>
        <Segmented value={themeMode} onChange={setThemeMode} options={[['light', t('themeLight')], ['dark', t('themeDark')], ['system', t('themeSystem')]]} />
        <Field label={t('serverAddress')} value={address} onChangeText={setAddress} hint={t('serverHint')} />
        <Row><Button small onPress={() => setBase(cleanBase(address))}>{t('connect')}</Button></Row>
      </Card>
      {!data ? <Muted>{t('loading')}</Muted> : (
        <>
          {!admin ? <Notice tone="info">{t('adminOnlySettings')}</Notice> : null}
          <Grid min={360}>
            {GROUPS.map(g => (
              <Card key={g} title={t(`group_${g}`)}>
                {Object.entries(data.schema).filter(([k]) => k.startsWith(`${g}.`)).map(([k, sc]) => {
                  const label = t(`set_${k.replace('.', '_')}`);
                  const hint = sc.help ? `${sc.help}${sc.min != null ? ` (${sc.min}–${sc.max})` : ''}` : sc.min != null ? `${sc.min}–${sc.max}` : undefined;
                  if (sc.type === 'bool') return <Toggle key={k} label={label} hint={sc.help} value={draft[k]} onChange={v => admin && setDraft(d => ({ ...d, [k]: v }))} />;
                  if (sc.type === 'choice') return (
                    <View key={k} style={{ gap: 5 }}><T size={12.5} weight="600">{label}</T>
                      <Segmented small value={draft[k]} onChange={v => admin && setDraft(d => ({ ...d, [k]: v }))} options={sc.choices.map(ch => [ch, t(`mode_${ch}`)])} /></View>);
                  return <Field key={k} label={label} hint={hint} value={draft[k]} onChangeText={v => admin && setDraft(d => ({ ...d, [k]: v }))} keyboardType={sc.type === 'text' ? 'default' : 'numeric'} />;
                })}
              </Card>
            ))}
          </Grid>
          <Muted>{t('englishTechnical')}</Muted>
          <ErrorText>{error}</ErrorText>
          {saved ? <Notice tone="ok">{t('settingsSaved')}</Notice> : null}
          {admin ? <Row><Button primary busy={busy} onPress={save}>{t('saveSettings')}</Button><Button onPress={() => setDraft(data.values)}>{t('discard')}</Button></Row> : null}
        </>
      )}
    </Col>
  );
}

function AccountTab() {
  const { t } = useI18n();
  const { api, user, logout, setLoginOpen } = useAuth();
  const [current, setCurrent] = useState('');
  const [next, setNext] = useState('');
  const [msg, setMsg] = useState('');
  const [error, setError] = useState('');
  const change = async () => {
    setError(''); setMsg('');
    try { await api.changePassword(current, next); setMsg(t('passwordChanged')); setTimeout(logout, 1500); } catch (e) { setError(e.message); }
  };
  return (
    <Grid min={340}>
      <Card title={t('profile')}>
        <KV k={t('username')} v={user.username} />
        <KV k={t('displayName')} v={user.display_name || '—'} />
        <KV k={t('role')} v={t(`role_${user.role}`)} />
        <Muted>{t(`roleDesc_${user.role}`)}</Muted>
        {user.guest ? <Row><Button primary onPress={() => setLoginOpen(true)}>{t('signIn')}</Button></Row>
          : user.local ? <Muted>{t('localNoLogin')}</Muted> : <Row><Button onPress={logout}>{t('signOut')}</Button></Row>}
      </Card>
      {user.guest ? null : <Card title={t('changePassword')}>
        <Field label={t('currentPassword')} value={current} onChangeText={setCurrent} secure />
        <Field label={t('newPassword')} value={next} onChangeText={setNext} secure hint={t('passwordRule')} />
        <ErrorText>{error}</ErrorText>
        {msg ? <Notice tone="ok">{msg}</Notice> : null}
        <Row><Button primary onPress={change} disabled={!current || next.length < 10}>{t('changePassword')}</Button></Row>
      </Card>}
    </Grid>
  );
}

function SystemTab() {
  const c = useTheme();
  const { t } = useI18n();
  const { api, can } = useAuth();
  const [sys, setSys] = useState(null);
  const [error, setError] = useState('');
  const [msg, setMsg] = useState('');
  const load = () => api.system().then(setSys).catch(e => setError(e.message));
  useEffect(() => { load(); const id = setInterval(load, 5000); return () => clearInterval(id); }, [api]);
  const retention = async () => { try { const r = await api.runRetention(); setMsg(`${t('retentionDone')}: ${r.deleted}`); } catch (e) { setError(e.message); } };
  if (!sys) return error ? <Notice tone="danger">{error}</Notice> : <Muted>{t('loading')}</Muted>;
  const r = sys.resources, g = r.gpu;
  return (
    <Col gap={16}>
      <Row gap={10}>
        <Stat value={`${r.cpu_pct}%`} label={`CPU · ${r.cpu_count} ${t('cores')}`} />
        <Stat value={`${r.ram_used_pct}%`} label={`RAM · ${(r.ram_total_mb / 1024).toFixed(0)} GB`} />
        <Stat value={`${r.process_rss_mb} MB`} label={t('serverMemory')} />
        {g ? <Stat value={`${g.memory_used_mb}/${g.memory_total_mb} MB`} label={`GPU · ${g.name}`} /> : <Stat value="—" label={t('noGpu')} />}
        {g ? <Stat value={`${g.utilization_pct}%`} label={t('gpuUtil')} /> : null}
      </Row>
      <Grid min={360}>
        <Card title={t('modelsInstalled')}>
          {sys.models.map(m => (
            <Row key={m.id} justify="space-between" wrap={false} style={{ paddingVertical: 5, borderBottomWidth: 1, borderBottomColor: c.line }}>
              <View style={{ flexShrink: 1 }}><T size={13} weight="600">{m.id}</T><Muted>{m.description}</Muted></View>
              <Chip tone={m.present ? 'ok' : 'warn'}>{m.present ? `${m.size_mb} MB` : t('missing')}</Chip>
            </Row>
          ))}
        </Card>
        <Col gap={16}>
          <Card title={t('runtime')}>
            <KV k={t('version')} v={`${sys.version} · ${sys.engine_version}`} mono />
            <KV k="Python / Torch" v={`${sys.python} / ${sys.torch}`} mono />
            <KV k={t('device')} v={sys.device} mono />
            <KV k={t('platform')} v={sys.platform} mono />
            <KV k={t('queue')} v={sys.queue.worker_alive ? t('workerAlive') : t('workerDown')} />
          </Card>
          <Card title={t('privacyAndStorage')}>
            <KV k={t('headMasking')} v={sys.privacy.head_masking ? t('on') : t('off')} />
            <KV k={t('faceDetector')} v={sys.privacy.face_detector ? t('on') : t('notInstalled')} />
            <KV k={t('database')} v={`${sys.database.size_mb} MB · schema v${sys.database.schema_version}`} mono />
            <KV k={t('evidenceStorage')} v={`${sys.storage.evidence_mb} MB`} mono />
            <KV k={t('uploadStorage')} v={`${sys.storage.uploads_mb} MB`} mono />
            <KV k={t('diskFree')} v={`${sys.storage.disk_free_gb} GB`} mono />
            {can('admin') ? <Row><Button small onPress={retention}>{t('runRetention')}</Button></Row> : null}
            {msg ? <Notice tone="ok">{msg}</Notice> : null}
            <ErrorText>{error}</ErrorText>
          </Card>
        </Col>
      </Grid>
    </Col>
  );
}

function UsersTab() {
  const c = useTheme();
  const { t, lang } = useI18n();
  const { api, user: me } = useAuth();
  const [users, setUsers] = useState([]);
  const [form, setForm] = useState({ username: '', display_name: '', password: '', role: 'reviewer' });
  const [error, setError] = useState('');
  const load = () => api.users().then(setUsers).catch(e => setError(e.message));
  useEffect(() => { load(); }, [api]);
  const create = async () => {
    setError('');
    try { await api.createUser(form); setForm({ username: '', display_name: '', password: '', role: 'reviewer' }); load(); } catch (e) { setError(e.message); }
  };
  const patch = async (id, p) => { setError(''); try { await api.patchUser(id, p); load(); } catch (e) { setError(e.message); } };
  return (
    <Grid min={380}>
      <Card title={t('users')}>
        {users.map(u => (
          <View key={u.id} style={{ paddingVertical: 8, borderBottomWidth: 1, borderBottomColor: c.line, gap: 6 }}>
            <Row justify="space-between">
              <View><T size={13} weight="600">{`${u.display_name || u.username} (${u.username})`}</T><Muted>{fmtDate(u.created_at, lang)}</Muted></View>
              <Chip tone={u.active ? 'ok' : 'faint'}>{u.active ? t('active') : t('disabled')}</Chip>
            </Row>
            {u.id !== me.id ? (
              <Row gap={6}>
                <Segmented small value={u.role} onChange={role => patch(u.id, { role })} options={['viewer', 'reviewer', 'admin'].map(r => [r, t(`role_${r}`)])} />
                <Button small onPress={() => patch(u.id, { active: !u.active })}>{u.active ? t('disable') : t('enable')}</Button>
              </Row>
            ) : <Muted>{t('thisIsYou')}</Muted>}
          </View>
        ))}
        <ErrorText>{error}</ErrorText>
      </Card>
      <Card title={t('addUser')}>
        <Field label={t('username')} value={form.username} onChangeText={v => setForm(f => ({ ...f, username: v }))} />
        <Field label={t('displayName')} value={form.display_name} onChangeText={v => setForm(f => ({ ...f, display_name: v }))} />
        <Field label={t('password')} value={form.password} onChangeText={v => setForm(f => ({ ...f, password: v }))} secure hint={t('passwordRule')} />
        <Segmented small value={form.role} onChange={role => setForm(f => ({ ...f, role }))} options={['viewer', 'reviewer', 'admin'].map(r => [r, t(`role_${r}`)])} />
        <Muted>{t(`roleDesc_${form.role}`)}</Muted>
        <Row><Button primary onPress={create} disabled={!form.username || form.password.length < 10}>{t('addUser')}</Button></Row>
      </Card>
    </Grid>
  );
}

function AuditTab() {
  const c = useTheme();
  const { t, lang } = useI18n();
  const { api } = useAuth();
  const [rows, setRows] = useState(null);
  const [error, setError] = useState('');
  useEffect(() => { api.audit().then(setRows).catch(e => setError(e.message)); }, [api]);
  return (
    <Card title={t('auditLog')} subtitle={t('auditSub')}>
      <ErrorText>{error}</ErrorText>
      {!rows ? <Muted>{t('loading')}</Muted> : rows.map(r => (
        <Row key={r.id} justify="space-between" style={{ paddingVertical: 5, borderBottomWidth: 1, borderBottomColor: c.line }}>
          <T size={12.5} mono>{`${r.action}${r.target ? ` · ${r.target}` : ''}`}</T>
          <Muted>{`${r.username || r.user_id || '—'} · ${fmtDate(r.created_at, lang)}`}</Muted>
        </Row>
      ))}
    </Card>
  );
}
