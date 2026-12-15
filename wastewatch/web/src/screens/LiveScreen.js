// Live monitoring. Two sources:
//  * this device's camera (web): frames are sent over a WebSocket at <= 8 fps; one frame in flight
//    at a time (backpressure), the server scores 3 s windows and pushes scores, alerts and metrics;
//  * server-side streams: a validation video replayed in real time (clearly marked simulation) or an
//    RTSP/HTTP camera whose host an admin has authorised.
import React, { useEffect, useRef, useState } from 'react';
import { Image, Platform, View } from 'react-native';
import { useAuth } from '../auth';
import { wsUrl } from '../api';
import { localName, useI18n } from '../i18n';
import { Columns } from '../components/Charts';
import { InterpretationChip, KindChip, vocabNote } from '../components/Status';
import { Button, Card, Chip, Col, Empty, ErrorText, Field, Grid, KV, Muted, Notice, PageHead, Row, Segmented, Stat, T, num, useTheme } from '../ui';

const FPS = 8;

// getUserMedia error -> message key. The browser names the cause; showing it is how the user can fix it.
const CAMERA_ERRORS = {
  NotAllowedError: 'cameraBlocked', SecurityError: 'cameraBlocked', NotFoundError: 'cameraNone',
  OverconstrainedError: 'cameraNone', NotReadableError: 'cameraBusy', AbortError: 'cameraBusy',
};

// Opens the chosen camera; if the browser cannot satisfy the size/facing hints, retries with no hints.
async function openCamera(deviceId, facing = 'environment', strict = false) {
  if (!navigator.mediaDevices?.getUserMedia) {
    const e = new Error('insecure'); e.name = window.isSecureContext ? 'NotFoundError' : 'InsecureContext'; throw e;
  }
  const hint = deviceId ? { deviceId: { exact: deviceId } } : { width: { ideal: 960 }, facingMode: facing };
  try {
    return await navigator.mediaDevices.getUserMedia({ video: hint, audio: false });
  } catch (e) {
    if (strict || e.name === 'NotAllowedError' || e.name === 'SecurityError') throw e;   // strict: never fall back to another camera
    return await navigator.mediaDevices.getUserMedia({ video: deviceId ? { deviceId } : true, audio: false });
  }
}

// True when a frame is one flat colour (a virtual camera such as Camo with no phone connected sends black).
// Checked on a tiny separate canvas: reading pixels back (willReadFrequently) moves a canvas to the CPU, and
// JPEG-encoding the full frame from such a canvas took ~340 ms here, which capped the camera at ~2.4 fps.
const PROBE_W = 32, PROBE_H = 18;
// Also "frozen": a picture that does not change by a single value between frames. A real sensor always has some
// noise; a virtual camera with no source (Camo with the phone disconnected shows a fixed grey placeholder) does not,
// and the model scored that placeholder 0.89 and raised false alerts.
function probeState(ctx, prev) {
  const d = ctx.getImageData(0, 0, PROBE_W, PROBE_H).data;
  let same = !!prev;
  for (let i = 0; same && i < d.length; i += 1) if (d[i] !== prev[i]) same = false;
  return { blank: isFlat(d), same, data: d };
}

function isFlat(d) {
  let min = 255, max = 0;
  for (let i = 0; i < d.length; i += 4) { const g = d[i + 1]; if (g < min) min = g; if (g > max) max = g; }
  return max - min < 6;
}

// Chrome slows a page's own timers to ~1/s when its window is behind another window or minimised, which cut the
// camera to <1 fps while someone stood in front of it. A dedicated worker's timer keeps the 8 fps beat.
function startTicker(fn, ms) {
  try {
    const url = URL.createObjectURL(new Blob([`setInterval(() => postMessage(0), ${ms});`], { type: 'text/javascript' }));
    const worker = new Worker(url);
    worker.onmessage = fn;
    return () => { worker.terminate(); URL.revokeObjectURL(url); };
  } catch {
    const id = setInterval(fn, ms);
    return () => clearInterval(id);
  }
}

const RECONNECT_TRIES = 20, RECONNECT_MS = 2000;

// A small picture of the camera at the moment a score came back, with the 3 s span that score covers.
function grabShot(v, m) {
  if (!v || !v.videoWidth) return null;
  const c = document.createElement('canvas');
  c.width = 160; c.height = Math.round(160 * v.videoHeight / v.videoWidth);
  c.getContext('2d').drawImage(v, 0, 0, c.width, c.height);
  return { url: c.toDataURL('image/jpeg', 0.7), from: Math.max(0, m.t - 3), to: m.t, score: m.score };
}

// Says plainly whether the camera is being analysed right now, how fast, and what the model last said.
function LiveStatus({ state, last, metrics, threshold, blank, reconnecting, shot }) {
  const { t } = useI18n();
  if (reconnecting) return <Notice tone="warn" title={t('liveReconnecting', { n: reconnecting, max: RECONNECT_TRIES })}>{t('liveReconnectingHint')}</Notice>;
  if (state !== 'watching' || blank) return null;               // the blank / frozen notice already says why
  if (!last) return <Notice tone="info" title={t('liveStatusStarting')}>{t('liveWaiting')}</Notice>;
  const fps = metrics?.input_fps;
  const scoreLine = t('liveStatusScore', { score: num(last.score, 2), threshold: num(threshold, 2) });
  if (metrics?.locating) return <Notice tone="warn" title={t('liveStatusLocating')}>{scoreLine}</Notice>;
  if (fps != null && fps < 6) {
    return <Notice tone="warn" title={t('liveStatusSlow', { fps })}>{t('liveStatusSlowHint')}</Notice>;
  }
  return (
    <Notice tone="ok" title={t('liveStatusRunning', { fps: fps ?? '—' })}>
      <Row gap={12} style={{ alignItems: 'center' }}>
        {shot ? <Image source={{ uri: shot.url }} style={{ width: 120, height: 68, borderRadius: 8, backgroundColor: '#000' }} resizeMode="cover" accessibilityLabel={t('liveShot')} /> : null}
        <View style={{ flex: 1, minWidth: 180, gap: 2 }}>
          {shot ? <T size={13} weight="700">{t('liveShotSpan', { from: num(shot.from, 1), to: num(shot.to, 1), score: num(shot.score, 2) })}</T> : null}
          <T size={13}>{t('liveStatusWhat')}</T>
          <T size={13}>{scoreLine}</T>
        </View>
      </Row>
    </Notice>
  );
}

function useAlerts() {
  const [alerts, setAlerts] = useState([]);
  return [alerts, a => setAlerts(xs => [a, ...xs].slice(0, 20)), () => setAlerts([])];
}

export default function LiveScreen({ go }) {
  const { t } = useI18n();
  const { can } = useAuth();
  const [source, setSource] = useState(Platform.OS === 'web' ? 'camera' : 'stream');
  return (
    <View>
      <PageHead eyebrow={t('liveEyebrow')} title={t('liveTitle')} subtitle={t('liveSub')} />
      <Col gap={16}>
        {!can('reviewer') ? <Notice tone="info">{t('viewerLive')}</Notice> : null}
        <Segmented value={source} onChange={setSource} options={[...(Platform.OS === 'web' ? [['camera', t('thisCamera')]] : []), ['stream', t('serverStreams')]]} />
        {source === 'camera' ? <CameraMonitor go={go} /> : <StreamMonitor go={go} />}
      </Col>
    </View>
  );
}

function ScoreStrip({ scores, threshold }) {
  const c = useTheme();
  return <Columns data={scores.map(s => ({ label: '', value: s.score, color: s.score >= threshold ? c.danger : c.lineStrong }))} height={70} format={v => num(v, 2)} />;
}

function Metrics({ m }) {
  const { t } = useI18n();
  if (!m) return null;
  return (
    <Row gap={8}>
      <Stat value={m.input_fps ?? '—'} label={t('inputFps')} />
      <Stat value={m.processed_fps ?? '—'} label={t('processedFps')} />
      <Stat value={m.latency_ms != null ? `${Math.round(m.latency_ms)} ms` : '—'} label={t('latency')} />
      <Stat value={m.dropped ?? 0} label={t('droppedFrames')} />
      <Stat value={`${m.buffer_s ?? 0} s`} label={t('buffer')} />
      <Stat value={m.alerts ?? 0} label={t('alerts')} />
    </Row>
  );
}

function AlertList({ alerts, go }) {
  const c = useTheme();
  const { t, lang } = useI18n();
  if (!alerts.length) return <Empty title={t('noAlerts')}>{t('noAlertsBody')}</Empty>;
  return alerts.map((a, i) => (
    <View key={i} style={{ paddingVertical: 8, borderBottomWidth: 1, borderBottomColor: c.line, gap: 4 }}>
      <Row justify="space-between">
        <T weight="700" size={13} tone="danger">{`${t('liveAlert')} · ${a.t.toFixed(1)} s`}</T>
        <Row gap={6}><KindChip kind={a.kind} /><InterpretationChip value={a.interpretation} /></Row>
      </Row>
      {a.owner ? <Muted>{`${t('droppedBy')}: ${t(`owner_${a.owner.kind}`)}`}</Muted> : null}
      {a.kind ? <Muted>{t('kindNote')}</Muted> : null}
      <Muted>{a.what ? `${localName(a.what, lang)} · ${localName(a.what, lang, 'bin')}${vocabNote(a.what.source, t)}` : t('noLocation')}</Muted>
      {a.incident_id ? <Row><Button small onPress={() => go('incidents', { id: a.incident_id })}>{t('openIncident')}</Button></Row> : null}
    </View>
  ));
}

function CameraMonitor({ go }) {
  const { t } = useI18n();
  const { base, token, can } = useAuth();
  const video = useRef(null);
  const ws = useRef(null);
  const stream = useRef(null);
  const timer = useRef(null);
  const inFlight = useRef(false);
  const t0 = useRef(0);
  const [state, setState] = useState('idle');
  const [scores, setScores] = useState([]);
  const [metrics, setMetrics] = useState(null);
  const [error, setError] = useState('');
  const [sourceName, setSourceName] = useState('');
  const [zone, setZone] = useState('');
  const [alerts, addAlert, clearAlerts] = useAlerts();
  const [threshold, setThreshold] = useState(0.6);
  const [cameras, setCameras] = useState([]);
  const [cameraId, setCameraId] = useState('');
  const [facing, setFacing] = useState('environment');
  const [flipping, setFlipping] = useState(false);
  const [reconnecting, setReconnecting] = useState(0);
  const [shot, setShot] = useState(null);
  const wantLive = useRef(false);
  const [blank, setBlank] = useState(false);
  const blankFrames = useRef(0);
  const { api } = useAuth();

  const listCameras = () => navigator.mediaDevices?.enumerateDevices?.()
    .then(ds => setCameras(ds.filter(d => d.kind === 'videoinput'))).catch(() => {});
  useEffect(() => {
    api.settings().then(r => setThreshold(r.values['live.alert_threshold'])).catch(() => {});
    listCameras();
    return () => stop();
  }, []);

  const showCameraError = e => {
    const key = e.name === 'InsecureContext' ? 'cameraInsecure' : CAMERA_ERRORS[e.name];
    setError(key ? t(key) : `${t('cameraFailed')} (${e.name || 'Error'}: ${e.message || ''})`);
  };

  // Flip: the next camera when one was picked from the list, otherwise front <-> back (phones). While watching, the
  // live session is restarted on the new camera: the jump between two pictures inside one 3 s window looked like
  // sudden motion to the model and raised false alerts. If the new camera will not open, the old one comes back.
  const flip = async () => {
    let nextId = cameraId, nextFacing = facing;
    if (cameraId && cameras.length > 1) {
      const i = cameras.findIndex(d => d.deviceId === cameraId);
      nextId = cameras[(i + 1) % cameras.length].deviceId;
    } else nextFacing = facing === 'environment' ? 'user' : 'environment';
    setError('');
    if (state !== 'watching') { setCameraId(nextId); setFacing(nextFacing); return; }
    setFlipping(true);
    stop();                                                        // phones cannot open both cameras at once
    try {
      if (await start(nextId, nextFacing, true)) { setCameraId(nextId); setFacing(nextFacing); return; }
      await start(cameraId, facing);
      setError(t('cameraFlipFailed'));
    } finally { setFlipping(false); }
  };

  // Returns true once the camera is open and the session is connecting.
  const start = async (id = cameraId, face = facing, strict = false) => {
    setError(''); clearAlerts(); setScores([]); setBlank(false); blankFrames.current = 0;
    try {
      stream.current = await openCamera(id, face, strict);
    } catch (e) {
      if (!strict) showCameraError(e);
      return false;
    }
    listCameras();                                // labels are only readable after permission is given
    video.current.srcObject = stream.current;
    try { await video.current.play(); } catch (e) { setError(`${t('cameraFailed')} (${e.name})`); stop(); return false; }
    wantLive.current = true;
    connect(0);
    return true;
  };

  // One server session; re-run after an unexpected drop (phone screen switched, network or tunnel hiccup) while the
  // camera keeps running. Only stop() ends it for good.
  const connect = attempt => {
    const q = `?${token ? `token=${encodeURIComponent(token)}&` : ''}source_name=${encodeURIComponent(sourceName || 'Browser camera')}&zone=${encodeURIComponent(zone)}`;
    const sock = new WebSocket(wsUrl(base, `/api/live${q}`));
    sock.binaryType = 'arraybuffer';
    ws.current = sock;
    sock.onopen = () => {
      setState('watching'); setReconnecting(0); setError('');
      t0.current = performance.now();
      const canvas = document.createElement('canvas');
      const ctx = canvas.getContext('2d');
      const probe = document.createElement('canvas');
      probe.width = PROBE_W; probe.height = PROBE_H;
      const probeCtx = probe.getContext('2d', { willReadFrequently: true });
      let lastProbe = null, frozenFrames = 0;
      timer.current = startTicker(() => {
        const v = video.current;
        if (!v || !v.videoWidth || sock.readyState !== 1 || inFlight.current || sock.bufferedAmount > 1 << 20) return;
        const scale = Math.min(1, 640 / v.videoWidth);
        const w = Math.round(v.videoWidth * scale), h = Math.round(v.videoHeight * scale);
        if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
        ctx.drawImage(v, 0, 0, w, h);
        probeCtx.drawImage(v, 0, 0, PROBE_W, PROBE_H);
        const probeNow = probeState(probeCtx, lastProbe);
        lastProbe = probeNow.data;
        frozenFrames = probeNow.same ? frozenFrames + 1 : 0;
        if (probeNow.blank || frozenFrames >= FPS * 2) {
          blankFrames.current += 1;
          if (blankFrames.current === (probeNow.blank ? FPS * 2 : 1)) setBlank(probeNow.blank ? 'flat' : 'frozen');   // frozen already took 2 s
          return;                                                  // nothing to analyse: flat or frozen for 2 s
        }
        if (blankFrames.current) { blankFrames.current = 0; setBlank(false); }
        inFlight.current = true;
        canvas.toBlob(async blob => {
          try {
            if (blob && sock.readyState === 1) {
              sock.send(JSON.stringify({ t: (performance.now() - t0.current) / 1000 }));
              sock.send(await blob.arrayBuffer());
            }
          } finally { inFlight.current = false; }
        }, 'image/jpeg', 0.8);
      }, 1000 / FPS);
    };
    sock.onmessage = ev => {
      if (typeof ev.data !== 'string') return;
      const m = JSON.parse(ev.data);
      if (m.type === 'score') { setScores(s => [...s, m].slice(-60)); setShot(grabShot(video.current, m)); }
      else if (m.type === 'metrics') setMetrics(m);
      else if (m.type === 'alert') addAlert(m);
      else if (m.type === 'error') setError(m.message);
    };
    sock.onclose = () => {
      if (ws.current !== sock) return;              // an older session closing after a restart (flip) must not stop the new one
      timer.current?.(); timer.current = null; inFlight.current = false;
      if (wantLive.current && stream.current && attempt < RECONNECT_TRIES) {
        setReconnecting(attempt + 1);
        setTimeout(() => { if (wantLive.current && ws.current === sock) connect(attempt + 1); }, RECONNECT_MS);
        return;
      }
      setReconnecting(0);
      if (wantLive.current) { stop(); setError(t('liveConnectionLost')); }
      else setState(s => (s === 'watching' ? 'idle' : s));
    };
  };
  function stop() {
    wantLive.current = false; setReconnecting(0); setShot(null);
    timer.current?.(); timer.current = null;
    ws.current?.close(); ws.current = null;
    stream.current?.getTracks().forEach(tr => tr.stop()); stream.current = null;
    setState('idle');
  }
  const last = scores[scores.length - 1];
  return (
    <Grid min={420}>
      <Card title={t('thisCamera')} right={<Chip tone={state === 'watching' ? 'ok' : 'muted'}>{state === 'watching' ? t('liveWatching') : t('liveIdle')}</Chip>}>
        <View style={{ width: '100%', aspectRatio: 16 / 9, backgroundColor: '#000', borderRadius: 4, overflow: 'hidden' }}>
          {React.createElement('video', { ref: video, muted: true, playsInline: true, style: { width: '100%', height: '100%', objectFit: 'contain' } })}
        </View>
        {state === 'idle' && cameras.length > 1 ? (
          <Row gap={6}>
            <Button small primary={!cameraId} onPress={() => setCameraId('')}>{t('cameraDefault')}</Button>
            {cameras.map((d, i) => <Button key={d.deviceId || i} small primary={cameraId === d.deviceId} onPress={() => setCameraId(d.deviceId)}>{d.label || `${t('camera')} ${i + 1}`}</Button>)}
          </Row>
        ) : null}
        {blank ? <Notice tone="warn">{t(blank === 'frozen' ? 'cameraFrozen' : 'cameraBlank')}</Notice> : null}
        {state === 'idle' ? (
          <Grid min={160} gap={10}>
            <Field label={t('sourceName')} value={sourceName} onChangeText={setSourceName} placeholder={t('sourceNamePh')} />
            <Field label={t('zone')} value={zone} onChangeText={setZone} placeholder={t('zonePh')} />
          </Grid>
        ) : null}
        <Row>
          {state === 'idle' ? <Button primary onPress={() => start()} disabled={!can('reviewer')}>{t('startCamera')}</Button> : <Button danger onPress={stop}>{t('stopCamera')}</Button>}
          <Button onPress={flip} disabled={flipping}>{t('flipCamera')}</Button>
          {last ? <Chip tone={last.score >= threshold ? 'danger' : 'muted'}>{`${t('liveScore')} ${num(last.score, 2)}`}</Chip> : null}
        </Row>
        <LiveStatus state={state} last={last} metrics={metrics} threshold={threshold} blank={blank} reconnecting={reconnecting} shot={shot} />
        <ErrorText>{error}</ErrorText>
        <ScoreStrip scores={scores} threshold={threshold} />
        <Muted>{t('livePrivacy')}</Muted>
      </Card>
      <Col gap={16}>
        <Card title={t('liveMetrics')}><Metrics m={metrics} />{!metrics ? <Muted>{t('metricsAppear')}</Muted> : null}</Card>
        <Card title={t('alerts')}><AlertList alerts={alerts} go={go} /></Card>
      </Col>
    </Grid>
  );
}

function StreamMonitor({ go }) {
  const c = useTheme();
  const { t } = useI18n();
  const { api, base, token, can } = useAuth();
  const [kind, setKind] = useState('sample');
  const [samples, setSamples] = useState([]);
  const [videoId, setVideoId] = useState('');
  const [url, setUrl] = useState('');
  const [name, setName] = useState('');
  const [zone, setZone] = useState('');
  const [streams, setStreams] = useState([]);
  const [watching, setWatching] = useState(null);
  const [preview, setPreview] = useState(null);
  const [metrics, setMetrics] = useState(null);
  const [scores, setScores] = useState([]);
  const [alerts, addAlert, clearAlerts] = useAlerts();
  const [error, setError] = useState('');
  const ws = useRef(null);

  const refresh = () => api.streams().then(setStreams).catch(e => setError(e.message));
  useEffect(() => {
    api.samples().then(r => { setSamples(r.samples.filter(s => s.label === 1)); setVideoId(r.samples.find(s => s.label === 1)?.video_id || ''); }).catch(() => {});
    refresh();
    const id = setInterval(refresh, 4000);
    return () => { clearInterval(id); ws.current?.close(); };
  }, []);

  const watch = id => {
    ws.current?.close();
    setWatching(id); setPreview(null); setScores([]); setMetrics(null); clearAlerts();
    const sock = new WebSocket(wsUrl(base, `/api/streams/${id}/ws${token ? `?token=${encodeURIComponent(token)}` : ''}`));
    sock.binaryType = 'blob';
    sock.onmessage = ev => {
      if (typeof ev.data !== 'string') {
        if (Platform.OS !== 'web') return;          // native: no Blob URLs; metrics and alerts still arrive
        const u = URL.createObjectURL(ev.data);
        setPreview(old => { if (old) URL.revokeObjectURL(old); return u; });
        return;
      }
      const m = JSON.parse(ev.data);
      if (m.type === 'score') setScores(s => [...s, m].slice(-60));
      else if (m.type === 'metrics') setMetrics(m);
      else if (m.type === 'alert') addAlert(m);
      else if (m.type === 'error') setError(m.message);
      else if (m.type === 'state') refresh();
    };
    ws.current = sock;
  };
  const start = async () => {
    setError('');
    try {
      const r = await api.startStream(kind === 'sample' ? { kind, video_id: videoId, name, zone } : { kind, url, name, zone });
      await refresh(); watch(r.id);
    } catch (e) { setError(e.message); }
  };
  const stop = async id => { try { await api.stopStream(id); if (watching === id) { ws.current?.close(); setWatching(null); } refresh(); } catch (e) { setError(e.message); } };
  const current = streams.find(s => s.id === watching);
  return (
    <Col gap={16}>
      <Grid min={380}>
        <Card title={t('newStream')} subtitle={t('newStreamSub')}>
          <Segmented small value={kind} onChange={setKind} options={[['sample', t('simulation')], ['url', t('ipCamera')]]} />
          {kind === 'sample' ? (
            <>
              <Notice tone="info">{t('simulationNote')}</Notice>
              <Row gap={6}>
                {samples.slice(0, 16).map(s => <Button key={s.video_id} small primary={videoId === s.video_id} onPress={() => setVideoId(s.video_id)}>{s.video_id.replace('.mp4', '')}</Button>)}
              </Row>
            </>
          ) : (
            <>
              <Field label={t('streamUrl')} value={url} onChangeText={setUrl} placeholder="rtsp://camera.local/stream1" hint={t('streamUrlHint')} />
            </>
          )}
          <Grid min={160} gap={10}>
            <Field label={t('sourceName')} value={name} onChangeText={setName} placeholder={t('sourceNamePh')} />
            <Field label={t('zone')} value={zone} onChangeText={setZone} placeholder={t('zonePh')} />
          </Grid>
          <ErrorText>{error}</ErrorText>
          <Button primary onPress={start} disabled={!can('reviewer') || (kind === 'sample' ? !videoId : !url)}>{t('startStream')}</Button>
        </Card>
        <Card title={t('activeStreams')}>
          {!streams.length ? <Empty title={t('noStreams')} /> : streams.map(s => (
            <Row key={s.id} justify="space-between" style={{ paddingVertical: 6, borderBottomWidth: 1, borderBottomColor: c.line }}>
              <View style={{ flexShrink: 1 }}>
                <T size={13} weight="600">{s.name}</T>
                <Muted>{`${t(`stream_${s.state}`)}${s.error ? ` · ${s.error}` : ''} · ${s.kind === 'sample' ? t('simulation') : t('ipCamera')}`}</Muted>
              </View>
              <Row gap={6}>
                <Button small onPress={() => watch(s.id)} disabled={watching === s.id}>{t('watch')}</Button>
                {can('reviewer') ? <Button small danger onPress={() => stop(s.id)}>{t('stop')}</Button> : null}
              </Row>
            </Row>
          ))}
        </Card>
      </Grid>
      {watching ? (
        <Grid min={420}>
          <Card title={current?.name || watching} right={current ? <Chip tone={current.state === 'running' ? 'ok' : 'muted'}>{t(`stream_${current.state}`)}</Chip> : null}>
            <View style={{ width: '100%', aspectRatio: 16 / 9, backgroundColor: '#000', borderRadius: 4, overflow: 'hidden' }}>
              {preview ? <Image source={{ uri: preview }} style={{ width: '100%', height: '100%' }} resizeMode="contain" accessibilityLabel={t('preview')} /> : <View style={{ flex: 1, alignItems: 'center', justifyContent: 'center' }}><T tone="#fff" size={12}>{Platform.OS === 'web' ? t('waitingPreview') : t('previewWebOnly')}</T></View>}
            </View>
            <ScoreStrip scores={scores} threshold={0.6} />
            <Muted>{t('previewNote')}</Muted>
          </Card>
          <Col gap={16}>
            <Card title={t('liveMetrics')}><Metrics m={metrics} /></Card>
            <Card title={t('alerts')}><AlertList alerts={alerts} go={go} /></Card>
          </Col>
        </Grid>
      ) : null}
    </Col>
  );
}
