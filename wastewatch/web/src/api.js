// Talks to the WasteWatch server. Same-origin by default (page served by the server or a tunnel).
// A copy of the site hosted elsewhere (e.g. Vercel) is built with EXPO_PUBLIC_API_BASE set to the
// server's public https address, so it talks to that server instead of its own host.
import { Platform } from 'react-native';

const BUILT_BASE = process.env.EXPO_PUBLIC_API_BASE || '';

export function defaultBase() {
  if (BUILT_BASE) return BUILT_BASE.replace(/\/+$/, '');
  if (Platform.OS === 'web' && typeof window !== 'undefined' && /^https?:$/.test(window.location.protocol)
      && !['8081', '19006'].includes(window.location.port)) {
    return window.location.origin;
  }
  return 'http://localhost:8100';
}

export function cleanBase(base) {
  return String(base || '').trim().replace(/\/+$/, '');
}

export function absolute(base, path) {
  if (!path) return null;
  return /^https?:\/\//.test(path) || path.startsWith('data:') || path.startsWith('blob:') ? path : `${cleanBase(base)}${path}`;
}

export function wsUrl(base, path) {
  return `${cleanBase(base).replace(/^http/, 'ws')}${path}`;
}

export function query(params) {
  const q = Object.entries(params || {}).filter(([, v]) => v !== undefined && v !== null && v !== '').map(([k, v]) => `${encodeURIComponent(k)}=${encodeURIComponent(v)}`);
  return q.length ? `?${q.join('&')}` : '';
}

export class ApiError extends Error {
  constructor(message, status) { super(message); this.status = status; }
}

// A client bound to a server address and a session token.
export function client(base, token, onUnauthorized) {
  const headers = extra => ({ ...(token ? { Authorization: `Bearer ${token}` } : {}), ...extra });
  async function request(path, options = {}) {
    let response;
    try {
      response = await fetch(`${cleanBase(base)}${path}`, { ...options, headers: headers(options.headers) });
    } catch {
      throw new ApiError('Server unreachable', 0);
    }
    const text = await response.text();
    let body = null;
    // The API always answers JSON; a web page here (a static host such as Vercel, or a 404 page)
    // means no WasteWatch server is at this address, so say that instead of showing the page.
    try { body = text ? JSON.parse(text) : null; } catch { throw new ApiError('Server unreachable: no WasteWatch server at this address', 0); }
    if (response.status === 401 && token && onUnauthorized) onUnauthorized();
    if (!response.ok) {
      const detail = Array.isArray(body?.detail) ? body.detail.map(d => d.msg).join('; ') : body?.detail || body?.error;
      throw new ApiError(detail || `HTTP ${response.status}`, response.status);
    }
    return body;
  }
  const json = (method, path, data) => request(path, { method, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(data ?? {}) });

  return {
    base, token,
    health: () => request('/api/health'),
    login: (username, password) => json('POST', '/api/auth/login', { username, password }),
    logout: () => request('/api/auth/logout', { method: 'POST' }),
    me: () => request('/api/auth/me'),
    changePassword: (current, next) => json('POST', '/api/auth/password', { current, new: next }),
    users: () => request('/api/users'),
    createUser: u => json('POST', '/api/users', u),
    patchUser: (id, p) => json('PATCH', `/api/users/${id}`, p),
    audit: () => request('/api/audit?limit=100'),
    catalog: () => request('/api/catalog'),
    evaluation: () => request('/api/evaluation'),
    datasets: () => request('/api/datasets'),
    samples: () => request('/api/samples'),
    analyses: () => request('/api/analyses?limit=50'),
    analysis: id => request(`/api/analyses/${id}`),
    submitSample: (videoId, mode, models) => json('POST', '/api/analyses/sample', { video_id: videoId, mode, models }),
    submitUpload: (asset, mode, models, sourceName, zone) => {
      const form = new FormData();
      if (asset.file) form.append('video', asset.file, asset.name);
      else form.append('video', { uri: asset.uri, name: asset.name || 'video.mp4', type: asset.mimeType || 'video/mp4' });
      form.append('mode', mode);
      form.append('models', models && models.length ? models.join(',') : 'all');
      form.append('source_name', sourceName || '');
      form.append('zone', zone || '');
      return request('/api/analyses', { method: 'POST', body: form });
    },
    cancelAnalysis: id => request(`/api/analyses/${id}/cancel`, { method: 'POST' }),
    incidents: params => request(`/api/incidents${query(params)}`),
    incident: id => request(`/api/incidents/${id}`),
    review: (id, body) => json('POST', `/api/incidents/${id}/review`, body),
    deleteIncident: id => request(`/api/incidents/${id}`, { method: 'DELETE' }),
    analytics: days => request(`/api/analytics?days=${days}`),
    settings: () => request('/api/settings'),
    saveSettings: changes => json('PUT', '/api/settings', changes),
    system: () => request('/api/system'),
    runRetention: () => request('/api/system/retention/run', { method: 'POST' }),
    training: () => request('/api/training'),
    startTraining: job => request(`/api/training/${job}`, { method: 'POST' }),
    classifyWaste: dataUri => json('POST', '/api/classify-waste', { image: dataUri }),
    labFeatures: videoId => json('POST', '/api/lab/features', { video_id: videoId }),
    streams: () => request('/api/streams'),
    startStream: body => json('POST', '/api/streams', body),
    stopStream: id => request(`/api/streams/${id}`, { method: 'DELETE' }),
    // Downloads need the session header, so fetch them as a blob and hand the browser a file.
    download: async (path, filename) => {
      const response = await fetch(`${cleanBase(base)}${path}`, { headers: headers() });
      if (!response.ok) throw new ApiError(`HTTP ${response.status}`, response.status);
      const blob = await response.blob();
      if (Platform.OS !== 'web') throw new ApiError('Downloads are available in the web version', 0);
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url; a.download = filename; document.body.appendChild(a); a.click(); a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 5000);
    },
  };
}

export function fileToDataUri(asset) {
  if (asset.uri?.startsWith('data:')) return Promise.resolve(asset.uri);
  const read = blob => new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = () => reject(new Error('Could not read the image'));
    reader.readAsDataURL(blob);
  });
  return asset.file ? read(asset.file) : fetch(asset.uri).then(r => r.blob()).then(read);
}
