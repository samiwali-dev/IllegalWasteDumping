// Video player with a live overlay of the located object's box (from its trajectory) at the current
// time. Web uses the browser <video>; native shows a notice (no video module is installed).
import React, { forwardRef, useImperativeHandle, useRef, useState } from 'react';
import { Platform, View } from 'react-native';
import { useI18n } from '../i18n';
import { T, useTheme } from '../ui';

export function boxAt(trajectory, time, tolerance = 0.25) {
  if (!trajectory?.length || time == null) return null;
  let best = null, gap = Infinity;
  for (const [t, box] of trajectory) {
    const d = Math.abs(t - time);
    if (d < gap) { gap = d; best = box; }
  }
  return gap <= tolerance ? best : null;
}

const VideoPlayer = forwardRef(function VideoPlayer({ src, frameSize, tracks = [], onTime, poster }, ref) {
  const c = useTheme();
  const { t } = useI18n();
  const video = useRef(null);
  const [time, setTime] = useState(0);
  const [failed, setFailed] = useState(false);
  useImperativeHandle(ref, () => ({
    seek: s => { if (video.current) { video.current.currentTime = s; video.current.pause(); } },
    play: () => video.current?.play(),
  }));
  if (!src) return null;
  if (Platform.OS !== 'web') {
    return <View style={{ padding: 16, backgroundColor: c.soft, borderRadius: 4 }}><T size={12.5} tone="muted">{t('videoWebOnly')}</T></View>;
  }
  const [w, h] = frameSize || [16, 9];
  return (
    <View style={{ width: '100%', aspectRatio: w / h, backgroundColor: c.dark, borderRadius: 4, overflow: 'hidden', position: 'relative' }}>
      {failed ? <View style={{ flex: 1, alignItems: 'center', justifyContent: 'center' }}><T tone="#fff" size={12.5}>{t('mediaUnavailable')}</T></View> :
        React.createElement('video', {
          ref: video, src, poster, controls: true, playsInline: true, preload: 'metadata',
          style: { position: 'absolute', inset: 0, width: '100%', height: '100%', objectFit: 'contain', background: '#000' },
          onTimeUpdate: e => { setTime(e.currentTarget.currentTime); onTime?.(e.currentTarget.currentTime); },
          onSeeked: e => { setTime(e.currentTarget.currentTime); onTime?.(e.currentTarget.currentTime); },
          onError: () => setFailed(true),
        })}
      {tracks.map((tr, i) => {
        const b = boxAt(tr.trajectory, time);
        if (!b) return null;
        return (
          <View key={i} pointerEvents="none" style={{ position: 'absolute', borderWidth: 2, borderColor: tr.color || '#FF2D20',
            left: `${(b[0] / w) * 100}%`, top: `${(b[1] / h) * 100}%`, width: `${((b[2] - b[0]) / w) * 100}%`, height: `${((b[3] - b[1]) / h) * 100}%` }}>
            {tr.label ? <View style={{ position: 'absolute', bottom: '100%', left: -2, backgroundColor: tr.color || '#FF2D20', paddingHorizontal: 5, paddingVertical: 1 }}>
              <T tone="#fff" size={10.5} weight="700" numberOfLines={1}>{tr.label}</T></View> : null}
          </View>
        );
      })}
    </View>
  );
});

export default VideoPlayer;
