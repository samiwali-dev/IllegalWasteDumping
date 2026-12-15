// Littering score of each 3 s window across the whole video, with the threshold, detected event
// spans and a playhead. Clicking the chart seeks the player (web).
import React from 'react';
import { Platform, Pressable, View } from 'react-native';
import { useI18n } from '../i18n';
import { svg, T, useTheme } from '../ui';

export function timelineGeometry(points, duration, width = 600, height = 120) {
  const end = Math.max(duration || 0, points.length ? points[points.length - 1].t : 0, 0.001);
  const bar = Math.max(2, width / Math.max(points.length, 1) - 1);
  return points.map(p => ({ x: (p.t / end) * width - bar / 2, w: bar, h: Math.max(1, p.score * height), y: height - Math.max(1, p.score * height), score: p.score }));
}

export default function Timeline({ points = [], duration, threshold, events = [], playhead, onSeek, label }) {
  const c = useTheme();
  const { t } = useI18n();
  if (!points.length) return null;
  const end = Math.max(duration || 0, points[points.length - 1].t, 0.001);
  if (Platform.OS !== 'web') {
    // Native: one row per event instead of the chart.
    return (
      <View style={{ gap: 4 }}>
        {events.map((e, i) => <T key={i} size={12.5}>{`${e.start.toFixed(1)}–${e.end.toFixed(1)} s · ${t('peak')} ${e.peak_time.toFixed(1)} s`}</T>)}
      </View>
    );
  }
  const W = 800, H = 120;
  const bars = timelineGeometry(points, end, W, H);
  const seek = ev => {
    if (!onSeek) return;
    const rect = ev.currentTarget.getBoundingClientRect();
    onSeek(Math.max(0, Math.min(end, ((ev.clientX - rect.left) / rect.width) * end)));
  };
  return (
    <View style={{ gap: 6 }}>
      <Pressable onPress={seek} accessibilityRole="adjustable" accessibilityLabel={label} style={{ cursor: onSeek ? 'pointer' : 'default' }}>
        {svg('svg', { viewBox: `0 0 ${W} ${H + 4}`, preserveAspectRatio: 'none', style: { width: '100%', height: 130, direction: 'ltr', display: 'block' }, role: 'img', 'aria-label': label },
          ...events.map((e, i) => svg('rect', { key: `e${i}`, x: (e.start / end) * W, y: 0, width: Math.max(2, ((e.end - e.start) / end) * W), height: H,
            fill: e.verdict === 'littering_candidate' ? c.danger : e.verdict === 'uncertain' ? c.warn : c.faint, opacity: 0.12 })),
          ...bars.map((b, i) => svg('rect', { key: i, x: b.x, y: b.y, width: b.w, height: b.h, rx: 1, fill: b.score >= (threshold ?? 0.5) ? c.danger : c.lineStrong })),
          threshold != null ? svg('line', { x1: 0, x2: W, y1: H - threshold * H, y2: H - threshold * H, stroke: c.warn, strokeDasharray: '6 5', strokeWidth: 1.2 }) : null,
          playhead != null ? svg('line', { x1: (playhead / end) * W, x2: (playhead / end) * W, y1: 0, y2: H + 4, stroke: c.brand, strokeWidth: 2.5 }) : null,
        )}
      </Pressable>
      <View style={{ flexDirection: 'row', justifyContent: 'space-between', direction: 'ltr' }}>
        <T size={11} tone="faint">0 s</T>
        <T size={11} tone="faint">{`${(end / 2).toFixed(1)} s`}</T>
        <T size={11} tone="faint">{`${end.toFixed(1)} s`}</T>
      </View>
    </View>
  );
}
