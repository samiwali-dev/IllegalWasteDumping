// Small chart set. Line/area charts use SVG on web; on native they fall back to View-based bars,
// which carry the same numbers. Every chart takes real data only; empty data renders nothing.
import React from 'react';
import { Platform, View } from 'react-native';
import { svg, T, useTheme } from '../ui';

// Columns over a category axis (counts per day, hour, ...). Works on every platform.
export function Columns({ data, height = 140, tone = 'brand', labelEvery = 1, format = v => v, ariaLabel }) {
  const c = useTheme();
  if (!data?.length) return null;
  const max = Math.max(1, ...data.map(d => d.value));
  return (
    <View accessibilityLabel={ariaLabel} style={{ gap: 4 }}>
      <View style={{ height, flexDirection: 'row', alignItems: 'flex-end', gap: 2, direction: 'ltr' }}>
        {data.map((d, i) => (
          <View key={i} style={{ flex: 1, height: '100%', justifyContent: 'flex-end' }} accessibilityLabel={`${d.label}: ${format(d.value)}`}>
            <View style={{ height: `${(d.value / max) * 100}%`, minHeight: d.value ? 2 : 0, backgroundColor: d.color || c[tone], borderTopLeftRadius: 2, borderTopRightRadius: 2 }} />
          </View>
        ))}
      </View>
      <View style={{ flexDirection: 'row', gap: 2, direction: 'ltr' }}>
        {data.map((d, i) => (
          <T key={i} size={9.5} tone="faint" numberOfLines={1} style={{ flex: 1, textAlign: 'center' }}>{i % labelEvery === 0 ? d.label : ''}</T>
        ))}
      </View>
    </View>
  );
}

// x/y line for curves (ROC, PR, training history). series: [{points: [[x, y]...], color, label, dashed}]
export function LineChart({ series, xDomain = [0, 1], yDomain = [0, 1], height = 220, xLabel, yLabel, diagonal, ariaLabel }) {
  const c = useTheme();
  if (Platform.OS !== 'web' || !series?.some(s => s.points?.length)) return null;
  const W = 420, H = 260, L = 40, B = 30, R = 10, Tp = 10;
  const sx = x => L + ((x - xDomain[0]) / (xDomain[1] - xDomain[0] || 1)) * (W - L - R);
  const sy = y => H - B - ((y - yDomain[0]) / (yDomain[1] - yDomain[0] || 1)) * (H - B - Tp);
  const ticks = n => Array.from({ length: n + 1 }, (_, i) => i / n);
  const fmt = v => (Math.abs(v) >= 100 ? v.toFixed(0) : Math.abs(v) >= 10 ? v.toFixed(0) : v.toFixed(Math.abs(v) < 1 ? 2 : 1));
  return (
    <View style={{ gap: 6 }}>
      {svg('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': ariaLabel, style: { width: '100%', height: 'auto', maxHeight: height + 60, direction: 'ltr' } },
        ...ticks(4).map((f, i) => svg('g', { key: `g${i}` },
          svg('line', { x1: L, x2: W - R, y1: sy(yDomain[0] + f * (yDomain[1] - yDomain[0])), y2: sy(yDomain[0] + f * (yDomain[1] - yDomain[0])), stroke: c.line, strokeWidth: 1 }),
          svg('text', { x: L - 6, y: sy(yDomain[0] + f * (yDomain[1] - yDomain[0])) + 4, fill: c.faint, fontSize: 10, textAnchor: 'end' }, fmt(yDomain[0] + f * (yDomain[1] - yDomain[0]))),
          svg('text', { x: sx(xDomain[0] + f * (xDomain[1] - xDomain[0])), y: H - B + 16, fill: c.faint, fontSize: 10, textAnchor: 'middle' }, fmt(xDomain[0] + f * (xDomain[1] - xDomain[0]))))),
        diagonal ? svg('line', { x1: sx(xDomain[0]), y1: sy(yDomain[0]), x2: sx(xDomain[1]), y2: sy(yDomain[1]), stroke: c.lineStrong, strokeDasharray: '4 4' }) : null,
        ...series.filter(s => s.points?.length).map((s, i) => svg('polyline', {
          key: `s${i}`, fill: 'none', stroke: s.color, strokeWidth: 2, strokeDasharray: s.dashed ? '5 4' : undefined, strokeLinejoin: 'round',
          points: s.points.map(([x, y]) => `${sx(x).toFixed(1)},${sy(y).toFixed(1)}`).join(' '),
        })),
        xLabel ? svg('text', { x: (L + W - R) / 2, y: H - 2, fill: c.muted, fontSize: 11, textAnchor: 'middle' }, xLabel) : null,
        yLabel ? svg('text', { x: 12, y: (H - B) / 2, fill: c.muted, fontSize: 11, textAnchor: 'middle', transform: `rotate(-90 12 ${(H - B) / 2})` }, yLabel) : null,
      )}
      <Legend items={series.filter(s => s.label).map(s => [s.label, s.color])} />
    </View>
  );
}

export function Legend({ items }) {
  if (!items?.length) return null;
  return (
    <View style={{ flexDirection: 'row', flexWrap: 'wrap', gap: 14 }}>
      {items.map(([label, color]) => (
        <View key={label} style={{ flexDirection: 'row', alignItems: 'center', gap: 6 }}>
          <View style={{ width: 10, height: 10, borderRadius: 2, backgroundColor: color }} />
          <T size={12} tone="muted">{label}</T>
        </View>
      ))}
    </View>
  );
}

// Heat grid (motion per region, confusion matrix). values: 2-D array; works on every platform.
export function Heat({ values, max, cell = 34, format = v => v.toFixed(2), rowLabels, colLabels, color = [15, 110, 86] }) {
  const c = useTheme();
  if (!values?.length) return null;
  const top = max ?? Math.max(1e-9, ...values.flat());
  return (
    <View style={{ gap: 2, direction: 'ltr', alignSelf: 'flex-start' }}>
      {colLabels ? (
        <View style={{ flexDirection: 'row', gap: 2, marginStart: rowLabels ? 70 : 0 }}>
          {colLabels.map(l => <T key={l} size={10.5} tone="muted" style={{ width: cell, textAlign: 'center' }}>{l}</T>)}
        </View>
      ) : null}
      {values.map((row, i) => (
        <View key={i} style={{ flexDirection: 'row', gap: 2, alignItems: 'center' }}>
          {rowLabels ? <T size={10.5} tone="muted" style={{ width: 68 }} numberOfLines={1}>{rowLabels[i]}</T> : null}
          {row.map((v, j) => {
            const a = Math.max(0.05, Math.min(1, v / top));
            return (
              <View key={j} style={{ width: cell, height: cell, borderRadius: 3, alignItems: 'center', justifyContent: 'center', backgroundColor: `rgba(${color.join(',')},${a})` }}>
                <T size={9.5} tone={a > 0.55 ? '#fff' : c.text}>{format(v)}</T>
              </View>
            );
          })}
        </View>
      ))}
    </View>
  );
}

// 2-D scatter with a background decision field (AI Lab projection). Web only.
export function Scatter({ points, field, highlight, colors, height = 300, ariaLabel }) {
  const c = useTheme();
  if (Platform.OS !== 'web' || !points?.length) return null;
  const xs = field ? field.x : points.map(p => p.x), ys = field ? field.y : points.map(p => p.y);
  const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
  const W = 420, H = 320;
  const sx = x => ((x - x0) / (x1 - x0 || 1)) * W, sy = y => H - ((y - y0) / (y1 - y0 || 1)) * H;
  const cells = [];
  if (field) {
    const cw = W / (field.x.length - 1), ch = H / (field.y.length - 1);
    field.decision.forEach((row, i) => row.forEach((d, j) => {
      cells.push(svg('rect', { key: `c${i}-${j}`, x: sx(field.x[j]) - cw / 2, y: sy(field.y[i]) - ch / 2, width: cw + 0.5, height: ch + 0.5,
        fill: d >= 0 ? colors[1] : colors[0], opacity: Math.min(0.28, 0.06 + Math.abs(d) * 0.12) }));
    }));
  }
  return svg('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': ariaLabel, style: { width: '100%', height: 'auto', maxHeight: height, direction: 'ltr', background: c.raised, borderRadius: 6 } },
    ...cells,
    ...points.map((p, i) => svg('circle', { key: `p${i}`, cx: sx(p.x), cy: sy(p.y), r: 4, fill: colors[p.label], stroke: '#fff', strokeWidth: 1 })),
    highlight ? svg('circle', { cx: sx(highlight.x), cy: sy(highlight.y), r: 9, fill: 'none', stroke: c.text, strokeWidth: 2.5 }) : null,
  );
}
