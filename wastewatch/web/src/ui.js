// WasteWatch design system: tokens (light / dark), layout primitives and components.
// Look: a calm near-black (or paper-white) canvas with a faint dot grid, a floating pill navigation bar,
// large centred page titles, soft 24 px cards with hairline borders that light up around the pointer
// (web), small square icon tiles, tile-style numbers and pill controls. Colour: one mint/emerald accent
// (environment) with a lime edge for the pointer glow; amber = uncertain, coral = needs attention.
import React, { createContext, useContext } from 'react';
import { ActivityIndicator, Platform, Pressable, StyleSheet, Switch, Text, TextInput, View, useWindowDimensions } from 'react-native';

const LIGHT = {
  mode: 'light', bg: '#F5F6F4', card: '#FFFFFF', raised: '#F0F2EF', line: '#E2E5E1', lineStrong: '#CBD0CA',
  text: '#0F1412', muted: '#56605B', faint: '#89918D', soft: '#ECEFEB',
  brand: '#0E7A5F', brandInk: '#08523F', brandSoft: '#DDF1E8', onBrand: '#FFFFFF',
  primary: '#0F1412', onPrimary: '#FFFFFF', glowA: '#10B981', glowB: '#84CC16', dot: 'rgba(15,20,18,0.07)',
  bar: 'rgba(255,255,255,0.78)', barEnd: 'rgba(245,247,244,0.78)',
  sand: '#C8A96A', sandSoft: '#F5EEDC', info: '#2563EB', ok: '#15803D', okSoft: '#E4F4E8',
  warn: '#B7791F', warnSoft: '#FBF1DC', danger: '#C2410C', dangerSoft: '#FCE9E1', dark: '#0E1714', focus: '#10B981',
};
const DARK = {
  mode: 'dark', bg: '#0A0C0B', card: '#0E1110', raised: '#151917', line: '#232826', lineStrong: '#343B38',
  text: '#F1F4F2', muted: '#B3BBB7', faint: '#7A837F', soft: '#171B19',
  brand: '#4ADE9B', brandInk: '#A7F3CF', brandSoft: '#11281F', onBrand: '#04110B',
  primary: '#C8F5DD', onPrimary: '#04110B', glowA: '#34D399', glowB: '#A3E635', dot: 'rgba(255,255,255,0.06)',
  bar: 'rgba(20,24,22,0.75)', barEnd: 'rgba(31,36,33,0.75)',
  sand: '#D9BE84', sandSoft: '#2A2416', info: '#6EA8FF', ok: '#4ADE80', okSoft: '#11291A',
  warn: '#F2B84B', warnSoft: '#2D2310', danger: '#FB7A4B', dangerSoft: '#341A10', dark: '#050908', focus: '#34D399',
};
export const THEMES = { light: LIGHT, dark: DARK };
export const ThemeContext = createContext(LIGHT);
export const useTheme = () => useContext(ThemeContext);
// Static palette kept for older components that import C directly.
export const C = LIGHT;

export const FONT = Platform.select({ web: '"Segoe UI Variable Display", "Segoe UI", Inter, "Noto Sans Arabic", Tahoma, system-ui, sans-serif', default: undefined });
export const MONO = Platform.select({ web: '"JetBrains Mono", Consolas, "Courier New", monospace', default: 'monospace' });
export const space = { xs: 4, sm: 8, md: 12, lg: 16, xl: 24, xxl: 32 };
export const radius = 12;     // controls
export const cardRadius = 24; // cards and panels

export const pct = v => (v == null ? '—' : `${(v * 100).toFixed(1)}%`);
export const num = (v, d = 3) => (v == null || Number.isNaN(v) ? '—' : Number(v).toFixed(d));
export const secs = (v, unit = 's') => (v == null ? '—' : `${Number(v).toFixed(1)} ${unit}`);

// SVG only on web (react-native-web renders DOM elements); native screens show View-based fallbacks.
export function svg(tag, props, ...children) {
  if (Platform.OS !== 'web') return null;
  return React.createElement(tag, props, ...children);
}

// ------------------------------------------------------------------ text
export function T({ children, style, tone, size = 14, weight, mono, numberOfLines, selectable }) {
  const c = useTheme();
  return (
    <Text numberOfLines={numberOfLines} selectable={selectable}
      style={[{ color: tone ? c[tone] || tone : c.text, fontSize: size, lineHeight: Math.round(size * 1.5), fontFamily: mono ? MONO : FONT },
        weight && { fontWeight: weight }, mono && { fontVariant: ['tabular-nums'] }, style]}>
      {children}
    </Text>
  );
}
export const Muted = p => <T tone="muted" size={12.5} {...p} />;
export const H1 = p => <T size={44} weight="700" style={{ letterSpacing: -0.8, lineHeight: 52 }} {...p} />;
export const H2 = p => <T size={26} weight="700" style={{ letterSpacing: -0.3, lineHeight: 34 }} {...p} />;
export const H3 = p => <T size={17} weight="600" style={{ lineHeight: 24 }} {...p} />;
export function Eyebrow({ children, tone = 'muted' }) {
  return <T tone={tone} size={12} weight="600" style={{ letterSpacing: 2.4, textTransform: 'uppercase' }}>{children}</T>;
}

// A small square tile holding a glyph, placed at the top of a card.
export function IconTile({ children, size = 36 }) {
  const c = useTheme();
  return (
    <View style={{ width: size, height: size, borderRadius: 10, borderWidth: 1, borderColor: c.line, backgroundColor: c.mode === 'dark' ? 'rgba(255,255,255,0.05)' : 'rgba(15,20,18,0.04)', alignItems: 'center', justifyContent: 'center' }}>
      {typeof children === 'string' ? <T size={size * 0.45} style={{ lineHeight: size * 0.6 }}>{children}</T> : children}
    </View>
  );
}

// Thin wavy rule between sections (web; a plain hairline elsewhere).
export function Wave({ style }) {
  const c = useTheme();
  if (Platform.OS !== 'web') return <View style={[{ height: 1, backgroundColor: c.line, marginVertical: 24 }, style]} />;
  const d = Array.from({ length: 60 }, (_, i) => `q 10 ${i % 2 ? 8 : -8} 20 0`).join(' ');
  return (
    <View style={[{ height: 18, marginVertical: 22, overflow: 'hidden', opacity: 0.9 }, style]} aria-hidden>
      {React.createElement('svg', { width: '100%', height: 18, viewBox: '0 0 1200 18', preserveAspectRatio: 'none' },
        React.createElement('path', { d: `M0 9 ${d}`, fill: 'none', stroke: c.lineStrong, strokeWidth: 1.2, vectorEffect: 'non-scaling-stroke' }))}
    </View>
  );
}

// ------------------------------------------------------------------ layout
export function Row({ children, gap = 10, wrap = true, align = 'center', justify, style }) {
  return <View style={[{ flexDirection: 'row', alignItems: align, gap, flexWrap: wrap ? 'wrap' : 'nowrap' }, justify && { justifyContent: justify }, style]}>{children}</View>;
}
export function Col({ children, gap = 12, style }) {
  return <View style={[{ gap }, style]}>{children}</View>;
}
export function Grid({ children, min = 260, gap = 16, style }) {
  return <View style={[{ flexDirection: 'row', flexWrap: 'wrap', gap }, style]}>{React.Children.map(children, ch => ch && <View style={{ flexGrow: 1, flexBasis: min, minWidth: 0 }}>{ch}</View>)}</View>;
}
export function Divider() {
  const c = useTheme();
  return <View style={{ height: 1, backgroundColor: c.line, marginVertical: 4 }} />;
}

// `dataSet.glow` lets the web stylesheet (App.js) draw the pointer-following border light.
export function Card({ title, subtitle, right, children, style, pad = true, tone, icon }) {
  const c = useTheme();
  return (
    <View dataSet={tone ? undefined : { glow: '1' }}
      style={[{ backgroundColor: tone ? c[tone] : c.card, borderWidth: 1, borderColor: c.line, borderRadius: cardRadius, overflow: 'hidden' }, style]}>
      {(title || right || icon) ? (
        <View style={{ paddingHorizontal: 22, paddingTop: 20, paddingBottom: 12, gap: 14 }}>
          {icon ? <IconTile>{icon}</IconTile> : null}
          <View style={{ flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center', gap: 12, flexWrap: 'wrap' }}>
            <View style={{ flexShrink: 1, gap: 4 }}>
              {title ? <H3>{title}</H3> : null}
              {subtitle ? <Muted>{subtitle}</Muted> : null}
            </View>
            {right}
          </View>
        </View>
      ) : null}
      {pad ? <View style={{ paddingHorizontal: 22, paddingBottom: 22, paddingTop: (title || icon) ? 0 : 22, gap: 12 }}>{children}</View> : children}
    </View>
  );
}

// Centred page title, like a landing hero: small spaced label, large title, muted line, actions.
export function PageHead({ eyebrow, title, subtitle, right }) {
  const narrow = useWindowDimensions().width < 600;
  return (
    <View style={{ alignItems: 'center', gap: 12, marginTop: narrow ? 6 : 18, marginBottom: 8 }}>
      {eyebrow ? <Eyebrow>{eyebrow}</Eyebrow> : null}
      <H1 style={[{ textAlign: 'center', maxWidth: 900 }, narrow && { fontSize: 30, lineHeight: 38, letterSpacing: -0.4 }]}>{title}</H1>
      {subtitle ? <T tone="muted" size={narrow ? 14.5 : 16} style={{ textAlign: 'center', maxWidth: 720, lineHeight: 25 }}>{subtitle}</T> : null}
      {right ? <View style={{ marginTop: 8 }}>{right}</View> : null}
      <Wave style={{ alignSelf: 'stretch', marginBottom: 14 }} />
    </View>
  );
}

// ------------------------------------------------------------------ controls
export function Button({ children, onPress, primary, danger, ghost, disabled, busy, small, icon, accessibilityLabel }) {
  const c = useTheme();
  const bg = primary ? c.primary : danger ? c.danger : 'transparent';
  const fg = primary ? c.onPrimary : danger ? '#fff' : c.text;
  return (
    <Pressable accessibilityRole="button" accessibilityLabel={accessibilityLabel} onPress={onPress} disabled={disabled || busy}
      style={({ hovered, pressed }) => [{
        flexDirection: 'row', alignItems: 'center', justifyContent: 'center', gap: 8, borderRadius: radius,
        paddingHorizontal: small ? 12 : 22, paddingVertical: small ? 6 : 10, borderWidth: 1,
        borderColor: primary ? c.primary : danger ? c.danger : ghost ? 'transparent' : c.line, backgroundColor: bg,
      }, hovered && !disabled && { opacity: 0.9, backgroundColor: primary || danger ? bg : c.soft }, pressed && { transform: [{ scale: 0.98 }] },
      (disabled || busy) && { opacity: 0.5 }]}>
      {busy ? <ActivityIndicator size="small" color={fg} /> : icon ? <T tone={fg} size={small ? 13 : 14}>{icon}</T> : null}
      <T tone={fg} size={small ? 12.5 : 13.5} weight="600">{children}</T>
    </Pressable>
  );
}

export function Segmented({ value, onChange, options, small }) {
  const c = useTheme();
  return (
    <View accessibilityRole="radiogroup" style={{ flexDirection: 'row', flexWrap: 'wrap', gap: 4, padding: 4, borderWidth: 1, borderColor: c.line, borderRadius: 16, backgroundColor: c.card, alignSelf: 'flex-start' }}>
      {options.map(([k, label]) => (
        <Pressable key={k} accessibilityRole="radio" accessibilityState={{ checked: value === k }} onPress={() => onChange(k)}
          style={({ hovered }) => [{ paddingHorizontal: small ? 10 : 14, paddingVertical: small ? 5 : 8, borderRadius: 11, backgroundColor: value === k ? c.raised : hovered ? c.soft : 'transparent' },
            value === k && { borderWidth: 1, borderColor: c.lineStrong }, value !== k && { borderWidth: 1, borderColor: 'transparent' }]}>
          <T size={small ? 12 : 13} weight={value === k ? '700' : '500'} tone={value === k ? 'text' : 'muted'}>{label}</T>
        </Pressable>
      ))}
    </View>
  );
}

export function Field({ label, value, onChangeText, placeholder, secure, hint, error, keyboardType, multiline, onSubmitEditing, autoFocus }) {
  const c = useTheme();
  return (
    <View style={{ gap: 5 }}>
      {label ? <T size={12.5} weight="600">{label}</T> : null}
      <TextInput value={value == null ? '' : String(value)} onChangeText={onChangeText} placeholder={placeholder} placeholderTextColor={c.faint}
        secureTextEntry={secure} keyboardType={keyboardType} multiline={multiline} onSubmitEditing={onSubmitEditing} autoFocus={autoFocus}
        autoCapitalize="none" accessibilityLabel={label}
        style={{ borderWidth: 1, borderColor: error ? c.danger : c.line, borderRadius: radius, paddingHorizontal: 14, paddingVertical: 10,
          color: c.text, backgroundColor: c.raised, fontSize: 14, fontFamily: FONT, minHeight: multiline ? 72 : undefined, textAlignVertical: multiline ? 'top' : 'center' }} />
      {error ? <T tone="danger" size={12}>{error}</T> : hint ? <Muted>{hint}</Muted> : null}
    </View>
  );
}

export function Toggle({ label, value, onChange, hint }) {
  const c = useTheme();
  return (
    <Row justify="space-between" wrap={false} style={{ paddingVertical: 4 }}>
      <View style={{ flexShrink: 1, gap: 2 }}>
        <T size={13.5} weight="600">{label}</T>
        {hint ? <Muted>{hint}</Muted> : null}
      </View>
      <Switch value={!!value} onValueChange={onChange} trackColor={{ true: c.brand, false: c.lineStrong }} accessibilityLabel={label} />
    </Row>
  );
}

// ------------------------------------------------------------------ data display
export function Chip({ children, tone = 'muted', solid, color }) {
  const c = useTheme();
  const fg = color || c[tone] || tone;
  return (
    <Text style={{ alignSelf: 'flex-start', overflow: 'hidden', borderRadius: 999, paddingHorizontal: 10, paddingVertical: 3, fontSize: 11.5, fontWeight: '700',
      fontFamily: FONT, color: solid ? '#fff' : fg, backgroundColor: solid ? fg : `${fg}1F`, borderWidth: solid ? 0 : 1, borderColor: `${fg}55` }}>{children}</Text>
  );
}

export function Stat({ value, label, tone, hint, big }) {
  const c = useTheme();
  return (
    <View style={{ flexGrow: 1, flexBasis: big ? 160 : 110, paddingVertical: big ? 18 : 12, paddingHorizontal: 14, borderRadius: 16, backgroundColor: c.raised, borderWidth: 1, borderColor: c.line, gap: 2, alignItems: 'center' }}>
      <T size={big ? 34 : 22} weight="700" tone={tone} mono style={{ lineHeight: big ? 40 : 28, textAlign: 'center' }}>{value}</T>
      <T size={12.5} tone="muted" style={{ textAlign: 'center' }}>{label}</T>
      {hint ? <T size={11} tone="faint" style={{ textAlign: 'center' }}>{hint}</T> : null}
    </View>
  );
}

export function Progress({ value, tone = 'brand', height = 8 }) {
  const c = useTheme();
  return (
    <View style={{ height, backgroundColor: c.soft, borderRadius: height, overflow: 'hidden' }} accessibilityRole="progressbar"
      accessibilityValue={{ min: 0, max: 100, now: Math.round((value || 0) * 100) }}>
      <View style={{ width: `${Math.max(0, Math.min(1, value || 0)) * 100}%`, height: '100%', backgroundColor: c[tone] || tone }} />
    </View>
  );
}

export function Notice({ tone = 'info', title, children }) {
  const c = useTheme();
  const soft = { info: c.brandSoft, warn: c.warnSoft, danger: c.dangerSoft, ok: c.okSoft }[tone] || c.soft;
  const fg = { info: c.brand, warn: c.warn, danger: c.danger, ok: c.ok }[tone] || c.text;
  return (
    <View style={{ backgroundColor: soft, borderWidth: 1, borderColor: `${fg}40`, borderRadius: 16, paddingVertical: 12, paddingHorizontal: 16, gap: 4 }}>
      {title ? <T weight="700" size={13.5} tone={fg}>{title}</T> : null}
      {typeof children === 'string' ? <T size={13}>{children}</T> : children}
    </View>
  );
}

export function Empty({ title, children, action }) {
  const c = useTheme();
  return (
    <View style={{ alignItems: 'center', justifyContent: 'center', padding: 28, gap: 8, borderWidth: 1, borderStyle: 'dashed', borderColor: c.lineStrong, borderRadius: 18 }}>
      <T weight="700">{title}</T>
      {children ? <Muted style={{ textAlign: 'center', maxWidth: 460 }}>{children}</Muted> : null}
      {action}
    </View>
  );
}

export function Skeleton({ height = 14, width = '100%', style }) {
  const c = useTheme();
  return <View style={[{ height, width, borderRadius: 4, backgroundColor: c.soft }, style]} />;
}

export function Loading({ label }) {
  return <Row gap={8}><ActivityIndicator /><Muted>{label}</Muted></Row>;
}

export function ErrorText({ children }) {
  return children ? <T tone="danger" size={13}>{children}</T> : null;
}

export function KV({ k, v, mono }) {
  return (
    <Row justify="space-between" wrap={false} gap={12} style={{ paddingVertical: 3 }}>
      <Muted>{k}</Muted>
      <T size={13} mono={mono} style={{ flexShrink: 1, textAlign: 'right' }}>{v}</T>
    </Row>
  );
}

// Horizontal bars that work on web and native (no SVG needed).
export function Bars({ rows, max, format = v => v, tone = 'brand', labelWidth = 130 }) {
  const c = useTheme();
  const top = max ?? Math.max(1e-9, ...rows.map(r => r.value));
  return (
    <View style={{ gap: 7 }}>
      {rows.map((r, i) => (
        <View key={i} style={{ flexDirection: 'row', alignItems: 'center', gap: 10 }}>
          <T size={12.5} numberOfLines={1} style={{ width: labelWidth }}>{r.label}</T>
          <View style={{ flex: 1, height: 12, backgroundColor: c.soft, borderRadius: 3, overflow: 'hidden' }}>
            <View style={{ width: `${Math.max(0, r.value / top) * 100}%`, height: '100%', backgroundColor: r.color || c[tone] || tone }} />
          </View>
          <T size={12} mono style={{ width: 64, textAlign: 'right' }}>{format(r.value)}</T>
        </View>
      ))}
    </View>
  );
}

// Legacy style object used by components written before the design system.
export const s = StyleSheet.create({
  inner: { paddingHorizontal: 16, paddingBottom: 16, gap: 12 },
  muted: { color: LIGHT.muted, fontSize: 12, lineHeight: 18 },
  text: { color: LIGHT.text, fontSize: 14, lineHeight: 21 },
  row: { flexDirection: 'row', alignItems: 'center', gap: 10, flexWrap: 'wrap' },
  columns: { flexDirection: 'row', gap: 20, alignItems: 'flex-start' },
  stack: { flexDirection: 'column', alignItems: 'stretch' },
  error: { color: LIGHT.danger, fontSize: 12, lineHeight: 18 },
});
