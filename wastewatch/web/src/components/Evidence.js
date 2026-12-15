// Evidence frame with the located object circled; the label is drawn by the client so Arabic renders.
import React, { useState } from 'react';
import { Image, Platform, View } from 'react-native';
import { localName, useI18n } from '../i18n';
import { svg, T, useTheme } from '../ui';

export function circleFor(box, frameW) {
  const [x1, y1, x2, y2] = box;
  return { cx: (x1 + x2) / 2, cy: (y1 + y2) / 2, r: Math.min(Math.max(x2 - x1, y2 - y1) * 0.9 + 18, 0.15 * frameW) };
}

export default function Evidence({ uri, box, frameSize, what, caption, contain = true }) {
  const c = useTheme();
  const { lang, t } = useI18n();
  const [w, h] = frameSize || [16, 9];
  const [failed, setFailed] = useState(false);
  const binName = what ? localName(what, lang, 'bin') : '';
  const label = what ? `${localName(what, lang)}${binName ? ` · ${binName}` : ''}` : '';
  const ring = box ? circleFor(box, w) : null;
  return (
    <View>
      <View style={{ width: '100%', aspectRatio: w / h, backgroundColor: c.dark, position: 'relative', overflow: 'hidden', borderRadius: 4 }}>
        {uri && !failed ? <Image source={{ uri }} style={{ position: 'absolute', top: 0, left: 0, right: 0, bottom: 0 }} resizeMode={contain ? 'contain' : 'cover'} onError={() => setFailed(true)} accessibilityLabel={caption || t('evidence')} /> : null}
        {failed ? <View style={{ flex: 1, alignItems: 'center', justifyContent: 'center' }}><T tone="#fff" size={12}>{t('mediaUnavailable')}</T></View> : null}
        {ring && Platform.OS === 'web' ? svg('svg', { viewBox: `0 0 ${w} ${h}`, style: { position: 'absolute', inset: 0, width: '100%', height: '100%' }, 'aria-hidden': true },
          svg('circle', { cx: ring.cx, cy: ring.cy, r: ring.r, fill: 'none', stroke: '#FF2D20', strokeWidth: Math.max(4, w / 300) }),
          svg('rect', { x: box[0], y: box[1], width: box[2] - box[0], height: box[3] - box[1], fill: 'none', stroke: what?.bin_color || '#FF2D20', strokeWidth: Math.max(2, w / 600) }),
        ) : null}
        {ring && label ? (
          <View pointerEvents="none" style={{ position: 'absolute', paddingHorizontal: 8, paddingVertical: 3, borderRadius: 4, maxWidth: '60%',
            left: `${Math.min(70, Math.max(0, (ring.cx - ring.r) / w * 100))}%`, top: `${Math.max(0, (ring.cy - ring.r) / h * 100 - 8)}%`, backgroundColor: what?.bin_color || '#DC2626' }}>
            <T tone="#fff" size={12} weight="700" numberOfLines={1}>{label}</T>
          </View>
        ) : null}
      </View>
      {caption ? <T tone="muted" size={12} style={{ paddingTop: 6 }}>{caption}</T> : null}
    </View>
  );
}
