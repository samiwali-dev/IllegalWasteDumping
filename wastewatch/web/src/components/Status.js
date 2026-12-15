// Labels and colours for incident statuses, verdicts and interpretations (one place for all screens).
import React from 'react';
import { useI18n } from '../i18n';
import { Chip } from '../ui';

export const STATUS_TONE = { pending: 'info', verified: 'danger', false_positive: 'faint', uncertain: 'warn', resolved: 'ok' };
export const VERDICT_TONE = { littering_candidate: 'danger', uncertain: 'warn', dismissed: 'faint' };
export const STATUSES = ['pending', 'verified', 'false_positive', 'uncertain', 'resolved'];
export const INTERPRETATIONS = ['left_behind', 'object_retrieved', 'pre_existing', 'no_actor_nearby', 'no_object_located', 'unclear'];

export function StatusChip({ status }) {
  const { t } = useI18n();
  return status ? <Chip tone={STATUS_TONE[status] || 'muted'}>{t(`status_${status}`)}</Chip> : null;
}

export function VerdictChip({ verdict, solid }) {
  const { t } = useI18n();
  return verdict ? <Chip tone={VERDICT_TONE[verdict] || 'muted'} solid={solid}>{t(`verdict_${verdict}`)}</Chip> : null;
}

export function InterpretationChip({ value }) {
  const { t } = useI18n();
  return value ? <Chip tone="muted">{t(`interp_${value}`)}</Chip> : null;
}

// Names found only by open-vocabulary prompts (YOLO-World) are not evaluated: say so wherever a name is shown.
export const vocabNote = (source, t) => (source === 'yolo_world' ? ` · ${t('supportOpen')}` : '');

// Littering vs dumping, from the owner-based drop rule (see detect/locator.py).
export function KindChip({ kind }) {
  const { t } = useI18n();
  return kind ? <Chip tone="danger">{t(`kind_${kind}`)}</Chip> : null;
}

export function fmtDate(iso, lang) {
  if (!iso) return '—';
  try {
    return new Date(iso).toLocaleString(lang === 'ar' ? 'ar-SA-u-nu-latn' : 'en-GB', { dateStyle: 'medium', timeStyle: 'short' });
  } catch { return iso; }
}
