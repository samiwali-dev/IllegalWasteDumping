"""Environmental analytics computed from stored incidents only (no simulated data).

Hotspots and zone comparisons use the incident's source name / zone. There is no GPS data in
the platform, so maps are not drawn; a zone is whatever the operator names a camera or upload.

Cleaning priority (documented, transparent rule): for each zone over the period,
  priority = verified + 0.5 * pending + 0.25 * uncertain   (false positives count 0)
weighted by recency (incidents in the last 24 h count double). It ranks where staff should look
first; it is not a measured cleanliness index.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone

from wastewatch import db

WEIGHTS = {"verified": 1.0, "pending": 0.5, "uncertain": 0.25, "resolved": 0.5, "false_positive": 0.0}


def summary(days: int = 30) -> dict:
    since = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat(timespec="seconds")
    rows = db.query("SELECT id, detected_at, status, item_id, item_name_en, item_name_ar, bin, source_name, zone, origin, "
                    "interpretation, confidence, duplicate_of FROM incidents WHERE detected_at >= ? ORDER BY detected_at", (since,))
    unique = [r for r in rows if not r["duplicate_of"]]
    status = Counter(r["status"] for r in unique)
    by_day, by_hour, by_week = Counter(), Counter(), Counter()
    for r in unique:
        dt = datetime.fromisoformat(r["detected_at"])
        by_day[dt.date().isoformat()] += 1
        by_hour[dt.hour] += 1
        by_week[f"{dt.isocalendar().year}-W{dt.isocalendar().week:02d}"] += 1
    counted = [r for r in unique if r["status"] != "false_positive"]
    items = Counter((r["item_id"] or "unidentified") for r in counted)
    names = {r["item_id"] or "unidentified": (r["item_name_en"] or "Unidentified object", r["item_name_ar"] or "جسم غير محدد")
             for r in counted}
    bins = Counter((r["bin"] or "review") for r in counted)
    zones = defaultdict(lambda: Counter())
    recent_cut = datetime.now(timezone.utc) - timedelta(hours=24)
    priority = defaultdict(float)
    for r in unique:
        z = r["zone"] or r["source_name"] or "Unassigned"
        zones[z][r["status"]] += 1
        w = WEIGHTS.get(r["status"], 0) * (2.0 if datetime.fromisoformat(r["detected_at"]) >= recent_cut else 1.0)
        priority[z] += w
    reviewed = status.get("verified", 0) + status.get("false_positive", 0)
    return dict(
        period_days=days, data="stored incidents (real analyses only)",
        totals=dict(detected=len(unique), duplicates=len(rows) - len(unique), verified=status.get("verified", 0),
                    false_positive=status.get("false_positive", 0), pending=status.get("pending", 0),
                    uncertain=status.get("uncertain", 0), resolved=status.get("resolved", 0),
                    review_precision=round(status.get("verified", 0) / reviewed, 3) if reviewed else None),
        by_day=[dict(date=d, count=by_day[d]) for d in sorted(by_day)],
        by_week=[dict(week=w, count=by_week[w]) for w in sorted(by_week)],
        by_hour=[dict(hour=h, count=by_hour.get(h, 0)) for h in range(24)],
        items=[dict(item_id=k, name_en=names[k][0], name_ar=names[k][1], count=v) for k, v in items.most_common()],
        bins=[dict(bin=k, count=v) for k, v in bins.most_common()],
        interpretations=dict(Counter(r["interpretation"] for r in unique)),
        zones=[dict(zone=z, total=sum(c.values()), **dict(c), priority=round(priority[z], 2))
               for z, c in sorted(zones.items(), key=lambda kv: -priority[kv[0]])],
        priority_rule="verified + 0.5*pending + 0.25*uncertain (+0.5*resolved), x2 if in the last 24 h",
        peak_hour=max(by_hour, key=by_hour.get) if by_hour else None)
