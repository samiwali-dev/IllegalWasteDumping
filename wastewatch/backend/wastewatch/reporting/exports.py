"""CSV / JSON / PDF exports built from stored data only.

PDFs are drawn with matplotlib (already a dependency; no extra PDF library). They are in English:
matplotlib cannot shape Arabic script correctly, and a broken Arabic PDF would be worse than none.
The website shows the same data in Arabic.
"""
from __future__ import annotations

import csv
import io
import json
import textwrap
from datetime import datetime, timezone

from wastewatch import config, db

INCIDENT_COLUMNS = ["id", "detected_at", "status", "origin", "source_name", "zone", "video_time", "start_time", "end_time",
                    "interpretation", "confidence", "action_score", "item_id", "item_name_en", "bin", "item_confidence",
                    "duplicate_of", "engine_version", "mode", "analysis_id"]


def _cell(v):
    """Spreadsheet-safe cell: text starting with = + - @ tab or CR is prefixed with ' so it is not a formula."""
    if isinstance(v, str) and v[:1] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + v
    return v


def incidents_csv(rows: list[dict]) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=INCIDENT_COLUMNS, extrasaction="ignore")
    w.writeheader()
    for r in rows:
        w.writerow({k: _cell(r.get(k)) for k in INCIDENT_COLUMNS})
    return buf.getvalue()


def analysis_events_csv(result: dict) -> str:
    buf = io.StringIO()
    cols = ["start", "end", "peak_time", "window_score", "probability", "verdict", "interpretation", "kind", "dropped_by",
            "item", "bin", "box", "incident_id"]
    w = csv.writer(buf)
    w.writerow(cols)
    for e in result.get("events", []):
        item = e.get("item") or {}
        loc = e.get("located") or {}
        w.writerow([e["start"], e["end"], e["peak_time"], e["window_score"], e["probability"], e["verdict"], e.get("interpretation"),
                    e.get("kind"), (loc.get("owner") or {}).get("kind"), item.get("name_en"), item.get("bin"), json.dumps((e.get("located") or {}).get("box")), e.get("incident_id")])
    return buf.getvalue()


# ------------------------------------------------------------------ PDF

def _pdf():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    return plt, PdfPages


def _text_page(plt, title, lines, subtitle=None):
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.text(0.08, 0.95, title, fontsize=18, weight="bold", color="#0B3B2E")
    if subtitle:
        fig.text(0.08, 0.925, subtitle, fontsize=9, color="#555")
    y = 0.89
    for line in lines:
        bold = line.startswith("## ")
        text = line[3:] if bold else line
        for part in (textwrap.wrap(text, 95) or [""]):
            fig.text(0.08, y, part, fontsize=11 if bold else 9.5, weight="bold" if bold else "normal",
                     family="DejaVu Sans")
            y -= 0.022 if bold else 0.018
            if y < 0.06:
                return fig
        if bold:
            y -= 0.004
    return fig


def _image_page(plt, title, paths_captions):
    import matplotlib.image as mpimg
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.text(0.08, 0.95, title, fontsize=14, weight="bold", color="#0B3B2E")
    n = len(paths_captions)
    for i, (path, caption) in enumerate(paths_captions):
        ax = fig.add_axes([0.08, 0.92 - (i + 1) * (0.86 / max(n, 1)) + 0.03, 0.84, 0.86 / max(n, 1) - 0.05])
        ax.imshow(mpimg.imread(str(path)))
        ax.set_axis_off()
        ax.set_title(caption, fontsize=9, loc="left")
    return fig


def _footer(now):
    return f"Generated {now} by WasteWatch {config.ENGINE_VERSION}. AI results are review candidates for staff, not proof of an offence."


def incident_pdf(inc: dict, history: list[dict]) -> bytes:
    plt, PdfPages = _pdf()
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    folder = config.INCIDENTS / inc["id"]
    lines = ["## Summary",
             f"Incident: {inc['id']}    Status: {inc['status']}    Origin: {inc['origin']}",
             f"Source: {inc['source_name'] or '-'}    Zone: {inc['zone'] or '-'}    Detected: {inc['detected_at']}",
             f"Video time: {inc['video_time']} s (event span {inc['start_time']} - {inc['end_time']} s)",
             f"Interpretation: {inc['interpretation']}    Hybrid probability: {inc['confidence']:.3f}",
             f"Waste item: {inc['item_name_en'] or 'Unknown'}    Bin: {inc['bin'] or '-'}    "
             f"Item confidence: {inc['item_confidence'] if inc['item_confidence'] is not None else '-'}",
             f"Engine: {inc['engine_version']}    Mode: {inc['mode']}    Duplicate of: {inc['duplicate_of'] or '-'}",
             "## Review history"] + ([f"{h['created_at']}  {h.get('username') or '-'}: {h['from_status']} -> {h['to_status']}  {h['note']}"
                                       for h in history] or ["No reviews yet."]) + [
             "## Limitations",
             "The interpretation (left behind / retrieved / pre-existing) is a rule-based reading of an object track and has "
             "not been validated against labelled objects. The waste name is a detector suggestion. A human must review the clip.",
             "", _footer(now)]
    buf = io.BytesIO()
    with PdfPages(buf) as pdf:
        pdf.savefig(_text_page(plt, "WasteWatch incident report", lines, subtitle=now)); plt.close("all")
        imgs = [(folder / n, c) for n, c in (("annotated.jpg", "Annotated scene"), ("trajectory.jpg", "Object trajectory"))
                if (folder / n).is_file()]
        if imgs:
            pdf.savefig(_image_page(plt, "Evidence (privacy-masked)", imgs)); plt.close("all")
    return buf.getvalue()


def analysis_pdf(analysis: dict) -> bytes:
    plt, PdfPages = _pdf()
    r = analysis["result"] or {}
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    d, v, c = r.get("decision", {}), r.get("video", {}), r.get("coverage", {})
    lines = ["## Video",
             f"{analysis['video_name']}   duration {v.get('duration')} s   {v.get('width')}x{v.get('height')} @ {v.get('fps')} fps",
             f"Mode: {analysis['mode']}   frames decoded {c.get('frames_decoded')}   windows {c.get('windows')} "
             f"(3 s, hop {c.get('hop_seconds')} s, {c.get('phases')} phase(s))   frames used by windows {c.get('fraction_of_frames_in_windows')}",
             "## Decision",
             f"Littering candidate: {d.get('littering_candidate')}   video probability {d.get('video_probability')} "
             f"({d.get('fusion')})   threshold {d.get('threshold')} +/- {d.get('uncertain_margin')}",
             f"Events: {d.get('events')}   candidates {d.get('candidates')}   uncertain {d.get('uncertain')}",
             "## Model scores"] + [f"{k}: {m['score']:.3f}" for k, m in r.get("models", {}).items()] + ["## Events"] + [
             f"{e['start']:.1f}-{e['end']:.1f} s  peak {e['peak_time']:.1f} s  p={e['probability']:.3f}  {e['verdict']}  "
             f"{e.get('interpretation') or '-'}  {(e.get('item') or {}).get('name_en', '-')}  {e.get('incident_id') or ''}"
             for e in r.get("events", [])] + ["## Timings (s)", ", ".join(f"{k} {v}" for k, v in r.get("timings", {}).items())] + [
             "", _footer(now)]
    buf = io.BytesIO()
    with PdfPages(buf) as pdf:
        pdf.savefig(_text_page(plt, "WasteWatch video analysis", lines, subtitle=f"{analysis['id']} - {now}")); plt.close("all")
        tl = r.get("timeline") or []
        if tl:
            fig, ax = plt.subplots(figsize=(8.27, 4))
            ax.fill_between([p["t"] for p in tl], [p["score"] for p in tl], color="#0A8063", alpha=0.35, step="mid")
            ax.plot([p["t"] for p in tl], [p["score"] for p in tl], color="#0A8063", lw=1)
            for e in r.get("events", []):
                ax.axvspan(e["start"], e["end"], color="#DC2626" if e["verdict"] == "littering_candidate" else "#F59E0B", alpha=0.15)
            ax.set_ylim(0, 1); ax.set_xlabel("video time (s)"); ax.set_ylabel("window-model probability")
            ax.set_title("Window-model probability over the timeline (shaded: events)", fontsize=10)
            fig.tight_layout(); pdf.savefig(fig); plt.close("all")
        for iid in r.get("incidents", [])[:4]:
            f = config.INCIDENTS / iid / "annotated.jpg"
            if f.is_file():
                pdf.savefig(_image_page(plt, f"Incident {iid}", [(f, "Annotated scene (privacy-masked)")])); plt.close("all")
    return buf.getvalue()


def period_pdf(summary: dict) -> bytes:
    plt, PdfPages = _pdf()
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    t = summary["totals"]
    lines = ["## Totals",
             f"Detected {t['detected']}  verified {t['verified']}  false positives {t['false_positive']}  pending {t['pending']}  "
             f"uncertain {t['uncertain']}  resolved {t['resolved']}  duplicates {t['duplicates']}",
             f"Reviewer-confirmed precision: {t['review_precision'] if t['review_precision'] is not None else 'not enough reviews'}",
             "## Cleaning priority by zone", f"Rule: {summary['priority_rule']}"] + [
             f"{z['zone']}: priority {z['priority']}  (total {z['total']})" for z in summary["zones"][:20]] + [
             "## Waste items (excluding false positives)"] + [f"{i['name_en']}: {i['count']}" for i in summary["items"][:20]] + [
             "", f"Data source: {summary['data']}.", _footer(now)]
    buf = io.BytesIO()
    with PdfPages(buf) as pdf:
        pdf.savefig(_text_page(plt, f"WasteWatch environmental report ({summary['period_days']} days)", lines, subtitle=now)); plt.close("all")
        if summary["by_day"] or summary["by_hour"]:
            fig, (a1, a2) = plt.subplots(2, 1, figsize=(8.27, 8))
            a1.bar([d["date"] for d in summary["by_day"]], [d["count"] for d in summary["by_day"]], color="#0A8063")
            a1.set_title("Incidents per day", fontsize=10); a1.tick_params(axis="x", labelrotation=45, labelsize=7)
            a2.bar([h["hour"] for h in summary["by_hour"]], [h["count"] for h in summary["by_hour"]], color="#2563EB")
            a2.set_title("Incidents by hour of day (UTC)", fontsize=10); a2.set_xlabel("hour")
            fig.tight_layout(); pdf.savefig(fig); plt.close("all")
    return buf.getvalue()


def evaluation_pdf(evaluation: dict) -> bytes:
    plt, PdfPages = _pdf()
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = []
    for key, rep in evaluation.items():
        lines.append(f"## {rep.get('title', key)}")
        lines.append(f"Task: {rep.get('task', '-')}   Data: {rep.get('data', '-')}")
        for mk, mv in (rep.get("metrics") or {}).items():
            lines.append(f"  {mk}: {mv}")
        if rep.get("limitations"):
            lines.append("  Limitation: " + rep["limitations"])
    lines += ["", _footer(now)]
    buf = io.BytesIO()
    with PdfPages(buf) as pdf:
        pdf.savefig(_text_page(plt, "WasteWatch model evaluation", lines, subtitle=now)); plt.close("all")
    return buf.getvalue()


def json_bytes(obj) -> bytes:
    return json.dumps(obj, ensure_ascii=False, indent=1, default=str).encode("utf-8")
