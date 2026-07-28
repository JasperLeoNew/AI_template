#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import base64
import csv
import importlib.util
import json
import mimetypes
import os
import re
import shutil
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd
import requests

from capcut_auto_download_extract import classify_puzzle_candidate


DEFAULT_EXTRACT_SCRIPT = Path(__file__).resolve().parent / "capcut_extract_strategy.py"
RESPONSES_URL = "https://aidp-i18ntt-sg.tiktok-row.net/api/modelhub/online/responses"
DEFAULT_MODEL = "gpt-5.4-2026-03-05"

CSV_FIELDS = [
    "template_id", "status", "llm_decision", "llm_label", "llm_confidence",
    "best_candidate_label", "best_candidate_id", "best_frame_path",
    "candidate_count_sent", "candidate_frame_paths_json", "candidate_summary_json",
    "slot_quality", "slot_reason", "slot_analysis_json", "risk_level", "risk_tags_json",
    "llm_reason", "llm_reject_reasons_json", "llm_raw_text", "llm_raw_json",
    "error", "logid", "requested_at",
]


SYSTEM_PROMPT = """You are a strict visual reviewer for CapCut puzzle-template candidates.

Goal:
Pick the single best frame and return a final Y/N decision for whether the template should enter the "puzzle play" image-template candidate pool.

Definition of a good puzzle play candidate:
- It visibly contains at least two distinct user-photo slots or photo/video cells.
- The layout has template value: collage composition, scrapbook, frame layout, poster/calendar/card style, decorative text/stickers/borders, or a clearly designed multi-photo arrangement.
- It should look useful as a reusable CapCut photo template preview.
- Simple layouts can still be valid when the replaceable photo slots are clear, but a purely mechanical grid is not enough. A plain grid, repeated split-screen layout, or cutout collage should be Y only if the visible cells are independently replaceable and have enough template value beyond duplicating the same still.
- It should not be merely one non-replaceable photo with blur/overlay, a fake multi-layer background, a blank/transition frame, or a composition with no independent replaceable photo slots.

Decision policy:
- Return Y when at least one candidate image has two or more independent replaceable photo slots and is usable as a puzzle/collage template.
- Return Y for valid but plain grids, repeated before/after-style split screens, simple multi-photo walls, and subject-cutout collages only when SP slot analysis confirms independent replaceable photo layers AND at least one of these is true: different photos/scenes, meaningful layout variation, sticker/text/frame/cutout design, scrapbook/poster/calendar/card treatment, or a clear designed multi-photo composition.
- Return N for pure mechanical grids: same photo duplicated into multiple cells, same scene/action frame repeated with no meaningful layout craft, no decoration/text/frame/sticker, and no image-template value beyond showing video frames.
- Return N only when it is single-image, mostly blank, bad frame, not a puzzle-style template, or when the apparent slots are not independently replaceable photo layers.
- Do not convert weak decoration or ordinary layout into N by itself. However, if the layout is both too simple and mechanically repetitive, return N.
- There is no REVIEW decision. If uncertain, return N and explain the risk.

Slot/photo-layer review rule:
- Use the SP-style layer decomposition logic when judging slots.
- A valid slot must be a real imported-photo layer that could be replaced by a user's album image.
- Count each visually independent photo cell as one slot; do not merge several photos into one conceptual layer.
- Classify decorative frames, calendar months, artistic lettering, doodles, stickers, glows, UI windows, and non-replaceable decorations as sticker/text, not photo slots.
- A photographic full-canvas background is not a valid puzzle slot unless it is visibly one of the imported/reused photos in the collage.
- Reject or downgrade fake slots: blurred/photo-like texture used only as decoration, a single full-canvas photo with duplicate crop, or stacked transparency without independent replaceable cells.
- Do not reject repeated-style templates just because two slots contain similar people/scenes when there is clear cutout/stroke/sticker/frame design. But reject exact or near-exact duplicated same-photo grids with no meaningful design treatment.
- A subject-cutout photo with torn-paper/white-outline/stroke decoration is still a valid photo slot; the stroke/doodle/frame should be classified as sticker/stroke evidence, not a reason to reject.
- For each valid photo slot, note whether it is rectangular/masked, subject cutout, rotated, or has decorative stroke when visible. Prefer missed detection over false positives.

Compare candidates against each other:
- Prefer the candidate with the most complete and stable composition.
- Prefer richer visual template craft over raw number of cells.
- Prefer readable designed text/sticker/frame elements when they support the template.
- Avoid transition residue, cropped/incomplete layouts, duplicated background overlays, and visual clutter that makes the template unusable.

Return JSON only. No markdown. No extra text.
Schema:
{
  "decision": "Y" | "N",
  "label": "Y" | "N",
  "confidence": 0.0-1.0,
  "best_candidate_label": "A" | "B" | "C" | "D" | "E" | "",
  "slot_quality": "good" | "borderline" | "bad",
  "slot_reason": "short Chinese explanation of slot validity",
  "slot_analysis": {
    "valid_photo_slot_count": 0,
    "replaceable_photo_slot_count": 0,
    "fake_or_merged_slot_count": 0,
    "has_independent_slots": true,
    "slots": [
      {
        "slot_id": 1,
        "position": "global position in Chinese",
        "is_valid_photo": true,
        "replaceable": true,
        "mask_type": "mask_none|mask_rect|mask_circle|mask_star|mask_heart|mask_triangle",
        "has_mask": false,
        "is_intelligent": false,
        "rotation_degrees": 0,
        "has_stroke": false,
        "stroke_type": "none|基础|蜡笔|噪点|虚线|马克笔|荧光|双重 I|双重 II|偏移|铅笔|像素拉伸|动感|发光|灵气|撕纸|剪纸|蓝色丝印",
        "reason": "short Chinese note"
      }
    ]
  },
  "risk_level": "low" | "medium" | "high",
  "risk_tags": ["plain_grid" | "too_simple" | "mechanical_grid" | "duplicate_photo" | "video_frame_grid" | "fake_slot" | "single_photo" | "weak_design" | "bad_frame" | "uncertain_slot" | "none"],
  "reason": "short Chinese explanation",
  "reject_reasons": ["short reason strings"],
  "candidate_notes": {
    "A": "short note",
    "B": "short note"
  }
}
"""


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def load_module(path: Path, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import script: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size <= 0:
        return pd.DataFrame()
    return pd.read_csv(path, dtype=str).fillna("")


def read_rows(path: Path) -> Dict[str, Dict[str, str]]:
    if not path.exists() or path.stat().st_size <= 0:
        return {}
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return {str(r.get("template_id", "")): dict(r) for r in csv.DictReader(f)}


def save_rows(path: Path, rows: Dict[str, Dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for tid in sorted(rows):
            writer.writerow({k: rows[tid].get(k, "") for k in CSV_FIELDS})
    tmp.replace(path)


def safe_float(row: Dict[str, Any], key: str, default: float = 0.0) -> float:
    try:
        value = row.get(key, default)
        if value == "":
            return default
        return float(value)
    except Exception:
        return default


def safe_int(row: Dict[str, Any], key: str, default: int = 0) -> int:
    try:
        return int(float(str(row.get(key, default) or default)))
    except Exception:
        return default


def jaccard(a: Sequence[str], b: Sequence[str]) -> float:
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 1.0
    return len(sa & sb) / max(1, len(sa | sb))


def json_loads_or(value: Any, default: Any) -> Any:
    try:
        if value is None or str(value) == "":
            return default
        return json.loads(str(value))
    except Exception:
        return default


def select_candidate_rows(cand_rows: List[Dict[str, Any]], max_candidates: int) -> List[Dict[str, Any]]:
    filtered: List[Dict[str, Any]] = []
    for r in cand_rows:
        if safe_int(r, "placeholder_count") < 2:
            continue
        if safe_int(r, "effective_slot_count", safe_int(r, "placeholder_count")) < 2:
            continue
        if safe_int(r, "is_incomplete_placeholder_stage") == 1:
            continue
        if safe_float(r, "safe_window_duration_s") < 0.04:
            continue
        filtered.append(r)
    if not filtered:
        filtered = [r for r in cand_rows if safe_int(r, "placeholder_count") >= 2]
    if not filtered:
        return []

    def rank(r: Dict[str, Any]) -> Tuple[float, float, float, float, float]:
        decor = safe_int(r, "text_count") + safe_int(r, "sticker_count")
        return (
            safe_float(r, "distribution_score"),
            safe_int(r, "effective_slot_count", safe_int(r, "placeholder_count")),
            decor,
            safe_float(r, "collage_variant_score"),
            safe_float(r, "selected_time_s", safe_float(r, "interval_mid_s")),
        )

    sorted_rows = sorted(filtered, key=rank, reverse=True)
    selected: List[Dict[str, Any]] = []
    for r in sorted_rows:
        t = safe_float(r, "selected_time_s", safe_float(r, "interval_mid_s"))
        uids = json_loads_or(r.get("active_segment_uids_json"), [])
        duplicate = False
        for prev in selected:
            pt = safe_float(prev, "selected_time_s", safe_float(prev, "interval_mid_s"))
            puids = json_loads_or(prev.get("active_segment_uids_json"), [])
            if abs(t - pt) < 0.8 or jaccard(uids, puids) > 0.82:
                duplicate = True
                break
        if not duplicate:
            selected.append(r)
        if len(selected) >= max_candidates:
            break
    if len(selected) < min(max_candidates, len(sorted_rows)):
        for r in sorted_rows:
            if r not in selected:
                selected.append(r)
            if len(selected) >= max_candidates:
                break
    return selected[:max_candidates]


def image_data_url(path: Path) -> str:
    mime = mimetypes.guess_type(path.name)[0] or "image/jpeg"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def extract_response_text(data: Dict[str, Any]) -> str:
    if data.get("output_text"):
        return str(data["output_text"]).strip()
    parts: List[str] = []
    for output in data.get("output") or []:
        for item in output.get("content") or []:
            if item.get("type") in {"output_text", "text"} and item.get("text"):
                parts.append(str(item["text"]))
    return "\n".join(parts).strip()


def request_with_retry(method: str, url: str, *, max_retries: int, timeout: int, **kwargs: Any) -> requests.Response:
    error: Optional[Exception] = None
    for attempt in range(1, max_retries + 1):
        try:
            response = requests.request(method, url, timeout=timeout, **kwargs)
            if response.status_code < 500 and response.status_code != 429:
                return response
            error = RuntimeError(f"HTTP {response.status_code}: {response.text[:1000]}")
        except Exception as exc:
            error = exc
        if attempt < max_retries:
            time.sleep(min(2 ** attempt, 8))
    raise RuntimeError(str(error or "request failed"))


def parse_llm_json(text: str) -> Dict[str, Any]:
    s = text.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?", "", s).strip()
        s = re.sub(r"```$", "", s).strip()
    match = re.search(r"\{.*\}", s, flags=re.S)
    if match:
        s = match.group(0)
    data = json.loads(s)
    return data if isinstance(data, dict) else {}


class LLMOutputError(RuntimeError):
    def __init__(self, message: str, *, raw_text: str = "", raw_json: str = "", logid: str = ""):
        super().__init__(message)
        self.raw_text = raw_text
        self.raw_json = raw_json
        self.logid = logid


def normalize_yn_decision(value: Any) -> str:
    decision = str(value or "").strip().lower()
    if decision in {"y", "yes", "accept", "accepted", "true", "1"}:
        return "Y"
    if decision in {"n", "no", "review", "reject", "rejected", "false", "0"}:
        return "N"
    return "N"


def normalize_risk_level(value: Any, decision: str) -> str:
    risk = str(value or "").strip().lower()
    if risk in {"low", "medium", "high"}:
        return risk
    return "low" if decision == "Y" else "high"


def build_user_content(template_id: str, candidate_rows: List[Dict[str, Any]], frame_paths: List[Path]) -> List[Dict[str, Any]]:
    content: List[Dict[str, Any]] = []
    summary = []
    labels = ["A", "B", "C", "D", "E"]
    for label, row, path in zip(labels, candidate_rows, frame_paths):
        summary.append({
            "label": label,
            "candidate_id": row.get("candidate_id", ""),
            "time_s": safe_float(row, "selected_time_s", safe_float(row, "interval_mid_s")),
            "active_count": safe_int(row, "active_count"),
            "placeholder_count": safe_int(row, "placeholder_count"),
            "effective_slot_count": safe_int(row, "effective_slot_count", safe_int(row, "placeholder_count")),
            "text_count": safe_int(row, "text_count"),
            "sticker_count": safe_int(row, "sticker_count"),
            "max_slot_iou": safe_float(row, "max_slot_iou"),
            "layout_spread_score": safe_float(row, "layout_spread_score"),
            "collage_variant_score": safe_float(row, "collage_variant_score"),
            "distribution_score": safe_float(row, "distribution_score"),
            "rule_label": classify_puzzle_candidate(row).get("puzzle_label"),
            "rule_reason": classify_puzzle_candidate(row).get("puzzle_reason"),
        })
    content.append({
        "type": "input_text",
        "text": (
            f"template_id={template_id}\n"
            "Below are up to five candidate frames. Each image is preceded by its candidate label. "
            "Use the labels to choose the best frame or reject the template.\n"
            f"Candidate metadata JSON:\n{json.dumps(summary, ensure_ascii=False, indent=2)}"
        ),
    })
    for label, path in zip(labels, frame_paths):
        content.append({"type": "input_text", "text": f"Candidate {label}"})
        content.append({"type": "input_image", "image_url": image_data_url(path)})
    return content


def call_llm(template_id: str, candidate_rows: List[Dict[str, Any]], frame_paths: List[Path], *, ak: str, model: str, max_retries: int, timeout: int) -> Dict[str, Any]:
    payload = {
        "model": model,
        "input": [
            {"role": "system", "content": [{"type": "input_text", "text": SYSTEM_PROMPT}]},
            {"role": "user", "content": build_user_content(template_id, candidate_rows, frame_paths)},
        ],
    }
    last_error: Optional[Exception] = None
    last_raw = ""
    last_raw_json = ""
    last_logid = ""
    attempts = max(1, max_retries)

    for output_attempt in range(1, attempts + 1):
        logid = f"capcut-puzzle-judge-{template_id}-{uuid.uuid4().hex[:8]}-a{output_attempt}"
        last_logid = logid
        response = request_with_retry(
            "POST",
            RESPONSES_URL,
            params={"api-version": "2024-03-01-preview"},
            headers={"Content-Type": "application/json", "api-key": ak, "X-TT-LOGID": logid},
            json=payload,
            max_retries=max_retries,
            timeout=timeout,
        )
        if not response.ok:
            raise RuntimeError(f"HTTP {response.status_code}: {response.text[:2000]}")
        try:
            data = response.json()
            last_raw_json = json.dumps(data, ensure_ascii=False)
            last_raw = extract_response_text(data)
            parsed = parse_llm_json(last_raw)
            decision = str(parsed.get("decision", "")).strip().lower()
            if decision not in {"y", "yes", "accept", "accepted", "true", "1", "n", "no", "reject", "rejected", "false", "0"}:
                raise ValueError("LLM output is missing a valid Y/N decision")
            parsed["_raw_text"] = last_raw
            parsed["_raw_json"] = last_raw_json
            parsed["_logid"] = logid
            parsed["_output_attempt"] = output_attempt
            return parsed
        except (json.JSONDecodeError, ValueError) as exc:
            last_error = exc
            if output_attempt < attempts:
                time.sleep(min(2 ** output_attempt, 4))

    raise LLMOutputError(
        f"LLM output remained invalid after {attempts} attempts: {last_error}",
        raw_text=last_raw,
        raw_json=last_raw_json,
        logid=last_logid,
    )


def candidate_summary(candidate_rows: List[Dict[str, Any]], frame_paths: List[Path]) -> List[Dict[str, Any]]:
    labels = ["A", "B", "C", "D", "E"]
    out = []
    for label, row, path in zip(labels, candidate_rows, frame_paths):
        out.append({
            "label": label,
            "candidate_id": row.get("candidate_id", ""),
            "frame_path": str(path),
            "time_s": safe_float(row, "selected_time_s", safe_float(row, "interval_mid_s")),
            "placeholder_count": safe_int(row, "placeholder_count"),
            "effective_slot_count": safe_int(row, "effective_slot_count", safe_int(row, "placeholder_count")),
            "text_count": safe_int(row, "text_count"),
            "sticker_count": safe_int(row, "sticker_count"),
            "max_slot_iou": safe_float(row, "max_slot_iou"),
            "layout_spread_score": safe_float(row, "layout_spread_score"),
            "collage_variant_score": safe_float(row, "collage_variant_score"),
            "distribution_score": safe_float(row, "distribution_score"),
            "rule": classify_puzzle_candidate(row),
        })
    return out


def extract_candidate_frames(extract_mod: Any, row: Dict[str, str], candidate_rows: List[Dict[str, Any]], run_dir: Path, keep_cache: bool) -> List[Path]:
    cfg = dict(extract_mod.DEFAULT_CONFIG)
    cfg.update({
        "project_root": str(run_dir),
        "cache_root": ".llm_candidate_cache",
        "out_root": "llm_candidate_output",
        "keep_video_cache": keep_cache,
        "keep_zip_cache": keep_cache,
        "keep_draft_cache": keep_cache,
        "low_storage": not keep_cache,
    })
    paths = extract_mod.make_paths(cfg)
    template_id = str(row["template_id"])
    video_url = str(row["video_url"])
    vpaths = extract_mod.cache_paths(paths["cache_root"], template_id, video_url, "video")
    dl = extract_mod.download_with_cache(video_url, vpaths["final"], cfg, "video")
    video_path = vpaths["final"]
    video_dur = extract_mod.ffprobe_duration(video_path)
    out_dir = run_dir / "llm_candidates" / template_id
    out_dir.mkdir(parents=True, exist_ok=True)
    frame_paths: List[Path] = []
    labels = ["A", "B", "C", "D", "E"]
    for label, cand in zip(labels, candidate_rows):
        preferred = safe_float(cand, "selected_time_s", safe_float(cand, "interval_mid_s"))
        safe_windows_json = json_loads_or(cand.get("safe_windows_json"), [])
        safe_windows: List[Tuple[float, float]] = []
        for w in safe_windows_json:
            if isinstance(w, dict):
                a, b = safe_float(w, "start_s"), safe_float(w, "end_s")
            elif isinstance(w, (list, tuple)) and len(w) >= 2:
                a, b = float(w[0]), float(w[1])
            else:
                continue
            if b > a:
                safe_windows.append((a, b))
        out_path = out_dir / f"{template_id}__cand_{label}.jpg"
        info = extract_mod.extract_frame_with_retry(video_path, out_path, preferred, safe_windows, video_dur, cfg)
        if info.get("ok") and out_path.exists():
            frame_paths.append(out_path)
    if not keep_cache:
        try:
            shutil.rmtree(paths["cache_root"] / "downloads" / "videos", ignore_errors=True)
        except Exception:
            pass
    return frame_paths


def pick_template_ids(run_dir: Path, limit: int, include_review: bool, only_pending: bool, output_csv: Path) -> List[str]:
    details = read_csv(run_dir / "template_details_for_extract.csv")
    results = read_csv(run_dir / "puzzle_frame_output" / "results.csv")
    done = read_rows(output_csv) if only_pending else {}
    if details.empty or results.empty:
        return []
    result_rows = results.to_dict("records")
    ids = []
    for r in result_rows:
        tid = str(r.get("template_id", ""))
        if not tid or tid in done and done[tid].get("status") == "ok":
            continue
        cls = classify_puzzle_candidate(r)
        if cls.get("puzzle_label") == "A_collage" or (include_review and cls.get("puzzle_label") == "B_review"):
            ids.append(tid)
    if limit > 0:
        ids = ids[:limit]
    return ids


def main() -> int:
    parser = argparse.ArgumentParser(description="Use visual LLM to judge up to 5 candidate frames per CapCut template.")
    parser.add_argument("--run_dir", type=Path, default=Path("capcut_auto_runs/sample200_puzzle_v1"))
    parser.add_argument("--template_id", action="append", default=[])
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--max_candidates", type=int, default=5)
    parser.add_argument("--include_review", action="store_true", help="Judge both A and B rule labels. Default judges A only.")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--keep_cache", action="store_true")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--ak_env", default="GPT_AK")
    parser.add_argument("--max_retries", type=int, default=3)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--extract_script", type=Path, default=DEFAULT_EXTRACT_SCRIPT)
    args = parser.parse_args()

    run_dir = args.run_dir.resolve()
    output_csv = run_dir / "llm_judgements.csv"
    ak = os.getenv(args.ak_env, "").strip()
    if not ak:
        raise SystemExit(f"Missing environment variable: {args.ak_env}")

    extract_mod = load_module(args.extract_script.resolve(), "capcut_extract_for_llm")
    details = read_csv(run_dir / "template_details_for_extract.csv")
    cands = read_csv(run_dir / "puzzle_frame_output" / "calibration" / "candidates_scored.csv")
    if details.empty or cands.empty:
        raise SystemExit("Missing template_details_for_extract.csv or candidates_scored.csv")
    detail_by_id = {str(r.get("template_id", "")): r for r in details.to_dict("records")}
    cand_by_id: Dict[str, List[Dict[str, Any]]] = {}
    for tid, group in cands.groupby("template_id"):
        cand_by_id[str(tid)] = group.fillna("").to_dict("records")

    rows = read_rows(output_csv)
    template_ids = [str(x) for x in args.template_id if str(x)]
    if not template_ids:
        template_ids = pick_template_ids(run_dir, args.limit, args.include_review, not args.force, output_csv)
    if args.limit > 0:
        template_ids = template_ids[:args.limit]
    if not template_ids:
        print("No templates to judge.")
        return 0

    for idx, tid in enumerate(template_ids, start=1):
        row_out = rows.setdefault(tid, {k: "" for k in CSV_FIELDS})
        row_out["template_id"] = tid
        selected: List[Dict[str, Any]] = []
        frames: List[Path] = []
        if not args.force and row_out.get("status") == "ok":
            print(f"[{idx}/{len(template_ids)}] {tid} skipped")
            continue
        print(f"[{idx}/{len(template_ids)}] {tid}", flush=True)
        try:
            detail = detail_by_id.get(tid)
            if not detail:
                raise RuntimeError("template detail row not found")
            selected = select_candidate_rows(cand_by_id.get(tid, []), max(1, min(5, args.max_candidates)))
            if not selected:
                raise RuntimeError("no eligible scored candidates")
            frames = extract_candidate_frames(extract_mod, detail, selected, run_dir, args.keep_cache)
            if not frames:
                raise RuntimeError("no candidate frames extracted")
            # Keep candidate rows aligned with successfully extracted frames.
            selected = selected[:len(frames)]
            parsed = call_llm(tid, selected, frames, ak=ak, model=args.model, max_retries=args.max_retries, timeout=args.timeout)
            final_decision = normalize_yn_decision(parsed.get("decision", ""))
            risk_level = normalize_risk_level(parsed.get("risk_level", ""), final_decision)
            best_label = str(parsed.get("best_candidate_label", "")).strip().upper()
            best_idx = "ABCDE".find(best_label)
            best_frame = str(frames[best_idx]) if 0 <= best_idx < len(frames) else ""
            best_cid = str(selected[best_idx].get("candidate_id", "")) if 0 <= best_idx < len(selected) else ""
            row_out.update({
                "status": "ok",
                "llm_decision": final_decision,
                "llm_label": final_decision,
                "llm_confidence": str(parsed.get("confidence", "")),
                "best_candidate_label": best_label,
                "best_candidate_id": best_cid,
                "best_frame_path": best_frame,
                "candidate_count_sent": str(len(frames)),
                "candidate_frame_paths_json": json.dumps([str(p) for p in frames], ensure_ascii=False),
                "candidate_summary_json": json.dumps(candidate_summary(selected, frames), ensure_ascii=False),
                "slot_quality": str(parsed.get("slot_quality", "")),
                "slot_reason": str(parsed.get("slot_reason", "")),
                "slot_analysis_json": json.dumps(parsed.get("slot_analysis", {}), ensure_ascii=False),
                "risk_level": risk_level,
                "risk_tags_json": json.dumps(parsed.get("risk_tags", []), ensure_ascii=False),
                "llm_reason": str(parsed.get("reason", "")),
                "llm_reject_reasons_json": json.dumps(parsed.get("reject_reasons", []), ensure_ascii=False),
                "llm_raw_text": str(parsed.get("_raw_text", "")),
                "llm_raw_json": str(parsed.get("_raw_json", "")),
                "error": "",
                "logid": str(parsed.get("_logid", "")),
                "requested_at": now(),
            })
            print(f"  {row_out['llm_decision']} {row_out['best_candidate_label']} {row_out['llm_reason']}", flush=True)
        except Exception as exc:
            row_out.update({
                "status": "error",
                "candidate_count_sent": str(len(frames)),
                "candidate_frame_paths_json": json.dumps([str(p) for p in frames], ensure_ascii=False),
                "candidate_summary_json": json.dumps(candidate_summary(selected, frames), ensure_ascii=False) if frames else "",
                "llm_raw_text": exc.raw_text if isinstance(exc, LLMOutputError) else "",
                "llm_raw_json": exc.raw_json if isinstance(exc, LLMOutputError) else "",
                "error": repr(exc),
                "logid": exc.logid if isinstance(exc, LLMOutputError) else "",
                "requested_at": now(),
            })
            print(f"  error: {exc}", flush=True)
        save_rows(output_csv, rows)
    print(f"CSV: {output_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
