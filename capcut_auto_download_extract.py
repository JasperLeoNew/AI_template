#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CapCut template id -> detail download -> puzzle frame extraction -> issue report.

This script glues together:
- /Users/bytedance/Downloads/download.py
- /Users/bytedance/pythonProject/图片模板/抽帧策略/step2-抽帧.py
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import pandas as pd


DEFAULT_DOWNLOAD_SCRIPT = Path(__file__).resolve().parent / "download.py"
DEFAULT_EXTRACT_SCRIPT = Path(__file__).resolve().parent / "capcut_extract_strategy.py"


def load_module(path: Path, module_name: str):
    if not path.exists():
        raise FileNotFoundError(f"script not found: {path}")
    spec = importlib.util.spec_from_file_location(module_name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import script: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def normalize_id(value: Any) -> str:
    s = str(value or "").strip()
    if not s or s.lower() == "nan":
        return ""
    return s[:-2] if s.endswith(".0") else s


def parse_ids(values: Sequence[str]) -> List[str]:
    out: List[str] = []
    seen = set()
    for value in values:
        p = Path(value)
        parts: Iterable[str]
        if p.exists() and p.is_file():
            parts = p.read_text(encoding="utf-8").replace(",", "\n").splitlines()
        else:
            parts = str(value).replace(",", "\n").splitlines()
        for part in parts:
            tid = normalize_id(part)
            if tid and tid not in seen:
                seen.add(tid)
                out.append(tid)
    return out


def sample_ids_from_csv(csv_path: Path, n: int, seed: int = 42, id_column: str = "") -> List[str]:
    df = pd.read_csv(csv_path, dtype=str).fillna("")
    if id_column:
        if id_column not in df.columns:
            raise ValueError(f"id column not found: {id_column}; columns={list(df.columns)}")
        col = id_column
    elif "id" in df.columns:
        col = "id"
    else:
        col = df.columns[1] if len(df.columns) > 1 else df.columns[0]
    ids = []
    seen = set()
    for value in df[col].tolist():
        tid = normalize_id(value)
        if tid and tid.isdigit() and tid not in seen:
            seen.add(tid)
            ids.append(tid)
    rng = random.Random(seed)
    rng.shuffle(ids)
    return ids[: min(n, len(ids))]


def write_csv(path: Path, rows: List[Dict[str, Any]], columns: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(columns))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in columns})
    tmp.replace(path)


def save_template_detail(download_mod, template_id: str, output_dir: Path) -> Dict[str, Any]:
    started = time.time()
    row: Dict[str, Any] = {
        "template_id": template_id,
        "detail_status": "fail",
        "template_url": "",
        "video_url": "",
        "title": "",
        "detail_error": "",
        "detail_elapsed_sec": "",
    }
    try:
        detail = download_mod.get_template(template_id)
        row["detail_elapsed_sec"] = round(time.time() - started, 3)
        if not detail:
            row["detail_error"] = "empty template detail response"
            return row

        template_dir = output_dir / "details" / template_id
        template_dir.mkdir(parents=True, exist_ok=True)
        (template_dir / "replicate_template.json").write_text(
            json.dumps(detail, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        extra = detail.get("extra")
        if extra:
            try:
                (template_dir / "extra.json").write_text(
                    json.dumps(json.loads(extra), ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
            except Exception:
                (template_dir / "extra.raw.txt").write_text(str(extra), encoding="utf-8")

        row.update(
            {
                "detail_status": "ok",
                "template_url": str(detail.get("template_url") or ""),
                "video_url": str(detail.get("video_url") or ""),
                "title": str(detail.get("title") or detail.get("desc") or ""),
            }
        )
        if not row["template_url"]:
            row["detail_status"] = "missing_template_url"
            row["detail_error"] = "detail has no template_url"
        if not row["video_url"]:
            row["detail_status"] = "missing_video_url"
            row["detail_error"] = "detail has no video_url"
        return row
    except Exception as exc:
        row["detail_elapsed_sec"] = round(time.time() - started, 3)
        row["detail_error"] = repr(exc)
        return row


def collect_template_details(download_mod, template_ids: Sequence[str], output_dir: Path) -> List[Dict[str, Any]]:
    rows = []
    for i, template_id in enumerate(template_ids, start=1):
        print(f"[DETAIL] {i}/{len(template_ids)} {template_id}")
        rows.append(save_template_detail(download_mod, template_id, output_dir))
    return rows


def build_pipeline_csv(output_dir: Path, detail_rows: List[Dict[str, Any]]) -> Path:
    rows = [
        {
            "template_id": r["template_id"],
            "zip_url": r.get("template_url", ""),
            "video_url": r.get("video_url", ""),
            "detail_status": r.get("detail_status", ""),
            "title": r.get("title", ""),
        }
        for r in detail_rows
        if r.get("detail_status") == "ok" and r.get("template_url") and r.get("video_url")
    ]
    csv_path = output_dir / "template_details_for_extract.csv"
    write_csv(csv_path, rows, ["template_id", "zip_url", "video_url", "detail_status", "title"])
    return csv_path


def run_extract_pipeline(extract_mod, csv_path: Path, output_dir: Path, args: argparse.Namespace) -> Dict[str, Path]:
    cfg = dict(extract_mod.DEFAULT_CONFIG)
    cfg.update(
        {
            "csv_path": str(csv_path),
            "project_root": str(output_dir),
            "cache_root": ".puzzle_cache",
            "out_root": "puzzle_frame_output",
            "max_workers_profile": args.max_workers_profile,
            "max_workers_extract": args.max_workers_extract,
            "max_frames_per_template": args.max_frames_per_template,
            "run_limit": 0,
            "extract_limit": 0,
            "skip_if_result_exists": not args.no_skip,
            "force_refresh": args.force_refresh,
            "filter_rigid_grid": not args.no_filter_rigid_grid,
            "enable_frame_quality_check": not args.no_quality_check,
            "low_storage": bool(args.low_storage),
            "keep_zip_cache": not args.low_storage,
            "keep_draft_cache": not args.low_storage,
            "keep_video_cache": not args.low_storage,
        }
    )
    paths = extract_mod.make_paths(cfg)
    tools = extract_mod.check_external_tools()
    extract_mod.atomic_write_json(paths["logs_dir"] / "environment_check.json", {"time": extract_mod.now_ts(), "tools": tools, "config": cfg})
    missing_tools = [k for k, v in tools.items() if not v.get("ok")]
    if missing_tools and not args.dry_run:
        raise RuntimeError(f"missing external tools: {missing_tools}")

    rows = extract_mod.load_template_rows(csv_path, cfg)
    if not rows:
        print("[PIPELINE] no rows with both zip_url and video_url; extraction skipped")
        return paths

    print(f"[PIPELINE] profile + extract templates={len(rows)} out={paths['out_root']}")
    extract_mod.run_profile(rows, cfg, paths)
    extract_mod.run_extract(rows, cfg, paths, dry_run=bool(args.dry_run))
    return paths


def read_csv_rows(path: Path) -> List[Dict[str, Any]]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    return pd.read_csv(path, dtype=str).fillna("").to_dict("records")


def json_loads_or(value: Any, default: Any) -> Any:
    if isinstance(value, (dict, list)):
        return value
    try:
        if value is None or str(value) == "":
            return default
        return json.loads(str(value))
    except Exception:
        return default


def frame_file_issue(row: Dict[str, Any]) -> Optional[str]:
    status = str(row.get("status", ""))
    frame_path = str(row.get("frame_path", ""))
    if status.startswith("ok"):
        if not frame_path:
            return "status is ok but frame_path is empty"
        p = Path(frame_path)
        if not p.exists():
            return "status is ok but frame file is missing"
        if p.stat().st_size <= 0:
            return "status is ok but frame file is empty"
    return None


def _safe_float(row: Dict[str, Any], key: str, default: float = 0.0) -> float:
    try:
        value = row.get(key, default)
        if value == "":
            return default
        return float(value)
    except Exception:
        return default


def _safe_int(row: Dict[str, Any], key: str, default: int = 0) -> int:
    try:
        return int(float(str(row.get(key, default) or default)))
    except Exception:
        return default


def classify_puzzle_candidate(row: Dict[str, Any]) -> Dict[str, Any]:
    """Rule-based acceptance for puzzle-play candidates.

    The upstream extractor finds complete visual moments. This layer decides
    whether that moment is a good puzzle template candidate, using multi-track
    geometry and material counts already emitted by the extractor.
    """
    status = str(row.get("status", ""))
    if not status.startswith("ok"):
        return {
            "puzzle_label": "C_reject",
            "puzzle_decision": "reject",
            "puzzle_reason": status or "not_ok",
            "puzzle_score": 0.0,
        }

    ph = _safe_int(row, "placeholder_count")
    eff = _safe_int(row, "effective_slot_count", ph)
    active = _safe_int(row, "active_count")
    text = _safe_int(row, "text_count")
    sticker = _safe_int(row, "sticker_count")
    decor = text + sticker
    candidate_count = _safe_int(row, "candidate_count_all", 1)
    bg = _safe_int(row, "background_like_count")
    max_iou = _safe_float(row, "max_slot_iou")
    mean_iou = _safe_float(row, "mean_slot_iou")
    spread = _safe_float(row, "layout_spread_score")
    rigid = _safe_int(row, "is_rigid_grid")
    single_overlay = _safe_int(row, "is_single_or_overlay_layout")
    regular = _safe_int(row, "is_regular_split_layout")
    variant = _safe_float(row, "collage_variant_score")
    safe_dur = _safe_float(row, "safe_window_duration_s")
    score = _safe_float(row, "distribution_score")

    reasons: List[str] = []
    if ph < 2 or eff < 2:
        reasons.append(f"too_few_slots ph={ph} eff={eff}")

    # Fake collage: several visual layers, but they behave like stacked
    # backgrounds/blur overlays instead of distinct photo slots.
    bg_ratio = bg / max(1, ph)
    if ph >= 2 and max_iou >= 0.75 and spread < 0.18 and (decor == 0 or (bg_ratio >= 0.75 and variant < 0.45)):
        reasons.append(f"stacked_background max_iou={max_iou:.3f} spread={spread:.3f} bg_ratio={bg_ratio:.2f}")
    if ph >= 2 and single_overlay and max_iou >= 0.72 and spread < 0.22 and (decor == 0 or variant < 0.45):
        reasons.append(f"single_overlay max_iou={max_iou:.3f} spread={spread:.3f}")

    # Too plain for a puzzle-play candidate: technically multi-image, but no
    # template craft. Keep this separate from fake collage because the fix is
    # scoring, not geometry parsing.
    simple_static = decor == 0 and candidate_count <= 1 and variant < 0.35 and safe_dur >= 8.0

    if reasons:
        return {
            "puzzle_label": "C_reject",
            "puzzle_decision": "reject",
            "puzzle_reason": "; ".join(reasons),
            "puzzle_score": round(max(0.0, score - 0.35), 6),
        }

    richness = 0.0
    richness += min(0.24, max(0, eff - 1) * 0.055)
    richness += min(0.18, decor * 0.06)
    richness += min(0.18, variant * 0.24)
    richness += min(0.14, spread * 0.10)
    richness += min(0.10, active * 0.012)
    penalty = 0.0
    penalty += 0.10 if rigid else 0.0
    penalty += 0.08 if regular else 0.0
    penalty += 0.07 if decor == 0 else 0.0
    penalty += 0.18 if simple_static else 0.0
    puzzle_score = max(0.0, min(1.0, score * 0.55 + richness - penalty))

    if puzzle_score >= 0.62 and decor > 0:
        label = "A_collage"
        decision = "accept"
        reason = "rich_multislot_collage"
    elif puzzle_score >= 0.46 or (simple_static and eff >= 4):
        label = "B_review"
        decision = "review"
        reason = "simple_static_collage" if simple_static else "usable_but_plain_or_grid"
    else:
        label = "C_reject"
        decision = "reject"
        reason = "low_puzzle_richness"

    return {
        "puzzle_label": label,
        "puzzle_decision": decision,
        "puzzle_reason": reason,
        "puzzle_score": round(puzzle_score, 6),
    }


def explain_issue(template_id: str, detail: Dict[str, Any], result: Optional[Dict[str, Any]], profile: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if detail.get("detail_status") != "ok":
        return {
            "template_id": template_id,
            "severity": "blocker",
            "stage": "detail",
            "problem": detail.get("detail_status", "detail_failed"),
            "cause": detail.get("detail_error", "template detail request failed"),
            "analysis": "The extraction pipeline cannot start without both template_url and video_url.",
        }
    if result is None:
        return {
            "template_id": template_id,
            "severity": "blocker",
            "stage": "extract",
            "problem": "missing result row",
            "cause": "The template detail was fetched, but no final row was written to results.csv.",
            "analysis": "Likely causes are profile/extract interruption, uncaught worker failure, or skipped extraction because candidates were not scored.",
        }

    status = str(result.get("status", ""))
    if status == "fail":
        return {
            "template_id": template_id,
            "severity": "blocker",
            "stage": "extract",
            "problem": "extract worker failed",
            "cause": result.get("error", ""),
            "analysis": "The worker raised an exception. Check zip/video download validation, ffmpeg/ffprobe, and malformed template.json.",
        }
    if status == "no_candidate":
        diag = json_loads_or(result.get("selection_diagnostics_json"), {})
        return {
            "template_id": template_id,
            "severity": "warning",
            "stage": "selection",
            "problem": "no eligible candidate",
            "cause": result.get("error", ""),
            "analysis": (
                f"Candidates={diag.get('candidate_count_all', '')}, layout_rejected={diag.get('layout_rejected_count', '')}, "
                f"rigid_grid={diag.get('rigid_grid_count', '')}, below_min_placeholder={diag.get('below_min_placeholder_count', '')}. "
                "The rule filters probably removed all candidate frames."
            ),
        }
    if status == "no_good_frame_after_quality_filter":
        skipped = json_loads_or(result.get("skipped_candidates_json"), [])
        first_reason = ""
        if skipped:
            info = skipped[0].get("extract_info", {})
            first_reason = info.get("reason", "") if isinstance(info, dict) else ""
        return {
            "template_id": template_id,
            "severity": "warning",
            "stage": "quality",
            "problem": "all selected frames failed quality/completeness check",
            "cause": first_reason or result.get("error", ""),
            "analysis": "The JSON candidate looked usable, but extracted pixels were too dark/blank/low-contrast/incomplete, so no frame was kept.",
        }

    file_issue = frame_file_issue(result)
    if file_issue:
        return {
            "template_id": template_id,
            "severity": "blocker",
            "stage": "file",
            "problem": file_issue,
            "cause": "Result metadata and filesystem state disagree.",
            "analysis": "The pipeline reported success, but the output image cannot be consumed.",
        }

    extract_info = json_loads_or(result.get("extract_info_json"), {})
    attempts = extract_info.get("attempts") if isinstance(extract_info, dict) else []
    retry_count = max(0, len(attempts or []) - 1)
    if retry_count > 0:
        return {
            "template_id": template_id,
            "severity": "notice",
            "stage": "quality",
            "problem": f"frame succeeded after {retry_count} retry attempt(s)",
            "cause": "Preferred timestamp failed at least one quality check.",
            "analysis": "The retry ladder found a usable nearby frame, but the originally selected time may sit near a transition or incomplete composition.",
        }

    cand_count = int(float(str(profile.get("candidate_count", "0") or "0"))) if profile else 0
    if cand_count == 0:
        return {
            "template_id": template_id,
            "severity": "warning",
            "stage": "profile",
            "problem": "profile has zero candidates",
            "cause": "No valid visual intervals were built from template.json.",
            "analysis": "The template may be non-puzzle, hidden-track heavy, or its JSON schema differs from the parser assumptions.",
        }

    return {
        "template_id": template_id,
        "severity": "ok",
        "stage": "done",
        "problem": "",
        "cause": "",
        "analysis": "Frame extracted and output file exists.",
    }


def build_report(output_dir: Path, template_ids: Sequence[str], detail_rows: List[Dict[str, Any]], paths: Dict[str, Path]) -> Path:
    details_by_id = {str(r.get("template_id", "")): r for r in detail_rows}
    results = read_csv_rows(paths.get("result_csv", output_dir / "missing_results.csv"))
    profiles = read_csv_rows(paths.get("profile_csv", output_dir / "missing_profile.csv"))
    result_by_id = {str(r.get("template_id", "")): r for r in results}
    profile_by_id = {str(r.get("template_id", "")): r for r in profiles}

    rows = []
    for tid in template_ids:
        issue = explain_issue(tid, details_by_id.get(tid, {"detail_status": "missing_detail"}), result_by_id.get(tid), profile_by_id.get(tid))
        result = result_by_id.get(tid, {})
        profile = profile_by_id.get(tid, {})
        issue.update(
            {
                "status": result.get("status", ""),
                "frame_path": result.get("frame_path", ""),
                "candidate_count": profile.get("candidate_count", ""),
                "max_placeholder_count": profile.get("max_placeholder_count", result.get("template_max_placeholder_count", "")),
                "selected_time_s": result.get("selected_time_s", ""),
                "distribution_score": result.get("distribution_score", ""),
            }
        )
        issue.update(classify_puzzle_candidate(result) if result else {
            "puzzle_label": "C_reject",
            "puzzle_decision": "reject",
            "puzzle_reason": "missing_result",
            "puzzle_score": 0.0,
        })
        rows.append(issue)

    report_csv = output_dir / "issue_report.csv"
    write_csv(
        report_csv,
        rows,
        [
            "template_id",
            "severity",
            "stage",
            "problem",
            "cause",
            "analysis",
            "status",
            "frame_path",
            "candidate_count",
            "max_placeholder_count",
            "selected_time_s",
            "distribution_score",
            "puzzle_label",
            "puzzle_decision",
            "puzzle_reason",
            "puzzle_score",
        ],
    )

    split_dir = output_dir / "labeled_frames"
    for row in rows:
        frame_path = str(row.get("frame_path", ""))
        if not frame_path:
            continue
        src = Path(frame_path)
        if not src.exists():
            continue
        label = str(row.get("puzzle_label") or "unlabeled")
        dst_dir = split_dir / label
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst = dst_dir / f"{row.get('template_id', src.stem)}__{label}{src.suffix}"
        try:
            shutil.copy2(src, dst)
        except Exception:
            pass

    summary = {
        "total": len(rows),
        "ok": sum(1 for r in rows if r["severity"] == "ok"),
        "notice": sum(1 for r in rows if r["severity"] == "notice"),
        "warning": sum(1 for r in rows if r["severity"] == "warning"),
        "blocker": sum(1 for r in rows if r["severity"] == "blocker"),
        "puzzle_accept": sum(1 for r in rows if r.get("puzzle_decision") == "accept"),
        "puzzle_review": sum(1 for r in rows if r.get("puzzle_decision") == "review"),
        "puzzle_reject": sum(1 for r in rows if r.get("puzzle_decision") == "reject"),
        "results_csv": str(paths.get("result_csv", "")),
        "frames_dir": str(paths.get("frames_dir", "")),
        "labeled_frames_dir": str(split_dir),
        "issue_report_csv": str(report_csv),
    }
    (output_dir / "issue_report_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[REPORT] {summary}")
    return report_csv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Give template ids, auto fetch details, extract frames, and report issues.")
    parser.add_argument("template_ids", nargs="*", help="Template ids, comma/newline separated strings, or text/csv files containing ids.")
    parser.add_argument("--sample_csv", default="", help="CSV to randomly sample template ids from.")
    parser.add_argument("--sample_n", type=int, default=0)
    parser.add_argument("--sample_seed", type=int, default=42)
    parser.add_argument("--id_column", default="")
    parser.add_argument("--output_dir", default="capcut_auto_runs/latest")
    parser.add_argument("--download_script", default=str(DEFAULT_DOWNLOAD_SCRIPT))
    parser.add_argument("--extract_script", default=str(DEFAULT_EXTRACT_SCRIPT))
    parser.add_argument("--max_workers_profile", type=int, default=4)
    parser.add_argument("--max_workers_extract", type=int, default=3)
    parser.add_argument("--max_frames_per_template", type=int, default=1)
    parser.add_argument("--force_refresh", action="store_true")
    parser.add_argument("--no_skip", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--no_quality_check", action="store_true")
    parser.add_argument("--no_filter_rigid_grid", action="store_true")
    parser.add_argument("--low_storage", action="store_true", help="Do not keep downloaded zip/video/draft caches after processing.")
    parser.add_argument("--puzzle_mode", action="store_true", help="Use puzzle-candidate friendly defaults: do not hard-kill grids; classify A/B/C after extraction.")
    parser.add_argument("--clean_output", action="store_true", help="Delete the output_dir before running.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    template_ids = []
    if args.sample_csv:
        template_ids.extend(sample_ids_from_csv(Path(args.sample_csv).resolve(), args.sample_n or 200, args.sample_seed, args.id_column))
    template_ids.extend(parse_ids(args.template_ids))
    if args.puzzle_mode:
        args.no_filter_rigid_grid = True
    if not template_ids:
        raise SystemExit("No template ids provided.")

    output_dir = Path(args.output_dir).resolve()
    if args.clean_output and output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    download_mod = load_module(Path(args.download_script).resolve(), "capcut_detail_download_source")
    extract_mod = load_module(Path(args.extract_script).resolve(), "capcut_puzzle_extract_source")

    detail_rows = collect_template_details(download_mod, template_ids, output_dir)
    write_csv(
        output_dir / "template_detail_status.csv",
        detail_rows,
        ["template_id", "detail_status", "template_url", "video_url", "title", "detail_error", "detail_elapsed_sec"],
    )
    pipeline_csv = build_pipeline_csv(output_dir, detail_rows)
    paths = run_extract_pipeline(extract_mod, pipeline_csv, output_dir, args)
    report_csv = build_report(output_dir, template_ids, detail_rows, paths)

    print("\n========== OUTPUT ==========")
    print(f"Detail status: {output_dir / 'template_detail_status.csv'}")
    print(f"Pipeline CSV:  {pipeline_csv}")
    print(f"Results CSV:   {paths.get('result_csv')}")
    print(f"Frames dir:    {paths.get('frames_dir')}")
    print(f"Issue report:  {report_csv}")


if __name__ == "__main__":
    main()
