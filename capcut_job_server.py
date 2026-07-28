#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import csv
import hmac
import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional
from urllib.parse import quote, unquote, urlparse

from capcut_auto_download_extract import classify_puzzle_candidate


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_JOBS_ROOT = PROJECT_ROOT / "capcut_auto_runs" / "site_jobs"
DEFAULT_DOWNLOAD_SCRIPT = PROJECT_ROOT / "download.py"
DEFAULT_EXTRACT_SCRIPT = PROJECT_ROOT / "capcut_extract_strategy.py"
DEFAULT_MODEL = "gpt-5.4-2026-03-05"
TEMPLATE_ID_RE = re.compile(r"^\d{16,22}$")
URL_RE = re.compile(r"https?://[^\s\"']+")

STEP_DEFS = [
    ("metadata", "获取模板信息"),
    ("draft", "解析 draft 多轨道"),
    ("candidates", "生成差异候选帧"),
    ("rule", "规则召回"),
    ("slots", "SP 槽位复核"),
    ("llm", "LLM Y/N 终判"),
]


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def read_csv_rows(path: Path) -> List[Dict[str, str]]:
    if not path.exists() or path.stat().st_size <= 0:
        return []
    try:
        with open(path, encoding="utf-8-sig", newline="") as f:
            return [dict(row) for row in csv.DictReader(f)]
    except Exception:
        return []


def json_value(value: Any, fallback: Any) -> Any:
    if isinstance(value, (list, dict)):
        return value
    if not value:
        return fallback
    try:
        return json.loads(str(value))
    except Exception:
        return fallback


def safe_number(value: Any, fallback: float = 0.0) -> float:
    try:
        return float(value)
    except Exception:
        return fallback


def redact_text(value: Any) -> str:
    text = str(value or "")
    text = URL_RE.sub("[remote asset URL hidden]", text)
    return text[-4000:]


def unjudgeable_reason(error: Any) -> str:
    text = str(error or "")
    if "JSON" in text or "delimiter" in text or "LLM output" in text:
        return "模型返回格式异常，候选帧和规则结果已保留，可以重新判断。"
    return "视觉模型暂时未能完成判断，候选帧和规则结果已保留。"


def atomic_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def relative_to_job(path_value: Any, job_dir: Path) -> str:
    if not path_value:
        return ""
    path = Path(str(path_value))
    if not path.is_absolute():
        path = job_dir / path
    try:
        return str(path.resolve().relative_to(job_dir.resolve())).replace("\\", "/")
    except Exception:
        return ""


class JobStore:
    def __init__(
        self,
        jobs_root: Path,
        python_bin: Path,
        download_script: Path,
        extract_script: Path,
        model: str,
    ):
        self.jobs_root = jobs_root.resolve()
        self.python_bin = python_bin.absolute()
        self.download_script = download_script.resolve()
        self.extract_script = extract_script.resolve()
        self.model = model
        self.jobs_root.mkdir(parents=True, exist_ok=True)
        self.jobs: Dict[str, Dict[str, Any]] = {}
        self.lock = threading.RLock()
        self.work_queue: queue.Queue[str] = queue.Queue()
        self._load_jobs()
        self.worker = threading.Thread(target=self._worker_loop, name="capcut-job-worker", daemon=True)
        self.worker.start()

    def _load_jobs(self) -> None:
        for state_path in sorted(self.jobs_root.glob("*/job_state.json")):
            try:
                job = json.loads(state_path.read_text(encoding="utf-8"))
                if job.get("status") in {"queued", "running"}:
                    job["status"] = "failed"
                    job["error"] = "本地处理引擎上次运行被中断，可以点击重试。"
                    for step in job.get("steps", []):
                        if step.get("status") == "running":
                            step["status"] = "failed"
                if job.get("status") == "failed" and (job.get("result") or {}).get("rule_frame_path"):
                    candidate_dir = state_path.parent / "llm_candidates" / str(job.get("template_id", ""))
                    candidate_paths = sorted(candidate_dir.glob("*.jpg")) if candidate_dir.exists() else []
                    job.setdefault("result", {})["candidate_paths"] = [str(path) for path in candidate_paths[:5]]
                    job["decision"] = "U"
                    job["decision_source"] = "unjudgeable"
                    job["reason"] = unjudgeable_reason(job.get("error"))
                    job["status"] = "completed"
                    atomic_json(state_path, job)
                self.jobs[str(job["id"])] = job
            except Exception:
                continue

    def _new_steps(self) -> List[Dict[str, Any]]:
        return [
            {
                "key": key,
                "label": label,
                "status": "waiting",
                "summary": "",
                "output": {},
                "started_at": "",
                "finished_at": "",
            }
            for key, label in STEP_DEFS
        ]

    def create(self, template_id: str) -> Dict[str, Any]:
        template_id = str(template_id).strip()
        if not TEMPLATE_ID_RE.fullmatch(template_id):
            raise ValueError(f"模板 ID 格式不正确：{template_id}")
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        job_id = f"{stamp}-{template_id}-{uuid.uuid4().hex[:6]}"
        job = {
            "id": job_id,
            "template_id": template_id,
            "status": "queued",
            "decision": "",
            "decision_source": "",
            "title": "",
            "reason": "",
            "error": "",
            "created_at": now_iso(),
            "updated_at": now_iso(),
            "elapsed_sec": 0,
            "steps": self._new_steps(),
            "result": {},
            "log_tail": [],
        }
        with self.lock:
            self.jobs[job_id] = job
            self._save(job)
        self.work_queue.put(job_id)
        return self.public_job(job)

    def retry(self, job_id: str) -> Dict[str, Any]:
        with self.lock:
            job = self.jobs.get(job_id)
            if not job:
                raise KeyError(job_id)
            if job.get("status") in {"queued", "running"}:
                return self.public_job(job)
            job.update(
                {
                    "status": "queued",
                    "decision": "",
                    "decision_source": "",
                    "reason": "",
                    "error": "",
                    "updated_at": now_iso(),
                    "elapsed_sec": 0,
                    "started_at": "",
                    "finished_at": "",
                    "steps": self._new_steps(),
                    "result": {},
                    "log_tail": [],
                }
            )
            self._save(job)
        self.work_queue.put(job_id)
        return self.public_job(job)

    def list_jobs(self, limit: int = 20) -> List[Dict[str, Any]]:
        with self.lock:
            ordered = sorted(self.jobs.values(), key=lambda item: item.get("created_at", ""), reverse=True)
            return [self.public_job(job) for job in ordered[: max(1, min(limit, 100))]]

    def get(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self.lock:
            job = self.jobs.get(job_id)
            return self.public_job(job) if job else None

    def raw(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self.lock:
            return self.jobs.get(job_id)

    def job_dir(self, job: Dict[str, Any]) -> Path:
        return self.jobs_root / str(job["id"])

    def public_job(self, job: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        if not job:
            return {}
        payload = json.loads(json.dumps(job, ensure_ascii=False))
        payload.pop("started_epoch", None)
        job_id = str(job["id"])
        result = payload.get("result") or {}
        for key in ("best_frame_path", "rule_frame_path"):
            rel = relative_to_job(result.pop(key, ""), self.job_dir(job))
            result[key.replace("_path", "_url")] = (
                f"/api/jobs/{quote(job_id)}/files/{quote(rel, safe='/')}" if rel else ""
            )
        candidate_paths = result.pop("candidate_paths", [])
        result["candidate_urls"] = []
        for value in candidate_paths:
            rel = relative_to_job(value, self.job_dir(job))
            if rel:
                result["candidate_urls"].append(
                    f"/api/jobs/{quote(job_id)}/files/{quote(rel, safe='/')}"
                )
        payload["result"] = result
        return payload

    def _save(self, job: Dict[str, Any]) -> None:
        job["updated_at"] = now_iso()
        atomic_json(self.job_dir(job) / "job_state.json", job)

    def _step(self, job: Dict[str, Any], key: str) -> Dict[str, Any]:
        return next(step for step in job["steps"] if step["key"] == key)

    def _set_step(
        self,
        job: Dict[str, Any],
        key: str,
        status: str,
        summary: str = "",
        output: Optional[Dict[str, Any]] = None,
    ) -> None:
        step = self._step(job, key)
        previous = step.get("status")
        step["status"] = status
        if summary:
            step["summary"] = summary
        if output is not None:
            step["output"] = output
        if status == "running" and not step.get("started_at"):
            step["started_at"] = now_iso()
        if status in {"completed", "failed", "skipped"} and not step.get("finished_at"):
            step["finished_at"] = now_iso()
        if previous != status or summary or output is not None:
            self._save(job)

    def _append_log(self, job: Dict[str, Any], source: str, line: str) -> None:
        text = redact_text(line).strip()
        if not text:
            return
        job["log_tail"].append({"source": source, "text": text})
        job["log_tail"] = job["log_tail"][-80:]

    def _worker_loop(self) -> None:
        while True:
            job_id = self.work_queue.get()
            try:
                self._run(job_id)
            except Exception as exc:
                with self.lock:
                    job = self.jobs.get(job_id)
                    if job:
                        job["status"] = "failed"
                        job["error"] = redact_text(exc)
                        for step in job["steps"]:
                            if step["status"] == "running":
                                step["status"] = "failed"
                                step["summary"] = job["error"]
                        self._save(job)
            finally:
                self.work_queue.task_done()

    def _run_process(
        self,
        job: Dict[str, Any],
        command: List[str],
        source: str,
        refresh,
    ) -> int:
        proc = subprocess.Popen(
            command,
            cwd=str(PROJECT_ROOT),
            env=os.environ.copy(),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None

        def collect_output() -> None:
            for line in proc.stdout:
                with self.lock:
                    self._append_log(job, source, line)

        reader = threading.Thread(target=collect_output, daemon=True)
        reader.start()
        while proc.poll() is None:
            with self.lock:
                refresh()
                self._save(job)
            time.sleep(0.8)
        reader.join(timeout=2)
        with self.lock:
            refresh()
            self._save(job)
        return int(proc.returncode or 0)

    def _run(self, job_id: str) -> None:
        with self.lock:
            job = self.jobs[job_id]
            job["status"] = "running"
            job["started_at"] = now_iso()
            job["started_epoch"] = time.time()
            job["error"] = ""
            self._set_step(job, "metadata", "running", "正在连接模板详情接口")
        job_dir = self.job_dir(job)
        job_dir.mkdir(parents=True, exist_ok=True)
        template_id = str(job["template_id"])

        extract_command = [
            str(self.python_bin),
            str(PROJECT_ROOT / "capcut_auto_download_extract.py"),
            template_id,
            "--output_dir",
            str(job_dir),
            "--download_script",
            str(self.download_script),
            "--extract_script",
            str(self.extract_script),
            "--puzzle_mode",
            "--low_storage",
            "--max_workers_profile",
            "1",
            "--max_workers_extract",
            "1",
            "--max_frames_per_template",
            "1",
        ]

        def refresh_extract() -> None:
            self._refresh_extract_state(job)

        code = self._run_process(job, extract_command, "extract", refresh_extract)
        with self.lock:
            self._refresh_extract_state(job)
            result_rows = read_csv_rows(job_dir / "puzzle_frame_output" / "results.csv")
            result = result_rows[-1] if result_rows else {}
            if code != 0 or not result:
                message = "抽帧流程未产生结果，请展开节点查看运行输出。"
                job["status"] = "failed"
                job["error"] = message
                for key in ("metadata", "draft", "candidates", "rule"):
                    step = self._step(job, key)
                    if step["status"] in {"waiting", "running"}:
                        self._set_step(job, key, "failed", message)
                self._finish_timing(job)
                self._save(job)
                return

            rule = classify_puzzle_candidate(result)
            self._set_step(
                job,
                "rule",
                "completed",
                str(rule.get("puzzle_reason") or "规则评分完成"),
                {
                    "label": rule.get("puzzle_label", ""),
                    "decision": rule.get("puzzle_decision", ""),
                    "score": rule.get("puzzle_score", 0),
                    "reason": rule.get("puzzle_reason", ""),
                    "metrics": {
                        "placeholder_count": result.get("placeholder_count", ""),
                        "effective_slot_count": result.get("effective_slot_count", ""),
                        "text_count": result.get("text_count", ""),
                        "sticker_count": result.get("sticker_count", ""),
                        "layout_spread_score": result.get("layout_spread_score", ""),
                        "collage_variant_score": result.get("collage_variant_score", ""),
                    },
                },
            )
            job["result"] = {
                "rule_label": rule.get("puzzle_label", ""),
                "rule_score": rule.get("puzzle_score", 0),
                "rule_reason": rule.get("puzzle_reason", ""),
                "rule_frame_path": result.get("frame_path", ""),
                "selected_time_s": result.get("selected_time_s", ""),
                "placeholder_count": result.get("placeholder_count", ""),
                "effective_slot_count": result.get("effective_slot_count", ""),
            }
            if rule.get("puzzle_label") == "C_reject":
                self._set_step(job, "slots", "skipped", "规则层已判定为明显不适合")
                self._set_step(job, "llm", "skipped", "未消耗视觉模型请求")
                job["decision"] = "N"
                job["decision_source"] = "rule"
                job["reason"] = str(rule.get("puzzle_reason") or "规则拒绝")
                job["status"] = "completed"
                self._finish_timing(job)
                self._save(job)
                return

            self._set_step(job, "slots", "running", "正在识别独立、可替换照片槽位")
            self._set_step(job, "llm", "running", "视觉模型正在比较候选帧")

        llm_command = [
            str(self.python_bin),
            str(PROJECT_ROOT / "capcut_llm_judge.py"),
            "--run_dir",
            str(job_dir),
            "--template_id",
            template_id,
            "--limit",
            "1",
            "--max_candidates",
            "5",
            "--include_review",
            "--force",
            "--model",
            self.model,
            "--extract_script",
            str(self.extract_script),
        ]

        def refresh_llm() -> None:
            self._refresh_llm_state(job)

        llm_code = self._run_process(job, llm_command, "llm", refresh_llm)
        with self.lock:
            self._refresh_llm_state(job)
            rows = read_csv_rows(job_dir / "llm_judgements.csv")
            llm = rows[-1] if rows else {}
            if llm_code != 0 or not llm or llm.get("status") != "ok":
                message = str(llm.get("error") or "视觉模型未返回有效结果，请稍后重试。")
                job["error"] = redact_text(message)
                for key in ("slots", "llm"):
                    if self._step(job, key)["status"] == "running":
                        self._set_step(job, key, "failed", job["error"])
                if job.get("result", {}).get("rule_frame_path"):
                    job["status"] = "completed"
                    job["decision"] = "U"
                    job["decision_source"] = "unjudgeable"
                    job["reason"] = unjudgeable_reason(message)
                else:
                    job["status"] = "failed"
                self._finish_timing(job)
                self._save(job)
                return

            decision = str(llm.get("llm_decision") or "").strip().upper()
            job["decision"] = decision if decision in {"Y", "N"} else "N"
            job["decision_source"] = "llm"
            job["reason"] = str(llm.get("llm_reason") or "")
            job["status"] = "completed"
            job["result"].update(
                {
                    "best_frame_path": llm.get("best_frame_path", ""),
                    "candidate_paths": json_value(llm.get("candidate_frame_paths_json"), []),
                    "candidate_summary": json_value(llm.get("candidate_summary_json"), []),
                    "confidence": llm.get("llm_confidence", ""),
                    "risk_level": llm.get("risk_level", ""),
                    "risk_tags": json_value(llm.get("risk_tags_json"), []),
                    "slot_quality": llm.get("slot_quality", ""),
                    "slot_reason": llm.get("slot_reason", ""),
                    "slot_analysis": json_value(llm.get("slot_analysis_json"), {}),
                }
            )
            self._finish_timing(job)
            self._save(job)

    def _finish_timing(self, job: Dict[str, Any]) -> None:
        started = job.get("started_epoch")
        if started:
            job["elapsed_sec"] = round(time.time() - safe_number(started), 1)
        elif job.get("started_at"):
            job["elapsed_sec"] = max(0, round(time.time() - self.job_dir(job).stat().st_mtime, 1))
        job["finished_at"] = now_iso()

    def _refresh_extract_state(self, job: Dict[str, Any]) -> None:
        job_dir = self.job_dir(job)
        details = read_csv_rows(job_dir / "template_detail_status.csv")
        if details:
            row = details[-1]
            job["title"] = str(row.get("title") or "")
            if row.get("detail_status") == "ok":
                self._set_step(
                    job,
                    "metadata",
                    "completed",
                    "模板信息与素材地址已获取",
                    {
                        "template_id": row.get("template_id", ""),
                        "title": row.get("title", ""),
                        "detail_status": row.get("detail_status", ""),
                        "has_template_package": bool(row.get("template_url")),
                        "has_preview_video": bool(row.get("video_url")),
                        "elapsed_sec": row.get("detail_elapsed_sec", ""),
                    },
                )
                if self._step(job, "draft")["status"] == "waiting":
                    self._set_step(job, "draft", "running", "正在下载并解析草稿工程")
            elif self._step(job, "metadata")["status"] != "failed":
                self._set_step(
                    job,
                    "metadata",
                    "failed",
                    str(row.get("detail_error") or "模板详情不可用"),
                    {
                        "template_id": row.get("template_id", ""),
                        "detail_status": row.get("detail_status", ""),
                        "error": row.get("detail_error", ""),
                    },
                )

        profiles = read_csv_rows(job_dir / "puzzle_frame_output" / "profile" / "template_profile.csv")
        if profiles:
            row = profiles[-1]
            self._set_step(
                job,
                "draft",
                "completed",
                "多轨道结构与可变素材已解析",
                {
                    key: row.get(key, "")
                    for key in (
                        "status",
                        "duration_s",
                        "track_slot_count",
                        "track_text_slot_count",
                        "track_image_slot_count",
                        "track_video_slot_count",
                        "mutable_unique_slot_count",
                        "peak_active_count",
                    )
                },
            )
            if self._step(job, "candidates")["status"] == "waiting":
                self._set_step(job, "candidates", "running", "正在计算候选时间窗并抽帧")

        candidates = read_csv_rows(
            job_dir / "puzzle_frame_output" / "calibration" / "candidates_scored.csv"
        )
        if candidates and self._step(job, "candidates")["status"] in {"waiting", "running"}:
            self._set_step(
                job,
                "candidates",
                "running",
                f"已评分 {len(candidates)} 个时间窗，正在生成帧",
                {
                    "scored_candidate_count": len(candidates),
                    "top_candidates": [
                        {
                            "candidate_id": row.get("candidate_id", ""),
                            "time_s": row.get("candidate_selected_time_s", row.get("interval_mid_s", "")),
                            "distribution_score": row.get("distribution_score", ""),
                            "effective_slot_count": row.get("effective_slot_count", ""),
                        }
                        for row in sorted(
                            candidates,
                            key=lambda item: safe_number(item.get("distribution_score")),
                            reverse=True,
                        )[:5]
                    ],
                },
            )

        results = read_csv_rows(job_dir / "puzzle_frame_output" / "results.csv")
        if results:
            row = results[-1]
            self._set_step(
                job,
                "candidates",
                "completed",
                "候选时间窗评分与代表帧抽取完成",
                {
                    "status": row.get("status", ""),
                    "candidate_count_all": row.get("candidate_count_all", ""),
                    "selected_time_s": row.get("selected_time_s", ""),
                    "selection_reason": row.get("selection_reason", ""),
                    "distribution_score": row.get("distribution_score", ""),
                    "effective_slot_count": row.get("effective_slot_count", ""),
                },
            )
            if self._step(job, "rule")["status"] == "waiting":
                self._set_step(job, "rule", "running", "正在根据拼图策略计算 A/B/C")

    def _refresh_llm_state(self, job: Dict[str, Any]) -> None:
        job_dir = self.job_dir(job)
        candidate_dir = job_dir / "llm_candidates" / str(job["template_id"])
        candidate_paths = sorted(candidate_dir.glob("*.jpg")) if candidate_dir.exists() else []
        if candidate_paths:
            job.setdefault("result", {})["candidate_paths"] = [str(path) for path in candidate_paths[:5]]
            output = dict(self._step(job, "candidates").get("output") or {})
            output["llm_candidate_count"] = len(candidate_paths)
            output["llm_candidate_files"] = [path.name for path in candidate_paths[:5]]
            self._set_step(
                job,
                "candidates",
                "completed",
                f"已准备 {len(candidate_paths)} 张差异候选供视觉模型比较",
                output,
            )

        rows = read_csv_rows(job_dir / "llm_judgements.csv")
        if not rows:
            return
        llm = rows[-1]
        if llm.get("status") != "ok":
            saved_paths = json_value(llm.get("candidate_frame_paths_json"), [])
            if saved_paths:
                job.setdefault("result", {})["candidate_paths"] = saved_paths[:5]
            saved_summary = json_value(llm.get("candidate_summary_json"), [])
            if saved_summary:
                job.setdefault("result", {})["candidate_summary"] = saved_summary[:5]
            return
        slot_analysis = json_value(llm.get("slot_analysis_json"), {})
        self._set_step(
            job,
            "slots",
            "completed",
            str(llm.get("slot_reason") or "槽位分析完成"),
            {
                "quality": llm.get("slot_quality", ""),
                "reason": llm.get("slot_reason", ""),
                "valid_photo_slot_count": slot_analysis.get("valid_photo_slot_count", 0),
                "replaceable_photo_slot_count": slot_analysis.get("replaceable_photo_slot_count", 0),
                "fake_or_merged_slot_count": slot_analysis.get("fake_or_merged_slot_count", 0),
                "has_independent_slots": slot_analysis.get("has_independent_slots", False),
                "slots": slot_analysis.get("slots", []),
            },
        )
        self._set_step(
            job,
            "llm",
            "completed",
            str(llm.get("llm_reason") or "视觉模型终判完成"),
            {
                "decision": llm.get("llm_decision", ""),
                "confidence": llm.get("llm_confidence", ""),
                "best_candidate": llm.get("best_candidate_label", ""),
                "risk_level": llm.get("risk_level", ""),
                "risk_tags": json_value(llm.get("risk_tags_json"), []),
                "reason": llm.get("llm_reason", ""),
            },
        )


def make_handler(
    store: JobStore,
    allowed_origins: Iterable[str],
    api_token: str = "",
    max_active_jobs: int = 2,
    max_jobs_per_hour: int = 20,
    max_request_ids: int = 3,
):
    allowed = {origin.rstrip("/") for origin in allowed_origins if origin}
    api_token = str(api_token or "")
    max_active_jobs = max(1, int(max_active_jobs))
    max_jobs_per_hour = max(1, int(max_jobs_per_hour))
    max_request_ids = max(1, min(int(max_request_ids), 10))

    def capacity_error(requested_jobs: int = 1) -> str:
        cutoff = time.time() - 3600
        with store.lock:
            active = sum(
                1
                for job in store.jobs.values()
                if job.get("status") in {"queued", "running"}
            )
            recent = 0
            for job in store.jobs.values():
                try:
                    created = datetime.fromisoformat(str(job.get("created_at", ""))).timestamp()
                except Exception:
                    continue
                if created >= cutoff:
                    recent += 1
        if active + requested_jobs > max_active_jobs:
            return f"当前已有 {active} 个任务运行或排队，请稍后再试。"
        if recent + requested_jobs > max_jobs_per_hour:
            return f"已达到每小时 {max_jobs_per_hour} 个任务的公开服务限额。"
        return ""

    class Handler(BaseHTTPRequestHandler):
        server_version = "CapCutJobServer/1.0"

        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _origin(self) -> str:
            return str(self.headers.get("Origin") or "").rstrip("/")

        def _origin_allowed(self) -> bool:
            origin = self._origin()
            return not origin or origin in allowed

        def _authorized(self, path: str) -> bool:
            if not api_token or path == "/api/health":
                return True
            provided = str(self.headers.get("X-FramePick-Token") or "")
            return hmac.compare_digest(provided, api_token)

        def _cors(self) -> None:
            origin = self._origin()
            if origin and origin in allowed:
                self.send_header("Access-Control-Allow-Origin", origin)
                self.send_header("Vary", "Origin")
            self.send_header("Access-Control-Allow-Private-Network", "true")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, X-FramePick-Token")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")

        def _json(self, status: int, payload: Any) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self._cors()
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_OPTIONS(self) -> None:
            if not self._origin_allowed():
                self.send_response(403)
                self.end_headers()
                return
            self.send_response(204)
            self._cors()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:
            if not self._origin_allowed():
                self._json(403, {"error": "origin_not_allowed"})
                return
            parsed = urlparse(self.path)
            if not self._authorized(parsed.path):
                self._json(401, {"error": "unauthorized"})
                return
            if parsed.path == "/api/health":
                self._json(
                    200,
                    {
                        "ok": True,
                        "engine": "CapCut Template Lab",
                        "llm_configured": bool(os.environ.get("GPT_AK")),
                        "queued": store.work_queue.qsize(),
                        "time": now_iso(),
                    },
                )
                return
            if parsed.path == "/api/jobs":
                self._json(200, {"jobs": store.list_jobs()})
                return

            match = re.fullmatch(r"/api/jobs/([^/]+)", parsed.path)
            if match:
                job = store.get(unquote(match.group(1)))
                if not job:
                    self._json(404, {"error": "job_not_found"})
                    return
                self._json(200, {"job": job})
                return

            file_match = re.fullmatch(r"/api/jobs/([^/]+)/files/(.+)", parsed.path)
            if file_match:
                job_id = unquote(file_match.group(1))
                rel = unquote(file_match.group(2))
                job = store.raw(job_id)
                if not job:
                    self.send_error(404)
                    return
                job_dir = store.job_dir(job).resolve()
                target = (job_dir / rel).resolve()
                try:
                    target.relative_to(job_dir)
                except Exception:
                    self.send_error(403)
                    return
                if not target.exists() or not target.is_file():
                    self.send_error(404)
                    return
                body = target.read_bytes()
                content_type = "image/jpeg" if target.suffix.lower() in {".jpg", ".jpeg"} else "application/octet-stream"
                self.send_response(200)
                self._cors()
                self.send_header("Content-Type", content_type)
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self._json(404, {"error": "not_found"})

        def do_POST(self) -> None:
            if not self._origin_allowed():
                self._json(403, {"error": "origin_not_allowed"})
                return
            parsed = urlparse(self.path)
            if not self._authorized(parsed.path):
                self._json(401, {"error": "unauthorized"})
                return
            length = min(int(self.headers.get("Content-Length") or 0), 32_768)
            try:
                payload = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
            except Exception:
                self._json(400, {"error": "invalid_json"})
                return

            if parsed.path == "/api/jobs":
                template_ids = payload.get("template_ids", [])
                if isinstance(template_ids, str):
                    template_ids = re.split(r"[\s,]+", template_ids)
                if not isinstance(template_ids, list):
                    self._json(400, {"error": "template_ids_must_be_a_list"})
                    return
                template_ids = list(dict.fromkeys(str(item).strip() for item in template_ids if str(item).strip()))
                if not template_ids or len(template_ids) > max_request_ids:
                    self._json(400, {"error": f"一次请输入 1 到 {max_request_ids} 个模板 ID"})
                    return
                limit_error = capacity_error(len(template_ids))
                if limit_error:
                    self._json(429, {"error": limit_error})
                    return
                try:
                    jobs = [store.create(template_id) for template_id in template_ids]
                except ValueError as exc:
                    self._json(400, {"error": str(exc)})
                    return
                self._json(202, {"jobs": jobs})
                return

            retry_match = re.fullmatch(r"/api/jobs/([^/]+)/retry", parsed.path)
            if retry_match:
                limit_error = capacity_error()
                if limit_error:
                    self._json(429, {"error": limit_error})
                    return
                try:
                    job = store.retry(unquote(retry_match.group(1)))
                except KeyError:
                    self._json(404, {"error": "job_not_found"})
                    return
                self._json(202, {"job": job})
                return
            self._json(404, {"error": "not_found"})

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="Local job API for the deployed CapCut Template Lab site.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--jobs-root", type=Path, default=DEFAULT_JOBS_ROOT)
    parser.add_argument("--python-bin", type=Path, default=Path(sys.executable))
    parser.add_argument("--download-script", type=Path, default=DEFAULT_DOWNLOAD_SCRIPT)
    parser.add_argument("--extract-script", type=Path, default=DEFAULT_EXTRACT_SCRIPT)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--allow-origin", action="append", default=["http://localhost:3000"])
    parser.add_argument("--api-token", default=os.environ.get("FRAMEPICK_API_TOKEN", ""))
    parser.add_argument(
        "--max-active-jobs",
        type=int,
        default=int(os.environ.get("FRAMEPICK_MAX_ACTIVE_JOBS", "2")),
    )
    parser.add_argument(
        "--max-jobs-per-hour",
        type=int,
        default=int(os.environ.get("FRAMEPICK_MAX_JOBS_PER_HOUR", "20")),
    )
    parser.add_argument(
        "--max-request-ids",
        type=int,
        default=int(os.environ.get("FRAMEPICK_MAX_REQUEST_IDS", "3")),
    )
    args = parser.parse_args()

    store = JobStore(
        jobs_root=args.jobs_root,
        python_bin=args.python_bin,
        download_script=args.download_script,
        extract_script=args.extract_script,
        model=args.model,
    )
    server = ThreadingHTTPServer(
        (args.host, args.port),
        make_handler(
            store,
            args.allow_origin,
            api_token=args.api_token,
            max_active_jobs=args.max_active_jobs,
            max_jobs_per_hour=args.max_jobs_per_hour,
            max_request_ids=args.max_request_ids,
        ),
    )
    print(f"CapCut job API: http://{args.host}:{args.port}")
    print(f"Jobs root: {store.jobs_root}")
    print(f"LLM configured: {bool(os.environ.get('GPT_AK'))}")
    server.serve_forever()


if __name__ == "__main__":
    main()
