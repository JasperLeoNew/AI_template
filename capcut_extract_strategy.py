#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CapCut 拼图玩法候选画面抽帧 pipeline（纯规则 + 分布校准 + 可恢复下载）

核心目标
1. 从 CSV 读取 template_id / zip_url / video_url。
2. 第一阶段只下载 draft zip，解压 template.json，按多轨道时间轴生成候选画面。
3. 基于全量样本分布自动校准“头部候选阈值”和“文字优先容忍 gap”，避免手拍阈值。
4. 第二阶段只为需要抽帧的模板下载 video，按候选时间点抽帧。
5. 下载支持缓存、断点续传、重试、内容长度校验、zip/video 校验；中断后可直接继续跑。

依赖
- Python 3.9+
- pandas requests Pillow tqdm
- ffmpeg / ffprobe 已安装并在 PATH 中

常用命令
python capcut_puzzle_frame_pipeline.py --csv_path template_details.csv --project_root . --mode all
python capcut_puzzle_frame_pipeline.py --csv_path template_details.csv --mode profile
python capcut_puzzle_frame_pipeline.py --csv_path template_details.csv --mode extract
python capcut_puzzle_frame_pipeline.py --csv_path template_details.csv --template_id 123 --mode all
python capcut_puzzle_frame_pipeline.py --csv_path template_details.csv --mode all --max_frames_per_template 2
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import re
import shutil
import subprocess
import tempfile
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
from urllib.parse import urlparse

import pandas as pd
import requests
from PIL import Image, ImageStat
from tqdm import tqdm


# =============================================================================
# 默认配置
# =============================================================================

DEFAULT_CONFIG: Dict[str, Any] = {
    # 输入/输出
    "csv_path": "template_details.csv",
    "project_root": ".",
    "cache_root": ".puzzle_cache",
    "out_root": "puzzle_frame_output",

    # 列名自动识别候选
    "template_id_candidates": ["template_id", "templateid", "tpl_id", "id"],
    "zip_url_candidates": ["zip_url", "draft_zip", "draft_url", "zip", "template_zip_url"],
    "video_url_candidates": ["video_url", "source_video", "src_video", "video", "render_url", "render_tos_url"],

    # 下载
    "download_timeout": (10, 90),
    "download_retries": 5,
    "download_backoff_base": 1.7,
    "download_jitter_sec": 0.25,
    "chunk_size": 1024 * 512,
    "force_refresh": False,
    "validate_cached_assets": True,
    "keep_cache": True,
    "cleanup_workdirs": True,
    "low_storage": False,
    "keep_zip_cache": True,
    "keep_draft_cache": True,
    "keep_video_cache": True,

    # 并发
    "max_workers_profile": 4,
    "max_workers_extract": 3,

    # template.json 解析
    "include_hidden_tracks": False,
    "count_only_visible_segments": True,
    "count_video_as_visual": True,
    "count_canvas_as_visual": False,
    "include_zero_duration_segment": False,
    "time_scale": "auto",  # auto / microsecond / second

    # 候选生成
    "min_interval_duration_sec": 0.08,
    "min_safe_window_sec": 0.025,
    "cut_guard_sec": 0.03,
    "transition_guard_sec": 0.18,
    "strong_transition_guard_sec": 0.30,
    "animation_guard_head_sec": 0.10,
    "animation_guard_tail_sec": 0.12,
    "transition_keywords": [
        "fade", "dissolve", "black", "white", "flash", "blink", "transition",
        "outro", "intro", "wipe", "zoom", "blur", "mask", "slide", "glitch",
        "淡出", "淡入", "转场", "黑场", "白场", "闪黑", "闪白", "模糊", "擦除", "入场", "出场"
    ],

    # 抽帧时间点策略：参考字体尾帧脚本，优先抽“稳定窗口的尾部完成帧”，而不是窗口中点。
    # CapCut 多轨模板通常在片段尾部最接近最终构图；只保留小 backoff，转场/动效通过 avoid window 与 retry 兜底。
    "candidate_time_strategy": "tail",  # tail / center62
    "tail_backoff_sec": 0.02,
    "tail_min_backoff_sec": 0.001,
    "tail_max_backoff_sec": 0.08,
    "tail_full_backoff_min_duration_sec": 0.08,

    # 模板内最终选择：如果候选分数接近，优先更靠后的“完整构图帧”，但仍要求复杂度接近峰值。
    "prefer_later_complete_frame": True,
    "later_close_score_delta": 0.045,
    "later_gap_to_peak_cap": 0.22,

    # 分布校准
    "head_policy": "auto",  # auto / fixed_quantile / no_global_filter
    "fixed_head_quantile": 0.85,
    "small_sample_n": 25,
    "min_head_share": 0.08,
    "max_head_share": 0.35,
    "text_gap_max_cap": 0.38,
    "text_gap_min_cap": 0.05,
    "close_score_delta_cap": 0.12,

    # 最终选择
    "prefer_text": True,
    "max_frames_per_template": 1,
    # 整体批处理限制：mode=all/profile/extract 时，每次最多处理 N 个“尚未完成”的模板；0 表示不限制。
    # mode=all 会把 JSON 识别 + 抽帧限定在同一批 N 个模板内。
    "run_limit": 1000,
    # 兼容旧参数：只限制 extract 阶段。一般建议用 run_limit，不建议单独改 extract_limit。
    "extract_limit": 0,
    "min_time_gap_between_frames_sec": 1.20,
    "max_active_segment_jaccard": 0.72,

    # 刚性多宫格过滤：过滤类似 2xN/3xN 方方正正、无旋转、尺寸一致的网格截图；保留有旋转/错落/文字装饰的拼贴。
    "filter_rigid_grid": True,
    # v7：不再只靠固定 rigid_grid_score；先从 JSON 几何里估计有效 slot，再由全量候选分布动态校准规则布局阈值。
    "use_dynamic_layout_thresholds": True,
    "rigid_grid_min_placeholders": 3,
    "rigid_grid_score_threshold": 0.72,
    "rigid_grid_variant_keep_threshold": 0.32,
    "min_effective_slot_count_for_puzzle": 2,
    "regular_layout_min_effective_slots": 3,
    "background_like_center_abs_threshold": 0.10,
    "background_like_scale_threshold": 0.86,
    "single_overlay_iou_threshold": 0.68,
    "single_overlay_spread_threshold": 0.16,

    # 拼图完整性过滤：排除单图模板、候选图块太少，以及抽帧后大面积空白/黑底未铺满的画面。
    "filter_single_image_template": True,
    "min_placeholder_count_for_puzzle": 2,
    "min_active_count_for_puzzle": 2,
    # 选 1 张最终图时，内部最多尝试多少个候选作为 fallback；只有通过质量/完整性检查的才会落结果。
    "candidate_fallback_pool_size": 8,

    # 完整构图过滤：多图拼贴通常应在所有占位图都出现后才算可抽帧；避免抽到 2x2 里只出现 3 格的半成品。
    "filter_incomplete_placeholder_stage": True,
    "complete_stage_strict_peak_leq": 6,
    "min_placeholder_peak_ratio": 0.90,
    "max_missing_placeholders_large_template": 1,

    # 像素级空洞过滤：识别大块纯黑/纯白/纯色低纹理区域，尤其是右下角/底部缺图这种未完成帧。
    "enable_large_uniform_blank_region_check": True,
    "blank_region_grid_size": 8,
    "blank_region_luma_dark_threshold": 28,
    "blank_region_luma_white_threshold": 242,
    "blank_region_std_threshold": 8.0,
    "blank_region_min_area_ratio": 0.18,
    "blank_region_min_bbox_area_ratio": 0.20,
    "blank_region_min_touch_border_count": 1,

    # 抽帧质量检查
    "enable_frame_quality_check": True,
    # v7：过暗画面过滤。首次 batch 用 bootstrap floor；之后自动从 frame_quality_metrics.csv 学习下尾阈值。
    "enable_dark_aesthetic_filter": True,
    "min_mean_luma_threshold": 28.0,
    "frame_quality_dark_quantile": 0.08,
    "frame_quality_min_sample": 80,
    "black_luma_mean_threshold": 10.0,
    "black_nonblack_ratio_threshold": 0.01,
    "white_luma_mean_threshold": 246.0,
    "white_nonwhite_ratio_threshold": 0.01,
    "pixel_luma_dark_threshold": 18,
    "pixel_luma_white_threshold": 238,
    "low_contrast_std_threshold": 3.0,
    # 尾帧策略下，失败重试优先继续向前回退，避免 +offset 直接踩到出场转场。
    "frame_retry_offsets_sec": [0.0, -0.06, -0.12, -0.20, -0.32, -0.50, -0.75, 0.06, 0.12],
    "jpeg_quality": 2,
    # 视觉完整性：用像素级 informative bbox 过滤“上半部分有图、下半部分大片黑/白空白”的未完成帧。
    "enable_visual_completeness_check": True,
    "informative_dark_threshold": 22,
    "informative_white_threshold": 242,
    "min_informative_pixel_ratio": 0.20,
    "min_content_bbox_width_ratio": 0.58,
    "min_content_bbox_height_ratio": 0.62,
    "max_bottom_blank_ratio": 0.42,
    "max_top_blank_ratio": 0.48,

    # 日志/断点
    "skip_if_result_exists": True,
    "write_debug_json": True,
}

WRITE_LOCK = threading.Lock()


# =============================================================================
# 数据结构
# =============================================================================

@dataclass
class TemplateRow:
    template_id: str
    zip_url: str
    video_url: str
    source_row_index: int = -1


@dataclass
class VisualSegment:
    segment_uid: str
    track_index: int
    track_type: str
    segment_index: int
    segment_id: str
    material_id: str
    material_pool: str
    material_type: str
    visual_type: str
    start_s: float
    end_s: float
    duration_s: float
    visible: bool
    name: str = ""
    path: str = ""
    text_preview: str = ""
    animation_names: List[str] = field(default_factory=list)
    effect_names: List[str] = field(default_factory=list)
    raw_refs: List[str] = field(default_factory=list)
    x: float = 0.0
    y: float = 0.0
    scale_x: float = 1.0
    scale_y: float = 1.0
    rotation: float = 0.0

    @property
    def is_placeholder(self) -> bool:
        # 拼图玩法里，image/video 通常代表用户素材占位或主视觉承载。纯规则下无法 100% 判断是否可替换，
        # 因此先按 image/video 计入 placeholder-like 元素，并在输出里保留明细供复核。
        return self.visual_type in {"image", "video"}

    @property
    def has_motion_or_effect(self) -> bool:
        return bool(self.animation_names or self.effect_names)

    def to_public_dict(self) -> Dict[str, Any]:
        return {
            "segment_uid": self.segment_uid,
            "track_index": self.track_index,
            "track_type": self.track_type,
            "segment_index": self.segment_index,
            "segment_id": self.segment_id,
            "material_id": self.material_id,
            "material_pool": self.material_pool,
            "material_type": self.material_type,
            "visual_type": self.visual_type,
            "start_s": round(self.start_s, 6),
            "end_s": round(self.end_s, 6),
            "duration_s": round(self.duration_s, 6),
            "name": self.name,
            "text_preview": self.text_preview,
            "animation_names": self.animation_names,
            "effect_names": self.effect_names,
            "x": round(self.x, 4),
            "y": round(self.y, 4),
            "scale_x": round(self.scale_x, 4),
            "scale_y": round(self.scale_y, 4),
            "rotation": round(self.rotation, 4),
        }


@dataclass
class CandidateInterval:
    template_id: str
    candidate_id: str
    start_s: float
    end_s: float
    mid_s: float
    duration_s: float
    active_segments: List[VisualSegment]
    avoid_windows: List[Tuple[float, float, str]]
    safe_windows: List[Tuple[float, float]]
    selected_time_s: Optional[float]
    peak_active_count: int
    avg_overlap_count: float

    def breakdown(self) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for s in self.active_segments:
            out[s.visual_type] = out.get(s.visual_type, 0) + 1
        return out

    @property
    def active_count(self) -> int:
        return len(self.active_segments)

    @property
    def text_count(self) -> int:
        return sum(1 for s in self.active_segments if s.visual_type == "text")

    @property
    def sticker_count(self) -> int:
        return sum(1 for s in self.active_segments if s.visual_type == "sticker")

    @property
    def image_count(self) -> int:
        return sum(1 for s in self.active_segments if s.visual_type == "image")

    @property
    def video_count(self) -> int:
        return sum(1 for s in self.active_segments if s.visual_type == "video")

    @property
    def placeholder_count(self) -> int:
        return sum(1 for s in self.active_segments if s.is_placeholder)

    @property
    def type_diversity(self) -> int:
        return len({s.visual_type for s in self.active_segments})

    @property
    def has_text(self) -> bool:
        return self.text_count > 0

    @property
    def safe_window_duration(self) -> float:
        return sum(max(0.0, r - l) for l, r in self.safe_windows)

    @property
    def active_segment_uids(self) -> List[str]:
        return sorted({s.segment_uid for s in self.active_segments})

    @property
    def relative_gap_to_peak(self) -> float:
        if self.peak_active_count <= 0:
            return 0.0
        return max(0.0, 1.0 - float(self.active_count) / float(self.peak_active_count))

    def to_row(self) -> Dict[str, Any]:
        bd = self.breakdown()
        lm = compute_layout_metrics_for_segments(self.active_segments, DEFAULT_CONFIG)
        return {
            "template_id": self.template_id,
            "candidate_id": self.candidate_id,
            "interval_start_s": round(self.start_s, 6),
            "interval_end_s": round(self.end_s, 6),
            "interval_mid_s": round(self.mid_s, 6),
            "interval_duration_s": round(self.duration_s, 6),
            "selected_time_s": round(self.selected_time_s, 6) if self.selected_time_s is not None else "",
            "safe_window_duration_s": round(self.safe_window_duration, 6),
            "active_count": self.active_count,
            "text_count": self.text_count,
            "sticker_count": self.sticker_count,
            "image_count": self.image_count,
            "video_count": self.video_count,
            "placeholder_count": self.placeholder_count,
            "effective_slot_count": lm.get("effective_slot_count", self.placeholder_count),
            "background_like_count": lm.get("background_like_count", 0),
            "raw_placeholder_n": lm.get("raw_placeholder_n", self.placeholder_count),
            "max_slot_iou": lm.get("max_slot_iou", 0.0),
            "mean_slot_iou": lm.get("mean_slot_iou", 0.0),
            "layout_spread_score": lm.get("layout_spread_score", 0.0),
            "is_single_or_overlay_layout": lm.get("is_single_or_overlay_layout", 0),
            "is_regular_split_layout": lm.get("is_regular_split_layout", 0),
            "layout_reject_reason": lm.get("layout_reject_reason", ""),
            "type_diversity": self.type_diversity,
            "has_text": int(self.has_text),
            "peak_active_count": self.peak_active_count,
            "avg_overlap_count": round(self.avg_overlap_count, 6),
            "relative_gap_to_peak": round(self.relative_gap_to_peak, 6),
            "rigid_grid_score": lm.get("rigid_grid_score", 0.0),
            "collage_variant_score": lm.get("collage_variant_score", 0.0),
            "is_rigid_grid": lm.get("is_rigid_grid", 0),
            "grid_occupancy": lm.get("grid_occupancy", 0.0),
            "row_col_alignment_score": lm.get("row_col_alignment_score", 0.0),
            "axis_aligned_fraction": lm.get("axis_aligned_fraction", 0.0),
            "scale_uniformity_score": lm.get("scale_uniformity_score", 0.0),
            "x_cluster_count": lm.get("x_cluster_count", 0),
            "y_cluster_count": lm.get("y_cluster_count", 0),
            "rigid_grid_reason": lm.get("rigid_grid_reason", ""),
            "breakdown_json": json.dumps(bd, ensure_ascii=False),
            "active_segment_uids_json": json.dumps(self.active_segment_uids, ensure_ascii=False),
            "active_segments_json": json.dumps([s.to_public_dict() for s in self.active_segments], ensure_ascii=False),
            "avoid_windows_json": json.dumps([
                {"start_s": round(a, 6), "end_s": round(b, 6), "reason": reason}
                for a, b, reason in self.avoid_windows
            ], ensure_ascii=False),
            "safe_windows_json": json.dumps([
                {"start_s": round(a, 6), "end_s": round(b, 6)} for a, b in self.safe_windows
            ], ensure_ascii=False),
        }



# =============================================================================
# 刚性多宫格 / 拼贴变体识别
# =============================================================================

def _safe_float_list(values: Iterable[Any]) -> List[float]:
    out: List[float] = []
    for v in values:
        try:
            f = float(v)
            if math.isfinite(f):
                out.append(f)
        except Exception:
            pass
    return out


def _cv(values: Sequence[float]) -> float:
    xs = _safe_float_list(values)
    if len(xs) < 2:
        return 0.0
    m = sum(xs) / len(xs)
    if abs(m) < 1e-9:
        return 0.0
    var = sum((x - m) ** 2 for x in xs) / len(xs)
    return math.sqrt(var) / abs(m)


def _cluster_1d(values: Sequence[float], tol: Optional[float] = None) -> List[float]:
    xs = sorted(_safe_float_list(values))
    if not xs:
        return []
    rng = max(xs) - min(xs)
    if tol is None:
        # CapCut transform 通常是归一化/画布坐标；用相对容差更稳。极小范围时保留最小容差。
        tol = max(0.015, rng * 0.055)
    clusters: List[List[float]] = [[xs[0]]]
    for x in xs[1:]:
        center = sum(clusters[-1]) / len(clusters[-1])
        if abs(x - center) <= tol:
            clusters[-1].append(x)
        else:
            clusters.append([x])
    return [sum(c) / len(c) for c in clusters]


def _regular_gap_score(centers: Sequence[float]) -> float:
    cs = sorted(_safe_float_list(centers))
    if len(cs) < 3:
        return 0.55 if len(cs) == 2 else 0.0
    gaps = [b - a for a, b in zip(cs, cs[1:]) if b > a]
    if len(gaps) < 2:
        return 0.0
    return max(0.0, 1.0 - min(1.0, _cv(gaps) / 0.35))


def _axis_aligned_score(rotations: Sequence[float]) -> Tuple[float, float]:
    rs = _safe_float_list(rotations)
    if not rs:
        return 1.0, 0.0
    def dist_to_axis(r: float) -> float:
        # 计算到 0/90/180/270 的最小距离。绝大多数模板旋转是角度制。
        r = abs(r) % 360.0
        return min(abs(r - a) for a in [0.0, 90.0, 180.0, 270.0, 360.0])
    dists = [dist_to_axis(r) for r in rs]
    axis_frac = sum(1 for d in dists if d <= 2.5) / max(1, len(dists))
    max_non_axis = max(dists) if dists else 0.0
    return axis_frac, max_non_axis



def _rect_from_segment(s: VisualSegment) -> Tuple[float, float, float, float]:
    # CapCut 坐标是归一化坐标；这里不追求像素精确，只用于判定“是否同一区域/是否规则分格”。
    w = max(0.02, min(3.0, abs(float(s.scale_x or 1.0))))
    h = max(0.02, min(3.0, abs(float(s.scale_y or 1.0))))
    x = float(s.x or 0.0)
    y = float(s.y or 0.0)
    return (x - w / 2.0, y - h / 2.0, x + w / 2.0, y + h / 2.0)


def _rect_iou(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    aa = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    bb = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    return inter / max(1e-9, aa + bb - inter)


def _is_background_like_slot(s: VisualSegment, cfg: Dict[str, Any]) -> bool:
    center_thr = float(cfg.get("background_like_center_abs_threshold", 0.10))
    scale_thr = float(cfg.get("background_like_scale_threshold", 0.86))
    return (
        s.is_placeholder
        and abs(float(s.x or 0.0)) <= center_thr
        and abs(float(s.y or 0.0)) <= center_thr
        and max(abs(float(s.scale_x or 1.0)), abs(float(s.scale_y or 1.0))) >= scale_thr
    )


def _slot_pair_metrics(slots: Sequence[VisualSegment]) -> Dict[str, Any]:
    n = len(slots)
    if n < 2:
        return {"max_slot_iou": 0.0, "mean_slot_iou": 0.0, "min_center_distance": 0.0, "mean_center_distance": 0.0, "layout_spread_score": 0.0}
    rects = [_rect_from_segment(s) for s in slots]
    ious: List[float] = []
    dists: List[float] = []
    for i in range(n):
        for j in range(i + 1, n):
            ious.append(_rect_iou(rects[i], rects[j]))
            d = math.sqrt((float(slots[i].x) - float(slots[j].x)) ** 2 + (float(slots[i].y) - float(slots[j].y)) ** 2)
            dists.append(d)
    xs = [float(s.x or 0.0) for s in slots]
    ys = [float(s.y or 0.0) for s in slots]
    sx = [abs(float(s.scale_x or 1.0)) for s in slots]
    sy = [abs(float(s.scale_y or 1.0)) for s in slots]
    spread_raw = max(max(xs) - min(xs), max(ys) - min(ys))
    scale_ref = max(1e-6, pd.Series(sx + sy).median())
    spread = max(0.0, min(1.0, spread_raw / max(0.25, scale_ref)))
    return {
        "max_slot_iou": round(max(ious) if ious else 0.0, 6),
        "mean_slot_iou": round(sum(ious) / len(ious) if ious else 0.0, 6),
        "min_center_distance": round(min(dists) if dists else 0.0, 6),
        "mean_center_distance": round(sum(dists) / len(dists) if dists else 0.0, 6),
        "layout_spread_score": round(spread, 6),
    }


def compute_layout_metrics_for_segments(active_segments: Sequence[VisualSegment], cfg: Dict[str, Any]) -> Dict[str, Any]:
    """v7 JSON 几何判定：把“有效拼图 slot”和“背景/叠底图层”分开。

    目标：
    - 剔除单图/叠图：虽然有 2 个 image segment，但它们几乎同中心大面积重叠，不是拼图。
    - 剔除老套规则布局：3 分/4 分/2x2/整齐宫格等，尤其是黑底矩形分格。
    - 保留有错落、旋转、尺度变化、文字/贴纸装饰的拼贴。
    """
    ph_all = [s for s in active_segments if s.is_placeholder]
    raw_n = len(ph_all)
    text_count = sum(1 for s in active_segments if s.visual_type == "text")
    sticker_count = sum(1 for s in active_segments if s.visual_type == "sticker")
    type_div = len({s.visual_type for s in active_segments})

    bg_like = [s for s in ph_all if _is_background_like_slot(s, cfg)]
    # 若存在明显叠底/背景图，且剩余图层仍可构成拼贴，则从 slot 统计里剔除。
    if raw_n - len(bg_like) >= 2:
        slots = [s for s in ph_all if s not in bg_like]
    else:
        slots = list(ph_all)
    n = len(slots)

    pair = _slot_pair_metrics(slots)
    xs = [s.x for s in slots]
    ys = [s.y for s in slots]
    sx = [abs(s.scale_x) for s in slots]
    sy = [abs(s.scale_y) for s in slots]
    rots = [s.rotation for s in slots]

    if n == 0:
        base = {
            "raw_placeholder_n": raw_n,
            "placeholder_n": raw_n,
            "effective_slot_count": 0,
            "background_like_count": len(bg_like),
            "x_cluster_count": 0,
            "y_cluster_count": 0,
            "grid_occupancy": 0.0,
            "row_col_alignment_score": 0.0,
            "axis_aligned_fraction": 0.0,
            "scale_uniformity_score": 0.0,
            "regular_spacing_score": 0.0,
            "rigid_grid_score": 0.0,
            "collage_variant_score": 0.0,
            "is_rigid_grid": 0,
            "is_single_or_overlay_layout": 1 if raw_n > 0 else 0,
            "is_regular_split_layout": 0,
            "layout_reject_reason": "no_effective_slot" if raw_n > 0 else "no_placeholder",
            "rigid_grid_reason": "no_effective_slot",
        }
        base.update(pair)
        return base

    x_centers = _cluster_1d(xs)
    y_centers = _cluster_1d(ys)
    nx, ny = len(x_centers), len(y_centers)
    capacity = max(1, nx * ny)
    occupancy = min(1.0, n / capacity)

    # 2D 宫格：2x2、2x3 等；1D 分栏/分行：三分屏、四分屏。
    row_col_alignment = 0.0
    if nx >= 2 and ny >= 2:
        capacity_penalty = max(0.0, 1.0 - max(0.0, capacity - n) / max(1.0, n * 1.5))
        row_col_alignment = max(0.0, min(1.0, occupancy * capacity_penalty))
    elif (nx >= 3 and ny == 1) or (ny >= 3 and nx == 1):
        row_col_alignment = 0.92
    elif (nx == 2 and ny == 1) or (ny == 2 and nx == 1):
        row_col_alignment = 0.72

    # 规则“瀑布列/左右交错列”也很老套：不一定填满完整 2xN 网格，但 x 只落在 2~3 列、旋转为 0、尺寸接近。
    # 这类就是用户指出的三分/四分/规则分栏，不应只靠 occupancy=1 才拦截。
    if n >= 4 and ((2 <= nx <= 3 and ny >= 3) or (2 <= ny <= 3 and nx >= 3)):
        row_col_alignment = max(row_col_alignment, 0.82)

    axis_frac, max_non_axis = _axis_aligned_score(rots)
    scale_cv = (_cv(sx) + _cv(sy)) / 2.0 if sx and sy else 0.0
    scale_uniformity = max(0.0, 1.0 - min(1.0, scale_cv / 0.18))
    spacing_score = (_regular_gap_score(x_centers) + _regular_gap_score(y_centers)) / 2.0
    slot_dominance = n / max(1, len(active_segments))

    rigid_score = (
        0.40 * row_col_alignment
        + 0.22 * axis_frac
        + 0.16 * scale_uniformity
        + 0.10 * slot_dominance
        + 0.12 * spacing_score
    )
    rigid_score = max(0.0, min(1.0, rigid_score))

    rotation_variety = max(0.0, min(1.0, max_non_axis / 12.0))
    scale_variety = max(0.0, min(1.0, scale_cv / 0.25))
    position_irregularity = 1.0 - row_col_alignment
    decor_richness = min(1.0, 0.22 * text_count + 0.08 * sticker_count + 0.08 * max(0, type_div - 1))
    overlap_penalty = max(0.0, min(1.0, float(pair["max_slot_iou"])))
    collage_variant = (
        0.34 * rotation_variety
        + 0.20 * scale_variety
        + 0.24 * position_irregularity
        + 0.16 * decor_richness
        + 0.06 * max(0.0, 1.0 - overlap_penalty)
    )
    collage_variant = max(0.0, min(1.0, collage_variant))

    overlay_iou_thr = float(cfg.get("single_overlay_iou_threshold", 0.68))
    spread_thr = float(cfg.get("single_overlay_spread_threshold", 0.16))
    min_effective = int(cfg.get("min_effective_slot_count_for_puzzle", 2))
    regular_min = int(cfg.get("regular_layout_min_effective_slots", 3))
    rigid_thr = float(cfg.get("rigid_grid_score_threshold", 0.72))
    variant_thr = float(cfg.get("rigid_grid_variant_keep_threshold", 0.32))

    is_single_overlay = int(
        n < min_effective
        or (raw_n <= 2 and (float(pair["max_slot_iou"]) >= overlay_iou_thr or float(pair["layout_spread_score"]) <= spread_thr))
    )
    is_regular_split = int(n >= regular_min and rigid_score >= rigid_thr and collage_variant < variant_thr)
    is_rigid = is_regular_split

    reject_reason = ""
    if is_single_overlay:
        reject_reason = f"single_or_overlay: effective_slots={n}, raw={raw_n}, iou={pair['max_slot_iou']}, spread={pair['layout_spread_score']}"
    elif is_regular_split:
        reject_reason = f"regular_split: effective_slots={n}, rigid={rigid_score:.3f}, variant={collage_variant:.3f}"

    reason = (
        f"raw_n={raw_n}, effective_slots={n}, bg_like={len(bg_like)}, x_clusters={nx}, y_clusters={ny}, "
        f"occupancy={occupancy:.3f}, axis={axis_frac:.3f}, scale_uniform={scale_uniformity:.3f}, "
        f"spacing={spacing_score:.3f}, variant={collage_variant:.3f}, iou={pair['max_slot_iou']}, spread={pair['layout_spread_score']}"
    )
    out = {
        "raw_placeholder_n": raw_n,
        "placeholder_n": raw_n,
        "effective_slot_count": n,
        "background_like_count": len(bg_like),
        "x_cluster_count": nx,
        "y_cluster_count": ny,
        "grid_occupancy": round(occupancy, 6),
        "row_col_alignment_score": round(row_col_alignment, 6),
        "axis_aligned_fraction": round(axis_frac, 6),
        "scale_uniformity_score": round(scale_uniformity, 6),
        "regular_spacing_score": round(spacing_score, 6),
        "rigid_grid_score": round(rigid_score, 6),
        "collage_variant_score": round(collage_variant, 6),
        "is_rigid_grid": is_rigid,
        "is_single_or_overlay_layout": is_single_overlay,
        "is_regular_split_layout": is_regular_split,
        "layout_reject_reason": reject_reason,
        "rigid_grid_reason": reason,
    }
    out.update(pair)
    return out

# =============================================================================
# 基础工具
# =============================================================================

def now_ts() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def safe_mkdir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def safe_remove_file(p: Path) -> None:
    if p.is_file() or p.is_symlink():
        p.unlink(missing_ok=True)


def safe_remove_dir(p: Path) -> None:
    if p.exists() and p.is_dir():
        shutil.rmtree(p, ignore_errors=True)


def normalize_template_id(x: Any) -> str:
    s = str(x).strip()
    if not s or s.lower() == "nan":
        return ""
    return re.sub(r"\.0$", "", s)


def sanitize_text(s: str, max_len: int = 160) -> str:
    s = str(s or "").replace("\n", " ").replace("\r", " ").strip()
    s = re.sub(r"\s+", " ", s)
    return s[:max_len]


def stable_hash(text: str, n: int = 12) -> str:
    return hashlib.sha1(text.encode("utf-8", errors="ignore")).hexdigest()[:n]


def append_jsonl(path: Path, obj: Dict[str, Any]) -> None:
    safe_mkdir(path.parent)
    with WRITE_LOCK:
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def atomic_write_json(path: Path, obj: Dict[str, Any]) -> None:
    safe_mkdir(path.parent)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    tmp.replace(path)


def read_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def atomic_write_csv(path: Path, rows: List[Dict[str, Any]], columns: Optional[List[str]] = None) -> None:
    safe_mkdir(path.parent)
    tmp = path.with_suffix(path.suffix + ".tmp")
    if columns is None:
        keys: List[str] = []
        seen = set()
        for r in rows:
            for k in r.keys():
                if k not in seen:
                    keys.append(k)
                    seen.add(k)
        columns = keys
    with open(tmp, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in columns})
    tmp.replace(path)


def read_done_ids_from_csv(path: Path) -> set:
    """读取已完成抽帧的 template_id。

    ok / ok_low_quality_or_fallback / no_candidate 都视为“本轮已处理过”，避免分批重跑时
    一直卡在同一批低质量或无候选模板上。fail 不视为完成，后续仍可重试。

    v8 修正：旧版 results.csv 可能只有 template_id/status/error 三列，缺少槽位/候选汇总字段。
    这种旧结果不视为完成，重跑时会自动 upsert 覆盖旧行，保证 result 文件字段完整。
    """
    if not path.exists():
        return set()
    try:
        df = pd.read_csv(path, dtype=str).fillna("")
        if "template_id" not in df.columns or "status" not in df.columns:
            return set()
        required_schema_cols = {
            "candidate_count_all",
            "mutable_unique_slot_count",
            "track_slot_count",
            "template_max_placeholder_count",
            "selected_candidate_slot_summary_json",
        }
        if not required_schema_cols.issubset(set(df.columns)):
            return set()
        status = df["status"].astype(str)
        done_mask = status.str.startswith("ok") | status.isin(["no_candidate", "no_candidates"])
        return set(df.loc[done_mask, "template_id"].astype(str).tolist())
    except Exception:
        return set()


def run_cmd(cmd: List[str]) -> Tuple[int, str]:
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    return p.returncode, p.stdout.decode("utf-8", errors="ignore")


def check_external_tools() -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for name in ["ffmpeg", "ffprobe"]:
        code, msg = run_cmd([name, "-version"])
        out[name] = {"ok": code == 0, "first_line": msg.splitlines()[0] if msg else ""}
    return out


# =============================================================================
# CSV 读取
# =============================================================================

def detect_column(df: pd.DataFrame, candidates: Sequence[str]) -> Optional[str]:
    normalized = {str(c).strip().lower(): c for c in df.columns}
    for cand in candidates:
        cand_l = cand.lower()
        if cand_l in normalized:
            return normalized[cand_l]
    for cand in candidates:
        cand_l = cand.lower()
        for k, orig in normalized.items():
            if cand_l in k:
                return orig
    return None


def load_template_rows(csv_path: Path, cfg: Dict[str, Any], template_id_filter: str = "", max_templates: int = 0) -> List[TemplateRow]:
    df = pd.read_csv(csv_path, dtype=str).fillna("")
    tcol = detect_column(df, cfg["template_id_candidates"])
    zcol = detect_column(df, cfg["zip_url_candidates"])
    vcol = detect_column(df, cfg["video_url_candidates"])
    missing = [name for name, col in [("template_id", tcol), ("zip_url", zcol), ("video_url", vcol)] if col is None]
    if missing:
        raise ValueError(f"CSV 缺少关键列：{missing}。当前列：{list(df.columns)}")

    rows: List[TemplateRow] = []
    seen = set()
    for i, r in df.iterrows():
        tid = normalize_template_id(r[tcol])
        if not tid:
            continue
        if template_id_filter and tid != template_id_filter:
            continue
        if tid in seen:
            continue
        seen.add(tid)
        rows.append(TemplateRow(
            template_id=tid,
            zip_url=str(r[zcol]).strip(),
            video_url=str(r[vcol]).strip(),
            source_row_index=int(i),
        ))
        if max_templates and len(rows) >= max_templates:
            break
    return rows


# =============================================================================
# 下载缓存与校验
# =============================================================================

def guess_extension_from_url(url: str, fallback: str) -> str:
    try:
        path = urlparse(url).path
        name = Path(path).name
        if "." in name:
            ext = "." + name.rsplit(".", 1)[-1].lower()
            if 1 < len(ext) <= 8:
                return ext
    except Exception:
        pass
    return fallback


def cache_paths(root: Path, tid: str, url: str, kind: str) -> Dict[str, Path]:
    # kind: zip / video
    h = stable_hash(url or tid)
    if kind == "zip":
        filename = f"{tid}__{h}.zip"
        base = root / "downloads" / "zips"
    else:
        ext = guess_extension_from_url(url, ".mp4")
        filename = f"{tid}__{h}{ext}"
        base = root / "downloads" / "videos"
    final = base / filename
    return {
        "final": final,
        "part": final.with_suffix(final.suffix + ".part"),
        "meta": final.with_suffix(final.suffix + ".meta.json"),
    }


def request_once(url: str, cfg: Dict[str, Any], headers: Optional[Dict[str, str]] = None) -> requests.Response:
    return requests.get(url, headers=headers or {}, stream=True, timeout=tuple(cfg["download_timeout"]))


def download_with_cache(url: str, out_path: Path, cfg: Dict[str, Any], expected_kind: str) -> Dict[str, Any]:
    """支持 .part 断点续传。若服务端不支持 Range，会自动重下。"""
    if not url:
        raise ValueError("download url is empty")

    meta_path = out_path.with_suffix(out_path.suffix + ".meta.json")
    part_path = out_path.with_suffix(out_path.suffix + ".part")
    safe_mkdir(out_path.parent)

    if out_path.exists() and out_path.stat().st_size > 0 and not cfg.get("force_refresh", False):
        if not cfg.get("validate_cached_assets", True):
            return {"downloaded": False, "resumed": False, "path": str(out_path), "reason": "cache_exists_no_validation"}
        ok, reason = validate_asset(out_path, expected_kind)
        if ok:
            return {"downloaded": False, "resumed": False, "path": str(out_path), "reason": "cache_valid"}
        # 缓存坏了，移走，避免覆盖调查线索
        bad = out_path.with_suffix(out_path.suffix + f".bad.{int(time.time())}")
        try:
            out_path.rename(bad)
        except Exception:
            out_path.unlink(missing_ok=True)

    if cfg.get("force_refresh", False):
        out_path.unlink(missing_ok=True)
        part_path.unlink(missing_ok=True)

    last_err: Optional[BaseException] = None
    resumed_any = False
    for attempt in range(int(cfg["download_retries"])):
        resume_pos = part_path.stat().st_size if part_path.exists() else 0
        headers: Dict[str, str] = {}
        if resume_pos > 0:
            headers["Range"] = f"bytes={resume_pos}-"
            resumed_any = True

        try:
            r = request_once(url, cfg, headers=headers)
            status = r.status_code
            if status not in (200, 206):
                r.close()
                raise RuntimeError(f"HTTP {status}")

            # 如果请求了 Range 但服务端返回 200，说明不支持续传，必须重下，避免拼坏文件。
            if "Range" in headers and status == 200:
                part_path.unlink(missing_ok=True)
                mode = "wb"
                resume_pos = 0
            else:
                mode = "ab" if status == 206 and resume_pos > 0 else "wb"

            content_length = r.headers.get("Content-Length", "")
            accept_ranges = r.headers.get("Accept-Ranges", "")
            etag = r.headers.get("ETag", "")
            last_modified = r.headers.get("Last-Modified", "")

            with open(part_path, mode) as f:
                for chunk in r.iter_content(chunk_size=int(cfg["chunk_size"])):
                    if chunk:
                        f.write(chunk)
            r.close()

            part_path.replace(out_path)
            ok, reason = validate_asset(out_path, expected_kind)
            meta = {
                "url": url,
                "path": str(out_path),
                "downloaded_at": now_ts(),
                "size_bytes": out_path.stat().st_size,
                "content_length_header": content_length,
                "accept_ranges": accept_ranges,
                "etag": etag,
                "last_modified": last_modified,
                "validate_ok": ok,
                "validate_reason": reason,
                "resumed": resumed_any,
            }
            atomic_write_json(meta_path, meta)
            if not ok:
                raise RuntimeError(f"downloaded asset validation failed: {reason}")
            return {"downloaded": True, "resumed": resumed_any, "path": str(out_path), "reason": "download_ok"}
        except Exception as e:
            last_err = e
            sleep = float(cfg["download_backoff_base"]) ** attempt + random.random() * float(cfg["download_jitter_sec"])
            time.sleep(sleep)

    raise RuntimeError(f"download failed after retries: {url}; last_err={repr(last_err)}")


def validate_asset(path: Path, kind: str) -> Tuple[bool, str]:
    if not path.exists() or path.stat().st_size <= 0:
        return False, "missing_or_empty"
    if kind == "zip":
        try:
            if not zipfile.is_zipfile(path):
                return False, "not_zipfile"
            with zipfile.ZipFile(path, "r") as zf:
                bad = zf.testzip()
                if bad:
                    return False, f"bad_zip_member={bad}"
            return True, "zip_ok"
        except Exception as e:
            return False, f"zip_validate_error={repr(e)}"
    if kind == "video":
        dur = ffprobe_duration(path)
        if dur is None or dur <= 0:
            return False, "ffprobe_duration_invalid"
        return True, f"video_ok_duration={dur:.3f}"
    return True, "no_validation"




def cleanup_cached_assets(row: TemplateRow, paths: Dict[str, Path], cfg: Dict[str, Any], remove_zip: bool = False, remove_draft: bool = False, remove_video: bool = False) -> None:
    cache_root = paths["cache_root"]
    if remove_zip:
        z = cache_paths(cache_root, row.template_id, row.zip_url, "zip")
        for p in [z["final"], z["part"], z["meta"]]:
            safe_remove_file(p)
    if remove_video:
        v = cache_paths(cache_root, row.template_id, row.video_url, "video")
        for p in [v["final"], v["part"], v["meta"]]:
            safe_remove_file(p)
    if remove_draft:
        safe_remove_dir(cache_root / "drafts" / row.template_id)

def safe_extract_zip(zip_path: Path, dst_dir: Path) -> Path:
    """安全解压，兼容 CapCut zip 里常见的 /template.json 这类绝对路径写法。

    旧版直接用 member.filename 拼路径，会把以 / 开头的成员判定成 unsafe，导致大量模板失败。
    这里的规则是：先去掉开头的 /，再规范化；只拒绝真正的路径穿越（..）和空文件名。
    """
    if dst_dir.exists():
        p = find_template_json(dst_dir)
        if p:
            return p
        shutil.rmtree(dst_dir, ignore_errors=True)
    safe_mkdir(dst_dir)
    root = dst_dir.resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            raw_name = str(member.filename).replace("\\", "/")
            safe_name = os.path.normpath(raw_name.lstrip("/"))
            if safe_name in {"", "."} or safe_name.startswith("..") or "/.." in safe_name:
                raise RuntimeError(f"unsafe zip member path: {member.filename}")
            target = (dst_dir / safe_name).resolve()
            if os.path.commonpath([str(root), str(target)]) != str(root):
                raise RuntimeError(f"unsafe zip member path: {member.filename}")
            if member.is_dir() or raw_name.endswith("/"):
                safe_mkdir(target)
                continue
            safe_mkdir(target.parent)
            with zf.open(member, "r") as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)
    p = find_template_json(dst_dir)
    if not p:
        raise FileNotFoundError(f"template.json not found after unzip: {zip_path}")
    return p


# =============================================================================
# ffmpeg / 图片质量
# =============================================================================

def ffprobe_duration(video_path: Path) -> Optional[float]:
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(video_path),
    ]
    code, out = run_cmd(cmd)
    if code != 0:
        return None
    try:
        return float(out.strip())
    except Exception:
        return None


def extract_frame(video_path: Path, out_path: Path, t: float, cfg: Dict[str, Any]) -> None:
    safe_mkdir(out_path.parent)
    cmd = [
        "ffmpeg", "-y",
        "-ss", f"{max(0.0, t):.6f}",
        "-i", str(video_path),
        "-frames:v", "1",
        "-q:v", str(int(cfg["jpeg_quality"])),
        str(out_path),
    ]
    code, msg = run_cmd(cmd)
    if code != 0 or not out_path.exists() or out_path.stat().st_size <= 0:
        raise RuntimeError(f"ffmpeg extract failed at t={t:.3f}: {msg[-500:]}")



def uniform_blank_region_metrics(gray_img: Image.Image, cfg: Dict[str, Any]) -> Dict[str, Any]:
    """
    粗网格检测大块低纹理空白区域。
    目标不是把所有黑色背景判坏，而是抓“缺了一整块图”的情况：
    - 一块区域亮度接近纯黑/纯白且 std 很低；
    - 连通块面积足够大；
    - 通常贴边或位于角落。
    """
    if not cfg.get("enable_large_uniform_blank_region_check", True):
        return {
            "has_large_uniform_blank_region": False,
            "largest_blank_area_ratio": 0.0,
            "largest_blank_bbox_area_ratio": 0.0,
            "largest_blank_touch_border_count": 0,
            "blank_cell_ratio": 0.0,
        }

    grid = int(cfg.get("blank_region_grid_size", 8))
    grid = max(4, min(16, grid))
    arr_img = gray_img.resize((grid * 12, grid * 12))
    # 避免强依赖 numpy：按网格切 PIL crop 计算均值/std
    dark_thr = float(cfg.get("blank_region_luma_dark_threshold", 28))
    white_thr = float(cfg.get("blank_region_luma_white_threshold", 242))
    std_thr = float(cfg.get("blank_region_std_threshold", 8.0))

    blank = [[False for _ in range(grid)] for _ in range(grid)]
    cell_w = arr_img.width / grid
    cell_h = arr_img.height / grid

    for gy in range(grid):
        for gx in range(grid):
            x0 = int(round(gx * cell_w))
            x1 = int(round((gx + 1) * cell_w))
            y0 = int(round(gy * cell_h))
            y1 = int(round((gy + 1) * cell_h))
            cell = arr_img.crop((x0, y0, x1, y1))
            st = ImageStat.Stat(cell)
            mean = float(st.mean[0]) if st.mean else 0.0
            std = float(st.stddev[0]) if st.stddev else 0.0
            blank[gy][gx] = ((mean <= dark_thr) or (mean >= white_thr)) and std <= std_thr

    seen = [[False for _ in range(grid)] for _ in range(grid)]
    comps: List[List[Tuple[int, int]]] = []
    for gy in range(grid):
        for gx in range(grid):
            if not blank[gy][gx] or seen[gy][gx]:
                continue
            stack = [(gy, gx)]
            seen[gy][gx] = True
            cells: List[Tuple[int, int]] = []
            while stack:
                y, x = stack.pop()
                cells.append((y, x))
                for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    yy, xx = y + dy, x + dx
                    if 0 <= yy < grid and 0 <= xx < grid and blank[yy][xx] and not seen[yy][xx]:
                        seen[yy][xx] = True
                        stack.append((yy, xx))
            comps.append(cells)

    blank_cells = sum(1 for gy in range(grid) for gx in range(grid) if blank[gy][gx])
    if not comps:
        return {
            "has_large_uniform_blank_region": False,
            "largest_blank_area_ratio": 0.0,
            "largest_blank_bbox_area_ratio": 0.0,
            "largest_blank_touch_border_count": 0,
            "blank_cell_ratio": round(blank_cells / float(grid * grid), 6),
        }

    largest = max(comps, key=len)
    ys = [c[0] for c in largest]
    xs = [c[1] for c in largest]
    area_ratio = len(largest) / float(grid * grid)
    bbox_area_ratio = ((max(ys) - min(ys) + 1) * (max(xs) - min(xs) + 1)) / float(grid * grid)
    touch_count = int(min(ys) == 0) + int(max(ys) == grid - 1) + int(min(xs) == 0) + int(max(xs) == grid - 1)

    has_large = (
        area_ratio >= float(cfg.get("blank_region_min_area_ratio", 0.18))
        and bbox_area_ratio >= float(cfg.get("blank_region_min_bbox_area_ratio", 0.20))
        and touch_count >= int(cfg.get("blank_region_min_touch_border_count", 1))
    )
    return {
        "has_large_uniform_blank_region": bool(has_large),
        "largest_blank_area_ratio": round(area_ratio, 6),
        "largest_blank_bbox_area_ratio": round(bbox_area_ratio, 6),
        "largest_blank_touch_border_count": int(touch_count),
        "blank_cell_ratio": round(blank_cells / float(grid * grid), 6),
    }


def frame_quality(img_path: Path, cfg: Dict[str, Any]) -> Dict[str, Any]:
    img = Image.open(img_path).convert("L")
    stat = ImageStat.Stat(img)
    mean_luma = float(stat.mean[0]) if stat.mean else 0.0
    std_luma = float(stat.stddev[0]) if stat.stddev else 0.0
    w, h = img.size
    px = img.load()
    step_x = max(1, w // 512)
    step_y = max(1, h // 512)
    sampled = 0
    nonblack = 0
    nonwhite = 0
    informative = 0
    min_x, min_y = w, h
    max_x, max_y = -1, -1
    dark_thr = int(cfg["pixel_luma_dark_threshold"])
    white_thr = int(cfg["pixel_luma_white_threshold"])
    info_dark = int(cfg.get("informative_dark_threshold", max(dark_thr, 22)))
    info_white = int(cfg.get("informative_white_threshold", min(white_thr, 242)))

    for y in range(0, h, step_y):
        for x in range(0, w, step_x):
            sampled += 1
            v = px[x, y]
            if v > dark_thr:
                nonblack += 1
            if v < white_thr:
                nonwhite += 1
            # informative 像素：既不是黑场，也不是接近纯白空底。用于判断画面主体是否覆盖足够画布。
            if info_dark < v < info_white:
                informative += 1
                if x < min_x: min_x = x
                if x > max_x: max_x = x
                if y < min_y: min_y = y
                if y > max_y: max_y = y

    nonblack_ratio = nonblack / max(1, sampled)
    nonwhite_ratio = nonwhite / max(1, sampled)
    informative_ratio = informative / max(1, sampled)

    if informative > 0 and max_x >= min_x and max_y >= min_y:
        bbox_w_ratio = (max_x - min_x + step_x) / max(1, w)
        bbox_h_ratio = (max_y - min_y + step_y) / max(1, h)
        top_blank_ratio = min_y / max(1, h)
        bottom_blank_ratio = max(0, h - max_y - step_y) / max(1, h)
        left_blank_ratio = min_x / max(1, w)
        right_blank_ratio = max(0, w - max_x - step_x) / max(1, w)
    else:
        bbox_w_ratio = bbox_h_ratio = 0.0
        top_blank_ratio = bottom_blank_ratio = left_blank_ratio = right_blank_ratio = 1.0

    is_black = mean_luma < float(cfg["black_luma_mean_threshold"]) and nonblack_ratio < float(cfg["black_nonblack_ratio_threshold"])
    is_white = mean_luma > float(cfg["white_luma_mean_threshold"]) and nonwhite_ratio < float(cfg["white_nonwhite_ratio_threshold"])
    is_low_contrast = std_luma < float(cfg["low_contrast_std_threshold"])
    is_too_dark_aesthetic = bool(cfg.get("enable_dark_aesthetic_filter", True) and mean_luma < float(cfg.get("min_mean_luma_threshold", 28.0)))
    blank_region = uniform_blank_region_metrics(img, cfg)

    incomplete_reasons = []
    if cfg.get("enable_visual_completeness_check", True):
        if informative_ratio < float(cfg.get("min_informative_pixel_ratio", 0.20)):
            incomplete_reasons.append("low_informative_pixel_ratio")
        if bbox_w_ratio < float(cfg.get("min_content_bbox_width_ratio", 0.58)):
            incomplete_reasons.append("content_bbox_too_narrow")
        if bbox_h_ratio < float(cfg.get("min_content_bbox_height_ratio", 0.62)):
            incomplete_reasons.append("content_bbox_too_short")
        if bottom_blank_ratio > float(cfg.get("max_bottom_blank_ratio", 0.42)):
            incomplete_reasons.append("bottom_blank_too_large")
        if top_blank_ratio > float(cfg.get("max_top_blank_ratio", 0.48)):
            incomplete_reasons.append("top_blank_too_large")
        if blank_region.get("has_large_uniform_blank_region", False):
            incomplete_reasons.append("large_uniform_blank_region")
    is_incomplete_canvas = bool(incomplete_reasons)

    ok = not (is_black or is_white or is_low_contrast or is_too_dark_aesthetic or is_incomplete_canvas)
    return {
        "ok": bool(ok),
        "mean_luma": round(mean_luma, 4),
        "std_luma": round(std_luma, 4),
        "nonblack_ratio": round(nonblack_ratio, 6),
        "nonwhite_ratio": round(nonwhite_ratio, 6),
        "informative_ratio": round(informative_ratio, 6),
        "content_bbox_width_ratio": round(bbox_w_ratio, 6),
        "content_bbox_height_ratio": round(bbox_h_ratio, 6),
        "top_blank_ratio": round(top_blank_ratio, 6),
        "bottom_blank_ratio": round(bottom_blank_ratio, 6),
        "left_blank_ratio": round(left_blank_ratio, 6),
        "right_blank_ratio": round(right_blank_ratio, 6),
        "large_uniform_blank_region": blank_region,
        "is_black": bool(is_black),
        "is_white": bool(is_white),
        "is_low_contrast": bool(is_low_contrast),
        "is_too_dark_aesthetic": bool(is_too_dark_aesthetic),
        "dark_mean_luma_threshold": round(float(cfg.get("min_mean_luma_threshold", 28.0)), 4),
        "is_incomplete_canvas": bool(is_incomplete_canvas),
        "incomplete_reasons": incomplete_reasons,
        "width": w,
        "height": h,
    }


def extract_frame_with_retry(video_path: Path, out_path: Path, preferred_t: float, safe_windows: List[Tuple[float, float]], video_dur: Optional[float], cfg: Dict[str, Any]) -> Dict[str, Any]:
    attempts: List[Dict[str, Any]] = []
    offsets = list(cfg["frame_retry_offsets_sec"])
    tried = set()

    # 如果 safe_windows 为空，允许在 preferred_t 附近尝试；否则所有尝试必须落在 safe window 内。
    def in_safe(t: float) -> bool:
        if video_dur is not None:
            if t < 0 or t > max(0.0, video_dur - 0.001):
                return False
        if not safe_windows:
            return t >= 0
        return any(a <= t <= b for a, b in safe_windows)

    tmp = out_path.with_name(out_path.stem + ".tmp" + out_path.suffix)
    for off in offsets:
        t = round(preferred_t + float(off), 6)
        if t in tried or not in_safe(t):
            continue
        tried.add(t)
        try:
            extract_frame(video_path, tmp, t, cfg)
            q = frame_quality(tmp, cfg) if cfg.get("enable_frame_quality_check", True) else {"ok": True}
            attempts.append({"time_s": t, **q})
            if q.get("ok", True):
                tmp.replace(out_path)
                return {"ok": True, "final_time_s": t, "attempts": attempts, "quality": q}
            tmp.unlink(missing_ok=True)
        except Exception as e:
            attempts.append({"time_s": t, "ok": False, "error": repr(e)})
            tmp.unlink(missing_ok=True)

    # 全部质量检查失败时，不直接无图：若至少成功抽过一帧，保留最后一帧并标记质量失败。
    for off in offsets:
        t = round(preferred_t + float(off), 6)
        if not in_safe(t):
            continue
        try:
            extract_frame(video_path, tmp, t, cfg)
            q = frame_quality(tmp, cfg) if cfg.get("enable_frame_quality_check", True) else {"ok": True}
            tmp.replace(out_path)
            return {"ok": False, "final_time_s": t, "attempts": attempts, "quality": q, "reason": "fallback_kept_low_quality_frame"}
        except Exception:
            tmp.unlink(missing_ok=True)
            continue
    return {"ok": False, "final_time_s": preferred_t, "attempts": attempts, "quality": None, "reason": "no_frame_extracted"}


# =============================================================================
# template.json 解析
# =============================================================================

def find_template_json(draft_dir: Path) -> Optional[Path]:
    p = draft_dir / "template.json"
    if p.exists():
        return p
    cands = sorted(draft_dir.rglob("template.json"))
    if cands:
        return cands[0]
    cands = sorted(draft_dir.rglob("*.json"), key=lambda x: (len(str(x)), str(x)))
    return cands[0] if cands else None


def load_template_json(json_path: Path) -> Dict[str, Any]:
    with open(json_path, "r", encoding="utf-8") as f:
        return json.load(f)


def time_value_to_sec(v: Any, cfg: Dict[str, Any]) -> float:
    try:
        x = float(v or 0)
    except Exception:
        return 0.0
    scale = cfg.get("time_scale", "auto")
    if scale == "microsecond":
        return x * 1e-6
    if scale == "second":
        return x
    # CapCut template.json 常用微秒；如果值很小则视为秒，增强兼容。
    if abs(x) >= 1000:
        return x * 1e-6
    return x


def parse_timerange(seg: Dict[str, Any], cfg: Dict[str, Any]) -> Tuple[float, float, float]:
    tr = seg.get("target_timerange") or seg.get("target_time_range") or seg.get("timerange") or {}
    start = time_value_to_sec(tr.get("start", 0), cfg)
    dur = time_value_to_sec(tr.get("duration", 0), cfg)
    return start, dur, start + dur


def material_index(materials: Dict[str, Any]) -> Dict[str, Tuple[str, Dict[str, Any]]]:
    out: Dict[str, Tuple[str, Dict[str, Any]]] = {}
    for pool, arr in (materials or {}).items():
        if isinstance(arr, list):
            for obj in arr:
                if isinstance(obj, dict) and isinstance(obj.get("id"), str):
                    out[obj["id"]] = (str(pool), obj)
    return out


def named_index(materials: Dict[str, Any], pool: str) -> Dict[str, Dict[str, Any]]:
    arr = (materials or {}).get(pool, []) or []
    return {x.get("id"): x for x in arr if isinstance(x, dict) and isinstance(x.get("id"), str)}


def normalize_track_type(x: Any) -> str:
    return str(x or "").strip().lower()


def classify_visual(pool: str, material: Dict[str, Any], track_type: str, cfg: Dict[str, Any]) -> Optional[str]:
    pool_l = str(pool or "").lower()
    tt = normalize_track_type(track_type)
    mt = str((material or {}).get("type", "")).lower()
    if pool_l == "texts" or tt == "text":
        return "text"
    if pool_l == "stickers" or tt == "sticker":
        return "sticker"
    if pool_l in {"images", "photos"}:
        return "image"
    if pool_l == "videos" or tt == "video":
        if mt in {"photo", "image", "img", "picture"}:
            return "image"
        return "video" if cfg.get("count_video_as_visual", True) else None
    if cfg.get("count_canvas_as_visual", False) and pool_l == "canvases":
        return "canvas"
    return None


def collect_names_from_refs(refs: Iterable[str], indices: List[Dict[str, Dict[str, Any]]]) -> List[str]:
    names: List[str] = []
    for ref in refs:
        for idx in indices:
            obj = idx.get(ref)
            if not obj:
                continue
            for key in ["name", "category_name", "type", "path", "resource_id"]:
                v = obj.get(key)
                if v:
                    names.append(str(v))
            # material_animations 里可能嵌 animations 数组
            for sub in obj.get("animations", []) or []:
                if isinstance(sub, dict):
                    for key in ["name", "type", "path"]:
                        v = sub.get(key)
                        if v:
                            names.append(str(v))
    return sorted(set(sanitize_text(x, 120) for x in names if x))


def extract_refs(seg: Dict[str, Any]) -> List[str]:
    refs: List[str] = []
    for key in ["material_id", "extra_material_refs", "extra_material_ids", "common_keyframes", "keyframe_refs"]:
        v = seg.get(key)
        if isinstance(v, str):
            refs.append(v)
        elif isinstance(v, list):
            refs.extend([x for x in v if isinstance(x, str)])
    # 有些字段是 dict/list 嵌套，尽量把 id/name 抽出来做转场识别辅助
    def walk(o: Any):
        if isinstance(o, dict):
            for k, v in o.items():
                if k in {"id", "material_id", "animation_id", "effect_id"} and isinstance(v, str):
                    refs.append(v)
                else:
                    walk(v)
        elif isinstance(o, list):
            for x in o:
                walk(x)
    for key in ["animations", "effects", "keyframes"]:
        walk(seg.get(key))
    return sorted(set(refs))


def get_text_content(material: Dict[str, Any]) -> str:
    for key in ["content", "text", "text_content", "value"]:
        v = material.get(key)
        if isinstance(v, str) and v.strip():
            return sanitize_text(v, 160)
    # 部分文字在 text_segment / rich_text 中
    for key in ["text_segments", "rich_text", "texts"]:
        v = material.get(key)
        if isinstance(v, list):
            parts = []
            for item in v:
                if isinstance(item, dict):
                    for kk in ["content", "text", "value"]:
                        if isinstance(item.get(kk), str):
                            parts.append(item[kk])
            if parts:
                return sanitize_text(" ".join(parts), 160)
    return ""


def collect_visual_segments(template: Dict[str, Any], cfg: Dict[str, Any]) -> List[VisualSegment]:
    materials = template.get("materials", {}) or {}
    tracks = template.get("tracks", []) or []
    midx = material_index(materials)
    anim_idx = named_index(materials, "material_animations")
    effect_idx = named_index(materials, "effects")
    transition_idx = named_index(materials, "transitions")
    keyframe_idx = named_index(materials, "keyframes")

    out: List[VisualSegment] = []
    for ti, track in enumerate(tracks):
        if not isinstance(track, dict):
            continue
        tt = normalize_track_type(track.get("type"))
        if not cfg.get("include_hidden_tracks", False) and track.get("visible") is False:
            continue
        for si, seg in enumerate(track.get("segments", []) or []):
            if not isinstance(seg, dict):
                continue
            if cfg.get("count_only_visible_segments", True) and seg.get("visible") is False:
                continue
            start, dur, end = parse_timerange(seg, cfg)
            if dur <= 0 and not cfg.get("include_zero_duration_segment", False):
                continue
            mid = seg.get("material_id") if isinstance(seg.get("material_id"), str) else ""
            pool, mat = midx.get(mid, ("", {}))
            vt = classify_visual(pool, mat, tt, cfg)
            if not vt:
                continue
            refs = extract_refs(seg)
            anim_names = collect_names_from_refs(refs, [anim_idx, keyframe_idx])
            effect_names = collect_names_from_refs(refs, [effect_idx, transition_idx])

            clip = seg.get("clip", {}) if isinstance(seg.get("clip"), dict) else {}
            transform = clip.get("transform", {}) if isinstance(clip.get("transform"), dict) else {}
            scale = clip.get("scale", {}) if isinstance(clip.get("scale"), dict) else {}

            uid = f"t{ti}_s{si}_{mid or seg.get('id', '')}"
            out.append(VisualSegment(
                segment_uid=uid,
                track_index=ti,
                track_type=tt,
                segment_index=si,
                segment_id=str(seg.get("id", f"{ti}_{si}")),
                material_id=mid,
                material_pool=str(pool),
                material_type=str((mat or {}).get("type", "")).lower(),
                visual_type=vt,
                start_s=float(start),
                end_s=float(end),
                duration_s=float(dur),
                visible=seg.get("visible") is not False,
                name=sanitize_text(str((mat or {}).get("name", "")), 120),
                path=sanitize_text(str((mat or {}).get("path", "")), 200),
                text_preview=get_text_content(mat) if vt == "text" else "",
                animation_names=anim_names,
                effect_names=effect_names,
                raw_refs=refs,
                x=float(transform.get("x", 0) or 0),
                y=float(transform.get("y", 0) or 0),
                scale_x=float(scale.get("x", 1) or 1),
                scale_y=float(scale.get("y", 1) or 1),
                rotation=float(clip.get("rotation", 0) or 0),
            ))
    return out


# =============================================================================
# 候选画面生成与转场退避
# =============================================================================

def merge_windows(windows: List[Tuple[float, float, str]]) -> List[Tuple[float, float, str]]:
    if not windows:
        return []
    windows = sorted([(max(0.0, a), max(0.0, b), r) for a, b, r in windows if b > a], key=lambda x: (x[0], x[1]))
    merged: List[Tuple[float, float, str]] = []
    for a, b, r in windows:
        if not merged or a > merged[-1][1]:
            merged.append((a, b, r))
        else:
            pa, pb, pr = merged[-1]
            merged[-1] = (pa, max(pb, b), pr + ";" + r if r not in pr else pr)
    return merged


def subtract_windows(base: Tuple[float, float], avoids: List[Tuple[float, float, str]]) -> List[Tuple[float, float]]:
    segments = [base]
    for a, b, _ in avoids:
        new_segments: List[Tuple[float, float]] = []
        for l, r in segments:
            if b <= l or a >= r:
                new_segments.append((l, r))
            else:
                if a > l:
                    new_segments.append((l, min(a, r)))
                if b < r:
                    new_segments.append((max(b, l), r))
        segments = [(l, r) for l, r in new_segments if r > l]
    return segments


def is_strong_transition_name(names: Iterable[str], cfg: Dict[str, Any]) -> bool:
    text = " | ".join(str(x).lower() for x in names if x)
    return any(str(k).lower() in text for k in cfg.get("transition_keywords", []) if k)


def build_avoid_windows(segments: List[VisualSegment], cfg: Dict[str, Any]) -> List[Tuple[float, float, str]]:
    windows: List[Tuple[float, float, str]] = []
    cut_guard = float(cfg["cut_guard_sec"])
    anim_head = float(cfg["animation_guard_head_sec"])
    anim_tail = float(cfg["animation_guard_tail_sec"])
    normal_transition = float(cfg["transition_guard_sec"])
    strong_transition = float(cfg["strong_transition_guard_sec"])
    for s in segments:
        # segment 边缘本身就不稳定：素材刚出现/刚消失，模型/渲染最容易出现空帧或 transition 残影。
        windows.append((s.start_s, min(s.end_s, s.start_s + cut_guard), f"segment_start:{s.segment_uid}"))
        windows.append((max(s.start_s, s.end_s - cut_guard), s.end_s, f"segment_end:{s.segment_uid}"))

        names = list(s.animation_names) + list(s.effect_names)
        if names:
            strong = is_strong_transition_name(names, cfg)
            g = strong_transition if strong else normal_transition
            # 对强转场/强动效，头尾都更大范围避让；普通动效用较短动画避让。
            head_g = max(anim_head, g if strong else anim_head)
            tail_g = max(anim_tail, g if strong else anim_tail)
            reason = "strong_transition" if strong else "animation_or_effect"
            windows.append((s.start_s, min(s.end_s, s.start_s + head_g), f"{reason}_head:{s.segment_uid}"))
            windows.append((max(s.start_s, s.end_s - tail_g), s.end_s, f"{reason}_tail:{s.segment_uid}"))
    return merge_windows(windows)


def _tail_time_in_window(start_s: float, end_s: float, cfg: Dict[str, Any]) -> float:
    """
    参考字体尾帧脚本：优先取窗口尾部的“完成帧”，只做很小 backoff。
    对极短窗口，backoff 按窗口长度收缩，避免直接退到窗口外。
    """
    start_s = float(start_s)
    end_s = float(end_s)
    dur = max(0.0, end_s - start_s)
    if dur <= 0:
        return max(0.0, start_s)

    eps = float(cfg.get("tail_backoff_sec", 0.02))
    min_backoff = float(cfg.get("tail_min_backoff_sec", 0.001))
    max_backoff = float(cfg.get("tail_max_backoff_sec", 0.08))
    full_backoff_min_dur = float(cfg.get("tail_full_backoff_min_duration_sec", 0.08))

    if dur < full_backoff_min_dur:
        backoff = max(min_backoff, min(eps, dur * 0.25))
    else:
        backoff = eps
    backoff = max(min_backoff, min(max_backoff, backoff))
    return max(start_s, min(end_s, end_s - backoff))


def choose_time_from_safe_windows(interval: Tuple[float, float], safe_windows: List[Tuple[float, float]], cfg: Dict[str, Any]) -> Optional[float]:
    strategy = str(cfg.get("candidate_time_strategy", "tail")).lower()

    if not safe_windows:
        # 没有 safe window 时，不再退回中点；仍尝试取 interval 尾部，后续质量检测/回退兜底。
        return _tail_time_in_window(interval[0], interval[1], cfg)

    if strategy == "center62":
        best = max(safe_windows, key=lambda x: (x[1] - x[0], x[1]))
        l, r = best
        return l + (r - l) * 0.62

    # 默认 tail：选“最靠后的安全窗口”；如果尾部相同，再选更长的。
    # 这比 longest-window-middle 更适合拼图/模板预览，因为最终构图通常在片段后半段才完整。
    best = max(safe_windows, key=lambda x: (x[1], x[1] - x[0]))
    return _tail_time_in_window(best[0], best[1], cfg)


def build_candidates(template_id: str, visual_segments: List[VisualSegment], cfg: Dict[str, Any]) -> List[CandidateInterval]:
    if not visual_segments:
        return []
    boundaries = sorted({s.start_s for s in visual_segments} | {s.end_s for s in visual_segments})
    if len(boundaries) < 2:
        return []

    # 全局曲线统计
    raw_intervals: List[Tuple[float, float, List[VisualSegment]]] = []
    for i in range(len(boundaries) - 1):
        l, r = boundaries[i], boundaries[i + 1]
        if r <= l:
            continue
        mid = (l + r) / 2.0
        active = [s for s in visual_segments if s.start_s <= mid < s.end_s]
        if active:
            raw_intervals.append((l, r, active))
    if not raw_intervals:
        return []
    peak_active = max(len(active) for _, _, active in raw_intervals)
    total_dur = sum(r - l for l, r, _ in raw_intervals)
    avg_overlap = sum(len(active) * (r - l) for l, r, active in raw_intervals) / max(1e-9, total_dur)

    all_avoid = build_avoid_windows(visual_segments, cfg)
    out: List[CandidateInterval] = []
    idx = 0
    for l, r, active in raw_intervals:
        dur = r - l
        if dur < float(cfg["min_interval_duration_sec"]):
            continue
        base = (l + float(cfg["cut_guard_sec"]), r - float(cfg["cut_guard_sec"]))
        if base[1] <= base[0]:
            # 极短区间退化到中点附近，仍允许候选，但 safe_window 会很小。
            center = (l + r) / 2.0
            half = max(0.005, dur * 0.20)
            base = (max(l, center - half), min(r, center + half))
        local_avoid = [(a, b, reason) for a, b, reason in all_avoid if not (b <= base[0] or a >= base[1])]
        safe = subtract_windows(base, local_avoid)
        safe = [(a, b) for a, b in safe if b - a >= float(cfg["min_safe_window_sec"])]
        t = choose_time_from_safe_windows((l, r), safe, cfg)
        if t is None:
            # 没有足够安全窗口也保留为低优先级候选，后续会被 safe_window_duration 惩罚。
            t = (l + r) / 2.0
        idx += 1
        out.append(CandidateInterval(
            template_id=template_id,
            candidate_id=f"{template_id}__cand_{idx:04d}",
            start_s=l,
            end_s=r,
            mid_s=(l + r) / 2.0,
            duration_s=dur,
            active_segments=active,
            avoid_windows=local_avoid,
            safe_windows=safe,
            selected_time_s=t,
            peak_active_count=peak_active,
            avg_overlap_count=avg_overlap,
        ))
    return out


# =============================================================================
# 分布校准与候选选择
# =============================================================================

def robust_stats(series: pd.Series) -> Dict[str, float]:
    s = pd.to_numeric(series, errors="coerce").dropna()
    if len(s) == 0:
        return {"n": 0, "mean": 0, "std": 0, "median": 0, "mad": 0, "q1": 0, "q3": 0, "iqr": 0, "skew": 0, "cv": 0}
    mean = float(s.mean())
    std = float(s.std(ddof=1)) if len(s) > 1 else 0.0
    median = float(s.median())
    mad = float((s - median).abs().median())
    q1 = float(s.quantile(0.25))
    q3 = float(s.quantile(0.75))
    iqr = q3 - q1
    skew = float(s.skew()) if len(s) >= 3 else 0.0
    cv = float(std / mean) if abs(mean) > 1e-9 else 0.0
    return {"n": int(len(s)), "mean": mean, "std": std, "median": median, "mad": mad, "q1": q1, "q3": q3, "iqr": iqr, "skew": skew, "cv": cv}


def percentile_rank_score(df: pd.DataFrame) -> pd.Series:
    # 单调特征统一做 percentile rank，避免 active_count、duration 等量纲不同导致权重失真。
    features = {
        "active_count": 0.27,
        "placeholder_count": 0.23,
        "text_count": 0.16,
        "type_diversity": 0.10,
        "safe_window_duration_s": 0.09,
        "interval_duration_s": 0.05,
        "collage_variant_score": 0.10,
    }
    score = pd.Series(0.0, index=df.index)
    total_w = 0.0
    for col, w in features.items():
        if col not in df.columns:
            continue
        x = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
        # duration 类用 log1p 降低长尾影响。
        if "duration" in col:
            x = x.clip(lower=0).map(lambda v: math.log1p(v))
        rank = x.rank(pct=True, method="average")
        score += rank * w
        total_w += w
    if total_w <= 0:
        return pd.Series(0.0, index=df.index)
    score = score / total_w
    # 如果相对峰值差距太大，说明不是该模板内最复杂窗口，进行温和惩罚。
    gap = pd.to_numeric(df.get("relative_gap_to_peak", 0), errors="coerce").fillna(0.0).clip(0, 1)
    score = score * (1.0 - 0.20 * gap)
    if "rigid_grid_score" in df.columns:
        rigid = pd.to_numeric(df.get("rigid_grid_score", 0), errors="coerce").fillna(0.0).clip(0, 1)
        # 即使最终选择阶段会硬过滤，这里也先温和降权，避免刚性宫格影响全局阈值形状。
        score = score * (1.0 - 0.25 * rigid)
    return score.clip(0, 1)


def elbow_threshold(values: Sequence[float]) -> Optional[float]:
    xs = sorted([float(v) for v in values if pd.notna(v)], reverse=True)
    n = len(xs)
    if n < 8:
        return None
    y0, y1 = xs[0], xs[-1]
    if abs(y0 - y1) < 1e-9:
        return None
    # Kneedle 简化版：排序曲线到首尾连线的最大距离。
    max_dist = -1.0
    max_i = 0
    for i, y in enumerate(xs):
        x_norm = i / (n - 1)
        y_line = y0 + (y1 - y0) * x_norm
        dist = y - y_line
        if dist > max_dist:
            max_dist = dist
            max_i = i
    # 过于靠头/靠尾的 knee 不稳定，舍弃。
    if max_i < max(2, int(0.03 * n)) or max_i > int(0.75 * n):
        return None
    return xs[max_i]


def auto_head_threshold(values: Sequence[float], cfg: Dict[str, Any]) -> Dict[str, Any]:
    s = pd.Series([float(v) for v in values if pd.notna(v)])
    if len(s) == 0:
        return {"threshold": 0.0, "method": "empty", "stats": {}, "head_share": 1.0}
    st = robust_stats(s)
    if len(s) < int(cfg["small_sample_n"]):
        # 小样本下不做强过滤，避免误杀；仍输出 P75 作为参考。
        thr = float(s.quantile(0.75))
        return {"threshold": thr, "method": "small_sample_q75_reference", "stats": st, "head_share": float((s >= thr).mean())}

    policy = cfg.get("head_policy", "auto")
    if policy == "no_global_filter":
        return {"threshold": float(s.min()), "method": "no_global_filter", "stats": st, "head_share": 1.0}
    if policy == "fixed_quantile":
        q = float(cfg.get("fixed_head_quantile", 0.85))
        thr = float(s.quantile(q))
        return {"threshold": thr, "method": f"fixed_quantile_{q:.2f}", "stats": st, "head_share": float((s >= thr).mean())}

    cv = max(0.0, min(1.5, float(st["cv"])))
    skew = max(0.0, min(3.0, float(st["skew"])))
    # 分布越离散、右偏越明显，头部越应收紧；分布平滑则不宜过严。
    q_dynamic = 0.78 + 0.10 * min(1.0, cv) + 0.05 * min(1.0, skew / 2.0)
    q_dynamic = max(0.78, min(0.93, q_dynamic))
    thr_q = float(s.quantile(q_dynamic))
    thr_iqr = float(st["q3"] + 0.50 * st["iqr"])
    robust_sigma = 1.4826 * float(st["mad"])
    k = 0.65 + 0.45 * min(1.0, cv)
    thr_mad = float(st["median"] + k * robust_sigma)
    thr_elbow = elbow_threshold(s.tolist())

    candidates = [thr_q, thr_iqr, thr_mad]
    if thr_elbow is not None:
        candidates.append(float(thr_elbow))
    # 用中位数做 consensus：比 max 保守但不极端，比均值抗异常。
    thr = float(pd.Series(candidates).median())

    min_share = float(cfg["min_head_share"])
    max_share = float(cfg["max_head_share"])
    share = float((s >= thr).mean())
    # 头部不能小到几乎没有，也不能大到失去“头部”意义。
    if share < min_share:
        thr = float(s.quantile(1.0 - min_share))
        share = float((s >= thr).mean())
    elif share > max_share:
        thr = float(s.quantile(1.0 - max_share))
        share = float((s >= thr).mean())
    return {
        "threshold": thr,
        "method": "auto_consensus(dynamic_quantile+iqr+mad+elbow)",
        "stats": st,
        "components": {
            "dynamic_quantile": q_dynamic,
            "thr_q": thr_q,
            "thr_iqr": thr_iqr,
            "thr_mad": thr_mad,
            "thr_elbow": thr_elbow,
        },
        "head_share": share,
    }




def _auto_layout_thresholds(df: pd.DataFrame, cfg: Dict[str, Any]) -> Dict[str, Any]:
    """从候选分布里校准：有效 slot 下限、规则布局 rigid 上尾、variant 下尾、叠图 IoU/扩散阈值。"""
    out: Dict[str, Any] = {}
    if len(df) == 0:
        return out
    work = df.copy()
    for c in ["effective_slot_count", "rigid_grid_score", "collage_variant_score", "max_slot_iou", "layout_spread_score", "placeholder_count"]:
        if c in work.columns:
            work[c] = pd.to_numeric(work[c], errors="coerce").fillna(0.0)

    # 每模板只取最高 distribution 的候选，避免候选多的模板过度影响阈值。
    if "distribution_score" in work.columns and "template_id" in work.columns:
        best = work.sort_values(["template_id", "distribution_score"], ascending=[True, False]).groupby("template_id", as_index=False).head(1)
    else:
        best = work

    slot_vals = pd.to_numeric(best.get("effective_slot_count", pd.Series(dtype=float)), errors="coerce").dropna()
    if len(slot_vals) >= int(cfg.get("small_sample_n", 25)):
        # 结构下限不是取头部，而是取样本下四分位；再限制到 [2,3]，避免误杀少量 2 图拼贴，也避免单图/叠图混入。
        min_eff = int(max(2, min(3, math.floor(float(slot_vals.quantile(0.25))))))
        slot_method = "q25_best_per_template_capped_2_3"
    else:
        min_eff = int(cfg.get("min_effective_slot_count_for_puzzle", 2))
        slot_method = "bootstrap_config_small_sample"

    regular_pool = work[pd.to_numeric(work.get("effective_slot_count", 0), errors="coerce").fillna(0) >= max(3, min_eff)]
    if len(regular_pool) >= int(cfg.get("small_sample_n", 25)):
        rigid_head = auto_head_threshold(regular_pool["rigid_grid_score"].tolist(), cfg)
        rigid_thr = float(rigid_head.get("threshold", cfg.get("rigid_grid_score_threshold", 0.72)))
        variant_thr = float(regular_pool["collage_variant_score"].quantile(0.35))
        regular_method = "distribution_upper_tail_rigid_and_q35_variant"
    else:
        rigid_head = {}
        rigid_thr = float(cfg.get("rigid_grid_score_threshold", 0.72))
        variant_thr = float(cfg.get("rigid_grid_variant_keep_threshold", 0.32))
        regular_method = "bootstrap_config_small_sample"

    overlay_pool = work[pd.to_numeric(work.get("placeholder_count", 0), errors="coerce").fillna(0) >= 2]
    if len(overlay_pool) >= int(cfg.get("small_sample_n", 25)):
        iou_thr = float(max(0.50, overlay_pool["max_slot_iou"].quantile(0.85)))
        spread_thr = float(max(0.08, overlay_pool["layout_spread_score"].quantile(0.15)))
        overlay_method = "q85_iou_and_q15_spread"
    else:
        iou_thr = float(cfg.get("single_overlay_iou_threshold", 0.68))
        spread_thr = float(cfg.get("single_overlay_spread_threshold", 0.16))
        overlay_method = "bootstrap_config_small_sample"

    out.update({
        "min_effective_slot_count": min_eff,
        "min_effective_slot_count_method": slot_method,
        "dynamic_rigid_grid_score_threshold": rigid_thr,
        "dynamic_rigid_grid_detail": rigid_head,
        "dynamic_collage_variant_keep_threshold": variant_thr,
        "dynamic_single_overlay_iou_threshold": iou_thr,
        "dynamic_single_overlay_spread_threshold": spread_thr,
        "layout_threshold_method": {"regular": regular_method, "overlay": overlay_method},
    })
    return out


def _apply_dynamic_layout_rejection(df: pd.DataFrame, layout_thr: Dict[str, Any], cfg: Dict[str, Any]) -> pd.DataFrame:
    if len(df) == 0:
        return df
    min_eff = int(layout_thr.get("min_effective_slot_count", cfg.get("min_effective_slot_count_for_puzzle", 2)))
    rigid_thr = float(layout_thr.get("dynamic_rigid_grid_score_threshold", cfg.get("rigid_grid_score_threshold", 0.72)))
    variant_thr = float(layout_thr.get("dynamic_collage_variant_keep_threshold", cfg.get("rigid_grid_variant_keep_threshold", 0.32)))
    iou_thr = float(layout_thr.get("dynamic_single_overlay_iou_threshold", cfg.get("single_overlay_iou_threshold", 0.68)))
    spread_thr = float(layout_thr.get("dynamic_single_overlay_spread_threshold", cfg.get("single_overlay_spread_threshold", 0.16)))
    regular_min = int(cfg.get("regular_layout_min_effective_slots", 3))
    ph = pd.to_numeric(df.get("placeholder_count", 0), errors="coerce").fillna(0)
    eff = pd.to_numeric(df.get("effective_slot_count", ph), errors="coerce").fillna(0)
    raw = pd.to_numeric(df.get("raw_placeholder_n", ph), errors="coerce").fillna(0)
    iou = pd.to_numeric(df.get("max_slot_iou", 0), errors="coerce").fillna(0)
    spread = pd.to_numeric(df.get("layout_spread_score", 0), errors="coerce").fillna(0)
    rigid = pd.to_numeric(df.get("rigid_grid_score", 0), errors="coerce").fillna(0)
    variant = pd.to_numeric(df.get("collage_variant_score", 0), errors="coerce").fillna(0)

    single_overlay = (eff < min_eff) | ((raw <= 2) & ((iou >= iou_thr) | (spread <= spread_thr)))
    regular = (eff >= regular_min) & (rigid >= rigid_thr) & (variant <= variant_thr)
    rejected = single_overlay | regular
    reasons: List[str] = []
    for so, rg, e, r, iv, sp, rs, va in zip(single_overlay, regular, eff, raw, iou, spread, rigid, variant):
        if bool(so):
            reasons.append(f"single_or_overlay_by_distribution eff={e:.0f} raw={r:.0f} iou={iv:.3f} spread={sp:.3f}")
        elif bool(rg):
            reasons.append(f"regular_layout_by_distribution eff={e:.0f} rigid={rs:.3f} variant={va:.3f}")
        else:
            reasons.append("")
    df["is_single_or_overlay_layout"] = single_overlay.astype(int)
    df["is_regular_split_layout"] = regular.astype(int)
    df["is_layout_rejected"] = rejected.astype(int)
    df["layout_reject_reason"] = reasons
    df["dynamic_min_effective_slot_count"] = min_eff
    df["dynamic_rigid_grid_score_threshold"] = rigid_thr
    df["dynamic_collage_variant_keep_threshold"] = variant_thr
    return df

def calibrate_from_candidates(raw_candidates_csv: Path, out_dir: Path, cfg: Dict[str, Any]) -> Dict[str, Any]:
    df = pd.read_csv(raw_candidates_csv)
    if len(df) == 0:
        calib = {"ok": False, "reason": "no_candidates"}
        atomic_write_json(out_dir / "calibration.json", calib)
        return calib
    numeric_cols = [
        "active_count", "placeholder_count", "text_count", "type_diversity", "safe_window_duration_s",
        "interval_duration_s", "relative_gap_to_peak", "peak_active_count", "avg_overlap_count",
        "rigid_grid_score", "collage_variant_score", "is_rigid_grid", "grid_occupancy",
        "row_col_alignment_score", "axis_aligned_fraction", "scale_uniformity_score",
        "template_max_placeholder_count", "placeholder_peak_ratio", "is_incomplete_placeholder_stage",
        "effective_slot_count", "background_like_count", "raw_placeholder_n", "max_slot_iou", "mean_slot_iou",
        "layout_spread_score", "is_single_or_overlay_layout", "is_regular_split_layout", "is_layout_rejected"
    ]
    for c in numeric_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)

    df["distribution_score"] = percentile_rank_score(df)
    layout_thresholds = _auto_layout_thresholds(df, cfg) if cfg.get("use_dynamic_layout_thresholds", True) else {}
    df = _apply_dynamic_layout_rejection(df, layout_thresholds, cfg)
    if "template_id" in df.columns and "placeholder_count" in df.columns:
        df["template_max_placeholder_count"] = df.groupby("template_id")["placeholder_count"].transform("max")
        df["placeholder_peak_ratio"] = df["placeholder_count"] / df["template_max_placeholder_count"].replace(0, 1)
        df["is_incomplete_placeholder_stage"] = [
            int(not placeholder_stage_is_complete(int(ph), int(mx), cfg))
            for ph, mx in zip(df["placeholder_count"], df["template_max_placeholder_count"])
        ]

    # 头部阈值按“每个模板的最佳候选”分布校准，而不是按所有候选；避免候选数量多的模板放大权重。
    # 如果开启刚性多宫格过滤，阈值也基于非刚性候选估计，避免 2xN/3xN 宫格把头部阈值带歪。
    if cfg.get("filter_rigid_grid", True) and "is_layout_rejected" in df.columns:
        eligible_df = df[pd.to_numeric(df["is_layout_rejected"], errors="coerce").fillna(0).astype(int) != 1].copy()
        if len(eligible_df) == 0:
            eligible_df = df.copy()
    elif cfg.get("filter_rigid_grid", True) and "is_rigid_grid" in df.columns:
        eligible_df = df[pd.to_numeric(df["is_rigid_grid"], errors="coerce").fillna(0).astype(int) != 1].copy()
        if len(eligible_df) == 0:
            eligible_df = df.copy()
    else:
        eligible_df = df.copy()
    best_per_tpl = eligible_df.sort_values(["template_id", "distribution_score"], ascending=[True, False]).groupby("template_id", as_index=False).head(1)
    head = auto_head_threshold(best_per_tpl["distribution_score"].tolist(), cfg)

    active_head = auto_head_threshold(best_per_tpl["active_count"].tolist(), {**cfg, "head_policy": "auto"})
    min_active_layer_threshold = max(1, int(math.floor(float(active_head["threshold"]))))

    # 文字优先 gap 只从高质量文字候选里估计：如果文字候选距离峰值通常很小，gap 会收紧；如果模板普遍文字不在峰值，gap 会放宽。
    text_df = df[(df["has_text"] == 1) & (df["distribution_score"] >= df["distribution_score"].quantile(0.65))]
    text_df = text_df[text_df["relative_gap_to_peak"] <= 0.60]
    if len(text_df) >= max(10, int(0.05 * len(df))):
        text_gap = float(text_df["relative_gap_to_peak"].quantile(0.75))
        method = "q75_of_high_quality_text_candidates"
    else:
        text_gap = float(df["relative_gap_to_peak"].quantile(0.25))
        method = "fallback_global_gap_q25"
    text_gap = max(float(cfg["text_gap_min_cap"]), min(float(cfg["text_gap_max_cap"]), text_gap))

    # 多选 close delta：用同模板 top1-top2 差距的分布估计。差距越小，说明常有近似候选，允许多选范围越小。
    gaps = []
    for _, g in df.sort_values("distribution_score", ascending=False).groupby("template_id"):
        vals = g["distribution_score"].tolist()
        if len(vals) >= 2:
            gaps.append(max(0.0, vals[0] - vals[1]))
    if gaps:
        close_delta = float(pd.Series(gaps).quantile(0.25))
    else:
        close_delta = 0.05
    close_delta = max(0.015, min(float(cfg["close_score_delta_cap"]), close_delta))

    calib = {
        "ok": True,
        "created_at": now_ts(),
        "n_candidate_rows": int(len(df)),
        "n_templates": int(df["template_id"].nunique()),
        "n_eligible_candidate_rows": int(len(eligible_df)),
        "n_filtered_rigid_grid_candidates": int(len(df) - len(eligible_df)),
        "n_filtered_layout_rejected_candidates": int(pd.to_numeric(df.get("is_layout_rejected", 0), errors="coerce").fillna(0).astype(int).sum()) if "is_layout_rejected" in df.columns else 0,
        "n_filtered_single_or_overlay_candidates": int(pd.to_numeric(df.get("is_single_or_overlay_layout", 0), errors="coerce").fillna(0).astype(int).sum()) if "is_single_or_overlay_layout" in df.columns else 0,
        "n_filtered_regular_layout_candidates": int(pd.to_numeric(df.get("is_regular_split_layout", 0), errors="coerce").fillna(0).astype(int).sum()) if "is_regular_split_layout" in df.columns else 0,
        "layout_thresholds": layout_thresholds,
        "n_eligible_templates": int(eligible_df["template_id"].nunique()) if "template_id" in eligible_df.columns else 0,
        "score_threshold": head["threshold"],
        "score_threshold_detail": head,
        "min_active_layer_threshold": min_active_layer_threshold,
        "active_threshold_detail": active_head,
        "text_preferred_gap_threshold": text_gap,
        "text_preferred_gap_method": method,
        "close_score_delta": close_delta,
        "feature_stats": {c: robust_stats(df[c]) for c in numeric_cols if c in df.columns},
        "score_stats": robust_stats(df["distribution_score"]),
        "best_per_template_score_stats": robust_stats(best_per_tpl["distribution_score"]),
    }
    safe_mkdir(out_dir)
    scored_path = out_dir / "candidates_scored.csv"
    df.to_csv(scored_path, index=False, encoding="utf-8-sig")
    atomic_write_json(out_dir / "calibration.json", calib)
    return calib


def jaccard(a: Sequence[str], b: Sequence[str]) -> float:
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 1.0
    return len(sa & sb) / max(1, len(sa | sb))


def _candidate_time_value(c: CandidateInterval) -> float:
    return float(c.selected_time_s if c.selected_time_s is not None else c.mid_s)


def _prefer_later_candidate_obj(pool: List[CandidateInterval], score_map: Dict[str, float], best_score: float, cfg: Dict[str, Any]) -> Optional[CandidateInterval]:
    if not cfg.get("prefer_later_complete_frame", True) or not pool:
        return None
    delta = float(cfg.get("later_close_score_delta", 0.045))
    gap_cap = float(cfg.get("later_gap_to_peak_cap", 0.22))
    best_active = max(c.active_count for c in pool)
    best_placeholder = max(c.placeholder_count for c in pool)
    arr = [
        c for c in pool
        if score_map.get(c.candidate_id, 0.0) >= best_score - delta
        and c.relative_gap_to_peak <= gap_cap
        and c.active_count >= max(1, best_active - 1)
        and c.placeholder_count >= max(0, best_placeholder - 1)
    ]
    if not arr:
        return None
    return max(arr, key=lambda c: (
        _candidate_time_value(c),
        c.active_count,
        c.placeholder_count,
        c.text_count,
        c.safe_window_duration,
        score_map.get(c.candidate_id, 0.0),
    ))



def placeholder_stage_is_complete(ph: int, max_ph: int, cfg: Dict[str, Any]) -> bool:
    """
    判断候选是否处在“占位图完整出现”的阶段。
    对 2~6 图拼贴默认要求 ph == max_ph；大拼贴允许少量缺失，但仍要求接近峰值。
    """
    if not cfg.get("filter_incomplete_placeholder_stage", True):
        return True
    min_ph = int(cfg.get("min_placeholder_count_for_puzzle", 2))
    if max_ph < min_ph:
        return False
    if ph < min_ph:
        return False
    strict_leq = int(cfg.get("complete_stage_strict_peak_leq", 6))
    if max_ph <= strict_leq:
        return ph >= max_ph
    missing = max_ph - ph
    ratio = ph / max(1.0, float(max_ph))
    return (
        ratio >= float(cfg.get("min_placeholder_peak_ratio", 0.90))
        and missing <= int(cfg.get("max_missing_placeholders_large_template", 1))
    )


def placeholder_completion_reason(ph: int, max_ph: int, cfg: Dict[str, Any]) -> str:
    ratio = ph / max(1.0, float(max_ph))
    ok = placeholder_stage_is_complete(ph, max_ph, cfg)
    return f"placeholder_complete={int(ok)} ph={ph} max_ph={max_ph} ratio={ratio:.3f}"


def select_candidates_for_template(cands: List[CandidateInterval], score_map: Dict[str, float], calib: Dict[str, Any], cfg: Dict[str, Any]) -> List[Tuple[CandidateInterval, str, float]]:
    if not cands:
        return []

    # 先用全模板峰值 placeholder 过滤“半成品阶段”。
    # 注意必须在刚性宫格过滤前做：否则 2x2 完整宫格被过滤掉后，3/4 半成品会被误认为峰值。
    if cfg.get("filter_incomplete_placeholder_stage", True):
        max_ph_all = max([c.placeholder_count for c in cands] or [0])
        cands = [c for c in cands if placeholder_stage_is_complete(c.placeholder_count, max_ph_all, cfg)]
        if not cands:
            return []

    head_thr = float(calib.get("score_threshold", 0.0)) if calib.get("ok") else 0.0
    min_active = int(calib.get("min_active_layer_threshold", 1)) if calib.get("ok") else 1
    text_gap_thr = float(calib.get("text_preferred_gap_threshold", 0.25)) if calib.get("ok") else 0.25
    close_delta = float(calib.get("close_score_delta", 0.05)) if calib.get("ok") else 0.05

    # 先剔除“死板多宫格”：多 placeholder、严格行列、几乎无旋转/错落。若全是刚性宫格，则该模板不出图。
    if cfg.get("filter_rigid_grid", True):
        cands = [c for c in cands if not compute_layout_metrics_for_segments(c.active_segments, cfg).get("is_rigid_grid", 0)]
        if not cands:
            return []

    # 只要存在全局头部候选，就先在头部候选中选；否则 fallback 到模板内最优，但标记出来。
    sorted_c = sorted(cands, key=lambda c: (
        score_map.get(c.candidate_id, 0.0),
        c.active_count,
        c.placeholder_count,
        c.text_count,
        c.safe_window_duration,
        _candidate_time_value(c),
    ), reverse=True)
    head_c = [c for c in sorted_c if score_map.get(c.candidate_id, 0.0) >= head_thr]
    pool = head_c if head_c else sorted_c
    fallback_flag = "global_head" if head_c else "fallback_below_global_head"

    # 文字优先不是固定 25%：必须满足 1) 图层达到分布校准出的头部活跃阈值；2) 与模板峰值 gap 在校准范围内；3) 分数接近当前 best。
    best_score = score_map.get(pool[0].candidate_id, 0.0)
    chosen_first = pool[0]

    # 先做“尾部完整帧”偏好：分数接近且复杂度接近峰值时，优先更靠后的完成构图。
    later_candidate = _prefer_later_candidate_obj(pool, score_map, best_score, cfg)
    if later_candidate is not None:
        chosen_first = later_candidate
        fallback_flag += "+tail_complete_frame"

    if cfg.get("prefer_text", True):
        text_pool = [
            c for c in pool
            if c.has_text
            and c.active_count >= min_active
            and c.relative_gap_to_peak <= text_gap_thr
            and score_map.get(c.candidate_id, 0.0) >= best_score - close_delta
        ]
        if text_pool:
            chosen_first = max(text_pool, key=lambda c: (
                score_map.get(c.candidate_id, 0.0),
                c.text_count,
                c.active_count,
                c.placeholder_count,
                _candidate_time_value(c),
                c.safe_window_duration,
            ))
            fallback_flag += "+text_preferred"

    selected: List[Tuple[CandidateInterval, str, float]] = [(chosen_first, fallback_flag, score_map.get(chosen_first.candidate_id, 0.0))]
    max_n = int(cfg.get("max_frames_per_template", 1))
    if max_n <= 1:
        return selected

    # 允许多选：只从接近 best 的候选里补充，同时用时间距离 + active segment Jaccard 避免同片段近似重复。
    close_pool = [c for c in sorted_c if c is not chosen_first and score_map.get(c.candidate_id, 0.0) >= best_score - close_delta]
    for c in close_pool:
        if len(selected) >= max_n:
            break
        too_close = False
        for prev, _, _ in selected:
            dt = abs((c.selected_time_s or c.mid_s) - (prev.selected_time_s or prev.mid_s))
            sim = jaccard(c.active_segment_uids, prev.active_segment_uids)
            if dt < float(cfg["min_time_gap_between_frames_sec"]) or sim > float(cfg["max_active_segment_jaccard"]):
                too_close = True
                break
        if not too_close:
            selected.append((c, "close_candidate_diverse", score_map.get(c.candidate_id, 0.0)))
    return selected


# =============================================================================
# 槽位统计
# =============================================================================

def _collect_scalar_ids_from_mutable_node(node: Any, out: set) -> None:
    id_keys = ("id", "unique_id", "slot_id", "mutable_id", "material_id", "target_id", "ref_id")
    if isinstance(node, dict):
        for k in id_keys:
            v = node.get(k)
            if isinstance(v, (str, int, float)) and str(v).strip() != "":
                out.add(str(v))
        for k, v in node.items():
            kl = str(k).lower()
            if ("id" in kl or "slot" in kl or "mutable" in kl) and isinstance(v, list):
                for item in v:
                    if isinstance(item, (str, int, float)) and str(item).strip() != "":
                        out.add(str(item))
            if isinstance(v, (dict, list)):
                _collect_scalar_ids_from_mutable_node(v, out)
    elif isinstance(node, list):
        for item in node:
            if isinstance(item, (str, int, float)) and str(item).strip() != "":
                out.add(str(item))
            elif isinstance(item, (dict, list)):
                _collect_scalar_ids_from_mutable_node(item, out)


def collect_mutable_unique_ids(template: Dict[str, Any]) -> List[str]:
    out: set = set()
    def walk(node: Any) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                if str(k).lower() == "mutable":
                    _collect_scalar_ids_from_mutable_node(v, out)
                if isinstance(v, (dict, list)):
                    walk(v)
        elif isinstance(node, list):
            for item in node:
                if isinstance(item, (dict, list)):
                    walk(item)
    walk(template)
    return sorted(out)


def collect_track_slot_metrics(segs: List[VisualSegment]) -> Dict[str, Any]:
    allowed = {"text", "image", "video"}
    use = [s for s in segs if s.visual_type in allowed]
    slot_keys = []
    for s in use:
        key = s.segment_uid or s.segment_id or (f"{s.track_index}:{s.material_id}" if s.material_id else f"{s.track_index}:{s.segment_index}")
        slot_keys.append((s.visual_type, str(key)))
    all_slot_ids = sorted({k for _, k in slot_keys})
    text_slot_ids = sorted({k for t, k in slot_keys if t == "text"})
    image_slot_ids = sorted({k for t, k in slot_keys if t == "image"})
    video_slot_ids = sorted({k for t, k in slot_keys if t == "video"})
    return {
        "track_slot_count": len(all_slot_ids),
        "track_text_slot_count": len(text_slot_ids),
        "track_image_slot_count": len(image_slot_ids),
        "track_video_slot_count": len(video_slot_ids),
        "track_slot_ids_json": json.dumps(all_slot_ids, ensure_ascii=False),
        "track_text_slot_ids_json": json.dumps(text_slot_ids, ensure_ascii=False),
        "track_image_slot_ids_json": json.dumps(image_slot_ids, ensure_ascii=False),
        "track_video_slot_ids_json": json.dumps(video_slot_ids, ensure_ascii=False),
    }


# =============================================================================
# Profile / Extract 主流程
# =============================================================================

def analyze_template_json(template_id: str, template_json_path: Path, cfg: Dict[str, Any]) -> Tuple[List[CandidateInterval], Dict[str, Any]]:
    tpl = load_template_json(template_json_path)
    segs = collect_visual_segments(tpl, cfg)
    cands = build_candidates(template_id, segs, cfg)
    mutable_unique_ids = collect_mutable_unique_ids(tpl)
    slot_metrics = collect_track_slot_metrics(segs)
    profile = {
        "mutable_unique_slot_count": len(mutable_unique_ids),
        "mutable_unique_slot_ids_json": json.dumps(mutable_unique_ids, ensure_ascii=False),
        "template_id": template_id,
        "template_json_path": str(template_json_path),
        "total_visual_segment_count": len(segs),
        "candidate_count": len(cands),
        "visual_track_count": len({s.track_index for s in segs}),
        "text_segment_count": sum(1 for s in segs if s.visual_type == "text"),
        "sticker_segment_count": sum(1 for s in segs if s.visual_type == "sticker"),
        "image_segment_count": sum(1 for s in segs if s.visual_type == "image"),
        "video_segment_count": sum(1 for s in segs if s.visual_type == "video"),
        "peak_active_count": max([c.active_count for c in cands] or [0]),
        "max_placeholder_count": max([c.placeholder_count for c in cands] or [0]),
        "has_text_candidate": int(any(c.has_text for c in cands)),
        "rigid_grid_candidate_count": sum(1 for c in cands if compute_layout_metrics_for_segments(c.active_segments, cfg).get("is_rigid_grid", 0)),
        "max_rigid_grid_score": max([compute_layout_metrics_for_segments(c.active_segments, cfg).get("rigid_grid_score", 0.0) for c in cands] or [0.0]),
        "max_collage_variant_score": max([compute_layout_metrics_for_segments(c.active_segments, cfg).get("collage_variant_score", 0.0) for c in cands] or [0.0]),
        **slot_metrics,
        "status": "ok" if cands else "no_candidates",
        "error": "",
    }
    return cands, profile


def profile_one(row: TemplateRow, cfg: Dict[str, Any], paths: Dict[str, Path]) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    cache_root = paths["cache_root"]
    draft_root = cache_root / "drafts" / row.template_id
    zpaths = cache_paths(cache_root, row.template_id, row.zip_url, "zip")
    dl = download_with_cache(row.zip_url, zpaths["final"], cfg, "zip")
    json_path = safe_extract_zip(zpaths["final"], draft_root)
    cands, profile = analyze_template_json(row.template_id, json_path, cfg)
    profile.update({"zip_path": str(zpaths["final"]), "download_json": json.dumps(dl, ensure_ascii=False)})
    cand_rows = []
    for c in cands:
        r = c.to_row()
        r["mutable_unique_slot_count"] = profile.get("mutable_unique_slot_count", 0)
        r["mutable_unique_slot_ids_json"] = profile.get("mutable_unique_slot_ids_json", "[]")
        r["track_slot_count"] = profile.get("track_slot_count", 0)
        r["track_text_slot_count"] = profile.get("track_text_slot_count", 0)
        r["track_image_slot_count"] = profile.get("track_image_slot_count", 0)
        r["track_video_slot_count"] = profile.get("track_video_slot_count", 0)
        r["track_slot_ids_json"] = profile.get("track_slot_ids_json", "[]")
        r["track_text_slot_ids_json"] = profile.get("track_text_slot_ids_json", "[]")
        r["track_image_slot_ids_json"] = profile.get("track_image_slot_ids_json", "[]")
        r["track_video_slot_ids_json"] = profile.get("track_video_slot_ids_json", "[]")
        cand_rows.append(r)
    if cfg.get("low_storage", False):
        cleanup_cached_assets(row, paths, cfg, remove_zip=not cfg.get("keep_zip_cache", True), remove_draft=not cfg.get("keep_draft_cache", True), remove_video=False)
    return profile, cand_rows


def run_profile(rows: List[TemplateRow], cfg: Dict[str, Any], paths: Dict[str, Path]) -> None:
    profile_csv = paths["profile_csv"]
    cand_csv = paths["raw_candidates_csv"]
    fail_jsonl = paths["profile_fail_jsonl"]

    done = set()
    if cfg.get("skip_if_result_exists", True) and profile_csv.exists():
        try:
            old = pd.read_csv(profile_csv, dtype=str).fillna("")
            done = set(old.loc[old["status"].isin(["ok", "no_candidates"]), "template_id"].tolist())
        except Exception:
            done = set()
    todo = [r for r in rows if r.template_id not in done]

    profile_rows: List[Dict[str, Any]] = []
    candidate_rows: List[Dict[str, Any]] = []
    # 保留旧结果，避免中断重跑清空。
    if profile_csv.exists():
        profile_rows.extend(pd.read_csv(profile_csv).fillna("").to_dict("records"))
    if cand_csv.exists():
        candidate_rows.extend(pd.read_csv(cand_csv).fillna("").to_dict("records"))

    with ThreadPoolExecutor(max_workers=int(cfg["max_workers_profile"])) as ex:
        futs = {ex.submit(profile_one, r, cfg, paths): r for r in todo}
        with tqdm(total=len(futs), desc="Profile JSON", unit="tpl") as pbar:
            for fut in as_completed(futs):
                r = futs[fut]
                try:
                    prof, crows = fut.result()
                    profile_rows.append(prof)
                    candidate_rows.extend(crows)
                    tqdm.write(f"[PROFILE OK] {r.template_id} cand={prof.get('candidate_count')}")
                except Exception as e:
                    err_row = {"template_id": r.template_id, "status": "fail", "error": repr(e), "zip_url": r.zip_url}
                    profile_rows.append(err_row)
                    append_jsonl(fail_jsonl, {"template_id": r.template_id, "error": repr(e), "time": now_ts()})
                    tqdm.write(f"[PROFILE FAIL] {r.template_id} {repr(e)}")
                finally:
                    pbar.update(1)

    # 去重保存：同 template_id 保留最后一次 profile；候选按 candidate_id 去重。
    if profile_rows:
        pdf = pd.DataFrame(profile_rows)
        pdf = pdf.drop_duplicates(subset=["template_id"], keep="last")
        pdf.to_csv(profile_csv, index=False, encoding="utf-8-sig")
    if candidate_rows:
        cdf = pd.DataFrame(candidate_rows)
        cdf = cdf.drop_duplicates(subset=["candidate_id"], keep="last")
        cdf.to_csv(cand_csv, index=False, encoding="utf-8-sig")

    calibrate_from_candidates(cand_csv, paths["calibration_dir"], cfg)


def build_score_map(scored_csv: Path) -> Dict[str, float]:
    if not scored_csv.exists():
        return {}
    df = pd.read_csv(scored_csv).fillna("")
    return {str(r["candidate_id"]): float(r["distribution_score"]) for _, r in df.iterrows() if str(r.get("candidate_id", ""))}



def _json_loads_or(value: Any, default: Any) -> Any:
    if isinstance(value, (list, dict)):
        return value
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return default
    s = str(value)
    if not s:
        return default
    try:
        return json.loads(s)
    except Exception:
        return default


def _float_from_row(row: Dict[str, Any], key: str, default: float = 0.0) -> float:
    try:
        v = row.get(key, default)
        if v == "" or pd.isna(v):
            return default
        return float(v)
    except Exception:
        return default


def _int_from_row(row: Dict[str, Any], key: str, default: int = 0) -> int:
    try:
        v = row.get(key, default)
        if v == "" or pd.isna(v):
            return default
        return int(float(v))
    except Exception:
        return default


def _row_time_value(r: Dict[str, Any]) -> float:
    return _float_from_row(r, "selected_time_s", _float_from_row(r, "interval_mid_s"))


def _prefer_later_candidate_row(pool: List[Dict[str, Any]], best_score: float, cfg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    if not cfg.get("prefer_later_complete_frame", True) or not pool:
        return None
    delta = float(cfg.get("later_close_score_delta", 0.045))
    gap_cap = float(cfg.get("later_gap_to_peak_cap", 0.22))
    best_active = max(_float_from_row(r, "active_count") for r in pool)
    best_placeholder = max(_float_from_row(r, "placeholder_count") for r in pool)
    arr = [
        r for r in pool
        if _float_from_row(r, "distribution_score") >= best_score - delta
        and _float_from_row(r, "relative_gap_to_peak") <= gap_cap
        and _float_from_row(r, "active_count") >= max(1, best_active - 1)
        and _float_from_row(r, "placeholder_count") >= max(0, best_placeholder - 1)
    ]
    if not arr:
        return None
    return max(arr, key=lambda r: (
        _row_time_value(r),
        _float_from_row(r, "active_count"),
        _float_from_row(r, "placeholder_count"),
        _float_from_row(r, "text_count"),
        _float_from_row(r, "safe_window_duration_s"),
        _float_from_row(r, "distribution_score"),
    ))


def select_scored_candidate_rows_for_template(cand_rows: List[Dict[str, Any]], calib: Dict[str, Any], cfg: Dict[str, Any]) -> List[Tuple[Dict[str, Any], str, float]]:
    if not cand_rows:
        return []

    # 基于该模板全部候选的 max placeholder 做完整阶段过滤，避免抽到 2x2 只出现 3 格的半成品。
    # 必须先于 rigid-grid 过滤，否则完整但刚性的 2x2 被剔除后，3/4 半成品会漏过。
    if cfg.get("filter_incomplete_placeholder_stage", True):
        max_ph_all = max([_int_from_row(r, "placeholder_count", 0) for r in cand_rows] or [0])
        cand_rows = [
            r for r in cand_rows
            if placeholder_stage_is_complete(_int_from_row(r, "placeholder_count", 0), max_ph_all, cfg)
        ]
        if not cand_rows:
            return []

    if cfg.get("filter_rigid_grid", True):
        cand_rows = [
            r for r in cand_rows
            if _int_from_row(r, "is_layout_rejected", 0) != 1
            and _int_from_row(r, "is_rigid_grid", 0) != 1
            and _int_from_row(r, "is_single_or_overlay_layout", 0) != 1
            and _int_from_row(r, "is_regular_split_layout", 0) != 1
        ]
        if not cand_rows:
            return []
    if cfg.get("filter_single_image_template", True):
        min_ph = int(cfg.get("min_placeholder_count_for_puzzle", 2))
        min_eff = int(calib.get("layout_thresholds", {}).get("min_effective_slot_count", cfg.get("min_effective_slot_count_for_puzzle", 2))) if isinstance(calib, dict) else int(cfg.get("min_effective_slot_count_for_puzzle", 2))
        min_active_cfg = int(cfg.get("min_active_count_for_puzzle", 2))
        cand_rows = [
            r for r in cand_rows
            if _int_from_row(r, "placeholder_count", 0) >= min_ph
            and _int_from_row(r, "effective_slot_count", _int_from_row(r, "placeholder_count", 0)) >= min_eff
            and _int_from_row(r, "active_count", 0) >= min_active_cfg
        ]
        if not cand_rows:
            return []

    head_thr = float(calib.get("score_threshold", 0.0)) if calib.get("ok") else 0.0
    min_active = int(calib.get("min_active_layer_threshold", 1)) if calib.get("ok") else 1
    text_gap_thr = float(calib.get("text_preferred_gap_threshold", 0.25)) if calib.get("ok") else 0.25
    close_delta = float(calib.get("close_score_delta", 0.05)) if calib.get("ok") else 0.05

    sorted_rows = sorted(
        cand_rows,
        key=lambda r: (
            _float_from_row(r, "distribution_score"),
            _float_from_row(r, "active_count"),
            _float_from_row(r, "placeholder_count"),
            _float_from_row(r, "text_count"),
            _float_from_row(r, "safe_window_duration_s"),
            _row_time_value(r),
        ),
        reverse=True,
    )
    head_rows = [r for r in sorted_rows if _float_from_row(r, "distribution_score") >= head_thr]
    pool = head_rows if head_rows else sorted_rows
    flag = "global_head" if head_rows else "fallback_below_global_head"

    best_score = _float_from_row(pool[0], "distribution_score")
    chosen = pool[0]

    # 分数接近时，参考尾帧脚本，优先选择更靠后的完成构图帧。
    later_row = _prefer_later_candidate_row(pool, best_score, cfg)
    if later_row is not None:
        chosen = later_row
        flag += "+tail_complete_frame"

    if cfg.get("prefer_text", True):
        text_pool = [
            r for r in pool
            if _int_from_row(r, "has_text", 0) == 1
            and _float_from_row(r, "active_count") >= min_active
            and _float_from_row(r, "relative_gap_to_peak") <= text_gap_thr
            and _float_from_row(r, "distribution_score") >= best_score - close_delta
        ]
        if text_pool:
            chosen = max(text_pool, key=lambda r: (
                _float_from_row(r, "distribution_score"),
                _float_from_row(r, "text_count"),
                _float_from_row(r, "active_count"),
                _float_from_row(r, "placeholder_count"),
                _row_time_value(r),
                _float_from_row(r, "safe_window_duration_s"),
            ))
            flag += "+text_preferred"

    selected: List[Tuple[Dict[str, Any], str, float]] = [(chosen, flag, _float_from_row(chosen, "distribution_score"))]
    # max_frames_per_template 是最终输出数量；candidate_fallback_pool_size 是内部尝试池大小。
    # 例如最终只要 1 张，也允许先尝试 top 8 个候选，遇到未完成/黑屏帧就继续换候选。
    max_n = max(int(cfg.get("max_frames_per_template", 1)), int(cfg.get("candidate_fallback_pool_size", 1)))
    if max_n <= 1:
        return selected

    chosen_time = _float_from_row(chosen, "selected_time_s", _float_from_row(chosen, "interval_mid_s"))
    chosen_uids = _json_loads_or(chosen.get("active_segment_uids_json"), [])
    close_pool = [r for r in sorted_rows if str(r.get("candidate_id")) != str(chosen.get("candidate_id")) and _float_from_row(r, "distribution_score") >= best_score - close_delta]
    for r in close_pool:
        if len(selected) >= max_n:
            break
        t = _float_from_row(r, "selected_time_s", _float_from_row(r, "interval_mid_s"))
        uids = _json_loads_or(r.get("active_segment_uids_json"), [])
        too_close = False
        for prev, _, _ in selected:
            pt = _float_from_row(prev, "selected_time_s", _float_from_row(prev, "interval_mid_s"))
            puids = _json_loads_or(prev.get("active_segment_uids_json"), [])
            if abs(t - pt) < float(cfg["min_time_gap_between_frames_sec"]) or jaccard(uids, puids) > float(cfg["max_active_segment_jaccard"]):
                too_close = True
                break
        if not too_close:
            selected.append((r, "close_candidate_diverse", _float_from_row(r, "distribution_score")))
    return selected



# v8：统一 result 汇总字段。目标是让 results.csv 自己就能完成验收，不必再手动 join
# profile/template_profile.csv、profile/candidates_raw.csv、calibration/candidates_scored.csv。
RESULT_PROFILE_FIELDS = [
    "candidate_count_all",
    "eligible_candidate_count_before_filter",
    "layout_rejected_candidate_count",
    "rigid_grid_candidate_count",
    "single_or_overlay_candidate_count",
    "regular_split_candidate_count",
    "incomplete_placeholder_stage_candidate_count",
    "max_distribution_score",
    "max_active_count",
    "max_text_count",
    "max_image_count",
    "max_video_count",
    "max_placeholder_count",
    "max_effective_slot_count",
    "template_max_placeholder_count",
    "has_text_candidate",
    "mutable_unique_slot_count",
    "mutable_unique_slot_ids_json",
    "track_slot_count",
    "track_text_slot_count",
    "track_image_slot_count",
    "track_video_slot_count",
    "track_slot_ids_json",
    "track_text_slot_ids_json",
    "track_image_slot_ids_json",
    "track_video_slot_ids_json",
]

RESULT_CANDIDATE_FIELDS = [
    "candidate_id",
    "interval_start_s",
    "interval_end_s",
    "interval_mid_s",
    "interval_duration_s",
    "safe_window_duration_s",
    "active_count",
    "text_count",
    "sticker_count",
    "image_count",
    "video_count",
    "placeholder_count",
    "effective_slot_count",
    "background_like_count",
    "raw_placeholder_n",
    "max_slot_iou",
    "mean_slot_iou",
    "layout_spread_score",
    "is_single_or_overlay_layout",
    "is_regular_split_layout",
    "layout_reject_reason",
    "type_diversity",
    "has_text",
    "peak_active_count",
    "avg_overlap_count",
    "relative_gap_to_peak",
    "rigid_grid_score",
    "collage_variant_score",
    "is_rigid_grid",
    "grid_occupancy",
    "row_col_alignment_score",
    "axis_aligned_fraction",
    "scale_uniformity_score",
    "x_cluster_count",
    "y_cluster_count",
    "rigid_grid_reason",
    "distribution_score",
    "is_layout_rejected",
    "dynamic_min_effective_slot_count",
    "dynamic_rigid_grid_score_threshold",
    "dynamic_collage_variant_keep_threshold",
    "placeholder_peak_ratio",
    "is_incomplete_placeholder_stage",
    "breakdown_json",
    "active_segment_uids_json",
    "active_segments_json",
    "avoid_windows_json",
    "safe_windows_json",
]


def _max_int_in_rows(rows: List[Dict[str, Any]], key: str, default: int = 0) -> int:
    return max([_int_from_row(r, key, default) for r in rows] or [default])


def _max_float_in_rows(rows: List[Dict[str, Any]], key: str, default: float = 0.0) -> float:
    return max([_float_from_row(r, key, default) for r in rows] or [default])


def _profile_from_candidate_rows(cand_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """从 scored/raw candidate 行里汇总模板级槽位与候选统计，写回 results.csv。"""
    if not cand_rows:
        return {
            "candidate_count_all": 0,
            "eligible_candidate_count_before_filter": 0,
            "layout_rejected_candidate_count": 0,
            "rigid_grid_candidate_count": 0,
            "single_or_overlay_candidate_count": 0,
            "regular_split_candidate_count": 0,
            "incomplete_placeholder_stage_candidate_count": 0,
            "max_distribution_score": 0.0,
            "max_active_count": 0,
            "max_text_count": 0,
            "max_image_count": 0,
            "max_video_count": 0,
            "max_placeholder_count": 0,
            "max_effective_slot_count": 0,
            "template_max_placeholder_count": 0,
            "has_text_candidate": 0,
            "mutable_unique_slot_count": 0,
            "mutable_unique_slot_ids_json": "[]",
            "track_slot_count": 0,
            "track_text_slot_count": 0,
            "track_image_slot_count": 0,
            "track_video_slot_count": 0,
            "track_slot_ids_json": "[]",
            "track_text_slot_ids_json": "[]",
            "track_image_slot_ids_json": "[]",
            "track_video_slot_ids_json": "[]",
        }

    first = cand_rows[0]
    out: Dict[str, Any] = {
        "candidate_count_all": len(cand_rows),
        "eligible_candidate_count_before_filter": len(cand_rows),
        "layout_rejected_candidate_count": sum(1 for r in cand_rows if _int_from_row(r, "is_layout_rejected", 0) == 1),
        "rigid_grid_candidate_count": sum(1 for r in cand_rows if _int_from_row(r, "is_rigid_grid", 0) == 1),
        "single_or_overlay_candidate_count": sum(1 for r in cand_rows if _int_from_row(r, "is_single_or_overlay_layout", 0) == 1),
        "regular_split_candidate_count": sum(1 for r in cand_rows if _int_from_row(r, "is_regular_split_layout", 0) == 1),
        "incomplete_placeholder_stage_candidate_count": sum(1 for r in cand_rows if _int_from_row(r, "is_incomplete_placeholder_stage", 0) == 1),
        "max_distribution_score": round(_max_float_in_rows(cand_rows, "distribution_score", 0.0), 6),
        "max_active_count": _max_int_in_rows(cand_rows, "active_count", 0),
        "max_text_count": _max_int_in_rows(cand_rows, "text_count", 0),
        "max_image_count": _max_int_in_rows(cand_rows, "image_count", 0),
        "max_video_count": _max_int_in_rows(cand_rows, "video_count", 0),
        "max_placeholder_count": _max_int_in_rows(cand_rows, "placeholder_count", 0),
        "max_effective_slot_count": _max_int_in_rows(cand_rows, "effective_slot_count", 0),
        "template_max_placeholder_count": _max_int_in_rows(cand_rows, "template_max_placeholder_count", _max_int_in_rows(cand_rows, "placeholder_count", 0)),
        "has_text_candidate": int(any(_int_from_row(r, "has_text", 0) == 1 or _int_from_row(r, "text_count", 0) > 0 for r in cand_rows)),
    }
    for k in [
        "mutable_unique_slot_count",
        "mutable_unique_slot_ids_json",
        "track_slot_count",
        "track_text_slot_count",
        "track_image_slot_count",
        "track_video_slot_count",
        "track_slot_ids_json",
        "track_text_slot_ids_json",
        "track_image_slot_ids_json",
        "track_video_slot_ids_json",
    ]:
        out[k] = first.get(k, 0 if k.endswith("_count") else "[]")
    return out


def _candidate_result_fields(cr: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k in RESULT_CANDIDATE_FIELDS:
        if k in cr:
            out[k] = cr.get(k, "")
    # result 里的 selected_time_s 是实际抽帧时间；这里单独保存候选建议时间，避免覆盖。
    out["candidate_selected_time_s"] = cr.get("selected_time_s", "")
    return out


def _selection_diagnostics_from_rows(cand_rows: List[Dict[str, Any]], calib: Dict[str, Any], cfg: Dict[str, Any]) -> Dict[str, Any]:
    """无候选时写入诊断，便于只看 results.csv 判断被哪类规则过滤。"""
    profile = _profile_from_candidate_rows(cand_rows)
    if not cand_rows:
        return {**profile, "selection_diagnostics_json": json.dumps({"reason": "no_scored_candidate_rows"}, ensure_ascii=False)}

    max_ph_all = _max_int_in_rows(cand_rows, "placeholder_count", 0)
    min_ph = int(cfg.get("min_placeholder_count_for_puzzle", 2))
    min_eff = int(calib.get("layout_thresholds", {}).get("min_effective_slot_count", cfg.get("min_effective_slot_count_for_puzzle", 2))) if isinstance(calib, dict) else int(cfg.get("min_effective_slot_count_for_puzzle", 2))
    min_active = int(cfg.get("min_active_count_for_puzzle", 2))

    diag = {
        "candidate_count_all": len(cand_rows),
        "max_placeholder_count": max_ph_all,
        "incomplete_stage_count": sum(1 for r in cand_rows if not placeholder_stage_is_complete(_int_from_row(r, "placeholder_count", 0), max_ph_all, cfg)),
        "layout_rejected_count": profile.get("layout_rejected_candidate_count", 0),
        "rigid_grid_count": profile.get("rigid_grid_candidate_count", 0),
        "single_or_overlay_count": profile.get("single_or_overlay_candidate_count", 0),
        "regular_split_count": profile.get("regular_split_candidate_count", 0),
        "below_min_placeholder_count": sum(1 for r in cand_rows if _int_from_row(r, "placeholder_count", 0) < min_ph),
        "below_min_effective_slot_count": sum(1 for r in cand_rows if _int_from_row(r, "effective_slot_count", _int_from_row(r, "placeholder_count", 0)) < min_eff),
        "below_min_active_count": sum(1 for r in cand_rows if _int_from_row(r, "active_count", 0) < min_active),
        "min_placeholder_required": min_ph,
        "min_effective_slot_required": min_eff,
        "min_active_required": min_active,
        "score_threshold": float(calib.get("score_threshold", 0.0)) if isinstance(calib, dict) else 0.0,
    }
    # 给一个最高分候选作为人工排查锚点，即使它最终被过滤。
    top = max(cand_rows, key=lambda r: _float_from_row(r, "distribution_score", 0.0))
    top_fields = {f"top_candidate_{k}": v for k, v in _candidate_result_fields(top).items() if k not in {"active_segments_json", "avoid_windows_json", "safe_windows_json", "rigid_grid_reason"}}
    return {**profile, **top_fields, "selection_diagnostics_json": json.dumps(diag, ensure_ascii=False)}


def extract_one_from_scored(row: TemplateRow, cand_rows: List[Dict[str, Any]], cfg: Dict[str, Any], paths: Dict[str, Path], calib: Dict[str, Any], dry_run: bool = False) -> List[Dict[str, Any]]:
    # v8 修正：原函数直接使用 profile.get(...)，但这里没有 profile 变量，导致大量 NameError fail。
    # 这里从 cand_rows 汇总出模板级 profile/槽位统计，后续 result/no_candidate/fail 都共用。
    profile = _profile_from_candidate_rows(cand_rows)
    selected = select_scored_candidate_rows_for_template(cand_rows, calib, cfg)
    if not selected:
        row_out = {
            "template_id": row.template_id,
            "rank": 0,
            "status": "no_candidate",
            "error": "no eligible candidate after rigid-grid/single-image/global selection",
            "score_threshold": round(float(calib.get("score_threshold", 0)), 6) if calib else "",
            "frame_path": "",
        }
        row_out.update(_selection_diagnostics_from_rows(cand_rows, calib, cfg))
        return [row_out]

    video_path: Optional[Path] = None
    video_dl: Dict[str, Any] = {}
    video_dur: Optional[float] = None
    if not dry_run:
        vpaths = cache_paths(paths["cache_root"], row.template_id, row.video_url, "video")
        video_dl = download_with_cache(row.video_url, vpaths["final"], cfg, "video")
        video_path = vpaths["final"]
        video_dur = ffprobe_duration(video_path)

    out_rows: List[Dict[str, Any]] = []
    skipped_attempts: List[Dict[str, Any]] = []
    max_output = int(cfg.get("max_frames_per_template", 1))
    output_rank = 1

    for try_rank, (cr, reason, score) in enumerate(selected, start=1):
        if len(out_rows) >= max_output:
            break
        preferred = _float_from_row(cr, "selected_time_s", _float_from_row(cr, "interval_mid_s"))
        safe_json = _json_loads_or(cr.get("safe_windows_json"), [])
        safe_windows: List[Tuple[float, float]] = []
        for w in safe_json:
            if isinstance(w, dict):
                a, b = _float_from_row(w, "start_s"), _float_from_row(w, "end_s")
            elif isinstance(w, (list, tuple)) and len(w) >= 2:
                a, b = float(w[0]), float(w[1])
            else:
                continue
            if b > a:
                safe_windows.append((a, b))

        frame_path = paths["frames_dir"] / f"{row.template_id}__puzzle_{output_rank:02d}.jpg"
        if dry_run:
            extract_info = {"ok": True, "final_time_s": preferred, "reason": "dry_run"}
        else:
            assert video_path is not None
            extract_info = extract_frame_with_retry(video_path, frame_path, preferred, safe_windows, video_dur, cfg)

        # 关键：如果这个候选抽出来仍是黑屏/白屏/低对比/大面积空白未完成帧，不落结果，继续尝试下一个候选。
        if not dry_run and not extract_info.get("ok"):
            skipped_attempts.append({
                "candidate_id": cr.get("candidate_id", ""),
                "try_rank": try_rank,
                "preferred_time_s": round(float(preferred), 6),
                "extract_info": extract_info,
                "active_count": _int_from_row(cr, "active_count"),
                "placeholder_count": _int_from_row(cr, "placeholder_count"),
                "reason": "frame_quality_or_completeness_failed",
            })
            try:
                frame_path.unlink(missing_ok=True)
            except Exception:
                pass
            continue

        row_out = {
            "template_id": row.template_id,
            "rank": output_rank,
            "try_rank": try_rank,
            "status": "ok" if extract_info.get("ok") else "ok_low_quality_or_fallback",
            "selection_reason": reason,
            "distribution_score": round(score, 6),
            "score_threshold": round(float(calib.get("score_threshold", 0)), 6) if calib else "",
            "candidate_id": cr.get("candidate_id", ""),
            "selected_time_s": round(float(extract_info.get("final_time_s", preferred)), 6),
            "preferred_time_s": round(float(preferred), 6),
            "interval_start_s": _float_from_row(cr, "interval_start_s"),
            "interval_end_s": _float_from_row(cr, "interval_end_s"),
            "active_count": _int_from_row(cr, "active_count"),
            "text_count": _int_from_row(cr, "text_count"),
            "placeholder_count": _int_from_row(cr, "placeholder_count"),
            "effective_slot_count": _int_from_row(cr, "effective_slot_count", _int_from_row(cr, "placeholder_count", 0)),
            "mutable_unique_slot_count": _int_from_row(cr, "mutable_unique_slot_count", profile.get("mutable_unique_slot_count", 0) if isinstance(profile, dict) else 0),
            "track_slot_count": _int_from_row(cr, "track_slot_count", profile.get("track_slot_count", 0) if isinstance(profile, dict) else 0),
            "track_text_slot_count": _int_from_row(cr, "track_text_slot_count", profile.get("track_text_slot_count", 0) if isinstance(profile, dict) else 0),
            "track_image_slot_count": _int_from_row(cr, "track_image_slot_count", profile.get("track_image_slot_count", 0) if isinstance(profile, dict) else 0),
            "track_video_slot_count": _int_from_row(cr, "track_video_slot_count", profile.get("track_video_slot_count", 0) if isinstance(profile, dict) else 0),
            "is_layout_rejected": _int_from_row(cr, "is_layout_rejected", 0),
            "is_single_or_overlay_layout": _int_from_row(cr, "is_single_or_overlay_layout", 0),
            "is_regular_split_layout": _int_from_row(cr, "is_regular_split_layout", 0),
            "layout_reject_reason": cr.get("layout_reject_reason", ""),
            "max_slot_iou": _float_from_row(cr, "max_slot_iou", 0.0),
            "layout_spread_score": _float_from_row(cr, "layout_spread_score", 0.0),
            "template_max_placeholder_count": _int_from_row(cr, "template_max_placeholder_count", 0),
            "placeholder_peak_ratio": _float_from_row(cr, "placeholder_peak_ratio", 0.0),
            "is_incomplete_placeholder_stage": _int_from_row(cr, "is_incomplete_placeholder_stage", 0),
            "type_diversity": _int_from_row(cr, "type_diversity"),
            "relative_gap_to_peak": _float_from_row(cr, "relative_gap_to_peak"),
            "safe_window_duration_s": _float_from_row(cr, "safe_window_duration_s"),
            "rigid_grid_score": _float_from_row(cr, "rigid_grid_score"),
            "collage_variant_score": _float_from_row(cr, "collage_variant_score"),
            "is_rigid_grid": _int_from_row(cr, "is_rigid_grid"),
            "rigid_grid_reason": cr.get("rigid_grid_reason", ""),
            "frame_path": str(frame_path) if not dry_run else "",
            "video_path": str(video_path) if video_path else "",
            "template_json_path": "",
            "breakdown_json": cr.get("breakdown_json", ""),
            "active_segments_json": cr.get("active_segments_json", ""),
            "safe_windows_json": cr.get("safe_windows_json", ""),
            "avoid_windows_json": cr.get("avoid_windows_json", ""),
            "extract_info_json": json.dumps(extract_info, ensure_ascii=False),
            "skipped_candidates_json": json.dumps(skipped_attempts, ensure_ascii=False),
            "video_download_json": json.dumps(video_dl, ensure_ascii=False),
            "profile_json": "",
            "error": "",
        }
        # v8：把候选层/槽位层/模板层统计全部补齐到 result 一行里。
        merged_fields = {}
        merged_fields.update(profile)
        merged_fields.update(_candidate_result_fields(cr))
        row_out.update({k: v for k, v in merged_fields.items() if k not in row_out or row_out.get(k, "") == ""})
        row_out["selected_candidate_slot_summary_json"] = json.dumps({
            "active_count": row_out.get("active_count", ""),
            "placeholder_count": row_out.get("placeholder_count", ""),
            "effective_slot_count": row_out.get("effective_slot_count", ""),
            "raw_placeholder_n": row_out.get("raw_placeholder_n", ""),
            "background_like_count": row_out.get("background_like_count", ""),
            "image_count": row_out.get("image_count", ""),
            "video_count": row_out.get("video_count", ""),
            "text_count": row_out.get("text_count", ""),
            "sticker_count": row_out.get("sticker_count", ""),
            "max_slot_iou": row_out.get("max_slot_iou", ""),
            "layout_spread_score": row_out.get("layout_spread_score", ""),
            "is_single_or_overlay_layout": row_out.get("is_single_or_overlay_layout", ""),
            "is_regular_split_layout": row_out.get("is_regular_split_layout", ""),
            "is_rigid_grid": row_out.get("is_rigid_grid", ""),
        }, ensure_ascii=False)
        if cfg.get("write_debug_json", True):
            debug_path = paths["debug_dir"] / f"{row.template_id}__puzzle_{output_rank:02d}.json"
            atomic_write_json(debug_path, row_out)
        out_rows.append(row_out)
        output_rank += 1

    if not out_rows:
        # 所有候选都因为单图/质量/完整性失败被跳过：保留原因，但不保留垃圾帧。
        failed_row = {
            "template_id": row.template_id,
            "rank": 0,
            "status": "no_good_frame_after_quality_filter",
            "error": "all selected fallback candidates failed frame quality/completeness check",
            "skipped_candidates_json": json.dumps(skipped_attempts, ensure_ascii=False),
            "video_download_json": json.dumps(video_dl, ensure_ascii=False),
            "frame_path": "",
        }
        failed_row.update(profile)
        if selected:
            best_failed_cr = selected[0][0]
            failed_row.update(_candidate_result_fields(best_failed_cr))
            failed_row["selected_candidate_slot_summary_json"] = json.dumps({
                "active_count": failed_row.get("active_count", ""),
                "placeholder_count": failed_row.get("placeholder_count", ""),
                "effective_slot_count": failed_row.get("effective_slot_count", ""),
                "image_count": failed_row.get("image_count", ""),
                "video_count": failed_row.get("video_count", ""),
                "text_count": failed_row.get("text_count", ""),
                "sticker_count": failed_row.get("sticker_count", ""),
            }, ensure_ascii=False)
        out_rows.append(failed_row)

    if cfg.get("low_storage", False):
        cleanup_cached_assets(row, paths, cfg, remove_zip=False, remove_draft=False, remove_video=not cfg.get("keep_video_cache", True))
    return out_rows


def extract_one(row: TemplateRow, cfg: Dict[str, Any], paths: Dict[str, Path], score_map: Dict[str, float], calib: Dict[str, Any], dry_run: bool = False) -> List[Dict[str, Any]]:
    cache_root = paths["cache_root"]
    draft_root = cache_root / "drafts" / row.template_id
    zpaths = cache_paths(cache_root, row.template_id, row.zip_url, "zip")
    if not zpaths["final"].exists():
        download_with_cache(row.zip_url, zpaths["final"], cfg, "zip")
    json_path = safe_extract_zip(zpaths["final"], draft_root)
    cands, profile = analyze_template_json(row.template_id, json_path, cfg)
    selected = select_candidates_for_template(cands, score_map, calib, cfg)
    if not selected:
        return [{"template_id": row.template_id, "status": "no_candidate", "error": "no candidate after selection",
                 "mutable_unique_slot_count": profile.get("mutable_unique_slot_count", 0),
                 "track_slot_count": profile.get("track_slot_count", 0),
                 "track_text_slot_count": profile.get("track_text_slot_count", 0),
                 "track_image_slot_count": profile.get("track_image_slot_count", 0),
                 "track_video_slot_count": profile.get("track_video_slot_count", 0)}]

    video_path: Optional[Path] = None
    video_dl: Dict[str, Any] = {}
    video_dur: Optional[float] = None
    if not dry_run:
        vpaths = cache_paths(cache_root, row.template_id, row.video_url, "video")
        video_dl = download_with_cache(row.video_url, vpaths["final"], cfg, "video")
        video_path = vpaths["final"]
        video_dur = ffprobe_duration(video_path)

    out_rows: List[Dict[str, Any]] = []
    for rank, (cand, reason, score) in enumerate(selected, start=1):
        frame_path = paths["frames_dir"] / f"{row.template_id}__puzzle_{rank:02d}.jpg"
        extract_info: Dict[str, Any]
        final_time = cand.selected_time_s if cand.selected_time_s is not None else cand.mid_s
        if dry_run:
            extract_info = {"ok": True, "final_time_s": final_time, "reason": "dry_run"}
        else:
            assert video_path is not None
            extract_info = extract_frame_with_retry(video_path, frame_path, final_time, cand.safe_windows, video_dur, cfg)
        row_out = {
            "template_id": row.template_id,
            "rank": rank,
            "status": "ok" if extract_info.get("ok") else "ok_low_quality_or_fallback",
            "selection_reason": reason,
            "distribution_score": round(score, 6),
            "score_threshold": round(float(calib.get("score_threshold", 0)), 6) if calib else "",
            "candidate_id": cand.candidate_id,
            "selected_time_s": round(float(extract_info.get("final_time_s", final_time)), 6),
            "preferred_time_s": round(float(final_time), 6),
            "interval_start_s": round(cand.start_s, 6),
            "interval_end_s": round(cand.end_s, 6),
            "active_count": cand.active_count,
            "text_count": cand.text_count,
            "placeholder_count": cand.placeholder_count,
            "type_diversity": cand.type_diversity,
            "relative_gap_to_peak": round(cand.relative_gap_to_peak, 6),
            "safe_window_duration_s": round(cand.safe_window_duration, 6),
            "rigid_grid_score": compute_layout_metrics_for_segments(cand.active_segments, cfg).get("rigid_grid_score", 0.0),
            "collage_variant_score": compute_layout_metrics_for_segments(cand.active_segments, cfg).get("collage_variant_score", 0.0),
            "is_rigid_grid": compute_layout_metrics_for_segments(cand.active_segments, cfg).get("is_rigid_grid", 0),
            "rigid_grid_reason": compute_layout_metrics_for_segments(cand.active_segments, cfg).get("rigid_grid_reason", ""),
            "frame_path": str(frame_path) if not dry_run else "",
            "video_path": str(video_path) if video_path else "",
            "template_json_path": str(json_path),
            "breakdown_json": json.dumps(cand.breakdown(), ensure_ascii=False),
            "active_segments_json": json.dumps([s.to_public_dict() for s in cand.active_segments], ensure_ascii=False),
            "safe_windows_json": json.dumps([{"start_s": round(a, 6), "end_s": round(b, 6)} for a, b in cand.safe_windows], ensure_ascii=False),
            "avoid_windows_json": json.dumps([{"start_s": round(a, 6), "end_s": round(b, 6), "reason": rs} for a, b, rs in cand.avoid_windows], ensure_ascii=False),
            "extract_info_json": json.dumps(extract_info, ensure_ascii=False),
            "video_download_json": json.dumps(video_dl, ensure_ascii=False),
            "profile_json": json.dumps(profile, ensure_ascii=False),
            "error": "",
        }
        if cfg.get("write_debug_json", True):
            debug_path = paths["debug_dir"] / f"{row.template_id}__puzzle_{rank:02d}.json"
            atomic_write_json(debug_path, row_out)
        out_rows.append(row_out)
    if cfg.get("low_storage", False):
        cleanup_cached_assets(row, paths, cfg, remove_zip=not cfg.get("keep_zip_cache", True), remove_draft=not cfg.get("keep_draft_cache", True), remove_video=not cfg.get("keep_video_cache", True))
    return out_rows


def append_rows_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    """Append/upsert results with schema evolution.

    v8 修正：旧版结果文件可能只有 3 列；新版 result 字段很多。
    这里每次按 template_id upsert，并用旧列+新列并集重写 CSV，避免旧 fail/no_candidate 残留，
    也避免 pandas/csv 追加时丢掉新增槽位字段。
    """
    if not rows:
        return
    safe_mkdir(path.parent)
    with WRITE_LOCK:
        old_rows: List[Dict[str, Any]] = []
        old_cols: List[str] = []
        if path.exists() and path.stat().st_size > 0:
            try:
                old_df = pd.read_csv(path, dtype=str).fillna("")
                old_cols = list(old_df.columns)
                old_rows = old_df.to_dict("records")
            except Exception:
                old_rows = []
                old_cols = []

        # 同一个 template_id 本轮重写，清掉旧版 fail/no_candidate/半截列结果。
        incoming_tids = {str(r.get("template_id", "")) for r in rows if str(r.get("template_id", ""))}
        if incoming_tids:
            old_rows = [r for r in old_rows if str(r.get("template_id", "")) not in incoming_tids]

        preferred_cols = [
            "template_id", "rank", "try_rank", "status", "error", "frame_path", "candidate_id",
            "selected_time_s", "preferred_time_s", "candidate_selected_time_s", "selection_reason",
            "distribution_score", "score_threshold",
        ] + RESULT_PROFILE_FIELDS + [
            "interval_start_s", "interval_end_s", "interval_mid_s", "interval_duration_s",
            "active_count", "text_count", "sticker_count", "image_count", "video_count",
            "placeholder_count", "effective_slot_count", "raw_placeholder_n", "background_like_count",
            "template_max_placeholder_count", "placeholder_peak_ratio", "is_incomplete_placeholder_stage",
            "max_slot_iou", "mean_slot_iou", "layout_spread_score", "grid_occupancy",
            "row_col_alignment_score", "axis_aligned_fraction", "scale_uniformity_score",
            "x_cluster_count", "y_cluster_count", "is_layout_rejected", "is_rigid_grid",
            "is_single_or_overlay_layout", "is_regular_split_layout", "layout_reject_reason",
            "rigid_grid_score", "collage_variant_score", "rigid_grid_reason",
            "selected_candidate_slot_summary_json", "selection_diagnostics_json",
            "breakdown_json", "active_segment_uids_json", "active_segments_json",
            "safe_windows_json", "avoid_windows_json", "skipped_candidates_json",
            "extract_info_json", "video_download_json", "video_path", "template_json_path", "profile_json",
        ]
        cols: List[str] = []
        seen = set()
        for c in preferred_cols + old_cols:
            if c not in seen:
                cols.append(c)
                seen.add(c)
        for r in old_rows + rows:
            for c in r.keys():
                if c not in seen:
                    cols.append(c)
                    seen.add(c)

        tmp = path.with_suffix(path.suffix + ".tmp")
        with open(tmp, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            for r in old_rows + rows:
                w.writerow({k: r.get(k, "") for k in cols})
        tmp.replace(path)



def _extract_quality_rows_from_results(result_csv: Path) -> List[Dict[str, Any]]:
    if not result_csv.exists():
        return []
    try:
        df = pd.read_csv(result_csv, dtype=str).fillna("")
    except Exception:
        return []
    rows: List[Dict[str, Any]] = []
    for _, r in df.iterrows():
        tid = str(r.get("template_id", ""))
        cid = str(r.get("candidate_id", ""))
        info = _json_loads_or(r.get("extract_info_json"), {})
        attempts = info.get("attempts") if isinstance(info, dict) else []
        if not isinstance(attempts, list):
            attempts = []
        for a in attempts:
            if not isinstance(a, dict):
                continue
            if "mean_luma" not in a:
                continue
            row = {"template_id": tid, "candidate_id": cid, "status": r.get("status", ""), "time_s": a.get("time_s", "")}
            for k in ["ok", "mean_luma", "std_luma", "nonblack_ratio", "nonwhite_ratio", "informative_ratio", "content_bbox_width_ratio", "content_bbox_height_ratio", "top_blank_ratio", "bottom_blank_ratio", "is_too_dark_aesthetic", "is_incomplete_canvas"]:
                row[k] = a.get(k, "")
            rows.append(row)
    return rows


def recalibrate_frame_quality_thresholds(paths: Dict[str, Path], cfg: Dict[str, Any]) -> Dict[str, Any]:
    rows = _extract_quality_rows_from_results(paths["result_csv"])
    metrics_path = paths["calibration_dir"] / "frame_quality_metrics.csv"
    calib_path = paths["calibration_dir"] / "frame_quality_calibration.json"
    if rows:
        pd.DataFrame(rows).to_csv(metrics_path, index=False, encoding="utf-8-sig")
    if len(rows) < int(cfg.get("frame_quality_min_sample", 80)):
        calib = {"ok": False, "reason": "not_enough_frame_metrics", "n": len(rows), "bootstrap_min_mean_luma_threshold": cfg.get("min_mean_luma_threshold", 28.0)}
        atomic_write_json(calib_path, calib)
        return calib
    df = pd.DataFrame(rows)
    x = pd.to_numeric(df["mean_luma"], errors="coerce").dropna()
    x = x[(x > 1) & (x < 254)]
    if len(x) < int(cfg.get("frame_quality_min_sample", 80)):
        calib = {"ok": False, "reason": "not_enough_valid_luma", "n": int(len(x)), "bootstrap_min_mean_luma_threshold": cfg.get("min_mean_luma_threshold", 28.0)}
        atomic_write_json(calib_path, calib)
        return calib
    q = float(cfg.get("frame_quality_dark_quantile", 0.08))
    st = robust_stats(x)
    q_thr = float(x.quantile(q))
    robust_low = float(st["median"] - 1.4826 * st["mad"] * 1.25)
    # 取下尾分位与 robust lower bound 中更严格但不过分极端的值，并保留 bootstrap floor。
    thr = max(float(cfg.get("min_mean_luma_threshold", 28.0)), min(q_thr, robust_low))
    calib = {
        "ok": True,
        "created_at": now_ts(),
        "n": int(len(x)),
        "min_mean_luma_threshold": thr,
        "method": "max(bootstrap_floor, min(q_dark, median-1.25*1.4826*MAD))",
        "dark_quantile": q,
        "q_threshold": q_thr,
        "robust_low_threshold": robust_low,
        "stats": st,
    }
    atomic_write_json(calib_path, calib)
    return calib


def apply_frame_quality_calibration(paths: Dict[str, Path], cfg: Dict[str, Any]) -> None:
    p = paths["calibration_dir"] / "frame_quality_calibration.json"
    if not p.exists():
        return
    try:
        c = read_json(p)
    except Exception:
        return
    if c.get("ok") and "min_mean_luma_threshold" in c:
        cfg["min_mean_luma_threshold"] = float(c["min_mean_luma_threshold"])

def run_extract(rows: List[TemplateRow], cfg: Dict[str, Any], paths: Dict[str, Path], dry_run: bool = False) -> None:
    calib_path = paths["calibration_dir"] / "calibration.json"
    scored_csv = paths["calibration_dir"] / "candidates_scored.csv"
    if not calib_path.exists() or not scored_csv.exists():
        if not paths["raw_candidates_csv"].exists():
            raise FileNotFoundError("没有 profile/candidates_raw.csv，先跑 --mode profile 或 --mode all")
        calibrate_from_candidates(paths["raw_candidates_csv"], paths["calibration_dir"], cfg)
    calib = read_json(calib_path)
    apply_frame_quality_calibration(paths, cfg)
    scored_df = pd.read_csv(scored_csv, dtype=str).fillna("")
    scored_by_tid: Dict[str, List[Dict[str, Any]]] = {}
    if "template_id" in scored_df.columns:
        for tid, g in scored_df.groupby("template_id"):
            scored_by_tid[str(tid)] = g.to_dict("records")

    result_csv = paths["result_csv"]
    done = read_done_ids_from_csv(result_csv) if cfg.get("skip_if_result_exists", True) else set()
    todo = [r for r in rows if r.template_id not in done]
    extract_limit = int(cfg.get("extract_limit", 0) or 0)
    if extract_limit > 0:
        todo = todo[:extract_limit]
    print(f"Extract pending this run: {len(todo)} / limit={extract_limit or 'all'}")

    with ThreadPoolExecutor(max_workers=int(cfg["max_workers_extract"])) as ex:
        futs = {ex.submit(extract_one_from_scored, r, scored_by_tid.get(r.template_id, []), cfg, paths, calib, dry_run): r for r in todo}
        with tqdm(total=len(futs), desc="Extract frames", unit="tpl") as pbar:
            for fut in as_completed(futs):
                r = futs[fut]
                try:
                    out_rows = fut.result()
                    append_rows_csv(result_csv, out_rows)
                    ok_n = sum(1 for x in out_rows if str(x.get("status", "")).startswith("ok"))
                    tqdm.write(f"[EXTRACT OK] {r.template_id} frames={ok_n}")
                except Exception as e:
                    fail = {"template_id": r.template_id, "rank": 0, "status": "fail", "error": repr(e)}
                    fail.update(_selection_diagnostics_from_rows(scored_by_tid.get(r.template_id, []), calib, cfg))
                    append_rows_csv(result_csv, [fail])
                    append_jsonl(paths["extract_fail_jsonl"], {"template_id": r.template_id, "error": repr(e), "time": now_ts()})
                    tqdm.write(f"[EXTRACT FAIL] {r.template_id} {repr(e)}")
                finally:
                    pbar.update(1)
    if not dry_run:
        fq = recalibrate_frame_quality_thresholds(paths, cfg)
        print(f"Frame quality calibration: {fq}")


def read_profile_done_ids(profile_csv: Path) -> set:
    """读取已完成 JSON 识别/profile 的 template_id。"""
    if not profile_csv.exists():
        return set()
    try:
        df = pd.read_csv(profile_csv, dtype=str).fillna("")
        if "template_id" not in df.columns or "status" not in df.columns:
            return set()
        return set(df.loc[df["status"].isin(["ok", "no_candidates"]), "template_id"].astype(str).tolist())
    except Exception:
        return set()


def limit_rows_for_run(rows: List[TemplateRow], cfg: Dict[str, Any], paths: Dict[str, Path], mode: str) -> List[TemplateRow]:
    """整体批处理限量。

    和 max_templates 不同：
    - max_templates 是先截断 CSV 原始前 N 行，重复跑容易永远卡在前 N 行；
    - run_limit 是先根据已有输出判断“尚未完成”，再从待处理池里取 N 个。

    mode=all 时，以 results.csv 为最终完成标记，因此 JSON 识别和抽帧会只围绕同一批 N 个模板执行。
    """
    run_limit = int(cfg.get("run_limit", 0) or 0)
    if run_limit <= 0 or mode == "calibrate":
        return rows

    if not cfg.get("skip_if_result_exists", True):
        done = set()
        done_desc = "no_skip"
    elif mode == "profile":
        done = read_profile_done_ids(paths["profile_csv"])
        done_desc = "profile_done"
    else:
        # extract/all 都以最终 results.csv 为准；这样 mode=all 可以完整跑 N 个：先识别 JSON，再抽帧。
        done = read_done_ids_from_csv(paths["result_csv"])
        done_desc = "result_done"

    pending = [r for r in rows if r.template_id not in done]
    limited = pending[:run_limit]
    print(f"Run limit:  {run_limit} ({done_desc}={len(done)}, pending_total={len(pending)}, this_run={len(limited)})")
    return limited

def make_paths(cfg: Dict[str, Any]) -> Dict[str, Path]:
    root = Path(cfg["project_root"]).resolve()
    cache_root = (root / cfg["cache_root"]).resolve()
    out_root = (root / cfg["out_root"]).resolve()
    paths = {
        "project_root": root,
        "cache_root": cache_root,
        "out_root": out_root,
        "profile_dir": out_root / "profile",
        "calibration_dir": out_root / "calibration",
        "frames_dir": out_root / "frames",
        "debug_dir": out_root / "debug",
        "logs_dir": out_root / "logs",
        "profile_csv": out_root / "profile" / "template_profile.csv",
        "raw_candidates_csv": out_root / "profile" / "candidates_raw.csv",
        "result_csv": out_root / "results.csv",
        "profile_fail_jsonl": out_root / "logs" / "profile_failed.jsonl",
        "extract_fail_jsonl": out_root / "logs" / "extract_failed.jsonl",
    }
    for p in [paths["cache_root"], paths["out_root"], paths["profile_dir"], paths["calibration_dir"], paths["frames_dir"], paths["debug_dir"], paths["logs_dir"]]:
        safe_mkdir(p)
    return paths


# =============================================================================
# CLI
# =============================================================================

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="CapCut 拼图玩法抽帧：下载缓存 + JSON 规则解析 + 分布校准 + 抽帧")
    p.add_argument("--csv_path", default=DEFAULT_CONFIG["csv_path"])
    p.add_argument("--project_root", default=DEFAULT_CONFIG["project_root"])
    p.add_argument("--cache_root", default=DEFAULT_CONFIG["cache_root"])
    p.add_argument("--out_root", default=DEFAULT_CONFIG["out_root"])
    p.add_argument("--mode", choices=["profile", "extract", "all", "calibrate"], default="all")
    p.add_argument("--template_id", default="")
    p.add_argument("--max_templates", type=int, default=0, help="从 CSV 原始顺序截断前 N 行；不建议用于分批续跑")
    p.add_argument("--run_limit", "--batch_limit", dest="run_limit", type=int, default=DEFAULT_CONFIG.get("run_limit", 0), help="整体每次最多处理 N 个尚未完成模板；mode=all 时包含 JSON 识别 + 抽帧；0 表示不限制")
    p.add_argument("--max_workers_profile", type=int, default=DEFAULT_CONFIG["max_workers_profile"])
    p.add_argument("--max_workers_extract", type=int, default=DEFAULT_CONFIG["max_workers_extract"])
    p.add_argument("--max_frames_per_template", type=int, default=DEFAULT_CONFIG["max_frames_per_template"])
    p.add_argument("--extract_limit", type=int, default=DEFAULT_CONFIG.get("extract_limit", 0), help="extract 阶段最多处理 N 个尚未完成的模板；0 表示不限制")
    p.add_argument("--candidate_time_strategy", choices=["tail", "center62"], default=DEFAULT_CONFIG.get("candidate_time_strategy", "tail"), help="抽帧时间点策略：tail=稳定窗口尾帧；center62=旧版窗口 62% 位置")
    p.add_argument("--head_policy", choices=["auto", "fixed_quantile", "no_global_filter"], default=DEFAULT_CONFIG["head_policy"])
    p.add_argument("--fixed_head_quantile", type=float, default=DEFAULT_CONFIG["fixed_head_quantile"])
    p.add_argument("--force_refresh", action="store_true")
    p.add_argument("--dry_run", action="store_true", help="只输出选择结果，不下载/抽视频帧；extract/all 时生效")
    p.add_argument("--no_skip", action="store_true", help="不根据已有结果跳过")
    p.add_argument("--no_quality_check", action="store_true")
    p.add_argument("--no_prefer_text", action="store_true")
    p.add_argument("--low_storage", action="store_true", help="低存储模式：默认不保留 zip/draft/video 缓存")
    p.add_argument("--keep_zip_cache", action="store_true")
    p.add_argument("--keep_draft_cache", action="store_true")
    p.add_argument("--keep_video_cache", action="store_true")
    p.add_argument("--no_filter_rigid_grid", action="store_true", help="不剔除死板多宫格候选")
    return p.parse_args()


def build_config(args: argparse.Namespace) -> Dict[str, Any]:
    cfg = dict(DEFAULT_CONFIG)
    for k in ["csv_path", "project_root", "cache_root", "out_root", "max_workers_profile", "max_workers_extract", "max_frames_per_template", "run_limit", "extract_limit", "candidate_time_strategy", "head_policy", "fixed_head_quantile"]:
        cfg[k] = getattr(args, k)
    cfg["force_refresh"] = bool(args.force_refresh)
    if args.low_storage:
        cfg["low_storage"] = True
        cfg["keep_zip_cache"] = False
        cfg["keep_draft_cache"] = False
        cfg["keep_video_cache"] = False
    if args.keep_zip_cache:
        cfg["keep_zip_cache"] = True
    if args.keep_draft_cache:
        cfg["keep_draft_cache"] = True
    if args.keep_video_cache:
        cfg["keep_video_cache"] = True
    if args.no_skip:
        cfg["skip_if_result_exists"] = False
    if args.no_quality_check:
        cfg["enable_frame_quality_check"] = False
    if args.no_prefer_text:
        cfg["prefer_text"] = False
    if args.no_filter_rigid_grid:
        cfg["filter_rigid_grid"] = False
    return cfg


def main() -> None:
    args = parse_args()
    cfg = build_config(args)
    paths = make_paths(cfg)
    tools = check_external_tools()
    atomic_write_json(paths["logs_dir"] / "environment_check.json", {"time": now_ts(), "tools": tools, "config": cfg})
    if args.mode in {"extract", "all"} and not args.dry_run:
        missing_tools = [k for k, v in tools.items() if not v.get("ok")]
        if missing_tools:
            raise RuntimeError(f"缺少外部工具：{missing_tools}。请先安装 ffmpeg/ffprobe 并加入 PATH。")

    csv_path = Path(cfg["csv_path"]).resolve()
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV 不存在：{csv_path}")
    rows_all = load_template_rows(csv_path, cfg, template_id_filter=args.template_id, max_templates=int(args.max_templates))
    if not rows_all:
        raise ValueError("没有可处理的 template 行")
    rows = limit_rows_for_run(rows_all, cfg, paths, args.mode)
    if not rows and args.mode != "calibrate":
        print("没有待处理模板：当前 run_limit 对应的待处理池为空，或 results/profile 已全部完成。")
        return

    print("========== INPUT ==========")
    print(f"CSV:        {csv_path}")
    print(f"Templates:  {len(rows)} this run / {len(rows_all)} loaded")
    print(f"Mode:       {args.mode}")
    print(f"Out root:   {paths['out_root']}")
    print(f"Cache root: {paths['cache_root']}")
    print(f"Low storage:{cfg.get('low_storage', False)} zip={cfg.get('keep_zip_cache', True)} draft={cfg.get('keep_draft_cache', True)} video={cfg.get('keep_video_cache', True)}")
    print(f"Rigid grid filter: {cfg.get('filter_rigid_grid', True)}")
    print(f"Dynamic layout thresholds: {cfg.get('use_dynamic_layout_thresholds', True)}")
    print(f"Dark mean luma bootstrap threshold: {cfg.get('min_mean_luma_threshold', '')}")
    print(f"Run limit:  {cfg.get('run_limit', 0) or 'all'}")

    if args.mode in {"profile", "all"}:
        run_profile(rows, cfg, paths)
    if args.mode == "calibrate":
        if not paths["raw_candidates_csv"].exists():
            raise FileNotFoundError(f"候选文件不存在：{paths['raw_candidates_csv']}。先跑 --mode profile")
        calib = calibrate_from_candidates(paths["raw_candidates_csv"], paths["calibration_dir"], cfg)
        print(json.dumps(calib, ensure_ascii=False, indent=2))
    if args.mode in {"extract", "all"}:
        run_extract(rows, cfg, paths, dry_run=bool(args.dry_run))

    print("\n========== OUTPUT ==========")
    print(f"Profile CSV:     {paths['profile_csv']}")
    print(f"Candidates raw:  {paths['raw_candidates_csv']}")
    print(f"Calibration:     {paths['calibration_dir'] / 'calibration.json'}")
    print(f"Scored cands:    {paths['calibration_dir'] / 'candidates_scored.csv'}")
    print(f"Results CSV:     {paths['result_csv']}")
    print(f"Frames dir:      {paths['frames_dir']}")
    print("Done.")


if __name__ == "__main__":
    main()
