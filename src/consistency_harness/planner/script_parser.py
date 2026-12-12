"""Bilingual (Chinese + English) script parser for plain-text, Markdown, and JSON scripts.

Decomposes user scripts into atomic 3-6 second `ScriptBeat` records (`METH-02`)
with extracted visual/camera cues, voiceover, post-gen subtitles, and risk hints.
"""

from __future__ import annotations

import json
import math
import re
from functools import lru_cache
from typing import Any, Sequence

from pydantic import BaseModel, ConfigDict, Field

from consistency_harness.models import ViewRole


class ScriptBeat(BaseModel):
    """Normalized atomic script beat ready for consistency-aware shot planning."""

    model_config = ConfigDict(extra="forbid")

    index: int = Field(ge=1)
    title: str = Field(min_length=1, max_length=120)
    description: str = Field(min_length=1)
    voiceover_text: str | None = None
    subtitle_text: str | None = None
    duration_sec: float = Field(default=4.0, ge=1.0, le=30.0)
    shot_type: str = "packshot"
    camera_hint: str | None = None
    required_views_hint: list[ViewRole] = Field(default_factory=list)
    has_hand_interaction: bool = False
    has_rotation: bool = False
    has_micro_text_focus: bool = False
    is_unboxing_or_pour: bool = False
    is_ugc_or_tryon: bool = False
    was_sliced_from_long_beat: bool = False


_DURATION_RANGE_RE = re.compile(
    r"(?:(\d{1,2}):)?(\d{1,2}(?:\.\d+)?)\s*(?:s|sec|秒)?\s*[-~–—至到]\s*(?:(\d{1,2}):)?(\d{1,2}(?:\.\d+)?)\s*(?:s|sec|秒)?"
)
_DURATION_SINGLE_RE = re.compile(
    r"(?:时长|duration|dur)?\s*[:：]?\s*(\d+(?:\.\d+)?)\s*(?:s|sec|secs|seconds|秒)\b",
    re.IGNORECASE,
)

_SECTION_HEADER_RE = re.compile(
    r"^(?:#{1,4}\s+|(?:shot|scene|beat)\s*\d+\s*[:：.\-]?|(?:镜头|分镜|场景|画面)\s*\d+\s*[:：.\-]?|第\s*[0-9一二三四五六七八九十]+\s*[镜幕段]\s*[:：.\-]?|\d+\s*[.、)]\s+)",
    re.IGNORECASE,
)

_VO_LINE_RE = re.compile(r"^(?:vo|voiceover|narration|口播|旁白|配音)\s*[:：]\s*(.+)$", re.IGNORECASE)
_SUB_LINE_RE = re.compile(r"^(?:subtitle|subtitles|caption|cta|字幕|花字|文案)\s*[:：]\s*(.+)$", re.IGNORECASE)
_VISUAL_LINE_RE = re.compile(r"^(?:visual|video|action|shot|画面|镜头描述|动作|景别)\s*[:：]\s*(.+)$", re.IGNORECASE)
_CAM_LINE_RE = re.compile(r"^(?:camera|motion|运镜|镜头运动)\s*[:：]\s*(.+)$", re.IGNORECASE)
_DUR_LINE_RE = re.compile(r"^(?:duration|time|时长|时间)\s*[:：]\s*(.+)$", re.IGNORECASE)


def _extract_duration(text: str, default_sec: float = 4.0) -> float:
    m_range = _DURATION_RANGE_RE.search(text)
    if m_range:
        m1, s1, m2, s2 = m_range.groups()
        t1 = (int(m1) * 60 if m1 else 0) + float(s1)
        t2 = (int(m2) * 60 if m2 else 0) + float(s2)
        if t2 > t1:
            return round(t2 - t1, 2)
    m_single = _DURATION_SINGLE_RE.search(text)
    if m_single:
        val = float(m_single.group(1))
        if val > 0:
            return round(val, 2)
    return default_sec


@lru_cache(maxsize=256)
def _compile_ascii_boundary_pattern(keyword: str) -> re.Pattern[str]:
    """Compile ASCII word-boundary regex that avoids English substring hazards
    (e.g. 'back' in 'background', 'top' in 'tabletop', 'pan' in 'pantone') while
    still matching English tokens adjacent to CJK characters (e.g. 'UGC真实质感').
    """
    return re.compile(r"(?<![a-z0-9])" + re.escape(keyword) + r"(?![a-z0-9])")


def _matches_keyword(lower_text: str, keyword: str) -> bool:
    """Match pure-ASCII keywords on word boundaries; keep CJK substring matching intact."""
    if keyword.isascii():
        return _compile_ascii_boundary_pattern(keyword).search(lower_text) is not None
    return keyword in lower_text


def _has_any_keyword(lower_text: str, keywords: Sequence[str]) -> bool:
    return any(_matches_keyword(lower_text, kw) for kw in keywords)


def _detect_cues(text: str) -> dict[str, Any]:
    lower = text.lower()

    has_rotation = _has_any_keyword(
        lower,
        (
            "360",
            "180",
            "rotate",
            "rotating",
            "rotated",
            "rotation",
            "spin",
            "spinning",
            "turn around",
            "flip around",
            "旋转",
            "翻转",
            "转一圈",
            "360度",
            "180度",
        ),
    )
    is_ugc_or_tryon = _has_any_keyword(
        lower,
        (
            "ugc",
            "handheld",
            "try-on",
            "try on",
            "wear",
            "wearing",
            "two hands",
            "both hands",
            "apply on face",
            "apply on skin",
            "active demo",
            "手持",
            "试穿",
            "试用",
            "涂抹",
            "喷洒",
            "双手",
            "上脸",
            "开盖使用",
            "博主实测",
        ),
    )
    has_hand_interaction = is_ugc_or_tryon or _has_any_keyword(
        lower,
        (
            "hand",
            "hands",
            "hold",
            "holds",
            "holding",
            "pick up",
            "picks up",
            "picking up",
            "lift",
            "lifts",
            "lifting",
            "finger",
            "fingers",
            "拿起",
            "单手",
            "举起",
            "轻拿",
            "手握",
            "拿在手里",
        ),
    )
    is_unboxing_or_pour = _has_any_keyword(
        lower,
        (
            "unbox",
            "unboxing",
            "open box",
            "pour",
            "pours",
            "pouring",
            "dropper",
            "droppers",
            "splash",
            "splashing",
            "water drop",
            "water drops",
            "开箱",
            "拆盒",
            "倒出",
            "滴管",
            "水花",
            "滴落",
        ),
    )
    has_micro_text_focus = _has_any_keyword(
        lower,
        (
            "logo",
            "logos",
            "brand",
            "brands",
            "label",
            "labels",
            "wordmark",
            "wordmarks",
            "typography",
            "ingredient",
            "ingredients",
            "close-up",
            "close-ups",
            "closeup",
            "closeups",
            "close up",
            "macro",
            "商标",
            "品牌",
            "标志",
            "微距",
            "特写",
            "文字",
            "成分表",
            "标签",
            "瓶身字",
        ),
    )

    views: list[ViewRole] = []
    if _has_any_keyword(
        lower,
        ("back", "rear", "ingredient", "ingredients", "barcode", "barcodes", "背面", "后面", "反面", "成分表"),
    ):
        views.append(ViewRole.BACK)
    if _has_any_keyword(
        lower,
        ("logo", "logos", "brand", "wordmark", "wordmarks", "商标", "标志", "品牌特写", "logo特写"),
    ):
        views.append(ViewRole.LOGO_CLOSEUP)
    if _has_any_keyword(lower, ("side", "sides", "profile", "silhouette", "侧面", "侧视图", "轮廓")):
        views.append(ViewRole.SIDE_LEFT)
    if _has_any_keyword(lower, ("top", "cap", "caps", "lid", "lids", "overhead", "顶部", "俯拍", "瓶盖")):
        views.append(ViewRole.TOP)
    if _has_any_keyword(lower, ("packaging", "box", "boxes", "unbox", "unboxing", "包装", "外盒", "开箱", "礼盒")):
        views.append(ViewRole.PACKAGING)
    if _has_any_keyword(lower, ("detail", "details", "macro", "texture", "textures", "细节", "质感", "微距")):
        views.append(ViewRole.DETAIL)
    if _has_any_keyword(lower, ("front", "hero", "packshot", "packshots", "正面", "主图", "正视图", "定格")):
        if ViewRole.FRONT not in views:
            views.insert(0, ViewRole.FRONT)

    if not views or (has_rotation and ViewRole.FRONT not in views):
        views.insert(0, ViewRole.FRONT)
    if has_rotation and ViewRole.BACK not in views:
        views.append(ViewRole.BACK)

    # Deduplicate preserving order
    unique_views = list(dict.fromkeys(views))

    # Infer canonical shot_type label for MethodologyStore.recommend_strategy()
    if has_rotation:
        shot_type = "rotation_demo"
    elif is_ugc_or_tryon:
        shot_type = "ugc_handheld_demo"
    elif is_unboxing_or_pour:
        shot_type = "unboxing_or_pour"
    elif _has_any_keyword(lower, ("orbit", "orbiting", "pan", "panning", "环绕", "缓摇", "推拉")):
        shot_type = "controlled_orbit"
    elif has_hand_interaction:
        shot_type = "hand_hold_reveal"
    elif has_micro_text_focus:
        shot_type = "logo_closeup_packshot"
    else:
        shot_type = "hero_packshot"

    camera_hint: str | None = None
    for hint_kw, hint_label in (
        ("static", "static"),
        ("定格", "static"),
        ("micro push", "micro_push"),
        ("微推", "micro_push"),
        ("push in", "micro_push"),
        ("slow pan", "slow_pan"),
        ("缓摇", "slow_pan"),
        ("pan", "slow_pan"),
        ("panning", "slow_pan"),
        ("tilt", "slow_tilt"),
        ("tilting", "slow_tilt"),
        ("orbit", "controlled_orbit"),
        ("orbiting", "controlled_orbit"),
        ("环绕", "controlled_orbit"),
        ("handheld", "handheld_mild"),
        ("手持", "handheld_mild"),
    ):
        if _matches_keyword(lower, hint_kw):
            camera_hint = hint_label
            break

    return {
        "has_rotation": has_rotation,
        "is_ugc_or_tryon": is_ugc_or_tryon,
        "has_hand_interaction": has_hand_interaction,
        "is_unboxing_or_pour": is_unboxing_or_pour,
        "has_micro_text_focus": has_micro_text_focus,
        "required_views_hint": unique_views,
        "shot_type": shot_type,
        "camera_hint": camera_hint,
    }


def _slice_to_atomic_window(
    beats: list[ScriptBeat],
    *,
    min_sec: float = 3.0,
    max_sec: float = 6.0,
) -> list[ScriptBeat]:
    """Enforce METH-02 atomic 3-6s shot duration window by splitting long beats."""
    result: list[ScriptBeat] = []
    for beat in beats:
        dur = float(beat.duration_sec)
        if dur <= max_sec:
            clamped = round(max(min_sec, dur), 2)
            result.append(
                beat.model_copy(
                    update={"index": len(result) + 1, "duration_sec": clamped}
                )
            )
            continue

        parts = max(2, math.ceil(dur / max_sec))
        part_dur = round(max(min_sec, min(max_sec, dur / parts)), 2)
        for part_idx in range(parts):
            suffix = f" (Part {part_idx + 1}/{parts})"
            new_title = (beat.title[: (120 - len(suffix))] + suffix).strip()
            part_desc = f"{beat.description} [Atomic segment {part_idx + 1}/{parts}]"
            # Assign VO/subtitle to the first segment (or split cleanly on punctuation)
            part_vo = beat.voiceover_text if part_idx == 0 else None
            part_sub = beat.subtitle_text if part_idx == 0 else None
            result.append(
                beat.model_copy(
                    update={
                        "index": len(result) + 1,
                        "title": new_title,
                        "description": part_desc,
                        "voiceover_text": part_vo,
                        "subtitle_text": part_sub,
                        "duration_sec": part_dur,
                        "was_sliced_from_long_beat": True,
                    }
                )
            )
    return result


def _parse_json_script(data: Any, default_beat_duration: float) -> list[ScriptBeat]:
    if isinstance(data, dict):
        items = data.get("shots") or data.get("scenes") or data.get("beats") or [data]
    elif isinstance(data, list):
        items = data
    else:
        raise ValueError("JSON script must be a list or an object containing 'shots'/'scenes'/'beats'.")

    beats: list[ScriptBeat] = []
    for idx, item in enumerate(items, start=1):
        if isinstance(item, str):
            raw_text = item.strip()
            if not raw_text:
                continue
            cues = _detect_cues(raw_text)
            beats.append(
                ScriptBeat(
                    index=idx,
                    title=f"Shot {idx}",
                    description=raw_text,
                    duration_sec=_extract_duration(raw_text, default_beat_duration),
                    **cues,
                )
            )
            continue
        if not isinstance(item, dict):
            continue

        title = str(item.get("title") or item.get("scene_title") or f"Shot {idx}").strip()[:120]
        desc = str(
            item.get("visual")
            or item.get("description")
            or item.get("script_segment")
            or item.get("action")
            or title
        ).strip()
        vo = item.get("voiceover") or item.get("voiceover_text") or item.get("vo")
        sub = item.get("subtitle") or item.get("post_subtitle_text") or item.get("caption")
        raw_dur = item.get("duration_sec") or item.get("duration")
        dur = float(raw_dur) if raw_dur is not None else _extract_duration(f"{title} {desc}", default_beat_duration)

        combined_for_cues = " ".join(
            part for part in (title, desc, str(item.get("camera") or ""), str(item.get("notes") or "")) if part
        )
        cues = _detect_cues(combined_for_cues)
        if item.get("required_views"):
            cues["required_views_hint"] = [ViewRole(v) for v in item["required_views"]]

        beats.append(
            ScriptBeat(
                index=idx,
                title=title or f"Shot {idx}",
                description=desc or title or f"Product scene {idx}",
                voiceover_text=str(vo).strip() if vo else None,
                subtitle_text=str(sub).strip() if sub else None,
                duration_sec=dur,
                **cues,
            )
        )
    return beats


def _parse_text_or_markdown_script(script_text: str, default_beat_duration: float) -> list[ScriptBeat]:
    cleaned = script_text.strip()
    if not cleaned:
        raise ValueError("Script input is empty.")

    lines = [ln.rstrip() for ln in cleaned.splitlines()]

    # Group lines into raw blocks separated by headers or blank lines
    blocks: list[list[str]] = []
    current: list[str] = []

    has_explicit_headers = any(_SECTION_HEADER_RE.match(ln.strip()) for ln in lines if ln.strip())

    for raw_ln in lines:
        ln = raw_ln.strip()
        if not ln:
            if not has_explicit_headers and current:
                blocks.append(current)
                current = []
            continue
        # Skip single top-level H1 document title if followed by H2/H3 or shot headers
        if ln.startswith("# ") and not ln.startswith("## ") and has_explicit_headers and not current and not blocks:
            continue
        if has_explicit_headers and _SECTION_HEADER_RE.match(ln):
            if current:
                blocks.append(current)
            current = [ln]
        else:
            current.append(ln)
    if current:
        blocks.append(current)

    # If a single plain-text paragraph has multiple sentences and no headers, split on sentence boundaries
    if len(blocks) == 1 and len(blocks[0]) == 1 and not has_explicit_headers:
        single = blocks[0][0]
        parts = [p.strip() for p in re.split(r"(?<=[。！？.!?])\s*", single) if p.strip()]
        if len(parts) > 1:
            blocks = [[p] for p in parts]

    beats: list[ScriptBeat] = []
    for idx, blk in enumerate(blocks, start=1):
        first_line = blk[0]
        body_lines = blk[1:] if len(blk) > 1 else []

        title = re.sub(r"^#{1,4}\s+", "", first_line).strip()
        if len(blk) == 1:
            # Single-line beat: extract brief title and keep full description
            title_short = re.split(r"[：:—\-|]", title, maxsplit=1)[0].strip()
            if not title_short or len(title_short) > 60:
                title_short = f"Shot {idx}"
            desc_parts = [title]
        else:
            title_short = title[:120]
            desc_parts = []

        vo_parts: list[str] = []
        sub_parts: list[str] = []
        cam_parts: list[str] = []
        dur_text_parts: list[str] = [first_line]

        for ln in body_lines:
            ln_clean = re.sub(r"^[-*•]\s+", "", ln).strip()
            if not ln_clean:
                continue
            if m := _VO_LINE_RE.match(ln_clean):
                vo_parts.append(m.group(1).strip())
            elif m := _SUB_LINE_RE.match(ln_clean):
                sub_parts.append(m.group(1).strip())
            elif m := _CAM_LINE_RE.match(ln_clean):
                cam_parts.append(m.group(1).strip())
                desc_parts.append(f"Camera: {m.group(1).strip()}")
            elif m := _DUR_LINE_RE.match(ln_clean):
                dur_text_parts.append(m.group(1).strip())
            elif m := _VISUAL_LINE_RE.match(ln_clean):
                desc_parts.append(m.group(1).strip())
            else:
                desc_parts.append(ln_clean)
                dur_text_parts.append(ln_clean)

        description = " ".join(desc_parts).strip() or title
        dur = _extract_duration(" ".join(dur_text_parts), default_beat_duration)
        cue_text = " ".join([title, description, *cam_parts])
        cues = _detect_cues(cue_text)
        if cam_parts and not cues["camera_hint"]:
            cues["camera_hint"] = cam_parts[0]

        beats.append(
            ScriptBeat(
                index=idx,
                title=title_short[:120],
                description=description,
                voiceover_text=" ".join(vo_parts).strip() or None,
                subtitle_text=" ".join(sub_parts).strip() or None,
                duration_sec=dur,
                **cues,
            )
        )
    return beats


def parse_script(
    script_input: str | dict[str, Any] | list[Any],
    *,
    default_beat_duration: float = 4.0,
    enforce_atomic_window: bool = True,
) -> list[ScriptBeat]:
    """Parse plain-text, Markdown, or JSON scripts into atomic 3-6s `ScriptBeat`s."""
    raw_beats: list[ScriptBeat]
    if isinstance(script_input, (dict, list)):
        raw_beats = _parse_json_script(script_input, default_beat_duration)
    else:
        text = str(script_input).strip()
        if not text:
            raise ValueError("Script input is empty.")
        if (text.startswith("{") and text.endswith("}")) or (
            text.startswith("[") and text.endswith("]")
        ):
            try:
                parsed_json = json.loads(text)
                raw_beats = _parse_json_script(parsed_json, default_beat_duration)
            except json.JSONDecodeError:
                raw_beats = _parse_text_or_markdown_script(text, default_beat_duration)
        else:
            raw_beats = _parse_text_or_markdown_script(text, default_beat_duration)

    if not raw_beats:
        raise ValueError("No valid scenes or shots could be parsed from the script.")

    if enforce_atomic_window:
        return _slice_to_atomic_window(raw_beats, min_sec=3.0, max_sec=6.0)
    return raw_beats


__all__ = [
    "ScriptBeat",
    "parse_script",
]
