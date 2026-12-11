"""Tiered episodic visual memory policy for long-horizon robot-use agents.

Replaces pure FIFO observation truncation with a three-tier visual budget:
1. Working memory: retain full multi-view images for the most recent snapshots.
2. Episodic keyframes: retain high-salience historical snapshots (initial scene
   anchor, interaction transitions, and high visual-change milestones) with
   temporal diversity suppression.
3. View-selective pruning: compress historical episodic keyframes down to their
   primary global camera view(s) and drop derived overlays, preserving visual
   memory at a fraction of the token cost.
"""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from uni_robot_agent.context.history import ContextDecision, register_context_policy
from uni_robot_agent.context.observation_history import (
    Observation,
    estimate_context,
    observations,
)

DEFAULT_PREFERRED_KEYFRAME_CAMERAS: tuple[str, ...] = (
    "agentview",
    "head",
    "front",
    "third_view",
    "cam_high",
    "overhead",
)

_TRANSITION_TOOL_KEYWORDS: tuple[str, ...] = (
    "grasp",
    "release",
    "gripper",
    "pick",
    "place",
    "open",
    "close",
    "push",
    "press",
    "toggle",
    "insert",
    "pour",
)


def _camera_dict(view: Observation) -> dict[str, Any]:
    metadata = view.metadata
    key = "cameras" if "observation" in view.payload else "camera_calibration"
    cameras = metadata.get(key, {})
    return cameras if isinstance(cameras, dict) else {}


def _select_primary_cameras(
    view: Observation,
    max_views: int,
    preferred: tuple[str, ...],
) -> set[str]:
    names = list(view.metadata.get("image_cameras") or [])
    if len(names) <= max_views:
        return set(names)
    selected: list[str] = []
    # 1. Exact/substring preference for global/third-person views.
    for pref in preferred:
        for name in names:
            if name not in selected and (name == pref or pref in name.lower()):
                selected.append(name)
                if len(selected) >= max_views:
                    return set(selected)
    # 2. Prefer non-wrist cameras over wrist cameras for historical context.
    for name in names:
        if name not in selected and "wrist" not in name.lower() and "hand" not in name.lower():
            selected.append(name)
            if len(selected) >= max_views:
                return set(selected)
    # 3. Fallback to original order.
    for name in names:
        if name not in selected:
            selected.append(name)
            if len(selected) >= max_views:
                break
    return set(selected)


def _load_thumbnail(image_path: str | None, size: int = 32) -> np.ndarray | None:
    if not image_path:
        return None
    path = Path(image_path)
    if not path.is_file():
        return None
    try:
        with Image.open(path) as img:
            thumb = img.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
            return np.asarray(thumb, dtype=np.float32) / 255.0
    except OSError:
        return None


def _primary_image_path(view: Observation, preferred: tuple[str, ...]) -> str | None:
    cameras = _camera_dict(view)
    if not cameras:
        return None
    for pref in preferred:
        for name, info in cameras.items():
            if isinstance(info, dict) and info.get("image_path") and (name == pref or pref in name.lower()):
                return str(info["image_path"])
    for name, info in cameras.items():
        if isinstance(info, dict) and info.get("image_path") and "wrist" not in name.lower():
            return str(info["image_path"])
    for info in cameras.values():
        if isinstance(info, dict) and info.get("image_path"):
            return str(info["image_path"])
    return None


def _tool_names_between(items: list[Any], start_index: int, end_index: int, wire_format: str) -> list[str]:
    names: list[str] = []
    for item in items[start_index:end_index]:
        if not isinstance(item, dict):
            continue
        if wire_format == "responses":
            if item.get("type") in {"function_call", "custom_tool_call"} and isinstance(item.get("name"), str):
                names.append(item["name"])
        elif wire_format == "gemini":
            for part in item.get("parts", []):
                if isinstance(part, dict) and "functionCall" in part:
                    name = part["functionCall"].get("name")
                    if isinstance(name, str):
                        names.append(name)
    return names


def _has_transition_signal(tool_names: list[str], view: Observation) -> bool:
    metadata = view.metadata
    if metadata.get("milestone") or metadata.get("subgoal_changed") or metadata.get("gripper_changed"):
        return True
    for name in tool_names:
        lower = name.lower()
        if any(kw in lower for kw in _TRANSITION_TOOL_KEYWORDS):
            return True
    return False


def _extract_payload_dicts(value: Any) -> list[dict[str, Any]]:
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except ValueError:
            return []
        return [parsed] if isinstance(parsed, dict) else []
    if isinstance(value, dict):
        result = value.get("result", value)
        return [result] if isinstance(result, dict) else []
    if isinstance(value, list):
        out: list[dict[str, Any]] = []
        for part in value:
            if isinstance(part, dict) and "text" in part:
                out.extend(_extract_payload_dicts(part["text"]))
        return out
    return []


def _extract_active_memory_pins(items: list[Any], wire_format: str) -> dict[str, set[str] | None]:
    """Scan tool outputs for explicit pin_observation receipts and return pinned snapshot_ids."""
    pinned: dict[str, set[str] | None] = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        payloads: list[dict[str, Any]] = []
        if wire_format == "responses" and item.get("type") in {"function_call_output", "custom_tool_call_output"}:
            payloads = _extract_payload_dicts(item.get("output"))
        elif wire_format == "gemini":
            for part in item.get("parts", []):
                if isinstance(part, dict) and "functionResponse" in part:
                    payloads.extend(_extract_payload_dicts(part["functionResponse"].get("response")))
        for payload in payloads:
            if payload.get("memory_action") == "pin" and payload.get("retain_in_context") is True:
                snap_id = payload.get("pinned_snapshot_id")
                if isinstance(snap_id, str) and snap_id:
                    entry = payload.get("entry") if isinstance(payload.get("entry"), dict) else {}
                    cams = entry.get("cameras")
                    pinned[snap_id] = set(cams) if isinstance(cams, list) and cams else None
    return pinned


@register_context_policy("episodic_memory")
class EpisodicMemoryPolicy:
    name = "episodic_memory"
    version = "1"

    def __init__(
        self,
        *,
        observation_horizon: int = 2,
        keyframe_budget: int = 3,
        keyframe_max_views: int = 1,
        keep_initial_anchor: bool = True,
        min_keyframe_gap: int = 2,
        preferred_keyframe_cameras: tuple[str, ...] | list[str] = DEFAULT_PREFERRED_KEYFRAME_CAMERAS,
        keep_recent_blocks: int = 4,
        max_estimated_input_tokens: int | None = None,
        image_token_allowance: int = 1536,
        max_derived_images_per_snapshot: int = 4,
    ):
        if (
            observation_horizon < 1
            or keyframe_budget < 0
            or keyframe_max_views < 1
            or min_keyframe_gap < 1
            or keep_recent_blocks < 0
            or image_token_allowance < 1
            or max_derived_images_per_snapshot < 1
        ):
            raise ValueError(
                "Horizon, keyframe_max_views, min_keyframe_gap and allowances must be positive; "
                "keyframe_budget and keep_recent_blocks must be nonnegative"
            )
        if max_estimated_input_tokens is not None and max_estimated_input_tokens < 1:
            raise ValueError("Maximum estimated input tokens must be positive")
        self.horizon = observation_horizon
        self.keyframe_budget = keyframe_budget
        self.keyframe_max_views = keyframe_max_views
        self.keep_initial_anchor = bool(keep_initial_anchor)
        self.min_keyframe_gap = min_keyframe_gap
        self.preferred_cameras = tuple(preferred_keyframe_cameras)
        self.recent = keep_recent_blocks
        self.maximum = max_estimated_input_tokens
        self.image_allowance = image_token_allowance
        self.max_derived = max_derived_images_per_snapshot

    @property
    def options(self) -> dict[str, Any]:
        return {
            "observation_horizon": self.horizon,
            "keyframe_budget": self.keyframe_budget,
            "keyframe_max_views": self.keyframe_max_views,
            "keep_initial_anchor": self.keep_initial_anchor,
            "min_keyframe_gap": self.min_keyframe_gap,
            "preferred_keyframe_cameras": list(self.preferred_cameras),
            "keep_recent_blocks": self.recent,
            "max_estimated_input_tokens": self.maximum,
            "image_token_allowance": self.image_allowance,
            "max_derived_images_per_snapshot": self.max_derived,
        }

    def _score_and_select_keyframes(
        self,
        items: list[Any],
        wire_format: str,
        ordered_groups: list[str],
        primary_by_key: dict[str, Observation],
        working_keys: set[str],
    ) -> tuple[set[str], dict[str, float]]:
        if self.keyframe_budget == 0 or len(ordered_groups) <= self.horizon:
            return set(), {}

        candidate_indices = [
            idx for idx, key in enumerate(ordered_groups) if key not in working_keys
        ]
        if not candidate_indices:
            return set(), {}

        thumbnails: dict[str, np.ndarray | None] = {}
        for key in ordered_groups:
            view = primary_by_key.get(key)
            thumbnails[key] = (
                _load_thumbnail(_primary_image_path(view, self.preferred_cameras))
                if view is not None
                else None
            )

        scores: dict[str, float] = {}
        total_candidates = len(candidate_indices)
        for pos, idx in enumerate(candidate_indices):
            key = ordered_groups[idx]
            view = primary_by_key.get(key)
            if view is None:
                scores[key] = 0.0
                continue
            prev_idx = ordered_groups[idx - 1] if idx > 0 else None
            prev_view = primary_by_key.get(prev_idx) if prev_idx is not None else None
            start_item = (prev_view.item_index + 1) if prev_view is not None else 0
            intervening_tools = _tool_names_between(items, start_item, view.item_index, wire_format)

            event_score = 2.0 if _has_transition_signal(intervening_tools, view) else 0.0
            visual_score = 0.0
            cur_thumb = thumbnails.get(key)
            prev_thumb = thumbnails.get(prev_idx) if prev_idx is not None else None
            if cur_thumb is not None and prev_thumb is not None:
                visual_score = float(np.mean(np.abs(cur_thumb - prev_thumb))) * 3.0
            # Mild midpoint preference breaks ties toward evenly spanning long horizons.
            rel = pos / max(1, total_candidates - 1)
            coverage_score = 0.25 * (1.0 - abs(2.0 * rel - 1.0))
            anchor_bonus = 1.0 if idx == 0 else 0.0
            scores[key] = round(anchor_bonus + event_score + visual_score + coverage_score, 4)

        selected_indices: list[int] = []
        working_boundary = min(
            (idx for idx, key in enumerate(ordered_groups) if key in working_keys),
            default=len(ordered_groups),
        )

        # Tier 2a: Initial scene anchor (preserves initial layout / early memory cues).
        if self.keep_initial_anchor and candidate_indices and self.keyframe_budget >= 1:
            selected_indices.append(candidate_indices[0])

        # Tier 2b: Highest-salience milestones with temporal diversity suppression.
        remaining = [idx for idx in candidate_indices if idx not in selected_indices]
        ranked = sorted(remaining, key=lambda i: (-scores[ordered_groups[i]], i))
        for idx in ranked:
            if len(selected_indices) >= self.keyframe_budget:
                break
            far_from_selected = all(abs(idx - s) >= self.min_keyframe_gap for s in selected_indices)
            far_from_working = abs(working_boundary - idx) >= self.min_keyframe_gap
            if far_from_selected and far_from_working:
                selected_indices.append(idx)

        # Relax temporal gap only if budget remains and strong transition/visual candidates exist.
        if len(selected_indices) < self.keyframe_budget:
            for idx in ranked:
                if len(selected_indices) >= self.keyframe_budget:
                    break
                if idx not in selected_indices and scores[ordered_groups[idx]] > 0.25:
                    selected_indices.append(idx)

        selected_keys = {ordered_groups[idx] for idx in sorted(selected_indices)}
        return selected_keys, scores

    def select(self, request):
        if request.body.get("previous_response_id"):
            raise ValueError("episodic_memory requires explicit history, not previous_response_id")
        before = estimate_context(request.body, tokens_per_image=self.image_allowance)
        item_ids = tuple(f"item_{index:04d}" for index in range(len(request.items)))
        items = deepcopy(list(request.items))
        views = observations(items, request.wire_format)

        # Chronological unique snapshot keys and their representative non-derived view.
        ordered_groups: list[str] = list(dict.fromkeys(view.key for view in views))
        recent_groups: list[str] = list(dict.fromkeys(view.key for view in reversed(views)))
        working_keys = set(recent_groups[: self.horizon])
        active_pins = _extract_active_memory_pins(items, request.wire_format)
        pinned_keys = {view.key for view in views if view.pinned} | set(active_pins)
        recent_meta_keys = set(recent_groups[: self.recent])

        primary_by_key: dict[str, Observation] = {}
        for view in views:
            if not view.derived:
                primary_by_key[view.key] = view
        for view in views:
            primary_by_key.setdefault(view.key, view)

        keyframe_keys, keyframe_scores = self._score_and_select_keyframes(
            items,
            request.wire_format,
            ordered_groups,
            primary_by_key,
            working_keys | pinned_keys,
        )

        evicted: list[str] = []
        pruned_views: dict[str, list[str]] = {}
        changed = False

        for view in views:
            key = view.key
            if key in working_keys:
                continue
            if key in pinned_keys:
                requested_cams = active_pins.get(key)
                if requested_cams and not view.derived:
                    pruned = view.prune_cameras(requested_cams, compact_metadata=True)
                    if pruned:
                        pruned_views[view.call_id] = pruned
                        changed = True
                continue
            if key in keyframe_keys:
                if view.derived:
                    view.evict(compact_metadata=True)
                    evicted.append(view.call_id)
                    changed = True
                else:
                    keep = _select_primary_cameras(view, self.keyframe_max_views, self.preferred_cameras)
                    pruned = view.prune_cameras(keep, compact_metadata=True)
                    if pruned:
                        pruned_views[view.call_id] = pruned
                        changed = True
            else:
                view.evict(compact_metadata=key not in recent_meta_keys)
                evicted.append(view.call_id)
                changed = True

        # Bound derived overlays on retained working-memory snapshots.
        for key in recent_groups:
            if key not in working_keys and key not in pinned_keys:
                continue
            derived = [view for view in views if view.key == key and view.derived]
            for view in derived[: -self.max_derived]:
                if view.pinned or view.call_id in evicted:
                    continue
                view.evict(compact_metadata=True)
                evicted.append(view.call_id)
                changed = True

        effective = request.with_items(items) if changed else request
        after = estimate_context(effective.body, tokens_per_image=self.image_allowance)
        total = after["text"] + after["images"]
        if not request.preserve_history and self.maximum is not None and total > self.maximum:
            raise ValueError(
                "Protected history exceeds episodic_memory budget; use native compaction "
                f"or increase the budget (estimated={total}, maximum={self.maximum})"
            )

        return ContextDecision(
            request=effective,
            policy=self.name,
            version=self.version,
            truncated=changed,
            estimated_tokens_before=before["text"] + before["images"],
            estimated_tokens_after=total,
            kept_item_ids=item_ids,
            reason="episodic_memory" if changed else "under_window",
            options={
                **self.options,
                "before": before,
                "after": after,
                "working_memory_keys": [k for k in ordered_groups if k in working_keys],
                "episodic_keyframe_keys": [k for k in ordered_groups if k in keyframe_keys],
                "active_pinned_keys": [k for k in ordered_groups if k in active_pins],
                "keyframe_scores": keyframe_scores,
                "pruned_camera_views": pruned_views,
                "evicted_observation_call_ids": evicted,
            },
        )
