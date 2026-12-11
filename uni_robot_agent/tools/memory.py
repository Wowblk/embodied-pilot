"""Active episodic visual memory tools for long-horizon robot-use agents.

Allows an agent to explicitly pin salient historical snapshots, list pinned
memory entries, and recall archived camera views on demand without advancing
simulator physics or exposing privileged environment state.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from uni_robot_agent.context.prompt import PromptContribution
from uni_robot_agent.execution.scheduler import ToolExecutionPolicy
from uni_robot_agent.tools.scene.perception import snapshot_images, snapshot_metadata
from uni_robot_agent.tools.toolkit import (
    ToolDef,
    ToolOutput,
    ToolProvider,
    ToolSpec,
    bind_tools,
    schema,
)

NAMES = ("pin_observation", "recall_observation", "list_memory_snapshots")


@dataclass(frozen=True)
class PinnedSnapshot:
    snapshot_id: str
    reason: str
    note: str = ""
    cameras: tuple[str, ...] = ()
    state_version: int | None = None


def tool_policies() -> dict[str, ToolExecutionPolicy]:
    return {
        "pin_observation": ToolExecutionPolicy(resource_key="memory", concurrency="parallel"),
        "recall_observation": ToolExecutionPolicy(resource_key="episode", concurrency="parallel"),
        "list_memory_snapshots": ToolExecutionPolicy(resource_key="memory", concurrency="parallel"),
    }


def tool_specs(cameras: list[str]) -> list[ToolSpec]:
    camera = {"type": "string", "enum": list(cameras)}
    views = {
        "type": "array",
        "items": camera,
        "minItems": 1,
        "maxItems": max(1, len(cameras)),
        "uniqueItems": True,
    }
    return [
        ToolSpec(
            "pin_observation",
            "Pin a historical snapshot_id in episodic visual memory so context pruning preserves it "
            "(for example, an initial cue, pre-occlusion layout, or completed sub-goal milestone). "
            "Does not advance physics or attach images.",
            schema(
                {
                    "snapshot_id": {"type": "string", "minLength": 1},
                    "reason": {"type": "string", "minLength": 1},
                    "note": {"type": "string", "default": ""},
                    "cameras": views,
                },
                required=("snapshot_id", "reason"),
            ),
            readonly=True,
        ),
        ToolSpec(
            "recall_observation",
            "Reload archived RGB image(s) for a previously captured snapshot_id back into the active context "
            "without advancing physics. Prefer requesting a single global camera view to minimize token cost.",
            schema(
                {
                    "snapshot_id": {"type": "string", "minLength": 1},
                    "cameras": views,
                    "retain": {"type": "boolean", "default": False},
                },
                required=("snapshot_id",),
            ),
            readonly=True,
        ),
        ToolSpec(
            "list_memory_snapshots",
            "List snapshot_ids currently pinned in episodic memory along with their reasons and notes.",
            schema({}),
            readonly=True,
        ),
    ]


class EpisodicMemoryTools(ToolProvider):
    """Session-scoped active visual memory tools backed by episode snapshots."""

    provider_id = "memory"

    def __init__(self, episode: Any, *, names: tuple[str, ...] = NAMES) -> None:
        self.episode = episode
        if not names or len(set(names)) != len(names) or not set(names) <= set(NAMES):
            raise ValueError("Select distinct supported memory tools")
        self.names = tuple(names)
        self._pinned: dict[str, PinnedSnapshot] = {}

    def _cameras(self) -> list[str]:
        return [camera.name for camera in self.episode.description.environment.cameras]

    def _specs(self) -> list[ToolSpec]:
        return [spec for spec in tool_specs(self._cameras()) if spec.name in self.names]

    @property
    def prompt_contributions(self) -> tuple[PromptContribution, ...]:
        return (
            PromptContribution(
                system=(
                    "Active visual memory tools: "
                    + ", ".join(self.names)
                    + ". Use pin_observation when an observation captures a transient visual cue or "
                    "sub-goal milestone needed later; use recall_observation with a single global view "
                    "to inspect an archived snapshot whose images were pruned from context."
                ),
                source="tools/memory",
            ),
        )

    def get_tools(self) -> list[ToolDef]:
        return bind_tools(
            self._specs(),
            provider_id=self.provider_id,
            handlers={name: getattr(self, name) for name in NAMES},
            invoke=self.episode.invoke,
        )

    def pin_observation(
        self,
        snapshot_id: str,
        reason: str,
        note: str = "",
        cameras: list[str] | None = None,
    ) -> ToolOutput:
        manifest = self.episode.env.snapshot(snapshot_id)
        available = list(manifest.get("cameras", ()))
        if cameras is not None:
            unknown = [c for c in cameras if c not in available]
            if unknown:
                return ToolOutput(
                    success=False,
                    error=f"Unknown camera(s) for snapshot {snapshot_id}: {', '.join(unknown)}",
                )
            selected = tuple(cameras)
        else:
            selected = ()
        entry = PinnedSnapshot(
            snapshot_id=snapshot_id,
            reason=reason.strip(),
            note=note.strip(),
            cameras=selected,
            state_version=manifest.get("state_version"),
        )
        self._pinned[snapshot_id] = entry
        return ToolOutput(
            extra={
                "memory_action": "pin",
                "pinned_snapshot_id": snapshot_id,
                "retain_in_context": True,
                "entry": asdict(entry),
                "pinned_count": len(self._pinned),
            }
        )

    def recall_observation(
        self,
        snapshot_id: str,
        cameras: list[str] | None = None,
        retain: bool = False,
    ) -> ToolOutput:
        manifest = self.episode.env.snapshot(snapshot_id)
        images = snapshot_images(
            self.episode.env,
            manifest,
            cameras,
            mirror=self.episode.artifact_mirror,
        )
        image_names = [image.name for image in images]
        meta = snapshot_metadata(manifest, image_names, mirror=self.episode.artifact_mirror)
        return ToolOutput(
            extra={
                "memory_action": "recall",
                "recalled_from_memory": True,
                "snapshot_id": manifest["snapshot_id"],
                "state_version": manifest.get("state_version"),
                "retain_in_context": bool(retain),
                "image_cameras": image_names,
                **meta,
            },
            images=images,
        )

    def list_memory_snapshots(self) -> ToolOutput:
        entries = [asdict(entry) for entry in self._pinned.values()]
        return ToolOutput(
            extra={
                "memory_action": "list",
                "pinned_snapshots": entries,
                "pinned_count": len(entries),
            }
        )
