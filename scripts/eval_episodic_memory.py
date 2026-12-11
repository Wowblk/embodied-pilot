"""Evaluate EpisodicMemoryPolicy vs ObservationWindowPolicy on LIBERO-Long and RMBench-style trajectories."""

from __future__ import annotations

import json
import os
from pathlib import Path

from robouse.tasks import bundled_tasks_root

from uni_robot_agent.artifacts.store import ArtifactStore
from uni_robot_agent.context.history import (
    ContextRequest,
    create_context_policy,
    list_context_policies,
)
from uni_robot_agent.context.policies.episodic_memory import EpisodicMemoryPolicy
from uni_robot_agent.context.policies.observation_window import ObservationWindowPolicy
from uni_robot_agent.integrations.robouse.environment.adapter import RoboUseAdapter
from uni_robot_agent.integrations.robouse.environment.server import create_episode
from uni_robot_agent.integrations.robouse.tasks import load
from uni_robot_agent.services.environment.contracts import (
    ArmCommand,
    CaptureRequest,
    EpisodeInfo,
    Pose,
    PoseCommand,
    RequestIdentity,
)
from uni_robot_agent.services.environment.service import EnvironmentService
from uni_robot_agent.tools.memory import EpisodicMemoryTools


def run_unit_checks() -> None:
    assert "episodic_memory" in list_context_policies()
    policy = create_context_policy("episodic_memory", observation_horizon=2, keyframe_budget=3, keyframe_max_views=1)
    assert isinstance(policy, EpisodicMemoryPolicy)

    # Build a 10-step Gemini wire-format trajectory with a grasp event at step 4.
    contents = [{"role": "user", "parts": [{"text": "multi-step task"}]}]
    for step in range(10):
        if step == 4:
            contents.append({"role": "model", "parts": [{"functionCall": {"id": "c_grasp", "name": "close_gripper", "args": {}}}]})
            contents.append({"role": "user", "parts": [{"functionResponse": {"id": "c_grasp", "name": "close_gripper", "response": {"result": {"ok": True}}}}]})
        cid = f"cap_{step:02d}"
        cams = {
            "agentview": {"image_path": f"/nonexistent/{step}_agent.png", "intrinsic_K": [[1, 0, 0]]},
            "robot0_eye_in_hand": {"image_path": f"/nonexistent/{step}_wrist.png", "intrinsic_K": [[1, 0, 0]]},
        }
        payload = {"snapshot_id": f"s_{step:02d}", "observation": {"cameras": cams, "image_cameras": ["agentview", "robot0_eye_in_hand"]}}
        contents.append({"role": "model", "parts": [{"functionCall": {"id": cid, "name": "capture_scene", "args": {}}}]})
        contents.append({
            "role": "user",
            "parts": [
                {
                    "functionResponse": {
                        "id": cid,
                        "name": "capture_scene",
                        "response": {"result": payload},
                        "parts": [
                            {"inlineData": {"mimeType": "image/png", "data": "AAA"}},
                            {"inlineData": {"mimeType": "image/png", "data": "BBB"}},
                        ],
                    }
                }
            ],
        })

    dec = policy.select(ContextRequest(body={"contents": contents}, wire_format="gemini"))
    assert dec.options["working_memory_keys"] == ["s_08", "s_09"], dec.options["working_memory_keys"]
    assert "s_00" in dec.options["episodic_keyframe_keys"], "initial anchor must be kept"
    assert "s_04" in dec.options["episodic_keyframe_keys"], "grasp transition milestone must be kept"
    # Working memory: 2 snaps x 2 views = 4 images; Episodic keyframes: 3 snaps x 1 view = 3 images => 7 total
    assert dec.options["after"]["image_count"] == 7, dec.options["after"]
    # Verify pruned view kept agentview and archived wrist camera path
    step0_resp = dec.request.body["contents"][2]["parts"][0]["functionResponse"]["response"]["result"]["observation"]
    assert step0_resp["image_cameras"] == ["agentview"], step0_resp
    assert step0_resp["cameras"]["robot0_eye_in_hand"] == {"image_path": "/nonexistent/0_wrist.png"}
    print("[PASS] Unit checks (registry, Gemini wire format, anchor + transition recall, view-selective pruning)")


def run_active_memory_e2e_check(out_dir: Path) -> None:
    """End-to-end verification of pin_observation / recall_observation / list_memory_snapshots on real LIBERO-Long."""
    import shutil
    from types import SimpleNamespace

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    task_dir = Path(bundled_tasks_root()) / "libero" / "libero-10-0"
    task, instruction, _ = load(task_dir)
    episode = create_episode(task.spec, out_dir / "native", seed=0)
    try:
        adapter = RoboUseAdapter(
            episode,
            episode_id="libero10-memory-e2e",
            cameras=["agentview", "robot0_eye_in_hand"],
            depth_enabled=False,
        )
        store = ArtifactStore(out_dir / "artifacts")
        env_svc = EnvironmentService(
            adapter,
            EpisodeInfo(
                episode_id="libero10-memory-e2e",
                integration="robouse",
                task=task.id,
                environment=adapter.description,
            ),
            store,
        )

        class _LocalEnvClient:
            def snapshot(self, snapshot_id: str) -> dict:
                return env_svc.snapshot(snapshot_id)

            def artifact_bytes(self, artifact_id: str) -> bytes:
                return store.read_bytes(artifact_id)

        class _LocalMirror:
            def __init__(self, artifact_store: ArtifactStore) -> None:
                self.store = artifact_store

            def mirror_ref(self, ref: dict) -> dict:
                return ref

            def local_path(self, ref: dict) -> Path:
                return self.store.local_path(ref["artifact_id"])

        fake_episode = SimpleNamespace(
            description=env_svc.info(),
            env=_LocalEnvClient(),
            artifact_mirror=_LocalMirror(store),
            invoke=lambda handler, **kwargs: handler(**kwargs),
        )
        mem_tools = EpisodicMemoryTools(fake_episode)
        assert {t.name for t in mem_tools.get_tools()} == {
            "pin_observation",
            "recall_observation",
            "list_memory_snapshots",
        }

        # Capture 6 real snapshots while moving the arm slightly.
        snap_ids: list[str] = []
        items: list[dict] = [
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": instruction}]}
        ]
        for step in range(6):
            if step > 0:
                st = adapter.read_state()
                arm_name = next(iter(st.arms.keys()))
                cur = st.arms[arm_name].control_pose
                new_pose = Pose(
                    position=[cur.position[0] + (0.015 if step % 2 else -0.015), cur.position[1], cur.position[2]],
                    quaternion=list(cur.quaternion),
                )
                adapter.step_pose(PoseCommand(arms={arm_name: ArmCommand(pose=new_pose, gripper=1.0)}, solver="native"))
            manifest = env_svc.capture(
                RequestIdentity(
                    request_id=f"cap-req-{step}",
                    episode_id="libero10-memory-e2e",
                    sequence=step + 1,
                ),
                CaptureRequest(cameras=None),
            )
            sid = manifest["snapshot_id"]
            snap_ids.append(sid)
            cams = {
                cname: {"image_path": str(store.local_path(cinfo["rgb"]["artifact_id"]))}
                for cname, cinfo in manifest["cameras"].items()
            }
            cid = f"cap_{step:02d}"
            payload = {"snapshot_id": sid, "observation": {"cameras": cams, "image_cameras": list(cams)}}
            items.append({"type": "function_call", "call_id": cid, "name": "capture_scene", "arguments": "{}"})
            items.append({
                "type": "function_call_output",
                "call_id": cid,
                "output": [{"type": "input_text", "text": json.dumps(payload)}]
                + [{"type": "input_image", "image_url": f"img_{step}_{c}"} for c in cams],
            })

        steps_before_memory_ops = adapter.read_state().native_steps

        # 1. Agent explicitly pins snapshot #2 (single global camera)
        pin_out = mem_tools.pin_observation(
            snapshot_id=snap_ids[2],
            reason="pre_occlusion_target_pose",
            note="alphabet soup visible on left",
            cameras=["agentview"],
        )
        assert pin_out.success and pin_out.extra["pinned_snapshot_id"] == snap_ids[2]
        items.append({"type": "function_call", "call_id": "call_pin_2", "name": "pin_observation", "arguments": "{}"})
        items.append({"type": "function_call_output", "call_id": "call_pin_2", "output": json.dumps(pin_out.extra)})

        # 2. list_memory_snapshots reflects the pin
        list_out = mem_tools.list_memory_snapshots()
        assert list_out.extra["pinned_count"] == 1
        assert list_out.extra["pinned_snapshots"][0]["snapshot_id"] == snap_ids[2]

        # 3. EpisodicMemoryPolicy protects snap_ids[2] via active pin AND prunes wrist view to agentview only
        policy = EpisodicMemoryPolicy(observation_horizon=2, keyframe_budget=1, keyframe_max_views=1)
        dec = policy.select(ContextRequest(body={"input": items}, wire_format="responses"))
        assert snap_ids[2] in dec.options["active_pinned_keys"], dec.options
        assert "cap_02" not in dec.options["evicted_observation_call_ids"]
        assert dec.options["pruned_camera_views"].get("cap_02") == ["robot0_eye_in_hand"], dec.options["pruned_camera_views"]

        # 4. Agent recalls archived snapshot #0 (single view) on demand without advancing physics
        recall_out = mem_tools.recall_observation(snapshot_id=snap_ids[0], cameras=["agentview"], retain=True)
        assert recall_out.success
        assert recall_out.extra["recalled_from_memory"] is True
        assert recall_out.extra["image_cameras"] == ["agentview"]
        assert len(recall_out.images) == 1 and len(recall_out.images[0].data) > 1000
        assert adapter.read_state().native_steps == steps_before_memory_ops

        print(
            "[PASS] Active memory E2E on real LIBERO-Long "
            f"(pinned={snap_ids[2]}, recalled={snap_ids[0]} bytes={len(recall_out.images[0].data)}, "
            f"physics_steps_unchanged={steps_before_memory_ops})"
        )
    finally:
        episode.close()


def build_real_libero_long_trajectory(task_name: str, out_dir: Path, num_steps: int = 16):
    from PIL import Image

    task_dir = Path(bundled_tasks_root()) / "libero" / task_name
    out_dir.mkdir(parents=True, exist_ok=True)
    task, instruction, _ = load(task_dir)
    episode = create_episode(task.spec, out_dir / "native", seed=0)
    milestone_steps = {4, 10}
    items = [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": instruction}]}]
    try:
        adapter = RoboUseAdapter(
            episode,
            episode_id=f"{task_name}-eval",
            cameras=["agentview", "robot0_eye_in_hand"],
            depth_enabled=False,
        )
        for step in range(num_steps):
            if step > 0:
                st = adapter.read_state()
                arm_name = next(iter(st.arms.keys()))
                cur = st.arms[arm_name].control_pose
                # Larger workspace displacement + gripper toggle at milestone steps (4 and 10)
                if step in milestone_steps:
                    dx, dy, dz = 0.06, (-0.05 if step == 4 else 0.05), -0.04
                    grip = 0.0 if step == 4 else 1.0
                    tool_name = "close_gripper" if step == 4 else "open_gripper"
                else:
                    dx, dy, dz = (0.015 if step % 2 == 1 else -0.015), 0.0, 0.0
                    grip = adapter.commands[arm_name]
                    tool_name = "move_arm"
                new_pose = Pose(
                    position=[cur.position[0] + dx, cur.position[1] + dy, cur.position[2] + dz],
                    quaternion=list(cur.quaternion),
                )
                adapter.step_pose(PoseCommand(arms={arm_name: ArmCommand(pose=new_pose, gripper=grip)}, solver="native"))
                act_id = f"call_act_{step:02d}"
                items.append({"type": "function_call", "call_id": act_id, "name": tool_name, "arguments": "{}"})
                items.append({"type": "function_call_output", "call_id": act_id, "output": json.dumps({"ok": True})})

            obs = adapter.capture()
            cams = {}
            for cname, frame in obs.cameras.items():
                img_path = out_dir / f"step_{step:02d}_{cname}.png"
                Image.fromarray(frame.rgb).save(img_path)
                cams[cname] = {
                    "image_path": str(img_path),
                    "intrinsic_K": frame.intrinsic_K.tolist() if hasattr(frame.intrinsic_K, "tolist") else frame.intrinsic_K,
                    "T_world_from_optical": frame.T_world_from_optical.tolist() if hasattr(frame.T_world_from_optical, "tolist") else frame.T_world_from_optical,
                }

            snap_id = f"snap_{step:02d}"
            call_id = f"call_capture_{step:02d}"
            payload = {
                "snapshot_id": snap_id,
                "observation": {
                    "cameras": cams,
                    "image_cameras": list(cams.keys()),
                    "native_steps": adapter.read_state().native_steps,
                },
            }
            items.append({"type": "function_call", "call_id": call_id, "name": "capture_scene", "arguments": "{}"})
            out_parts = [{"type": "input_text", "text": json.dumps(payload, ensure_ascii=False)}]
            for cname in cams:
                out_parts.append({"type": "input_image", "image_url": f"data:image/png;base64,REAL_{step}_{cname}"})
            items.append({"type": "function_call_output", "call_id": call_id, "output": out_parts})

            # Simulate 6 locate overlays on milestone & final snapshots
            if step in (0, 4, 10, num_steps - 1):
                for k in range(6):
                    loc_id = f"call_locate_{step:02d}_{k}"
                    loc_payload = {
                        "snapshot_id": snap_id,
                        "camera_calibration": {"locate_overlay": {"image_path": str(out_dir / f"loc_{step}_{k}.png")}},
                        "derived_observation": True,
                        "image_cameras": ["locate_overlay"],
                    }
                    items.append({"type": "function_call", "call_id": loc_id, "name": "locate", "arguments": "{}"})
                    items.append({
                        "type": "function_call_output",
                        "call_id": loc_id,
                        "output": [
                            {"type": "input_text", "text": json.dumps(loc_payload)},
                            {"type": "input_image", "image_url": f"data:image/png;base64,LOC_{step}_{k}"},
                        ],
                    })
    finally:
        episode.close()
    return items, milestone_steps


def build_rmbench_memory_trajectory(num_steps: int = 20):
    items = [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "press the button matching the initial cue"}]}]
    milestone_steps = {6, 12}
    for step in range(num_steps):
        if step in milestone_steps:
            act_id = f"rm_act_{step:02d}"
            items.append({"type": "function_call", "call_id": act_id, "name": "press_button", "arguments": "{}"})
            items.append({"type": "function_call_output", "call_id": act_id, "output": json.dumps({"ok": True})})
        snap_id = f"snap_{step:02d}"
        call_id = f"call_capture_{step:02d}"
        cams = {
            c: {"image_path": f"/nonexistent/rm_{step}_{c}.png", "intrinsic_K": [[1, 0, 0]]}
            for c in ("head", "left_wrist", "right_wrist", "third_view")
        }
        payload = {"snapshot_id": snap_id, "observation": {"cameras": cams, "image_cameras": list(cams.keys())}}
        items.append({"type": "function_call", "call_id": call_id, "name": "capture_scene", "arguments": "{}"})
        parts = [{"type": "input_text", "text": json.dumps(payload)}] + [
            {"type": "input_image", "image_url": f"x_{step}_{c}"} for c in cams
        ]
        items.append({"type": "function_call_output", "call_id": call_id, "output": parts})
    return items, milestone_steps


def evaluate_suite(title: str, items: list[dict], milestone_steps: set[int], total_steps: int) -> None:
    print(f"\n=== {title} ===")
    policies = [
        ("observation_window (h=2, default)", ObservationWindowPolicy(observation_horizon=2)),
        ("observation_window (h=8)", ObservationWindowPolicy(observation_horizon=8)),
        (f"observation_window (h={total_steps}, full)", ObservationWindowPolicy(observation_horizon=total_steps)),
        (
            "episodic_memory (h=2, kf=3, v=1)",
            EpisodicMemoryPolicy(observation_horizon=2, keyframe_budget=3, keyframe_max_views=1),
        ),
    ]
    full_tokens = None
    for label, policy in policies:
        dec = policy.select(ContextRequest(body={"input": items}, wire_format="responses"))
        evicted = set(dec.options["evicted_observation_call_ids"])
        anchor_kept = "call_capture_00" not in evicted
        milestones_kept = sum(1 for s in milestone_steps if f"call_capture_{s:02d}" not in evicted)
        imgs_before = dec.options["before"]["image_count"]
        imgs_after = dec.options["after"]["image_count"]
        tok_after = dec.estimated_tokens_after
        if f"h={total_steps}" in label:
            full_tokens = tok_after
        extra = ""
        if isinstance(policy, EpisodicMemoryPolicy):
            extra = f" | kf={dec.options['episodic_keyframe_keys']} | pruned={len(dec.options['pruned_camera_views'])}"
        print(
            f"{label:34s} | imgs: {imgs_before:2d}->{imgs_after:2d} | "
            f"tokens: {tok_after:6d} | anchor={str(anchor_kept):5s} | "
            f"milestones={milestones_kept}/{len(milestone_steps)}{extra}"
        )
    if full_tokens:
        ep_dec = policies[-1][1].select(ContextRequest(body={"input": items}, wire_format="responses"))
        saving = (1.0 - ep_dec.estimated_tokens_after / full_tokens) * 100.0
        print(f"-> EpisodicMemory token reduction vs full-horizon: {saving:.1f}%")


def main() -> None:
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    run_unit_checks()

    base = Path("eval_outputs/episodic_memory_eval")
    run_active_memory_e2e_check(base / "active_memory_e2e")
    for task_name in ("libero-10-0", "libero-10-1"):
        out = base / task_name
        if out.exists():
            import shutil
            shutil.rmtree(out)
        items, milestones = build_real_libero_long_trajectory(task_name, out, num_steps=16)
        evaluate_suite(f"Real LIBERO-Long ({task_name}, 16 steps x 2 cams + 24 locate overlays)", items, milestones, 16)

    rm_items, rm_milestones = build_rmbench_memory_trajectory(num_steps=20)
    evaluate_suite("RMBench-Style Memory (20 steps x 4 cams, cue@0, milestones@6,12)", rm_items, rm_milestones, 20)


if __name__ == "__main__":
    main()
