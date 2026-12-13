"""Channel-switching contracts. All transports are in-memory fixtures."""
import base64
import json
from pathlib import Path

import httpx
import pytest
import yaml
from click.testing import CliRunner
from fastapi.testclient import TestClient

from consistency_harness.cli import cli
from consistency_harness.config import HarnessConfig, HypiHubForbiddenError, UnauthorizedProviderError
from consistency_harness.controller.pipeline import HarnessPipeline
from consistency_harness.controller.repair_playbook import plan_repair
from consistency_harness.models import ProviderName, RepairLevel
from consistency_harness.planner.shot_planner import plan_shots
from consistency_harness.providers.autodl import AutoDLVideoProvider, build_autodl_video_payload
from consistency_harness.providers.base import CapabilityMismatchError, ImageGenRequest, VideoGenRequest, VLMAuditRequest
from consistency_harness.providers.cangyuan import CangyuanImageProvider, CangyuanVLMProvider
from consistency_harness.providers.registry import ProviderRegistry
from consistency_harness.web.app import create_app

SCRIPT = "## Shot 1: Studio reveal (4s)\nVisual: Front view."


@pytest.fixture
def channel_file(tmp_path):
    path = tmp_path / "config/model_profiles.local.yaml"
    path.parent.mkdir()
    path.write_text("""
profiles:
  partner:
    image:
      channel:
        name: studio
        base_url: https://images.example.test
        key_env: HARNESS_CHANNEL_IMG_KEY
        authorization: raw
        request_path: /renders
      model: catalog-v7
      cost_cny: 0.12
      max_refs: 6
      payload: quality
    video:
      channel:
        name: motion
        base_url: https://motion.example.test
        request_path: /run/{workflow_id}
        poll_path: /poll/{task_id}
        key_env: HARNESS_CHANNEL_MOV_KEY
        authorization: bearer
      model: motion-v3
      fast_model: motion-turbo
      cost_cny_per_sec: 0.18
      max_refs: 5
      max_seconds: 8
      resolutions: [768p竖]
    vision:
      model: check-v1
      cost_cny: 0.04
""")
    return path


def config(path, **kw):
    return HarnessConfig.load(project_root=path.parent.parent, model_profile="partner",
                              include_base_stack_credentials=False, include_fallback_env=False, **kw)


def test_profile_binds_planning_and_repairs(channel_file, sample_product_bible):
    cfg = config(channel_file)
    plan = plan_shots(sample_product_bible, SCRIPT, base_stack=cfg.base_stack,
                      provider_override=ProviderName.AUTODL)
    shot = plan.shots[0]
    assert shot.model == "motion-v3" and shot.keyframe_spec.keyframe_model == "catalog-v7"
    assert plan.metadata["model_route"]["channels"]["image"] == "studio"
    assert plan.metadata["model_route"]["vision_api"] == "check-v1"
    assert plan.cost_estimate.total_cny == pytest.approx(0.12 + 4 * 0.18 + 0.04)
    assert "example.test" not in plan.model_dump_json()
    repaired = plan_repair(
        bible=sample_product_bible, shot=shot, audit_report=None, from_candidate_id="shot_01_v1",
        to_candidate_id="shot_01_v2", from_attempt=1, to_attempt=2,
        force_repair_level=RepairLevel.L4_PROVIDER_STRATEGY_SWITCH, base_stack=cfg.base_stack,
    ).updated_shot
    assert repaired.model == "motion-v3"
    assert repaired.keyframe_spec.keyframe_model == "catalog-v7"
    fast = plan_shots(sample_product_bible, SCRIPT, fast_mode=True, base_stack=cfg.base_stack)
    assert fast.shots[0].model == "motion-turbo"
    req = VideoGenRequest(prompt="sample", output_path="offline.mp4", duration_sec=9,
                          reference_image_urls=["https://example.test/ref"])
    with pytest.raises(CapabilityMismatchError, match="duration"):
        build_autodl_video_payload(req, base_stack=cfg.base_stack)


def test_capability_mismatch_reported_during_planning(channel_file, sample_product_bible):
    channel_file.write_text(channel_file.read_text().replace("max_seconds: 8", "max_seconds: 2"))
    plan = plan_shots(sample_product_bible, SCRIPT, base_stack=config(channel_file).base_stack,
                      provider_override=ProviderName.AUTODL)
    assert "duration" in plan.metadata["route_issues"]["shot_01"]
    assert plan.shots[0].duration_sec == 4


def test_vision_channel_uses_own_host_model_and_key(channel_file, monkeypatch):
    channel_file.write_text(channel_file.read_text().replace("    vision:", """    vision:
      channel:
        name: audit
        base_url: https://audit.example.test
        request_path: /chat/completions
        key_env: HARNESS_CHANNEL_AUDIT_KEY"""))
    monkeypatch.setenv("HARNESS_CHANNEL_AUDIT_KEY", "audit-fixture")
    cfg = config(channel_file, allow_live_apis=True, allow_extra_providers=True)

    def handle(request):
        assert str(request.url) == "https://audit.example.test/chat/completions"
        assert request.headers["Authorization"] == "Bearer audit-fixture"
        assert json.loads(request.content)["model"] == "check-v1"
        content = json.dumps({"summary": "ok", "dimension_scores": {"color_material": 99}, "defects": []})
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    provider = CangyuanVLMProvider(cfg, transport=httpx.MockTransport(handle))
    result = provider.audit_visual(VLMAuditRequest(prompt="review"))
    assert result.model == "check-v1" and result.cost_cny == 0.04


def test_changed_channel_requires_fresh_approval_and_own_key(channel_file, monkeypatch):
    monkeypatch.setenv("CANGYUAN_IMAGE_API_KEY", "existing-credential")
    monkeypatch.setenv("AUTODL_API_KEY", "other-credential")
    monkeypatch.setenv("HARNESS_ALLOW_EXTRA_PROVIDERS", "true")
    cfg = config(channel_file, dry_run=True)
    assert not cfg.cangyuan.image_configured and not cfg.autodl.configured
    assert CangyuanVLMProvider(cfg).base_url != "https://images.example.test"
    assert cfg.provider_statuses()["autodl"].missing_env_keys == ["HARNESS_CHANNEL_MOV_KEY"]
    allowed = config(channel_file, allow_live_apis=True, allow_extra_providers=True)
    assert isinstance(ProviderRegistry(allowed).get_image_provider("auto"), CangyuanImageProvider)
    with pytest.raises(ValueError, match="HARNESS_CHANNEL_IMG_KEY"):
        allowed.require_channel_access("image")
    with pytest.raises(UnauthorizedProviderError):
        config(channel_file, allow_live_apis=True)
    channel_file.write_text(channel_file.read_text().replace("      fast_model: motion-turbo\n", ""))
    with pytest.raises(ValueError, match="no fast workflow"):
        config(channel_file, fast_mode=True)


def test_compatible_image_and_video_transports(channel_file, monkeypatch, tmp_path):
    monkeypatch.setenv("HARNESS_CHANNEL_IMG_KEY", "image-fixture")
    monkeypatch.setenv("HARNESS_CHANNEL_MOV_KEY", "video-fixture")
    cfg = config(channel_file, allow_live_apis=True, allow_extra_providers=True)
    ref = Path(__file__).resolve().parents[1] / "examples/sample_product/assets/front.png"
    calls = []

    def handle(request):
        calls.append(request.url.path)
        if request.url.host == "images.example.test":
            assert request.headers["Authorization"] == "image-fixture"
            payload = json.loads(request.content)
            assert payload["model"] == "catalog-v7" and payload["quality"] == "2k"
            return httpx.Response(200, json={"data": [{"b64_json": base64.b64encode(ref.read_bytes()).decode()}]})
        if request.url.host == "cdn.example.test":
            assert "Authorization" not in request.headers
            return httpx.Response(200, content=b"fixture")
        assert request.url.host == "motion.example.test"
        assert request.headers["Authorization"] == "Bearer video-fixture"
        if request.method == "POST":
            return httpx.Response(200, json={"data": {"task_id": "work-1"}})
        return httpx.Response(200, json={"data": {"status": "completed", "results": [
            {"url": "https://cdn.example.test/clip.mp4"}]}})

    transport = httpx.MockTransport(handle)
    img = CangyuanImageProvider(cfg, transport=transport).generate_keyframe(
        ImageGenRequest(prompt="test", output_path=tmp_path / "img.png"))
    assert img.cost_cny == 0.12
    video = AutoDLVideoProvider(cfg, transport=transport, sleep_fn=lambda _: None).generate_video(
        VideoGenRequest(prompt="test", output_path=tmp_path / "clip.mp4", duration_sec=4,
                        reference_image_urls=["https://example.test/input.png"]))
    assert video.model == "motion-v3" and video.cost_cny == 0.72
    assert calls == ["/renders", "/run/motion-v3", "/poll/work-1", "/clip.mp4"]


def test_profile_change_stops_old_run(channel_file, tmp_path, synthetic_product_assets_dir):
    root = tmp_path / "run_channel"
    HarnessPipeline(config=config(channel_file)).run(
        synthetic_product_assets_dir, SCRIPT, root, product_name="Test", brand="ABC",
        provider="auto", dry_run=True,
    )
    channel_file.write_text(channel_file.read_text().replace("0.18", "0.21"))
    with pytest.raises(ValueError, match="pricing changed"):
        HarnessPipeline(config=config(channel_file)).iterate_shot(root, "shot_01")


def test_profile_cli_and_web(tmp_path, monkeypatch, sample_product_bible):
    monkeypatch.setenv("HARNESS_MODEL_PROFILE", "alternate-image")
    runner = CliRunner()
    listed = runner.invoke(cli, ["models"])
    assert listed.exit_code == 0 and "* alternate-image" in listed.output
    assert runner.invoke(cli, ["doctor", "--profile", "missing"]).exit_code != 0
    bible, script, plan = [tmp_path / p for p in ("bible.json", "script.md", "plan.json")]
    bible.write_text(sample_product_bible.model_dump_json())
    script.write_text(SCRIPT)
    result = runner.invoke(cli, ["plan", "--bible", str(bible), "--script", str(script),
                                 "--out", str(plan), "--profile", "layout"])
    assert result.exit_code == 0, result.output
    assert json.loads(plan.read_text())["shots"][0]["keyframe_spec"]["keyframe_model"].endswith("flare")
    listed = runner.invoke(cli, ["models", "--json"])
    data = json.loads(listed.output)
    assert data["default"] == "alternate-image" and "key_env" not in listed.output
    assert all(p["video_max_refs"] == 9 for p in data["profiles"])
    client = TestClient(create_app(runs_dir=tmp_path / "web"))
    assert "inputModelProfile" not in client.get("/").text
    assert client.post("/api/runs", data={"model_profile": "layout"}).status_code == 405
    assert not (tmp_path / "web").exists()


def test_reject_insecure_or_ambiguous_profiles(channel_file):
    original = yaml.safe_load(channel_file.read_text())
    channel = original["profiles"]["partner"]["image"]["channel"]
    channel["base_url"] = "https://hypihub.example.test"
    channel_file.write_text(yaml.safe_dump(original))
    with pytest.raises(HypiHubForbiddenError):
        config(channel_file)
    channel["base_url"] = "https://example.test?token=fixture"
    channel_file.write_text(yaml.safe_dump(original))
    with pytest.raises(ValueError, match="Invalid") as error:
        config(channel_file)
    assert "fixture" not in str(error.value)
