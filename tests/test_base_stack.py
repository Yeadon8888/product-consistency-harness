"""Comprehensive offline verification tests for the strict team base stack:
- `BaseStackSpec` SSOT loader (`config/base_stack.yaml`) & private credential loaders
- Strict policy guards: `HypiHubForbiddenError` (zero exceptions) & `UnauthorizedProviderError`
- `CangyuanImageProvider` (GPT Image 2.6 default -> Nano Banana 3 2K auto-fallback, Base64 refs, zero forbidden params)
- `CangyuanVLMProvider` (12MB/180s limits, HTTP 503 LLM-Gemini-aistudio Ego Lite remediation)
- `AutoDLVideoProvider` (`minimax_h3_zm_u24` default vs `--fast` `minimax_h3_zm_u08`, flat keys,
  zero silent drops `CapabilityMismatchError`, persist `task_id` before poll, case-insensitive status,
  `submission_unknown` anti-duplicate billing)
- Local-only `Hypit` assembly (`hypit_composer.py` zero HypiHub + FFmpeg deterministic fallback)
- Agent-native VLM hook (`inspect --vlm-mode agent-native` -> `NEEDS_AGENT_VLM_REVIEW`)
  & `apply-verdict` (non-overridable deterministic Hard-Fail Veto <= 85.0!)
- CLI (`doctor --strict-base-stack`, `plan --fast`, `assemble-hypit`) & Web Studio `fast_mode`

ZERO paid live network calls — all HTTP/subprocess transports are strictly mocked!
"""

from __future__ import annotations

import base64
import json
import subprocess
from io import BytesIO
from pathlib import Path
from typing import Any

import httpx
import pytest
from click.testing import CliRunner
from fastapi.testclient import TestClient
from PIL import Image
from pydantic import SecretStr

from consistency_harness.assembly.hypit_composer import (
    assemble_with_hypit,
    build_local_hypit_project,
    build_local_runtime_profile,
)
from consistency_harness.cli import cli
from consistency_harness.config import (
    AutoDLConfig,
    BaseStackSpec,
    BudgetExceededError,
    BudgetGuardConfig,
    CangyuanConfig,
    HarnessConfig,
    HarnessPaths,
    HypiHubForbiddenError,
    HypitConfig,
    LiveApiDisabledError,
    R2UploadConfig,
    TokensFactoryConfig,
    UnauthorizedProviderError,
)
from consistency_harness.inspector.scorer import ConsistencyInspector, apply_vlm_verdict
from consistency_harness.models import (
    AuditDecision,
    DefectCategory,
    ProductBible,
    ProviderName,
    ReceiptStage,
    ShotStrategy,
    VlmProviderName,
)
from consistency_harness.planner.shot_planner import plan_shots
from consistency_harness.providers import (
    AUTODL_DEFAULT_WORKFLOW_ID,
    AUTODL_FAST_WORKFLOW_ID,
    DEFAULT_CANGYUAN_IMAGE_MODEL,
    FALLBACK_CANGYUAN_IMAGE_MODEL,
    AgentNativeVLMProvider,
    AutoDLVideoProvider,
    CangyuanImageProvider,
    CangyuanVLMProvider,
    CapabilityMismatchError,
    CloudflareR2AssetHost,
    ImageGenRequest,
    MockProvider,
    ProviderError,
    ProviderRegistry,
    ReceiptLedger,
    SubmissionUnknownError,
    VideoGenRequest,
    VLMAuditRequest,
    build_autodl_video_payload,
    build_cangyuan_image_payload,
    map_autodl_resolution,
    resolve_autodl_workflow_id,
)
from consistency_harness.schema_utils import validate_json_file, validate_model
from consistency_harness.web.app import create_app


def _tiny_png_bytes(color: tuple[int, int, int] = (27, 77, 62)) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (64, 64), color).save(buf, format="PNG")
    return buf.getvalue()


def _tiny_jpeg_bytes(color: tuple[int, int, int] = (27, 77, 62)) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (64, 64), color).save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def _make_base_stack_config(
    tmp_path: Path,
    *,
    allow_live_apis: bool = True,
    dry_run: bool = False,
    allow_extra_providers: bool = False,
    fast_mode: bool = False,
    max_total_spend_cny: float = 20.0,
    cy_image_key: str | None = "sk-test-da4a5e9709",
    cy_vlm_key: str | None = "sk-test-fff18f1fa3",
    cy_vlm_group: str | None = "LLM-Gemini-anti",
    autodl_key: str | None = "sk-test-fa169cdbd2",
    r2_url: str | None = None,
    r2_key: str | None = None,
    tf_key: str | None = "sk-test-cd9c72228e",
) -> HarnessConfig:
    spec = BaseStackSpec.load()
    return HarnessConfig(
        paths=HarnessPaths.from_root(runs_dir=tmp_path / "runs"),
        base_stack=spec,
        forbid_hypihub=True,
        allow_extra_providers=allow_extra_providers,
        fast_mode=fast_mode,
        budget=BudgetGuardConfig(
            max_total_spend_cny=max_total_spend_cny,
            allow_live_apis=allow_live_apis,
            dry_run=dry_run,
        ),
        cangyuan=CangyuanConfig(
            direct_base_url=spec.cangyuan_direct_base_url,
            cn_base_url=spec.cangyuan_cn_base_url,
            image_api_key=SecretStr(cy_image_key) if cy_image_key else None,
            vlm_api_key=SecretStr(cy_vlm_key) if cy_vlm_key else None,
            vlm_group=cy_vlm_group,
            credentials_file=tmp_path / "cy_cred.env",
            image_keys_file=tmp_path / "cy_img.env",
            present_keys=["CANGYUAN_IMAGE_API_KEY"] if cy_image_key else [],
        ),
        autodl=AutoDLConfig(
            base_url=spec.autodl_base_url,
            api_key=SecretStr(autodl_key) if autodl_key else None,
            default_workflow_id=spec.autodl_default_workflow_id,
            fast_workflow_id=spec.autodl_fast_workflow_id,
            fast_mode=fast_mode,
            credentials_file=tmp_path / "autodl_cred.env",
            present_keys=["AUTODL_COMFYUI_TOKEN"] if autodl_key else [],
        ),
        hypit=HypitConfig(forbid_hypihub=True),
        tokensfactory=TokensFactoryConfig(
            api_key=SecretStr(tf_key) if tf_key else None,
            present_keys=["TOKENSFACTORY_API_KEY"] if tf_key else [],
        ),
        r2=R2UploadConfig(
            upload_api_url=r2_url,
            upload_api_key=SecretStr(r2_key) if r2_key else None,
            present_keys=["UPLOAD_API_URL", "UPLOAD_API_KEY"] if (r2_url and r2_key) else [],
        ),
    )


# ---------------------------------------------------------------------------
# 1. BaseStackSpec SSOT, Credential Loading & Strict Policy Guards
# ---------------------------------------------------------------------------


def test_base_stack_yaml_ssot_and_private_credential_loading(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Loads config/base_stack.yaml + private files in-memory, ignores legacy AUTODL_WORKFLOW_ID, zero leaks."""
    # Clear process env overrides so temp private files are tested deterministically
    for k in (
        "CANGYUAN_IMAGE_API_KEY",
        "CANGYUAN_IMAGE_KEY",
        "CANGYUAN_API_KEY",
        "CANGYUAN_VISION_KEY",
        "CANGYUAN_VLM_API_KEY",
        "CANGYUAN_GROUP",
        "AUTODL_COMFYUI_TOKEN",
        "AUTODL_API_KEY",
        "AUTODL_WORKFLOW_ID",
        "HARNESS_FAST_MODE",
        "HARNESS_ALLOW_EXTRA_PROVIDERS",
    ):
        monkeypatch.delenv(k, raising=False)

    cy_cred = tmp_path / "cangyuan" / "credentials.env"
    cy_img = tmp_path / "cangyuan" / "image_keys.env"
    ad_cred = tmp_path / "autodl" / "credentials.env"
    cy_cred.parent.mkdir(parents=True)
    ad_cred.parent.mkdir(parents=True)

    canary_img = "sk-test-1ef28fd3c5"
    canary_vlm = "sk-test-7b224ebe9c"
    canary_ad = "sk-test-a775e2accd"

    cy_cred.write_text(
        f"CANGYUAN_GROUP=LLM-Gemini-aistudio\nCANGYUAN_VISION_KEY={canary_vlm}\n",
        encoding="utf-8",
    )
    cy_img.write_text(
        f"CANGYUAN_DIRECT_BASE_URL=https://direct-api.cangyuansuanli.cn\n"
        f"CANGYUAN_IMAGE_API_KEY={canary_img}\n",
        encoding="utf-8",
    )
    ad_cred.write_text(
        f"AUTODL_BASE_URL=https://autodl.art\n"
        f"AUTODL_COMFYUI_TOKEN={canary_ad}\n"
        "AUTODL_WORKFLOW_ID=minimax_h3_adl_int8\n",
        encoding="utf-8",
    )

    cfg = HarnessConfig.load(
        include_fallback_env=False,
        cangyuan_credentials_file=cy_cred,
        cangyuan_image_keys_file=cy_img,
        autodl_credentials_file=ad_cred,
    )

    assert cfg.base_stack.loaded_from_file is True
    assert cfg.base_stack.stack_name == "product_default"
    assert cfg.forbid_hypihub is True
    assert cfg.allow_extra_providers is False
    assert cfg.cangyuan.image_configured is True
    assert cfg.cangyuan.vlm_configured is True
    assert cfg.cangyuan.vlm_group_needs_rebind is True
    assert cfg.autodl.configured is True
    # Legacy AUTODL_WORKFLOW_ID MUST be ignored in favor of base_stack.yaml default u24!
    assert cfg.autodl.ignored_legacy_workflow_env == "minimax_h3_adl_int8"
    assert cfg.autodl.active_workflow_id == AUTODL_DEFAULT_WORKFLOW_ID

    # Fast mode switches cleanly to u08
    cfg_fast = HarnessConfig.load(
        include_fallback_env=False,
        cangyuan_credentials_file=cy_cred,
        cangyuan_image_keys_file=cy_img,
        autodl_credentials_file=ad_cred,
        fast_mode=True,
    )
    assert cfg_fast.autodl.active_workflow_id == AUTODL_FAST_WORKFLOW_ID

    # Plain ~/.config/autodl/api_key fallback works if credentials.env has no token
    ad_cred_notok = tmp_path / "autodl_plain" / "credentials.env"
    ad_cred_notok.parent.mkdir(parents=True)
    ad_cred_notok.write_text("AUTODL_BASE_URL=https://autodl.art\n", encoding="utf-8")
    (ad_cred_notok.parent / "api_key").write_text("sk-test-202eb72400", encoding="utf-8")
    cfg_plain = HarnessConfig.load(
        include_fallback_env=False,
        cangyuan_credentials_file=cy_cred,
        cangyuan_image_keys_file=cy_img,
        autodl_credentials_file=ad_cred_notok,
    )
    assert cfg_plain.autodl.configured is True
    assert cfg_plain.autodl.api_key is not None
    assert cfg_plain.autodl.api_key.get_secret_value() == "sk-test-202eb72400"

    # Zero secret exposure anywhere in summary/repr/doctor
    reg = ProviderRegistry(cfg)
    dump_text = json.dumps(cfg.safe_summary_dict()) + repr(cfg) + json.dumps(reg.doctor())
    for secret in (canary_img, canary_vlm, canary_ad):
        assert secret not in dump_text


def test_strict_policy_blocks_hypihub_and_extra_providers_and_routes_base_stack(tmp_path: Path) -> None:
    cfg = _make_base_stack_config(tmp_path, allow_extra_providers=False)
    reg = ProviderRegistry(cfg)

    # 1. Default "auto" routing strictly picks Cangyuan + AutoDL + AgentNative + Hypit/local
    assert reg.resolve_provider_name("image", "auto") == ProviderName.CANGYUAN.value
    assert reg.resolve_provider_name("video", "auto") == ProviderName.AUTODL.value
    assert reg.resolve_provider_name("vlm", "auto") == VlmProviderName.AGENT_NATIVE.value
    assert isinstance(reg.get_image_provider("auto"), CangyuanImageProvider)
    assert isinstance(reg.get_video_provider("auto"), AutoDLVideoProvider)
    assert isinstance(reg.get_vlm_provider("auto"), AgentNativeVLMProvider)
    assert isinstance(reg.get_vlm_provider("cangyuan"), CangyuanVLMProvider)

    # 2. HypiHub is ALWAYS forbidden (even when allow_extra_providers=True!)
    for bad in ("hypihub", "HYPIHUB", "hypihub.default", "@hypit/provider-hypihub", "https://hypit.ai"):
        with pytest.raises(HypiHubForbiddenError):
            cfg.validate_provider_allowed(bad)
    cfg_extra = _make_base_stack_config(tmp_path, allow_extra_providers=True)
    with pytest.raises(HypiHubForbiddenError):
        cfg_extra.validate_provider_allowed("hypihub")

    # 3. Third-party extra providers are blocked when allow_extra_providers=False
    for extra in ("tokensfactory", "yunwu", "bltcy", "minimax_cli", "kling", "veo", "sora"):
        with pytest.raises(UnauthorizedProviderError):
            reg.resolve_provider_name("video", extra)

    # 4. Base-stack & local providers ALWAYS allowed
    for allowed in ("mock", "local_composite", "cangyuan", "autodl", "hypit", "agent-native"):
        cfg.validate_provider_allowed(allowed)

    # 5. Explicitly authorizing extra providers unlocks them
    reg_extra = ProviderRegistry(cfg_extra)
    assert reg_extra.resolve_provider_name("video", "tokensfactory") == "tokensfactory"


# ---------------------------------------------------------------------------
# 2. Cangyuan Image Provider (GPT Image 2.6 Default -> Nano Banana 3 Fallback) & VLM
# ---------------------------------------------------------------------------


def test_cangyuan_image_gpt_2_6_payload_and_auto_fallback_to_nano_banana_3(tmp_path: Path) -> None:
    cfg = _make_base_stack_config(tmp_path, allow_live_apis=True)
    ref_img = tmp_path / "front.png"
    ref_img.write_bytes(_tiny_png_bytes())

    # 1. Verify exact GPT Image 2.6 payload omits forbidden params & uses plural `images[]`
    req = ImageGenRequest(
        prompt="Studio bottle on beige travertine stone",
        output_path=tmp_path / "kf_sunburst.png",
        aspect_ratio="3:4",
        resolution="2K",
        reference_image_paths=[ref_img],
        shot_id="shot_01",
    )
    payload_26 = build_cangyuan_image_payload(req, model=DEFAULT_CANGYUAN_IMAGE_MODEL, base_stack=cfg.base_stack)
    assert payload_26["model"] == "gpt-image-2.6-sunburst"
    assert payload_26["size"] == "3:4"
    assert payload_26["async"] is True
    assert payload_26["output_format"] == "png"
    assert len(payload_26["images"]) == 1 and payload_26["images"][0].startswith("data:image/png;base64,")
    assert "image" not in payload_26
    for forbidden in ("quality", "aspect_ratio", "complexity", "markup", "input_fidelity", "prompt_rewriter", "stream"):
        assert forbidden not in payload_26

    # 2. Verify Nano Banana 3 payload includes quality="2k"
    payload_nb3 = build_cangyuan_image_payload(req, model=FALLBACK_CANGYUAN_IMAGE_MODEL, base_stack=cfg.base_stack)
    assert payload_nb3["model"] == "gemini-nano-banana-3"
    assert payload_nb3["quality"] == "2k"

    # 3. Verify zero silent drops when exceeding max_reference_images (15 refs > 14 max)
    too_many = ImageGenRequest(
        prompt="Too many refs",
        output_path=tmp_path / "fail.png",
        reference_image_paths=[ref_img] * 15,
    )
    with pytest.raises(CapabilityMismatchError, match="silently drop"):
        build_cangyuan_image_payload(too_many, model=FALLBACK_CANGYUAN_IMAGE_MODEL, base_stack=cfg.base_stack)

    # 4. End-to-end mocked transport: primary sunburst async poll -> CDN cross-origin download (auth stripped)
    seen_requests: list[tuple[str, str, dict[str, Any] | None]] = []
    cdn_auth_stripped = False

    def handler_primary(request: httpx.Request) -> httpx.Response:
        nonlocal cdn_auth_stripped
        url = str(request.url)
        body = json.loads(request.content.decode("utf-8")) if request.content else None
        seen_requests.append((request.method, url, body))
        if request.method == "POST" and url == "https://direct-api.cangyuansuanli.cn/v1/images/generations":
            assert request.headers.get("Authorization") == "Bearer sk-test-da4a5e9709"
            assert body["model"] == "gpt-image-2.6-sunburst"
            return httpx.Response(200, json={"task_id": "cy_img_task_01", "status": "queued"})
        if request.method == "GET" and url == "https://direct-api.cangyuansuanli.cn/v1/images/generations/cy_img_task_01":
            return httpx.Response(
                200,
                json={"status": "completed", "data": [{"url": "https://cdn.cangyuan.example/out.png"}]},
            )
        if request.method == "GET" and url == "https://cdn.cangyuan.example/out.png":
            cdn_auth_stripped = "authorization" not in {k.lower() for k in request.headers}
            return httpx.Response(200, content=_tiny_png_bytes())
        raise AssertionError(f"Unexpected request: {request.method} {url}")

    ledger = ReceiptLedger(cfg, ledger_path=tmp_path / "cy_ledger.json")
    prov = CangyuanImageProvider(
        cfg,
        ledger=ledger,
        transport=httpx.MockTransport(handler_primary),
        sleep_fn=lambda _: None,
    )
    res = prov.generate_keyframe(req)
    assert res.image_path.is_file()
    assert res.model == "gpt-image-2.6-sunburst"
    assert res.metadata["winner_model"] == "gpt-image-2.6-sunburst"
    assert res.metadata["fallback_triggered"] is False
    assert res.cost_cny == pytest.approx(0.015)
    assert cdn_auth_stripped is True

    # 5. Auto-fallback: primary sunburst fails with 503 -> automatically falls back to gemini-nano-banana-3 (2k JPEG!)
    models_called: list[str] = []

    def handler_fallback(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if request.method == "POST" and url.endswith("/v1/images/generations"):
            body = json.loads(request.content.decode("utf-8"))
            models_called.append(body["model"])
            if body["model"] == "gpt-image-2.6-sunburst":
                return httpx.Response(503, text="No available channel for gpt-image-2.6-sunburst")
            assert body["model"] == "gemini-nano-banana-3"
            assert body["quality"] == "2k"
            return httpx.Response(
                200,
                json={"data": [{"url": "https://cdn.cangyuan.example/nb3_2k.jpg"}]},
            )
        if request.method == "GET" and url == "https://cdn.cangyuan.example/nb3_2k.jpg":
            return httpx.Response(200, content=_tiny_jpeg_bytes())
        raise AssertionError(f"Unexpected fallback request: {request.method} {url}")

    prov_fb = CangyuanImageProvider(
        cfg,
        ledger=ReceiptLedger(cfg, ledger_path=tmp_path / "cy_fb_ledger.json"),
        transport=httpx.MockTransport(handler_fallback),
        sleep_fn=lambda _: None,
    )
    fb_out = tmp_path / "kf_fallback.png"
    fb_res = prov_fb.generate_keyframe(
        ImageGenRequest(
            prompt="Fallback studio shot",
            output_path=fb_out,
            aspect_ratio="9:16",
            reference_image_paths=[ref_img],
            idempotency_key="idem_cy_fb_01",
        )
    )
    assert models_called == ["gpt-image-2.6-sunburst", "gemini-nano-banana-3"]
    assert fb_res.model == "gemini-nano-banana-3"
    assert fb_res.metadata["winner_model"] == "gemini-nano-banana-3"
    assert fb_res.metadata["fallback_triggered"] is True
    assert fb_res.metadata["source_format"] == "JPEG"
    assert fb_out.is_file()
    assert fb_out.read_bytes().startswith(b"\x89PNG")  # Cleanly saved matching .png extension!


def test_cangyuan_vlm_limits_and_503_rebind_diagnostic(tmp_path: Path) -> None:
    cfg = _make_base_stack_config(
        tmp_path,
        allow_live_apis=True,
        cy_vlm_key="sk-cy-vlm-secret-xyz",
        cy_vlm_group="LLM-Gemini-aistudio",
    )

    # 1. Enforces <=12MB attachment limit (never silently dropped!)
    big_video = tmp_path / "huge.mp4"
    big_video.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"0" * (13 * 1024 * 1024))
    vlm = CangyuanVLMProvider(cfg)
    with pytest.raises(CapabilityMismatchError, match="12 MB"):
        vlm.audit_visual(VLMAuditRequest(prompt="Audit video", video_path=big_video))

    # 2. HTTP 503 on LLM-Gemini-aistudio raises clear Ego Lite remediation & redacts secret
    img = tmp_path / "frame.png"
    img.write_bytes(_tiny_png_bytes())

    def handler_503(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://direct-api.cangyuansuanli.cn/v1/chat/completions"
        return httpx.Response(
            503,
            text="No available channel for model gemini-3.8-flash under group LLM-Gemini-aistudio (key sk-cy-vlm-secret-xyz)",
        )

    vlm_503 = CangyuanVLMProvider(cfg, transport=httpx.MockTransport(handler_503))
    with pytest.raises(ProviderError) as exc_info:
        vlm_503.audit_visual(VLMAuditRequest(prompt="Audit frame", candidate_image_paths=[img]))
    err_msg = str(exc_info.value)
    assert "LLM-Gemini-anti" in err_msg
    assert "LLM-Gemini-vertex" in err_msg
    assert "Ego Lite" in err_msg
    assert "sk-cy-vlm-secret-xyz" not in err_msg

    # 3. Successful Gemini VLM JSON audit response
    def handler_ok(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        assert body["model"] == "gemini-3.8-flash"
        payload = json.dumps(
            {
                "summary": "Exact brand text FLOWFIELD and forest-green bottle verified.",
                "dimension_scores": {
                    "brand_logo_text": 99.5,
                    "geometry_silhouette": 99.4,
                    "color_material": 99.2,
                    "detail_zone_ownership": 99.6,
                    "temporal_stability": 99.5,
                },
                "defects": [],
            }
        )
        return httpx.Response(
            200,
            json={"choices": [{"finish_reason": "stop", "message": {"content": payload}}]},
        )

    vlm_ok = CangyuanVLMProvider(
        _make_base_stack_config(tmp_path, allow_live_apis=True, cy_vlm_group="LLM-Gemini-anti"),
        transport=httpx.MockTransport(handler_ok),
    )
    res = vlm_ok.audit_visual(VLMAuditRequest(prompt="Audit", candidate_image_paths=[img]))
    assert res.provider == VlmProviderName.CANGYUAN
    assert res.model == "gemini-3.8-flash"
    assert res.dimension_scores["brand_logo_text"] == 99.5
    assert res.defects == []


# ---------------------------------------------------------------------------
# 3. AutoDL Hosted ComfyUI Provider (Zero Silent Drops, u24 vs Fast u08, Anti-Duplicate)
# ---------------------------------------------------------------------------


def test_autodl_capability_guard_zero_silent_drops_and_workflow_selection(tmp_path: Path) -> None:
    cfg = _make_base_stack_config(tmp_path, fast_mode=False)
    cfg_fast = _make_base_stack_config(tmp_path, fast_mode=True)

    # Workflow selection: u24 default, u08 ONLY on fast_mode=True
    base_req = VideoGenRequest(
        prompt="Clean studio push",
        output_path=tmp_path / "out.mp4",
        reference_image_urls=["https://cdn.example/front.png"],
        duration_sec=5,
        resolution="768p",
        aspect_ratio="9:16",
    )
    assert resolve_autodl_workflow_id(base_req, cfg) == "minimax_h3_zm_u24"
    assert resolve_autodl_workflow_id(base_req, cfg_fast) == "minimax_h3_zm_u08"
    fast_req = VideoGenRequest(
        prompt="Fast shot",
        output_path=tmp_path / "out.mp4",
        reference_image_urls=["https://cdn.example/front.png"],
        fast_mode=True,
    )
    assert resolve_autodl_workflow_id(fast_req, cfg) == "minimax_h3_zm_u08"

    # Resolution mapping across all 6 exact Chinese enums + strict rejection of 1080p/4k
    assert map_autodl_resolution("480p", "9:16") == "480p竖"
    assert map_autodl_resolution("768p", "9:16") == "768p竖"
    assert map_autodl_resolution("480p", "16:9") == "480p横"
    assert map_autodl_resolution("768p", "16:9") == "768p横"
    assert map_autodl_resolution("480p", "1:1") == "480p(1:1)"
    assert map_autodl_resolution("768p", "1:1") == "768p(1:1)"
    with pytest.raises(CapabilityMismatchError, match="silently downgrade"):
        map_autodl_resolution("1080p", "9:16")

    # 0 images -> CapabilityMismatchError
    with pytest.raises(CapabilityMismatchError, match="at least 1 reference image"):
        build_autodl_video_payload(VideoGenRequest(prompt="No refs", output_path=tmp_path / "x.mp4"))

    # >9 images -> CapabilityMismatchError (NEVER silently truncated!)
    with pytest.raises(CapabilityMismatchError, match="at most 9 reference images"):
        build_autodl_video_payload(
            VideoGenRequest(
                prompt="10 images",
                output_path=tmp_path / "x.mp4",
                reference_image_urls=[f"https://cdn.example/{i}.png" for i in range(10)],
            )
        )

    # >3 audios -> CapabilityMismatchError (NEVER silently dropped!)
    with pytest.raises(CapabilityMismatchError, match="at most 3 reference audio"):
        build_autodl_video_payload(
            VideoGenRequest(
                prompt="4 audios",
                output_path=tmp_path / "x.mp4",
                reference_image_urls=["https://cdn.example/0.png"],
                audio_urls=[f"https://cdn.example/{i}.mp3" for i in range(4)],
            )
        )

    # Duration outside 1..15 or fractional -> CapabilityMismatchError
    for bad_dur in (0, 16, 4.5):
        with pytest.raises(CapabilityMismatchError):
            build_autodl_video_payload(
                VideoGenRequest(
                    prompt="Bad dur",
                    output_path=tmp_path / "x.mp4",
                    reference_image_urls=["https://cdn.example/0.png"],
                    duration_sec=bad_dur,
                )
            )

    # Local image path without AssetHost -> CapabilityMismatchError (never pass local path!)
    local_img = tmp_path / "local.png"
    local_img.write_bytes(_tiny_png_bytes())
    with pytest.raises(CapabilityMismatchError, match="HTTP/HTTPS URLs"):
        build_autodl_video_payload(
            VideoGenRequest(
                prompt="Local file no host",
                output_path=tmp_path / "x.mp4",
                reference_image_paths=[local_img],
            )
        )

    # Native last_frame lock honesty check (must reject unless allow_last_frame_fallback=True!)
    with pytest.raises(CapabilityMismatchError, match="last_frame"):
        build_autodl_video_payload(
            VideoGenRequest(
                prompt="Sandwich lock",
                output_path=tmp_path / "x.mp4",
                reference_image_urls=["https://cdn.example/start.png"],
                last_frame_path="https://cdn.example/end.png",
                strategy=ShotStrategy.FIRST_LAST_FRAME_LOCK,
            )
        )

    # Valid flat payload with 9 images, 3 audios, explicit last_frame_fallback, seed
    payload, _, diag = build_autodl_video_payload(
        VideoGenRequest(
            prompt="Multi-ref packshot",
            output_path=tmp_path / "ok.mp4",
            reference_image_urls=[f"https://cdn.example/i{i}.png" for i in range(8)],
            last_frame_path="https://cdn.example/end.png",
            allow_last_frame_fallback=True,
            audio_urls=["https://cdn.example/a0.mp3", "https://cdn.example/a1.wav", "https://cdn.example/a2.flac"],
            duration_sec=15,
            resolution="768p",
            aspect_ratio="16:9",
            seed=42,
        )
    )
    assert payload["ref_image_0"] == "https://cdn.example/i0.png"
    assert payload["ref_image_8"] == "https://cdn.example/end.png"
    assert payload["ref_audio_0"] == "https://cdn.example/a0.mp3"
    assert payload["ref_audio_2"] == "https://cdn.example/a2.flac"
    assert payload["duration"] == 15
    assert payload["resolution"] == "768p横"
    assert payload["seed"] == 42
    assert "images" not in payload
    assert diag["last_frame_fallback_used"] is True


def test_autodl_task_id_persisted_before_poll_case_insensitive_status_and_no_blind_resubmit(
    tmp_path: Path,
) -> None:
    cfg = _make_base_stack_config(
        tmp_path,
        allow_live_apis=True,
        r2_url="https://upload.example.test",
        r2_key="sk-r2-test-key",
    )
    ledger_path = tmp_path / "autodl_receipts.json"
    ledger = ReceiptLedger(cfg, ledger_path=ledger_path)

    local_ref = tmp_path / "hero.png"
    local_ref.write_bytes(_tiny_png_bytes())

    task_persisted_before_poll = False
    poll_count = 0
    download_stripped_auth = False

    def handler_ok(request: httpx.Request) -> httpx.Response:
        nonlocal task_persisted_before_poll, poll_count, download_stripped_auth
        url = str(request.url)

        if request.method == "POST" and "upload.example.test/upload" in url:
            return httpx.Response(200, json={"url": "https://cdn.r2.test/hero.png"})
        if request.method == "DELETE" and "upload.example.test/upload" in url:
            return httpx.Response(200, json={"deleted": True})

        if request.method == "POST" and url == "https://autodl.art/api/v1/comfyui/comfyui_workflow/minimax_h3_zm_u24":
            assert request.headers.get("Authorization") == "sk-test-fa169cdbd2"
            body = json.loads(request.content.decode("utf-8"))
            assert body["ref_image_0"] == "https://cdn.r2.test/hero.png"
            assert body["resolution"] == "768p竖"
            assert body["duration"] == 5
            return httpx.Response(200, json={"code": "Success", "data": {"task_id": "ad_task_777"}})

        if request.method == "GET" and url == "https://autodl.art/api/v1/comfyui/comfyui_workflow/result/ad_task_777":
            poll_count += 1
            # Verify task_id was ALREADY persisted atomically to disk BEFORE first poll!
            saved = json.loads(ledger_path.read_text(encoding="utf-8"))
            task_persisted_before_poll = any(
                r.get("external_task_id") == "ad_task_777" and r.get("state") == "accepted"
                for r in saved["receipts"]
            )
            if poll_count == 1:
                return httpx.Response(200, json={"data": {"status": "RUNNING"}})
            # Lowercase "completed" from live drawer example (case-insensitive normalization!)
            return httpx.Response(
                200,
                json={
                    "data": {
                        "status": "completed",
                        "results": [{"url": "https://oss.autodl-cdn.test/clip_777.mp4", "type": "video"}],
                    }
                },
            )

        if request.method == "GET" and url == "https://oss.autodl-cdn.test/clip_777.mp4":
            download_stripped_auth = "authorization" not in {k.lower() for k in request.headers}
            return httpx.Response(200, content=b"\x00\x00\x00\x18ftypmp42AUTODL")

        raise AssertionError(f"Unexpected AutoDL request: {request.method} {url}")

    transport = httpx.MockTransport(handler_ok)
    r2_host = CloudflareR2AssetHost(cfg, transport=transport)
    provider = AutoDLVideoProvider(
        cfg,
        ledger=ledger,
        asset_host=r2_host,
        transport=transport,
        sleep_fn=lambda _: None,
    )

    out_mp4 = tmp_path / "autodl_u24.mp4"
    res = provider.generate_video(
        VideoGenRequest(
            prompt="Gentle studio micro-push on FLOWFIELD bottle",
            output_path=out_mp4,
            reference_image_paths=[local_ref],
            duration_sec=5,
            resolution="768p",
            aspect_ratio="9:16",
            idempotency_key="idem_ad_u24_001",
        )
    )
    assert out_mp4.is_file()
    assert res.provider == ProviderName.AUTODL
    assert res.model == "minimax_h3_zm_u24"
    assert res.external_task_id == "ad_task_777"
    assert res.cost_cny == pytest.approx(0.25)
    assert task_persisted_before_poll is True
    assert download_stripped_auth is True

    # Verify live guard blocks when allow_live_apis=False
    cfg_blocked = _make_base_stack_config(tmp_path, allow_live_apis=False)
    with pytest.raises(LiveApiDisabledError):
        AutoDLVideoProvider(cfg_blocked).generate_video(
            VideoGenRequest(
                prompt="Blocked",
                output_path=tmp_path / "blocked.mp4",
                reference_image_urls=["https://cdn.example/front.png"],
            )
        )

    # Verify submission_unknown prevents blind duplicate POST!
    post_attempts = 0

    def handler_504(request: httpx.Request) -> httpx.Response:
        nonlocal post_attempts
        if request.method == "POST" and "minimax_h3_zm_u08" in str(request.url):
            post_attempts += 1
            return httpx.Response(504, text="Gateway Timeout")
        raise AssertionError(f"Unexpected call: {request.method} {request.url}")

    prov_504 = AutoDLVideoProvider(
        _make_base_stack_config(tmp_path, allow_live_apis=True, fast_mode=True),
        ledger=ReceiptLedger(cfg, ledger_path=tmp_path / "ad_504.json"),
        transport=httpx.MockTransport(handler_504),
        sleep_fn=lambda _: None,
    )
    req_504 = VideoGenRequest(
        prompt="Fast shot 504",
        output_path=tmp_path / "v504.mp4",
        reference_image_urls=["https://cdn.example/front.png"],
        fast_mode=True,
        idempotency_key="idem_ad_504_never_retry",
    )
    with pytest.raises(SubmissionUnknownError):
        prov_504.generate_video(req_504)
    assert post_attempts == 1
    with pytest.raises(SubmissionUnknownError):
        prov_504.generate_video(req_504)
    assert post_attempts == 1  # Strictly NO second POST!


# ---------------------------------------------------------------------------
# 4. Local-Only Hypit Assembly Adapter (ZERO HypiHub + Deterministic FFmpeg Fallback)
# ---------------------------------------------------------------------------


def test_hypit_local_assembly_zero_hypihub_and_ffmpeg_fallback(
    sample_product_bible: ProductBible,
    tmp_path: Path,
) -> None:
    # 1. Runtime profile strictly enforces zero HypiHub
    profile = build_local_runtime_profile()
    assert profile["format"] == "hypit.runtime-local@1"
    assert profile["credentials"] == {}
    assert set(profile["endpoints"].keys()) == {"media.local", "html.local"}
    assert "hypihub" not in json.dumps(profile).lower()

    with pytest.raises(HypiHubForbiddenError):
        build_local_runtime_profile(
            extra_profile_override={"endpoints": {"hypihub.default": {"use": "@hypit/provider-hypihub"}}}
        )

    # 2. Generate a real short local MP4 clip via MockProvider
    clip_path = tmp_path / "shot_01_v1.mp4"
    MockProvider().generate_video(
        VideoGenRequest(
            prompt="Clean hero clip",
            output_path=clip_path,
            duration_sec=1.5,
            resolution="480p",
            fps=12,
            product_bible=sample_product_bible,
        )
    )

    # 3. Build local Hypit SVML/SVS/SVRun project & verify files
    proj_dir = tmp_path / "hypit_proj"
    artifacts = build_local_hypit_project(proj_dir, [clip_path], fps=12)
    assert artifacts.runtime_json_path.is_file()
    assert artifacts.main_svml_path.is_file()
    assert artifacts.build_svrun_path.is_file()
    svml_text = artifacts.main_svml_path.read_text(encoding="utf-8")
    assert "<asset:Video" in svml_text
    assert "<mediaop:Normalize" in svml_text
    assert "hypihub" not in svml_text.lower()

    # 4. Mocked Hypit runner succeeds locally with zero HypiHub
    commands_seen: list[list[str]] = []

    def fake_hypit_runner(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        commands_seen.append(cmd)
        sub = cmd[1]
        if sub == "check":
            return subprocess.CompletedProcess(cmd, 0, stdout="+ Source is valid", stderr="")
        if sub == "plan":
            return subprocess.CompletedProcess(cmd, 0, stdout="Requests: 3\nLocal requests: 3 (media.local, html.local)", stderr="")
        if sub == "build":
            return subprocess.CompletedProcess(cmd, 0, stdout="Build bld_TEST_FIXTURE complete", stderr="")
        if sub == "get":
            out_idx = cmd.index("--to") + 1
            Path(cmd[out_idx]).write_bytes(clip_path.read_bytes())
            return subprocess.CompletedProcess(cmd, 0, stdout="Exported", stderr="")
        if sub == "runtime":
            return subprocess.CompletedProcess(cmd, 0, stdout="stopped", stderr="")
        raise AssertionError(f"Unexpected hypit subcommand: {cmd}")

    cfg_with_hypit = _make_base_stack_config(tmp_path)
    cfg_with_hypit.hypit = HypitConfig(command="python3", verified_path="/usr/bin/python3", forbid_hypihub=True)

    run_dir = tmp_path / "hypit_run"
    out_mp4 = run_dir / "final" / "assembled.mp4"
    res = assemble_with_hypit(
        run_dir,
        [clip_path],
        out_mp4,
        config=cfg_with_hypit,
        fps=12,
        runner=fake_hypit_runner,
    )
    assert res.engine == "hypit"
    assert res.build_id == "bld_TEST_FIXTURE"
    assert res.verified_no_hypihub is True
    assert out_mp4.is_file()
    assert [c[1] for c in commands_seen] == ["check", "plan", "build", "get", "runtime"]

    # 5. If `hypit plan` ever mentions HypiHub, assemble_with_hypit MUST raise HypiHubForbiddenError!
    def evil_hypihub_plan(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        if cmd[1] == "check":
            return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="Routing to hypihub.default (https://hypit.ai)", stderr="")

    with pytest.raises(HypiHubForbiddenError):
        assemble_with_hypit(
            tmp_path / "evil_run",
            [clip_path],
            tmp_path / "evil_run" / "final.mp4",
            config=cfg_with_hypit,
            runner=evil_hypihub_plan,
        )

    # 6. When hypit binary is unavailable, cleanly falls back to deterministic local FFmpeg
    cfg_no_hypit = _make_base_stack_config(tmp_path)
    cfg_no_hypit.hypit = HypitConfig(
        command="__nonexistent_hypit_bin_xyz__",
        verified_path="/nonexistent/hypit",
        forbid_hypihub=True,
    )
    fb_mp4 = tmp_path / "fb_run" / "final" / "assembled.mp4"
    fb_res = assemble_with_hypit(
        tmp_path / "fb_run",
        [clip_path],
        fb_mp4,
        config=cfg_no_hypit,
        fps=12,
    )
    assert fb_res.engine == "ffmpeg_fallback"
    assert fb_res.verified_no_hypihub is True
    assert fb_mp4.is_file()


# ---------------------------------------------------------------------------
# 5. Agent-Native VLM Hook (`--vlm-mode agent-native`) & Non-Overridable `apply-verdict`
# ---------------------------------------------------------------------------


def test_agent_native_inspect_and_apply_verdict_enforces_hard_fail_veto(
    sample_product_bible: ProductBible,
    tmp_path: Path,
) -> None:
    bible_json = tmp_path / "product_bible.json"
    bible_json.write_text(
        json.dumps(sample_product_bible.model_dump(mode="json"), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # 1. Clean clip -> inspect --vlm-mode agent-native -> NEEDS_AGENT_VLM_REVIEW -> apply-verdict PASS
    clean_clip = tmp_path / "clean.mp4"
    MockProvider(defect_scenario="none").generate_video(
        VideoGenRequest(
            prompt="Clean hero packshot",
            output_path=clean_clip,
            duration_sec=1.5,
            resolution="480p",
            fps=12,
            product_bible=sample_product_bible,
        )
    )

    runner = CliRunner()
    clean_dir = tmp_path / "audit_clean"
    clean_out = clean_dir / "pending.json"
    res_insp = runner.invoke(
        cli,
        [
            "inspect",
            "--bible",
            str(bible_json),
            "--video",
            str(clean_clip),
            "--vlm-mode",
            "agent-native",
            "--out",
            str(clean_out),
        ],
    )
    assert res_insp.exit_code == 0, res_insp.output
    assert "NEEDS_AGENT_VLM_REVIEW" in res_insp.output
    assert (clean_dir / "deterministic_report.json").is_file()
    assert (clean_dir / "contact_sheet.jpg").is_file()
    assert (clean_dir / "agent_vlm_prompt.md").is_file()

    pending_data = validate_json_file("audit_report", clean_dir / "deterministic_report.json")
    assert pending_data["decision"] == AuditDecision.NEEDS_AGENT_VLM_REVIEW.value
    assert pending_data["passed"] is False

    # Apply clean agent-native buyer verdict -> PASS >= 99.0!
    clean_verdict = clean_dir / "buyer_verdict.json"
    clean_verdict.write_text(
        json.dumps(
            {
                "vlm_provider": "agent_native",
                "audit_id": pending_data["audit_id"],
                "frames_inspected": len(pending_data["sampled_frames"]),
                "reviewed_frame_indices": [f["frame_index"] for f in pending_data["sampled_frames"]],
                "summary": "All packaging text, forest green albedo, and silhouette verified pixel-exact.",
                "dimension_overrides": {
                    "brand_logo_text": 100.0,
                    "geometry_silhouette": 99.8,
                    "color_material": 99.7,
                    "detail_zone_ownership": 99.9,
                    "temporal_stability": 99.8,
                },
                "defects": [],
            }
        ),
        encoding="utf-8",
    )
    merged_clean = clean_dir / "merged_audit.json"
    res_apply = runner.invoke(
        cli,
        [
            "apply-verdict",
            "--report",
            str(clean_dir / "deterministic_report.json"),
            "--verdict",
            str(clean_verdict),
            "--out",
            str(merged_clean),
        ],
    )
    assert res_apply.exit_code == 0, res_apply.output
    merged_clean_data = validate_json_file("audit_report", merged_clean)
    assert merged_clean_data["passed"] is True
    assert merged_clean_data["decision"] == "PASS"
    assert merged_clean_data["composite_score"] >= 99.0
    assert merged_clean_data["vlm_audit"]["provider"] == "agent_native"

    # 2. CRITICAL SECURITY/QA TEST: Deterministic hard-fail (logo_garble) CANNOT be overridden by optimistic VLM!
    garbled_clip = tmp_path / "garbled.mp4"
    MockProvider(defect_scenario="logo_garble").generate_video(
        VideoGenRequest(
            prompt="Garbled hero packshot",
            output_path=garbled_clip,
            duration_sec=1.5,
            resolution="480p",
            fps=12,
            product_bible=sample_product_bible,
            attempt_number=1,
        )
    )
    garbled_dir = tmp_path / "audit_garbled"
    inspector = ConsistencyInspector(target_score=99.0, save_report_json=False)
    det_rep = inspector.inspect_video(
        sample_product_bible,
        None,
        garbled_clip,
        garbled_dir,
        agent_native_vlm=True,
    )
    assert det_rep.decision == AuditDecision.NEEDS_AGENT_VLM_REVIEW
    assert det_rep.hard_fail_triggered is True
    assert det_rep.composite_score <= 85.0

    # Optimistic VLM falsely gives 100/100 and zero defects -> apply_vlm_verdict MUST STILL HARD-FAIL <= 85.0!
    merged_garbled = apply_vlm_verdict(
        det_rep,
        {
            "provider": "agent_native",
            "audit_id": det_rep.audit_id,
            "frames_inspected": len(det_rep.sampled_frames),
            "reviewed_frame_indices": [f.frame_index for f in det_rep.sampled_frames],
            "summary": "Looks super pretty to me!",
            "dimension_scores": {
                "brand_logo_text": 100.0,
                "geometry_silhouette": 100.0,
                "color_material": 100.0,
                "detail_zone_ownership": 100.0,
                "temporal_stability": 100.0,
            },
            "defects": [],
        },
        out_path=garbled_dir / "merged_garbled.json",
    )
    assert merged_garbled.passed is False
    assert merged_garbled.hard_fail_triggered is True
    assert merged_garbled.decision == AuditDecision.FAIL_HARD_GATE
    assert merged_garbled.composite_score <= 85.0
    assert merged_garbled.defect_counts.critical >= 1

    # 3. Conversely, semantic critical VLM defect on a clean deterministic clip triggers FAIL_HARD_GATE <= 85.0!
    vlm_caught = apply_vlm_verdict(
        clean_dir / "deterministic_report.json",
        {
            "vlm_provider": "agent_native",
            "audit_id": pending_data["audit_id"],
            "frames_inspected": len(pending_data["sampled_frames"]),
            "reviewed_frame_indices": [f["frame_index"] for f in pending_data["sampled_frames"]],
            "summary": "Front brand logo bled onto back face.",
            "dimension_overrides": {"detail_zone_ownership": 60.0},
            "defects": [
                {
                    "category": "FRONT_BACK_INVERSION",
                    "severity": "critical",
                    "hard_fail": True,
                    "timestamp_sec": 0.5,
                    "frame_index": 0,
                    "expected": "Back ingredients only",
                    "observed": "Front logo duplicated on back",
                    "root_cause_hypothesis": "180-degree rotation zone bleed",
                    "recommended_repair_level": "L5_HYBRID_COMPOSITE_OR_SPLIT",
                    "confidence": 0.96,
                }
            ],
        },
    )
    assert vlm_caught.passed is False
    assert vlm_caught.hard_fail_triggered is True
    assert vlm_caught.decision == AuditDecision.FAIL_HARD_GATE
    assert vlm_caught.composite_score <= 85.0


# ---------------------------------------------------------------------------
# 6. CLI `--fast`, `--allow-extra-providers`, `doctor --strict-base-stack` & Web UI `fast_mode`
# ---------------------------------------------------------------------------


def test_cli_fast_mode_policy_guards_and_web_fast_mode(
    synthetic_product_assets_dir: Path,
    sample_product_bible: ProductBible,
    tmp_path: Path,
) -> None:
    runner = CliRunner()
    script_file = tmp_path / "script.md"
    script_file.write_text(
        "## Shot 1: Hand Reveal (4s)\n"
        "Visual: Hand gently holds the FLOWFIELD LUMIERE bottle and rotates slightly under studio light.\n",
        encoding="utf-8",
    )
    bible_json = tmp_path / "product_bible.json"
    bible_json.write_text(
        json.dumps(sample_product_bible.model_dump(mode="json"), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # 1. Default `plan` routes to AutoDL u24 + Cangyuan GPT Image 2.6; `--fast` routes to u08!
    plan_std = tmp_path / "plan_std.json"
    res_std = runner.invoke(
        cli, ["plan", "--bible", str(bible_json), "--script", str(script_file), "--out", str(plan_std)]
    )
    assert res_std.exit_code == 0, res_std.output
    std_data = validate_json_file("shot_plan", plan_std)
    assert std_data["shots"][0]["provider"] == "autodl"
    assert std_data["shots"][0]["model"] == "minimax_h3_zm_u24"
    assert std_data["shots"][0]["keyframe_spec"]["keyframe_provider"] == "cangyuan"
    assert std_data["shots"][0]["keyframe_spec"]["keyframe_model"] == "gpt-image-2.6-sunburst"

    plan_fast = tmp_path / "plan_fast.json"
    res_fast = runner.invoke(
        cli,
        ["plan", "--bible", str(bible_json), "--script", str(script_file), "--fast", "--out", str(plan_fast)],
    )
    assert res_fast.exit_code == 0, res_fast.output
    fast_data = validate_json_file("shot_plan", plan_fast)
    assert fast_data["shots"][0]["provider"] == "autodl"
    assert fast_data["shots"][0]["model"] == "minimax_h3_zm_u08"
    assert fast_data["metadata"]["fast_mode"] is True

    # 2. CLI rejects hypihub and unauthorized extra providers cleanly
    res_hypi = runner.invoke(
        cli,
        ["plan", "--bible", str(bible_json), "--script", str(script_file), "--provider", "hypihub", "--out", str(tmp_path / "bad.json")],
    )
    assert res_hypi.exit_code != 0
    assert "hypihub" in res_hypi.output.lower()

    res_extra_blocked = runner.invoke(
        cli,
        ["plan", "--bible", str(bible_json), "--script", str(script_file), "--provider", "tokensfactory", "--out", str(tmp_path / "bad2.json")],
    )
    assert res_extra_blocked.exit_code != 0
    assert "allow-extra-providers" in res_extra_blocked.output.lower()

    # 3. `doctor --strict-base-stack --json` returns structured secret-free base_stack checks
    res_doc = runner.invoke(cli, ["doctor", "--json"])
    assert res_doc.exit_code == 0, res_doc.output
    doc_payload = json.loads(res_doc.output)
    assert doc_payload["base_stack"]["forbid_hypihub"] is True
    assert doc_payload["base_stack"]["hypihub_zero_routing_verified"] is True
    assert doc_payload["auto_routing"]["vlm"] == "agent_native"

    # 4. Web Studio `POST /api/runs` exposes `fast_mode` toggle & blocks `hypihub` / unauthorized extras (403)
    app = create_app(runs_dir=tmp_path / "web_runs")
    client = TestClient(app)
    assert 'id="inputFastMode"' in client.get("/").text

    front_bytes = (synthetic_product_assets_dir / "front.png").read_bytes()

    r_hypi = client.post(
        "/api/runs",
        files=[("files", ("front.png", front_bytes, "image/png"))],
        data={
            "brand": "FLOWFIELD",
            "product_name": "LUMIERE",
            "script_text": script_file.read_text(encoding="utf-8"),
            "provider": "hypihub",
            "dry_run": "true",
        },
    )
    assert r_hypi.status_code == 403

    r_fast_dry = client.post(
        "/api/runs",
        files=[("files", ("front.png", front_bytes, "image/png"))],
        data={
            "brand": "FLOWFIELD",
            "product_name": "LUMIERE",
            "script_text": script_file.read_text(encoding="utf-8"),
            "provider": "auto",
            "dry_run": "true",
            "fast_mode": "true",
        },
    )
    assert r_fast_dry.status_code == 200, r_fast_dry.text
    fast_detail = r_fast_dry.json()
    assert fast_detail["shot_plan"]["shots"][0]["provider"] == "autodl"
    assert fast_detail["shot_plan"]["shots"][0]["model"] == "minimax_h3_zm_u08"
    assert fast_detail["iteration_state"]["budget"]["spent_cny"] == 0.0


def test_cli_assemble_hypit_command_with_ffmpeg_fallback(
    sample_product_bible: ProductBible,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`consistency-harness assemble-hypit` builds a zero-HypiHub project & outputs valid MP4."""
    run_dir = tmp_path / "run_asm"
    shot_dir = run_dir / "shots" / "shot_01"
    shot_dir.mkdir(parents=True)
    clip_path = shot_dir / "shot_01_v1.mp4"
    MockProvider().generate_video(
        VideoGenRequest(
            prompt="Clean packshot",
            output_path=clip_path,
            duration_sec=1.5,
            resolution="480p",
            fps=12,
            product_bible=sample_product_bible,
        )
    )

    # Force deterministic FFmpeg fallback so unit test doesn't launch local Chrome
    monkeypatch.setattr("consistency_harness.config.HypitConfig.resolved_binary", property(lambda self: None))

    out_mp4 = run_dir / "final" / "hypit_assembled.mp4"
    runner = CliRunner()
    res = runner.invoke(
        cli,
        ["assemble-hypit", "--run-dir", str(run_dir), "--out", str(out_mp4)],
    )
    assert res.exit_code == 0, res.output
    assert "verified_no_hypihub=True" in res.output
    assert out_mp4.is_file()
    rt_json = run_dir / "assembly" / "hypit_project" / "hypit.runtime.json"
    assert rt_json.is_file()
    assert "hypihub" not in rt_json.read_text(encoding="utf-8").lower()
