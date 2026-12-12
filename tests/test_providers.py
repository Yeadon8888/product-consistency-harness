"""Comprehensive tests for Builder B (`providers/`):
- `ReceiptLedger`: allow_live_apis=False block, dry_run block, atomic JSON persistence,
  idempotency, submission_unknown anti-resubmission, budget cap enforcement, schema validity.
- `MockProvider`: real PNG & H.264 MP4 generation, product fidelity, deterministic defect
  injection (`logo_garble`, `color_shift`, `aspect_stretch`, `temporal_flicker`,
  `multi_defect`) & healing, and pixel/metadata-aware mock VLM auditing.
- `LocalCompositeProvider`: real FFmpeg/Pillow `static_packshot_motion` and L5
  `hybrid_composite` MP4 generation verified via `ffprobe`.
- Live adapters (`TokensFactoryProvider`, `YunwuProvider`, `BltcyVideoProvider` +
  `CloudflareR2AssetHost`, `MiniMaxCliProvider`): exact HTTP/subprocess serialization,
  >=20s poll enforcement, cross-origin auth-header stripping, `watermark=False` lock,
  and error handling using mocked transports (ZERO paid API calls!).
- `ProviderRegistry`: `"auto"` routing (`tokensfactory` primary + fallbacks) &
  secret-free `doctor()`.
"""

from __future__ import annotations

import base64
import json
import subprocess
from io import BytesIO
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
from PIL import Image
from pydantic import SecretStr

from consistency_harness.bible.extractor import (
    compute_foreground_aspect_ratio,
    extract_foreground_palette,
    hex_to_rgb,
    run_local_ocr,
    srgb_to_lab,
)
from consistency_harness.config import (
    BltcyConfig,
    BudgetExceededError,
    BudgetGuardConfig,
    HarnessConfig,
    HarnessPaths,
    LiveApiDisabledError,
    MiniMaxCliConfig,
    R2UploadConfig,
    TokensFactoryConfig,
    YunwuConfig,
)
from consistency_harness.models import (
    CameraMotion,
    DefectCategory,
    ProductBible,
    ProviderName,
    ReceiptStage,
    ReceiptState,
    RepairLevel,
    Severity,
    ShotStrategy,
    VlmProviderName,
)
from consistency_harness.providers import (
    AssetHost,
    BltcyVideoProvider,
    CloudflareR2AssetHost,
    DuplicateSubmissionError,
    ImageGenRequest,
    ImageProvider,
    LocalCompositeProvider,
    MiniMaxCliProvider,
    MockProvider,
    ProviderError,
    ProviderRegistry,
    ReceiptLedger,
    SubmissionUnknownError,
    TokensFactoryProvider,
    UnsupportedModelError,
    VideoGenRequest,
    VideoProvider,
    VLMAuditRequest,
    VLMProvider,
    YunwuProvider,
    build_bltcy_video_payload,
    build_tokensfactory_video_payload,
    build_yunwu_image_payload,
)
from consistency_harness.schema_utils import validate_model


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_config(
    tmp_path: Path,
    *,
    allow_live_apis: bool = False,
    dry_run: bool = False,
    allow_extra_providers: bool = True,
    max_total_spend_cny: float = 30.0,
    tf_key: str | None = "sk-test-30632f28b4",
    yunwu_key: str | None = "sk-test-466691a0c0",
    bltcy_key: str | None = "sk-test-9a852a0d14",
    r2_url: str | None = "https://upload.example.test",
    r2_key: str | None = "sk-test-a73be51849",
    mmx_configured: bool = False,
) -> HarnessConfig:
    mmx_bin = tmp_path / "fake_mmx"
    mmx_cfg = tmp_path / "mmx_config.json"
    if mmx_configured:
        mmx_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        mmx_cfg.write_text('{"region":"cn"}', encoding="utf-8")

    return HarnessConfig(
        paths=HarnessPaths.from_root(runs_dir=tmp_path / "runs"),
        allow_extra_providers=allow_extra_providers,
        budget=BudgetGuardConfig(
            max_total_spend_cny=max_total_spend_cny,
            allow_live_apis=allow_live_apis,
            dry_run=dry_run,
        ),
        tokensfactory=TokensFactoryConfig(
            base_url="https://tokensfactory.cc",
            api_key=SecretStr(tf_key) if tf_key else None,
            present_keys=["TOKENSFACTORY_API_KEY"] if tf_key else [],
        ),
        yunwu=YunwuConfig(
            base_url="https://yunwu.ai",
            api_key=SecretStr(yunwu_key) if yunwu_key else None,
            present_keys=["IMAGE_API_KEY"] if yunwu_key else [],
        ),
        bltcy=BltcyConfig(
            base_url="https://api.bltcy.ai",
            api_key=SecretStr(bltcy_key) if bltcy_key else None,
            present_keys=["VIDEO_API_KEY"] if bltcy_key else [],
        ),
        r2=R2UploadConfig(
            upload_api_url=r2_url,
            upload_api_key=SecretStr(r2_key) if r2_key else None,
            upload_prefix="test-harness",
            present_keys=["UPLOAD_API_URL", "UPLOAD_API_KEY"] if (r2_url and r2_key) else [],
        ),
        minimax_cli=MiniMaxCliConfig(
            binary_path=str(mmx_bin),
            config_path=mmx_cfg,
        ),
    )


def _tiny_png_bytes(color: tuple[int, int, int] = (27, 77, 62)) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (64, 64), color).save(buf, format="PNG")
    return buf.getvalue()


def _ffprobe_json(video_path: Path) -> dict[str, Any]:
    proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_streams",
            "-show_format",
            "-of",
            "json",
            str(video_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout)


# ---------------------------------------------------------------------------
# 1. ReceiptLedger, Live API Guard & Budget Tests
# ---------------------------------------------------------------------------


def test_receipt_ledger_blocks_live_apis_when_disabled(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path, allow_live_apis=False)
    ledger = ReceiptLedger(cfg, ledger_path=tmp_path / "receipts.json")

    for provider in (
        ProviderName.TOKENSFACTORY,
        ProviderName.YUNWU,
        ProviderName.BLTCY,
        ProviderName.MINIMAX_CLI,
    ):
        with pytest.raises(LiveApiDisabledError):
            ledger.pre_submit(
                provider=provider,
                model="test-model",
                stage=ReceiptStage.VIDEO,
                request_digest="a" * 64,
                estimated_cost_cny=1.0,
            )

    # Local providers remain allowed even with allow_live_apis=False
    rec, should_submit = ledger.pre_submit(
        provider=ProviderName.MOCK,
        model="mock-video-v1",
        stage=ReceiptStage.VIDEO,
        request_digest="b" * 64,
        estimated_cost_cny=0.0,
    )
    assert should_submit is True
    assert rec.state == "pending"

    # dry_run=True blocks paid providers even if allow_live_apis=True
    dry_cfg = _make_config(tmp_path, allow_live_apis=True, dry_run=True)
    dry_ledger = ReceiptLedger(dry_cfg)
    with pytest.raises(LiveApiDisabledError):
        dry_ledger.pre_submit(
            provider=ProviderName.TOKENSFACTORY,
            model="minimax-H3-first-last",
            stage=ReceiptStage.VIDEO,
            request_digest="c" * 64,
            estimated_cost_cny=0.65,
        )


def test_receipt_ledger_atomic_idempotency_unknown_and_budget(
    tmp_path: Path,
    sample_iteration_state,
) -> None:
    ledger_file = tmp_path / "ledger" / "receipts.json"
    cfg = _make_config(tmp_path, allow_live_apis=True, max_total_spend_cny=5.0)
    ledger = ReceiptLedger(cfg, ledger_path=ledger_file)

    # 1. Pre-submit writes atomic pending receipt immediately to disk
    rec, should_submit = ledger.pre_submit(
        provider=ProviderName.TOKENSFACTORY,
        model="minimax-H3-first-last",
        stage=ReceiptStage.VIDEO,
        request_digest="1" * 64,
        estimated_cost_cny=2.0,
        idempotency_key="shot_01_v1_h3_key",
        shot_id="shot_01",
        candidate_id="shot_01_v1",
    )
    assert should_submit is True
    assert rec.state == "pending"
    assert ledger_file.is_file()

    # Interrupted pending receipt MUST NEVER be silently resubmitted on reload
    reloaded = ReceiptLedger(cfg, ledger_path=ledger_file)
    with pytest.raises(SubmissionUnknownError):
        reloaded.pre_submit(
            provider=ProviderName.TOKENSFACTORY,
            model="minimax-H3-first-last",
            stage=ReceiptStage.VIDEO,
            request_digest="1" * 64,
            estimated_cost_cny=2.0,
            idempotency_key="shot_01_v1_h3_key",
        )

    # 2. Accepted receipt resumes cleanly without resubmitting
    reloaded.mark_accepted("shot_01_v1_h3_key", external_task_id="task_abc123")
    resumed, should_submit2 = reloaded.pre_submit(
        provider=ProviderName.TOKENSFACTORY,
        model="minimax-H3-first-last",
        stage=ReceiptStage.VIDEO,
        request_digest="1" * 64,
        estimated_cost_cny=2.0,
        idempotency_key="shot_01_v1_h3_key",
    )
    assert should_submit2 is False
    assert resumed.external_task_id == "task_abc123"

    # Conflicting request digest for the same idempotency_key raises DuplicateSubmissionError
    with pytest.raises(DuplicateSubmissionError):
        reloaded.pre_submit(
            provider=ProviderName.TOKENSFACTORY,
            model="minimax-H3-first-last",
            stage=ReceiptStage.VIDEO,
            request_digest="9" * 64,
            estimated_cost_cny=2.0,
            idempotency_key="shot_01_v1_h3_key",
        )

    # 3. Succeeded receipt returns idempotently and tracks spend
    reloaded.mark_succeeded(
        "shot_01_v1_h3_key",
        cost_cny=2.0,
        output_path=tmp_path / "shot_01_v1.mp4",
    )
    assert reloaded.spent_cny == pytest.approx(2.0)
    assert reloaded.remaining_cny == pytest.approx(3.0)

    # 4. submission_unknown receipt refuses resubmission AND counts conservatively toward budget
    rec2, _ = reloaded.pre_submit(
        provider=ProviderName.TOKENSFACTORY,
        model="minimax-H3-cinema",
        stage=ReceiptStage.VIDEO,
        request_digest="2" * 64,
        estimated_cost_cny=2.5,
        idempotency_key="shot_02_v1_unknown",
        shot_id="shot_02",
    )
    reloaded.mark_submission_unknown(rec2.idempotency_key, error_message="504 timeout")
    with pytest.raises(SubmissionUnknownError):
        reloaded.pre_submit(
            provider=ProviderName.TOKENSFACTORY,
            model="minimax-H3-cinema",
            stage=ReceiptStage.VIDEO,
            request_digest="2" * 64,
            estimated_cost_cny=2.5,
            idempotency_key="shot_02_v1_unknown",
        )

    # Remaining budget is now 5.0 - 2.0 - 2.5 = 0.5 -> requesting 1.0 MUST raise BudgetExceededError
    with pytest.raises(BudgetExceededError):
        reloaded.pre_submit(
            provider=ProviderName.TOKENSFACTORY,
            model="minimax-H3-fast",
            stage=ReceiptStage.VIDEO,
            request_digest="3" * 64,
            estimated_cost_cny=1.0,
            idempotency_key="shot_03_v1_overbudget",
        )

    # Converted ProviderReceipt objects validate cleanly inside IterationState JSON Schema
    provider_receipts = reloaded.to_provider_receipts()
    assert len(provider_receipts) == 2
    assert provider_receipts[0].state == ReceiptState.COMPLETED
    assert provider_receipts[1].state == ReceiptState.SUBMISSION_UNKNOWN
    state = sample_iteration_state.model_copy(update={"receipts": provider_receipts})
    validate_model(state, schema_name="iteration_state")


# ---------------------------------------------------------------------------
# 2. MockProvider Real PNG / MP4 Generation, Defect Injection & Healing
# ---------------------------------------------------------------------------


def test_mock_provider_protocols_and_clean_product_fidelity(
    sample_product_bible: ProductBible,
    tmp_path: Path,
) -> None:
    mock = MockProvider(defect_scenario="none")
    assert isinstance(mock, ImageProvider)
    assert isinstance(mock, VideoProvider)
    assert isinstance(mock, VLMProvider)

    # 1. Clean PNG keyframe
    kf_path = tmp_path / "shot_01_start.png"
    kf_res = mock.generate_keyframe(
        ImageGenRequest(
            prompt="Hero front packshot",
            output_path=kf_path,
            aspect_ratio="9:16",
            resolution="768p",
            product_bible=sample_product_bible,
            shot_id="shot_01",
            attempt_number=1,
        )
    )
    assert kf_res.image_path.is_file()
    assert kf_res.cost_cny == 0.0
    assert (kf_res.width, kf_res.height) == (768, 1366)

    # Verify real color palette & silhouette aspect ratio match ProductBible closely!
    obs_ar = compute_foreground_aspect_ratio(kf_path)
    expected_ar = sample_product_bible.invariants.geometry.canonical_aspect_ratios.front
    assert expected_ar is not None
    assert abs(obs_ar - expected_ar) / expected_ar < 0.05

    obs_palette = extract_foreground_palette(kf_path, max_colors=3)
    expected_body_rgb = hex_to_rgb(sample_product_bible.invariants.color_palette[0].hex)
    obs_body_rgb = hex_to_rgb(obs_palette[0].hex)
    lab_dist = float(np.linalg.norm(srgb_to_lab(expected_body_rgb) - srgb_to_lab(obs_body_rgb)))
    assert lab_dist < 2.0

    # Real local OCR reads exact brand text
    engine, detections = run_local_ocr(kf_path)
    joined_ocr = " ".join(d.text for d in detections).upper()
    if engine.value != "none":
        assert "FLOWFIELD" in joined_ocr

    # 2. Clean H.264 MP4 video verified via ffprobe
    vid_path = tmp_path / "shot_01_v1.mp4"
    vid_res = mock.generate_video(
        VideoGenRequest(
            prompt="Smooth micro push packshot",
            output_path=vid_path,
            duration_sec=2.0,
            aspect_ratio="9:16",
            resolution="480p",
            fps=12,
            camera_motion=CameraMotion.MICRO_PUSH,
            motion_amplitude=0.25,
            product_bible=sample_product_bible,
            shot_id="shot_01",
            attempt_number=1,
        )
    )
    assert vid_res.video_path.is_file()
    probe = _ffprobe_json(vid_path)
    vstream = next(s for s in probe["streams"] if s["codec_type"] == "video")
    assert vstream["codec_name"] == "h264"
    assert vstream["pix_fmt"] == "yuv420p"
    assert int(vstream["width"]) == 480
    assert float(probe["format"]["duration"]) >= 1.8

    # 3. Mock VLM passes clean artifact with >= 99.5% scores and 0 defects
    audit = mock.audit_visual(
        VLMAuditRequest(
            prompt="Verify all invariants",
            candidate_image_paths=[kf_path],
            video_path=vid_path,
            product_bible=sample_product_bible,
            shot_id="shot_01",
        )
    )
    assert audit.provider == VlmProviderName.MOCK
    assert audit.defects == []
    assert min(audit.dimension_scores.values()) >= 99.5


@pytest.mark.parametrize(
    "scenario,expected_cat,heal_level",
    [
        ("logo_garble", DefectCategory.LOGO_GARBLE, RepairLevel.L2_KEYFRAME_REANCHOR),
        ("color_shift", DefectCategory.COLOR_SHIFT, RepairLevel.L1_PROMPT_PATCH),
        ("aspect_stretch", DefectCategory.ASPECT_DISTORTION, RepairLevel.L3_TEMPORAL_ANCHOR_TIGHTEN),
        ("temporal_flicker", DefectCategory.TEMPORAL_FLICKER, RepairLevel.L3_TEMPORAL_ANCHOR_TIGHTEN),
    ],
)
def test_mock_provider_defect_injection_and_healing(
    sample_product_bible: ProductBible,
    tmp_path: Path,
    scenario: str,
    expected_cat: DefectCategory,
    heal_level: RepairLevel,
) -> None:
    mock = MockProvider(
        defect_scenario=scenario,
        include_watermark=(scenario == "logo_garble"),
    )

    # Attempt 1 (unrepaired): injects configured defect
    v1_path = tmp_path / f"{scenario}_v1.mp4"
    v1 = mock.generate_video(
        VideoGenRequest(
            prompt="Standard product reveal",
            output_path=v1_path,
            duration_sec=1.5,
            resolution="480p",
            fps=12,
            product_bible=sample_product_bible,
            shot_id="shot_01",
            attempt_number=1,
        )
    )
    assert v1.metadata["active_defect"] == scenario
    assert v1.metadata["healed"] is False

    audit_v1 = mock.audit_visual(
        VLMAuditRequest(
            prompt="Audit v1",
            video_path=v1_path,
            product_bible=sample_product_bible,
            shot_id="shot_01",
        )
    )
    cats = {d.category for d in audit_v1.defects}
    assert expected_cat in cats
    assert any(d.severity == Severity.CRITICAL and d.hard_fail for d in audit_v1.defects)
    if scenario == "logo_garble":
        assert "FL0WFI3LD" in v1.metadata["rendered_texts"]
        assert v1.metadata["watermark_text"] == "AI DEMO"
        assert DefectCategory.FORBIDDEN_TEXT in cats

    # Attempt 2 (repaired via repair_level): deterministically heals to >= 99.5%!
    v2_path = tmp_path / f"{scenario}_v2.mp4"
    v2 = mock.generate_video(
        VideoGenRequest(
            prompt="Standard product reveal",
            output_path=v2_path,
            duration_sec=1.5,
            resolution="480p",
            fps=12,
            product_bible=sample_product_bible,
            shot_id="shot_01",
            attempt_number=2,
            repair_level=heal_level,
        )
    )
    assert v2.metadata["active_defect"] == "none"
    assert v2.metadata["healed"] is True

    audit_v2 = mock.audit_visual(
        VLMAuditRequest(
            prompt="Audit v2",
            video_path=v2_path,
            product_bible=sample_product_bible,
            shot_id="shot_01",
        )
    )
    assert audit_v2.defects == []
    assert min(audit_v2.dimension_scores.values()) >= 99.5


def test_mock_provider_direct_pixel_audit_without_sidecar(
    sample_product_bible: ProductBible,
    tmp_path: Path,
) -> None:
    """Mock VLM inspects real pixels even if sidecar metadata is deleted."""
    mock = MockProvider(defect_scenario="color_shift")
    img_path = tmp_path / "shifted.png"
    mock.generate_keyframe(
        ImageGenRequest(
            prompt="Product shot",
            output_path=img_path,
            resolution="480p",
            product_bible=sample_product_bible,
            attempt_number=1,
        )
    )
    # Remove sidecar and use a fresh MockProvider instance (empty in-memory registry!)
    sidecar = img_path.parent / f".{img_path.name}.mock_meta.json"
    if sidecar.exists():
        sidecar.unlink()

    fresh_vlm = MockProvider(defect_scenario="none")
    audit = fresh_vlm.audit_visual(
        VLMAuditRequest(
            prompt="Check color directly from pixels",
            candidate_image_paths=[img_path],
            product_bible=sample_product_bible,
        )
    )
    assert any(d.category == DefectCategory.COLOR_SHIFT for d in audit.defects)

    # Also verify aspect_stretch exceeds >25% distortion on actual rendered foreground pixels
    stretch_mock = MockProvider(defect_scenario="aspect_stretch")
    stretched_path = tmp_path / "stretched.png"
    stretch_mock.generate_keyframe(
        ImageGenRequest(
            prompt="Product shot",
            output_path=stretched_path,
            resolution="480p",
            product_bible=sample_product_bible,
            attempt_number=1,
        )
    )
    obs_ar = compute_foreground_aspect_ratio(stretched_path)
    expected_ar = sample_product_bible.invariants.geometry.canonical_aspect_ratios.front
    assert expected_ar is not None
    assert abs(obs_ar - expected_ar) / expected_ar > 0.25


# ---------------------------------------------------------------------------
# 3. LocalCompositeProvider Real FFmpeg/Pillow MP4 Tests
# ---------------------------------------------------------------------------


def test_local_composite_static_packshot_and_hybrid_l5(
    sample_product_bible: ProductBible,
    tmp_path: Path,
) -> None:
    provider = LocalCompositeProvider()
    assert isinstance(provider, VideoProvider)
    assert isinstance(provider, ImageProvider)

    # 1. static_packshot_motion from canonical front hero
    packshot_mp4 = tmp_path / "packshot.mp4"
    res1 = provider.generate_video(
        VideoGenRequest(
            prompt="Static packshot micro push",
            output_path=packshot_mp4,
            strategy=ShotStrategy.STATIC_PACKSHOT_MOTION,
            duration_sec=2.0,
            aspect_ratio="9:16",
            resolution="480p",
            fps=12,
            camera_motion=CameraMotion.MICRO_PUSH,
            motion_amplitude=0.2,
            product_bible=sample_product_bible,
        )
    )
    assert res1.video_path.is_file()
    assert res1.cost_cny == 0.0
    assert res1.provider == ProviderName.LOCAL_COMPOSITE
    probe1 = _ffprobe_json(packshot_mp4)
    v1 = next(s for s in probe1["streams"] if s["codec_type"] == "video")
    assert v1["codec_name"] == "h264"
    assert int(v1["width"]) == 480
    assert float(probe1["format"]["duration"]) >= 1.8

    # 2. L5 hybrid_composite with alpha_cutout.png over custom backdrop
    backdrop_path = tmp_path / "marble_backdrop.png"
    Image.new("RGB", (768, 1344), (238, 240, 244)).save(backdrop_path, format="PNG")
    hybrid_mp4 = tmp_path / "hybrid_l5.mp4"
    res2 = provider.generate_video(
        VideoGenRequest(
            prompt="L5 hybrid alpha composite",
            output_path=hybrid_mp4,
            strategy=ShotStrategy.HYBRID_COMPOSITE,
            duration_sec=1.5,
            aspect_ratio="9:16",
            resolution="480p",
            fps=12,
            camera_motion=CameraMotion.SLOW_PAN,
            motion_amplitude=0.35,
            background_image_path=backdrop_path,
            product_bible=sample_product_bible,
        )
    )
    assert res2.video_path.is_file()
    assert res2.metadata["strategy"] == ShotStrategy.HYBRID_COMPOSITE.value
    probe2 = _ffprobe_json(hybrid_mp4)
    v2 = next(s for s in probe2["streams"] if s["codec_type"] == "video")
    assert v2["codec_name"] == "h264"
    assert float(probe2["format"]["duration"]) >= 1.3


# ---------------------------------------------------------------------------
# 4. Mocked HTTP / Subprocess Tests for Live Adapters (ZERO Real Paid Calls)
# ---------------------------------------------------------------------------


def test_tokensfactory_payload_contracts_and_withdrawn_block(tmp_path: Path) -> None:
    img1 = tmp_path / "f1.png"
    img2 = tmp_path / "f2.png"
    img1.write_bytes(_tiny_png_bytes())
    img2.write_bytes(_tiny_png_bytes((212, 175, 55)))

    # Withdrawn model rejected immediately
    with pytest.raises(UnsupportedModelError):
        build_tokensfactory_video_payload(
            VideoGenRequest(prompt="test", output_path=tmp_path / "o.mp4", model="veo-3-1")
        )

    # minimax-H3-first-last contract
    fl_payload = build_tokensfactory_video_payload(
        VideoGenRequest(
            prompt="Connect frames smoothly",
            output_path=tmp_path / "fl.mp4",
            model="minimax-H3-first-last",
            duration_sec=5,
            resolution="768p",
            aspect_ratio="9:16",
            first_frame_path=img1,
            last_frame_path=img2,
            seed=42,
        )
    )
    assert fl_payload["resolution"] == "768p竖"
    assert fl_payload["first_frame"].startswith("data:image/png;base64,")
    assert fl_payload["last_frame"].startswith("data:image/png;base64,")
    assert "images" not in fl_payload
    assert fl_payload["seed"] == 42

    # seed=0 rejected for H3-first-last, preserved for H3-cinema
    with pytest.raises(ValueError, match="seed"):
        build_tokensfactory_video_payload(
            VideoGenRequest(
                prompt="test",
                output_path=tmp_path / "fl.mp4",
                model="minimax-H3-first-last",
                first_frame_path=img1,
                last_frame_path=img2,
                seed=0,
            )
        )
    cin_payload = build_tokensfactory_video_payload(
        VideoGenRequest(
            prompt="Orbit shot",
            output_path=tmp_path / "cin.mp4",
            model="minimax-H3-cinema",
            duration_sec=5,
            resolution="960p",
            aspect_ratio="9:16",
            reference_image_paths=[img1, img2],
            seed=0,
        )
    )
    assert cin_payload["resolution"] == "960p"
    assert cin_payload["seed"] == 0
    assert len(cin_payload["images"]) == 2


def test_tokensfactory_mock_transport_video_image_and_vlm(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path, allow_live_apis=True, max_total_spend_cny=50.0)
    ledger = ReceiptLedger(cfg, ledger_path=tmp_path / "tf_receipts.json")

    img1 = tmp_path / "first.png"
    img2 = tmp_path / "last.png"
    img1.write_bytes(_tiny_png_bytes())
    img2.write_bytes(_tiny_png_bytes((212, 175, 55)))

    poll_calls = 0
    captured_requests: list[httpx.Request] = []
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal poll_calls
        captured_requests.append(request)
        url = str(request.url)

        if request.method == "POST" and url.endswith("/v1/videos"):
            body = json.loads(request.content.decode("utf-8"))
            assert body["model"] == "minimax-H3-first-last"
            assert body["resolution"] == "768p竖"
            return httpx.Response(202, json={"task_id": "tf_task_001", "status": "queued"})

        if request.method == "GET" and url.endswith("/v1/videos/tf_task_001"):
            poll_calls += 1
            if poll_calls == 1:
                return httpx.Response(200, json={"task_id": "tf_task_001", "status": "running", "progress": 50})
            return httpx.Response(
                200,
                json={
                    "task_id": "tf_task_001",
                    "status": "completed",
                    "video_url": "https://cdn.thirdparty.test/result.mp4",
                },
            )

        if request.method == "GET" and url == "https://cdn.thirdparty.test/result.mp4":
            # CRITICAL SECURITY CHECK: Bearer token MUST NOT be forwarded to third-party host!
            assert "authorization" not in {k.lower() for k in request.headers.keys()}
            return httpx.Response(200, content=b"\x00\x00\x00\x18ftypmp42FAKEVIDEO")

        if request.method == "POST" and url.endswith("/v1/images/generations"):
            return httpx.Response(
                200,
                json={"data": [{"b64_json": base64.b64encode(_tiny_png_bytes()).decode("ascii")}]},
            )

        if request.method == "POST" and url.endswith("/v1/chat/completions"):
            body = json.loads(request.content.decode("utf-8"))
            parts = body["messages"][0]["content"]
            vid_parts = [p for p in parts if p.get("type") == "video_url"]
            assert len(vid_parts) == 1
            # Must be a string value (NOT dict), per TokensFactory api.md!
            assert isinstance(vid_parts[0]["video_url"], str)
            assert vid_parts[0]["video_url"].startswith("data:video/mp4;base64,")
            vlm_json = json.dumps(
                {
                    "summary": "Clean match",
                    "dimension_scores": {
                        "brand_logo_text": 99.5,
                        "geometry_silhouette": 99.5,
                        "color_material": 99.5,
                        "detail_zone_ownership": 99.5,
                        "temporal_stability": 99.5,
                    },
                    "defects": [],
                }
            )
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {"content": f"```json\n{vlm_json}\n```"},
                        }
                    ]
                },
            )

        raise AssertionError(f"Unexpected request: {request.method} {url}")

    provider = TokensFactoryProvider(
        cfg,
        ledger=ledger,
        transport=httpx.MockTransport(handler),
        sleep_fn=sleeps.append,
    )

    # 1. Async video generation + >=20s poll + safe CDN download
    out_mp4 = tmp_path / "tf_out.mp4"
    vres = provider.generate_video(
        VideoGenRequest(
            prompt="Smooth push",
            output_path=out_mp4,
            model="minimax-H3-first-last",
            duration_sec=5,
            resolution="768p",
            aspect_ratio="9:16",
            first_frame_path=img1,
            last_frame_path=img2,
            idempotency_key="tf_vid_idem_001",
            shot_id="shot_01",
        )
    )
    assert out_mp4.is_file()
    assert vres.external_task_id == "tf_task_001"
    assert vres.cost_cny == pytest.approx(0.65)
    assert sleeps and all(s >= 20.0 for s in sleeps)

    # 2. Sync image generation
    out_png = tmp_path / "tf_kf.png"
    ires = provider.generate_keyframe(
        ImageGenRequest(
            prompt="Studio bottle",
            output_path=out_png,
            model="nano-banana-2.1",
            idempotency_key="tf_img_idem_001",
        )
    )
    assert out_png.is_file()
    assert (ires.width, ires.height) == (64, 64)
    assert ires.cost_cny == pytest.approx(0.30)

    # 3. Multimodal VLM audit (inline MP4 + image)
    ares = provider.audit_visual(
        VLMAuditRequest(
            prompt="Audit side-by-side",
            reference_image_paths=[img1],
            video_path=out_mp4,
            model="gemini-3.8-flash",
            idempotency_key="tf_vlm_idem_001",
        )
    )
    assert ares.provider == VlmProviderName.TOKENSFACTORY
    assert ares.dimension_scores["brand_logo_text"] == 99.5
    assert ares.defects == []

    # 4. Low text-only variant rejected for VLM media audit
    with pytest.raises(UnsupportedModelError):
        provider.audit_visual(
            VLMAuditRequest(
                prompt="Audit",
                candidate_image_paths=[img1],
                model="gemini-3.8-flash-low",
            )
        )


def test_yunwu_mock_transport_multiref_image_and_thinking_vlm(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path, allow_live_apis=True)
    refs = []
    for i in range(3):
        p = tmp_path / f"ref_{i}.png"
        p.write_bytes(_tiny_png_bytes())
        refs.append(p)

    # Reject >14 references cleanly
    with pytest.raises(ValueError, match="14"):
        build_yunwu_image_payload(
            ImageGenRequest(
                prompt="Too many refs",
                output_path=tmp_path / "out.png",
                reference_image_paths=refs * 5,  # 15 refs
            )
        )

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "gemini-3.1-flash-image-preview:generateContent" in url:
            body = json.loads(request.content.decode("utf-8"))
            parts = body["contents"][0]["parts"]
            assert len(parts) == 4  # 3 inlineData + 1 text
            assert body["generationConfig"]["imageConfig"]["imageSize"] == "2K"
            return httpx.Response(
                200,
                json={
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {
                                        "inlineData": {
                                            "mimeType": "image/png",
                                            "data": base64.b64encode(_tiny_png_bytes()).decode("ascii"),
                                        }
                                    }
                                ]
                            }
                        }
                    ]
                },
            )
        if "gemini-3.1-pro-preview:generateContent" in url:
            return httpx.Response(
                200,
                json={
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {"thought": True, "text": "Internal chain-of-thought..."},
                                    {
                                        "thought": False,
                                        "text": json.dumps(
                                            {
                                                "summary": "Logo matches reference.",
                                                "dimension_scores": {"brand_logo_text": 99.8},
                                                "defects": [],
                                            }
                                        ),
                                    },
                                ]
                            }
                        }
                    ]
                },
            )
        raise AssertionError(f"Unexpected Yunwu URL: {url}")

    provider = YunwuProvider(cfg, transport=httpx.MockTransport(handler))
    kf_out = tmp_path / "yw_kf.png"
    res = provider.generate_keyframe(
        ImageGenRequest(
            prompt="2K hero packshot",
            output_path=kf_out,
            reference_image_paths=refs,
            aspect_ratio="9:16",
            resolution="2K",
        )
    )
    assert kf_out.is_file()
    assert res.metadata["ref_count"] == 3

    vlm_res = provider.audit_visual(
        VLMAuditRequest(
            prompt="Check consistency",
            reference_image_paths=[refs[0]],
            candidate_image_paths=[kf_out],
        )
    )
    assert vlm_res.provider == VlmProviderName.YUNWU
    assert "Logo matches" in vlm_res.summary
    assert vlm_res.dimension_scores["brand_logo_text"] == 99.8


def test_bltcy_and_r2_watermark_false_and_cleanup(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path, allow_live_apis=True)
    ref_img = tmp_path / "front.png"
    ref_img.write_bytes(_tiny_png_bytes())

    # Payload builder ALWAYS forces watermark=False
    payload = build_bltcy_video_payload(
        VideoGenRequest(
            prompt="Product orbit",
            output_path=tmp_path / "b.mp4",
            watermark=True,  # must be overridden to False!
        ),
        ["https://r2.example.test/front.png"],
    )
    assert payload["watermark"] is False

    upload_count = 0
    delete_called = False
    poll_count = 0
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal upload_count, delete_called, poll_count
        url = str(request.url)

        if request.method == "POST" and "upload.example.test/upload" in url:
            upload_count += 1
            assert request.headers.get("X-Upload-Key") == "sk-test-a73be51849"
            return httpx.Response(200, json={"url": "https://cdn.r2.test/front.png"})

        if request.method == "DELETE" and "upload.example.test/upload" in url:
            delete_called = True
            return httpx.Response(200, json={"deleted": True})

        if request.method == "POST" and url.endswith("/v2/videos/generations"):
            body = json.loads(request.content.decode("utf-8"))
            assert body["watermark"] is False
            assert body["images"] == ["https://cdn.r2.test/front.png"]
            return httpx.Response(200, json={"task_id": "blt_task_99", "status": "NOT_START"})

        if request.method == "GET" and url.endswith("/v2/videos/generations/blt_task_99"):
            poll_count += 1
            if poll_count == 1:
                return httpx.Response(200, json={"status": "IN_PROGRESS", "progress": "50%"})
            return httpx.Response(
                200,
                json={"status": "SUCCESS", "data": {"output": "https://oss.thirdparty.test/vid.mp4"}},
            )

        if request.method == "GET" and url == "https://oss.thirdparty.test/vid.mp4":
            assert "authorization" not in {k.lower() for k in request.headers.keys()}
            return httpx.Response(200, content=b"\x00\x00\x00\x18ftypmp42BLTCY")

        raise AssertionError(f"Unexpected request: {request.method} {url}")

    transport = httpx.MockTransport(handler)
    r2_host = CloudflareR2AssetHost(cfg, transport=transport)
    assert isinstance(r2_host, AssetHost)

    provider = BltcyVideoProvider(
        cfg,
        asset_host=r2_host,
        transport=transport,
        sleep_fn=sleeps.append,
        cleanup_after_download=True,
    )
    out_mp4 = tmp_path / "bltcy_out.mp4"
    res = provider.generate_video(
        VideoGenRequest(
            prompt="Orbit shot",
            output_path=out_mp4,
            model="veo3.1-components",
            duration_sec=5,
            reference_image_paths=[ref_img],
            watermark=True,  # still forced False
        )
    )
    assert out_mp4.is_file()
    assert res.external_task_id == "blt_task_99"
    assert res.metadata["watermark"] is False
    assert upload_count == 1
    assert delete_called is True
    assert sleeps and all(s >= 20.0 for s in sleeps)


def test_minimax_cli_subprocess_wrapper(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path, allow_live_apis=True, mmx_configured=True)
    calls: list[list[str]] = []
    sleeps: list[float] = []
    out_mp4 = tmp_path / "mmx_out.mp4"
    ref_img = tmp_path / "first.png"
    ref_img.write_bytes(_tiny_png_bytes())

    def fake_runner(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append(cmd)
        if cmd[1:3] == ["video", "generate"]:
            assert "--async" in cmd
            assert "--non-interactive" in cmd
            return subprocess.CompletedProcess(cmd, 0, stdout='{"taskId": "mmx_t1"}', stderr="")
        if cmd[1:4] == ["video", "task", "get"]:
            return subprocess.CompletedProcess(
                cmd, 0, stdout='{"status": "Success", "fileId": "mmx_f1"}', stderr=""
            )
        if cmd[1:3] == ["video", "download"]:
            out_idx = cmd.index("--out") + 1
            Path(cmd[out_idx]).write_bytes(b"\x00\x00\x00\x18ftypmp42MMX")
            return subprocess.CompletedProcess(cmd, 0, stdout=cmd[out_idx], stderr="")
        if cmd[1:3] == ["vision", "describe"]:
            payload = json.dumps(
                {"summary": "Looks accurate", "dimension_scores": {"brand_logo_text": 99.2}, "defects": []}
            )
            return subprocess.CompletedProcess(
                cmd, 0, stdout=json.dumps({"content": payload}), stderr=""
            )
        raise AssertionError(f"Unexpected mmx command: {cmd}")

    provider = MiniMaxCliProvider(cfg, runner=fake_runner, sleep_fn=sleeps.append)
    res = provider.generate_video(
        VideoGenRequest(
            prompt="Gentle pan",
            output_path=out_mp4,
            first_frame_path=ref_img,
            duration_sec=4.0,
        )
    )
    assert out_mp4.is_file()
    assert res.external_task_id == "mmx_t1"
    assert len(calls) == 3

    vlm_res = provider.audit_visual(
        VLMAuditRequest(prompt="Inspect image", candidate_image_paths=[ref_img])
    )
    assert vlm_res.provider == VlmProviderName.MINIMAX_CLI
    assert vlm_res.dimension_scores["brand_logo_text"] == 99.2


# ---------------------------------------------------------------------------
# 5. ProviderRegistry Auto Routing & Secret-Free Doctor Tests
# ---------------------------------------------------------------------------


def test_registry_auto_routing_and_secret_free_doctor(tmp_path: Path) -> None:
    # 1. With TokensFactory + Yunwu + BLTCY configured, "auto" MUST default to tokensfactory!
    cfg_all = _make_config(tmp_path)
    reg_all = ProviderRegistry(cfg_all)
    assert reg_all.resolve_provider_name("image", "auto") == "tokensfactory"
    assert reg_all.resolve_provider_name("video", "auto") == "tokensfactory"
    assert reg_all.resolve_provider_name("vlm", "auto") == "tokensfactory"
    assert isinstance(reg_all.get_image_provider("auto"), TokensFactoryProvider)
    assert isinstance(reg_all.get_video_provider("auto"), TokensFactoryProvider)
    assert isinstance(reg_all.get_vlm_provider("auto"), TokensFactoryProvider)
    assert isinstance(reg_all.get_video_provider("mock"), MockProvider)
    assert isinstance(reg_all.get_video_provider("local_composite"), LocalCompositeProvider)

    # 2. Fallback when TokensFactory is absent -> BLTCY for video, Yunwu for image/VLM
    cfg_fb = _make_config(tmp_path, tf_key=None, bltcy_key="sk-blt-only", yunwu_key="sk-yw-only")
    reg_fb = ProviderRegistry(cfg_fb)
    assert reg_fb.resolve_provider_name("video", "auto") == "bltcy"
    assert reg_fb.resolve_provider_name("image", "auto") == "yunwu"
    assert reg_fb.resolve_provider_name("vlm", "auto") == "yunwu"

    # 3. Fallback when NO live keys configured -> local_composite for image/video, agent_native for VLM
    cfg_offline = _make_config(
        tmp_path, tf_key=None, yunwu_key=None, bltcy_key=None, r2_url=None, r2_key=None, mmx_configured=False
    )
    reg_offline = ProviderRegistry(cfg_offline)
    assert reg_offline.resolve_provider_name("video", "auto") == "local_composite"
    assert reg_offline.resolve_provider_name("vlm", "auto") == "agent_native"

    # 4. doctor() reports host readiness and NEVER leaks any secret value!
    report = reg_all.doctor()
    assert report["ready_for_offline"] is True
    assert report["binaries"]["ffmpeg"]["available"] is True
    assert report["binaries"]["ffprobe"]["available"] is True
    assert report["auto_routing"]["video"] == "tokensfactory"
    assert report["budget_guard"]["allow_live_apis"] is False

    serialized = json.dumps(report)
    for canary in (
        "sk-test-30632f28b4",
        "sk-test-466691a0c0",
        "sk-test-9a852a0d14",
        "sk-test-a73be51849",
    ):
        assert canary not in serialized


# ---------------------------------------------------------------------------
# 6. Additional Edge Cases: Post-H264 Fidelity, Resume, Redirects, Redaction
# ---------------------------------------------------------------------------


def _extract_single_frame(video_path: Path, out_png: Path) -> Path:
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(video_path),
            "-frames:v",
            "1",
            str(out_png),
        ],
        check=True,
    )
    return out_png


def test_mock_provider_prompt_patch_multi_defect_and_h264_fidelity(
    sample_product_bible: ProductBible,
    tmp_path: Path,
) -> None:
    # 1. Prompt patch heals attempt 1 logo_garble cleanly
    mock_lg = MockProvider(defect_scenario="logo_garble")
    healed_kf = tmp_path / "healed_prompt_patch.png"
    res = mock_lg.generate_keyframe(
        ImageGenRequest(
            prompt="[REPAIR_PATCH] Lock exact spelling FLOWFIELD LUMIERE",
            output_path=healed_kf,
            resolution="480p",
            product_bible=sample_product_bible,
            attempt_number=1,
        )
    )
    assert res.metadata["active_defect"] == "none"
    assert res.metadata["healed"] is True

    # 2. multi_defect heals progressively across L1 -> L2
    mock_multi = MockProvider(defect_scenario="multi_defect")
    m1 = tmp_path / "multi_v1.png"
    mock_multi.generate_keyframe(
        ImageGenRequest(prompt="Shot", output_path=m1, resolution="480p", product_bible=sample_product_bible, attempt_number=1)
    )
    a1 = mock_multi.audit_visual(VLMAuditRequest(prompt="audit", candidate_image_paths=[m1], product_bible=sample_product_bible))
    cats1 = {d.category for d in a1.defects}
    assert DefectCategory.LOGO_GARBLE in cats1 and DefectCategory.COLOR_SHIFT in cats1

    m2 = tmp_path / "multi_v2.png"
    mock_multi.generate_keyframe(
        ImageGenRequest(
            prompt="Shot",
            output_path=m2,
            resolution="480p",
            product_bible=sample_product_bible,
            attempt_number=2,
            repair_level=RepairLevel.L1_PROMPT_PATCH,
        )
    )
    a2 = mock_multi.audit_visual(VLMAuditRequest(prompt="audit", candidate_image_paths=[m2], product_bible=sample_product_bible))
    cats2 = {d.category for d in a2.defects}
    assert DefectCategory.LOGO_GARBLE in cats2 and DefectCategory.COLOR_SHIFT not in cats2

    m3 = tmp_path / "multi_v3.png"
    mock_multi.generate_keyframe(
        ImageGenRequest(
            prompt="Shot",
            output_path=m3,
            resolution="480p",
            product_bible=sample_product_bible,
            attempt_number=3,
            repair_level=RepairLevel.L2_KEYFRAME_REANCHOR,
        )
    )
    a3 = mock_multi.audit_visual(VLMAuditRequest(prompt="audit", candidate_image_paths=[m3], product_bible=sample_product_bible))
    assert a3.defects == []

    # 3. Clean MP4 frame extracted after H.264 encoding preserves exact color & geometry
    clean_mp4 = tmp_path / "clean_check.mp4"
    MockProvider(defect_scenario="none").generate_video(
        VideoGenRequest(
            prompt="Clean hero packshot",
            output_path=clean_mp4,
            duration_sec=1.5,
            resolution="480p",
            fps=12,
            product_bible=sample_product_bible,
        )
    )
    extracted = _extract_single_frame(clean_mp4, tmp_path / "clean_frame0.png")
    obs_ar = compute_foreground_aspect_ratio(extracted)
    expected_ar = sample_product_bible.invariants.geometry.canonical_aspect_ratios.front
    assert expected_ar is not None
    assert abs(obs_ar - expected_ar) / expected_ar < 0.05

    obs_palette = extract_foreground_palette(extracted, max_colors=3)
    expected_body = hex_to_rgb(sample_product_bible.invariants.color_palette[0].hex)
    obs_body = hex_to_rgb(obs_palette[0].hex)
    assert float(np.linalg.norm(srgb_to_lab(expected_body) - srgb_to_lab(obs_body))) < 3.0


def test_local_composite_keyframe_and_post_encode_fidelity(
    sample_product_bible: ProductBible,
    tmp_path: Path,
) -> None:
    lc = LocalCompositeProvider()
    kf_out = tmp_path / "lc_kf.png"
    kf = lc.generate_keyframe(
        ImageGenRequest(
            prompt="Canonical studio keyframe",
            output_path=kf_out,
            aspect_ratio="9:16",
            resolution="480p",
            product_bible=sample_product_bible,
        )
    )
    assert kf.image_path.is_file()
    assert kf.cost_cny == 0.0

    mp4_out = tmp_path / "lc_packshot.mp4"
    lc.generate_video(
        VideoGenRequest(
            prompt="Packshot push",
            output_path=mp4_out,
            strategy=ShotStrategy.STATIC_PACKSHOT_MOTION,
            duration_sec=1.5,
            resolution="480p",
            fps=12,
            product_bible=sample_product_bible,
        )
    )
    frame0 = _extract_single_frame(mp4_out, tmp_path / "lc_frame0.png")
    obs_palette = extract_foreground_palette(frame0, max_colors=3)
    expected_body = hex_to_rgb(sample_product_bible.invariants.color_palette[0].hex)
    obs_body = hex_to_rgb(obs_palette[0].hex)
    assert float(np.linalg.norm(srgb_to_lab(expected_body) - srgb_to_lab(obs_body))) < 3.5


def test_tokensfactory_submission_unknown_resume_edit_and_redirect_security(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path, allow_live_apis=True, max_total_spend_cny=50.0)
    ledger = ReceiptLedger(cfg, ledger_path=tmp_path / "tf_edge.json")
    img1 = tmp_path / "a.png"
    img2 = tmp_path / "b.png"
    img1.write_bytes(_tiny_png_bytes())
    img2.write_bytes(_tiny_png_bytes((212, 175, 55)))

    post_video_count = 0

    def handler_502(request: httpx.Request) -> httpx.Response:
        nonlocal post_video_count
        if request.method == "POST" and str(request.url).endswith("/v1/videos"):
            post_video_count += 1
            return httpx.Response(502, text="Bad Gateway")
        raise AssertionError(f"Unexpected call: {request.method} {request.url}")

    tf_502 = TokensFactoryProvider(cfg, ledger=ledger, transport=httpx.MockTransport(handler_502), sleep_fn=lambda _: None)
    req_502 = VideoGenRequest(
        prompt="Test 502",
        output_path=tmp_path / "v502.mp4",
        model="minimax-H3-first-last",
        first_frame_path=img1,
        last_frame_path=img2,
        idempotency_key="idem_502_never_retry",
    )
    with pytest.raises(SubmissionUnknownError):
        tf_502.generate_video(req_502)
    assert post_video_count == 1
    assert ledger.get("idem_502_never_retry").state == "submission_unknown"

    # Retrying same idempotency_key MUST raise SubmissionUnknownError WITHOUT another POST!
    with pytest.raises(SubmissionUnknownError):
        tf_502.generate_video(req_502)
    assert post_video_count == 1

    # Resume an already-accepted receipt -> skips POST /v1/videos, polls GET + strips auth on 302 cross-origin redirect!
    resume_post_calls = 0
    same_origin_had_auth = False
    redirect_stripped_auth = False

    def handler_resume(request: httpx.Request) -> httpx.Response:
        nonlocal resume_post_calls, same_origin_had_auth, redirect_stripped_auth
        url = str(request.url)
        if request.method == "POST" and url.endswith("/v1/videos"):
            resume_post_calls += 1
            return httpx.Response(202, json={"task_id": "should_not_run"})
        if request.method == "GET" and url.endswith("/v1/videos/task_resumed_77"):
            return httpx.Response(200, json={"status": "completed", "url": "/v1/videos/task_resumed_77/content"})
        if request.method == "GET" and url == "https://tokensfactory.cc/v1/videos/task_resumed_77/content":
            same_origin_had_auth = "authorization" in {k.lower() for k in request.headers}
            return httpx.Response(302, headers={"Location": "https://storage.external.test/clip.mp4"})
        if request.method == "GET" and url == "https://storage.external.test/clip.mp4":
            redirect_stripped_auth = "authorization" not in {k.lower() for k in request.headers}
            return httpx.Response(200, content=b"\x00\x00\x00\x18ftypmp42RESUMED")
        if request.method == "POST" and url.endswith("/v1/images/edits"):
            assert "multipart/form-data" in request.headers.get("content-type", "")
            return httpx.Response(200, json={"data": [{"b64_json": base64.b64encode(_tiny_png_bytes()).decode("ascii")}]})
        if request.method == "POST" and url.endswith("/v1/chat/completions"):
            return httpx.Response(
                200,
                json={"choices": [{"finish_reason": "length", "message": {"content": '{"summary":"cut'}}]},
            )
        raise AssertionError(f"Unexpected: {request.method} {url}")

    resume_req = VideoGenRequest(
        prompt="Resume test",
        output_path=tmp_path / "resumed.mp4",
        model="minimax-H3-first-last",
        first_frame_path=img1,
        last_frame_path=img2,
        idempotency_key="idem_resume_001",
    )
    from consistency_harness.providers.base import compute_request_digest

    resume_digest = compute_request_digest(build_tokensfactory_video_payload(resume_req))
    ledger.pre_submit(
        provider=ProviderName.TOKENSFACTORY,
        model="minimax-H3-first-last",
        stage=ReceiptStage.VIDEO,
        request_digest=resume_digest,
        estimated_cost_cny=0.65,
        idempotency_key="idem_resume_001",
    )
    ledger.mark_accepted("idem_resume_001", external_task_id="task_resumed_77")

    tf_resume = TokensFactoryProvider(
        cfg, ledger=ledger, transport=httpx.MockTransport(handler_resume), sleep_fn=lambda _: None
    )
    res = tf_resume.generate_video(resume_req)
    assert resume_post_calls == 0
    assert same_origin_had_auth is True
    assert redirect_stripped_auth is True
    assert res.video_path.is_file()

    # Single-file multipart image edit
    edit_out = tmp_path / "edited.png"
    edit_res = tf_resume.generate_keyframe(
        ImageGenRequest(
            prompt="Place bottle on marble",
            output_path=edit_out,
            model="nano-banana-2.1",
            reference_image_paths=[img1],
            idempotency_key="idem_edit_001",
        )
    )
    assert edit_res.metadata["endpoint"] == "/v1/images/edits"
    assert edit_out.is_file()

    # Truncated VLM response (finish_reason="length") raises ProviderError
    with pytest.raises(ProviderError, match="truncated"):
        tf_resume.audit_visual(
            VLMAuditRequest(
                prompt="Audit",
                candidate_image_paths=[img1],
                model="gemini-3.8-flash",
                idempotency_key="idem_trunc_vlm",
            )
        )


def test_yunwu_migration_notice_and_secret_redaction(tmp_path: Path) -> None:
    canary_key = "sk-test-7a9f40c25b"
    cfg = _make_config(tmp_path, allow_live_apis=True, yunwu_key=canary_key)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            403,
            text=f"Account migration in progress for token {canary_key}",
        )

    provider = YunwuProvider(cfg, transport=httpx.MockTransport(handler))
    with pytest.raises(ProviderError) as exc_info:
        provider.generate_keyframe(
            ImageGenRequest(prompt="test", output_path=tmp_path / "yw_fail.png")
        )
    msg = str(exc_info.value)
    assert "TokensFactory fallback" in msg
    assert canary_key not in msg
    assert "[REDACTED]" in msg


def test_minimax_cli_image_generate_and_live_guard(tmp_path: Path) -> None:
    cfg_disabled = _make_config(tmp_path, allow_live_apis=False, mmx_configured=True)
    blocked = MiniMaxCliProvider(cfg_disabled)
    with pytest.raises(LiveApiDisabledError):
        blocked.generate_keyframe(ImageGenRequest(prompt="bottle", output_path=tmp_path / "m.png"))

    cfg_live = _make_config(tmp_path, allow_live_apis=True, mmx_configured=True)
    b64_png = base64.b64encode(_tiny_png_bytes()).decode("ascii")

    def runner(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        assert cmd[1:3] == ["image", "generate"]
        assert "--aigc-watermark" not in cmd
        return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps({"b64_json": b64_png}), stderr="")

    mmx = MiniMaxCliProvider(cfg_live, runner=runner)
    out = tmp_path / "mmx_kf.png"
    res = mmx.generate_keyframe(ImageGenRequest(prompt="Studio bottle", output_path=out))
    assert out.is_file()
    assert (res.width, res.height) == (64, 64)
