"""Runtime configuration, strict base-stack policy (Hypit + Cangyuan + AutoDL),
secret-safe credential resolution, budget guards, and path helpers.

Security invariants:
- Secrets are loaded ONLY into in-memory `SecretStr` fields.
- Private credential files (`~/.config/cangyuan/{credentials.env,image_keys.env}`,
  `~/.config/autodl/{credentials.env,api_key,token}`, and optional fallback `.env`
  files) are parsed strictly in memory and NEVER printed, logged, serialized in
  status reports, or written back to disk.
- HypiHub is STRICTLY FORBIDDEN (`forbid_hypihub=True` -> `HypiHubForbiddenError`).
- Unauthorized third-party providers (`tokensfactory`, `yunwu`, `bltcy`,
  `minimax_cli`, etc.) are blocked by default (`allow_extra_providers=False` ->
  `UnauthorizedProviderError`) unless explicitly authorized for a session.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any

import yaml
from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, Field, SecretStr

from consistency_harness.models import IterationConfig, ProviderName, VlmProviderName
from consistency_harness.schema_utils import get_project_root

DEFAULT_FALLBACK_ENV_PATHS: tuple[Path, ...] = (
    Path.home() / ".agents" / "skills" / "short-video-gen" / ".env",
)

DEFAULT_CANGYUAN_CREDENTIALS_PATH = Path.home() / ".config" / "cangyuan" / "credentials.env"
DEFAULT_CANGYUAN_IMAGE_KEYS_PATH = Path.home() / ".config" / "cangyuan" / "image_keys.env"
DEFAULT_AUTODL_CREDENTIALS_PATH = Path.home() / ".config" / "autodl" / "credentials.env"

ALWAYS_ALLOWED_PROVIDERS: frozenset[str] = frozenset(
    {
        "auto",
        "mock",
        "local_composite",
        "cangyuan",
        "autodl",
        "autodl_comfyui",
        "hypit",
        "agent_native",
        "agent-native",
        "skipped",
        "none",
    }
)

_HYPIHUB_FORBIDDEN_MARKERS: tuple[str, ...] = (
    "hypihub",
    "@hypit/provider-hypihub",
    "hypihub.default",
    "https://hypit.ai",
    "http://hypit.ai",
    "hypihub.oauth",
    "hypit_hub_api_key",
)

_ALLOWED_FALLBACK_KEY_NAMES: frozenset[str] = frozenset(
    {
        "TOKENSFACTORY_BASE_URL",
        "TOKENSFACTORY_API_KEY",
        "IMAGE_API_KEY",
        "YUNWU_API_KEY",
        "YUNWU_GEMINI_API_KEY",
        "YUNWU_BASE_URL",
        "VIDEO_API_KEY",
        "VIDEO_API_BASE_URL",
        "UPLOAD_API_URL",
        "UPLOAD_API_KEY",
        "UPLOAD_PREFIX",
        "R2_ACCOUNT_ID",
        "R2_BUCKET",
        "R2_PUBLIC_DOMAIN",
        "S3_ID",
        "S3_token",
        "MINIMAX_API_KEY",
    }
)

_CANGYUAN_ENV_KEY_NAMES: frozenset[str] = frozenset(
    {
        "CANGYUAN_DIRECT_BASE_URL",
        "CANGYUAN_CN_BASE_URL",
        "CANGYUAN_BASE_URL",
        "CANGYUAN_IMAGE_API_KEY",
        "CANGYUAN_IMAGE_KEY",
        "CANGYUAN_API_KEY",
        "CANGYUAN_IMAGE_GROUP",
        "CANGYUAN_GPT_OFFICIAL_API_KEY",
        "CANGYUAN_GPT_OFFICIAL_GROUP",
        "CANGYUAN_VLM_API_KEY",
        "CANGYUAN_VISION_KEY",
        "CANGYUAN_GROUP",
    }
)

_AUTODL_ENV_KEY_NAMES: frozenset[str] = frozenset(
    {
        "AUTODL_BASE_URL",
        "AUTODL_COMFYUI_TOKEN",
        "AUTODL_API_KEY",
        "AUTODL_WORKFLOW_ID",
    }
)


class LiveApiDisabledError(PermissionError):
    """Raised when a live paid provider is called while `allow_live_apis=False`."""


class BudgetExceededError(RuntimeError):
    """Raised when a projected spend would exceed `max_total_spend_cny`."""


class HypiHubForbiddenError(PermissionError):
    """Raised whenever HypiHub or Hypit hosted media relay is requested or detected."""


class UnauthorizedProviderError(PermissionError):
    """Raised when a non-base-stack provider is requested with `allow_extra_providers=False`."""


def _is_truthy_env(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def assert_no_hypihub_in_value(value: Any, *, context: str = "runtime config") -> None:
    """Recursively inspect a string, list, or dict and raise `HypiHubForbiddenError` on any HypiHub marker."""
    if value is None:
        return
    if isinstance(value, str):
        low = value.strip().lower()
        for marker in _HYPIHUB_FORBIDDEN_MARKERS:
            if marker in low:
                raise HypiHubForbiddenError(
                    f"HypiHub is strictly forbidden in {context} (detected '{marker}'). "
                    "Use local Hypit orchestration (`media.local` + `html.local`) with "
                    "Cangyuan/AutoDL local assets only — NEVER route to HypiHub."
                )
        return
    if isinstance(value, dict):
        for k, v in value.items():
            assert_no_hypihub_in_value(str(k), context=context)
            assert_no_hypihub_in_value(v, context=context)
        return
    if isinstance(value, (list, tuple, set)):
        for item in value:
            assert_no_hypihub_in_value(item, context=context)


class BaseStackSpec(BaseModel):
    """Authoritative machine-readable Single Source of Truth loaded from `config/base_stack.yaml`."""

    model_config = ConfigDict(extra="ignore")

    schema_version: str = "1.0"
    stack_name: str = "product_default"
    verified_at: str = "2026-12-12"
    source_path: Path | None = None
    loaded_from_file: bool = False

    profile_name: str = "standard"
    profile_digest: str = ""
    channel_names: dict[str, str] = Field(default_factory=lambda: {
        "image": "cangyuan", "video": "autodl", "vision": "cangyuan",
    })
    external_stages: list[str] = Field(default_factory=list)
    channel_auth: dict[str, str] = Field(default_factory=lambda: {
        "image": "bearer", "vision": "bearer", "video": "raw",
    })
    image_fallback_enabled: bool = True
    image_payload: str = "png"
    vision_cost_cny: float = 0.03

    def authorization(self, stage: str, key: str) -> str:
        return f"Bearer {key}" if self.channel_auth[stage] == "bearer" else key

    def workflow(self, fast: bool = False) -> str:
        selected = self.autodl_fast_workflow_id if fast else self.autodl_default_workflow_id
        if not selected:
            raise ValueError("This profile has no fast workflow.")
        return selected

    def route_summary(self, fast: bool = False) -> dict[str, Any]:
        return {
            "profile": self.profile_name, "fingerprint": self.profile_digest,
            "channels": dict(self.channel_names), "external_stages": list(self.external_stages),
            "image": self.cangyuan_image_default_model,
            "image_fallback": self.cangyuan_image_fallback_model if self.image_fallback_enabled else None,
            "video": self.workflow(fast), "vision_api": self.cangyuan_vlm_default_model,
            "vision_primary": "agent_native",
        }

    # Policy guards
    forbid_hypihub: bool = True
    allow_extra_providers: bool = False
    default_allow_live_apis: bool = False
    require_user_confirmation_for_paid_calls: bool = True
    persist_task_id_before_poll: bool = True
    forbid_blind_resubmit_on_unknown: bool = True
    forbid_silent_asset_drop: bool = True
    forbid_silent_downgrade: bool = True
    post_gen_text_only: bool = True
    disallowed_providers: list[str] = Field(
        default_factory=lambda: [
            "hypihub",
            "tokensfactory",
            "yunwu",
            "bltcy",
            "minimax_cli",
            "kling",
            "veo",
            "sora",
            "creatok",
        ]
    )

    # Credential paths
    cangyuan_credentials_path: str = "~/.config/cangyuan/credentials.env"
    cangyuan_image_keys_path: str = "~/.config/cangyuan/image_keys.env"
    autodl_credentials_path: str = "~/.config/autodl/credentials.env"

    # Orchestration (Hypit local-only)
    hypit_command: str = "hypit"
    hypit_verified_path: str = "/opt/homebrew/bin/hypit"
    hypit_skill_paths: list[str] = Field(
        default_factory=lambda: [
            "~/.agents/skills/hypit",
            "~/.gemini/config/skills/hypit",
        ]
    )
    hypit_forbidden_packages: list[str] = Field(
        default_factory=lambda: ["@hypit/provider-hypihub"]
    )
    hypit_forbidden_endpoints: list[str] = Field(default_factory=lambda: ["hypihub.default"])
    hypit_forbidden_base_urls: list[str] = Field(default_factory=lambda: ["https://hypit.ai"])
    hypit_forbidden_credential_keys: list[str] = Field(
        default_factory=lambda: ["hypihub.oauth", "HYPIT_HUB_API_KEY"]
    )
    hypit_local_runtime_profile_template: dict[str, Any] = Field(
        default_factory=lambda: {
            "format": "hypit.runtime-local@1",
            "dataRoot": ".hypit/runtimes/local",
            "credentials": {},
            "endpoints": {
                "media.local": {
                    "use": "@hypit/media-local",
                    "config": {
                        "defaultConcurrency": 2,
                        "ffmpegPath": "/opt/homebrew/bin/ffmpeg",
                        "ffprobePath": "/opt/homebrew/bin/ffprobe",
                    },
                },
                "html.local": {
                    "use": "@hypit/provider-html-local",
                    "config": {
                        "workers": 2,
                        "defaultConcurrency": 1,
                        "chromePath": "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
                        "ffmpegPath": "/opt/homebrew/bin/ffmpeg",
                        "ffprobePath": "/opt/homebrew/bin/ffprobe",
                    },
                },
            },
            "bindings": {},
        }
    )

    # Video understanding (Host Native Gemini FIRST, Cangyuan Gemini Fallback)
    vlm_primary_mode: str = "agent_native_gemini"
    cangyuan_vlm_default_model: str = "gemini-3.8-flash"
    cangyuan_vlm_fallback_models: list[str] = Field(
        default_factory=lambda: [
            "gemini-4-hydrogen",
            "gemini-3.1-pro-preview",
            "gemini-4-argon",
        ]
    )
    cangyuan_vlm_openai_chat_path: str = "/v1/chat/completions"
    cangyuan_vlm_max_attachment_mb: float = 12.0
    cangyuan_vlm_max_duration_sec: float = 180.0

    # Image generation (Cangyuan ONLY)
    cangyuan_direct_base_url: str = "https://direct-api.cangyuansuanli.cn"
    cangyuan_cn_base_url: str = "https://ai.cangyuansuanli.cn"
    cangyuan_image_generate_path: str = "/v1/images/generations"
    cangyuan_image_poll_path: str = "/v1/images/generations/{task_id}"
    cangyuan_image_default_model: str = "gpt-image-2.6-sunburst"
    cangyuan_image_fast_model: str = "gpt-image-2.6-flare"
    cangyuan_image_high_ref_model: str = "gpt-image-2.6-sunburst-2k"
    cangyuan_image_fallback_model: str = "gemini-nano-banana-3"
    cangyuan_image_fallback_quality: str = "2k"
    cangyuan_image_default_max_refs: int = 9
    cangyuan_image_high_ref_max_refs: int = 16
    cangyuan_image_fallback_max_refs: int = 14
    cangyuan_image_forbidden_params: list[str] = Field(
        default_factory=lambda: [
            "quality",
            "aspect_ratio",
            "complexity",
            "markup",
            "input_fidelity",
            "prompt_rewriter",
            "stream",
        ]
    )
    cangyuan_image_default_cost_cny: float = 0.015
    cangyuan_image_high_ref_cost_cny: float = 0.20
    cangyuan_image_fallback_cost_cny: float = 0.075
    cangyuan_image_poll_interval_sec: float = 4.0
    cangyuan_image_max_poll_wait_sec: float = 240.0

    # Video generation (AutoDL Hosted ComfyUI ONLY)
    autodl_base_url: str = "https://autodl.art"
    autodl_submit_path: str = "/api/v1/comfyui/comfyui_workflow/{workflow_id}"
    autodl_poll_path: str = "/api/v1/comfyui/comfyui_workflow/result/{task_id}"
    autodl_default_workflow_id: str = "minimax_h3_zm_u24"
    autodl_fast_workflow_id: str = "minimax_h3_zm_u08"
    autodl_min_ref_images: int = 1
    autodl_max_ref_images: int = 9
    autodl_max_ref_audios: int = 3
    autodl_min_duration_sec: int = 1
    autodl_max_duration_sec: int = 15
    autodl_default_duration_sec: int = 5
    autodl_default_resolution: str = "768p竖"
    autodl_allowed_resolutions: list[str] = Field(
        default_factory=lambda: [
            "480p竖",
            "768p竖",
            "480p横",
            "768p横",
            "480p(1:1)",
            "768p(1:1)",
        ]
    )
    autodl_min_poll_interval_sec: float = 5.0
    autodl_max_poll_wait_sec: float = 900.0
    autodl_result_url_ttl_hours: int = 24
    autodl_pricing_cny_per_sec: dict[str, dict[str, float]] = Field(
        default_factory=lambda: {
            "480p": {"peak_08_00_to_24_00": 0.040, "offpeak_00_00_to_08_00": 0.030},
            "768p": {"peak_08_00_to_24_00": 0.050, "offpeak_00_00_to_08_00": 0.040},
        }
    )

    raw: dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def load(
        cls,
        path: Path | str | None = None,
        *,
        project_root: Path | None = None,
    ) -> BaseStackSpec:
        """Load `config/base_stack.yaml` as SSOT with graceful fallback to canonical defaults."""
        candidates: list[Path] = []
        if path is not None:
            candidates.append(Path(path).expanduser().resolve())
        if project_root is not None:
            candidates.append(Path(project_root).resolve() / "config" / "base_stack.yaml")
        candidates.append(get_project_root() / "config" / "base_stack.yaml")

        chosen: Path | None = None
        for cand in candidates:
            if cand.is_file():
                chosen = cand
                break

        if chosen is None:
            return cls(source_path=candidates[0] if candidates else None, loaded_from_file=False)

        raw_doc = yaml.safe_load(chosen.read_text(encoding="utf-8"))
        if not isinstance(raw_doc, dict):
            raise ValueError(f"Invalid YAML root in {chosen}: expected mapping.")

        policy = raw_doc.get("policy") or {}
        creds = raw_doc.get("credential_files") or {}
        orch = raw_doc.get("orchestration") or {}
        orch_bin = orch.get("binary") or {}
        orch_forb = orch.get("forbidden") or {}
        vu = raw_doc.get("video_understanding") or {}
        vu_prim = vu.get("primary") or {}
        vu_fb = vu.get("fallback") or {}
        vu_fb_def = vu_fb.get("default_model") or {}
        vu_fb_contract = vu_fb.get("multimodal_contract") or {}
        vu_fb_eps = vu_fb.get("endpoints") or {}

        ig = raw_doc.get("image_generation") or {}
        ig_urls = ig.get("base_urls") or {}
        ig_eps = ig.get("endpoints") or {}
        ig_tr = ig.get("transport_rules") or {}
        ig_def = ig.get("default_model") or {}
        ig_vars = ig.get("default_model_variants") or {}
        ig_fb = ig.get("fallback_model") or {}
        ig_fb_q = ig_fb.get("quality_param") or {}

        vg = raw_doc.get("video_generation") or {}
        vg_eps = vg.get("endpoints") or {}
        vg_wf = vg.get("workflows") or {}
        vg_schema = vg.get("input_schema") or {}
        vg_imgs = vg_schema.get("ref_images") or {}
        vg_auds = vg_schema.get("ref_audios") or {}
        vg_dur = vg_schema.get("duration") or {}
        vg_res = vg_schema.get("resolution") or {}
        vg_poll = vg.get("polling_and_idempotency") or {}

        # Enforce zero HypiHub entries in the runtime profile template
        profile_tpl = orch.get("local_runtime_profile_template") or cls().hypit_local_runtime_profile_template
        assert_no_hypihub_in_value(profile_tpl, context=f"{chosen} local_runtime_profile_template")

        return cls(
            schema_version=str(raw_doc.get("schema_version", "1.0")),
            stack_name=str(raw_doc.get("stack_name", "product_default")),
            verified_at=str(raw_doc.get("verified_at", "2026-12-12")),
            source_path=chosen,
            loaded_from_file=True,
            forbid_hypihub=bool(policy.get("forbid_hypihub", True)),
            allow_extra_providers=bool(policy.get("allow_extra_providers", False)),
            default_allow_live_apis=bool(policy.get("default_allow_live_apis", False)),
            require_user_confirmation_for_paid_calls=bool(
                policy.get("require_user_confirmation_for_paid_calls", True)
            ),
            persist_task_id_before_poll=bool(policy.get("persist_task_id_before_poll", True)),
            forbid_blind_resubmit_on_unknown=bool(
                policy.get("forbid_blind_resubmit_on_unknown", True)
            ),
            forbid_silent_asset_drop=bool(policy.get("forbid_silent_asset_drop", True)),
            forbid_silent_downgrade=bool(policy.get("forbid_silent_downgrade", True)),
            post_gen_text_only=bool(policy.get("post_gen_text_only", True)),
            disallowed_providers=[
                str(p).strip().lower()
                for p in (policy.get("disallowed_providers") or [])
                if str(p).strip()
            ]
            or cls().disallowed_providers,
            cangyuan_credentials_path=str(
                (creds.get("cangyuan_credentials") or {}).get(
                    "path", "~/.config/cangyuan/credentials.env"
                )
            ),
            cangyuan_image_keys_path=str(
                (creds.get("cangyuan_image_keys") or {}).get(
                    "path", "~/.config/cangyuan/image_keys.env"
                )
            ),
            autodl_credentials_path=str(
                (creds.get("autodl_credentials") or {}).get(
                    "path", "~/.config/autodl/credentials.env"
                )
            ),
            hypit_command=str(orch_bin.get("command", "hypit")),
            hypit_verified_path=str(orch_bin.get("verified_path", "/opt/homebrew/bin/hypit")),
            hypit_skill_paths=[
                str(p) for p in (orch.get("skill_paths") or ["~/.agents/skills/hypit", "~/.gemini/config/skills/hypit"])
            ],
            hypit_forbidden_packages=[
                str(p) for p in (orch_forb.get("packages") or ["@hypit/provider-hypihub"])
            ],
            hypit_forbidden_endpoints=[
                str(p) for p in (orch_forb.get("endpoint_names") or ["hypihub.default"])
            ],
            hypit_forbidden_base_urls=[
                str(p) for p in (orch_forb.get("base_urls") or ["https://hypit.ai"])
            ],
            hypit_forbidden_credential_keys=[
                str(p) for p in (orch_forb.get("credential_keys") or ["hypihub.oauth", "HYPIT_HUB_API_KEY"])
            ],
            hypit_local_runtime_profile_template=dict(profile_tpl),
            vlm_primary_mode=str(vu_prim.get("mode", "agent_native_gemini")),
            cangyuan_vlm_default_model=str(vu_fb_def.get("id", "gemini-3.8-flash")),
            cangyuan_vlm_fallback_models=[
                str(m.get("id"))
                for m in (vu_fb.get("fallback_models") or [])
                if isinstance(m, dict) and m.get("id")
            ]
            or ["gemini-4-hydrogen", "gemini-3.1-pro-preview", "gemini-4-argon"],
            cangyuan_vlm_openai_chat_path=str(vu_fb_eps.get("openai_chat", "/v1/chat/completions")),
            cangyuan_vlm_max_attachment_mb=float(
                vu_fb_contract.get("max_single_attachment_mb", 12.0)
            ),
            cangyuan_vlm_max_duration_sec=float(
                vu_fb_contract.get("max_video_or_audio_duration_sec", 180.0)
            ),
            cangyuan_direct_base_url=str(
                ig_urls.get("direct", "https://direct-api.cangyuansuanli.cn")
            ).rstrip("/"),
            cangyuan_cn_base_url=str(ig_urls.get("cn", "https://ai.cangyuansuanli.cn")).rstrip("/"),
            cangyuan_image_generate_path=str(ig_eps.get("generate", "/v1/images/generations")),
            cangyuan_image_poll_path=str(ig_eps.get("poll", "/v1/images/generations/{task_id}")),
            cangyuan_image_default_model=str(ig_def.get("id", "gpt-image-2.6-sunburst")),
            cangyuan_image_fast_model=str(
                (ig_vars.get("fast_layout") or {}).get("id", "gpt-image-2.6-flare")
            ),
            cangyuan_image_high_ref_model=str(
                (ig_vars.get("high_ref_2k_tier") or {}).get("id", "gpt-image-2.6-sunburst-2k")
            ),
            cangyuan_image_fallback_model=str(ig_fb.get("id", "gemini-nano-banana-3")),
            cangyuan_image_fallback_quality=str(ig_fb_q.get("default", "2k")),
            cangyuan_image_default_max_refs=int(ig_def.get("max_reference_images", 9)),
            cangyuan_image_high_ref_max_refs=int(
                (ig_vars.get("high_ref_2k_tier") or {}).get("max_reference_images", 16)
            ),
            cangyuan_image_fallback_max_refs=int(ig_fb.get("max_reference_images", 14)),
            cangyuan_image_forbidden_params=[
                str(p)
                for p in (
                    ig_def.get("forbidden_params")
                    or ["quality", "aspect_ratio", "complexity", "markup", "input_fidelity", "prompt_rewriter", "stream"]
                )
            ],
            cangyuan_image_default_cost_cny=float(
                (ig_def.get("pricing") or {}).get("estimated_cost_cny", 0.015)
            ),
            cangyuan_image_high_ref_cost_cny=float(
                (ig_vars.get("high_ref_2k_tier") or {}).get("estimated_cost_cny", 0.20)
            ),
            cangyuan_image_fallback_cost_cny=float(
                (ig_fb.get("pricing") or {}).get("estimated_cost_cny", 0.075)
            ),
            cangyuan_image_poll_interval_sec=float(ig_tr.get("poll_interval_sec", 4.0)),
            cangyuan_image_max_poll_wait_sec=float(ig_tr.get("max_poll_wait_sec", 240.0)),
            autodl_base_url=str(vg.get("base_url", "https://autodl.art")).rstrip("/"),
            autodl_submit_path=str(
                vg_eps.get("submit_path", "/api/v1/comfyui/comfyui_workflow/{workflow_id}")
            ),
            autodl_poll_path=str(
                vg_eps.get("poll_path", "/api/v1/comfyui/comfyui_workflow/result/{task_id}")
            ),
            autodl_default_workflow_id=str(
                (vg_wf.get("default") or {}).get("id", "minimax_h3_zm_u24")
            ),
            autodl_fast_workflow_id=str((vg_wf.get("fast") or {}).get("id", "minimax_h3_zm_u08")),
            autodl_min_ref_images=int(vg_imgs.get("min_count", 1)),
            autodl_max_ref_images=int(vg_imgs.get("max_count", 9)),
            autodl_max_ref_audios=int(vg_auds.get("max_count", 3)),
            autodl_min_duration_sec=int(vg_dur.get("min_sec", 1)),
            autodl_max_duration_sec=int(vg_dur.get("max_sec", 15)),
            autodl_default_duration_sec=int(vg_dur.get("default_sec", 5)),
            autodl_default_resolution=str(vg_res.get("default", "768p竖")),
            autodl_allowed_resolutions=[
                str(r)
                for r in (
                    vg_res.get("allowed_values")
                    or ["480p竖", "768p竖", "480p横", "768p横", "480p(1:1)", "768p(1:1)"]
                )
            ],
            autodl_min_poll_interval_sec=float(vg_poll.get("min_poll_interval_sec", 5.0)),
            autodl_max_poll_wait_sec=float(vg_poll.get("max_poll_wait_sec", 900.0)),
            autodl_result_url_ttl_hours=int(vg_poll.get("result_url_ttl_hours", 24)),
            autodl_pricing_cny_per_sec=dict(
                vg.get("pricing_cny_per_sec")
                or {
                    "480p": {"peak_08_00_to_24_00": 0.040, "offpeak_00_00_to_08_00": 0.030},
                    "768p": {"peak_08_00_to_24_00": 0.050, "offpeak_00_00_to_08_00": 0.040},
                }
            ),
            raw=raw_doc,
        )


class ProviderStatus(BaseModel):
    """Secret-free provider readiness report safe for CLI `doctor` and Web UI."""

    name: str
    configured: bool
    present_env_keys: list[str] = Field(default_factory=list)
    missing_env_keys: list[str] = Field(default_factory=list)
    base_url: str | None = None
    notes: str = ""


class CangyuanConfig(BaseModel):
    """Secret-safe 沧元算力 (Cangyuan) image & VLM runtime configuration."""

    model_config = ConfigDict(extra="forbid")

    direct_base_url: str = "https://direct-api.cangyuansuanli.cn"
    cn_base_url: str = "https://ai.cangyuansuanli.cn"
    vision_base_url: str | None = None
    image_api_key: SecretStr | None = None
    gpt_official_api_key: SecretStr | None = None
    vlm_api_key: SecretStr | None = None
    image_group: str | None = None
    vlm_group: str | None = None
    credentials_file: Path = Field(default_factory=lambda: DEFAULT_CANGYUAN_CREDENTIALS_PATH)
    image_keys_file: Path = Field(default_factory=lambda: DEFAULT_CANGYUAN_IMAGE_KEYS_PATH)
    present_keys: list[str] = Field(default_factory=list)

    @property
    def image_configured(self) -> bool:
        return self.image_api_key is not None and bool(
            self.image_api_key.get_secret_value().strip()
        )

    @property
    def vlm_configured(self) -> bool:
        return self.vlm_api_key is not None and bool(self.vlm_api_key.get_secret_value().strip())

    @property
    def vlm_group_needs_rebind(self) -> bool:
        return self.vlm_configured and (self.vlm_group or "").strip() == "LLM-Gemini-aistudio"

    @property
    def configured(self) -> bool:
        return self.image_configured or self.vlm_configured


class AutoDLConfig(BaseModel):
    """Secret-safe AutoDL Hosted ComfyUI video generation configuration."""

    model_config = ConfigDict(extra="forbid")

    base_url: str = "https://autodl.art"
    api_key: SecretStr | None = None
    default_workflow_id: str = "minimax_h3_zm_u24"
    fast_workflow_id: str = "minimax_h3_zm_u08"
    fast_mode: bool = False
    credentials_file: Path = Field(default_factory=lambda: DEFAULT_AUTODL_CREDENTIALS_PATH)
    ignored_legacy_workflow_env: str | None = None
    present_keys: list[str] = Field(default_factory=list)

    @property
    def configured(self) -> bool:
        return self.api_key is not None and bool(self.api_key.get_secret_value().strip())

    @property
    def active_workflow_id(self) -> str:
        return self.fast_workflow_id if self.fast_mode else self.default_workflow_id


class HypitConfig(BaseModel):
    """Local-only Hypit orchestration configuration (`forbid_hypihub=True` ALWAYS)."""

    model_config = ConfigDict(extra="forbid")

    command: str = "hypit"
    verified_path: str = "/opt/homebrew/bin/hypit"
    forbid_hypihub: bool = True
    skill_paths: list[str] = Field(
        default_factory=lambda: [
            "~/.agents/skills/hypit",
            "~/.gemini/config/skills/hypit",
        ]
    )

    @property
    def resolved_binary(self) -> str | None:
        override = os.environ.get("HYPIT_BIN", "").strip()
        if override and Path(override).is_file():
            return override
        found = shutil.which(self.command)
        if found:
            return found
        if Path(self.verified_path).is_file():
            return self.verified_path
        return None

    @property
    def available(self) -> bool:
        return self.resolved_binary is not None

    @property
    def installed_skill_paths(self) -> list[str]:
        found: list[str] = []
        for raw in self.skill_paths:
            p = Path(raw).expanduser()
            if (p / "SKILL.md").is_file() or p.is_dir():
                found.append(str(p))
        return found

    @property
    def configured(self) -> bool:
        return self.available and self.forbid_hypihub


class TokensFactoryConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    base_url: str = "https://tokensfactory.cc"
    api_key: SecretStr | None = None
    min_poll_interval_sec: float = Field(default=20.0, ge=1.0)
    present_keys: list[str] = Field(default_factory=list)

    @property
    def configured(self) -> bool:
        return self.api_key is not None and bool(self.api_key.get_secret_value().strip())


class YunwuConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    base_url: str = "https://yunwu.ai"
    api_key: SecretStr | None = None
    present_keys: list[str] = Field(default_factory=list)

    @property
    def configured(self) -> bool:
        return self.api_key is not None and bool(self.api_key.get_secret_value().strip())


class BltcyConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    base_url: str = "https://api.bltcy.ai"
    api_key: SecretStr | None = None
    watermark: bool = False
    min_poll_interval_sec: float = Field(default=20.0, ge=1.0)
    present_keys: list[str] = Field(default_factory=list)

    @property
    def configured(self) -> bool:
        return self.api_key is not None and bool(self.api_key.get_secret_value().strip())


class R2UploadConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    upload_api_url: str | None = None
    upload_api_key: SecretStr | None = None
    upload_prefix: str = "consistency-harness"
    r2_account_id: str | None = None
    r2_bucket: str | None = None
    r2_public_domain: str | None = None
    s3_id: SecretStr | None = None
    s3_token: SecretStr | None = None
    present_keys: list[str] = Field(default_factory=list)

    @property
    def configured(self) -> bool:
        has_gateway = bool(self.upload_api_url and self.upload_api_key)
        has_s3 = bool(self.r2_account_id and self.r2_bucket and self.s3_id and self.s3_token)
        return has_gateway or has_s3


class MiniMaxCliConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    binary_path: str = "/opt/homebrew/bin/mmx"
    config_path: Path = Field(default_factory=lambda: Path.home() / ".mmx" / "config.json")

    @property
    def binary_exists(self) -> bool:
        return Path(self.binary_path).is_file() or shutil.which("mmx") is not None

    @property
    def configured(self) -> bool:
        return self.binary_exists and self.config_path.is_file()


class BudgetGuardConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_total_spend_cny: float = Field(default=30.0, ge=0.0)
    allow_live_apis: bool = False
    dry_run: bool = False
    target_score: float = Field(default=99.0, ge=80.0, le=100.0)
    max_iterations_per_shot: int = Field(default=5, ge=1, le=20)
    max_keyframe_attempts: int = Field(default=3, ge=1, le=10)
    allow_hybrid_composite_fallback: bool = True

    def is_local_provider(self, provider: ProviderName | VlmProviderName | str) -> bool:
        return str(provider).strip().lower() in {
            ProviderName.MOCK.value,
            ProviderName.LOCAL_COMPOSITE.value,
            ProviderName.HYPIT.value,
            VlmProviderName.AGENT_NATIVE.value,
            "agent-native",
            VlmProviderName.SKIPPED.value,
            "none",
        }

    def require_live_allowed(self, provider: ProviderName | VlmProviderName | str) -> None:
        if self.is_local_provider(provider):
            return
        if self.dry_run or not self.allow_live_apis:
            raise LiveApiDisabledError(
                f"Live API call to provider '{provider}' blocked: "
                "set allow_live_apis=True (e.g. CLI --live) and dry_run=False to authorize paid calls."
            )

    def check_budget(self, spent_cny: float, projected_cny: float) -> None:
        if projected_cny < 0:
            raise ValueError("projected_cny cannot be negative")
        if spent_cny + projected_cny > self.max_total_spend_cny + 1e-9:
            raise BudgetExceededError(
                f"Projected spend ¥{spent_cny + projected_cny:.2f} exceeds "
                f"budget cap ¥{self.max_total_spend_cny:.2f} "
                f"(already spent ¥{spent_cny:.2f}, next call ¥{projected_cny:.2f})."
            )

    def to_iteration_config(self) -> IterationConfig:
        return IterationConfig(
            target_score=self.target_score,
            max_iterations_per_shot=self.max_iterations_per_shot,
            max_keyframe_attempts=self.max_keyframe_attempts,
            max_total_spend_cny=self.max_total_spend_cny,
            allow_live_apis=self.allow_live_apis,
            allow_hybrid_composite_fallback=self.allow_hybrid_composite_fallback,
            dry_run=self.dry_run,
        )


class HarnessPaths(BaseModel):
    model_config = ConfigDict(extra="forbid")

    project_root: Path
    schemas_dir: Path
    docs_dir: Path
    runs_dir: Path
    methodology_rules_path: Path
    base_stack_path: Path = Field(
        default_factory=lambda: get_project_root() / "config" / "base_stack.yaml"
    )

    @classmethod
    def from_root(cls, project_root: Path | None = None, runs_dir: Path | None = None) -> HarnessPaths:
        root = Path(project_root).resolve() if project_root else get_project_root()
        candidate_base_stack = root / "config" / "base_stack.yaml"
        if not candidate_base_stack.is_file():
            candidate_base_stack = get_project_root() / "config" / "base_stack.yaml"
        return cls(
            project_root=root,
            schemas_dir=root / "schemas",
            docs_dir=root / "docs",
            runs_dir=Path(runs_dir).resolve() if runs_dir else root / "runs",
            methodology_rules_path=root / "docs" / "methodology_rules.json",
            base_stack_path=candidate_base_stack,
        )

    def run_dir(self, run_id: str) -> Path:
        return self.runs_dir / run_id

    def ensure_run_layout(self, run_id: str) -> dict[str, Path]:
        base = self.run_dir(run_id)
        subdirs = {
            "root": base,
            "bible": base / "bible",
            "keyframes": base / "keyframes",
            "shots": base / "shots",
            "audits": base / "audits",
            "assembly": base / "assembly",
            "reports": base / "reports",
        }
        for path in subdirs.values():
            path.mkdir(parents=True, exist_ok=True)
        return subdirs


class HarnessConfig(BaseModel):
    """Top-level Harness runtime configuration with strict base-stack policy enforcement."""

    model_config = ConfigDict(extra="forbid")

    paths: HarnessPaths
    profile_names: list[str] = Field(default_factory=lambda: ["standard"])
    channel_key_env: dict[str, str] = Field(default_factory=dict)
    base_stack: BaseStackSpec = Field(default_factory=BaseStackSpec.load)
    forbid_hypihub: bool = True
    allow_extra_providers: bool = False
    fast_mode: bool = False
    budget: BudgetGuardConfig = Field(default_factory=BudgetGuardConfig)
    cangyuan: CangyuanConfig = Field(default_factory=CangyuanConfig)
    autodl: AutoDLConfig = Field(default_factory=AutoDLConfig)
    hypit: HypitConfig = Field(default_factory=HypitConfig)
    tokensfactory: TokensFactoryConfig = Field(default_factory=TokensFactoryConfig)
    yunwu: YunwuConfig = Field(default_factory=YunwuConfig)
    bltcy: BltcyConfig = Field(default_factory=BltcyConfig)
    r2: R2UploadConfig = Field(default_factory=R2UploadConfig)
    minimax_cli: MiniMaxCliConfig = Field(default_factory=MiniMaxCliConfig)

    def require_channel_access(self, stage: str | None = None) -> None:
        if self.base_stack.external_stages and not self.allow_extra_providers:
            raise UnauthorizedProviderError(
                "External channel selected. Review the dry-run and explicitly authorize "
                "this session with --allow-extra-providers before live use."
            )

        if stage and stage in self.channel_key_env:
            configured = {
                "image": self.cangyuan.image_configured,
                "video": self.autodl.configured,
                "vision": self.cangyuan.vlm_configured,
            }
            if not configured[stage]:
                raise ValueError(f"Missing {stage} channel credential: {self.channel_key_env[stage]}.")

    def check_hypihub_forbidden(
        self,
        target: str | None = None,
        *,
        runtime_config: dict[str, Any] | None = None,
    ) -> None:
        """Enforce the zero-exception HypiHub ban across provider names and Hypit runtime configs."""
        if not self.forbid_hypihub and not self.base_stack.forbid_hypihub:
            return
        if target is not None:
            assert_no_hypihub_in_value(str(target), context="provider selection")
        if runtime_config is not None:
            assert_no_hypihub_in_value(runtime_config, context="hypit runtime profile")

    def validate_provider_allowed(
        self,
        provider: ProviderName | VlmProviderName | str,
    ) -> None:
        """Enforce `forbid_hypihub` and `allow_extra_providers` strictly before using any provider."""
        raw = str(provider or "").strip()
        norm = raw.lower()
        self.check_hypihub_forbidden(norm)

        if norm in ALWAYS_ALLOWED_PROVIDERS:
            return

        if not self.allow_extra_providers:
            raise UnauthorizedProviderError(
                f"Provider '{raw}' is blocked by strict base-stack policy "
                f"(stack='{self.base_stack.stack_name}', allow_extra_providers=False). "
                "Authorized base-stack providers are: hypit, cangyuan, autodl, local_composite, mock "
                "(and agent-native VLM). Pass `--allow-extra-providers` / `allow_extra_providers=True` "
                "ONLY when explicitly authorizing a session-scoped exception."
            )

    @classmethod
    def load(
        cls,
        project_root: Path | str | None = None,
        *,
        env_file: Path | str | None = None,
        runs_dir: Path | str | None = None,
        base_stack_path: Path | str | None = None,
        model_profile: str | None = None,
        include_fallback_env: bool = True,
        include_base_stack_credentials: bool = True,
        fallback_env_paths: tuple[Path, ...] = DEFAULT_FALLBACK_ENV_PATHS,
        cangyuan_credentials_file: Path | str | None = None,
        cangyuan_image_keys_file: Path | str | None = None,
        autodl_credentials_file: Path | str | None = None,
        allow_live_apis: bool = False,
        dry_run: bool = False,
        max_total_spend_cny: float = 30.0,
        target_score: float = 99.0,
        max_iterations_per_shot: int = 5,
        max_keyframe_attempts: int = 3,
        allow_hybrid_composite_fallback: bool = True,
        forbid_hypihub: bool = True,
        allow_extra_providers: bool | None = None,
        fast_mode: bool | None = None,
    ) -> HarnessConfig:
        """Load runtime configuration with safe layered in-memory env resolution."""
        root_path = Path(project_root) if project_root else None
        paths = HarnessPaths.from_root(
            project_root=root_path,
            runs_dir=Path(runs_dir) if runs_dir else None,
        )
        stack_spec = BaseStackSpec.load(
            path=base_stack_path or paths.base_stack_path,
            project_root=paths.project_root,
        )
        if stack_spec.source_path is not None:
            paths = paths.model_copy(update={"base_stack_path": stack_spec.source_path})

        # Resolve private credential paths (env override -> explicit arg -> base_stack.yaml default)
        cy_cred_path = Path(
            cangyuan_credentials_file
            or os.environ.get("CANGYUAN_CREDENTIALS_FILE")
            or stack_spec.cangyuan_credentials_path
        ).expanduser()
        cy_img_path = Path(
            cangyuan_image_keys_file
            or os.environ.get("CANGYUAN_IMAGE_KEYS_FILE")
            or stack_spec.cangyuan_image_keys_path
        ).expanduser()
        ad_cred_path = Path(
            autodl_credentials_file
            or os.environ.get("AUTODL_CREDENTIALS_FILE")
            or stack_spec.autodl_credentials_path
        ).expanduser()

        # Layer 1 (lowest): optional fallback external .env (for R2 / legacy extra providers)
        merged: dict[str, str] = {}
        if include_fallback_env:
            for fb_path in fallback_env_paths:
                if fb_path.is_file():
                    raw = dotenv_values(fb_path)
                    for key, val in raw.items():
                        if key in _ALLOWED_FALLBACK_KEY_NAMES and val:
                            merged[key] = val.strip()

        # Layer 2: private base-stack credential files (in memory only; NEVER printed/logged)
        if include_base_stack_credentials:
            for cred_file, whitelist in (
                (cy_cred_path, _CANGYUAN_ENV_KEY_NAMES),
                (cy_img_path, _CANGYUAN_ENV_KEY_NAMES),
                (ad_cred_path, _AUTODL_ENV_KEY_NAMES),
            ):
                if cred_file.is_file():
                    raw_cred = dotenv_values(cred_file)
                    for key, val in raw_cred.items():
                        if key in whitelist and val is not None and val.strip():
                            merged[key] = val.strip()

        # Layer 3: workspace .env (or explicit env_file)
        ws_env = Path(env_file) if env_file else (paths.project_root / ".env")
        if ws_env.is_file():
            raw_ws = dotenv_values(ws_env)
            for key, val in raw_ws.items():
                if val is not None and val.strip():
                    merged[key] = val.strip()

        # Layer 4 (highest): live process environment
        all_known_keys = _ALLOWED_FALLBACK_KEY_NAMES | _CANGYUAN_ENV_KEY_NAMES | _AUTODL_ENV_KEY_NAMES
        for key, val in os.environ.items():
            if val and (key in all_known_keys or key.startswith("HARNESS_")):
                merged[key] = val.strip()

        def _secret(key: str) -> SecretStr | None:
            val = merged.get(key)
            return SecretStr(val) if val else None

        def _present(*keys: str) -> list[str]:
            return [k for k in keys if merged.get(k)]

        # Resolve Cangyuan config (image_keys.env CANGYUAN_IMAGE_API_KEY takes priority over credentials.env)
        cy_image_key = (
            _secret("CANGYUAN_IMAGE_API_KEY")
            or _secret("CANGYUAN_IMAGE_KEY")
            or _secret("CANGYUAN_API_KEY")
        )
        cy_vlm_key = _secret("CANGYUAN_VLM_API_KEY") or _secret("CANGYUAN_VISION_KEY")
        cy_present = _present(
            "CANGYUAN_DIRECT_BASE_URL",
            "CANGYUAN_CN_BASE_URL",
            "CANGYUAN_BASE_URL",
            "CANGYUAN_IMAGE_API_KEY",
            "CANGYUAN_IMAGE_KEY",
            "CANGYUAN_API_KEY",
            "CANGYUAN_GPT_OFFICIAL_API_KEY",
            "CANGYUAN_VLM_API_KEY",
            "CANGYUAN_VISION_KEY",
            "CANGYUAN_GROUP",
            "CANGYUAN_IMAGE_GROUP",
        )
        cangyuan_cfg = CangyuanConfig(
            direct_base_url=(
                merged.get("CANGYUAN_DIRECT_BASE_URL") or stack_spec.cangyuan_direct_base_url
            ).rstrip("/"),
            cn_base_url=(
                merged.get("CANGYUAN_CN_BASE_URL")
                or merged.get("CANGYUAN_BASE_URL")
                or stack_spec.cangyuan_cn_base_url
            ).rstrip("/"),
            image_api_key=cy_image_key,
            gpt_official_api_key=_secret("CANGYUAN_GPT_OFFICIAL_API_KEY"),
            vlm_api_key=cy_vlm_key,
            image_group=merged.get("CANGYUAN_IMAGE_GROUP"),
            vlm_group=merged.get("CANGYUAN_GROUP"),
            credentials_file=cy_cred_path,
            image_keys_file=cy_img_path,
            present_keys=cy_present,
        )

        # Resolve AutoDL config: AUTODL_COMFYUI_TOKEN > AUTODL_API_KEY > plain api_key / token files
        # Explicitly IGNORE legacy AUTODL_WORKFLOW_ID for default u24 / fast u08 selection!
        autodl_present = _present("AUTODL_BASE_URL", "AUTODL_COMFYUI_TOKEN", "AUTODL_API_KEY")
        autodl_key = _secret("AUTODL_COMFYUI_TOKEN") or _secret("AUTODL_API_KEY")
        if autodl_key is None and include_base_stack_credentials:
            for plain_name in ("api_key", "token"):
                plain_file = ad_cred_path.parent / plain_name
                if plain_file.is_file():
                    raw_tok = plain_file.read_text(encoding="utf-8").strip()
                    if raw_tok:
                        autodl_key = SecretStr(raw_tok)
                        autodl_present.append(f"~/.config/autodl/{plain_name}")
                        break

        resolved_fast_mode = (
            fast_mode
            if fast_mode is not None
            else _is_truthy_env(merged.get("HARNESS_FAST_MODE"), default=False)
        )
        resolved_allow_extra = (
            allow_extra_providers
            if allow_extra_providers is not None
            else _is_truthy_env(
                merged.get("HARNESS_ALLOW_EXTRA_PROVIDERS"),
                default=stack_spec.allow_extra_providers,
            )
        )
        # Hard guard: HypiHub ban cannot be silently relaxed if base_stack forbids it
        resolved_forbid_hypihub = bool(forbid_hypihub or stack_spec.forbid_hypihub)

        autodl_cfg = AutoDLConfig(
            base_url=(merged.get("AUTODL_BASE_URL") or stack_spec.autodl_base_url).rstrip("/"),
            api_key=autodl_key,
            default_workflow_id=stack_spec.autodl_default_workflow_id,
            fast_workflow_id=stack_spec.autodl_fast_workflow_id,
            fast_mode=resolved_fast_mode,
            credentials_file=ad_cred_path,
            ignored_legacy_workflow_env=merged.get("AUTODL_WORKFLOW_ID"),
            present_keys=autodl_present,
        )

        hypit_cfg = HypitConfig(
            command=stack_spec.hypit_command,
            verified_path=stack_spec.hypit_verified_path,
            forbid_hypihub=resolved_forbid_hypihub,
            skill_paths=list(stack_spec.hypit_skill_paths),
        )

        tf_cfg = TokensFactoryConfig(
            base_url=merged.get("TOKENSFACTORY_BASE_URL", "https://tokensfactory.cc").rstrip("/"),
            api_key=_secret("TOKENSFACTORY_API_KEY"),
            present_keys=_present("TOKENSFACTORY_BASE_URL", "TOKENSFACTORY_API_KEY"),
        )

        yunwu_key = (
            _secret("IMAGE_API_KEY")
            or _secret("YUNWU_API_KEY")
            or _secret("YUNWU_GEMINI_API_KEY")
        )
        yunwu_cfg = YunwuConfig(
            base_url=merged.get("YUNWU_BASE_URL", "https://yunwu.ai").rstrip("/"),
            api_key=yunwu_key,
            present_keys=_present(
                "IMAGE_API_KEY", "YUNWU_API_KEY", "YUNWU_GEMINI_API_KEY", "YUNWU_BASE_URL"
            ),
        )

        bltcy_cfg = BltcyConfig(
            base_url=merged.get("VIDEO_API_BASE_URL", "https://api.bltcy.ai").rstrip("/"),
            api_key=_secret("VIDEO_API_KEY"),
            watermark=False,
            present_keys=_present("VIDEO_API_KEY", "VIDEO_API_BASE_URL"),
        )

        r2_cfg = R2UploadConfig(
            upload_api_url=merged.get("UPLOAD_API_URL"),
            upload_api_key=_secret("UPLOAD_API_KEY"),
            upload_prefix=merged.get("UPLOAD_PREFIX", "consistency-harness"),
            r2_account_id=merged.get("R2_ACCOUNT_ID"),
            r2_bucket=merged.get("R2_BUCKET"),
            r2_public_domain=merged.get("R2_PUBLIC_DOMAIN"),
            s3_id=_secret("S3_ID"),
            s3_token=_secret("S3_token"),
            present_keys=_present(
                "UPLOAD_API_URL",
                "UPLOAD_API_KEY",
                "UPLOAD_PREFIX",
                "R2_ACCOUNT_ID",
                "R2_BUCKET",
                "R2_PUBLIC_DOMAIN",
                "S3_ID",
                "S3_token",
            ),
        )

        budget_cfg = BudgetGuardConfig(
            max_total_spend_cny=max_total_spend_cny,
            allow_live_apis=allow_live_apis,
            dry_run=dry_run,
            target_score=target_score,
            max_iterations_per_shot=max_iterations_per_shot,
            max_keyframe_attempts=max_keyframe_attempts,
            allow_hybrid_composite_fallback=allow_hybrid_composite_fallback,
        )

        config = cls(
            paths=paths,
            base_stack=stack_spec,
            forbid_hypihub=resolved_forbid_hypihub,
            allow_extra_providers=resolved_allow_extra,
            fast_mode=resolved_fast_mode,
            budget=budget_cfg,
            cangyuan=cangyuan_cfg,
            autodl=autodl_cfg,
            hypit=hypit_cfg,
            tokensfactory=tf_cfg,
            yunwu=yunwu_cfg,
            bltcy=bltcy_cfg,
            r2=r2_cfg,
            minimax_cli=MiniMaxCliConfig(),
        )

        from .model_profiles import apply_profile

        selected = model_profile or merged.get("HARNESS_MODEL_PROFILE") or "standard"
        # An environment-wide legacy opt-in cannot authorize a new destination.
        if allow_extra_providers is None and selected != "standard":
            config.allow_extra_providers = False
        return apply_profile(config, selected, merged)

    def provider_statuses(self) -> dict[str, ProviderStatus]:
        """Return secret-free status summary for base-stack and optional extra providers."""
        extra_note = (
            "Authorized for this session (--allow-extra-providers)."
            if self.allow_extra_providers
            else "Blocked by strict base-stack policy (pass --allow-extra-providers for session exception)."
        )
        vlm_note = (
            "Cangyuan Gemini VLM fallback ready."
            if (self.cangyuan.vlm_configured and not self.cangyuan.vlm_group_needs_rebind)
            else (
                "CANGYUAN_VISION_KEY bound to empty group 'LLM-Gemini-aistudio' (0 channels); "
                "rebind to 'LLM-Gemini-anti' or 'LLM-Gemini-vertex' via Ego Lite. "
                "Primary host agent-native Gemini vision remains 100% operational."
                if self.cangyuan.vlm_group_needs_rebind
                else "Cangyuan VLM fallback unset (primary host agent-native Gemini vision requires no key)."
            )
        )
        autodl_note = (
            f"AutoDL ComfyUI workflow={self.autodl.active_workflow_id} "
            f"({'fast/高速版' if self.autodl.fast_mode else 'default'}; "
            "legacy AUTODL_WORKFLOW_ID ignored)."
        )
        statuses = {
            "mock": ProviderStatus(
                name="mock",
                configured=True,
                notes="Offline deterministic synthetic PNG/MP4 provider (¥0).",
            ),
            "local_composite": ProviderStatus(
                name="local_composite",
                configured=shutil.which("ffmpeg") is not None,
                notes="Local FFmpeg packshot motion, assembly fallback & L5 alpha composite (¥0).",
            ),
            "hypit": ProviderStatus(
                name="hypit",
                configured=self.hypit.configured,
                present_env_keys=["hypit CLI"] if self.hypit.available else [],
                missing_env_keys=[] if self.hypit.available else ["hypit CLI"],
                notes=(
                    "Local-only Hypit SVML/SVS/SVRun assembly (`forbid_hypihub=True`; NO HypiHub)."
                    if self.hypit.available
                    else "Hypit CLI not found on PATH; deterministic FFmpeg fallback active."
                ),
            ),
            "cangyuan": ProviderStatus(
                name="cangyuan",
                configured=self.cangyuan.image_configured,
                present_env_keys=list(self.cangyuan.present_keys),
                missing_env_keys=[]
                if self.cangyuan.image_configured
                else ["CANGYUAN_IMAGE_API_KEY"],
                base_url=self.cangyuan.direct_base_url,
                notes=(
                    f"Image model={self.base_stack.cangyuan_image_default_model}, "
                    f"fallback={self.base_stack.cangyuan_image_fallback_model if self.base_stack.image_fallback_enabled else 'disabled'}."
                ),
            ),
            "cangyuan_vlm": ProviderStatus(
                name="cangyuan_vlm",
                configured=self.cangyuan.vlm_configured and not self.cangyuan.vlm_group_needs_rebind,
                present_env_keys=[
                    k
                    for k in self.cangyuan.present_keys
                    if "VLM" in k or "VISION" in k or k == "CANGYUAN_GROUP"
                ],
                missing_env_keys=[]
                if self.cangyuan.vlm_configured
                else ["CANGYUAN_VLM_API_KEY or CANGYUAN_VISION_KEY"],
                base_url=self.cangyuan.vision_base_url or self.cangyuan.direct_base_url,
                notes=vlm_note,
            ),
            "autodl": ProviderStatus(
                name="autodl",
                configured=self.autodl.configured,
                present_env_keys=list(self.autodl.present_keys),
                missing_env_keys=[]
                if self.autodl.configured
                else ["AUTODL_COMFYUI_TOKEN or AUTODL_API_KEY"],
                base_url=self.autodl.base_url,
                notes=autodl_note,
            ),
            "r2_upload": ProviderStatus(
                name="r2_upload",
                configured=self.r2.configured,
                present_env_keys=list(self.r2.present_keys),
                missing_env_keys=[]
                if self.r2.configured
                else ["UPLOAD_API_URL", "UPLOAD_API_KEY"],
                base_url=self.r2.upload_api_url,
                notes="Optional public HTTPS AssetHost staging for AutoDL ref_image_*/ref_audio_* URLs.",
            ),
            "tokensfactory": ProviderStatus(
                name="tokensfactory",
                configured=self.tokensfactory.configured,
                present_env_keys=list(self.tokensfactory.present_keys),
                missing_env_keys=[] if self.tokensfactory.configured else ["TOKENSFACTORY_API_KEY"],
                base_url=self.tokensfactory.base_url,
                notes=extra_note,
            ),
            "yunwu": ProviderStatus(
                name="yunwu",
                configured=self.yunwu.configured,
                present_env_keys=list(self.yunwu.present_keys),
                missing_env_keys=[]
                if self.yunwu.configured
                else ["IMAGE_API_KEY or YUNWU_API_KEY"],
                base_url=self.yunwu.base_url,
                notes=extra_note,
            ),
            "bltcy": ProviderStatus(
                name="bltcy",
                configured=self.bltcy.configured,
                present_env_keys=list(self.bltcy.present_keys),
                missing_env_keys=[] if self.bltcy.configured else ["VIDEO_API_KEY"],
                base_url=self.bltcy.base_url,
                notes=extra_note,
            ),
            "minimax_cli": ProviderStatus(
                name="minimax_cli",
                configured=self.minimax_cli.configured,
                present_env_keys=["~/.mmx/config.json"] if self.minimax_cli.configured else [],
                missing_env_keys=[] if self.minimax_cli.configured else ["mmx / ~/.mmx/config.json"],
                notes=extra_note,
            ),
        }
        for stage, key in self.channel_key_env.items():
            protocol = {"image": "cangyuan", "video": "autodl", "vision": "cangyuan_vlm"}[stage]
            status = statuses[protocol]
            status.present_env_keys = [key] if status.configured else []
            status.missing_env_keys = [] if status.configured else [key]
            status.notes = f"{stage} channel {self.base_stack.channel_names[stage]} (profile {self.base_stack.profile_name})."
        return statuses

    def safe_summary_dict(self) -> dict[str, Any]:
        """Serialize non-secret runtime settings for logging/diagnostics."""
        return {
            "project_root": str(self.paths.project_root),
            "runs_dir": str(self.paths.runs_dir),
            "base_stack": {
                "stack_name": self.base_stack.stack_name,
                "schema_version": self.base_stack.schema_version,
                "loaded_from_file": self.base_stack.loaded_from_file,
                "source_path": str(self.base_stack.source_path)
                if self.base_stack.source_path
                else None,
                "forbid_hypihub": self.forbid_hypihub,
                "allow_extra_providers": self.allow_extra_providers,
                "fast_mode": self.fast_mode,
                "autodl_active_workflow": self.autodl.active_workflow_id,
            },
            "budget": self.budget.model_dump(mode="json"),
            "providers": {
                k: v.model_dump(mode="json") for k, v in self.provider_statuses().items()
            },
        }


__all__ = [
    "DEFAULT_FALLBACK_ENV_PATHS",
    "DEFAULT_CANGYUAN_CREDENTIALS_PATH",
    "DEFAULT_CANGYUAN_IMAGE_KEYS_PATH",
    "DEFAULT_AUTODL_CREDENTIALS_PATH",
    "ALWAYS_ALLOWED_PROVIDERS",
    "LiveApiDisabledError",
    "BudgetExceededError",
    "HypiHubForbiddenError",
    "UnauthorizedProviderError",
    "assert_no_hypihub_in_value",
    "BaseStackSpec",
    "ProviderStatus",
    "CangyuanConfig",
    "AutoDLConfig",
    "HypitConfig",
    "TokensFactoryConfig",
    "YunwuConfig",
    "BltcyConfig",
    "R2UploadConfig",
    "MiniMaxCliConfig",
    "BudgetGuardConfig",
    "HarnessPaths",
    "HarnessConfig",
]
