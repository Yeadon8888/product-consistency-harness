"""Provider factory, strict base-stack `"auto"` routing, and secret-free `doctor()` diagnostics.

Strict default base stack (`config/base_stack.yaml`):
- Image    -> `cangyuan` (`gpt-image-2.6-sunburst` default -> `gemini-nano-banana-3` 2K fallback)
- Video    -> `autodl` (`minimax_h3_zm_u24` default; `minimax_h3_zm_u08` ONLY on `fast_mode=True`)
- VLM      -> `agent_native` (host Gemini multimodal reading) -> fallback `cangyuan` (`gemini-3.8-flash`)
- Assembly -> `hypit` local-only (NO HypiHub!) -> deterministic `local_composite` FFmpeg fallback

Policy guards:
- `forbid_hypihub=True` -> `HypiHubForbiddenError` whenever `"hypihub"` is requested or detected.
- `allow_extra_providers=False` -> `UnauthorizedProviderError` for `tokensfactory`, `yunwu`,
  `bltcy`, `minimax_cli`, etc., unless explicitly authorized via `--allow-extra-providers`.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Literal

from consistency_harness.config import (
    HarnessConfig,
    HypiHubForbiddenError,
    UnauthorizedProviderError,
)
from consistency_harness.models import ProviderName, VlmProviderName
from consistency_harness.providers.autodl import AutoDLVideoProvider
from consistency_harness.providers.base import (
    AssetHost,
    ImageProvider,
    ProviderConfigurationError,
    ReceiptLedger,
    VideoProvider,
    VLMAuditRequest,
    VLMAuditResult,
    VLMProvider,
)
from consistency_harness.providers.bltcy import BltcyVideoProvider, CloudflareR2AssetHost
from consistency_harness.providers.cangyuan import CangyuanImageProvider, CangyuanVLMProvider
from consistency_harness.providers.local_composite import LocalCompositeProvider
from consistency_harness.providers.minimax_cli import MiniMaxCliProvider
from consistency_harness.providers.mock import MockProvider
from consistency_harness.providers.tokensfactory import TokensFactoryProvider
from consistency_harness.providers.yunwu import YunwuProvider

ProviderKind = Literal["image", "video", "vlm", "assembly"]

_DOCTOR_BINARIES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("ffmpeg", ("-version",)),
    ("ffprobe", ("-version",)),
    ("swift", ("--version",)),
    ("tesseract", ("--version",)),
    ("hypit", ("--version",)),
    ("mmx", ("--version",)),
    ("uv", ("--version",)),
    ("python3", ("--version",)),
)


class AgentNativeVLMProvider:
    """Marker/adapter representing host agent-native Gemini multimodal inspection (¥0).

    When invoked directly via `audit_visual()`, returns a structured `VLMAuditResult`
    signaling `NEEDS_AGENT_VLM_REVIEW` so callers or `ConsistencyInspector` pause cleanly
    for host native multimodal reading followed by `consistency-harness apply-verdict`.
    """

    provider_name: VlmProviderName = VlmProviderName.AGENT_NATIVE
    default_model: str = "host-agent-native-gemini"

    def audit_visual(self, request: VLMAuditRequest | Any) -> VLMAuditResult:
        frames = list(
            getattr(request, "candidate_image_paths", None)
            or getattr(request, "sample_frame_paths", None)
            or []
        )
        return VLMAuditResult(
            provider=VlmProviderName.AGENT_NATIVE,
            model=self.default_model,
            summary=(
                "Awaiting host agent-native Gemini multimodal visual review. "
                "Inspect canonical_sheet.png + candidate MP4/contact_sheet.jpg natively "
                "and merge verdict via `consistency-harness apply-verdict`."
            ),
            dimension_scores={},
            defects=[],
            cost_cny=0.0,
            frames_inspected=len(frames),
            metadata={"review_status": "NEEDS_AGENT_VLM_REVIEW"},
        )


def _probe_binary(name: str, version_args: tuple[str, ...]) -> dict[str, Any]:
    path = shutil.which(name)
    if path is None:
        return {"available": False, "path": None, "version": None}
    version_line: str | None = None
    try:
        proc = subprocess.run(
            [path, *version_args],
            capture_output=True,
            text=True,
            timeout=2.5,
            check=False,
        )
        combined = (proc.stdout or proc.stderr or "").strip()
        if combined:
            version_line = combined.splitlines()[0].strip()[:120]
    except (OSError, subprocess.SubprocessError):
        version_line = None
    return {
        "available": True,
        "path": path,
        "version": version_line,
    }


class ProviderRegistry:
    """Factory & lifecycle holder for Image, Video, VLM providers and AssetHost."""

    def __init__(
        self,
        config: HarnessConfig,
        *,
        ledger: ReceiptLedger | None = None,
        ledger_path: Path | str | None = None,
        mock_provider: MockProvider | None = None,
    ) -> None:
        self.config = config
        self.ledger = ledger or ReceiptLedger(config, ledger_path=ledger_path)
        self._mock: MockProvider = mock_provider or MockProvider()
        self._agent_native: AgentNativeVLMProvider = AgentNativeVLMProvider()
        self._local_composite: LocalCompositeProvider | None = None
        self._cangyuan_image: CangyuanImageProvider | None = None
        self._cangyuan_vlm: CangyuanVLMProvider | None = None
        self._autodl: AutoDLVideoProvider | None = None
        self._tokensfactory: TokensFactoryProvider | None = None
        self._yunwu: YunwuProvider | None = None
        self._bltcy: BltcyVideoProvider | None = None
        self._r2: CloudflareR2AssetHost | None = None
        self._minimax_cli: MiniMaxCliProvider | None = None

    def resolve_provider_name(
        self,
        kind: ProviderKind,
        name: str | ProviderName | VlmProviderName = "auto",
    ) -> str:
        """Resolve `"auto"` or an explicit provider name while enforcing base-stack policy."""
        normalized = str(name or "auto").strip().lower()
        if normalized == "agent-native":
            normalized = VlmProviderName.AGENT_NATIVE.value
        elif normalized == "autodl_comfyui":
            normalized = ProviderName.AUTODL.value

        # Always enforce HypiHub ban & strict allowlist before resolving
        self.config.validate_provider_allowed(normalized)

        if normalized != "auto":
            return normalized

        if kind == "assembly":
            if self.config.hypit.available:
                return ProviderName.HYPIT.value
            return ProviderName.LOCAL_COMPOSITE.value

        # Pin named profiles to their adapters even when an unrelated account is configured.
        if self.config.base_stack.profile_name != "standard":
            return {"image": ProviderName.CANGYUAN.value, "video": ProviderName.AUTODL.value,
                    "vlm": VlmProviderName.AGENT_NATIVE.value}[kind]

        if kind == "image":
            if self.config.cangyuan.image_configured:
                return ProviderName.CANGYUAN.value
            if self.config.allow_extra_providers:
                if self.config.tokensfactory.configured:
                    return ProviderName.TOKENSFACTORY.value
                if self.config.minimax_cli.configured:
                    return ProviderName.MINIMAX_CLI.value
                if self.config.yunwu.configured:
                    return ProviderName.YUNWU.value
            if shutil.which("ffmpeg") is not None:
                return ProviderName.LOCAL_COMPOSITE.value
            return ProviderName.MOCK.value

        if kind == "video":
            if self.config.autodl.configured:
                return ProviderName.AUTODL.value
            if self.config.allow_extra_providers:
                if self.config.tokensfactory.configured:
                    return ProviderName.TOKENSFACTORY.value
                if self.config.bltcy.configured:
                    return ProviderName.BLTCY.value
                if self.config.minimax_cli.configured:
                    return ProviderName.MINIMAX_CLI.value
            if shutil.which("ffmpeg") is not None:
                return ProviderName.LOCAL_COMPOSITE.value
            return ProviderName.MOCK.value

        # kind == "vlm": Host agent-native Gemini FIRST, Cangyuan Gemini fallback!
        if not self.config.allow_extra_providers:
            return VlmProviderName.AGENT_NATIVE.value

        if self.config.cangyuan.vlm_configured and not self.config.cangyuan.vlm_group_needs_rebind:
            return VlmProviderName.CANGYUAN.value
        if self.config.tokensfactory.configured:
            return VlmProviderName.TOKENSFACTORY.value
        if self.config.minimax_cli.configured:
            return VlmProviderName.MINIMAX_CLI.value
        if self.config.yunwu.configured:
            return VlmProviderName.YUNWU.value
        return VlmProviderName.AGENT_NATIVE.value

    def get_asset_host(self) -> AssetHost:
        if self._r2 is None:
            self._r2 = CloudflareR2AssetHost(self.config)
        return self._r2

    def _get_local_composite(self) -> LocalCompositeProvider:
        if self._local_composite is None:
            self._local_composite = LocalCompositeProvider()
        return self._local_composite

    def _get_cangyuan_image(self) -> CangyuanImageProvider:
        if self._cangyuan_image is None:
            self._cangyuan_image = CangyuanImageProvider(self.config, ledger=self.ledger)
        return self._cangyuan_image

    def _get_cangyuan_vlm(self) -> CangyuanVLMProvider:
        if self._cangyuan_vlm is None:
            self._cangyuan_vlm = CangyuanVLMProvider(self.config, ledger=self.ledger)
        return self._cangyuan_vlm

    def _get_autodl(self) -> AutoDLVideoProvider:
        if self._autodl is None:
            host = self.get_asset_host() if self.config.r2.configured else None
            self._autodl = AutoDLVideoProvider(
                self.config,
                ledger=self.ledger,
                asset_host=host,
            )
        return self._autodl

    def _get_tokensfactory(self) -> TokensFactoryProvider:
        if self._tokensfactory is None:
            self._tokensfactory = TokensFactoryProvider(self.config, ledger=self.ledger)
        return self._tokensfactory

    def _get_yunwu(self) -> YunwuProvider:
        if self._yunwu is None:
            self._yunwu = YunwuProvider(self.config, ledger=self.ledger)
        return self._yunwu

    def _get_bltcy(self) -> BltcyVideoProvider:
        if self._bltcy is None:
            self._bltcy = BltcyVideoProvider(
                self.config,
                ledger=self.ledger,
                asset_host=self.get_asset_host(),
            )
        return self._bltcy

    def _get_minimax_cli(self) -> MiniMaxCliProvider:
        if self._minimax_cli is None:
            self._minimax_cli = MiniMaxCliProvider(self.config, ledger=self.ledger)
        return self._minimax_cli

    def get_image_provider(self, name: str | ProviderName = "auto") -> ImageProvider:
        resolved = self.resolve_provider_name("image", name)
        if resolved == ProviderName.MOCK.value:
            return self._mock
        if resolved == ProviderName.LOCAL_COMPOSITE.value:
            return self._get_local_composite()
        if resolved == ProviderName.CANGYUAN.value:
            return self._get_cangyuan_image()
        if resolved == ProviderName.TOKENSFACTORY.value:
            return self._get_tokensfactory()
        if resolved == ProviderName.YUNWU.value:
            return self._get_yunwu()
        if resolved == ProviderName.MINIMAX_CLI.value:
            return self._get_minimax_cli()
        raise ProviderConfigurationError(
            f"Unsupported image provider '{name}' (resolved '{resolved}').",
            provider=resolved,
        )

    def get_video_provider(self, name: str | ProviderName = "auto") -> VideoProvider:
        resolved = self.resolve_provider_name("video", name)
        if resolved == ProviderName.MOCK.value:
            return self._mock
        if resolved == ProviderName.LOCAL_COMPOSITE.value:
            return self._get_local_composite()
        if resolved == ProviderName.AUTODL.value:
            return self._get_autodl()
        if resolved == ProviderName.TOKENSFACTORY.value:
            return self._get_tokensfactory()
        if resolved == ProviderName.BLTCY.value:
            return self._get_bltcy()
        if resolved == ProviderName.MINIMAX_CLI.value:
            return self._get_minimax_cli()
        raise ProviderConfigurationError(
            f"Unsupported video provider '{name}' (resolved '{resolved}').",
            provider=resolved,
        )

    def get_vlm_provider(
        self,
        name: str | ProviderName | VlmProviderName = "auto",
    ) -> VLMProvider:
        resolved = self.resolve_provider_name("vlm", name)
        if resolved == VlmProviderName.MOCK.value:
            return self._mock
        if resolved == VlmProviderName.AGENT_NATIVE.value:
            return self._agent_native
        if resolved == VlmProviderName.CANGYUAN.value:
            return self._get_cangyuan_vlm()
        if resolved == VlmProviderName.TOKENSFACTORY.value:
            return self._get_tokensfactory()
        if resolved == VlmProviderName.YUNWU.value:
            return self._get_yunwu()
        if resolved == VlmProviderName.MINIMAX_CLI.value:
            return self._get_minimax_cli()
        raise ProviderConfigurationError(
            f"Unsupported VLM provider '{name}' (resolved '{resolved}').",
            provider=resolved,
        )

    def doctor(self, *, strict_base_stack: bool = False) -> dict[str, Any]:
        """Return secret-free host readiness report (binaries, base-stack checks, provider env presence)."""
        binaries = {
            bin_name: _probe_binary(bin_name, args) for bin_name, args in _DOCTOR_BINARIES
        }
        provider_statuses = {
            name: status.model_dump(mode="json")
            for name, status in self.config.provider_statuses().items()
        }
        auto_routing = {
            "image": self.resolve_provider_name("image", "auto"),
            "video": self.resolve_provider_name("video", "auto"),
            "vlm": self.resolve_provider_name("vlm", "auto"),
            "vlm_fallback": VlmProviderName.CANGYUAN.value,
            "assembly": self.resolve_provider_name("assembly", "auto"),
            "autodl_workflow": self.config.autodl.active_workflow_id,
            "cangyuan_image_default": self.config.base_stack.cangyuan_image_default_model,
            "cangyuan_image_fallback": (self.config.base_stack.cangyuan_image_fallback_model
                                         if self.config.base_stack.image_fallback_enabled else None),
        }
        ready_for_offline = bool(
            binaries["ffmpeg"]["available"] and binaries["ffprobe"]["available"]
        )
        base_live_ready = bool(
            self.config.cangyuan.image_configured and self.config.autodl.configured and self.config.r2.configured
        )
        extra_live_ready = self.config.base_stack.profile_name == "standard" and self.config.allow_extra_providers and any(
            provider_statuses[k]["configured"]
            for k in ("tokensfactory", "bltcy", "minimax_cli")
            if k in provider_statuses
        )

        # Strict Base-Stack Readiness Checks (secret-free!)
        hypihub_env_detected = bool(os.environ.get("HYPIT_HUB_API_KEY", "").strip())
        hypit_skills = self.config.hypit.installed_skill_paths
        cy_cred_exists = self.config.cangyuan.credentials_file.is_file()
        cy_img_exists = self.config.cangyuan.image_keys_file.is_file()
        ad_cred_exists = self.config.autodl.credentials_file.is_file()
        ocr_ready = bool(binaries["swift"]["available"] or binaries["tesseract"]["available"])

        strict_issues: list[str] = []
        strict_warnings: list[str] = []

        if not self.config.base_stack.loaded_from_file:
            strict_issues.append("config/base_stack.yaml not found or failed to load.")
        if not self.config.forbid_hypihub:
            strict_issues.append("Policy violation: forbid_hypihub MUST be True.")
        if hypihub_env_detected:
            strict_issues.append("Policy violation: HYPIT_HUB_API_KEY detected in environment.")
        if any("hypihub" in str(v).lower() for v in auto_routing.values()):
            strict_issues.append("Policy violation: HypiHub appears in auto_routing.")
        if not binaries["ffmpeg"]["available"] or not binaries["ffprobe"]["available"]:
            strict_issues.append("Missing required ffmpeg/ffprobe binaries.")
        if not ocr_ready:
            strict_issues.append("Missing local OCR engine (swift Vision or tesseract).")
        if not binaries["hypit"]["available"]:
            strict_issues.append("Hypit CLI binary not found on PATH.")
        if not hypit_skills:
            strict_issues.append("Hypit Agent Skill directory not found (~/.agents/skills/hypit or ~/.gemini/config/skills/hypit).")
        for stage, key in self.config.channel_key_env.items():
            adapter = {"image": "cangyuan", "video": "autodl", "vision": "cangyuan_vlm"}[stage]
            if not provider_statuses[adapter]["configured"]:
                (strict_warnings if stage == "vision" else strict_issues).append(
                    f"Missing {stage} channel credential: {key}."
                )
        if "image" not in self.config.channel_key_env and not cy_img_exists and not self.config.cangyuan.image_configured:
            strict_issues.append(f"Missing Cangyuan image credentials ({self.config.cangyuan.image_keys_file}).")
        if not cy_cred_exists:
            strict_warnings.append(f"Cangyuan credentials file absent ({self.config.cangyuan.credentials_file}).")
        if "video" not in self.config.channel_key_env and not ad_cred_exists and not self.config.autodl.configured:
            strict_issues.append(f"Missing AutoDL credentials ({self.config.autodl.credentials_file}).")
        if not self.config.r2.configured:
            strict_warnings.append("AutoDL needs a configured staging host for local product references.")
        if self.config.cangyuan.vlm_group_needs_rebind:
            strict_warnings.append(
                "CANGYUAN_VISION_KEY is bound to empty group 'LLM-Gemini-aistudio'; "
                "rebind to 'LLM-Gemini-anti' or 'LLM-Gemini-vertex' for API VLM fallback "
                "(primary host agent-native Gemini vision is ready at ¥0)."
            )

        base_stack_report = {
            "stack_name": self.config.base_stack.stack_name,
            "config_loaded": self.config.base_stack.loaded_from_file,
            "config_path": str(self.config.base_stack.source_path)
            if self.config.base_stack.source_path
            else None,
            "forbid_hypihub": self.config.forbid_hypihub,
            "allow_extra_providers": self.config.allow_extra_providers,
            "fast_mode": self.config.fast_mode,
            "hypihub_zero_routing_verified": (not hypihub_env_detected) and self.config.forbid_hypihub,
            "hypit_cli_ready": bool(binaries["hypit"]["available"]),
            "hypit_skills_installed": hypit_skills,
            "credential_files": {
                "cangyuan_credentials": {
                    "path": str(self.config.cangyuan.credentials_file),
                    "exists": cy_cred_exists,
                },
                "cangyuan_image_keys": {
                    "path": str(self.config.cangyuan.image_keys_file),
                    "exists": cy_img_exists,
                },
                "autodl_credentials": {
                    "path": str(self.config.autodl.credentials_file),
                    "exists": ad_cred_exists,
                },
            },
            "strict_passed": len(strict_issues) == 0,
            "issues": strict_issues,
            "warnings": strict_warnings,
        }

        return {
            "ready_for_offline": ready_for_offline,
            "ready_for_live": ready_for_offline and (base_live_ready or extra_live_ready),
            "ocr_ready": ocr_ready,
            "strict_base_stack_requested": strict_base_stack,
            "strict_base_stack_passed": base_stack_report["strict_passed"],
            "base_stack": base_stack_report,
            "binaries": binaries,
            "providers": provider_statuses,
            "auto_routing": auto_routing,
            "model_profiles": self.config.profile_names,
            "model_route": self.config.base_stack.route_summary(self.config.fast_mode),
            "budget_guard": {
                "allow_live_apis": self.config.budget.allow_live_apis,
                "dry_run": self.config.budget.dry_run,
                "max_total_spend_cny": self.config.budget.max_total_spend_cny,
                "spent_cny": self.ledger.spent_cny,
                "remaining_cny": self.ledger.remaining_cny,
            },
        }


__all__ = [
    "ProviderKind",
    "AgentNativeVLMProvider",
    "ProviderRegistry",
    "HypiHubForbiddenError",
    "UnauthorizedProviderError",
]
