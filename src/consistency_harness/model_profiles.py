"""Resolve named routing profiles into the contracts consumed by existing adapters."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Annotated, Literal
from urllib.parse import urlsplit

import yaml
from pydantic import BaseModel, ConfigDict, Field, SecretStr, ValidationError, model_validator

from .config import BaseStackSpec, HarnessConfig, assert_no_hypihub_in_value
from .schema_utils import get_project_root

Name = Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,47}$")]
ModelId = Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.:/-]{0,79}$")]
Price = Annotated[float, Field(ge=0, allow_inf_nan=False)]


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True, strict=True)


class Channel(Settings):
    name: Name
    request_path: str | None = None
    poll_path: str | None = None
    authorization: Literal["raw", "bearer"] | None = None
    base_url: str
    key_env: str = Field(pattern=r"^HARNESS_CHANNEL_[A-Z0-9_]+_KEY$")

    @model_validator(mode="after")
    def valid_endpoint(self):
        url = urlsplit(self.base_url)
        for path in (self.request_path, self.poll_path):
            if path is not None and not re.fullmatch(r"/[a-zA-Z0-9_./{}-]+", path):
                raise ValueError("Invalid channel path.")
        if (url.scheme != "https" or not url.hostname or url.username is not None
                or url.query or url.fragment or any(c.isspace() for c in self.base_url)
                or "\\" in self.base_url or url.hostname.rstrip(".").endswith("hypit.ai")):
            raise ValueError("Channel requires an HTTPS base URL without credentials, query or fragment.")
        return self


class ImageRoute(Settings):
    variant: Literal["default", "fast_layout", "fallback"] = "default"
    channel: Channel | None = None
    model: ModelId | None = None
    cost_cny: Price | None = None
    max_refs: int | None = Field(default=None, ge=1)
    payload: Literal["png", "quality"] = "png"

    @model_validator(mode="after")
    def validate_model(self):
        if self.model:
            if self.variant != "default" or self.cost_cny is None or self.max_refs is None:
                raise ValueError("Custom image model requires cost_cny, max_refs and no variant.")
        elif self.model_fields_set - {"variant"}:
            raise ValueError("Choose a built-in variant or configure a complete custom image model.")
        return self


Workflow = Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,79}$")]


class VideoRoute(Settings):
    channel: Channel | None = None
    model: Workflow
    fast_model: Workflow | None = None
    cost_cny_per_sec: Price
    max_refs: int = Field(ge=1, le=9)
    max_seconds: int = Field(ge=1, le=15)
    resolutions: list[str] = Field(min_length=1)


class VisionRoute(Settings):
    channel: Channel | None = None
    model: ModelId
    cost_cny: Price


class Profile(Settings):
    image: ImageRoute | None = None
    video: VideoRoute | None = None
    vision: VisionRoute | None = None


class Catalog(Settings):
    profiles: dict[Name, Profile]


def load_profiles(root: Path) -> dict[str, Profile]:
    base = root / "config/model_profiles.yaml"
    if not base.is_file():
        base = get_project_root() / "config/model_profiles.yaml"
    result = {}
    for source in (base, root / "config/model_profiles.local.yaml"):
        if not source.is_file():
            continue
        try:
            raw = yaml.safe_load(source.read_text(encoding="utf-8"))
            assert_no_hypihub_in_value(raw, context="model profiles")
            catalog = Catalog.model_validate(raw)
        except yaml.YAMLError:
            raise ValueError(f"Invalid YAML in {source.name}.") from None
        except ValidationError as exc:
            issue = exc.errors(include_input=False)[0]
            loc = ".".join(map(str, issue["loc"]))
            raise ValueError(f"Invalid {source.name} field {loc} ({issue['type']}).") from None
        if result.keys() & catalog.profiles.keys():
            raise ValueError("Model profile names must be unique across shared and private configs.")
        result.update(catalog.profiles)
    result.setdefault("standard", Profile())
    if result["standard"] != Profile():
        raise ValueError("standard is reserved for the base stack.")
    return result


def apply_profile(cfg: HarnessConfig, name: str, env: dict[str, str]) -> HarnessConfig:
    profiles = load_profiles(cfg.paths.project_root)
    if name not in profiles:
        raise ValueError("Unknown model profile. Available: " + ", ".join(profiles))
    profile = profiles[name]
    spec = cfg.base_stack
    spec.profile_name = name
    cfg.profile_names = list(profiles)
    cfg.cangyuan.vision_base_url = cfg.cangyuan.direct_base_url
    # Preserve the existing adapter protocol, isolate credentials for each new host.
    for stage in ("image", "video", "vision"):
        route = getattr(profile, stage)
        if not route or not route.channel:
            continue
        channel = route.channel
        if channel.request_path:
            expected = "{workflow_id}" if stage == "video" else ""
            path = channel.request_path
            rest = path.replace(expected, "", 1) if expected else path
            if (expected and expected not in path) or "{" in rest or "}" in rest:
                raise ValueError(f"Invalid {stage} request path template.")
            if stage == "video":
                spec.autodl_submit_path = path
            elif stage == "image":
                spec.cangyuan_image_generate_path = path
            else:
                spec.cangyuan_vlm_openai_chat_path = path
        if channel.poll_path:
            rest = channel.poll_path.replace("{task_id}", "", 1)
            if stage == "vision" or "{task_id}" not in channel.poll_path or "{" in rest or "}" in rest:
                raise ValueError(f"Invalid {stage} poll path template.")
            if stage == "video":
                spec.autodl_poll_path = channel.poll_path
            else:
                spec.cangyuan_image_poll_path = channel.poll_path
        if channel.authorization:
            spec.channel_auth[stage] = channel.authorization
        spec.channel_names[stage] = channel.name
        spec.external_stages.append(stage)
        cfg.channel_key_env[stage] = channel.key_env
        value = env.get(channel.key_env)
        key = SecretStr(value) if value else None
        url = channel.base_url.rstrip("/")
        if stage == "image":
            spec.cangyuan_direct_base_url = url
            cfg.cangyuan.direct_base_url, cfg.cangyuan.image_api_key = url, key
            cfg.cangyuan.gpt_official_api_key = None
        elif stage == "vision":
            cfg.cangyuan.vision_base_url = url
            cfg.cangyuan.vlm_api_key = key
            cfg.cangyuan.vlm_group = None
        else:
            spec.autodl_base_url = url
            cfg.autodl.base_url, cfg.autodl.api_key = url, key

    if image := profile.image:
        if image.model:
            spec.cangyuan_image_default_model = image.model
            spec.cangyuan_image_default_cost_cny = image.cost_cny
            spec.cangyuan_image_default_max_refs = image.max_refs
            spec.image_payload = image.payload
            spec.image_fallback_enabled = False
        elif image.variant == "fast_layout":
            spec.cangyuan_image_default_model = spec.cangyuan_image_fast_model
            layout = spec.raw.get("image_generation", {}).get("default_model_variants", {}).get("fast_layout", {})
            spec.cangyuan_image_default_cost_cny = float(layout.get("estimated_cost_cny", spec.cangyuan_image_default_cost_cny))
            spec.cangyuan_image_default_max_refs = int(layout.get("max_reference_images", spec.cangyuan_image_default_max_refs))
        elif image.variant == "fallback":
            spec.cangyuan_image_default_model = spec.cangyuan_image_fallback_model
            spec.cangyuan_image_default_cost_cny = spec.cangyuan_image_fallback_cost_cny
            spec.cangyuan_image_default_max_refs = spec.cangyuan_image_fallback_max_refs
            spec.image_payload = "quality"
            spec.image_fallback_enabled = False

    if video := profile.video:
        if video.model == spec.autodl_fast_workflow_id or video.model == video.fast_model:
            raise ValueError("The fast workflow cannot be the standard workflow.")
        if not set(video.resolutions).issubset(spec.autodl_allowed_resolutions):
            raise ValueError("Unsupported video resolution in model profile.")
        spec.autodl_default_workflow_id = cfg.autodl.default_workflow_id = video.model
        spec.autodl_fast_workflow_id = cfg.autodl.fast_workflow_id = video.fast_model or ""
        spec.autodl_max_ref_images = video.max_refs
        spec.autodl_max_duration_sec = video.max_seconds
        spec.autodl_allowed_resolutions = list(video.resolutions)
        spec.autodl_pricing_cny_per_sec = {
            size: {period: video.cost_cny_per_sec for period in prices}
            for size, prices in spec.autodl_pricing_cny_per_sec.items()
        }
    if vision := profile.vision:
        spec.cangyuan_vlm_default_model = vision.model
        spec.vision_cost_cny = vision.cost_cny
    if cfg.fast_mode and not spec.autodl_fast_workflow_id:
        raise ValueError("This profile has no fast workflow. Remove --fast or configure fast_model.")
    if spec.external_stages and cfg.budget.allow_live_apis and not cfg.budget.dry_run:
        cfg.require_channel_access()
    # Pin non-secret destinations and capability limits, including env overrides.
    effective = {
        "profile": profile.model_dump(),
        "image": cfg.cangyuan.direct_base_url, "video": cfg.autodl.base_url,
        "vision": cfg.cangyuan.vision_base_url,
        "contract": spec.model_dump(include={
            k for k in BaseStackSpec.model_fields
            if k.startswith(("autodl_", "cangyuan_")) and not k.endswith(("credentials_path", "keys_path"))
        }),
    }
    spec.profile_digest = hashlib.sha256(json.dumps(effective, sort_keys=True).encode()).hexdigest()
    return cfg
