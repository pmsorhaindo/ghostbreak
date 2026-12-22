"""The ``groove`` param shared by the methods that generate or write patterns."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from ghostbreak.generator import GrooveTemplate
from ghostbreak.groove import GrooveProfile, find_profile, read_private_pool
from ghostbreak.rpc import params as p
from ghostbreak.rpc.errors import STORE_ERROR, RpcError, invalid_params


@dataclass(frozen=True)
class GrooveChoice:
    """A parsed ``groove`` object. No template means the style's own."""

    template: GrooveTemplate | None
    intensity: Any
    seed: Any


def learned_profiles() -> dict[str, GrooveProfile]:
    """The learned templates. A damaged pool is a store error, never an empty one."""

    try:
        return read_private_pool()
    except (OSError, ValueError):
        raise RpcError(
            STORE_ERROR, data={"detail": "the learned groove templates could not be read"}
        ) from None


def profile_named(template_id: Any) -> GrooveProfile:
    """The template with this id: subgenres, then styles, then learned."""

    return find_profile(template_id, learned_profiles())


def parse_groove(groove: Mapping[str, Any], default: float | None) -> GrooveChoice:
    """Read ``{template, intensity, seed}``. ``default`` ``None`` requires an intensity.

    A template without an intensity would do nothing where the default is 0, so
    that is an error too. Both numbers are checked here, so a groove that every
    slot overrides is still refused when malformed.
    """

    p.take(groove, set(), {"template", "intensity", "seed"})
    template_id = groove.get("template")
    if "intensity" not in groove and (default is None or (template_id is not None and not default)):
        raise invalid_params("groove needs an intensity from 0 to 1")
    intensity, seed = groove.get("intensity", default), groove.get("seed")
    if isinstance(intensity, bool) or not isinstance(intensity, (int, float)):
        raise invalid_params("groove intensity must be a number from 0 to 1")
    if not 0 <= intensity <= 1:  # NaN fails this too.
        raise invalid_params("groove intensity must be a number from 0 to 1")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
        raise invalid_params("groove seed must be an integer")
    return GrooveChoice(
        None if template_id is None else profile_named(template_id).template,
        intensity,
        seed,
    )
