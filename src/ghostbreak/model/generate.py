"""Generate a bank of PatternDocument v1 objects from the seeded generator."""

from __future__ import annotations

from collections.abc import Sequence

from ghostbreak.generator import GrooveTemplate, apply_groove, generate_bank, get_template
from ghostbreak.model.pattern_doc import Groove, PatternDocument, Provenance

GENERATOR_NAME = "generate_bank"


def generate_pattern_bank(
    seed: int,
    count: int = 16,
    styles: Sequence[str] | None = None,
    *,
    groove_seed: int | None = None,
    groove_intensity: float = 0.0,
    groove_template: GrooveTemplate | None = None,
) -> list[PatternDocument]:
    """Return 1 to 16 distinct documents from ``generate_bank(seed, count, styles)``.

    With a positive ``groove_intensity``, each pattern also carries the
    ``groove_offsets`` micro-timing as ``micro_ticks``. ``groove_seed`` defaults
    to ``seed``. Provenance records the generator and seed.

    ``groove_template`` replaces the per-style defaults on every pattern. One
    with a ``feel`` (mined, or from ``ghostbreak.groove``) also shapes velocity.
    """

    breaks = generate_bank(seed, count, styles)
    if groove_seed is not None and (
        isinstance(groove_seed, bool) or not isinstance(groove_seed, int)
    ):
        raise TypeError("groove_seed must be an integer")
    if isinstance(groove_intensity, bool) or not isinstance(groove_intensity, (int, float)):
        raise TypeError("groove_intensity must be a number")
    if groove_template is not None and not isinstance(groove_template, GrooveTemplate):
        raise TypeError("groove_template must be a GrooveTemplate or None")
    seed_for_groove = seed if groove_seed is None else groove_seed

    documents = []
    for index, brk in enumerate(breaks):
        offsets = {}
        groove = Groove()
        if groove_intensity:
            template = get_template(brk.style) if groove_template is None else groove_template
            brk, offsets = apply_groove(
                brk, seed=seed_for_groove, intensity=groove_intensity, pattern_index=index,
                template=template,
            )
            groove = Groove(
                "generated",
                seed=seed_for_groove,
                intensity=groove_intensity,
                pattern_index=index,
                template_id=template.id,
            )
        documents.append(
            PatternDocument.from_break(
                brk,
                offsets,
                groove=groove,
                provenance=Provenance(generator=GENERATOR_NAME, seed=seed),
            )
        )
    return documents
