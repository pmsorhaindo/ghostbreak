"""Generate PatternDocument v1 objects, and put a groove on existing ones."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

from ghostbreak.generator import (
    Break, GrooveTemplate, apply_groove, generate_bank, get_template, groove_offsets,
)
from ghostbreak.generator.groove import _validate_groove
from ghostbreak.model.pattern_doc import BREAK_STEPS, Groove, PatternDocument, Provenance
from ghostbreak.project.breakbeat import Hit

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


def groove_document(
    document: PatternDocument,
    template: GrooveTemplate | None = None,
    *,
    intensity: float,
    seed: int | None = None,
    pattern_index: int = 0,
) -> PatternDocument:
    """Return ``document`` with the template's timing and dynamics.

    ``template`` defaults to the document's style and ``seed`` to the seed the
    document was generated from. A family generated on the grid and grooved here
    plays exactly like one generated with the same template. Trig conditions,
    locks and the auxiliary tracks 5 to 8 stay as they are. ``intensity`` 0
    returns the document itself.

    Dynamics cannot be applied twice, so a pattern that already carries more
    than a style default's timing raises ``ValueError``.
    """

    if not isinstance(document, PatternDocument):
        raise TypeError("document must be a PatternDocument")
    if template is not None and not isinstance(template, GrooveTemplate):
        raise TypeError("template must be a GrooveTemplate or None")
    if seed is None:
        seed = document.provenance.seed or 0
    _validate_groove(seed, intensity)
    if isinstance(pattern_index, bool) or not isinstance(pattern_index, int):
        raise TypeError("pattern_index must be an integer")
    if pattern_index < 0:
        raise ValueError("pattern_index must be non-negative")
    if intensity == 0:
        return document
    if template is None:
        template = get_template(document.style)
    if document.length != BREAK_STEPS:
        raise ValueError(f"only {BREAK_STEPS}-step patterns can be grooved")
    grooved_tracks = len(template.push_pull)
    # Silent steps count too: one sharing a place with a trig would take its velocity.
    places = [
        (track.index, step.step)
        for track in document.tracks
        if track.index < grooved_tracks
        for step in track.steps
    ]
    if len(set(places)) != len(places):
        raise ValueError("a pattern with stacked trigs cannot be grooved")
    trigs = sorted(
        (step.step, track.index, step.velocity)
        for track in document.tracks
        for step in track.steps
        if track.index < grooved_tracks and step.velocity
    )
    # Documents need not name a generator style, and an explicit template needs none.
    pattern = Break(
        document.style, document.bpm_hint, tuple(Hit(t, step, v) for step, t, v in trigs)
    )
    if not _velocities_are_generated(document, pattern):
        raise ValueError(
            "the pattern already has a groove; start from one generated with groove intensity 0"
        )
    shaped, offsets = apply_groove(
        pattern, seed=seed, intensity=intensity, pattern_index=pattern_index, template=template
    )
    velocities = {(hit.track, hit.step): hit.velocity for hit in shaped.hits}
    return replace(
        document,
        tracks=tuple(
            replace(
                track,
                steps=tuple(
                    replace(
                        step,
                        velocity=velocities[track.index, step.step],
                        micro_ticks=offsets.get((track.index, step.step), 0),
                    )
                    if (track.index, step.step) in velocities
                    else step
                    for step in track.steps
                ),
            )
            for track in document.tracks
        ),
        groove=Groove(
            "generated", seed=seed, intensity=intensity, pattern_index=pattern_index,
            template_id=template.id,
        ),
        provenance=replace(document.provenance, parent_id=document.id),
    )


def _velocities_are_generated(document: PatternDocument, pattern: Break) -> bool:
    """Whether the document is on the grid or holds only a style default's timing.

    The style defaults have no feel, so they leave velocities as generated, and
    no template with a feel may take a style's id (the generator refuses one and
    built-ins win every lookup). A recorded style id therefore proves the
    velocities untouched. The recorded ticks must still be what that style
    writes, so hand-edited timing is refused too.
    """

    groove, offsets = document.groove, document.offsets()
    if groove.source == "none":
        return not offsets
    if groove.source != "generated" or groove.seed is None or groove.intensity is None:
        return False
    try:
        template = get_template(groove.template_id or document.style)
    except ValueError:
        return False
    return offsets == groove_offsets(
        pattern, seed=groove.seed, intensity=groove.intensity,
        pattern_index=groove.pattern_index or 0, template=template,
    )
