"""Generate PatternDocument v1 objects, and put a groove on existing ones."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, replace

from ghostbreak.generator import (
    STYLES, Break, GeneratorParams, GrooveTemplate, apply_groove, generate_bank,
    get_template, groove_offsets,
)
from ghostbreak.generator.groove import _validate_groove
from ghostbreak.model.pattern_doc import BREAK_STEPS, Groove, PatternDocument, Provenance
from ghostbreak.project.breakbeat import Hit

GENERATOR_NAME = "generate_bank"
# ``meta`` key naming where a document sits in its generated bank. It is not part
# of the pattern id, and it is checked by regenerating, never trusted.
BANK_META = "bank_generation"


def generate_pattern_bank(
    seed: int,
    count: int = 16,
    styles: Sequence[str] | None = None,
    *,
    params: GeneratorParams | None = None,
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

    ``meta[BANK_META]`` records the style order, count, index and any explicit
    ``params`` so the pattern can be grooved later (:func:`groove_document`).
    """

    breaks = generate_bank(seed, count, styles, params=params)
    # Only the first ``count`` styles are ever used.
    style_order = list(STYLES if styles is None else styles)[:count]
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
        record = {"styles": style_order, "count": count, "index": index}
        if params is not None:
            record["params"] = asdict(params)
        documents.append(
            PatternDocument.from_break(
                brk,
                offsets,
                groove=groove,
                provenance=Provenance(generator=GENERATOR_NAME, seed=seed),
                meta={BANK_META: record},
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

    The style defaults have no feel, so they leave velocities as generated. A
    recorded style id is not proof of that on its own: an older version let a
    learned feel take a style's id, and at low intensity its timing can round
    away entirely. So the velocities must also be exactly what the recorded
    generator writes before any groove (:func:`_generated_hits`), and the ticks
    what the style writes, so hand-edited timing is refused too.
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
    if offsets != groove_offsets(
        pattern, seed=groove.seed, intensity=groove.intensity,
        pattern_index=groove.pattern_index or 0, template=template,
    ):
        return False
    return frozenset(pattern.hits) in _generated_hits(document, len(template.push_pull))


def _generated_hits(document: PatternDocument, tracks: int) -> set[frozenset[Hit]]:
    """The grooved-track trigs the document's generator writes before any groove.

    Each candidate is regenerated on the grid from the document's provenance.
    An unknown generator, or arguments that cannot be recovered, give none, so
    the document is refused rather than trusted.
    """

    provenance = document.provenance
    if provenance.seed is None or provenance.generator is None:
        return set()
    if provenance.generator == GENERATOR_NAME:
        found = set()
        styles = {tuple(STYLES), (document.style,)} if document.style in STYLES else set()
        for style_order in styles:
            for count in range(1, 17):
                for brk in generate_bank(provenance.seed, count, style_order):
                    found.add(frozenset(h for h in brk.hits if h.track < tracks and h.velocity))
        recorded = _recorded_bank_hits(document, tracks)
        if recorded is not None:
            found.add(recorded)
        return found
    return _family_hits(document, tracks)


def _recorded_bank_hits(document: PatternDocument, tracks: int) -> frozenset[Hit] | None:
    """The trigs at the bank position ``meta[BANK_META]`` names, if it is valid.

    The record is free-form metadata, so it only adds the one pattern it names:
    the regenerated hits must still equal the document's for it to be accepted.
    """

    record = document.meta.get(BANK_META)
    if not isinstance(record, Mapping):
        return None
    styles, count, index = record.get("styles"), record.get("count"), record.get("index")
    if not (
        isinstance(styles, (list, tuple))
        and 1 <= len(styles) <= 16
        and all(isinstance(style, str) and style in STYLES for style in styles)
        and isinstance(count, int) and not isinstance(count, bool) and 1 <= count <= 16
        and isinstance(index, int) and not isinstance(index, bool) and 0 <= index < count
        and styles[index % len(styles)] == document.style
    ):
        return None
    params = None
    if "params" in record:
        try:
            params = GeneratorParams(**record["params"])
        except (TypeError, ValueError):
            return None
    brk = generate_bank(document.provenance.seed, count, tuple(styles), params=params)[index]
    return frozenset(h for h in brk.hits if h.track < tracks and h.velocity)


def _family_hits(document: PatternDocument, tracks: int) -> set[frozenset[Hit]]:
    # Imported here: the variations module builds documents itself.
    from ghostbreak.generator.variations import (
        GENERATOR_NAME as FAMILY, LABELS, PROGRESSIONS, generate_family,
    )

    parts = (document.provenance.generator or "").split(":")
    genre, subgenre = document.meta.get("genre"), document.meta.get("subgenre")
    if len(parts) != 3 or parts[0] != FAMILY or parts[2] not in LABELS:
        return set()
    if not isinstance(genre, str) or not (subgenre is None or isinstance(subgenre, str)):
        return set()
    index = LABELS.index(parts[2])
    found = set()
    for count in PROGRESSIONS:
        if index >= count:
            continue
        try:
            family = generate_family(
                genre=genre, subgenre=subgenre, seed=document.provenance.seed, count=count
            )
        except (TypeError, ValueError):
            return set()
        member = family.patterns[index]
        found.add(frozenset(
            Hit(track.index, step.step, step.velocity)
            for track in member.tracks
            if track.index < tracks
            for step in track.steps
            if step.velocity
        ))
    return found
