"""Measure the groove of breaks and top loops. See docs/groove-mining.md."""

from ghostbreak.groove.analyzer import (
    LoopAnalysis, LoopAnalysisError, LoopEvent, OffsetStats, analyze_loop,
)
from ghostbreak.groove.mining import audio_files, build_profiles, mine_loops
from ghostbreak.groove.templates import (
    SUBGENRES, GrooveProfile, TextureProfile, find_profile, find_template, layer_toploop,
    pool_loops, pool_textures, read_pool, read_private_pool, style_profiles, subgenres_for,
    write_pool,
)
from ghostbreak.groove.texture import LoopTexture, measure_texture
from ghostbreak.groove.toploop import (
    TopLoopAnalysis, analyze_toploop, is_toploop, summarise_toploop,
)

__all__ = [
    "SUBGENRES", "GrooveProfile", "LoopAnalysis", "LoopAnalysisError", "LoopEvent",
    "LoopTexture", "OffsetStats", "TextureProfile", "TopLoopAnalysis", "analyze_loop",
    "analyze_toploop", "audio_files", "build_profiles", "find_profile", "find_template", "is_toploop",
    "layer_toploop", "measure_texture", "mine_loops", "pool_loops", "pool_textures", "read_pool",
    "read_private_pool", "style_profiles", "subgenres_for", "summarise_toploop", "write_pool",
]
