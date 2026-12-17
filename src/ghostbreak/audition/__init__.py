"""Offline break rendering and private kit A/B audition (#80)."""

from ghostbreak.audition.features import feature_difference, feature_keys, kit_feature_vector
from ghostbreak.audition.loudness import (
    LUFS_TARGET,
    LevelMatchResult,
    integrated_loudness,
    level_match,
    true_peak_dbtp,
)
from ghostbreak.audition.ratings import (
    RATINGS_FILE,
    TAGS,
    VOTES,
    append_rating,
    is_path_like,
    validate_rating,
)
from ghostbreak.audition.render import (
    RENDER_VERSION,
    SAMPLE_RATE,
    SCALES,
    amp_vol_to_gain_approximate,
    render,
    step_duration_s,
    tick_duration_s,
    velocity_to_gain_approximate,
)
from ghostbreak.audition.session import (
    AuditionPair,
    Session,
    Trial,
    build_session,
    collect_vote,
    count_repeated_pairs,
    export_session_wavs,
    log_trial,
)

__all__ = [
    "AuditionPair",
    "LUFS_TARGET",
    "LevelMatchResult",
    "RATINGS_FILE",
    "RENDER_VERSION",
    "SAMPLE_RATE",
    "SCALES",
    "Session",
    "TAGS",
    "Trial",
    "VOTES",
    "amp_vol_to_gain_approximate",
    "append_rating",
    "build_session",
    "collect_vote",
    "count_repeated_pairs",
    "export_session_wavs",
    "feature_difference",
    "feature_keys",
    "integrated_loudness",
    "is_path_like",
    "kit_feature_vector",
    "level_match",
    "log_trial",
    "render",
    "step_duration_s",
    "tick_duration_s",
    "true_peak_dbtp",
    "validate_rating",
    "velocity_to_gain_approximate",
]
