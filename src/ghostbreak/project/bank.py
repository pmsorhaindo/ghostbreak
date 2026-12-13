"""Clean-room writer for one Octatrack bank, markers and blank arrangements.

A 120 BPM bank from :func:`new_bank` is the empty 1.40 bank: 636,113 bytes,
version byte ``0x17``, sixteen identical 16-step patterns, four parts stored
twice, and a wrapping u16 checksum from byte 20. The repeating part and
track records are the default machine state measured on that empty bank.
They are written here so the file is generated, not copied.

Milestone 1 then changes one pattern: 64 steps, scale left at the 1X value
already stored in the empty bank, sample trigs, and an amp-volume p-lock
for velocity. Micro-timing stays the empty bank's zeros.
"""

from __future__ import annotations

from collections.abc import Iterable

from ghostbreak.project.checksum import store_checksum
from ghostbreak.project.project_text import tempo_word

BANK_SIZE = 636_113
BANK_CHECKSUM_START = 20
PATTERN_COUNT = 16
PATTERN_SIZE = 36_588
PATTERN_BASE = 22
AUDIO_TRACK_SIZE = 2_338
AUDIO_TRACK_COUNT = 8
AUDIO_TRACK_BASE = 8
MIDI_TRACK_SIZE = 2_233
MIDI_TRACK_BASE = 18_712
PART_SIZE = 6_331
PART_BASE = 585_430
PART_COUNT = 8

# Audio-track fields, relative to the TRAC header. Length 16 and scale 0x02
# are what the empty 16-step bank stores. P-locks are 64 records of 32 bytes.
TRIG_MASK = 9
TRACK_LENGTH = 89
TRACK_SCALE = 90
PLOCK_BASE = 98
PLOCK_STRIDE = 32
PLOCK_STEPS = 64
# AMP is the third page of six knobs (playback, LFO, amp). VOL is its fourth knob.
# The byte is bipolar: 0 is −64, 64 (0x40) is 0 dB, 127 is +63.
AMP_VOL_INDEX = 15
AMP_VOL_UNITY = 64
MICRO_BASE = 2_210
MICRO_SIZE = 128

MIDI_LENGTH = 49
MIDI_SCALE = 50

# Pattern tail. The empty bank's last 12 bytes are 00 10 02 10 02 … 0B 40.
# 0x8EE0 is the per-track range multiplier (0 here). 0x8EE1 and 0x8EE2 are
# the per-track master length and scale. 0x8EE3 and 0x8EE4 are the
# Normal-mode pattern length and scale. 0x8EE5 is scale mode (0 = Normal,
# 1 = per track) and stays 0. Tempo is big-endian BPM×24 at 0x8EEA.
# Part number at 0x8EE7 stays 0.
PATTERN_PER_TRACK_MULTIPLIER = 0x8EE0
PATTERN_MASTER_LEN_PER_TRACK = 0x8EE1
PATTERN_MASTER_SCALE_PER_TRACK = 0x8EE2
PATTERN_MASTER_LEN = 0x8EE3
PATTERN_MASTER_SCALE = 0x8EE4
PATTERN_SCALE_MODE = 0x8EE5
PATTERN_TEMPO = 0x8EEA

LENGTH_16 = 0x10
LENGTH_64 = 0x40
SCALE_1X = 0x02
SCALE_HALF = 0x04
SCALE_QUARTER = 0x05

# Part payload. Machine type is one byte per track. 0 is Static in the empty
# bank; milestone 1 writes 1 (Flex) on the tracks it uses. The five-byte slot
# record is static, flex, two zeros, pickup. Flex is stored as slot−1.
MACHINE_BASE = 0x2B
MACHINE_FLEX = 1
SLOT_BASE = 0x2D3
SLOT_STRIDE = 5
FLEX_SLOT_FIELD = 1

MARKERS_SIZE = 207_000
MARKER_RECORD_SIZE = 784
MARKER_TRIM_END = 4
ARRANGEMENT_SIZE = 11_336
MARKERS_CHECKSUM_START = 16
ARRANGEMENT_CHECKSUM_START = 16

_BANK_HEADER = bytes.fromhex("464f524d000000004450533142414e4b000000000017")
_MARKERS_HEADER = bytes.fromhex("464f524d000000004450533153414d50000000000004")
_ARRANGEMENT_HEADER = bytes.fromhex("464f524d000000004450533141525241000000000006")

# Empty-bank per-track defaults, one record on each of the eight tracks.
# The comments are the part-page order; the hex is the measured default.
_SRC_VALUES_DEFAULT = bytes.fromhex(  # part+51, 30 bytes
    "4000007f004f4000007f004f0040000040000000000000004002017f4001"
)
_LFO_AMP_FX_VALUES_DEFAULT = bytes.fromhex(  # part+291, 24 bytes; AMP VOL/BAL are 0x40
    "202020000000007f7f40407f007f004000402f007f007f00"
)
_SRC_SETUP_DEFAULT = bytes.fromhex(  # part+483, 30 bytes; TSTR stays 1 (AUTO)
    "010000000140010000000140000000000000000000000000000000000140"
)
_TRACK_SETUP_DEFAULT = bytes.fromhex(  # part+763, 30 bytes
    "00000000000001010000000000000100030000017f010000000000000000"
)
_MIDI_VALUES_DEFAULT = bytes.fromhex(  # part+1003, 32 bytes
    "30640640404020202000000040000005000640007f0000400000000000000000"
)
_MIDI_SETUP_DEFAULT = bytes.fromhex(  # part+1259, 36 bytes
    "00808000800000000000000000000700000000000701020a4748494a4b4c000000000000"
)
_RECORDER_SETUP_DEFAULT = bytes.fromhex(  # part+1547, 12 bytes
    "010140000901000000ffff00"
)

_PART_NAMES = (
    b"ONE\x00\x00\x00\x00",
    b"TWO\x00\x00\x00\x00",
    b"THREE\x00\x00",
    b"FOUR\x00\x00\x00",
)


def new_bank(bpm: int = 120, *, sealed: bool = True) -> bytearray:
    """Return an empty bank at ``bpm``.

    Every pattern stores that tempo. Patterns stay 16 steps at the empty
    bank's scale byte. Pass ``sealed=False`` to mutate the buffer before
    :func:`seal_bank`.
    """

    bank = bytearray(BANK_SIZE)
    bank[0:22] = _BANK_HEADER
    pattern = _pattern()
    for index in range(PATTERN_COUNT):
        start = PATTERN_BASE + index * PATTERN_SIZE
        bank[start : start + PATTERN_SIZE] = pattern
    part = tuple(_part(index) for index in range(4))
    for copy in range(2):
        for index in range(4):
            number = copy * 4 + index
            start = PART_BASE + number * PART_SIZE
            bank[start : start + PART_SIZE] = part[index]
    tail = PART_BASE + PART_COUNT * PART_SIZE
    for index, name in enumerate(_PART_NAMES):
        start = tail + 5 + index * 7
        bank[start : start + 7] = name
    set_bank_tempo(bank, bpm)
    if sealed:
        seal_bank(bank)
    return bank


def seal_bank(bank: bytearray) -> int:
    """Recompute the bank checksum from byte 20 and store it."""

    if len(bank) != BANK_SIZE:
        raise ValueError(f"bank must be {BANK_SIZE} bytes")
    return store_checksum(bank, BANK_CHECKSUM_START)


def blank_markers() -> bytes:
    """207,000-byte markers file, version 4, zero body, checksum from byte 16."""

    data = bytearray(MARKERS_SIZE)
    data[0:22] = _MARKERS_HEADER
    store_checksum(data, MARKERS_CHECKSUM_START)
    return bytes(data)


def flex_markers(slots: Iterable[tuple[int, int]]) -> bytes:
    """Set trim_end for each (1-based Flex slot, imported frame count) pair."""

    data = bytearray(blank_markers())
    seen: set[int] = set()
    for slot, frames in slots:
        if isinstance(slot, bool) or not isinstance(slot, int):
            raise TypeError("Flex slot must be an integer")
        if not 1 <= slot <= 128:
            raise ValueError("Flex slot must be 1 to 128")
        if slot in seen:
            raise ValueError(f"Flex slot {slot} is assigned twice")
        seen.add(slot)
        if isinstance(frames, bool) or not isinstance(frames, int):
            raise TypeError("frames must be an integer")
        if not 1 <= frames <= 0xFFFFFFFF:
            raise ValueError("frames must be 1 to 0xFFFFFFFF")
        record = len(_MARKERS_HEADER) + (slot - 1) * MARKER_RECORD_SIZE
        offset = record + MARKER_TRIM_END
        data[offset : offset + 4] = frames.to_bytes(4, "big")
    store_checksum(data, MARKERS_CHECKSUM_START)
    return bytes(data)


def blank_arrangement() -> bytes:
    """11,336-byte arrangement, version 6, zero body, checksum from byte 16."""

    data = bytearray(ARRANGEMENT_SIZE)
    data[0:22] = _ARRANGEMENT_HEADER
    store_checksum(data, ARRANGEMENT_CHECKSUM_START)
    return bytes(data)


def set_bank_tempo(bank: bytearray, bpm: int) -> None:
    """Write BPM×24 into every pattern. Does not touch the checksum."""

    _require_bank(bank)
    word = tempo_word(bpm)
    high, low = (word >> 8) & 0xFF, word & 0xFF
    for pattern in range(PATTERN_COUNT):
        offset = _pattern_offset(pattern) + PATTERN_TEMPO
        bank[offset] = high
        bank[offset + 1] = low


def set_pattern_scale(
    bank: bytearray,
    pattern: int,
    *,
    length: int = LENGTH_64,
    scale: int = SCALE_1X,
) -> None:
    """Set one pattern's Normal and per-track length, and the track scales.

    ``length`` is the step count (16 in the empty bank, 64 for four bars).
    ``scale`` is the multiplier byte (``0x02`` is 1X in that same bank). Both
    the per-track pair (``0x8EE1``/``0x8EE2``) and the Normal-mode pair
    (``0x8EE3``/``0x8EE4``) are written, and so is every audio and MIDI track.
    Scale mode at ``0x8EE5`` stays 0 (Normal). The ``0x8EE0`` multiplier stays 0.
    """

    _require_bank(bank)
    if isinstance(length, bool) or not isinstance(length, int) or not 1 <= length <= 64:
        raise ValueError("length must be 1 to 64")
    if isinstance(scale, bool) or not isinstance(scale, int) or not 0 <= scale <= 255:
        raise ValueError("scale must be a byte")
    base = _pattern_offset(pattern)
    bank[base + PATTERN_MASTER_LEN_PER_TRACK] = length
    bank[base + PATTERN_MASTER_SCALE_PER_TRACK] = scale
    bank[base + PATTERN_MASTER_LEN] = length
    bank[base + PATTERN_MASTER_SCALE] = scale
    for track in range(AUDIO_TRACK_COUNT):
        audio = _audio_offset(pattern, track)
        bank[audio + TRACK_LENGTH] = length
        bank[audio + TRACK_SCALE] = scale
        midi = base + MIDI_TRACK_BASE + track * MIDI_TRACK_SIZE
        bank[midi + MIDI_LENGTH] = length
        bank[midi + MIDI_SCALE] = scale


def set_four_bar_scale(bank: bytearray, pattern: int) -> None:
    """Set one pattern to 64 steps at 1X. Four bars of 4/4."""

    set_pattern_scale(bank, pattern, length=LENGTH_64, scale=SCALE_1X)


def set_normal_pair_scale(bank: bytearray, pattern: int, *, bars: int) -> None:
    """Set only the Normal length and scale, leaving all per-track values intact."""

    _require_bank(bank)
    if type(bars) is not int or bars not in (8, 16):
        raise ValueError("Normal pair only requires 8 or 16 bars")
    base = _pattern_offset(pattern)
    bank[base + PATTERN_MASTER_LEN] = LENGTH_64
    bank[base + PATTERN_MASTER_SCALE] = SCALE_HALF if bars == 8 else SCALE_QUARTER


def set_sample_trig(bank: bytearray, pattern: int, track: int, step: int) -> None:
    """Set one sample-trig bit. Step 1 is bit 0 of mask byte 7.

    The lock-trig mask, trigless mask and recorder-trig mask are left clear.
    """

    _require_bank(bank)
    byte_index, bit = _trig_bit(step)
    offset = _audio_offset(pattern, track) + TRIG_MASK + byte_index
    bank[offset] |= 1 << bit


def velocity_to_amp_vol(velocity: int) -> int:
    """Map a musical velocity of 0–127 onto amp VOL 0–64.

    127 becomes 64, which is 0 dB. Milestone 1 does not boost past unity.
    """

    if isinstance(velocity, bool) or not isinstance(velocity, int):
        raise TypeError("velocity must be an integer")
    if not 0 <= velocity <= 127:
        raise ValueError("velocity must be 0 to 127")
    return (velocity * AMP_VOL_UNITY + 63) // 127


def set_amp_volume_plock(
    bank: bytearray,
    pattern: int,
    track: int,
    step: int,
    amp_vol: int,
) -> None:
    """Write one amp VOL p-lock and leave every other lock byte at ``0xFF``.

    ``amp_vol`` is the raw knob byte, 0–127: 0 is −64, 64 is 0 dB, 127 is +63.
    Pass musical velocity through :func:`velocity_to_amp_vol` first. ``0xFF``
    in any other byte of the record means that parameter is not locked,
    including the sample-lock bytes.
    """

    _require_bank(bank)
    if isinstance(amp_vol, bool) or not isinstance(amp_vol, int):
        raise TypeError("amp_vol must be an integer")
    if not 0 <= amp_vol <= 127:
        raise ValueError("amp_vol must be 0 to 127")
    _trig_bit(step)
    offset = (
        _audio_offset(pattern, track)
        + PLOCK_BASE
        + (step - 1) * PLOCK_STRIDE
        + AMP_VOL_INDEX
    )
    bank[offset] = amp_vol


def assign_flex(bank: bytearray, track: int, slot: int) -> None:
    """Point one audio track at a Flex slot, in all four parts and both copies.

    ``slot`` is the 1-based Flex slot. The file stores slot−1. Machine type
    becomes Flex (1). Static and pickup slot bytes are left as the empty bank
    wrote them.
    """

    _require_bank(bank)
    if isinstance(track, bool) or not isinstance(track, int) or not 0 <= track < AUDIO_TRACK_COUNT:
        raise ValueError("track must be 0 to 7")
    if isinstance(slot, bool) or not isinstance(slot, int) or not 1 <= slot <= 128:
        raise ValueError("flex slot must be 1 to 128")
    raw = slot - 1
    for part in range(PART_COUNT):
        base = PART_BASE + part * PART_SIZE
        bank[base + MACHINE_BASE + track] = MACHINE_FLEX
        bank[base + SLOT_BASE + track * SLOT_STRIDE + FLEX_SLOT_FIELD] = raw


def _pattern() -> bytes:
    data = bytearray(PATTERN_SIZE)
    data[0:4] = b"PTRN"
    for track in range(AUDIO_TRACK_COUNT):
        start = AUDIO_TRACK_BASE + track * AUDIO_TRACK_SIZE
        data[start : start + AUDIO_TRACK_SIZE] = _audio_track(track)
    for track in range(AUDIO_TRACK_COUNT):
        start = MIDI_TRACK_BASE + track * MIDI_TRACK_SIZE
        data[start : start + MIDI_TRACK_SIZE] = _midi_track(track)
    # 16 steps, scale 0x02, part 0, 120 BPM. set_bank_tempo overwrites the word.
    data[0x8EE0:PATTERN_SIZE] = bytes.fromhex("001002100200000000000b40")
    return bytes(data)


def _audio_track(index: int) -> bytes:
    data = bytearray(AUDIO_TRACK_SIZE)
    data[0:4] = b"TRAC"
    data[8] = index
    data[73:81] = b"\xaa" * 8
    data[TRACK_LENGTH] = LENGTH_16
    data[TRACK_SCALE] = SCALE_1X
    data[92] = 0xFF
    data[PLOCK_BASE : PLOCK_BASE + PLOCK_STEPS * PLOCK_STRIDE] = b"\xff" * (
        PLOCK_STEPS * PLOCK_STRIDE
    )
    return bytes(data)


def _midi_track(index: int) -> bytes:
    data = bytearray(MIDI_TRACK_SIZE)
    data[0:4] = b"MTRA"
    data[8] = index
    data[33:41] = b"\xaa" * 8
    data[MIDI_LENGTH] = LENGTH_16
    data[MIDI_SCALE] = SCALE_1X
    data[52] = 0xFF
    data[57 : 57 + PLOCK_STEPS * PLOCK_STRIDE] = b"\xff" * (PLOCK_STEPS * PLOCK_STRIDE)
    return bytes(data)


def _part(index: int) -> bytes:
    data = bytearray(PART_SIZE)
    data[0:4] = b"PART"
    data[8] = index
    data[9:17] = b"\x04" * 8
    data[17:25] = b"\x08" * 8
    data[25:27] = b"\x00\x08"
    data[27:43] = b"\x6c" * 16
    _repeat(data, 51, _SRC_VALUES_DEFAULT)
    _repeat(data, 291, _LFO_AMP_FX_VALUES_DEFAULT)
    _repeat(data, 483, _SRC_SETUP_DEFAULT)
    for track in range(AUDIO_TRACK_COUNT):
        start = 723 + track * SLOT_STRIDE
        data[start] = track
        data[start + 1] = track
        data[start + 4] = 0x80 + track
    _repeat(data, 763, _TRACK_SETUP_DEFAULT)
    _repeat(data, 1003, _MIDI_VALUES_DEFAULT)
    _repeat(data, 1259, _MIDI_SETUP_DEFAULT)
    _repeat(data, 1547, _RECORDER_SETUP_DEFAULT)
    data[1643 : 1643 + 4256] = b"\xff" * 4256
    data[6187:6203] = b"\xff" * 16
    return bytes(data)


def _repeat(data: bytearray, start: int, record: bytes) -> None:
    for track in range(AUDIO_TRACK_COUNT):
        offset = start + track * len(record)
        data[offset : offset + len(record)] = record


def _require_bank(bank: bytearray) -> None:
    if len(bank) != BANK_SIZE:
        raise ValueError(f"bank must be {BANK_SIZE} bytes")


def _pattern_offset(pattern: int) -> int:
    if isinstance(pattern, bool) or not isinstance(pattern, int):
        raise TypeError("pattern must be an integer")
    if not 0 <= pattern < PATTERN_COUNT:
        raise ValueError("pattern must be 0 to 15")
    return PATTERN_BASE + pattern * PATTERN_SIZE


def _audio_offset(pattern: int, track: int) -> int:
    if isinstance(track, bool) or not isinstance(track, int):
        raise TypeError("track must be an integer")
    if not 0 <= track < AUDIO_TRACK_COUNT:
        raise ValueError("track must be 0 to 7")
    return _pattern_offset(pattern) + AUDIO_TRACK_BASE + track * AUDIO_TRACK_SIZE


def _trig_bit(step: int) -> tuple[int, int]:
    if isinstance(step, bool) or not isinstance(step, int):
        raise TypeError("step must be an integer")
    if not 1 <= step <= 64:
        raise ValueError("step must be 1 to 64")
    group = (step - 1) // 8
    bit = (step - 1) % 8
    return 7 - group, bit
