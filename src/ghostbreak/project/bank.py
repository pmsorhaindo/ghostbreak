"""Clean-room writer for one Octatrack bank, plus blank markers and arrangements.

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
AMP_VOL_INDEX = 15
MICRO_BASE = 2_210
MICRO_SIZE = 128

MIDI_LENGTH = 49
MIDI_SCALE = 50

# Pattern tail. 0x8EE0 is a zero byte that stays zero. The two length bytes
# are 16 in the empty bank; the two scale bytes are 0x02. Tempo is a
# big-endian BPM×24 word. Part number sits at 0x8EE7 and stays 0.
PATTERN_LENGTH = 0x8EE1
PATTERN_SCALE = 0x8EE2
PATTERN_MASTER_LENGTH = 0x8EE3
PATTERN_MASTER_SCALE = 0x8EE4
PATTERN_TEMPO = 0x8EEA

LENGTH_16 = 0x10
LENGTH_64 = 0x40
SCALE_1X = 0x02

# Part payload. Machine type is one byte per track. 0 is Static in the empty
# bank; milestone 1 writes 1 (Flex) on the tracks it uses. The five-byte slot
# record is static, flex, two zeros, pickup. Flex is stored as slot−1.
MACHINE_BASE = 0x2B
MACHINE_FLEX = 1
SLOT_BASE = 0x2D3
SLOT_STRIDE = 5
FLEX_SLOT_FIELD = 1

MARKERS_SIZE = 207_000
ARRANGEMENT_SIZE = 11_336
MARKERS_CHECKSUM_START = 16
ARRANGEMENT_CHECKSUM_START = 16

_BANK_HEADER = bytes.fromhex("464f524d000000004450533142414e4b000000000017")
_MARKERS_HEADER = bytes.fromhex("464f524d000000004450533153414d50000000000004")
_ARRANGEMENT_HEADER = bytes.fromhex("464f524d000000004450533141525241000000000006")

# Default per-track part records. Same 30/24/30/30/32/36/12 strides on every track.
_REC_51 = bytes.fromhex("4000007f004f4000007f004f0040000040000000000000004002017f4001")
_REC_291 = bytes.fromhex("202020000000007f7f40407f007f004000402f007f007f00")
_REC_483 = bytes.fromhex("010000000140010000000140000000000000000000000000000000000140")
_REC_763 = bytes.fromhex("00000000000001010000000000000100030000017f010000000000000000")
_REC_1003 = bytes.fromhex("30640640404020202000000040000005000640007f0000400000000000000000")
_REC_1259 = bytes.fromhex("00808000800000000000000000000700000000000701020a4748494a4b4c000000000000")
_REC_1547 = bytes.fromhex("010140000901000000ffff00")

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


def blank_arrangement() -> bytes:
    """11,336-byte arrangement, version 6, zero body, checksum from byte 16."""

    data = bytearray(ARRANGEMENT_SIZE)
    data[0:22] = _ARRANGEMENT_HEADER
    store_checksum(data, ARRANGEMENT_CHECKSUM_START)
    return bytes(data)


def set_bank_tempo(bank: bytearray, bpm: int) -> None:
    """Write BPM×24 into every pattern. Does not touch the checksum."""

    word = tempo_word(bpm)
    high, low = (word >> 8) & 0xFF, word & 0xFF
    for pattern in range(PATTERN_COUNT):
        offset = _pattern_offset(pattern) + PATTERN_TEMPO
        bank[offset] = high
        bank[offset + 1] = low


def set_four_bar_scale(bank: bytearray, pattern: int) -> None:
    """Set one pattern to 64 steps and leave the scale byte at 1X (``0x02``).

    The empty bank stores 16 in both length bytes and ``0x02`` in both scale
    bytes, and the same pair on every audio and MIDI track. 64 steps at 1X
    is four bars of 4/4. Which of the two pattern length bytes is the step
    count is not separated in the empty file, so both become 64.
    """

    base = _pattern_offset(pattern)
    bank[base + PATTERN_LENGTH] = LENGTH_64
    bank[base + PATTERN_SCALE] = SCALE_1X
    bank[base + PATTERN_MASTER_LENGTH] = LENGTH_64
    bank[base + PATTERN_MASTER_SCALE] = SCALE_1X
    for track in range(AUDIO_TRACK_COUNT):
        audio = _audio_offset(pattern, track)
        bank[audio + TRACK_LENGTH] = LENGTH_64
        bank[audio + TRACK_SCALE] = SCALE_1X
        midi = base + MIDI_TRACK_BASE + track * MIDI_TRACK_SIZE
        bank[midi + MIDI_LENGTH] = LENGTH_64
        bank[midi + MIDI_SCALE] = SCALE_1X


def set_sample_trig(bank: bytearray, pattern: int, track: int, step: int) -> None:
    """Set one sample-trig bit. Step 1 is bit 0 of mask byte 7.

    The lock-trig mask, trigless mask and recorder-trig mask are left clear.
    """

    byte_index, bit = _trig_bit(step)
    offset = _audio_offset(pattern, track) + TRIG_MASK + byte_index
    bank[offset] |= 1 << bit


def set_amp_volume_plock(
    bank: bytearray,
    pattern: int,
    track: int,
    step: int,
    velocity: int,
) -> None:
    """Write velocity as the amp VOL p-lock and leave every other lock byte.

    There is no per-trig velocity field. VOL is 0–127. ``0xFF`` in any other
    byte of the 32-byte record means that parameter is not locked, including
    the sample-lock bytes.
    """

    if isinstance(velocity, bool) or not isinstance(velocity, int):
        raise TypeError("velocity must be an integer")
    if not 0 <= velocity <= 127:
        raise ValueError("velocity must be 0 to 127")
    if not 1 <= step <= PLOCK_STEPS:
        raise ValueError("step must be 1 to 64")
    offset = (
        _audio_offset(pattern, track)
        + PLOCK_BASE
        + (step - 1) * PLOCK_STRIDE
        + AMP_VOL_INDEX
    )
    bank[offset] = velocity


def assign_flex(bank: bytearray, track: int, slot: int) -> None:
    """Point one audio track at a Flex slot, in all four parts and both copies.

    ``slot`` is the 1-based Flex slot. The file stores slot−1. Machine type
    becomes Flex (1). Static and pickup slot bytes are left as the empty bank
    wrote them.
    """

    if not 0 <= track < AUDIO_TRACK_COUNT:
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
    _repeat(data, 51, _REC_51)
    _repeat(data, 291, _REC_291)
    _repeat(data, 483, _REC_483)
    for track in range(AUDIO_TRACK_COUNT):
        start = 723 + track * SLOT_STRIDE
        data[start] = track
        data[start + 1] = track
        data[start + 4] = 0x80 + track
    _repeat(data, 763, _REC_763)
    _repeat(data, 1003, _REC_1003)
    _repeat(data, 1259, _REC_1259)
    _repeat(data, 1547, _REC_1547)
    data[1643 : 1643 + 4256] = b"\xff" * 4256
    data[6187:6203] = b"\xff" * 16
    return bytes(data)


def _repeat(data: bytearray, start: int, record: bytes) -> None:
    for track in range(AUDIO_TRACK_COUNT):
        offset = start + track * len(record)
        data[offset : offset + len(record)] = record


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
