"""``project.work`` text for a 1.40-shaped Octatrack project.

The empty body matches Jam01 ``project.strd`` (OS ``R0173      1.40``,
``VERSION=19``, CRLF, eight recorder slots and no assigned samples) when
the tempo is 120 BPM and no Flex slots are added. ``OS_VERSION`` is a
parameter because no surveyed project carries a 1.40C string.
"""

from __future__ import annotations

from dataclasses import dataclass

# R0173, six spaces, 1.40. Fifteen characters in the 1.40 reference file.
DEFAULT_OS_VERSION = "R0173      1.40"

_RECORDER_SLOTS = tuple(range(129, 137))


@dataclass(frozen=True)
class FlexSlot:
    """One Flex sample the project text should list.

    ``slot`` is the 1-based Flex slot (1–128). ``path`` is the ``PATH=``
    value: forward slashes, relative to the project folder.
    """

    slot: int
    path: str


def project_text(
    *,
    bpm: int,
    os_version: str = DEFAULT_OS_VERSION,
    flex_slots: tuple[FlexSlot, ...] = (),
) -> bytes:
    """Return ``project.work`` bytes, CRLF, with no checksum (it has none)."""

    tempo = tempo_word(bpm)
    version = _check_os_version(os_version)
    slots = _check_slots(flex_slots)
    lines = [
        "############################",
        "# Project Settings",
        "############################",
        "",
        "[META]",
        "TYPE=OCTATRACK DPS-1 PROJECT",
        "VERSION=19",
        f"OS_VERSION={version}",
        "[/META]",
        "",
        "[SETTINGS]",
        "WRITEPROTECTED=0",
        f"TEMPOx24={tempo}",
        "PATTERN_TEMPO_ENABLED=0",
        "MIDI_CLOCK_SEND=0",
        "MIDI_CLOCK_RECEIVE=0",
        "MIDI_TRANSPORT_SEND=0",
        "MIDI_TRANSPORT_RECEIVE=0",
        "MIDI_PROGRAM_CHANGE_SEND=0",
        "MIDI_PROGRAM_CHANGE_SEND_CH=-1",
        "MIDI_PROGRAM_CHANGE_RECEIVE=0",
        "MIDI_PROGRAM_CHANGE_RECEIVE_CH=-1",
        "MIDI_TRIG_CH1=0",
        "MIDI_TRIG_CH2=1",
        "MIDI_TRIG_CH3=2",
        "MIDI_TRIG_CH4=3",
        "MIDI_TRIG_CH5=4",
        "MIDI_TRIG_CH6=5",
        "MIDI_TRIG_CH7=6",
        "MIDI_TRIG_CH8=7",
        "MIDI_AUTO_CHANNEL=10",
        "MIDI_SOFT_THRU=0",
        "MIDI_AUDIO_TRK_CC_IN=1",
        "MIDI_AUDIO_TRK_CC_OUT=3",
        "MIDI_AUDIO_TRK_NOTE_IN=1",
        "MIDI_AUDIO_TRK_NOTE_OUT=3",
        "MIDI_MIDI_TRK_CC_IN=1",
        "PATTERN_CHANGE_CHAIN_BEHAVIOR=0",
        "PATTERN_CHANGE_AUTO_SILENCE_TRACKS=0",
        "PATTERN_CHANGE_AUTO_TRIG_LFOS=0",
        "LOAD_24BIT_FLEX=0",
        "DYNAMIC_RECORDERS=0",
        "RECORD_24BIT=0",
        "RESERVED_RECORDER_COUNT=8",
        "RESERVED_RECORDER_LENGTH=16",
        "INPUT_DELAY_COMPENSATION=0",
        "GATE_AB=127",
        "GATE_CD=127",
        "GAIN_AB=64",
        "GAIN_CD=64",
        "DIR_AB=0",
        "DIR_CD=0",
        "PHONES_MIX=64",
        "MAIN_TO_CUE=0",
        "MASTER_TRACK=0",
        "CUE_STUDIO_MODE=0",
        "MAIN_LEVEL=64",
        "CUE_LEVEL=64",
        "METRONOME_TIME_SIGNATURE=3",
        "METRONOME_TIME_SIGNATURE_DENOMINATOR=2",
        "METRONOME_PREROLL=0",
        "METRONOME_CUE_VOLUME=32",
        "METRONOME_MAIN_VOLUME=0",
        "METRONOME_PITCH=12",
        "METRONOME_TONAL=1",
        "METRONOME_ENABLED=0",
        *["TRIG_MODE_MIDI=0"] * 8,
        "[/SETTINGS]",
        "",
        "############################",
        "# Project States",
        "############################",
        "",
        "[STATES]",
        "BANK=0",
        "PATTERN=0",
        "ARRANGEMENT=0",
        "ARRANGEMENT_MODE=0",
        "PART=0",
        "TRACK=5",
        "TRACK_OTHERMODE=0",
        "SCENE_A_MUTE=0",
        "SCENE_B_MUTE=0",
        "TRACK_CUE_MASK=0",
        "TRACK_MUTE_MASK=0",
        "TRACK_SOLO_MASK=0",
        "MIDI_TRACK_MUTE_MASK=0",
        "MIDI_TRACK_SOLO_MASK=0",
        "MIDI_MODE=0",
        "[/STATES]",
        "",
        "############################",
        "# Samples",
        "############################",
        "",
    ]
    for slot in slots:
        lines.extend(_sample("FLEX", slot.slot, slot.path, tempo, 0))
        lines.append("")
    for slot in _RECORDER_SLOTS:
        lines.extend(_sample("FLEX", slot, "", tempo, 0))
        lines.append("")
    # The reference file ends with the banner, a blank line, and a final CRLF.
    lines.extend(["############################", "", ""])
    return "\r\n".join(lines).encode("ascii")


def _sample(kind: str, slot: int, path: str, tempo: int, loopmode: int) -> list[str]:
    return [
        "[SAMPLE]",
        f"TYPE={kind}",
        f"SLOT={slot}",
        f"PATH={path}",
        f"BPMx24={tempo}",
        "TSMODE=2",
        f"LOOPMODE={loopmode}",
        "GAIN=72",
        "TRIGQUANTIZATION=-1",
        "[/SAMPLE]",
    ]


def tempo_word(bpm: int) -> int:
    if isinstance(bpm, bool) or not isinstance(bpm, int):
        raise TypeError("bpm must be an integer")
    if bpm < 30 or bpm > 300:
        raise ValueError("bpm must be from 30 to 300")
    word = bpm * 24
    if word > 0xFFFF:
        raise ValueError("TEMPOx24 does not fit in 16 bits")
    return word


def _check_os_version(value: str) -> str:
    if not isinstance(value, str) or value == "":
        raise ValueError("OS_VERSION must be a non-empty string")
    if any(ord(char) < 32 or char in "\r\n" for char in value):
        raise ValueError("OS_VERSION cannot contain control characters")
    return value


def _check_slots(slots: tuple[FlexSlot, ...]) -> tuple[FlexSlot, ...]:
    seen: set[int] = set()
    for slot in slots:
        if not 1 <= slot.slot <= 128:
            raise ValueError("Flex slots are 1 to 128; recorders are written separately")
        if slot.slot in seen:
            raise ValueError(f"Flex slot {slot.slot} is assigned twice")
        seen.add(slot.slot)
        path = slot.path
        if not isinstance(path, str) or path == "":
            raise ValueError("an assigned slot needs a PATH")
        if "\\" in path or "\r" in path or "\n" in path or "\x00" in path:
            raise ValueError("PATH values use forward slashes only")
        if path.startswith("/") or path.startswith("../.."):
            raise ValueError("PATH must stay relative to the project folder")
    return slots
