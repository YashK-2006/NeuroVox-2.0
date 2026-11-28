"""Versioned acoustic extraction dictionary from the shared live definitions."""

from phase9.acoustics import SETTINGS
from shortvoice.acoustics import CORE, UNITS
from shortvoice.common import PUBLIC, save, setup

DESCRIPTIONS = [
    "Median positive original Praat AC pitch at frame centers inside the selected interval.",
    "Mean absolute successive period difference divided by mean period.",
    "Mean absolute successive period difference in microseconds.",
    "Three-period relative average perturbation.",
    "Five-period pitch perturbation quotient.",
    "Mean absolute second period difference divided by mean period; three times RAP.",
    "Mean absolute successive amplitude difference divided by mean amplitude.",
    "Mean absolute log amplitude ratio of successive periods in dB.",
    "Three-period amplitude perturbation quotient.",
    "Five-period amplitude perturbation quotient.",
    "Eleven-period amplitude perturbation quotient.",
    "Second amplitude difference relative to mean amplitude; three times APQ3.",
    "Arithmetic mean of finite Praat harmonicity frames in dB, excluding the −200 sentinel.",
    "Arithmetic mean of 10^(−frame dB/10) across the same valid frames.",
]


def run():
    setup()
    fields = [
        {"name": k, "unit": v, "definition": desc, "primary_candidate": k in CORE}
        for (k, v), desc in zip(UNITS.items(), DESCRIPTIONS, strict=True)
    ]
    save(
        PUBLIC / "feature_schema_v1.json",
        {
            "version": "pc-gita-short-a-v1",
            "fields": fields,
            "live_settings": dict(SETTINGS),
            "offline_overrides": [
                "corpus vowel annotation",
                "no duration minimum",
                "retain level and clipping flags",
                "full longest voiced run",
                "partial-feature recovery",
                "pitch from original track",
            ],
            "diagnostics": [
                "voiced pitch frames",
                "pulse count",
                "periods within bounds",
                "consecutive in-range period pairs with ratio ≤1.3",
                "near-full-scale fraction",
                "whole-clip RMS dBFS",
            ],
        },
    )
    rows = [
        "| Measure | Unit | Definition |",
        "|---|---|---|",
        *["| {name} | {unit} | {definition} |".format(**f) for f in fields],
    ]
    (PUBLIC / "schema.md").write_text(
        "# Short-vowel acoustic schema v1\n\n"
        + "\n".join(rows)
        + """

The app decoder averages channels at their original level. AC pitch uses 60–600 Hz at 10 ms steps. Choose the first longest consecutive run of voiced pitch frames, extending one half-step on either end and rounding to original sample indices. All Praat measurements receive that interval except pitch, which summarizes the original frame estimates at those times. Periodic cross-correlation locates pulses on the crop. Period limits are 0.8/600 to 1.25/60 s, maximum period ratio 1.3 and maximum amplitude ratio 1.6. Harmonicity uses cross-correlation with minimum pitch 60 Hz, 10 ms step, silence threshold 0.1 and one period per window. Perturbation percent and absolute units follow the app's conversions.

The private feature table saves start inclusive and end exclusive, voiced and supplied durations, each feature's missing reason, frame count, pulse count and admissible period pairs. The pair count is a period-length diagnostic; shimmer also has amplitude constraints. A valid zero is retained. An undefined number, missing voicing, and a caught Praat exception have separate representations. Amplitude and duration gates are bypassed for offline measurement and retained as diagnostics. The live sound preparation and vowel classifier were not changed.

The encoder interval file records pre-resampling sample boundaries, fallback status, 16 kHz sample count, and valid final-layer frame count. Polyphase resampling uses SciPy's default Kaiser filter, with no looping or length extension. See [encoder settings](encoder.json) and [pinned Praat/WavLM protocol](../../docs/short_voice_protocol.md).
"""
    )
