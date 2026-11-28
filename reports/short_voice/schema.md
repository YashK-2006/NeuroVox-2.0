# Short-vowel acoustic schema v1

| Measure | Unit | Definition |
|---|---|---|
| Pitch | Hz | Median positive original Praat AC pitch at frame centers inside the selected interval. |
| Jitter | % | Mean absolute successive period difference divided by mean period. |
| Jitter (absolute) | µs | Mean absolute successive period difference in microseconds. |
| Jitter (RAP) | % | Three-period relative average perturbation. |
| Jitter (PPQ5) | % | Five-period pitch perturbation quotient. |
| Jitter (DDP) | % | Mean absolute second period difference divided by mean period; three times RAP. |
| Shimmer | % | Mean absolute successive amplitude difference divided by mean amplitude. |
| Shimmer (dB) | dB | Mean absolute log amplitude ratio of successive periods in dB. |
| Shimmer (APQ3) | % | Three-period amplitude perturbation quotient. |
| Shimmer (APQ5) | % | Five-period amplitude perturbation quotient. |
| Shimmer (APQ11) | % | Eleven-period amplitude perturbation quotient. |
| Shimmer (DDA) | % | Second amplitude difference relative to mean amplitude; three times APQ3. |
| HNR | dB | Arithmetic mean of finite Praat harmonicity frames in dB, excluding the −200 sentinel. |
| NHR | ratio | Arithmetic mean of 10^(−frame dB/10) across the same valid frames. |

The app decoder averages channels at their original level. AC pitch uses 60–600 Hz at 10 ms steps. Choose the first longest consecutive run of voiced pitch frames, extending one half-step on either end and rounding to original sample indices. All Praat measurements receive that interval except pitch, which summarizes the original frame estimates at those times. Periodic cross-correlation locates pulses on the crop. Period limits are 0.8/600 to 1.25/60 s, maximum period ratio 1.3 and maximum amplitude ratio 1.6. Harmonicity uses cross-correlation with minimum pitch 60 Hz, 10 ms step, silence threshold 0.1 and one period per window. Perturbation percent and absolute units follow the app's conversions.

The private feature table saves start inclusive and end exclusive, voiced and supplied durations, each feature's missing reason, frame count, pulse count and admissible period pairs. The pair count is a period-length diagnostic; shimmer also has amplitude constraints. A valid zero is retained. An undefined number, missing voicing, and a caught Praat exception have separate representations. Amplitude and duration gates are bypassed for offline measurement and retained as diagnostics. The live sound preparation and vowel classifier were not changed.

The encoder interval file records pre-resampling sample boundaries, fallback status, 16 kHz sample count, and valid final-layer frame count. Polyphase resampling uses SciPy's default Kaiser filter, with no looping or length extension. See [encoder settings](encoder.json) and [pinned Praat/WavLM protocol](../../docs/short_voice_protocol.md).
