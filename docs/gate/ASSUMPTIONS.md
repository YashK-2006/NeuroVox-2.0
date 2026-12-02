# Gate Audit & Redesign Assumptions

1. **Scope & Frozen Scoring Contract:** The progression/scoring model (`neurovoz/motor_updrs.py`, `screening/figshare_inference.py`), its acoustic features (`Jitter*`, `Shimmer*`, `HNR`, `NHR`), UPDRS outputs, routes, and API contracts remain unchanged. Any new fields (`gate_details`, `gate_version`, `reason_code`) are strictly additive and optional.
2. **Train-Serve Consistency:** `phase9/acoustics.py:measure()` uses `FLOOR=60.0`, `CEILING=600.0`, `STEP=0.01`, and up to the middle `3.0 s` of the longest continuous voiced segment (`>= 0.70 s`). Any gate change must preserve these measurement settings or explicitly measure and report feature shifts before changing anything.
3. **Privacy & Git Hygiene:** No PD recordings, volunteer recordings, or dataset audio are committed to Git. `tests/local_fixtures/` is git-ignored.
4. **Determinism & Evaluation Hygiene:** All gate checks and evaluations use fixed seeds and deterministic thresholds. The locked final evaluation split is reserved and evaluated once in Phase 5.
5. **Rollback Switch:** `GATE_VERSION=legacy|v2` controls which gate runs. `legacy` remains the default until Phase 3/4/5 evaluation passes.
