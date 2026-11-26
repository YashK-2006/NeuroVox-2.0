"""Fixed Phase 3 specification, also exported in the artifact ledger."""
from phase2.dataset import SEED

WINDOWS = (7, 14, 28)
BASELINE_DAYS = 3
MIN_SLOPE_DAYS = 3
HORIZON = 28
TOLERANCE = 4
BEND_THRESHOLD = .001
SCHEDULE_TOLERANCE = 14
CONFIG = dict(seed=SEED, elapsed_day="floor(test_time)", cutoff="end of observed day",
              time_feature="median(test_time)", daily_voice="median", within_day_spread="linear Q75-Q25",
              windows=list(WINDOWS), trailing_interval="(t-w,t]", baseline_days=BASELINE_DAYS,
              baseline_before_ready="missing", min_valid_days_per_slope=MIN_SLOPE_DAYS,
              horizon=HORIZON, tolerance=TOLERANCE, tie="earlier", bend_threshold=BEND_THRESHOLD,
              nominal_visit_days=[0, 90, 180], schedule_tolerance=SCHEDULE_TOLERANCE,
              confirmed_clinic_records="unavailable", example_rule="Phase 2 middle coverage rank",
              percentiles=[0, .05, .25, .5, .75, .95, 1], quantiles="linear", sd_ddof=1,
              fit_models=False, imputation=False, scaling=False, backend="Agg",
              random_cutoffs_per_training_patient=2)
