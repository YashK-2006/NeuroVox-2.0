# SYNTHETIC FIXTURE · acoustic benchmark model

Simulated audio and artificial labels only. These results establish software behavior. Evidence for clinical discrimination, repeatability and a separate microphone validation study is pending real mPower data.

The model uses the eleven schema-listed acoustic inputs, a training-weighted standardizer and L2 logistic regression. The demographics comparator fits age and sex separately. Participant prediction averages signed clip scores before applying the frozen threshold. No probability calibration or diagnostic use was evaluated. See frozen_choices.json, metrics.csv and cohort_counts.csv for model settings, uncertainty and coverage. The Streamlit app continues to display its existing screening status.
