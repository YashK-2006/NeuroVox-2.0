# SYNTHETIC FIXTURE · mPower benchmark

Simulated audio and artificial labels only. These results establish software behavior. Evidence for clinical discrimination, repeatability and a separate microphone validation study is pending real mPower data.

## Recruitment and coverage

A day is the UTC calendar day of the recording timestamp. Median clips and days include zero for candidate speakers with no usable recordings.

| source | partition | group | stage | people | clips | patient_days | median_clips | median_days | people_2days | people_5days | people_10days | pass_fraction |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SYNTHETIC FIXTURE | all | PD | candidate | 20 | 98 | 90 | 5 | 3.5 | 15 | 10 | 5 | 1 |
| SYNTHETIC FIXTURE | all | PD | usable | 20 | 94 | 90 | 4 | 3.5 | 15 | 10 | 5 | 0.9592 |
| SYNTHETIC FIXTURE | all | control | candidate | 20 | 97 | 90 | 4.5 | 3.5 | 15 | 10 | 5 | 1 |
| SYNTHETIC FIXTURE | all | control | usable | 20 | 94 | 90 | 4 | 3.5 | 15 | 10 | 5 | 0.9691 |
| SYNTHETIC FIXTURE | test | PD | candidate | 6 | 18 | 13 | 2.5 | 2 | 4 | 1 | 0 | 1 |
| SYNTHETIC FIXTURE | test | PD | usable | 6 | 15 | 13 | 2 | 2 | 4 | 1 | 0 | 0.8333 |
| SYNTHETIC FIXTURE | test | control | candidate | 6 | 26 | 25 | 3.5 | 3.5 | 5 | 3 | 1 | 1 |
| SYNTHETIC FIXTURE | test | control | usable | 6 | 26 | 25 | 3.5 | 3.5 | 5 | 3 | 1 | 1 |
| SYNTHETIC FIXTURE | train | PD | candidate | 12 | 65 | 62 | 5 | 5 | 9 | 7 | 4 | 1 |
| SYNTHETIC FIXTURE | train | PD | usable | 12 | 64 | 62 | 5 | 5 | 9 | 7 | 4 | 0.9846 |
| SYNTHETIC FIXTURE | train | control | candidate | 12 | 56 | 50 | 3.5 | 2 | 8 | 5 | 3 | 1 |
| SYNTHETIC FIXTURE | train | control | usable | 12 | 53 | 50 | 2.5 | 2 | 8 | 5 | 3 | 0.9464 |
| SYNTHETIC FIXTURE | validation | PD | candidate | 2 | 15 | 15 | 7.5 | 7.5 | 2 | 2 | 1 | 1 |
| SYNTHETIC FIXTURE | validation | PD | usable | 2 | 15 | 15 | 7.5 | 7.5 | 2 | 2 | 1 | 1 |
| SYNTHETIC FIXTURE | validation | control | candidate | 2 | 15 | 15 | 7.5 | 7.5 | 2 | 2 | 1 | 1 |
| SYNTHETIC FIXTURE | validation | control | usable | 2 | 15 | 15 | 7.5 | 7.5 | 2 | 2 | 1 | 1 |

## Screening on unseen people

Each person contributes total weight one at both levels. Confusion entries in metrics.csv include speaker-equivalent counts and unweighted raw counts. Intervals are stratified speaker bootstrap percentiles.

| source | level | model | metric | estimate | ci_low | ci_high |
| --- | --- | --- | --- | --- | --- | --- |
| SYNTHETIC FIXTURE | participant | dummy | sensitivity | 0 | 0 | 0 |
| SYNTHETIC FIXTURE | participant | dummy | specificity | 1 | 1 | 1 |
| SYNTHETIC FIXTURE | participant | dummy | balanced_accuracy | 0.5 | 0.5 | 0.5 |
| SYNTHETIC FIXTURE | participant | dummy | roc_auc | 0.5 | 0.5 | 0.5 |
| SYNTHETIC FIXTURE | participant | acoustic | sensitivity | 0.8333 | 0.5 | 1 |
| SYNTHETIC FIXTURE | participant | acoustic | specificity | 0.3333 | 0 | 0.8333 |
| SYNTHETIC FIXTURE | participant | acoustic | balanced_accuracy | 0.5833 | 0.3333 | 0.8333 |
| SYNTHETIC FIXTURE | participant | acoustic | roc_auc | 0.8611 | 0.5833 | 1 |
| SYNTHETIC FIXTURE | participant | age_sex | sensitivity | 0 | 0 | 0 |
| SYNTHETIC FIXTURE | participant | age_sex | specificity | 0.6667 | 0.3333 | 1 |
| SYNTHETIC FIXTURE | participant | age_sex | balanced_accuracy | 0.3333 | 0.1667 | 0.5 |
| SYNTHETIC FIXTURE | participant | age_sex | roc_auc | 0.1667 | 0 | 0.4451 |
| SYNTHETIC FIXTURE | participant | acoustic minus dummy | balanced_accuracy_gain | 0.08333 | -0.1667 | 0.3333 |
| SYNTHETIC FIXTURE | participant | acoustic minus age_sex | balanced_accuracy_gain | 0.25 | -0.08333 | 0.5833 |
| SYNTHETIC FIXTURE | single_recording | dummy | sensitivity | 0 | 0 | 0 |
| SYNTHETIC FIXTURE | single_recording | dummy | specificity | 1 | 1 | 1 |
| SYNTHETIC FIXTURE | single_recording | dummy | balanced_accuracy | 0.5 | 0.5 | 0.5 |
| SYNTHETIC FIXTURE | single_recording | dummy | roc_auc | 0.5 | 0.5 | 0.5 |
| SYNTHETIC FIXTURE | single_recording | acoustic | sensitivity | 0.7222 | 0.5833 | 0.8889 |
| SYNTHETIC FIXTURE | single_recording | acoustic | specificity | 0.5167 | 0.2667 | 0.7667 |
| SYNTHETIC FIXTURE | single_recording | acoustic | balanced_accuracy | 0.6194 | 0.4861 | 0.7722 |
| SYNTHETIC FIXTURE | single_recording | acoustic | roc_auc | 0.6347 | 0.512 | 0.7847 |
| SYNTHETIC FIXTURE | single_recording | age_sex | sensitivity | 0 | 0 | 0 |
| SYNTHETIC FIXTURE | single_recording | age_sex | specificity | 0.6667 | 0.3333 | 1 |
| SYNTHETIC FIXTURE | single_recording | age_sex | balanced_accuracy | 0.3333 | 0.1667 | 0.5 |
| SYNTHETIC FIXTURE | single_recording | age_sex | roc_auc | 0.1667 | 0 | 0.4451 |
| SYNTHETIC FIXTURE | single_recording | acoustic minus dummy | balanced_accuracy_gain | 0.1194 | -0.01389 | 0.2722 |
| SYNTHETIC FIXTURE | single_recording | acoustic minus age_sex | balanced_accuracy_gain | 0.2861 | 0.05556 | 0.525 |

## Repeated days

| source | group | repeat_speakers | ever_switched | mean_adjacent_switch_fraction |
| --- | --- | --- | --- | --- |
| SYNTHETIC FIXTURE | PD | 4 | 4 | 0.875 |
| SYNTHETIC FIXTURE | control | 5 | 4 | 0.6333 |

Daily values are arithmetic means. The within-SD distribution uses one estimate per person with multiple days. Adjacent observed days can be many calendar days apart.

![Usable recording days](recording_days.png)

![Exclusions](quality_exclusions.png)

![Within-person variation](score_variation.png)

## Survey feasibility

| measure | value |
| --- | --- |
| status | available |
| survey_rows | 67 |
| exact_duplicate_rows | 0 |
| conflicting_id_rows | 0 |
| dated_rows | 67 |
| first_date | 2020-01-01 |
| last_date | 2020-02-03 |
| complete_item_rows | 66 |
| complete_people | 40 |
| repeated_complete_people | 26 |
| people_with_same_day_voice | 40 |
| people_with_24_32_day_pair | 26 |
| pair_and_origin_voice_people | 26 |
| pair_and_both_days_voice_people | 20 |

Only complete, comparable self-reported Part II subset observations count for pairing. The study did not administer clinician-rated motor Part III through this survey. No progression model was fitted.

## Interpretation

Age and sex may discriminate the enrolled groups. Medication timing, recording environment, repeat participation, self-report and the sustained-vowel quality filter affect who is represented. Single-recording outcomes condition on passing quality. These results do not establish performance on a new microphone.
