# Separate Italian training experiment

Written after the frozen PC-GITA model completed its one-time external evaluation and before fitting an Italian classifier. This follow-up answers the request to train a local model. Results are exploratory within this Italian cohort. Every person in the follow-up has already contributed to the reported external evaluation of the original classifier. Generalization of the Italian-trained head to another corpus or microphone cohort is untested.

Reuse the registered Italian extraction, conservative speaker linkage and scoring eligibility. Stratify all eligible speaker keys by class using the repository’s sorted, seed-42 patient splitter (60% train, 10% validation, 30% test using largest remainders). Retain all visits and takes in the same partition. Fit the four fixed input features in their original order. Use all distinct eligible training takes with equal total speaker weight. Fit median imputation, standardization and L2 logistic regression locally on training only with the same C=1 and seed. Freeze a strict zero log-odds threshold before evaluating. The baseline is the Italian training-speaker class prior. The reference is the original PC-GITA model's already saved score on the same Italian speaker’s first take.

Validation is a descriptive check. Use the fixed model without adjustment on the test partition. The endpoint for both is one VA1 per person from the earliest visit and balanced accuracy with coverage. Report raw confusion, sensitivity, specificity, ROC AUC and stratified speaker-bootstrap intervals. The relatively small test sample limits precision. Persist the model, settings, private split and decision logs separately from both the original model and its external evaluation. The Streamlit app stays unchanged.

Run after the external validation from the same checkout and Python environment.

~~~sh
PY="$HOME/.local/share/neurovox/short-voice/env/bin/python"
env -u PHASE8_UNLOCK "$PY" -m italian_validation.train_local
~~~

The private fit and split live in `~/.local/share/neurovox/italian/local_training/`. [Italian-trained results](../reports/italian_training/report.md) · [Original model external results](../reports/italian_validation/report.md)
