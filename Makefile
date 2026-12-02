PYTHON := .venv-neurovoz/bin/python

.PHONY: neurovoz train-neurovoz test-neurovoz gate-eval

gate-eval:
	$(PYTHON) scripts/eval_gate.py --split locked_eval --modes legacy v2

neurovoz: train-neurovoz

train-neurovoz:
	$(PYTHON) -m neurovoz.audit
	$(PYTHON) -m neurovoz.splits
	$(PYTHON) -m neurovoz.features
	$(PYTHON) -m neurovoz.wavlm
	$(PYTHON) -m neurovoz.explore
	$(PYTHON) -m neurovoz.baselines
	$(PYTHON) -m neurovoz.train
	$(PYTHON) -m neurovoz.robustness
	$(PYTHON) -c "from neurovoz.final_test import run_final_test; run_final_test(allow_rerun=True)"
	$(PYTHON) -m neurovoz.report
	$(PYTHON) -m unittest -v tests.test_neurovoz phase9.test_acoustics

test-neurovoz:
	.venv-neurovoz/bin/ruff check neurovoz/ tests/test_neurovoz.py
	.venv-neurovoz/bin/mypy --ignore-missing-imports neurovoz/ tests/test_neurovoz.py
	$(PYTHON) -m unittest -v tests.test_neurovoz phase9.test_acoustics
