install:
	python -m pip install -r requirements.txt

run:
	python run_real_experiments.py --data-dir 2MIC --out-dir results_real

run-real:
	python run_real_experiments.py --data-dir 2MIC --out-dir results_real

run-synthetic:
	python run_final_experiments.py --out-dir results_final --max-iter 60

test:
	pytest -q
