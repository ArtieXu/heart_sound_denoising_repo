# Heart Sound Denoising

A Python project for denoising phonocardiogram (PCG) recordings and evaluating
heart-sound and murmur preservation.

The project includes:

- experiments on real resting, walking, and speaking recordings;
- synthetic experiments with known clean signals and murmurs;
- plotting, evaluation metrics, and automated tests.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

Run the real-recording experiment:

```bash
python run_real_experiments.py --data-dir 2MIC --out-dir results_real
```

Run the synthetic murmur experiment:

```bash
python run_final_experiments.py --out-dir results_final
```

Run a quick synthetic experiment:

```bash
python run_final_experiments.py \
  --out-dir results_final_quick \
  --quick \
  --duration-s 4 \
  --max-iter 8
```

Run the tests:

```bash
pytest -q
```

The same tasks are available through `make`:

```bash
make install
make test
make run-real
make run-synthetic
```

## Project Structure

```text
src/pcg_denoise/             Core denoising and analysis code
scripts/                     Data preparation utilities
tests/                       Unit and smoke tests
2MIC/                        Real two-microphone recordings
run_real_experiments.py      Real-data experiment
run_final_experiments.py     Synthetic murmur experiment
results_real/                Real-data outputs
results_final/               Synthetic experiment outputs
```

See [EXPERIMENTS_REPORT.md](EXPERIMENTS_REPORT.md) for experiment details,
results, and interpretation.

## Note

This is a research project. Its heart-sound event detection and denoising
outputs are not intended for clinical diagnosis.
