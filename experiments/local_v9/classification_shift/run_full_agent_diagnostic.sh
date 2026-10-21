#!/usr/bin/env bash
set -euo pipefail
cd '/home/lockr/projects/FrankenML_AlphaFuture2026'
# Run only after the parent assigns four free CPUs. Runs sequentially.
# This is a diagnostic replay of an already revealed audit, not new independent validation.
taskset -c "${FRANKEN_BENCHMARK_CPUS:-0-3}" .venv/bin/python scripts/benchmark_release.py classification --archive '/home/lockr/projects/FrankenML_AlphaFuture2026/submissions/frankenml_solution_v7_flat.zip' --name 'v7_frozen_shift_1200' --output-root experiments/local_v9/diagnostic_shift_benchmarks --outer-split '/home/lockr/projects/FrankenML_AlphaFuture2026/experiments/local_v9/classification_shift/full_agent_diagnostic_split.npz' --seconds 1200 --trials 24 --threads 4
taskset -c "${FRANKEN_BENCHMARK_CPUS:-0-3}" .venv/bin/python scripts/benchmark_release.py classification --archive '/home/lockr/projects/FrankenML_AlphaFuture2026/submissions/frankenml_solution_v9_flat.zip' --name 'v9_frozen_shift_1200' --output-root experiments/local_v9/diagnostic_shift_benchmarks --outer-split '/home/lockr/projects/FrankenML_AlphaFuture2026/experiments/local_v9/classification_shift/full_agent_diagnostic_split.npz' --seconds 1200 --trials 24 --threads 4
