# Repository Guidelines

## Project Structure

This repository simulates rubidium-87 laser cooling. Python sources live at
the root. The `rb87-*.py` entry points run trajectory simulations, force
profiles, and parameter sweeps. Shared simulation code lives in
`molasses_ensemble.py` and `molasses_force_profile.py`. Units and laser
settings live in `molasses_units.py`. MOT fields, cloud sampling, and beam
profiles live in `molasses_mot.py`. The compiled trajectory worker is in
`rb87_accelerated_solver.py`. Tests are in `test_molasses_force_profile.py`.
Save generated runs in `*-results/` directories to keep them out of Git.

## Development Commands

Run commands from the repository root using the project's Python environment.
The scripts run directly from source.

- `.venv/bin/python -m unittest discover` runs the test suite.
- `.venv/bin/python rb87-temperature-sweep-3d.py --help` lists the paired cold
  and hot sweep options.
- `.venv/bin/python rb87-cold-temperature-sweep-3d.py --atoms 2 --workers 1 --intensity-w-m2 80 --tmax 100 --seed 19 --no-show`
  runs a short cold-only smoke test. Add `--output-dir` to save it separately.
- Prefix a supported script with `.venv/bin/python rb87-accelerated-run.py`
  to use the compiled solver.

## Coding and Testing

Use four-space indentation and `snake_case` for Python functions, variables,
and importable modules. Keep CLI filenames and flags hyphenated. Include units
in parameter names and axis labels, such as `beam_waist_mm` or `--tmax` in
units of `1/Gamma`. Reuse the shared conversions and record seeds for
reproducible runs. Match nearby formatting.

Name tests `test_*.py` and methods `test_*`. Use `unittest` and NumPy
numerical assertions. For simulation changes, run a small seeded smoke test
with the affected solver and check the saved outputs. Save new plots as both
PNG and SVG unless there is a reason to use one format. Edits to existing
images can use the requested format.

## Commits and Pull Requests

Recent commits use short, descriptive subjects. Prefer an imperative subject
such as “Add cold-only detuning sweep.” In a pull request, summarize what
changed, include the commands you used to verify it, and link related issues
when applicable. For plotting changes, include a representative figure and
its run settings.
