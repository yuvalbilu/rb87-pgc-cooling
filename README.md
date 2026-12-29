# rb87-pgc-cooling

Simulate rubidium-87 laser cooling with 3D optical Bloch equations. The
scripts cover atom trajectories, force profiles, temperature sweeps, and
cooling under a time-dependent intensity profile.

## Setup

Run these commands from the repository root to create the local Python
environment and run the tests.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install numpy scipy matplotlib pylcp lmfit pathos numba
.venv/bin/python -m unittest discover
```

## Accelerated solver

Use `rb87-accelerated-run.py` as the launcher for a thermal ensemble, a
paired cold/hot sweep, or a cold-only sweep. Pass the simulation script and
its usual options after the launcher. This example runs two cold ensembles
from 0 K and saves PNG and SVG plots, temperature traces, and run settings.

```bash
.venv/bin/python rb87-accelerated-run.py rb87-cold-temperature-sweep-3d.py \
  --intensity-w-m2 20 40 --atoms 16 --workers 4 --tmax 1e4 \
  --seed 19 --no-show --output-dir example-cold-sweep-results
```

Use an output directory ending in `-results` to keep generated data and
figures local.

## MOT and initial cloud

Pass `--mot-gradients-g-cm GX GY GZ` to specify the signed Cartesian gradients
in G/cm. The linear quadrupole field is
`B = (GX*x, GY*y, GZ*z)`, with `GX + GY + GZ = 0`.
Pass `--initial-radius-mm R` to sample initial positions uniformly by volume
inside a sphere of radius `R` mm centered at the origin. Use `--seed` to
repeat the sampling. The defaults give zero field and an initial position at
the origin.

For example, run a rubidium thermal ensemble with different gradients on all
three axes.

```bash
.venv/bin/python rb87-simulating-many-3d-thermal.py \
  --mot-gradients-g-cm -4 -6 10 --initial-radius-mm 0.5 --seed 19
```

Ensemble trajectories evaluate the quadrupole field at the atom's current
position. Force profiles use the local field at one sampled position for all
velocities in the scan. The cooling-profile generator reads an existing sweep summary, and
`rb87-simulate-cooling-profile.py` applies the MOT and cloud settings when it
simulates that intensity ramp.

## Gaussian beams

Add `--beam-waist-mm 2` to use collimated Gaussian beams with a common
(1/e^2) intensity radius of 2 mm. The beam axes intersect at the origin.
The intensity setting is the peak intensity per beam, and the intensity
at transverse distance `r` is `I(r) = I(0) * exp(-2 * (r / w)^2)`.
This option works with the MOT and the initial cloud radius. Force profiles
use the Gaussian envelope and its gradient at the selected scan position.
