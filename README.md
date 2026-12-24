# celchaos

Python library for computing chaos indicators (MEGNO, PACFI, Pseudo-Diffusion Exponent) of planetary systems using [REBOUND](https://rebound.readthedocs.io/). If you use it for publication, please refer to "celchaos (Caliman & Libert, 2026)".

## Indicators

- **MEGNO (`compute_megno`)**: Time-averaged Mean Exponential Growth factor of Nearby Orbits using REBOUND's variational equations, introduced by Cincotta & Simó (2000) and Cincotta, Giordano, & Simó (2003).
- **PACFI (`compute_pacfi`, `pacfi_from_series`)**: Partial Autocorrelation Function Index, an improved version of the Autocorrelation Function Indicator (ACFI) introduced by Carruba et al. (2021). It can be computed during a REBOUND integration or directly from an existing 1D orbital-element time series.
- **Pseudo-Diffusion Exponent (`compute_sdi`)**: Generalized Polynomial Chaos Expansion (gPCE) stochastic dynamical indicator measuring phase-space diffusion under small parametric perturbations to the mass of the central star via Chebyshev quadrature ([chaospy](https://chaospy.readthedocs.io/en/master/)), based on Vasile & Manzi (2023).

All three integration-based indicators support returning either the full evolution (`num_saved_points > 1`) or only the final value at `t_max` (`num_saved_points = 1`). Early termination events (collisions, escapes, or hyperbolic orbits) are flagged via the returned status (`1` for completed, `0` for early termination), with remaining entries padded using a configurable `penalty_value`.

## Installation

Requires Python 3.10+ and REBOUND 4.0+.

Install directly from GitHub:

```bash
pip install git+[https://github.com/alcaliman/celchaos.git](https://github.com/alcaliman/celchaos.git)
```

For local development (including tests and plotting examples):

```bash
git clone [https://github.com/alcaliman/celchaos.git](https://github.com/alcaliman/celchaos.git)
cd celchaos
pip install -e ".[dev,examples]"
```

## Quick Start

```python
import matplotlib.pyplot as plt
import numpy as np
import rebound
from celchaos import compute_megno, compute_pacfi, compute_sdi

sim = rebound.Simulation()
sim.integrator = "whfast"
sim.G = 4 * np.pi**2
sim.dt = 0.05

sim.add(m=1.0)
sim.add(m=1e-4, a=1.0, e=0.01)
sim.add(m=1e-4, a=2.0, e=0.01)
sim.add(m=1e-4, a=3.5, e=0.01)

t_max = 1e5
num_saved_points = 200

# Time-averaged MEGNO
t_megno, megno_vals, status_megno = compute_megno(
    sim, t_max=t_max, num_saved_points=num_saved_points, seed=42
)

# Rolling PACFI (sampling interval dt_save = 10)
t_pacfi, pacfi_vals, status_pacfi = compute_pacfi(
    sim,
    t_max=t_max,
    num_steps=10001,
    num_saved_points=num_saved_points,
    lag_initial=200,
    lag_final=500,
)

# Pseudo-Diffusion Exponent
t_sdi, sdi_vals, status_sdi = compute_sdi(
    sim,
    t_max=t_max,
    num_saved_points=num_saved_points,
    poly_order=4,
    quad_order=8,
)

# Plot the evolution of all three indicators
fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), constrained_layout=True)

axes[0].plot(t_megno, megno_vals)
axes[0].axhline(
    2.0, color="gray", linestyle="--", linewidth=1, label=r"$\langle Y \rangle = 2$"
)
axes[0].set_title("MEGNO")
axes[0].set_xlabel("Time [yr]")
axes[0].set_ylabel(r"$\langle Y \rangle$")
axes[0].legend()

axes[1].plot(t_pacfi, pacfi_vals)
axes[1].set_title("PACFI")
axes[1].set_xlabel("Time [yr]")
axes[1].set_ylabel("PACFI")

axes[2].plot(t_sdi, sdi_vals)
axes[2].set_title("Pseudo-Diffusion Exponent")
axes[2].set_xlabel("Time [yr]")
axes[2].set_ylabel("SDI")

for ax in axes:
    ax.grid(True, alpha=0.3)

plt.show()
```

To compute PACFI directly from an existing 1D orbital-element time series:

```python
from celchaos import pacfi_from_series

score = pacfi_from_series(
    a_series, lag_initial=200, lag_final=500, pacfi_threshold=0.05
)
```

## Examples

Runnable scripts comparing a stable and an unstable three-planet system are available in `examples/`:

- `examples/megno_example.py`
- `examples/pacfi_example.py` (demonstrates both `compute_pacfi` and standalone `pacfi_from_series`)
- `examples/sdi_example.py`

Run any example from the repository root:

```bash
python examples/sdi_example.py
```

## Running Tests

```bash
pytest -v
```

## References

- **celchaos**:
  - Caliman and Libert, 2026, A&A, accepted
- **MEGNO**:
  - Cincotta, P. M., & Simó, C. (2000). *Simple tools to study global dynamics in non-axisymmetric galactic potentials – I*. Astronomy and Astrophysics Supplement Series, 147(2), 205–228. https://doi.org/10.1051/aas:2000108
  - Cincotta, P. M., Giordano, C. M., & Simó, C. (2003). *Phase space structure of multi-dimensional systems by means of the mean exponential growth factor of nearby orbits*. Physica D: Nonlinear Phenomena, 182(3–4), 151–178. https://doi.org/10.1016/S0167-2789(03)00103-9
- **ACFI (basis for PACFI)**:
  - Carruba, V., Aljbaae, S., Domingos, R. C., Huaman, M., & Barletta, W. (2021). *Chaos identification through the autocorrelation function indicator (ACFI)*. Celestial Mechanics and Dynamical Astronomy, 133, Article 38. https://doi.org/10.1007/s10569-021-10036-6
- **Pseudo-Diffusion Exponent**:
  - Vasile, M., & Manzi, M. (2023). *Polynomial stochastic dynamical indicators*. Celestial Mechanics and Dynamical Astronomy, 135(1), Article 4. https://doi.org/10.1007/s10569-022-10116-1
- **chaospy**:
  - Feinberg, J., & Langtangen, H. P. (2015). *Chaospy: An open source tool for designing methods of uncertainty quantification*. Journal of Computational Science, 11, 46–57. https://doi.org/10.1016/j.jocs.2015.08.008
