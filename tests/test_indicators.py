import chaospy
import numpy as np
import pytest
import rebound

from celchaos import (
    compute_megno,
    compute_pacfi,
    compute_sdi,
    pacfi_from_series,
)


def make_regular_sim(num_planets=2):
    """Build a well-separated, stable planetary system in astronomical units."""
    sim = rebound.Simulation()
    sim.integrator = "whfast"
    sim.G = 4 * np.pi**2
    sim.dt = 0.05
    sim.add(m=1.0)
    semi_major_axes = [1.0, 2.0, 3.5, 5.5]
    for a in semi_major_axes[:num_planets]:
        sim.add(m=1e-4, a=a, e=0.01)
    return sim


def make_hyperbolic_sim():
    """Build a system with a planet launched above escape velocity (a < 0)."""
    sim = rebound.Simulation()
    sim.integrator = "whfast"
    sim.G = 4 * np.pi**2
    sim.dt = 0.05
    sim.add(m=1.0)
    sim.add(m=1e-4, a=1.0, e=0.01)
    sim.add(m=1e-4, x=2.0, y=0.0, z=0.0, vx=0.0, vy=15.0, vz=0.0)
    return sim


# ------------------------------------------------------------------
# MEGNO tests
# ------------------------------------------------------------------
def test_megno_regular_and_reproducible():
    sim = make_regular_sim(num_planets=2)
    t1, m1, s1 = compute_megno(sim, t_max=50.0, num_saved_points=5, seed=42)
    t2, m2, s2 = compute_megno(sim, t_max=50.0, num_saved_points=5, seed=42)

    assert s1 == 1 and s2 == 1
    assert t1.shape == (5,) and m1.shape == (5,)
    assert np.all(np.isfinite(m1))
    assert np.allclose(m1, m2)
    # Regular orbits oscillate around MEGNO ~ 2
    assert 1.5 < m1[-1] < 2.5


def test_megno_hyperbolic_stops_and_pads():
    sim = make_hyperbolic_sim()
    times, vals, status = compute_megno(
        sim, t_max=10.0, num_saved_points=5, penalty_value=20.0, seed=42
    )

    assert status == 0
    assert times.shape == (5,)
    assert np.all(vals == 20.0)


# ------------------------------------------------------------------
# PACFI tests
# ------------------------------------------------------------------
def test_pacfi_regular_and_all_planets():
    sim = make_regular_sim(num_planets=2)
    times, sys_vals, all_vals, status = compute_pacfi(
        sim,
        t_max=50.0,
        num_steps=120,
        num_saved_points=5,
        lag_initial=10,
        lag_final=20,
        return_all_planets=True,
    )

    assert status == 1
    assert times.shape == (5,)
    assert times[-1] == pytest.approx(50.0)
    assert sys_vals.shape == (5,)
    assert all_vals.shape == (2, 5)
    assert np.all((sys_vals >= 0.0) & (sys_vals <= 1.0))
    assert np.allclose(sys_vals, np.min(all_vals, axis=0))


def test_pacfi_single_saved_point():
    sim = make_regular_sim(num_planets=2)
    times, sys_vals, status = compute_pacfi(
        sim,
        t_max=50.0,
        num_steps=120,
        num_saved_points=1,
        lag_initial=10,
        lag_final=20,
    )

    assert status == 1
    assert times.shape == (1,)
    assert times[0] == pytest.approx(50.0)
    assert sys_vals.shape == (1,)


def test_pacfi_hyperbolic_stops_and_pads():
    sim = make_hyperbolic_sim()
    times, vals, status = compute_pacfi(
        sim,
        t_max=10.0,
        num_steps=100,
        num_saved_points=5,
        lag_initial=10,
        lag_final=20,
        penalty_value=-1.0,
    )

    assert status == 0
    assert np.all(vals == -1.0)


def test_pacfi_from_series_edge_cases():
    # Too short -> 0.0
    assert pacfi_from_series(np.ones(10), lag_initial=10, lag_final=20) == 0.0

    # Non-finite -> penalty_value
    bad = np.linspace(1.0, 2.0, 100)
    bad[50] = np.nan
    assert (
        pacfi_from_series(bad, lag_initial=10, lag_final=20, penalty_value=-1.0)
        == -1.0
    )


# ------------------------------------------------------------------
# SDI tests
# ------------------------------------------------------------------
def test_sdi_chebyshev_orthogonality():
    """Guard against chaospy API changes breaking polynomial orthogonality."""
    poly_order, quad_order = 4, 8
    pols, norms = chaospy.expansion.chebyshev_2(
        poly_order, lower=-1, upper=1, physicist=False, normed=False, retall=True
    )
    abscissas, weights = chaospy.quadrature.chebyshev_2(
        quad_order, lower=-1, upper=1, physicist=False
    )
    abscissas = abscissas[0]

    poly_evals = np.array([[p(x) for p in pols] for x in abscissas])
    gram = poly_evals.T @ (weights[:, None] * poly_evals)
    assert np.allclose(gram, np.diag(norms), atol=1e-12)


def test_sdi_four_planets_regular():
    sim = make_regular_sim(num_planets=4)
    times, vals, status = compute_sdi(
        sim,
        t_max=20.0,
        num_saved_points=5,
        poly_order=2,
        quad_order=4,
    )

    assert status == 1
    assert times.shape == (5,)
    assert vals.shape == (5,)
    assert vals[0] == 0.0  # t = 0 <= t_min
    assert np.all(np.isfinite(vals))
    assert np.all(vals >= 0.0)


def test_sdi_hyperbolic_stops_and_pads():
    sim = make_hyperbolic_sim()
    times, vals, status = compute_sdi(
        sim,
        t_max=5.0,
        num_saved_points=5,
        poly_order=2,
        quad_order=4,
        penalty_value=20.0,
    )

    assert status == 0
    assert vals[0] == 0.0          # t = 0.0 <= t_min
    assert np.all(vals[1:] == 20.0)  # t > t_min padded after planet loss


def test_sdi_invalid_quad_order():
    sim = make_regular_sim(num_planets=2)
    with pytest.raises(ValueError, match="quad_order"):
        compute_sdi(sim, t_max=10.0, poly_order=4, quad_order=2)
