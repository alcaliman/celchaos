import time
import warnings
import numpy as np
import rebound
from statsmodels.tsa.stattools import pacf


def pacfi_from_series(
    series,
    lag_initial=200,
    lag_final=500,
    pacfi_threshold=0.05,
    penalty_value=0.0,
    const_tol=1e-12,
):
    """
    Compute the Partial Autocorrelation Function Index (PACFI) from a 1D
    time series (typically a planet's semi-major axis history).

    Parameters
    ----------
    series : array_like
        1D time series of orbital values.
    lag_initial : int, optional
        Starting lag index (inclusive) of the PACF window (default: 200).
    lag_final : int, optional
        Ending lag index (inclusive) of the PACF window (default: 500).
    pacfi_threshold : float, optional
        Minimum absolute partial autocorrelation counted toward the index
        (default: 0.05).
    penalty_value : float, optional
        Value returned if the input series contains non-finite values or
        the PACF calculation produces non-finite results (default: 0.0).
    const_tol : float, optional
        Relative peak-to-peak tolerance below which the series is treated
        as constant (numerical noise floor) and classified as regular
        (default: 1e-12).

    Returns
    -------
    float
        Fraction of lags in ``[lag_initial, lag_final]`` whose absolute PACF
        exceeds ``pacfi_threshold``. Returns ``0.0`` if the series is too
        short, ``1.0`` if it is constant within ``const_tol``, and
        ``penalty_value`` if the series or PACF output is non-finite.
    """
    if lag_initial < 1:
        raise ValueError("lag_initial must be at least 1.")
    if lag_final < lag_initial:
        raise ValueError("lag_final must be >= lag_initial.")
    if not (0.0 <= pacfi_threshold <= 1.0):
        raise ValueError("pacfi_threshold must be between 0.0 and 1.0.")
    if const_tol < 0.0:
        raise ValueError("const_tol must be non-negative.")

    data = np.asarray(series, dtype=float)
    min_samples = 2 * lag_final + 2

    if data.ndim != 1:
        raise ValueError("series must be a 1D array.")
    if not np.all(np.isfinite(data)):
        return float(penalty_value)
    if len(data) < min_samples:
        return 0.0

    scale = max(float(np.max(np.abs(data))), 1.0)
    if np.ptp(data) <= const_tol * scale:
        warnings.warn(
            "Input series is constant within numerical tolerance "
            f"(const_tol={const_tol:.1e}); returning 1.0 (regular).",
            RuntimeWarning,
        )
        return 1.0

    pcor = pacf(data, nlags=lag_final, method="ld")
    window = np.abs(pcor[lag_initial : lag_final + 1])
    if not np.all(np.isfinite(window)):
        return float(penalty_value)

    window_size = lag_final - lag_initial + 1
    return float(np.sum(window > pacfi_threshold) / window_size)


def compute_pacfi(
    sim,
    t_max,
    num_steps=10001,
    num_saved_points=200,
    lag_initial=200,
    lag_final=500,
    pacfi_threshold=0.05,
    penalty_value=0.0,
    return_all_planets=False,
    print_info=False,
):
    """
    Compute the rolling Partial Autocorrelation Function Index (PACFI) for a
    planetary system.

    Parameters
    ----------
    sim : rebound.Simulation
        Initial N-body simulation setup (assumed to start at ``t = 0``).
        The central body must be at index ``0``.
    t_max : float
        Total integration time in the simulation's time units.
    num_steps : int, optional
        Number of sampled points along ``[0, t_max]`` used to build each
        planet's semi-major axis time series (default: 10001).
    num_saved_points : int, optional
        Number of PACFI evaluation times saved in the output arrays
        (default: 200). If set to ``1``, only the final value at ``t_max``
        is evaluated.
    lag_initial : int, optional
        Starting lag index (inclusive) of the PACF window (default: 200).
    lag_final : int, optional
        Ending lag index (inclusive) of the PACF window (default: 500).
    pacfi_threshold : float, optional
        Minimum absolute partial autocorrelation counted toward the index
        (default: 0.05).
    penalty_value : float, optional
        Value assigned to remaining evaluation points if the simulation
        crashes, produces non-finite values, or a planet becomes hyperbolic
        (default: 0.0).
    return_all_planets : bool, optional
        If True, also return the per-planet PACFI array (default: False).
    print_info : bool, optional
        If True, print sampling frequency, early-termination notices, and
        total runtime (default: False).

    Returns
    -------
    times_pacfi : numpy.ndarray
        Evaluation times of shape ``(num_saved_points,)``.
    pacfi_system : numpy.ndarray
        Minimum PACFI across all planets at each evaluation time, shape
        ``(num_saved_points,)``. For a bound single-planet (two-body) system,
        returns ``1.0`` at all evaluation times.
    pacfi_all : numpy.ndarray, optional
        Per-planet PACFI values of shape ``(num_planets, num_saved_points)``,
        returned only when ``return_all_planets=True``.
    status_flag : int
        ``1`` if the simulation finished cleanly, ``0`` if it stopped early
        due to a collision, escape, hyperbolic orbit (``a <= 0``),
        non-finite state, or REBOUND exception.
    """
    # ---------------------------------------------------------
    # 1. Input Validation & Setup
    # ---------------------------------------------------------
    num_planets = sim.N - sim.N_var - 1
    if num_planets < 1:
        raise ValueError(
            "Simulation must contain a central body and at least one planet."
        )
    if t_max <= 0:
        raise ValueError("t_max must be strictly positive.")
    if num_steps < 2:
        raise ValueError("num_steps must be at least 2.")
    if num_saved_points < 1:
        raise ValueError("num_saved_points must be at least 1.")
    if num_saved_points > num_steps:
        raise ValueError(
            f"num_saved_points ({num_saved_points}) cannot exceed "
            f"num_steps ({num_steps})."
        )
    if lag_initial < 1:
        raise ValueError("lag_initial must be at least 1.")
    if lag_final < lag_initial:
        raise ValueError("lag_final must be >= lag_initial.")
    if not (0.0 <= pacfi_threshold <= 1.0):
        raise ValueError("pacfi_threshold must be between 0.0 and 1.0.")

    start_time = time.perf_counter()
    status_flag = 1

    sim_copy = sim.copy()
    sim_copy.move_to_com()

    # ---------------------------------------------------------
    # 2. Time Grid & Evaluation Indices
    # ---------------------------------------------------------
    times = np.linspace(0.0, t_max, num_steps)

    if num_saved_points == 1:
        eval_steps = np.array([num_steps - 1], dtype=int)
    else:
        eval_steps = np.linspace(0, num_steps - 1, num_saved_points, dtype=int)

    times_pacfi = times[eval_steps]

    # Single-planet (two-body) shortcut: semi-major axis is conserved
    if num_planets == 1:
        a_init = sim_copy.particles[1].orbit(primary=sim_copy.particles[0]).a
        if not np.isfinite(a_init) or a_init <= 0.0:
            status_flag = 0
            pacfi_system = np.full(
                num_saved_points, penalty_value, dtype=float
            )
            pacfi_all = np.full(
                (1, num_saved_points), penalty_value, dtype=float
            )
            if print_info:
                reason = (
                    "hyperbolic orbit (a <= 0)"
                    if np.isfinite(a_init)
                    else "non-finite semi-major axis"
                )
                print(
                    f"Single-planet system has {reason}. "
                    f"PACFI values set to {penalty_value}."
                )
        else:
            warnings.warn(
                "System contains only one planet. In a pure two-body problem "
                "the semi-major axis is conserved, so PACFI is set to 1.0 "
                "(regular).",
                UserWarning,
            )
            pacfi_system = np.ones(num_saved_points, dtype=float)
            pacfi_all = np.ones((1, num_saved_points), dtype=float)
            if print_info:
                print(
                    "Single-planet bound system detected: returning "
                    "PACFI = 1.0 (regular two-body orbit)."
                )

        if return_all_planets:
            return times_pacfi, pacfi_system, pacfi_all, status_flag
        return times_pacfi, pacfi_system, status_flag

    # statsmodels.pacf requires nlags < nobs // 2 -> nobs >= 2 * lag_final + 2
    min_samples = 2 * lag_final + 2
    min_eval_step = min_samples - 1

    if num_steps < min_samples:
        warnings.warn(
            f"num_steps ({num_steps}) is too low for lag_final ({lag_final}). "
            f"At least {min_samples} steps are required to compute PACFI; "
            "all returned metrics will be 0.0."
        )

    a_history = np.zeros((num_planets, num_steps), dtype=float)
    pacfi_system = np.zeros(num_saved_points, dtype=float)
    pacfi_all = np.zeros((num_planets, num_saved_points), dtype=float)

    # ---------------------------------------------------------
    # 3. Informational Printouts
    # ---------------------------------------------------------
    if print_info:
        periods = [
            sim_copy.particles[i].orbit(primary=sim_copy.particles[0]).P
            for i in range(1, num_planets + 1)
        ]
        bound_periods = [p for p in periods if np.isfinite(p) and p > 0]
        if bound_periods:
            p_inner = min(bound_periods)
            dt_sample = t_max / (num_steps - 1)
            points_per_orbit = p_inner / dt_sample
            print(
                f"Sampling frequency: extracting 'a' {points_per_orbit:.2f} "
                "times per orbit of the innermost planet."
            )

        if num_steps >= min_samples:
            time_threshold = times[min_eval_step]
            print(
                f"Note: PACFI values before t={time_threshold:.2f} "
                f"(step {min_eval_step}) will be 0.0 until enough samples "
                "accumulate."
            )

    # ---------------------------------------------------------
    # 4. Main N-body Integration Loop
    # ---------------------------------------------------------
    eval_index = 0
    t = 0.0

    try:
        for step, t in enumerate(times):
            if t > 0.0:
                sim_copy.integrate(t, exact_finish_time=False)

            # Extract heliocentric semi-major axis and check for unbound orbits
            terminated = False
            for p in range(num_planets):
                a_val = sim_copy.particles[p + 1].orbit(
                    primary=sim_copy.particles[0]
                ).a
                if not np.isfinite(a_val) or a_val <= 0.0:
                    status_flag = 0
                    terminated = True
                    pacfi_system[eval_index:] = penalty_value
                    pacfi_all[:, eval_index:] = penalty_value
                    if print_info:
                        reason = (
                            "hyperbolic orbit (a <= 0)"
                            if np.isfinite(a_val)
                            else "non-finite semi-major axis"
                        )
                        print(
                            f"Simulation stopped earlier at t={t:.2f}: "
                            f"planet {p + 1} reached {reason}. "
                            f"Remaining PACFI values set to {penalty_value}."
                        )
                    break
                a_history[p, step] = a_val

            if terminated:
                break

            # ---------------------------------------------------------
            # 5. PACFI Evaluation Block
            # ---------------------------------------------------------
            if eval_index < num_saved_points and step == eval_steps[eval_index]:
                if step >= min_eval_step:
                    pacfi_planets = np.empty(num_planets, dtype=float)
                    for p in range(num_planets):
                        pacfi_planets[p] = pacfi_from_series(
                            a_history[p, : step + 1],
                            lag_initial=lag_initial,
                            lag_final=lag_final,
                            pacfi_threshold=pacfi_threshold,
                            penalty_value=penalty_value,
                        )

                    pacfi_system[eval_index] = np.min(pacfi_planets)
                    pacfi_all[:, eval_index] = pacfi_planets

                eval_index += 1

    except Exception as e:
        status_flag = 0
        pacfi_system[eval_index:] = penalty_value
        pacfi_all[:, eval_index:] = penalty_value
        if print_info:
            print(
                f"Simulation stopped earlier! Crashed at t={t:.2f} due to: {e}"
            )
            print(
                "Remaining PACFI values in the array have been set to "
                f"{penalty_value}."
            )

    end_time = time.perf_counter()
    if print_info:
        print(
            f"PACFI computation finished in {end_time - start_time:.4f} "
            "seconds."
        )

    # ---------------------------------------------------------
    # 6. Return Results
    # ---------------------------------------------------------
    if return_all_planets:
        return times_pacfi, pacfi_system, pacfi_all, status_flag
    return times_pacfi, pacfi_system, status_flag
