import time
import numpy as np
import rebound


def compute_megno(
    sim,
    t_max,
    num_saved_points=1,
    penalty_value=20.0,
    seed=None,
    print_info=False,
):
    """
    Compute the time-averaged MEGNO for a REBOUND planetary system.

    Parameters
    ----------
    sim : rebound.Simulation
        Initial N-body simulation setup (assumed to start at ``t = 0`` and
        without pre-existing variational particles). The central body must
        be at index ``0``.
    t_max : float
        Total integration time in the simulation's time units.
    num_saved_points : int, optional
        Number of evaluation points recorded across ``(0, t_max]``
        (default: 1, which evaluates only at ``t_max``).
    penalty_value : float, optional
        Value assigned to remaining evaluation points if the simulation
        crashes, produces non-finite values, or a planet is lost
        (default: 20.0).
    seed : int or None, optional
        Random seed passed to ``sim.init_megno()`` for reproducible
        variational initial conditions (default: None).
    print_info : bool, optional
        If True, print early-termination notices and total runtime
        (default: False).

    Returns
    -------
    times : numpy.ndarray
        Evaluation times of shape ``(num_saved_points,)``.
    megno_values : numpy.ndarray
        Time-averaged MEGNO values of shape ``(num_saved_points,)``.
    status_flag : int
        ``1`` if the simulation finished cleanly, ``0`` if it stopped early
        due to a collision, escape, hyperbolic orbit (``a <= 0``),
        non-finite state, or REBOUND exception.
    """
    # ---------------------------------------------------------
    # 1. Input Validation & Setup
    # ---------------------------------------------------------
    num_particles = sim.N - sim.N_var
    if num_particles < 2:
        raise ValueError("Simulation must contain a central body and at least one planet.")
    if sim.N_var > 0:
        raise ValueError(
            "Simulation already contains variational particles; pass a simulation "
            "without MEGNO or variational equations initialized."
        )
    if t_max <= 0:
        raise ValueError("t_max must be strictly positive.")
    if num_saved_points < 1:
        raise ValueError("num_saved_points must be at least 1.")

    start_time = time.perf_counter()
    status_flag = 1

    sim_copy = sim.copy()
    sim_copy.move_to_com()
    if seed is None:
        sim_copy.init_megno()
    else:
        sim_copy.init_megno(seed=seed)

    # ---------------------------------------------------------
    # 2. Time Grid & Pre-allocation
    # ---------------------------------------------------------
    times = np.linspace(t_max / num_saved_points, t_max, num_saved_points)
    megno_values = np.zeros(num_saved_points, dtype=float)

    # ---------------------------------------------------------
    # 3. Main Integration Loop
    # ---------------------------------------------------------
    i = 0
    t = times[0]

    try:
        for i, t in enumerate(times):
            sim_copy.integrate(t, exact_finish_time=False)

            # Check only real planets (variational particles sit at indices >= num_particles)
            planet_lost = False
            for p in range(1, num_particles):
                a_val = sim_copy.particles[p].orbit(
                    primary=sim_copy.particles[0]
                ).a
                if not np.isfinite(a_val) or a_val <= 0.0:
                    status_flag = 0
                    planet_lost = True
                    megno_values[i:] = penalty_value
                    if print_info:
                        reason = (
                            "hyperbolic orbit (a <= 0)"
                            if np.isfinite(a_val)
                            else "non-finite semi-major axis"
                        )
                        print(
                            f"Simulation stopped earlier at t={t:.2f}: "
                            f"planet {p} reached {reason}. "
                            f"Remaining MEGNO values set to {penalty_value}."
                        )
                    break

            if planet_lost:
                break

            megno_val = sim_copy.megno()
            if not np.isfinite(megno_val):
                status_flag = 0
                megno_values[i:] = penalty_value
                if print_info:
                    print(
                        f"Non-finite MEGNO detected at t={t:.2f}. "
                        f"Remaining MEGNO values set to {penalty_value}."
                    )
                break

            megno_values[i] = megno_val

    except Exception as e:
        status_flag = 0
        megno_values[i:] = penalty_value
        if print_info:
            print(f"Simulation stopped earlier! Crashed at t={t:.2f} due to: {e}")
            print(f"Remaining MEGNO values in the array have been set to {penalty_value}.")

    end_time = time.perf_counter()
    if print_info:
        print(f"MEGNO computation finished in {end_time - start_time:.4f} seconds.")

    return times, megno_values, status_flag