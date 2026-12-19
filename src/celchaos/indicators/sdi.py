import time
import numpy as np
import rebound
import chaospy


def compute_sdi(
    sim,
    t_max,
    num_saved_points=200,
    uncertainty_percent=1e-9,
    poly_order=4,
    quad_order=8,
    penalty_value=20.0,
    t_min=1.0,
    print_info=False,
):
    """
    Compute the time series of the Pseudo-Diffusion Exponent (SDI) for a
    planetary system using generalized Polynomial Chaos Expansion (gPCE).

    Parameters
    ----------
    sim : rebound.Simulation
        Initial N-body simulation setup (assumed to start at ``t = 0``).
        The central body must be at index ``0``.
    t_max : float
        Total integration time in the simulation's time units.
    num_saved_points : int, optional
        Number of evaluation times saved in the output arrays (default: 200).
        If set to ``1``, only the final state at ``t_max`` is evaluated.
    uncertainty_percent : float, optional
        Relative half-width of the stellar mass perturbation on ``[-1, 1]``
        (default: 1e-9).
    poly_order : int, optional
        Maximum degree of the Chebyshev polynomials of the second kind
        (default: 4).
    quad_order : int, optional
        Quadrature order for Gauss-Chebyshev nodes; must satisfy
        ``quad_order >= poly_order`` to preserve orthogonality (default: 8).
    penalty_value : float, optional
        Value assigned to remaining time steps if any clone crashes,
        loses a planet (``a <= 0``), or produces non-finite coordinates
        (default: 20.0).
    t_min : float, optional
        Minimum time threshold above which SDI is evaluated; points with
        ``t <= t_min`` are set to ``0.0`` to avoid dividing by ``log(t) <= 0``.
        Must be ``>= 1.0`` (default: 1.0).
    print_info : bool, optional
        If True, print progress updates, early-termination messages, and
        total runtime (default: False).

    Returns
    -------
    times : numpy.ndarray
        Evaluation times of shape ``(num_saved_points,)``.
    sdi_vals : numpy.ndarray
        Computed SDI values of shape ``(num_saved_points,)``.
    status : int
        ``1`` if all clones finished cleanly, ``0`` if integration stopped
        early due to a collision, escape, hyperbolic orbit (``a <= 0``),
        non-finite state, or REBOUND exception.
    """
    # ---------------------------------------------------------
    # 1. Input Validation
    # ---------------------------------------------------------
    num_particles = sim.N - sim.N_var
    if num_particles < 2:
        raise ValueError("Simulation must contain a central body and at least one planet.")
    if t_max <= 0:
        raise ValueError("t_max must be strictly positive.")
    if num_saved_points < 1:
        raise ValueError("num_saved_points must be at least 1.")
    if uncertainty_percent <= 0:
        raise ValueError("uncertainty_percent must be strictly positive.")
    if poly_order < 1:
        raise ValueError("poly_order must be at least 1.")
    if quad_order < poly_order:
        raise ValueError(
            f"quad_order ({quad_order}) must be >= poly_order ({poly_order}) "
            "to preserve polynomial orthogonality."
        )
    if t_min < 1.0:
        raise ValueError("t_min must be >= 1.0 so that log(t) > 0 for t > t_min.")

    start_time = time.perf_counter()

    # ---------------------------------------------------------
    # 2. Polynomial Basis & Quadrature on Standard Domain [-1, 1]
    # ---------------------------------------------------------
    pols, norms = chaospy.expansion.chebyshev_2(
        poly_order, lower=-1, upper=1, physicist=False, normed=False, retall=True
    )
    abscissas, weights = chaospy.quadrature.chebyshev_2(
        quad_order, lower=-1, upper=1, physicist=False
    )
    abscissas = abscissas[0]

    num_clones = len(abscissas)
    num_pols = len(norms)

    poly_evals = np.zeros((num_clones, num_pols))
    for w in range(num_clones):
        for k in range(num_pols):
            poly_evals[w, k] = pols[k](abscissas[w])

    # ---------------------------------------------------------
    # 3. Generate Simulation Clones with Perturbed Stellar Mass
    # ---------------------------------------------------------
    clones = []
    m0_base = sim.particles[0].m
    for w in range(num_clones):
        clone = sim.copy()
        clone.particles[0].m = m0_base * (1.0 + uncertainty_percent * abscissas[w])
        clone.move_to_com()
        clones.append(clone)

    # ---------------------------------------------------------
    # 4. Time Grid & Output Pre-allocation
    # ---------------------------------------------------------
    if num_saved_points == 1:
        times = np.array([float(t_max)])
    else:
        times = np.linspace(0.0, t_max, num_saved_points)

    sdi_vals = np.full(num_saved_points, penalty_value, dtype=float)
    status = 1

    state_dim = (num_particles - 1) * 6
    progress_stride = max(1, num_saved_points // 10)

    # ---------------------------------------------------------
    # 5. Integration & SDI Evaluation Loop
    # ---------------------------------------------------------
    for step_idx, current_time in enumerate(times):
        if current_time <= t_min:
            sdi_vals[step_idx] = 0.0
            continue

        if print_info and step_idx % progress_stride == 0:
            print(f"Integrating... Simulation Time: {current_time:.2f} / {t_max:.2f}")

        states = np.zeros((num_clones, state_dim), dtype=float)

        for w in range(num_clones):
            try:
                clones[w].integrate(current_time, exact_finish_time=False)

                # Extract heliocentric coordinates without mutating the COM frame
                star = clones[w].particles[0]
                sx, sy, sz = star.x, star.y, star.z
                svx, svy, svz = star.vx, star.vy, star.vz

                idx = 0
                for p in range(1, num_particles):
                    part = clones[w].particles[p]
                    a_val = part.orbit(primary=star).a
                    if not np.isfinite(a_val) or a_val <= 0.0:
                        status = 0
                        if print_info:
                            reason = (
                                "hyperbolic orbit (a <= 0)"
                                if np.isfinite(a_val)
                                else "non-finite semi-major axis"
                            )
                            print(
                                f"Planet loss detected in clone {w} at t={current_time:.2f}: "
                                f"planet {p} reached {reason}. "
                                f"Padding remainder with {penalty_value}."
                            )
                        break

                    states[w, idx : idx + 6] = (
                        part.x - sx,
                        part.y - sy,
                        part.z - sz,
                        part.vx - svx,
                        part.vy - svy,
                        part.vz - svz,
                    )
                    idx += 6

                if status == 0:
                    break

            except Exception as e:
                if print_info:
                    print(
                        f"Crash detected in clone {w} at t={current_time:.2f} ({e}). "
                        f"Padding remainder with {penalty_value}."
                    )
                status = 0
                break

        if status == 0:
            break

        if not np.all(np.isfinite(states)):
            if print_info:
                print(
                    f"Non-finite state detected at t={current_time:.2f}. "
                    f"Padding remainder with {penalty_value}."
                )
            status = 0
            break

        # 6. Galerkin Projection
        coefficients = np.einsum("w,ws,wk->ks", weights, states, poly_evals)
        coefficients /= norms[:, None]

        # 7. Covariance Matrix (excluding k=0 mean term)
        cov_matrix = np.zeros((state_dim, state_dim), dtype=float)
        for k in range(1, num_pols):
            cov_matrix += norms[k] * np.outer(coefficients[k], coefficients[k])

        # 8. Pseudo-Diffusion Exponent
        max_eig = max(0.0, float(np.max(np.linalg.eigvalsh(cov_matrix))))
        sdi_vals[step_idx] = np.log(np.sqrt(max_eig) + 1.0) / np.log(current_time)

    end_time = time.perf_counter()

    if print_info:
        print(f"SDI computation finished in {end_time - start_time:.4f} seconds.")

    return times, sdi_vals, status
