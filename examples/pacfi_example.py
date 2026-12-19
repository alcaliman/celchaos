import matplotlib.pyplot as plt
import numpy as np
import rebound

from celchaos import compute_pacfi, pacfi_from_series

SIM_CONFIG = {
    "integrator": "whfast",
    "G": 39.47841760435743,
    "dt": 0.03464101615137757,
    "collision": "line",
}

STABLE_PARTICLES = [
    {
        "m": 0.999999793444311,
        "r": 0.0,
        "x": -1.967149677933541e-05,
        "y": 3.099504044694813e-06,
        "z": -3.832418544720901e-07,
        "vx": -1.5115797052255624e-05,
        "vy": -9.218467229862142e-05,
        "vz": 2.664138400589729e-06,
    },
    {
        "m": 2.065556889998561e-07,
        "r": 0.0040986295351194,
        "x": 0.8452567858727151,
        "y": -0.5353119637852575,
        "z": -0.0091135596987623,
        "vx": 3.356192524375604,
        "vy": 5.306149340352846,
        "vz": 0.1149727137278569,
    },
    {
        "m": 1.6814316545594097e-05,
        "r": 0.0220352314346257,
        "x": 1.2134537275294155,
        "y": -0.2001129048480674,
        "z": 0.0233051188008865,
        "vx": 0.9260392395134084,
        "vy": 5.610769963560557,
        "vz": -0.1577252381761657,
    },
    {
        "m": 6.83043088193565e-07,
        "r": 0.0081849816340108,
        "x": -1.3271417067113358,
        "y": 0.5502289101594172,
        "z": -0.0098608885048126,
        "vx": -1.6809534507450106,
        "vy": -4.761960648779322,
        "vz": -0.0524769770653108,
    },
]

UNSTABLE_PARTICLES = [
    {
        "m": 0.9999997700635936,
        "r": 0.0,
        "x": -2.4905095168842074e-06,
        "y": 1.3811425193885944e-07,
        "z": -3.9186426037095074e-08,
        "vx": -1.25195727519746e-06,
        "vy": -1.0950710033773942e-05,
        "vz": 6.751892841573014e-07,
    },
    {
        "m": 2.2993640635700887e-07,
        "r": 0.0042477817519208,
        "x": -0.3867973330302506,
        "y": -0.9223649010226844,
        "z": 0.0042399669296074,
        "vx": 5.793930622361978,
        "vy": -2.4276591523921924,
        "vz": -0.0089983860430366,
    },
    {
        "m": 3.047556294659122e-07,
        "r": 0.0053218931958891,
        "x": -0.0146240805305466,
        "y": 1.143793556119396,
        "z": 0.0118415476945267,
        "vx": -5.865254794825429,
        "vy": -0.0853501421741115,
        "vz": 0.0032378699960023,
    },
    {
        "m": 2.0934766721446453e-06,
        "r": 0.0107814796542378,
        "x": 1.2342647702834142,
        "y": -0.131172455044972,
        "z": 0.0165288280527616,
        "vx": 0.8154811758973304,
        "vy": 5.509937524956611,
        "vz": -0.3220035075791564,
    },
]


def build_simulation(particles):
    """Build a REBOUND simulation from Cartesian initial conditions."""
    sim = rebound.Simulation()
    sim.integrator = SIM_CONFIG["integrator"]
    sim.G = SIM_CONFIG["G"]
    sim.dt = SIM_CONFIG["dt"]
    sim.collision = SIM_CONFIG["collision"]

    for p in particles:
        sim.add(**p)
    return sim


# 1. Build the stable and unstable systems
sim_stable = build_simulation(STABLE_PARTICLES)
sim_unstable = build_simulation(UNSTABLE_PARTICLES)

# 2. Shared PACFI parameters
t_max = 1e5
num_steps = 10001
orbits_per_save = 200
points_to_save = int(t_max / orbits_per_save) + 1
lag_initial = 200
lag_final = 500
pacfi_threshold = 0.05
penalty_value = 0.0

pacfi_kwargs = dict(
    t_max=t_max,
    num_steps=num_steps,
    num_saved_points=points_to_save,
    lag_initial=lag_initial,
    lag_final=lag_final,
    pacfi_threshold=pacfi_threshold,
    penalty_value=penalty_value,
    print_info=True,
)

# 3. Run both systems with compute_pacfi
print("--- Running stable system ---")
times_stable, pacfi_stable, _ = compute_pacfi(sim=sim_stable, **pacfi_kwargs)

print("\n--- Running unstable system ---")
times_unstable, pacfi_unstable, _ = compute_pacfi(sim=sim_unstable, **pacfi_kwargs)

# 4. Standalone usage: compute PACFI directly from semi-major axis time series
print("\n--- Computing final PACFI from recorded time series (stable system) ---")
sim_series = build_simulation(STABLE_PARTICLES)
sim_series.move_to_com()

num_planets = sim_series.N - 1
sample_times = np.linspace(0.0, t_max, num_steps)
a_series = np.zeros((num_planets, num_steps))

for i, t in enumerate(sample_times):
    if i > 0:
        sim_series.integrate(t, exact_finish_time=False)
    star = sim_series.particles[0]
    for p in range(num_planets):
        a_series[p, i] = sim_series.particles[p + 1].orbit(primary=star).a

planet_scores = [
    pacfi_from_series(
        a_series[p],
        lag_initial=lag_initial,
        lag_final=lag_final,
        pacfi_threshold=pacfi_threshold,
        penalty_value=penalty_value,
    )
    for p in range(num_planets)
]

for p, score in enumerate(planet_scores, start=1):
    print(f"Planet {p} PACFI (from series): {score:.4f}")
print(f"System PACFI (min from series): {min(planet_scores):.4f}")
print(f"System PACFI (compute_pacfi at t_max): {pacfi_stable[-1]:.4f}")

# 5. Plot both curves
plt.figure(figsize=(10, 5))
plt.plot(
    times_stable,
    pacfi_stable,
    color="tab:blue",
    linewidth=2,
    label="Stable",
)
plt.plot(
    times_unstable,
    pacfi_unstable,
    color="tab:red",
    linewidth=2,
    label="Unstable",
)

plt.title("PACFI: Stable vs. Unstable System")
plt.xlabel("Simulation Time (Orbits of Inner Planet)")
plt.ylabel("PACFI")
plt.ylim(-0.05, 1.05)
plt.legend(loc="best")
plt.grid(True, alpha=0.35)
plt.tight_layout()
plt.show()
