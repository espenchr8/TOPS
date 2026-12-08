"""Small-signal stability (eigenvalues) of N45 with the central AGC (aFRR).

Based on the TOPS modal-analysis example for N45. The only addition is the
AGC: it is added to the model and connected exactly as in n45_2025_agc.py.

The analysis is run for all cases in MODAL_CASES (as described in the
method): first without the AGC, then with the AGC for several integral
times T_i, and for T_i = 100 s also with a share of the aFRR via HVDC.
A summary table is printed, and an eigenvalue plot is saved as a PDF. The
plot shows the eigenvalues of PLOT_CASE, and in the right panel also the AGC
mode of every case with the AGC. The other AGC settings (T_F, K_P, participating units, HVDC link) are
read from n45_2025_agc.py, so they always match the time simulations.
Place this file in balancing_control/common/ (or n45/); both work.
"""

import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

import tops.dynamic as dps
import tops.modal_analysis as dps_mdl
import tops.ps_models.n45_2025_balanced as model_data

# AGC model (common/agc.py) and the settings of the simulation file
# (n45/n45_2025_agc.py). Works whether this file is placed in common/ or n45/.
BALANCING_CONTROL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BALANCING_CONTROL / "common"))
sys.path.insert(0, str(BALANCING_CONTROL / "n45"))
from agc import add_agc_to_model, connect_agc, regulating_strength_mw_per_hz, user_model_library
import n45_2025_agc as sim


# =============================================================================
# SETTINGS
# =============================================================================

# (name, AGC on, T_i in s, HVDC share)
MODAL_CASES = [
    ("No AGC", False, None, 0.0),
    ("T_i = 25 s", True, 25.0, 0.0),
    ("T_i = 50 s", True, 50.0, 0.0),
    ("T_i = 100 s", True, 100.0, 0.0),
    ("T_i = 200 s", True, 200.0, 0.0),
    ("T_i = 100 s, HVDC 30%", True, 100.0, 0.3),
]
PLOT_CASE = "T_i = 100 s"       # Case whose eigenvalues are shown in the plot (saved as PDF)
SHOW_MODE_SHAPES = False        # Polar plot of the three least damped EM modes

UNSTABLE_LIMIT = 1e-3           # A mode is counted as unstable if Re > this (1/s)


# =============================================================================
# ANALYSIS OF ONE CASE
# =============================================================================

def analyse(agc_on, T_i, hvdc_share):
    """Linearize N45 (with or without the AGC) and identify the modes."""
    model = model_data.load()

    if agc_on:
        B = sum(regulating_strength_mw_per_hz(model).values())
        K_I = B / T_i
        add_agc_to_model(model, T_f=sim.T_F, K_p=sim.K_P, K_i=K_I)
        ps = dps.PowerSystemModel(model=model, user_mdl_lib=user_model_library())
        ps.init_dyn_sim()
        agc = ps.agc["AGC"]
        connect_agc(
            agc, ps,
            hydro_units=sim.HYDRO_AGC_UNITS,
            thermal_units=sim.THERMAL_AGC_UNITS,
            hvdc_share=hvdc_share,
            hvdc_link_split=sim.HVDC_LINK_SPLIT,
        )
    else:
        # AGC off: plain N45 model, exactly as in the TOPS example
        ps = dps.PowerSystemModel(model=model)
        ps.init_dyn_sim()

    ps_lin = dps_mdl.PowerSystemModelLinearization(ps)
    ps_lin.linearize()
    ps_lin.eigenvalue_decomposition()
    eigs, damp, freq = ps_lin.eigs, ps_lin.damping, ps_lin.freq

    # AGC mode: the mode where the AGC integrator state participates most
    k_agc = None
    if agc_on:
        k_int = int(agc.pi.integrator.state_idx_global["x_i"][0])
        participation = np.abs(ps_lin.rev[k_int, :] * ps_lin.lev[:, k_int])
        k_agc = int(np.argmax(participation))

    # FCR mode: slowest non-oscillating mode apart from the AGC mode and the
    # zero eigenvalues
    other = np.where((np.abs(eigs.imag) < 1e-6) & (eigs.real < -UNSTABLE_LIMIT))[0]
    if k_agc is not None:
        other = other[other != k_agc]
    k_fcr = int(other[np.argmax(eigs.real[other])])

    # Electromechanical modes: 0.1-2.0 Hz, sorted by damping
    em = np.where((freq > 0.1) & (freq < 2.0))[0]
    em = em[np.argsort(damp[em])]

    return {
        "ps": ps, "ps_lin": ps_lin, "model": model,
        "eigs": eigs, "damp": damp, "freq": freq,
        "k_agc": k_agc, "k_fcr": k_fcr, "em": em,
        "T_i": T_i, "hvdc_share": hvdc_share,
        "n_unstable": int(np.sum(eigs.real > UNSTABLE_LIMIT)),
        "n_zero": int(np.sum(np.abs(eigs) < 1e-6)),
    }


def agc_mode_text(r):
    """AGC mode as time constant (real) or frequency and damping (oscillating)."""
    k = r["k_agc"]
    if k is None:
        return "-"
    e = r["eigs"][k]
    if abs(e.imag) < 1e-6:
        return f"tau = {-1 / e.real:.0f} s"
    return f"{abs(e.imag) / (2 * np.pi) * 1000:.1f} mHz, {100 * r['damp'][k]:.0f} %"


# =============================================================================
# EIGENVALUE PLOT
# =============================================================================

def plot_eigenvalues(results, plot_case, filename):
    """Left: electromechanical modes of plot_case.

    Right: slow modes near the origin of plot_case, with the FCR mode and the
    AGC mode of every case with the AGC (one marker per case, labelled with
    T_i). This shows that only the AGC mode moves when T_i is changed.
    """
    r = results[plot_case]
    eigs, damp, freq = r["eigs"], r["damp"], r["freq"]
    k_fcr = r["k_fcr"]
    f_hz = eigs.imag / (2 * np.pi)
    upper = f_hz >= 0

    fig, (ax_em, ax_slow) = plt.subplots(1, 2, figsize=(10, 4.2))

    # Electromechanical modes with 5 % and 10 % damping lines
    ax_em.scatter(eigs.real[upper], f_hz[upper], s=12, color="tab:blue")
    f_line = np.linspace(0, 2.0, 50)
    for zeta, ls in ((0.05, "--"), (0.10, ":")):
        sigma = -zeta * 2 * np.pi * f_line / np.sqrt(1 - zeta**2)
        ax_em.plot(sigma, f_line, color="gray", ls=ls, lw=1, label=f"{zeta:.0%} damping")
    for n, i in enumerate(r["em"][:3]):
        ax_em.plot(eigs[i].real, f_hz[i], "o", mfc="none", mec="tab:red", ms=9)
        ax_em.annotate(f"{freq[i]:.2f} Hz, {100 * damp[i]:.1f} %", (eigs[i].real, f_hz[i]),
                       xytext=(-12, (-14, 0, 0)[n]), textcoords="offset points",
                       ha="right", va="center", color="tab:red", fontsize=8)
    ax_em.axvline(0, color="black", lw=0.8)
    ax_em.set_xlim(-2.5, 0.2)
    ax_em.set_ylim(0.1, 2.0)
    ax_em.set_xlabel("Real part (1/s)")
    ax_em.set_ylabel("Frequency (Hz)")
    ax_em.set_title("Electromechanical modes", fontsize=10)
    ax_em.legend(loc="upper left", fontsize=8)
    ax_em.grid(True, alpha=0.4)

    # Slow modes near the origin: all eigenvalues of plot_case ...
    ax_slow.scatter(eigs.real[upper], f_hz[upper] * 1000, s=12, color="tab:blue")
    f_line = np.linspace(0, 0.05, 50)
    for zeta, ls in ((0.05, "--"), (0.10, ":")):
        sigma = -zeta * 2 * np.pi * f_line / np.sqrt(1 - zeta**2)
        ax_slow.plot(sigma, f_line * 1000, color="gray", ls=ls, lw=1)
    ax_slow.plot(eigs[k_fcr].real, 0, "s", ms=9, mfc="none", mec="tab:blue",
                 label=rf"FCR mode, $\tau$ = {-1 / eigs[k_fcr].real:.0f} s")

    # ... and the AGC mode of every case with the AGC. The labels are placed
    # at different heights so that labels of nearby modes do not overlap.
    agc_cases = sorted(
        (res for res in results.values() if res["k_agc"] is not None),
        key=lambda res: -res["eigs"][res["k_agc"]].real,
    )
    placed = []                 # (x, height) of the labels already placed
    star_label = r"AGC mode for each $T_i$"
    hvdc_label = r"AGC mode, $T_i$ = 100 s, 30 % via HVDC"
    for res in agc_cases:
        e = res["eigs"][res["k_agc"]]
        x, y = e.real, abs(e.imag) / (2 * np.pi) * 1000
        if res["hvdc_share"] > 0:
            ax_slow.plot(x, y, "^", ms=10, mfc="none", mec="tab:orange", mew=1.5,
                         zorder=5, label=hvdc_label)
            text = f"{res['T_i']:.0f} s, HVDC"
            hvdc_label = None
        else:
            ax_slow.plot(x, y, "*", ms=14, color="tab:green", label=star_label)
            text = f"{res['T_i']:.0f} s"
            star_label = None
        h = next(h for h in (4, 8, 12, 16, 20)
                 if all(abs(x - xp) > 0.015 or h != hp for xp, hp in placed))
        placed.append((x, h))
        ax_slow.annotate(text, xy=(x, y), xytext=(x, y + h), ha="center", va="bottom",
                         fontsize=8, arrowprops=dict(arrowstyle="-", color="gray", lw=0.6))

    ax_slow.axvline(0, color="black", lw=0.8)
    ax_slow.set_xlim(-0.06, 0.005)
    ax_slow.set_ylim(-1, 22)
    ax_slow.set_xlabel("Real part (1/s)")
    ax_slow.set_ylabel("Frequency (mHz)")
    ax_slow.set_title("Slow modes near the origin", fontsize=10)
    ax_slow.legend(loc="upper left", fontsize=8)
    ax_slow.grid(True, alpha=0.4)

    fig.tight_layout()
    fig.savefig(filename, bbox_inches="tight")


def plot_mode_shapes(r):
    """Generator speed in the three least damped EM modes, coloured by country."""
    ps, ps_lin, model, freq, damp = r["ps"], r["ps_lin"], r["model"], r["freq"], r["damp"]
    mode_idx = ps_lin.get_mode_idx(['em', 'non_conj'], damp_threshold=0.3)[:3]
    mode_shape = ps_lin.rev[np.ix_(ps.gen['GEN'].state_idx_global['speed'], mode_idx)]

    regions = {"Norway": ({11, 12, 13, 14, 15}, "tab:red"),
               "Sweden": ({21, 22, 23, 24}, "tab:blue"),
               "Finland": ({31}, "tab:green")}
    bus_header = list(model["buses"][0])
    bus_area = {str(row[bus_header.index("name")]): int(row[bus_header.index("Area")])
                for row in model["buses"][1:]}
    gen_area = np.array([bus_area[str(b)] for b in ps.gen['GEN'].par["bus"]])

    fig, axes = plt.subplots(1, len(mode_idx), figsize=(4.5 * len(mode_idx), 4.8),
                             subplot_kw={'projection': 'polar'})
    for ax_, i, ms in zip(np.atleast_1d(axes), mode_idx, mode_shape.T):
        ms = ms / np.max(np.abs(ms))
        for region, (codes, color) in regions.items():
            for m in ms[np.isin(gen_area, list(codes)) & (np.abs(ms) > 0.1)]:
                ax_.annotate("", xy=(np.angle(m), np.abs(m)), xytext=(0, 0),
                             arrowprops=dict(arrowstyle="->", color=color, lw=1.2))
            ax_.plot([], [], color=color, label=region)
        ax_.set_ylim(0, 1.05)
        ax_.set_yticklabels([])
        ax_.set_xticklabels([])
        ax_.set_title(f"{freq[i]:.2f} Hz, damping {100 * damp[i]:.1f} %", pad=14)
    np.atleast_1d(axes)[-1].legend(loc="upper left", bbox_to_anchor=(1.05, 1.0))
    fig.tight_layout()


# =============================================================================
# RUN SCRIPT
# =============================================================================

if __name__ == '__main__':
    results = {}
    for name, agc_on, T_i, share in MODAL_CASES:
        print(f"Linearizing: {name} ...")
        results[name] = analyse(agc_on, T_i, share)

    # Summary table
    print("\nModal analysis")
    print("--------------")
    print(f"{'Case':24s}{'AGC mode':>22s}{'FCR mode':>14s}{'Least damped EM mode':>26s}"
          f"{'Unstable':>10s}{'Zero':>6s}")
    for name, r in results.items():
        i = r["em"][0]
        em_text = f"{r['freq'][i]:.3f} Hz, {100 * r['damp'][i]:.1f} %"
        fcr_text = f"tau = {-1 / r['eigs'][r['k_fcr']].real:.0f} s"
        print(f"{name:24s}{agc_mode_text(r):>22s}{fcr_text:>14s}{em_text:>26s}"
              f"{r['n_unstable']:>10d}{r['n_zero']:>6d}")

    # Three least damped EM modes per case (to check that the AGC does not
    # change them)
    print("\nThree least damped electromechanical modes")
    for name, r in results.items():
        modes = ", ".join(f"{r['freq'][i]:.3f} Hz {100 * r['damp'][i]:.1f} %" for i in r["em"][:3])
        print(f"  {name:24s}{modes}")

    plot_eigenvalues(results, PLOT_CASE, "eigenvalues.pdf")
    if SHOW_MODE_SHAPES:
        plot_mode_shapes(results[PLOT_CASE])
    plt.show()
