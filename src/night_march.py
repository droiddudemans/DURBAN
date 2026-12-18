"""
Coupled plate-temperature / gas-temperature march for one Martian night, driven by MEDA data.

    T_p(x,t)      plate temperature, x = 0 at the channel mouth, x = L at the back
    T_gas(x,y,t)  gas temperature in the half-channel 0 <= y <= H/2

Usage: python night_march.py PS.CSV RHS.CSV TIRS.CSV
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.linalg import solve_banded
from pathlib import Path

import al_thermal          # T-dependent aluminium k, rho, c
import channel_T as ct     # CO2 properties and gas solver (sources documented there)
import channel_fv as cfv
import water_thermal       # frost point and latent-heat bound


# ---------------------------------------------------------------------------------------------
# Constants and user choices
# ---------------------------------------------------------------------------------------------
SIGMA_SB = 5.670374419e-8                    # Stefan-Boltzmann constant [W m^-2 K^-4], CODATA 2018
R_GAS = 8.314462618              # J/(mol K), CODATA 2018
M_H2O = 18.015e-3                # kg/mol (same value as in channel_fv.D_h2o_co2)

L, H, W, DELTA, EPS = 0.03, 0.006, 7, 7.5e-5, 0.85   # plate length, gap, plate width, thickness [m], emissivity (design inputs)
U_MEAN = 0.01                           # mean gas speed [m/s]; ASSUMED, no source
R_GROUND = 1                            # ground IR reflectance of the sheet under the device; ASSUMED

N, NY, NXG = 40, 40, 400                     # plate cells, gas grid in y and x
DT, BIN_S = 20.0, 60.0                       # plate time step and MEDA bin width [s]
T_END_H = 90 * 24 + 5.5                      # stop at 05:30 on sol 90, before the morning warming

PATH_TO_PLOTS_OUT = "C:/Users/mayom/Documents/Research/DURBAN/tests/gas_solutions"


# ---------------------------------------------------------------------------------------------
# MEDA forcing: read the three CSV files and take 1-minute medians
# ---------------------------------------------------------------------------------------------
def load_forcing(ps_csv, rhs_csv, tirs_csv):
    """
    Returns a dict with t [s from first sample], P [Pa], T [K] (RHS thermistor, used as a
    proxy for air temperature), vmr [ppmv], E_down and E_up [W/m^2], and t0_h.
    """
    def read(path, columns):
        df = pd.read_csv(path)
        # LTST is 'SSSS HH:MM:SS' (sol, local true solar time) -> absolute hours
        p = df["LTST"].str.strip().str.extract(r"(\d+) (\d+):(\d+):(\d+)").astype(int)
        hours = (p[0] * 24 + p[1] + p[2] / 60 + p[3] / 3600).to_numpy()
        return hours, [df[c].to_numpy(float) for c in columns]

    t_ps, (P,) = read(ps_csv, ["PRESSURE"])
    t_rh, (T, vmr) = read(rhs_csv, ["HUMIDITY_LOCAL_TEMP", "VOLUME_MIXING_RATIO"])
    t_ir, (E_down, E_up) = read(tirs_csv, ["DOWNWARD_LW_IRRADIANCE", "UPWARD_LW_IRRADIANCE"])

    t0_h = min(t_ps.min(), t_rh.min())
    edges = np.arange(0.0, (T_END_H - t0_h) * 3600 + BIN_S, BIN_S)
    centres = 0.5 * (edges[:-1] + edges[1:])

    def binned(t_h, v):
        ts = (t_h - t0_h) * 3600
        ok = ~np.isnan(v) & (ts >= edges[0]) & (ts < edges[-1])
        med = pd.Series(v[ok]).groupby(np.digitize(ts[ok], edges) - 1).median()
        return np.interp(centres, centres[med.index], med.values)    # interpolate over empty bins

    return dict(t=centres, t0_h=t0_h,
                P=binned(t_ps, P), T=binned(t_rh, T), vmr=binned(t_rh, vmr),
                E_down=binned(t_ir, E_down), E_up=binned(t_ir, E_up))


# ---------------------------------------------------------------------------------------------
# Radiation: view factor to the mouth and incident IR
# ---------------------------------------------------------------------------------------------
def view_factor(x):
    """
    Wall element at depth x to the open mouth of a slot of gap H (Hottel crossed strings, 2-D):
        F(x) = 1/2 (1 - x / sqrt(x^2 + H^2))
    Assumes a slot that is infinitely wide.
    """
    return 0.5 * (1.0 - x / np.sqrt(x**2 + H**2))


def incident_IR(forc):
    """
    Position- and time-dependent incident longwave radiation [W/m²].
    """
    x = np.linspace(0.0, L, N + 1)

    return view_factor(x)[:, None] * (
        forc["E_down"][None, :] + (1 - R_GROUND) * forc["E_up"][None, :]
    ) # (N, n_forcing)


# ---------------------------------------------------------------------------------------------
# Gas side: temperature field and wall heat flux for the current plate profile
# ---------------------------------------------------------------------------------------------
def gas_solve(Tp, xc, T_in, P):
    """
    Graetz-type problem:  u(y) dT/dx = alpha d2T/dy2
    with T(x, H/2) = T_p(x), dT/dy(x, 0) = 0, T(0, y) = T_in.

    Assumes: quasi-steady gas (residence time much shorter than the plate time scale),
    fully developed Poiseuille flow, no axial conduction (Pe >> 1), pure CO2 (~95 % of the
    atmosphere), constant properties at T_ref = (T_in + mean T_p)/2 and the current pressure,
    and no wall temperature jump (Kn << 1; revisit for small H or low P).

    Returns: s (contains alpha as s["alpha"]), x, y, T[x, y], Tb[x]
    """
    s = ct.co2_state(0.5 * (T_in + Tp.mean()), P)
    x, y, T = ct.solve_channel(lambda xx: float(np.interp(xx, xc, Tp)),
                               T_in, H, L, U_MEAN, s["alpha"], NY, NXG)
    Tb = ct.bulk_temperature(y, T, H, U_MEAN)          # mixing-cup temperature
    return s, x, y, T, Tb

def wall_heat_flux(s, x, Tb):
    """
    Cell-averaged wall heat flux estimated from the discretized gas energy balance:
        q_w,i = rho c_p u_mean (H/2) (T_b(x_i-1/2) - T_b(x_i+1/2)) / dx
    This equals the cell average of -k dT/dy at the wall, and stays finite at the leading
    edge where the point-wise gradient diverges.
    """
    Tb_faces = np.interp(np.linspace(0.0, L, N + 1), x, Tb)
    return s["rho"] * s["cp"] * U_MEAN * (H / 2) * -np.diff(Tb_faces) / (L / N)


# ---------------------------------------------------------------------------------------------
# Plate side: one implicit time step of the heat equation
# ---------------------------------------------------------------------------------------------

def plate_step(T, dt, q_w, F, G):
    """
    Per plate face, with half-thickness d = delta/2:
        rho c d dT/dt = d d/dx(k dT/dx) + q_w
                       + eps * (G - F * sigma * T^4)

    G is the incident irradiance already multiplied by the geometrical
    view factor F. It has one value per plate cell.
    """
    d, dx = 0.5 * DELTA, L / N

    k = np.array([al_thermal.get_thermal_conductivity(t) for t in T])
    rho = np.array([al_thermal.get_density(t) for t in T])
    cp = np.array([al_thermal.get_specific_heat(t) for t in T])

    C = rho * cp * d
    cond = d * 0.5 * (k[1:] + k[:-1]) / dx**2

    # Radiation coefficient for emission
    rad = EPS * SIGMA_SB * F

    ab = np.zeros((3, N))
    ab[0, 1:] = -cond
    ab[1] = C / dt + 4 * rad * T**3
    ab[1, :-1] += cond
    ab[1, 1:] += cond
    ab[2, :-1] = -cond

    # G already includes the view factor
    rhs = C / dt * T + q_w + 3 * rad * T**4 + EPS * G

    return solve_banded((1, 1), ab, rhs)


def get_water_capture_rate(
    C_in,
    T_wall,
    P,
    T_gas_avg,
    u_bar=U_MEAN,
    dx=L / N,
    ny=NY,
    n_up=6,
    b=H / 2
):
    """
    Determines the total water-mass capture rate in the channel
    for both channel walls.

    Returns capture rate in mg/s.
    """

    D = cfv.D_h2o_co2(T_gas_avg, P)

    nx = round(L / dx)

    # Dimensionless length of the plated section.
    L_over_b = L / b

    # Dimensionless upstream length, chosen to give approximately
    # n_up upstream cells.
    dx_dimensionless = L_over_b / nx
    up_over_b = n_up * dx_dimensionless

    # Solve concentration field.
    result = cfv.solve(
        Pe_b=u_bar * b / D,
        L_over_b=L_over_b,
        up_over_b=up_over_b,
        nx=nx,
        ny=ny,
        C_in=C_in,
        wall_temperatures=T_wall
    )

    # IMPORTANT: use the actual upstream cell count returned by solve.
    capture_flux = cfv.get_capture_rate(
        result["C"],
        b,
        D=D,
        dy=result["dy"],
        n_up=result["n_up"],
        T_wall=T_wall
    )

    # Flux [kg/m²/s] * width [m] * dx [m] * 2 walls
    # Convert kg/s to mg/s.
    total_capture_rate = (
        2 * W * (L / nx) * np.sum(capture_flux) * 1e6
    )

    return total_capture_rate



# ---------------------------------------------------------------------------------------------
# Time march: alternate between the gas solve and the plate step
# ---------------------------------------------------------------------------------------------
def march(forc, dt=DT, t_end=None):
    """Initial condition: T_p(x, 0) = T_in(0), i.e. the plate starts at air temperature."""
    t_end = forc["t"][-1] if t_end is None else t_end
    times = np.arange(0.0, t_end + 0.5 * dt, dt)
    nt = len(times)

    # forcing interpolated to the model time steps
    # -The reason we interpolate is because we'd like to model the plate-gas interaction over
    # equally spaced time steps from t = 0 to t = t_end. To do so, we must interpolate in those
    # points in time where data points were not taken for T_in, P, vmr and G-
    T_in = np.interp(times, forc["t"], forc["T"])
    P = np.interp(times, forc["t"], forc["P"])
    vmr = np.interp(times, forc["t"], forc["vmr"])
    G_forcing = incident_IR(forc)

    G = np.array([
        np.interp(times, forc["t"], G_forcing[i, :])
        for i in range(N)
    ])

    xc = (np.arange(N) + 0.5) * L / N
    F = view_factor(xc)
    Tp = np.full(N, T_in[0])

    #h contains all the arrays for important quantities in time and/or space.
    h = dict(t=times, x=xc, T_in=T_in, P=P, vmr=vmr, G=np.zeros((N, nt)), T_p=np.zeros((N, nt)),
             Tb_out=np.zeros(nt), Q_sens=np.zeros(nt), T_ref=np.zeros(nt),
             Pe=np.zeros(nt), T_frost=np.zeros(nt), snapshots=[])
    snap_times = list(np.linspace(0.0, t_end, 12))     # gas fields saved for plotting

    for n, t in enumerate(times):
        #Go over all time slices
        #--Assume wall temperature is static and solve for gas temperature.
        #   This assumption is valid since the metal should have a slower thermal
        #   response time than the gas--
        s, x, y, T, Tb = gas_solve(Tp, xc, T_in[n], P[n])
        # T is the gas temperature in x,y
        q_w = wall_heat_flux(s, x, Tb) # Heat flux at only 1 face plate. Multiply by 2 for gas on both sides of plate

        # diagnostics
        h["T_p"][:, n] = Tp
        h["G"][:, n] = G[:, n]
        h["Tb_out"][n] = Tb[-1]
        h["Pe"][n] = U_MEAN * H / s["alpha"] #Peclet number
        h["T_frost"][n] = water_thermal.frost_point(vmr[n] * 1e-6 * P[n])

        h["Q_sens"][n] = q_w.sum() * L / N  #Sum to integrate, the dx's add up to L and we devide by N to get a sort of average power into the plate per width of the plate. [W\m]
        #The above is an average estimate of power per x-cell. It's used to compare the total power necessary for cooling CO2 and freezing H2O later.
        h["T_ref"][n] = 0.5 * (T_in[n] + Tp.mean()) #Again also used in the diagnostics to check water vapour latent heat later per x-cell

        if snap_times and t >= snap_times[0] - 0.5 * dt:
            #Keep screenshots of gas temperature basically
            h["snapshots"].append(dict(t=t, x=x.copy(), y=y.copy(), T=T.copy()))
            snap_times.pop(0) #Remove this time because we already snapped here

        if n < nt - 1:
            # Keep solving for temperature as long as the time has not ran out.
            Tp = plate_step(Tp, dt, q_w, F, G[:, n + 1])
    
    if np.average(h["Pe"]) < 10:
        print(f"Warning: Peclet number: Pe = {np.average(h["Pe"]):.2f} less than 10! Expect more than 10{'%'} error in q_w due to neglecting axial diffusion.")

    return h


# ---------------------------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------------------------
def draw_gas(ax, snap, **kwargs):
    """Plot one gas snapshot, mirrored about the centreline."""
    y = np.concatenate([-snap["y"][::-1], snap["y"][1:]]) * 1e3
    T = np.concatenate([snap["T"][:, ::-1], snap["T"][:, 1:]], axis=1)
    im = ax.pcolormesh(snap["x"] * 1e3, y, T.T, shading="auto", **kwargs)
    ax.set(xlabel="x [mm]", ylabel="y [mm]", title=f"t = {snap['t'] / 3600:.2f} h after start")
    return im


def plot_summary(forc, h, path="night_march.png"):
    offset = forc["t0_h"] - 90 * 24                    # model seconds -> LTST hours on sol 90
    th, tf = h["t"] / 3600 + offset, forc["t"] / 3600 + offset
    fig, ax = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)

    # plate temperature map
    m = ax[0, 0].pcolormesh(th, h["x"] * 1e3, h["T_p"], shading="auto")
    ax[0, 0].set(xlabel="LTST on sol 90 [h]", ylabel="x [mm]", title="T_p(x,t) [K]")
    fig.colorbar(m, ax=ax[0, 0])

    # temperatures against time
    ax[0, 1].plot(th, h["T_in"], "k", label="T_in (MEDA)")
    for i, name in [(0, "mouth"), (N // 2, "mid"), (-1, "back")]:
        ax[0, 1].plot(th, h["T_p"][i], label=f"T_p {name}")
    ax[0, 1].plot(th, h["Tb_out"], "--", label="T_bulk outlet")
    ax[0, 1].plot(th, h["T_frost"], ":", label="frost point")

    # forcing, with irradiances shown as blackbody-equivalent temperatures (unit emissivity)
    ax[1, 0].plot(tf, forc["T"], "k", label="T_air")
    ax[1, 0].plot(tf, (forc["E_up"] / SIGMA_SB) ** 0.25, label="T_ground")
    ax[1, 0].plot(tf, (forc["E_down"] / SIGMA_SB) ** 0.25, label="T_sky")

    for a in (ax[0, 1], ax[1, 0]):
        a.set(xlabel="LTST on sol 90 [h]", ylabel="T [K]")
        a.legend(fontsize=8)

    # final gas field
    fig.colorbar(draw_gas(ax[1, 1], h["snapshots"][-1]), ax=ax[1, 1], label="T_gas [K]")
    fig.savefig(path, dpi=130)
    plt.close(fig)


def add_summary(forc, h, path="night_march.png"):
    """
    Generate the standard summary plots and a text report containing
    the physical setup, forcing conditions, numerical parameters,
    and simulation results.

    Saves:
        path: Summary plots.
        path.with_name(...): Simulation parameters and diagnostics.
    """

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------
    # 1. Generate the existing summary plots
    # --------------------------------------------------------

    plot_summary(forc, h, path=path)

    # --------------------------------------------------------
    # 2. Extract physical and numerical information
    # --------------------------------------------------------

    duration_h = (h["t"][-1] - h["t"][0]) / 3600

    plate_temperature = h["T_p"]
    gas_temperature = np.concatenate([
        s["T"].ravel() for s in h["snapshots"]
    ])

    # Geometry
    channel_area = W * H
    plate_area_one_face = L * W
    plate_area_both_faces = 2 * L * W
    plate_volume = L * W * DELTA

    # Flow
    volumetric_flow = U_MEAN * channel_area

    # Atmospheric forcing
    P_min, P_max = np.min(forc["P"]), np.max(forc["P"])
    T_min, T_max = np.min(forc["T"]), np.max(forc["T"])
    VMR_min, VMR_max = np.min(forc["vmr"]), np.max(forc["vmr"])

    # Results
    Pe_min, Pe_max = np.min(h["Pe"]), np.max(h["Pe"])

    Tp_min, Tp_max = plate_temperature.min(), plate_temperature.max()

    Tg_min, Tg_max = gas_temperature.min(), gas_temperature.max()

    Tf_min, Tf_max = np.min(h["T_frost"]), np.max(h["T_frost"])

    # Numerical settings
    dt_actual = np.mean(np.diff(h["t"])) if len(h["t"]) > 1 else 0

    # --------------------------------------------------------
    # 3. Construct the report
    # --------------------------------------------------------

    report = f"""
============================================================
                 SIMULATION SUMMARY
============================================================

PHYSICAL SETUP
------------------------------------------------------------
Plate length                  : {L:.5f} m  ({L*100:.2f} cm)
Plate width                   : {W:.5f} m  ({W:.2f} m)
Channel gap                   : {H:.5f} m  ({H*1000:.2f} mm)
Plate thickness               : {DELTA:.6f} m  ({DELTA*1000:.3f} mm)

Plate area (one face)         : {plate_area_one_face:.5f} m^2
Plate area (both faces)       : {plate_area_both_faces:.5f} m^2
Plate volume (one plate)      : {plate_volume:.6f} m^3

Channel cross-sectional area  : {channel_area:.5f} m^2
Channel volume                : {L*channel_area:.6f} m^3

THERMAL DESIGN
------------------------------------------------------------
Emissivity                    : {EPS:.3f}
Ground IR reflectance         : {R_GROUND:.3f}
Stefan-Boltzmann constant     : {SIGMA_SB:.6e} W/(m^2 K^4)

FLOW CONDITIONS
------------------------------------------------------------
Mean gas velocity             : {U_MEAN:.4f} m/s
Volumetric flow rate          : {volumetric_flow:.6e} m^3/s
Volumetric flow rate          : {volumetric_flow*1000:.4f} L/s

ATMOSPHERIC FORCING (MEDA)
------------------------------------------------------------
Pressure range                : {P_min:.2f} - {P_max:.2f} Pa
Air temperature range         : {T_min:.2f} - {T_max:.2f} K
Water VMR range               : {VMR_min:.2f} - {VMR_max:.2f} ppmv
Mean water VMR                : {np.mean(forc["vmr"]):.2f} ppmv

SIMULATION RESULTS
------------------------------------------------------------
Simulation duration           : {duration_h:.2f} hours
Plate temperature range       : {Tp_min:.2f} - {Tp_max:.2f} K
Gas temperature range         : {Tg_min:.2f} - {Tg_max:.2f} K
Frost point range             : {Tf_min:.2f} - {Tf_max:.2f} K

Peclet number range           : {Pe_min:.2f} - {Pe_max:.2f}
Mean Peclet number            : {np.mean(h["Pe"]):.2f}

NUMERICAL SETTINGS
------------------------------------------------------------
Plate grid cells (N)          : {N}
Gas grid (NXG x NY)            : {NXG} x {NY}
Plate time step                : {DT:.2f} s
Actual march time step         : {dt_actual:.2f} s
MEDA bin width                 : {BIN_S:.2f} s

ADDITIONAL DIAGNOSTICS
------------------------------------------------------------
Mean sensible heat term       : {np.mean(h["Q_sens"]):.6e} W/m
Maximum sensible heat term    : {np.max(np.abs(h["Q_sens"])):.6e} W/m

============================================================
"""

    # --------------------------------------------------------
    # 4. Save report alongside the plots
    # --------------------------------------------------------

    report_path = path.with_name("simulation_parameters.txt")
    report_path.write_text(report, encoding="utf-8")

    print(report)
    print(f"Summary plots saved to: {path}")
    print(f"Simulation report saved to: {report_path}")

    return report



def plot_snapshots(h, path="gas_snapshots.png", ncols=4):
    snaps = h["snapshots"]
    nrows = int(np.ceil(len(snaps) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.5 * nrows),
                             constrained_layout=True, squeeze=False)

    vmin = min(s["T"].min() for s in snaps)            # common colour scale
    vmax = max(s["T"].max() for s in snaps)
    for ax, snap in zip(axes.flat, snaps):
        im = draw_gas(ax, snap, cmap="inferno", vmin=vmin, vmax=vmax)
    for ax in axes.flat[len(snaps):]:
        ax.axis("off")

    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.85, label="Gas temperature [K]")
    fig.suptitle("Gas temperature through the Martian night", fontsize=15)
    fig.savefig(path, dpi=180)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------
# Main: load data, verify, run, plot
# ---------------------------------------------------------------------------------------------
def main(ps_csv, rhs_csv, tirs_csv):
    forc = load_forcing(ps_csv, rhs_csv, tirs_csv)
    print(f"window {forc['t'][-1] / 3600:.2f} h | T {forc['T'].min():.1f}-{forc['T'].max():.1f} K | "
          f"P {forc['P'].min():.1f}-{forc['P'].max():.1f} Pa | mean VMR {forc['vmr'].mean():.1f} ppmv")

    print("\n##############################################################################################")
    print(" Before calculating the water-vapour capture over the time period specified we do a few tests.")
    print("##############################################################################################\n")
    # time-step convergence over the first hour
    a, b = (march(forc, dt=dt, t_end=3600.0)["T_p"][:, -1] for dt in (DT, DT / 2))
    print(f"dt convergence at 1 h: max |dT_p| = {np.abs(a - b).max():.4f} K")
    #Basically step the temperature in a courser and finer grid. It should be that the temperature solution be nearly the same if convergence has already occured within an hour.

    # latent heat check: upper bound (all vapour deposited) against sensible heat from the gas
    h = march(forc)
    latent = np.array([water_thermal.latent_upper_bound(
        dict(rho=ct.co2_state(Tr, P)["rho"], T_ref=Tr), vmr, U_MEAN, H)
        for Tr, P, vmr in zip(h["T_ref"], h["P"], h["vmr"])])
    keep = h["t"] > 600.0                              # Q_sens starts at zero, so skip 10 min
    ratio = latent[keep] / np.abs(h["Q_sens"][keep])
    print(f"Pe_H {h['Pe'].min():.1f}-{h['Pe'].max():.1f} | latent/sensible: median {np.median(ratio):.1%}, "
          f"95th pct {np.percentile(ratio, 95):.1%}, max {ratio.max():.1%}")

    plot_dir = Path(PATH_TO_PLOTS_OUT) / f"u={U_MEAN:.2f}"
    plot_dir.mkdir(parents=True, exist_ok=True)

    add_summary(forc, h, path=plot_dir / "night_march.png")
    plot_snapshots(h, path=plot_dir / "gas_snapshots.png")

    print("\n##############################################################################################")
    print(" Calculating the water-vapour capture in mass over the night and plotting the rate of capture.")
    print("##############################################################################################\n")

    #To calculate the water-vapour capture rate we must first determine whether (at each T_p(x)) water may be captured.
    #To do so we must calculate the frost-point of water at T_p(x) and assume the pressure in the channel is constant.
    #This assumption of pressure is fine because our air-speed will very likely be slow < 1 m/s to satisfy temperature
    #requirements

    t_end = forc["t"][-1]
    times = np.arange(0.0, t_end + 0.5 * DT, DT)
    nt = len(times)

    print(f"T_p has dimensions: ({N:d}, {nt:d})")
    T_p = h['T_p']
    T_in = h['T_in']
    T_ref = h['T_ref']
    P = h['P']
    vmr = h['vmr']

    capture_rates = []

    for n in range(nt):
        T_p_n = T_p[:, n] #Wall temperature profile T_p(x) at time t_n = DT * n
        T_in_n = T_in[n]

        H2O_P = vmr[n] * P[n] / (1000000) #H2O partial pressure
        H2O_C_in = M_H2O * H2O_P / (R_GAS * T_in_n) #T_in is the initial gas temperature entering
        m_dot = get_water_capture_rate(H2O_C_in, T_p_n, P[n], T_ref[n]) # [kg / s] for entire channel (both walls)

        capture_rates.append([DT * n / 3600, m_dot])

    capture_rates = np.array(capture_rates)

    total_mass = DT * np.sum(np.array(capture_rates)[:, 1])

    print(f"Total H2O mass captured throughout the night: {total_mass:.4f} mg")

    fig, axes = plt.subplots()

    axes.plot(capture_rates[:, 0], capture_rates[:, 1])

    axes.set_title(
        "Capture rate of Martian water vapour at Jezero crater in one channel over time."
    )
    axes.set_xlabel("Time since midnight (hr)")
    axes.set_ylabel("Capture rate (mg/s)")

    plt.tight_layout()
    plt.savefig(
        plot_dir / "water_capture_rate.png",
        dpi=150,
        bbox_inches="tight"
    )
    plt.close()


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit("usage: python night_march.py PS.CSV RHS.CSV TIRS.CSV")
    main(*sys.argv[1:])