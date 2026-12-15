"""
night_march.py -- coupled plate-temperature / gas-temperature march driven by MEDA P(t), T(t).

   T_p(x,t)      plate temperature (per plate face), x = 0 at the mouth, x = L at the back
   T_gas(x,y,t)  gas temperature in the half-channel 0 <= y <= H/2 (snapshots saved)

MODEL (every assumption is listed where the equation is used)
-------------------------------------------------------------------------------------------
GAS (channel_T.solve_channel), re-solved at every plate time step with the CURRENT T_p(x):
    u(y) dT/dx = alpha d2T/dy2,   T(x,H/2) = T_p(x),  dT/dy(x,0)=0,  T(0,y) = T_in(t)
  Assumptions: quasi-steady gas (residence time L/u ~ 0.05 s << plate time scale), fully
  developed Poiseuille flow, constant properties evaluated at T_ref = (T_in + mean T_p)/2 and
  the instantaneous MEDA pressure, Pe >> 1 (no axial conduction), pure CO2 dilute gas
  (see channel_T.py for sources).

WALL HEAT FLUX q_w(x)  (this replaces h(x)(T_b - T_p))
    q_w(x) = - k dT/dy |_{y=H/2}      [W/m^2, positive = heat flowing from gas INTO the plate]
  Evaluated per plate cell as the cell-averaged wall gradient, written in its exactly equivalent
  conservative (enthalpy) form obtained by integrating the gas energy equation over y in [0,H/2]:
    q_w = rho c_p u_mean (H/2) * ( T_b(x_{i-1/2}) - T_b(x_{i+1/2}) ) / dx        (T_b = mixing-cup T)
  because the point-wise wall gradient diverges ~ x^(-1/3) at the leading edge (a jump between T_in
  and T_p there) while its cell average is finite. The point-wise gradient form is computed too and
  compared (diagnostic printed by the demo).
  There is NO temperature-jump condition at the wall: for Kn << 1e-3 the gas-wall jump is negligible
  (Smoluchowski jump ~ lambda_mfp * dT/dn). If Kn grows (small H, low P) it must be added.

PLATE (per face; plate has gas on both faces -> half-thickness d = delta/2 per face balance):
    rho c d dT/dt = d d/dx( k dT/dx ) + q_w + eps F(x) ( G(t) - sigma T^4 )
  Assumptions: thin plate (uniform through thickness), k, rho, c from al_thermal (T-dependent),
  adiabatic plate ends (x = 0 and x = L), radiation exchanged only through the channel mouth with the
  2-D slot view factor F(x) = 1/2 (1 - x/sqrt(x^2+H^2)) (the opposite plate at the same T exchanges no
  net heat), diffuse-grey plate (absorptivity = emissivity eps), no IR emission/absorption by the gas.
  LATENT HEAT of frost deposition is NOT in the plate equation (dropped: see latent_upper_bound for the
  justification printed by the demo). The ice fits (p_ice, L_sub_molar, frost_point) are kept for the
  later water-vapour capture calculation.
INCIDENT IR through the mouth, G(t) [W/m^2], from MEDA TIRS (hemispherical irradiances), no remembered values:
    T_sky(t) = ( E_down(t) / sigma )^(1/4),   T_gnd(t) = ( E_up(t) / sigma )^(1/4)   (blackbody-equivalent temperatures)
    G = sigma [ (1 - f_g) T_sky^4 + f_g (1 - r_g) T_gnd^4 ]  = (1 - f_g) E_down + f_g (1 - r_g) E_up
  E_down, E_up = DOWNWARD_LW_IRRADIANCE, UPWARD_LW_IRRADIANCE (Stefan-Boltzmann law, unit emissivity assumed
  for the equivalent temperature). f_g = fraction of the mouth's view that is ground (F_GROUND_VIEW);
  r_g = fraction of ground IR reflected by the sheet under the device (R_GROUND_REFLECTED = 0.95, your
  assumption). The sheet's own thermal emission is NOT modelled.
  ASSUMPTIONS (orientation-dependent, set by you): sky and ground are isotropic radiators in their own
  hemispheres, flat terrain. A channel whose axis is horizontal looks along the horizon, so half of the
  view is sky and half ground: f_g = 0.5 (the default). Mouth pointing up: f_g = 0. Pointing down: f_g = 1.
  The rover/mast contributes to what TIRS sees (see the demo note on the TIRS flag).
NUMERICS
  x: cell-centred finite volume (conservative), time: backward Euler for conduction, radiation
  linearised implicitly, q_w lagged one step from the gas solve (IMEX). The lagged coupling is
  stable for dt below about the plate-gas time constant rho c d / h_eff; check by halving dt
  (done in the demo).
"""
import csv
import math
import sys
import numpy as np
from scipy.linalg import solve_banded
from scipy.optimize import brentq

import al_thermal
import channel_T as ct

SIGMA_SB = 5.670374419e-8        # W/(m2 K4), CODATA 2018
R_GAS = 8.314462618              # J/(mol K), CODATA 2018
M_H2O = 18.015e-3                # kg/mol (same value as in channel_fv.D_h2o_co2)
M_CO2 = 44.0098e-3               # kg/mol (Span & Wagner 1996; consistent with R_CO2 in channel_T)

# ---- USER ASSUMPTIONS (constants) -------------------------------------------------------------
R_GROUND_REFLECTED = 0.95        # fraction of ground IR reflected by the sheet under the device (your assumption)
F_GROUND_VIEW = 0.5              # fraction of the mouth's view that is ground (0 = pure sky, 1 = pure ground);
                                 # 0.5 = channel axis horizontal (view centred on the horizon). ORIENTATION-DEPENDENT.


# ------------------------------------------------------------------------------------------
#  Water-ice thermodynamics (only used for the frost-point guard)
# ------------------------------------------------------------------------------------------
def p_ice(T):
    """Saturation vapour pressure over ice [Pa], Murphy & Koop (2005) QJRMS 131, 1539, Eq. (7)."""
    return math.exp(9.550426 - 5723.265 / T + 3.53068 * math.log(T) - 0.00728332 * T)


def L_sub_molar(T):
    """Molar sublimation enthalpy [J/mol] from Clausius-Clapeyron on the same fit: R T^2 dln p/dT
    (ideal vapour, negligible ice volume). ~51.0 kJ/mol at 200 K, consistent with your 51000."""
    return R_GAS * (5723.265 + 3.53068 * T - 0.00728332 * T * T)


def frost_point(p_h2o):
    """Temperature [K] at which p_ice = p_h2o (Pa)."""
    return brentq(lambda T: p_ice(T) - p_h2o, 100.0, 300.0)


# ------------------------------------------------------------------------------------------
#  View factor
# ------------------------------------------------------------------------------------------
def aperture_view_factor(x, H):
    """View factor from a wall element at depth x to the open mouth of a 2-D slot of gap H.
    Crossed-strings / line-element result:  F = 1/2 (1 - x / sqrt(x^2 + H^2)).   (F(0) = 1/2.)"""
    x = np.asarray(x, float)
    return 0.5 * (1.0 - x / np.sqrt(x * x + H * H))


# ------------------------------------------------------------------------------------------
#  MEDA forcing
# ------------------------------------------------------------------------------------------
def _read(path, cols):
    t, out = [], {c: [] for c in cols}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            s = row["LTST"].strip()               # 'DDDD HH:MM:SS' (DDDD = sol number)
            t.append(int(s[:4]) * 24 + int(s[5:7]) + int(s[8:10]) / 60 + int(s[11:13]) / 3600)
            for c in cols:
                v = row[c].strip()
                out[c].append(float(v) if v else np.nan)
    return np.array(t), {c: np.array(v) for c, v in out.items()}


def load_forcing(pairs, t0_h=None, t1_h=None, bin_s=60.0):
    """
    pairs : list of (PS_csv, RHS_csv) or (PS_csv, RHS_csv, TIRS_csv). Several sols can be concatenated
            (evening of sol N + morning of N+1). With TIRS the result also holds E_down, E_up [W/m^2].
    t0_h, t1_h : window in ABSOLUTE local-solar hours (= sol*24 + LTST hour). Default: all data.
    Returns bin-median series at bin_s resolution (seconds since t0_h):
        t [s], P [Pa], T [K] (RHS thermistor, proxy for air T), vmr [ppmv], t0_h (+ E_down, E_up).
    """
    tp, P, tr, T, V = [], [], [], [], []
    tt, Ed, Eu = [], [], []
    for pr in pairs:
        ps, rh = pr[0], pr[1]
        if len(pr) > 2:
            a, d = _read(pr[2], ["DOWNWARD_LW_IRRADIANCE", "UPWARD_LW_IRRADIANCE"])
            tt.append(a); Ed.append(d["DOWNWARD_LW_IRRADIANCE"]); Eu.append(d["UPWARD_LW_IRRADIANCE"])
        a, d = _read(ps, ["PRESSURE"]); tp.append(a); P.append(d["PRESSURE"])
        a, d = _read(rh, ["HUMIDITY_LOCAL_TEMP", "VOLUME_MIXING_RATIO"])
        tr.append(a); T.append(d["HUMIDITY_LOCAL_TEMP"]); V.append(d["VOLUME_MIXING_RATIO"])
    tp, P, tr, T, V = map(np.concatenate, (tp, P, tr, T, V))
    if tt:
        tt, Ed, Eu = map(np.concatenate, (tt, Ed, Eu))
    t0_h = min(tp.min(), tr.min()) if t0_h is None else t0_h
    t1_h = max(tp.max(), tr.max()) if t1_h is None else t1_h
    edges = np.arange(0.0, (t1_h - t0_h) * 3600 + bin_s, bin_s)
    centres = 0.5 * (edges[:-1] + edges[1:])

    def binned(t_h, v):
        ts = (t_h - t0_h) * 3600
        ok = ~np.isnan(v) & (ts >= edges[0]) & (ts < edges[-1])
        idx = np.digitize(ts[ok], edges) - 1
        vv = v[ok]
        out = np.full(len(centres), np.nan)
        for b in np.unique(idx):
            out[b] = np.median(vv[idx == b])
        good = ~np.isnan(out)
        return np.interp(centres, centres[good], out[good])      # fill empty bins

    out = dict(t=centres, P=binned(tp, P), T=binned(tr, T), vmr=binned(tr, V), t0_h=t0_h)
    if len(tt):
        out["E_down"], out["E_up"] = binned(tt, Ed), binned(tt, Eu)
        out["T_sky"] = (out["E_down"] / SIGMA_SB) ** 0.25
        out["T_ground"] = (out["E_up"] / SIGMA_SB) ** 0.25
    return out


def incident_IR(forc, f_ground=F_GROUND_VIEW, r_ground=R_GROUND_REFLECTED):
    """Return G(t, T_air) [W/m^2] = sigma [ (1-f_g) T_sky(t)^4 + f_g (1-r_g) T_ground(t)^4 ], with T_sky, T_ground
    the TIRS-derived blackbody-equivalent temperatures in `forc` (updated every time step by interpolation)."""
    def G(t, T_air=None):
        Ts = np.interp(t, forc["t"], forc["T_sky"]); Tg = np.interp(t, forc["t"], forc["T_ground"])
        return SIGMA_SB * ((1 - f_ground) * Ts ** 4 + f_ground * (1 - r_ground) * Tg ** 4)
    return G


def latent_upper_bound(s, vmr_ppmv, u_mean, H):
    """Largest conceivable latent power per face per unit width [W/m]: ALL water vapour entering the half-channel
    is deposited. mdot = rho * w_H2O * u * H/2, w = mass fraction = vmr * M_H2O / M_CO2, times Ls [J/kg]."""
    w = vmr_ppmv * 1e-6 * M_H2O / M_CO2
    return s["rho"] * w * u_mean * (H / 2) * L_sub_molar(s["T_ref"] if "T_ref" in s else 200.0) / M_H2O


# ------------------------------------------------------------------------------------------
#  Gas side
# ------------------------------------------------------------------------------------------
def gas_solve(Tp_nodes, x_nodes, T_in, P, H, L, u_mean, Ny, Nxg):
    """Solve the steady gas problem for the current plate profile. Returns state, grids, T, T_bulk."""
    T_ref = 0.5 * (T_in + float(np.mean(Tp_nodes)))
    s = ct.co2_state(T_ref, P)
    Tp = lambda x: float(np.interp(x, x_nodes, Tp_nodes))
    x, y, T = ct.solve_channel(Tp, T_in, H, L, u_mean, s["alpha"], Ny, Nxg)
    Tb = ct.bulk_temperature(y, T, H, u_mean)
    return s, x, y, T, Tb


def wall_heat_flux_cells(s, x_g, Tb_g, H, L, u_mean, N):
    """q_w per plate cell [W/m^2, positive into the plate] = cell-average of -k dT/dy at the wall,
    via the conservative enthalpy form (see module docstring)."""
    xf = np.linspace(0.0, L, N + 1)
    Tbf = np.interp(xf, x_g, Tb_g)
    dx = L / N
    return s["rho"] * s["cp"] * u_mean * (H / 2) * (Tbf[:-1] - Tbf[1:]) / dx


def wall_flux_gradient_check(s, x_g, y_g, T_g, Tb_g, H, u_mean):
    """Compare the point-wise wall-gradient flux with the enthalpy form, EXCLUDING the first gas interval
    (where the leading-edge singularity makes the point-wise gradient meaningless). Returns rel. diff."""
    q_grad = -ct.wall_flux(y_g, T_g, s["k"])                      # into the plate
    Q_grad = ct._trapz(q_grad[1:], x_g[1:])
    Q_enth = s["rho"] * s["cp"] * u_mean * (H / 2) * (Tb_g[1] - Tb_g[-1])
    return (Q_grad - Q_enth) / Q_enth


# ------------------------------------------------------------------------------------------
#  Plate side
# ------------------------------------------------------------------------------------------
def plate_props(T):
    k = np.array([al_thermal.get_thermal_conductivity(t) for t in T])
    rho = np.array([al_thermal.get_density(t) for t in T])
    cp = np.array([al_thermal.get_specific_heat(t) for t in T])
    return k, rho, cp


def plate_step(T, dt, q_in, F, G, L, delta, eps):
    """One backward-Euler step of the plate equation (per face, half thickness d = delta/2):
         rho c d dT/dt = d (k T_x)_x + q_in + eps F (G - sigma T^4),   sigma T^4 linearised at T^n."""
    N = len(T); d = 0.5 * delta; dx = L / N
    k, rho, cp = plate_props(T)
    C = rho * cp * d                                         # J/(m2 K)
    cond = d * 0.5 * (k[1:] + k[:-1]) / dx ** 2              # W/(m2 K) face conductances
    rad = eps * SIGMA_SB * F
    main = C / dt + 4 * rad * T ** 3
    main[:-1] += cond; main[1:] += cond                      # adiabatic ends: no boundary terms
    ab = np.zeros((3, N)); ab[1] = main; ab[0, 1:] = -cond; ab[2, :-1] = -cond
    rhs = C / dt * T + q_in + rad * 3 * T ** 4 + eps * F * G
    return solve_banded((1, 1), ab, rhs)


# ------------------------------------------------------------------------------------------
#  Time march
# ------------------------------------------------------------------------------------------
def march_night(forc, L, H, delta, eps, u_mean, G_fun, dt=20.0, t_end=None,
                N=40, Ny=40, Nxg=400, save_every_s=600.0, verbose=True):
    """
    forc      : output of load_forcing
    G_fun     : callable (t_seconds, T_air) -> incident IR irradiance through the mouth G [W/m^2]
                (use incident_IR(forc, f_ground, r_ground); or a mock such as sigma*(T_air-dT)^4)
    Returns dict with arrays T_p[N, Nt], q_w[N, Nt], t, T_in, P, Tb_out, and gas snapshots
    (list of dicts with t, x, y, T) every save_every_s.
    Initial condition: T_p(x,0) = T_in(0) (plate in equilibrium with the air; forgotten within a few
    plate time constants for a thin plate).
    """
    t_end = forc["t"][-1] if t_end is None else t_end
    times = np.arange(0.0, t_end + 0.5 * dt, dt)
    Tin_f = lambda t: float(np.interp(t, forc["t"], forc["T"]))
    P_f = lambda t: float(np.interp(t, forc["t"], forc["P"]))
    V_f = lambda t: float(np.interp(t, forc["t"], forc["vmr"]))

    xc = (np.arange(N) + 0.5) * L / N
    F = aperture_view_factor(xc, H)
    Tp = np.full(N, Tin_f(0.0))
    Nt = len(times)
    hist = dict(t=times, T_p=np.zeros((N, Nt)), q_w=np.zeros((N, Nt)), T_in=np.zeros(Nt),
                P=np.zeros(Nt), Tb_out=np.zeros(Nt), Pe=np.zeros(Nt), T_frost=np.zeros(Nt), G=np.zeros(Nt),
                snapshots=[], x_plate=xc)
    # Save snapshots evenly throughout the simulation.
    snapshot_times = np.linspace(0.0, t_end, 12)
    snapshot_index = 0
    warned = False
    for n, t in enumerate(times):
        Tin, P = Tin_f(t), P_f(t)
        s, xg, yg, Tg, Tb = gas_solve(Tp, xc, Tin, P, H, L, u_mean, Ny, Nxg)
        q = wall_heat_flux_cells(s, xg, Tb, H, L, u_mean, N)
        Tfr = frost_point(V_f(t) * 1e-6 * P)
        hist["T_p"][:, n], hist["q_w"][:, n] = Tp, q
        hist["T_in"][n], hist["P"][n], hist["Tb_out"][n] = Tin, P, Tb[-1]
        hist["Pe"][n], hist["T_frost"][n] = u_mean * H / s["alpha"], Tfr
        hist.setdefault("Q_sens", np.zeros(Nt))[n] = q.sum() * L / N        # sensible heat into one face [W/m]
        hist.setdefault("T_ref", np.zeros(Nt))[n] = 0.5 * (Tin + Tp.mean())
        if snapshot_index < len(snapshot_times):
            if t >= snapshot_times[snapshot_index] - 0.5 * dt:
                hist["snapshots"].append(
                    dict(
                        t=t,
                        x=xg.copy(),
                        y=yg.copy(),
                        T=Tg.copy()
                    )
                )
                snapshot_index += 1
        if Tp.min() < Tfr and not warned:
            print(f"NOTE t={t/3600:.2f} h: T_p ({Tp.min():.1f} K) below frost point ({Tfr:.1f} K): "
                  "frost deposition possible (vapour capture: channel_fv). Latent heat is not in the plate equation.")
            warned = True
        if n == Nt - 1:
            break
        hist["G"][n] = G_fun(t, Tin)
        Tp = plate_step(Tp, dt, q, F, G_fun(times[n + 1], Tin_f(times[n + 1])), L, delta, eps)
    if verbose:
        print(f"marched {Nt-1} steps of {dt:g} s; Pe_H range {hist['Pe'].min():.1f}-{hist['Pe'].max():.1f}")
    return hist


# ------------------------------------------------------------------------------------------
#  Demo / verification
# ------------------------------------------------------------------------------------------
def _demo(ps_csv, rhs_csv, tirs_csv):
    # --- inputs taken from YOUR stub defaults (plate geometry) and YOUR stated assumption r_g = R_GROUND_REFLECTED ---
    L, H, delta, eps = 0.075, 0.0125, 7.5e-5, 0.85
    r_g = R_GROUND_REFLECTED
    # --- window: sol-90 pre-dawn segment contained in these files ---------------------------
    # starts at the first sample (LTST 0089 23:53) and stops at LTST 05:30 on sol 90, before the
    # temperature rise visible from ~06:00 in this file (operational choice).
    forc = load_forcing([(ps_csv, rhs_csv, tirs_csv)], t1_h=90 * 24 + 5.5)
    sig = SIGMA_SB
    print(f"window: {len(forc['t'])} one-minute bins, {forc['t'][-1]/3600:.2f} h; "
          f"T {forc['T'].min():.1f}-{forc['T'].max():.1f} K, P {forc['P'].min():.1f}-{forc['P'].max():.1f} Pa, "
          f"VMR {forc['vmr'].mean():.1f} ppmv")
    Ts, Tg, Tin = forc["T_sky"], forc["T_ground"], forc["T"]
    Ts_avg = (np.mean(forc["E_down"]) / sig) ** 0.25          # radiatively correct window average: (mean E / sigma)^(1/4)
    print(f"TIRS-derived sky temperature T_sky=(E_down/sigma)^(1/4): window-average {Ts_avg:.1f} K "
          f"(mean of T: {Ts.mean():.1f}), range {Ts.min():.1f}-{Ts.max():.1f} K; E_down {forc['E_down'].min():.1f}-{forc['E_down'].max():.1f} W/m2")
    print(f"TIRS-derived ground temperature: {(np.mean(forc['E_up'])/sig)**0.25:.1f} K average, range {Tg.min():.1f}-{Tg.max():.1f} K "
          f"(MEDA air T {Tin.min():.1f}-{Tin.max():.1f} K); ground IR reflected by sheet: {r_g:.2f}")
    # TIRS flag semantics are taken from the column name only:
    rsm = _read(tirs_csv, ["RSM_HEAD_OUTSIDE_TIRS_UPWARD_LOOKING_FOV"])[1]["RSM_HEAD_OUTSIDE_TIRS_UPWARD_LOOKING_FOV"]
    print(f"TIRS note: RSM_HEAD_OUTSIDE_TIRS_UPWARD_LOOKING_FOV is {int(np.nanmin(rsm))}..{int(np.nanmax(rsm))} for every sample "
          "-> by its name the RSM head is inside the upward-looking FOV, so E_down includes some rover radiation.")

    # --- checks of the ice formulas against the data itself (fits kept for the vapour-capture step) ---
    a, d = _read(rhs_csv, ["LOCAL_RELATIVE_HUMIDITY", "HUMIDITY_LOCAL_TEMP", "VOLUME_MIXING_RATIO"])
    ps_t, ps_d = _read(ps_csv, ["PRESSURE"])
    Pi = np.interp(a, ps_t, ps_d["PRESSURE"])
    pv_rh = np.array([r / 100 * p_ice(t) for r, t in zip(d["LOCAL_RELATIVE_HUMIDITY"], d["HUMIDITY_LOCAL_TEMP"])])
    pv_vmr = d["VOLUME_MIXING_RATIO"] * 1e-6 * Pi
    ok = ~np.isnan(pv_rh + pv_vmr)
    print(f"check: median[(RH/100)*p_ice(T)] / median[VMR*P] = {np.median(pv_rh[ok])/np.median(pv_vmr[ok]):.4f}")
    p_h2o = forc["vmr"].mean() * 1e-6 * forc["P"].mean()
    print(f"frost point for this window: p_H2O = {p_h2o:.4f} Pa -> T_frost = {frost_point(p_h2o):.1f} K")

    # --- flow: ubar from Pe_H = ubar*H/alpha = 30 at t = 0 (the Pe_s used in your channel_fv tests)
    s0 = ct.co2_state(forc["T"][0], forc["P"][0])
    u_mean = 30.0 * s0["alpha"] / H
    print(f"u_mean = {u_mean:.3f} m/s (Pe_H = 30 at t=0; held fixed afterwards)")
    u_mean = 0.1

    # --- time-step convergence on the first hour (f_g = 0.5) ---------------------------------
    res = {dt: march_night(forc, L, H, delta, eps, u_mean, incident_IR(forc, 0.5, r_g), dt=dt, t_end=3600.0, verbose=False)
           for dt in (20.0, 10.0)}
    print(f"dt convergence (1 h, f_g=0.5): max|T_p(dt=20)-T_p(dt=10)| = "
          f"{np.abs(res[20.0]['T_p'][:, -1]-res[10.0]['T_p'][:, -1]).max():.4f} K at t=1 h")

    # --- full pre-dawn run: sensitivity to the ground fraction of the mouth's view ----------------
    out = {}
    for fg in (0.0, 0.5, 1.0):
        out[fg] = h = march_night(forc, L, H, delta, eps, u_mean, incident_IR(forc, fg, r_g), dt=20.0, verbose=False)
        mid = len(h["x_plate"]) // 2
        print(f"f_g={fg:.1f}: median G = {np.median(h['G']):6.1f} W/m2 | end of window T_in={h['T_in'][-1]:.2f} K | "
              f"T_p mouth/mid/back = {h['T_p'][0,-1]:.2f}/{h['T_p'][mid,-1]:.2f}/{h['T_p'][-1,-1]:.2f} K | "
              f"T_bulk,out = {h['Tb_out'][-1]:.2f} K | min(T_p - T_frost) = {(h['T_p']-h['T_frost'][None,:]).min():.1f} K")

    # --- justification for dropping latent heat (f_g=0.5 run) ----------------------------------
    h = out[0.5]
    ub = np.array([latent_upper_bound(dict(rho=ct.co2_state(h["T_ref"][i], h["P"][i])["rho"], T_ref=h["T_ref"][i]),
                                      np.interp(h["t"][i], forc["t"], forc["vmr"]), u_mean, H) for i in range(len(h["t"]))])
    keep = h["t"] > 600.0          # skip the first 10 min: plate starts AT air temperature, so Q_sens = 0 there
    ratio = ub[keep] / np.abs(h["Q_sens"][keep])
    print(f"latent upper bound (ALL vapour deposited) = {ub[keep].mean()*1e3:.2f} mW/m per face vs sensible heat from the gas "
          f"{np.median(np.abs(h['Q_sens'][keep]))*1e3:.1f} mW/m (median, t>10 min): ratio median {np.median(ratio)*100:.1f} %, "
          f"95th pct {np.percentile(ratio,95)*100:.1f} %, max {ratio.max()*100:.1f} %. "
          "Actual deposition is zero while T_p > T_frost.")
    return forc, out

def plot_gas_snapshots(h, path="gas_snapshots.png", ncols=4):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    snapshots = h["snapshots"]
    ns = len(snapshots)

    nrows = int(np.ceil(ns / ncols))

    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(4.2*ncols, 3.5*nrows),
        constrained_layout=True,
        squeeze=False
    )

    # Use one common temperature scale for every snapshot.
    vmin = min(s["T"].min() for s in snapshots)
    vmax = max(s["T"].max() for s in snapshots)

    for i, sn in enumerate(snapshots):
        ax = axes.flat[i]

        # Mirror the half-channel solution about its centreline.
        yy = np.concatenate([
            -sn["y"][::-1],
            sn["y"][1:]
        ])

        TT = np.concatenate([
            sn["T"][:, ::-1],
            sn["T"][:, 1:]
        ], axis=1)

        im = ax.pcolormesh(
            sn["x"] * 1e3,
            yy * 1e3,
            TT.T,
            shading="auto",
            cmap="inferno",
            vmin=vmin,
            vmax=vmax
        )

        ax.set_title(
            f"t = {sn['t']/3600:.2f} h"
        )

        ax.set_xlabel("Channel depth x [mm]")
        ax.set_ylabel("Channel height y [mm]")

        ax.axhline(0, color="white", lw=0.5, alpha=0.5)

    # Remove unused subplot axes.
    for i in range(ns, nrows*ncols):
        axes.flat[i].axis("off")

    cbar = fig.colorbar(
        im,
        ax=axes.ravel().tolist(),
        shrink=0.85
    )
    cbar.set_label("Gas temperature [K]")

    fig.suptitle(
        "Evolution of gas temperature throughout the Martian night",
        fontsize=15
    )

    fig.savefig(path, dpi=180)
    plt.close(fig)

    print(f"Saved {ns} gas-temperature snapshots to {path}")


def _plot(forc, out, path):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    h = out[0.5]; t_h = h["t"] / 3600 + forc["t0_h"] - 90 * 24
    fig, ax = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True); ax = ax.ravel()
    m = ax[0].pcolormesh(t_h, h["x_plate"] * 1e3, h["T_p"], shading="auto")
    ax[0].set_xlabel("LTST on sol 90 [h]"); ax[0].set_ylabel("x [mm]"); ax[0].set_title(f"T_p(x,t) [K]  (f_g=0.5, r_g={R_GROUND_REFLECTED})")
    fig.colorbar(m, ax=ax[0])
    ax[1].plot(t_h, h["T_in"], "k", label="T_in (MEDA)")
    for i, lab in [(0, "T_p mouth"), (len(h["x_plate"]) // 2, "T_p mid"), (-1, "T_p back")]:
        ax[1].plot(t_h, h["T_p"][i], label=lab)
    ax[1].plot(t_h, h["Tb_out"], "--", label="T_bulk outlet"); ax[1].plot(t_h, h["T_frost"], ":", label="frost point")
    ax[1].set_xlabel("LTST on sol 90 [h]"); ax[1].set_ylabel("T [K]"); ax[1].legend(fontsize=8)
    tf = forc["t"] / 3600 + forc["t0_h"] - 90 * 24
    ax[2].plot(tf, forc["T"], "k", label="T_air (MEDA)")
    ax[2].plot(tf, forc["T_ground"], label="T_ground = (E_up/sigma)^(1/4)")
    ax[2].plot(tf, forc["T_sky"], label="T_sky = (E_down/sigma)^(1/4)")
    ax[2].set_xlabel("LTST on sol 90 [h]"); ax[2].set_ylabel("T [K]"); ax[2].legend(fontsize=8)
    sn = h["snapshots"][-1]
    yy = np.concatenate([-sn["y"][::-1], sn["y"][1:]]) * 1e3
    TT = np.concatenate([sn["T"][:, ::-1], sn["T"][:, 1:]], axis=1)
    m2 = ax[3].pcolormesh(sn["x"] * 1e3, yy, TT.T, shading="auto"); fig.colorbar(m2, ax=ax[3])
    ax[3].set_xlabel("x [mm]"); ax[3].set_ylabel("y [mm]"); ax[3].set_title(f"T_gas(x,y) at t={sn['t']/3600:.2f} h after start")
    fig.savefig(path, dpi=130)


if __name__ == "__main__":
    if len(sys.argv) < 4:
        print("usage: python night_march.py PS.CSV RHS.CSV TIRS.CSV")
        sys.exit(1)

    forc, out = _demo(
        sys.argv[1],
        sys.argv[2],
        sys.argv[3]
    )

    _plot(forc, out, "night_march.png")

    # Full-night gas-temperature evolution.
    plot_gas_snapshots(
        out[0.5],
        path="gas_snapshots.png",
        ncols=4
    )