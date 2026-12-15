"""
Gas temperature T(x,y) between two parallel plates with wall temperature T_p(x).

Model (assumptions, all must hold for the result to be valid):
  - steady, laminar, hydrodynamically fully developed plane Poiseuille flow
        u(y) = u_max (1 - 4 y^2 / H^2),  u_max = 1.5 * u_mean      [Bird, Stewart & Lightfoot]
  - constant rho, c_p, k, mu (small temperature range)  ->  alpha = k/(rho c_p) constant
  - negligible viscous dissipation and pressure work
  - negligible axial conduction (Pe = u_mean*H/alpha >> 1)         [Shah & London 1978]
  - W >> H, so no z-dependence; both plates at the same T_p(x)     -> symmetry at y = 0
  - uniform inlet temperature T_in
Equation solved:   u(y) dT/dx = alpha d^2T/dy^2,  T(x,+-H/2) = T_p(x),  dT/dy(x,0) = 0
and T(0, y) = T_in

Numerics: second-order central differences in y (half-domain, symmetry via mirrored
ghost node), Crank-Nicolson in x [Patankar 1980]. The first x-step is done as four
backward-Euler substeps (Rannacher start-up) to damp the oscillation that CN produces
from the inlet-to-wall temperature jump.
"""
import numpy as np
from scipy.linalg import solve_banded

_trapz = getattr(np, "trapezoid", None) or np.trapz   # numpy>=2 / <2


def solve_channel(Tp, T_in, H, L, u_mean, alpha, Ny=200, Nx=2000, x_grid=None):
    """
    Tp : callable x -> wall temperature [K] (vectorisable not required)
    Returns x (Nx+1,), y (Ny+1, from 0 to H/2), T (Nx+1, Ny+1).
    Mirror the result for y<0.
    """
    x = np.linspace(0.0, L, Nx + 1) if x_grid is None else np.asarray(x_grid, float)
    y = np.linspace(0.0, H / 2, Ny + 1)
    dy = y[1] - y[0]
    u = 1.5 * u_mean * (1 - 4 * y**2 / H**2)

    # D = second-derivative operator (times alpha) on nodes 0..Ny-1; node Ny is Dirichlet
    n = Ny  # unknown nodes 0..Ny-1
    lo = np.full(n, alpha / dy**2)   # coefficient of T_{j-1}
    di = np.full(n, -2 * alpha / dy**2)
    up = np.full(n, alpha / dy**2)   # coefficient of T_{j+1}
    up[0] = 2 * alpha / dy**2        # symmetry: T_{-1} = T_1  ->  2 T_1 on row 0

    def apply_D(T, Twall):
        Tf = np.append(T, Twall)
        out = di * T
        out[1:] += lo[1:] * Tf[:n - 1]
        out += up * Tf[1:n + 1]
        return out

    def step(T, xa, xb, theta):
        """theta=0.5 -> CN, theta=1 -> backward Euler."""
        dx = xb - xa
        Twa, Twb = Tp(xa), Tp(xb)
        rhs = u[:n] * T / dx + (1 - theta) * apply_D(T, Twa)
        rhs[-1] += theta * up[-1] * Twb   # known wall value at new level
        ab = np.zeros((3, n))
        ab[0, 1:] = -theta * up[:-1]
        ab[1, :] = u[:n] / dx - theta * di
        ab[2, :-1] = -theta * lo[1:]
        return solve_banded((1, 1), ab, rhs)

    T = np.full(n, float(T_in))
    out = np.empty((len(x), Ny + 1))
    out[0, :] = T_in
    out[0, -1] = Tp(x[0])
    for i in range(len(x) - 1):
        if i == 0:
            #Backward Euler for the inlet.
            #The reason why is to prevent oscillations from BC collision: T(0, y) = T_in and T(x, H/2) = T_p(x)
            xs = np.linspace(x[0], x[1], 5)
            #a, b here are just the start and ends respectively of each of the intervals cut between x[0] and x[1]
            for a, b in zip(xs[:-1], xs[1:]):
                T = step(T, a, b, 1.0) #Evolve temperature in y-axis between x = a and x = b. Again Backward Euler
        else:
            T = step(T, x[i], x[i + 1], 0.5) #Evolve temperature in y-axis between x[i] and x[i+1] using Crank-Nicolson
        #So for each loop in x (or rather i) we are going in slices down in x. Where the slice is widest in y and narrow in x.
        out[i + 1, :n] = T #Set the output temperature vector as the temperature y-slice at this x-value
        out[i + 1, -1] = Tp(x[i + 1]) #Ensure that the last temperature y-value in the slice is the wall temperature at that x.
    return x, y, out


def bulk_temperature(y, T, H, u_mean):
    """Velocity-weighted (mixing-cup) mean over the half channel, per x row."""
    u = 1.5 * u_mean * (1 - 4 * y**2 / H**2)
    return _trapz(u * T, y, axis=-1) / _trapz(u, y)


def wall_flux(y, T, k):
    """Heat flux INTO the gas at the wall, q'' = k dT/dy... sign: -k dT/dy at y=H/2 points
    toward -y (into the gas) when T_wall > T_gas; returned as heat flux from wall to gas.
    Second-order one-sided difference."""
    dy = y[1] - y[0]
    dTdy = (3 * T[..., -1] - 4 * T[..., -2] + T[..., -3]) / (2 * dy)
    return k * dTdy


# =====================================================================================
#  JEZERO NIGHT-TIME TEST (Perseverance MEDA, sol 90)
# =====================================================================================
# Gas model: pure CO2 at Mars pressure, treated as an ideal gas with DILUTE-GAS transport
# properties. Justification and sources:
#   - Composition: CO2 volume mixing ratio 0.960 +- 0.007 (Mahaffy et al. 2013, Science 341, 263).
#     Ar (0.0193) and N2 (0.0189) are neglected; the resulting error is NOT quantified here.
#   - Ideal gas: rho = P/(R T), R = 188.9241 J/(kg K) (Span & Wagner 1996, JPCRD 25, 1509).
#     At ~760 Pa, rho ~ 0.02 kg/m^3 vs rho_c = 467.6 kg/m^3, so real-gas and density-dependent
#     transport corrections are negligible (Huber et al. 2016, Table 8: lambda(0.1 MPa) differs
#     from lambda(0) by only ~0.5 % at 240 K; the correction scales ~ with density).
#   - cp0(T): Span & Wagner (1996) ideal-gas Helmholtz function,
#         cp0/R = 1 + a3 + sum_i a_i (th_i tau)^2 e^{-th_i tau} / (1 - e^{-th_i tau})^2,
#         tau = Tc/T, a3 = 2.5, Tc = 304.1282 K.
#   - lambda0(T): Huber, Sykioti, Assael & Perkins (2016), JPCRD 45, 013102, Eq. (3), Table 3.
#         lambda0 [mW/(m K)] = sqrt(Tr) / sum_k L_k / Tr^k,  Tr = T/Tc.
#         Stated uncertainty 2 % at 150 K (their Sec. 4.1); correlation extends to 150 K
#         using the theoretical values of Hellmann.
#   - mu0(T): Fenghour, Wakeham & Vesovic (1998), JPCRD 27, 31 (dilute-gas part):
#         mu0 [uPa s] = 1.00697 sqrt(T) / exp( sum_{i=0}^4 a_i (ln T*)^i ), T* = T/251.196 K.
#         That correlation is stated for T >= 200 K; part of the Jezero night is just below that,
#         so mu (hence Re and the mean free path) is a slight extrapolation there.
# =====================================================================================
R_CO2 = 188.9241            # J/(kg K), Span & Wagner 1996
TC_CO2 = 304.1282           # K, Span & Wagner 1996
_SW_A = np.array([1.99427042, 0.62105248, 0.41195293, 1.04028922, 0.08327678])
_SW_TH = np.array([3.15163, 6.11190, 6.77708, 11.32384, 27.08792])
_HUBER_L = np.array([1.51874307e-2, 2.80674040e-2, 2.28564190e-2, -7.41624210e-3])
_FWV_A = np.array([0.235156, -0.491266, 5.211155e-2, 5.347906e-2, -1.537102e-2])
G_MARS = 3.71               # m/s^2, Mars surface gravity (NASA Mars Fact Sheet); used only for Ri


def co2_cp0(T):
    """Ideal-gas isobaric heat capacity [J/(kg K)] (Span & Wagner 1996)."""
    T = np.asarray(T, float)
    x = _SW_TH * (TC_CO2 / T[..., None])
    term = _SW_A * x**2 * np.exp(-x) / (1 - np.exp(-x))**2
    return R_CO2 * (3.5 + term.sum(-1))


def co2_lambda0(T):
    """Dilute-gas thermal conductivity [W/(m K)] (Huber et al. 2016, Eq. 3)."""
    Tr = np.asarray(T, float) / TC_CO2
    denom = sum(L / Tr**k for k, L in enumerate(_HUBER_L))
    return 1e-3 * np.sqrt(Tr) / denom


def co2_mu0(T):
    """Dilute-gas viscosity [Pa s] (Fenghour et al. 1998)."""
    T = np.asarray(T, float)
    lnTs = np.log(T / 251.196)
    G = np.exp(sum(a * lnTs**i for i, a in enumerate(_FWV_A)))
    return 1e-6 * 1.00697 * np.sqrt(T) / G


def co2_state(T, P):
    """rho, cp, k, mu, alpha, Pr, mean free path at (T [K], P [Pa])."""
    rho = P / (R_CO2 * T)
    cp, k, mu = float(co2_cp0(T)), float(co2_lambda0(T)), float(co2_mu0(T))
    # mean free path from hard-sphere kinetic theory (Chapman-Cowling first approximation):
    #   lambda_mfp = 16 mu / (5 rho sqrt(2 pi R T))      [e.g. Bird 1994, Molecular Gas Dynamics]
    mfp = 16 * mu / (5 * rho * np.sqrt(2 * np.pi * R_CO2 * T))
    return dict(rho=rho, cp=cp, k=k, mu=mu, alpha=k / (rho * cp), Pr=mu * cp / k, mfp=mfp)


def verify_properties():
    """Reproduce published reference values (prints PASS/FAIL)."""
    print("--- property checks against published values ---")
    ok = True
    # Huber 2016 Table 7: T=250 K, rho=0 -> 12.99 mW/(m K); Table 8: 240 K -> 12.28, 300 K -> 16.72 (P = 0)
    for T, ref in [(250.0, 12.99), (240.0, 12.28), (300.0, 16.72)]:
        v = float(co2_lambda0(T)) * 1e3
        good = abs(v - ref) < 0.01 * ref
        ok &= good
        print(f"lambda0({T:.0f} K) = {v:.3f} mW/mK  (Huber 2016: {ref})  {'PASS' if good else 'FAIL'}")
    # Eucken consistency (not a source value): lambda ~ mu (cp + 1.25 R) within a few %
    T = 300.0
    eu = float(co2_mu0(T)) * (float(co2_cp0(T)) + 1.25 * R_CO2)
    print(f"Eucken check @300 K: mu(cp+1.25R) = {eu*1e3:.2f} mW/mK vs lambda0 = {float(co2_lambda0(T))*1e3:.2f}"
          "  (agreement to a few % expected; Bird, Stewart & Lightfoot)")
    print(f"mu0(300 K) = {float(co2_mu0(T))*1e6:.3f} uPa s, cp0(300 K) = {float(co2_cp0(T)):.1f} J/kgK")
    return ok


def load_meda_night(ps_csv, rhs_csv, night=(21.0, 4.0)):
    """
    Read MEDA PS (pressure, Pa) and RHS (HUMIDITY_LOCAL_TEMP, K) CSVs and return night statistics.
    'night' = local true solar time window [start_h, end_h) crossing midnight. This is an OPERATIONAL
    choice made from the hourly structure of this sol's data (temperature has stopped its post-sunset
    drop and is far from sunrise heating); change it if you want.
    NOTE: HUMIDITY_LOCAL_TEMP is the temperature of the humidity sensor's own thermistor, not MEDA's
    air-temperature product (ATS); it is used here only as a proxy for the near-surface gas temperature.
    """
    import csv

    def read_cols(path, cols):
        """Return {col: array} plus local hour-of-sol from LTST ('DDDD HH:MM:SS'). Blank cells -> NaN."""
        out = {c: [] for c in cols}
        hrs = []
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                t = row["LTST"].strip()
                hrs.append(int(t[5:7]) + int(t[8:10]) / 60 + int(t[11:13]) / 3600)
                for c in cols:
                    v = row[c].strip()
                    out[c].append(float(v) if v else np.nan)
        return np.array(hrs), {c: np.array(v) for c, v in out.items()}

    hp, ps = read_cols(ps_csv, ["PRESSURE"])
    hr, rh = read_cols(rhs_csv, ["HUMIDITY_LOCAL_TEMP", "HUMIDITY_LOCAL_TEMP_UNCERTAINTY"])
    h0, h1 = night
    def inwin(h):
        return (h >= h0) | (h < h1) if h0 > h1 else (h >= h0) & (h < h1)
    P = ps["PRESSURE"][inwin(hp)]
    P = P[~np.isnan(P)]
    mr = inwin(hr)
    T = rh["HUMIDITY_LOCAL_TEMP"][mr]
    T = T[~np.isnan(T)]
    T_unc = np.nanmedian(rh["HUMIDITY_LOCAL_TEMP_UNCERTAINTY"][mr])
    return dict(P_med=np.median(P), P_lo=np.percentile(P, 1), P_hi=np.percentile(P, 99),
                T_med=np.median(T), T_p1=np.percentile(T, 1), T_p99=np.percentile(T, 99),
                T_min=T.min(), T_max=T.max(), nP=len(P), nT=len(T),
                T_unc=float(T_unc))


def make_Tp(kind, T_in, T_cold, L):
    """MOCK plate-temperature profiles (a design choice, not a measurement or prediction)."""
    if kind == "linear":      # linear ramp from T_in at x=0 to T_cold at x=L (no inlet jump)
        return lambda x: T_in + (T_cold - T_in) * x / L
    if kind == "step":        # plates at T_cold from x=0 (inlet jump; classic Graetz problem)
        return lambda x: T_cold
    raise ValueError(kind)


def jezero_night_test(ps_csv, rhs_csv, H, L, u_mean, kind="linear", Ny=100, Nx=2000,
                      plot_path=None, verbose=True):
    """
    Night-time Jezero test. Inputs H [m], L [m], u_mean [m/s] are YOUR device parameters.
      T_in   = median night-time temperature of this sol (MEDA RHS thermistor)
      P      = median night-time pressure of this sol (MEDA PS)
      T_cold = coldest-percentile night temperature of this sol: used as the lowest plate temperature
               of the mock profile (an assumption: it just sets a plausible cooling depth).
    Constant-property closure: all properties are evaluated at T_ref = (T_in + T_cold)/2;
    the test also reruns with T_ref = T_in and T_ref = T_cold to bracket the error of that closure.
    """
    d = load_meda_night(ps_csv, rhs_csv)
    T_in, P, T_cold = d["T_med"], d["P_med"], d["T_p1"]
    T_cold -= 5
    Tp = make_Tp(kind, T_in, T_cold, L)
    if verbose:
        print("--- MEDA sol-90 night window (LTST 21:00-04:00) ---")
        print(f"P: median {P:.2f} Pa  [1-99 %: {d['P_lo']:.2f}-{d['P_hi']:.2f}], N={d['nP']}")
        print(f"T: median {T_in:.2f} K  [1-99 %: {d['T_p1']:.2f}-{d['T_p99']:.2f}], min {d['T_min']:.2f}, "
              f"N={d['nT']}, sensor unc ~{d['T_unc']:.2f} K")
        print(f"mock plate profile '{kind}':  T_p(0)={Tp(0.0):.2f} K -> T_p(L)={Tp(L):.2f} K")

    res = {}
    for label, Tref in [("T_ref=mean", 0.5 * (T_in + T_cold)), ("T_ref=T_in", T_in), ("T_ref=T_cold", T_cold)]:
        s = co2_state(Tref, P)
        x, y, T = solve_channel(Tp, T_in, H, L, u_mean, s["alpha"], Ny, Nx)
        Tb = bulk_temperature(y, T, H, u_mean)
        q_in = wall_flux(y, T, s["k"])                  # heat flux INTO the gas at the wall (negative = cooling)
        Q_wall = -2 * _trapz(q_in, x)                   # W per metre width, both plates, heat removed
        Q_gas = s["rho"] * s["cp"] * u_mean * H * (T_in - Tb[-1])
        res[label] = dict(state=s, x=x, y=y, T=T, Tb=Tb, Tp=np.array([Tp(xi) for xi in x]),
                          Q_wall=Q_wall, Q_gas=Q_gas)
        if verbose and label == "T_ref=mean":
            Pe = u_mean * H / s["alpha"]
            Re = s["rho"] * u_mean * 2 * H / s["mu"]               # based on D_h = 2H
            Kn = s["mfp"] / H
            a_snd = np.sqrt(1.3 * R_CO2 * Tref)                    # gamma=1.3 only for Mach order of magnitude
            xiL = 4 * s["alpha"] * L / (1.5 * u_mean * H**2)
            Ri = G_MARS * (1 / Tref) * (T_in - T_cold) * H / u_mean**2
            print("--- properties at T_ref (pure CO2, dilute gas) ---")
            print(f"T_ref={Tref:.1f} K  rho={s['rho']:.4f} kg/m3  cp={s['cp']:.1f} J/kgK  k={s['k']*1e3:.2f} mW/mK  "
                  f"mu={s['mu']*1e6:.2f} uPas  alpha={s['alpha']:.3e} m2/s  Pr={s['Pr']:.3f}")
            print("--- validity diagnostics for H=%.1f mm, L=%.0f mm, u_mean=%.2f m/s ---" % (H*1e3, L*1e3, u_mean))
            print(f"Pe = u H/alpha = {Pe:.1f}   (model needs Pe >> 1; axial conduction neglected)")
            print(f"Re (D_h=2H)    = {Re:.1f}   (laminar assumption)")
            print(f"Kn = mfp/H     = {Kn:.2e}  (mfp = {s['mfp']*1e6:.2f} um; continuum/no-slip needs Kn << 1e-3, "
                  "slip regime 1e-3..1e-1; Gad-el-Hak 1999)")
            print(f"Mach ~ u/a     = {u_mean/a_snd:.3f}  (a from gamma=1.3, order of magnitude only)")
            print(f"dT/T           = {(T_in-T_cold)/Tref:.3f}  (constant-property assumption: density changes by this fraction)")
            print(f"Ri = g*beta*dT*H/u^2 = {Ri:.2e}  (buoyancy negligible if << 1; orientation not modelled)")
            print(f"xi_L = 4 alpha L/(u_max H^2) = {xiL:.3f}  (thermal development: Graetz variable)")
    if verbose:
        print("--- results ---")
        for label, r in res.items():
            tb, Q = r["Tb"][-1], r["Q_wall"]
            print(f"{label:13s} alpha={r['state']['alpha']:.3e}  T_b(L)={tb:.3f} K  "
                  f"T_p(L)={r['Tp'][-1]:.3f} K  T_centre(L)={r['T'][-1,0]:.3f} K  "
                  f"Q_wall={Q:.4f} W/m  energy-balance residual={(Q-r['Q_gas'])/r['Q_gas']*100:+.3f} %")
    if plot_path:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        r = res["T_ref=mean"]
        yy = np.concatenate([-r["y"][::-1], r["y"][1:]]) * 1e3
        TT = np.concatenate([r["T"][:, ::-1], r["T"][:, 1:]], axis=1)
        fig, ax = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
        m = ax[0].pcolormesh(r["x"] * 1e3, yy, TT.T, shading="auto")
        ax[0].set_xlabel("x [mm]"); ax[0].set_ylabel("y [mm]"); ax[0].set_title("T(x,y) [K]")
        fig.colorbar(m, ax=ax[0])
        ax[1].plot(r["x"] * 1e3, r["Tp"], label="T_p(x) (mock)")
        ax[1].plot(r["x"] * 1e3, r["Tb"], label="T_bulk(x)")
        ax[1].plot(r["x"] * 1e3, r["T"][:, 0], label="T centreline")
        for lab, ls in [("T_ref=T_in", ":"), ("T_ref=T_cold", "--")]:
            ax[1].plot(res[lab]["x"] * 1e3, res[lab]["Tb"], "k" + ls, lw=0.8,
                       label="T_bulk, " + lab.replace("T_ref=", "props @ "))
        ax[1].set_xlabel("x [mm]"); ax[1].set_ylabel("T [K]"); ax[1].legend(fontsize=8)
        fig.savefig(plot_path, dpi=140)
    return res


if __name__ == "__main__":
    import sys
    ok = verify_properties()
    if len(sys.argv) >= 3:
        # USER INPUTS (device geometry and flow): replace with yours. The values below are only
        # example inputs so that the script runs; results are conditional on them.
        H, L, U = 0.006, 0.5, 1.0      # m, m, m/s
        jezero_night_test(sys.argv[1], sys.argv[2], H, L, U, kind="linear",
                          plot_path="jezero_night_test.png")