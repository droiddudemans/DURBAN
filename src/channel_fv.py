"""
Dimensionless half-channel solver (finite volume, exactly conservative).

PHYSICS
  Same PDE as your script, u(y) dC/dx = D (C_xx + C_yy), fully developed Poiseuille u(y).
  Scales:  lengths / b  (b = half the plate gap),  velocity / ubar,  theta = (C - C_wall)/(C_in - C_wall).
  Dimensionless equation:     Pe_b * U(eta) * dtheta/dX = d2theta/dX2 + d2theta/deta2
        eta = y/b in [0,1],  X = x/b,  U = 1.5*(1 - eta^2),  Pe_b = ubar*b/D
  The SAME code serves heat (D -> thermal diffusivity alpha) and vapour (D -> H2O-CO2 diffusivity).
  Only three numbers matter:  Pe_b,  L/b (plate depth over half-gap),  upstream length / b.

GEOMETRY / BOUNDARIES
  X in [-up, 0]  : upstream of the plates (the open plenum side). Top boundary eta=1 is the
                   SYMMETRY PLANE through the plate centreline (no flux), NOT a wall.
  X in [0, L/b]  : plated section. Top boundary eta=1 is the plate: theta = theta_wall (0 = frost-saturated wall).
  eta = 0        : channel centreline, symmetry (no flux).
  far inlet      : theta = 1.      outlet: advective outflow, zero diffusive flux.

OUTPUT
  eta_m = captured vapour / advective vapour supply   (the eta_m used in f = eta_m*(1 - w_sat/w0))
  Exact conservation:  inflow - outflow - wall capture = 0 (to solver tolerance).
"""
import math
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve


def solve(Pe_b, L_over_b, up_over_b=None, nx=None, ny=40, theta_wall=0.0, upwind_weight=0.5):
    """upwind_weight a: 0.5 = central differencing, 1.0 = full upwind for the advective face values."""
    if up_over_b is None:                             # upstream signal decays over ~1/Pe_b gap widths
        up_over_b = min(60.0, max(3.0, 6.0/Pe_b))
    if nx is None:                                    # keep cell Peclet 1.5*Pe_b*dx <~ 1
        nx = int(max(100, math.ceil(1.5*Pe_b*L_over_b)))
    dx = L_over_b/nx; dy = 1.0/ny
    n_up = int(round(up_over_b/dx)); Nx = nx + n_up
    eta = (np.arange(ny)+0.5)*dy
    U = 1.5*(1-eta**2); U /= U.sum()*dy               # exact unit mean velocity on the grid
    a = upwind_weight
    rows, cols, vals = [], [], []; rhs = np.zeros(Nx*ny)
    k = lambda i, j: i*ny + j
    def add(r, c, v): rows.append(r); cols.append(c); vals.append(v)

    for i in range(Nx):
        plated = i >= n_up
        for j in range(ny):
            r = k(i, j); c = Pe_b*U[j]*dy             # advective strength of this cell
            # ---- x direction: advection  c*(theta_e - theta_w)  and diffusion  -dy*(g_e - g_w)
            if i == 0:                                # inlet face: theta_w = 1, g_w = 2(theta_P-1)/dx
                add(r, r, a*c + 3*dy/dx); rhs[r] += c + 2*dy/dx    # diffusion: dy/dx (east face) + 2dy/dx (half-cell inlet face)
                add(r, k(i+1, j), (1-a)*c - dy/dx)
            elif i == Nx-1:                           # outlet: theta_e = theta_P, g_e = 0
                add(r, r, a*c + dy/dx); add(r, k(i-1, j), -a*c - dy/dx)
            else:
                add(r, k(i+1, j), (1-a)*c - dy/dx)
                add(r, r, (2*a-1)*c + 2*dy/dx)
                add(r, k(i-1, j), -a*c - dy/dx)
            # ---- y direction: -dx*(g_n - g_s)
            if j > 0:     add(r, r, dx/dy); add(r, k(i, j-1), -dx/dy)          # south neighbour
            if j < ny-1:  add(r, r, dx/dy); add(r, k(i, j+1), -dx/dy)          # north neighbour
            elif plated:  add(r, r, 2*dx/dy); rhs[r] += 2*dx/dy*theta_wall    # wall at distance dy/2
            # else: symmetry plane upstream of the plates: no flux
    th = spsolve(coo_matrix((vals, (rows, cols)), shape=(Nx*ny, Nx*ny)).tocsr(), rhs).reshape(Nx, ny)

    c_j = Pe_b*U*dy
    adv_in  = c_j.sum()                               # = Pe_b
    diff_in = np.sum(2*dy*(1-th[0])/dx)
    out     = np.sum(c_j*th[-1])
    capture = np.sum(2*dx/dy*(th[n_up:, -1]-theta_wall))
    return dict(theta=th, theta_b_out=np.sum(U*th[-1])*dy, eta_m_capture=capture/adv_in,
                diff_in_over_adv_in=diff_in/adv_in,
                residual=(adv_in+diff_in-out-capture)/adv_in, n_up=n_up, dx=dx)


def graetz_one_mode(Pe_b, L_over_b):                  # 1 - 0.9104*exp(-7.54*xi), xi = L/(s*Pe_s) = (L/b)/(4*Pe_b)
    return 1 - 0.9104*math.exp(-7.54*L_over_b/(4*Pe_b))


def D_h2o_co2(T, P):
    """Chapman-Enskog estimate [m^2/s] with Lennard-Jones parameters (water treated as LJ)."""
    K = 1.380649 * 1e-23 #Boltzmann constant

    sig1 = 2.641 * 1e-10 #1e-10 = 1 Angstrom
    sig2 = 3.941 * 1e-10 #1e-10 = 1 Angstrom
    sig = (sig1 + sig2) / 2

    NA = 6.02214076e23

    m1 = 18.015e-3 / NA
    m2 = 44.01e-3 / NA

    n0 = P / (K * T) #Number density

    a = (3/(8 * n0 * sig * sig))
    T_uni = T / 397.412 # T_uni = kT/eps_{AB} where A represents species A and B represents species B
    Omega = 1.06036 * pow(T_uni, -0.1561) + 0.193 * math.exp(-0.47635 * T_uni) + 1.03587 * math.exp(-1.52996 * T_uni) + 1.76474 * math.exp(-3.89411 * T_uni) #Collision integral result

    return (a/Omega) * math.sqrt(K * T * (1 / m1 + 1 / m2) / (2 * math.pi))

def init_temp_map(T0, Nx, Nt):
    """Initalize temperature map for a plate's temperature evolution"""
    T = np.full((Nx, Nt), T_initial) #We assume that the temperature should be constant along z
    return T

def march_plate_temps(Tb,T_sky_arr, eps_IR = 0.85, delta = 7.5e-5, t_total = 43200, L = 0.075, H = 0.0125, N_t, N_x):
    """March the temperature of each x-position along the plate forward in time by one time-step"""
    #[t_total] = s, [eps_ir] = 1, [delta] = meters, [L] = [H] = meters, [Tb] = Kelvin, [T_sky_arr] = [Kelvin, Kelvin, ...]
    dt = t_total / N_t
    dx = L / N_x

    

if __name__ == "__main__":
    print("Diffusivity check, H2O in CO2 (Chapman-Enskog):")
    for T, P in [(200, 740.), (220, 740.), (273., 101325.)]:
        print(f"  T={T:5.0f} K  P={P:8.0f} Pa  D = {D_h2o_co2(T, P):.2e} m^2/s")
    print("  (literature ~1.4e-5 m^2/s at 273 K, 1 atm; D scales as T^1.75 / P)")
    print("  Sc = nu/D, nu = mu/rho ~ 1.0e-5/0.0165 ~ 6e-4 m^2/s: D=1e-3 -> Sc~0.6 ; D=1e-4 -> Sc~6 (gases have Sc ~ 1)\n")

    print("TEST 1  uniform field (theta_in = theta_wall = 1 must give theta = 1):")
    r = solve(3.0, 6.67, theta_wall=1.0); print(f"   max|theta-1| = {np.abs(r['theta']-1).max():.1e}")

    print("\nTEST 2/3  conservation and comparison with 1-mode Graetz (Pe_s=30 -> Pe_b=15, L/b=6.67, up=3):")
    r = solve(15.0, 6.67, 3.0)
    print(f"   residual (in-out-capture)/in = {r['residual']:.1e}")
    print(f"   eta_m: wall-capture {r['eta_m_capture']:.4f} | 1-theta_b,out {1-r['theta_b_out']:.4f} | 1-mode Graetz {graetz_one_mode(15., 6.67):.4f}")

    print("\nTEST 4  grid convergence, Pe_b=15, L/b=6.67:   (a) with 3 gaps upstream   (b) Dirichlet at plate edge (up=0)")
    for nx, ny in [(100, 20), (200, 40), (400, 80)]:
        a = solve(15.0, 6.67, 3.0, nx=nx, ny=ny); b = solve(15.0, 6.67, 0.0, nx=nx, ny=ny)
        print(f"   nx={nx:4d} ny={ny:3d} | (a) capture {a['eta_m_capture']:.4f} bulk {1-a['theta_b_out']:.4f} | (b) capture {b['eta_m_capture']:.4f} bulk {1-b['theta_b_out']:.4f}")

    print("\nEFFECT OF UPSTREAM LENGTH on eta_m = capture/advective supply  (L/b = 6.67, i.e. s=1.5 cm, d=5 cm):")
    print("  Pe_b | up=0 | up=1 | up=3 | up=6 | up=auto(max(3,6/Pe_b)) | diffusive/advective inflow at far inlet (auto)")
    for Pe in (0.3, 1.0, 3.0, 15.0):
        rs = [solve(Pe, 6.67, u) for u in (0.0, 1.0, 3.0, 6.0, None)]
        print(f"  {Pe:5.1f} | " + " | ".join(f"{x['eta_m_capture']:.3f}" for x in rs) + f" | {rs[-1]['diff_in_over_adv_in']:.1e}")

    print("\nTABLE eta_m(Pe_b, L/b), upstream length auto:   (values >1: capture exceeds the advective supply, see notes)")
    LB = (6.67, 10.0, 20.0)
    print("  Pe_b | " + " | ".join(f"L/b={x}" for x in LB))
    for Pe in (0.1, 0.3, 1.0, 3.0, 10.0):
        print(f"  {Pe:5.1f} | " + " | ".join(f"{solve(Pe, x)['eta_m_capture']:.3f}" for x in LB))
