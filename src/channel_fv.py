"""
Dimensional concentration solver (finite volume, conservative).

PHYSICS
  PDE: u(y) dC/dx = D (C_xx + C_yy)

  Geometry:
      X = x/b
      eta = y/b,  0 <= eta <= 1

  Velocity:
      U(eta) = u(y)/ubar = 1.5*(1 - eta**2)
      Pe_b = ubar*b/D

  The unknown is the dimensional concentration C, not theta.

BOUNDARIES
  X in [-up, 0] : upstream of the plates
      far inlet: C = C_in
      top: symmetry, zero flux

  X in [0, L/b] : plated section
      top: C = C_wall

  eta = 0:
      symmetry, zero flux

  outlet:
      zero diffusive flux (advective outflow)

OUTPUT
  eta_m_capture:
      wall capture / advective concentration supply

  eta_m_bulk:
      bulk concentration depletion at outlet / inlet supply

  residual:
      (inlet supply - outlet supply - wall capture) / inlet supply

  The concentration C can be in any consistent units, e.g. mol/m^3
  or kg/m^3.
"""

import math
from matplotlib import pyplot as plot
import numpy as np

from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

def get_c_sat_arr(T_wall):
    """Saturation concentration of water vapour over ice [kg/m³]."""

    p_subl = np.exp(
        9.550426
        - 5723.265 / T_wall
        + 3.53068 * np.log(T_wall)
        - 0.00728332 * T_wall
    )

    Rv = 461.5  # J/(kg K)

    return p_subl / (Rv * T_wall)



def solve(
    Pe_b,
    L_over_b,
    up_over_b=None,
    nx=None,
    ny=40,
    C_in = 1.0,
    C_wall = None,
    upwind_weight=0.5,
    wall_temperatures = None,
):
    """
    Solve for dimensional concentration C.

    Parameters
    ----------
    Pe_b : float
        Péclet number, ubar*b/D.

    L_over_b : float
        Plate depth divided by half-channel gap.

    up_over_b : float or None
        Upstream length divided by b. If None, an automatic value is used.

    nx, ny : int
        Number of cells in the plated x-direction and across the half-channel.

    C_in : float
        Dimensional inlet concentration.

    C_wall : float
        Prescribed dimensional wall concentration.

    upwind_weight : float
        0.5 = central differencing of advective face values.
        1.0 = full upwind differencing.

    Returns
    -------
    dict
        Concentration field, bulk outlet concentration, capture efficiency,
        conservation residual, and grid information.
    """

    if up_over_b is None:
        # Upstream signal decays over approximately 1/Pe_b gap widths.
        up_over_b = min(60.0, max(3.0, 6.0 / Pe_b)) # TODO: Check this. I don't think this is subtantiated brother

    if nx is None:
        # Keep the cell Péclet number reasonably small.
        nx = int(max(100, math.ceil(1.5 * Pe_b * L_over_b))) # TODO: Again check this as it is not substantiated brother

    dx = L_over_b / nx
    dy = 1.0 / ny

    n_up = int(round(up_over_b / dx)) # The number of channels before the inlet (for numerical stability)
    Nx = nx + n_up

    # Cell-centre coordinates and dimensionless velocity profile.
    eta = (np.arange(ny) + 0.5) * dy #Etas are at cell-centres (actually between the y_j and y_j+1 for example)

    U = 1.5 * (1.0 - eta**2)

    # Normalise the discrete profile so its cross-sectional mean is exactly 1.
    U /= U.sum() * dy

    a = upwind_weight

    # ------------------------------------------------------------
    # Global indexing:
    #
    # k(i,j) = i*ny + j
    #
    # y-index j varies fastest. Each x-column forms one matrix block.
    # The resulting global matrix is block tridiagonal.
    # ------------------------------------------------------------

    def k(i, j):
        return i * ny + j

    N = Nx * ny

    rows = []
    cols = []
    vals = []

    rhs = np.zeros(N)

    def add(r, c, value):
        rows.append(r)
        cols.append(c)
        vals.append(value)

    #Get the saturation concentration of water vapour over ice for the temperatures at the wall
    C_wall = get_c_sat_arr(T_wall = wall_temperatures) if C_wall is None else np.full(nx, C_wall)

    # ------------------------------------------------------------
    # Assemble A*C = b
    # ------------------------------------------------------------

    for i in range(Nx):

        plated = i >= n_up

        for j in range(ny):

            r = k(i, j)

            # Advective coefficient for this cell.
            c_adv = Pe_b * U[j] * dy

            # ----------------------------------------------------
            # X direction:
            #
            # advection: c_adv * (C_e - C_w)
            # diffusion: -dy * (g_e - g_w)
            # ----------------------------------------------------

            if i == 0:

                # Inlet face:
                # C_w = C_in
                # g_w = 2*(C_P - C_in)/dx

                add(r, r, a * c_adv + 3.0 * dy / dx)

                rhs[r] += (c_adv + 2.0 * dy / dx) * C_in

                add(
                    r,
                    k(i + 1, j),
                    (1.0 - a) * c_adv - dy / dx,
                )

            elif i == Nx - 1:

                # Outlet:
                # C_e = C_P
                # g_e = 0

                add(r, r, a * c_adv + dy / dx)

                add(
                    r,
                    k(i - 1, j),
                    -a * c_adv - dy / dx,
                )

            else:

                # Internal east and west faces.

                add(
                    r,
                    k(i + 1, j),
                    (1.0 - a) * c_adv - dy / dx,
                )

                add(
                    r,
                    r,
                    (2.0 * a - 1.0) * c_adv + 2.0 * dy / dx,
                )

                add(
                    r,
                    k(i - 1, j),
                    -a * c_adv - dy / dx,
                )

            # ----------------------------------------------------
            # Y direction:
            #
            # -dx * (g_n - g_s)
            # ----------------------------------------------------

            if j > 0:

                # South neighbour.
                add(r, r, dx / dy)
                add(r, k(i, j - 1), -dx / dy)

            if j < ny - 1:

                # North neighbour.
                add(r, r, dx / dy)
                add(r, k(i, j + 1), -dx / dy)

            elif plated:
                C_wall_i = C_wall[i - n_up]
                add(r, r, 2.0 * dx / dy)
                rhs[r] += 2.0 * dx / dy * C_wall_i

            # Otherwise the upper boundary is a symmetry plane:
            # zero diffusive flux, so no additional matrix term.

    # ------------------------------------------------------------
    # Solve the global sparse system.
    # ------------------------------------------------------------

    A = coo_matrix(
        (vals, (rows, cols)),
        shape=(N, N),
    ).tocsr()

    c_vector = spsolve(A, rhs)

    # Reshape back into (x-index, y-index).
    C = c_vector.reshape(Nx, ny)


    # ------------------------------------------------------------
    # Post-processing and conservation.
    # ------------------------------------------------------------

    delta_C = np.full(len(C_wall), C_in) - C_wall

    # Advective concentration supply relative to the wall concentration.
    c_j = Pe_b * U * dy

    adv_supply = 2 * c_j.sum() * delta_C #Basically integrating the concentration supply rate over y for this x. Where x dependence is in delta_C.
    #In short the advective supply is different for each x-level (slice) and this vector contains that supply for each x-level.

    # Diffusive supply through the far inlet.
    #Multiply by 2 for the symmetry around y = 0
    #Basically this is: Integrating over y of (the rate of change of concentration across x at the inlet)
    #The result here is in concentration units

    diff_in = np.sum(
        2.0 * dy * (C_in - C[0, :]) / dx
    )

    # Advective concentration leaving the outlet, relative to C_wall.
    # Rate of concentration leaving the channel via advection relative to C_wall
    adv_out = 2 * np.sum(
        c_j * (C[-1, :] - C_wall[-1])
    )

    # Concentration captured by the plate walls. [capture_x] = concentration
    #n_up: because we only want the plated section to contribute of course
    #Again multiply by 2 because of symmetry
    #Multiply by 2 again because the cell is a distance dY = delta(eta)b/2 away from the wall
    capture_x = 2 * (
        2.0 * dx / dy
        * (C[n_up:, -1] - C_wall)
    )

    #This is the integral of the rate of capture of concentration over X = bx for concentrations right next to the plate.
    #(b cancels out so it wasn't included in capture_x).
    capture = np.sum(capture_x)

    # Bulk-average outlet concentration. A useful metric maybe?
    C_bulk_out = np.sum(U * C[-1, :]) * dy

    #We put this if here because if delta_c is extremely small then capture will not occur.
    #Generally we want C < C_wall for capture to occur which ensures delta_c is not small on average
    if abs(np.average(delta_C)) > 1e-14:

        #We get a measure of how well capture occurs at each x-level with this quantity
        eta_m_capture_x = capture_x / adv_supply

        eta_m_capture = capture / adv_supply[0]

        #Again it may be a useful metric.
        eta_m_bulk = (
            1.0 - (C_bulk_out - C_wall[-1]) / delta_C
        )

        diff_in_over_adv_in = diff_in / adv_supply[0]

        residual = (
            adv_supply[0] + diff_in - adv_out - capture
        ) / adv_supply[0]

    else:

        # Uniform-concentration case: efficiencies have zero denominator.
        eta_m_capture = np.nan
        eta_m_capture_x = np.nan
        eta_m_bulk = np.nan
        diff_in_over_adv_in = np.nan
        residual = np.nan

    return {
        "C": C,
        "C_bulk_out": C_bulk_out,
        "eta_m_capture_x": eta_m_capture_x,
        "eta_m_capture": eta_m_capture,
        "eta_m_bulk": eta_m_bulk,
        "diff_in_over_adv_in": diff_in_over_adv_in,
        "residual": residual,
        "n_up": n_up,
        "dx": dx,
        "dy": dy,
        "A": A,
        "b": rhs,
    }

def get_capture_rate(C, b, dy, n_up, D, T_wall):
    "Determines the capture rate along x(flow) and returns it as an array of capture rates."
    dy_phys = b * dy

    C_near = C[n_up:, -1]

    C_wall = get_c_sat_arr(T_wall = T_wall)

    j_dep = (
        2.0 * D / dy_phys
        * (C_near - C_wall)
    )

    return j_dep


def graetz_one_mode(Pe_b, L_over_b):
    """
    One-mode Graetz approximation.

    xi = (L/b)/(4*Pe_b)
    """
    return 1.0 - 0.9104 * math.exp(
        -7.54 * L_over_b / (4.0 * Pe_b)
    )


def D_h2o_co2(T, P):
    """
    Chapman-Enskog estimate of H2O-CO2 diffusivity [m^2/s].

    Water is treated using Lennard-Jones parameters.
    """

    #Ref: Mason and Malinauskas, 1983; Reid et al., 1987
    #Where I found the eqn: Hudson et al., 2006 (Water vapor diffusion in Mars subsurface environments)

    K = 1.380649e-23

    sig1 = 2.641e-10
    sig2 = 3.941e-10

    sig = (sig1 + sig2) / 2.0

    NA = 6.02214076e23

    m1 = 18.015e-3 / NA
    m2 = 44.01e-3 / NA

    n0 = P / (K * T)

    a = 3.0 / (8.0 * n0 * sig**2)

    T_uni = T / 397.412

    Omega = (
        1.06036 * T_uni**(-0.1561)
        + 0.193 * math.exp(-0.47635 * T_uni)
        + 1.03587 * math.exp(-1.52996 * T_uni)
        + 1.76474 * math.exp(-3.89411 * T_uni)
    )

    return (
        (a / Omega)
        * math.sqrt(
            K * T * (1.0 / m1 + 1.0 / m2) / (2.0 * math.pi)
        )
    )


if __name__ == "__main__":

    #Testing water vapour concentration solution and contributing functions

    #Testing diffusivity of H2O in bulk CO2
    print("\n########################################")
    print("Diffusivity of H2O in bulk CO2.")
    print("########################################")
    
    T_s = [180, 205, 220, 273]
    P_s = [740, 760, 760, 101325]

    diff_table = []
    for i in range(len(T_s)):
        T = T_s[i]
        P = P_s[i]

        D = D_h2o_co2(T, P)
        diff_table.append([T, P, D])

    print(f"{'Temperature (K)':<15} | {'Pressure (Pa)':<13} | {'Diffusivity (m^2 / s)':<21}")
    for Temp, Pressure, Diffusivity in diff_table:
        print(f"{Temp:<15} | {Pressure:<13} | {Diffusivity:<21}")
    print(f"The established diffusivity of H2O in pure CO2 at standard atmospheric conditions (273K) is 1.38 * 10^-5.")
    print(f"Our fit at standard atmospheric condtions (273K) is off by {100 * math.fabs(1 - diff_table[-1][-1] / (1.38 * pow(10, -5))):.2f}%")

    #Testing if given the uniform temperature wall, held a temperature such that the
    #concentration of saturated water vapour over ice is the same as the inlet concentration then
    #all C(x,y) = C_in.

    #We can also just specify C_wall in the arguments then we don't have to give the wall temps
    print("\n########################################")
    print("Testing trivial case.")
    print("########################################")
    Pe = (1 * 0.05) / D_h2o_co2(200, 750) # u = 1 m/s and L = 5 cm

    r = solve(
        Pe_b = Pe,
        L_over_b = 8,
        C_in = 1.0,
        C_wall = 1.0,
        nx = 1000,
        ny = 400,
    )

    C = r['C']
    print("Max |C - C_in| must be very small.")
    print(f"Max difference is : {np.max(C - np.full_like(C, 1.0))}")

    print("\n#####################################################")
    print("Testing conservation and matching Graetz solution.")
    print("#####################################################")

    L_o_b = 8

    r = solve(
        Pe_b = Pe,
        L_over_b = L_o_b,
        C_in = 1.0,
        C_wall = 0.0,
        up_over_b = 3.0
    )

    print(f"The maximum residual in concentration : {r['residual']:.2e}")

    print(f"The fraction captured eta_m = {r['eta_m_capture']:.4f}")
    print(f"The one-mode Graetz solution gives eta_m = {graetz_one_mode(Pe, L_o_b)}")

    print("\n#####################################################")
    print("Testing convergence")
    print("#####################################################")

    print("Testing whether eta_m converges as the grid is refined for:")
    print("a) 3 upstream gaps")
    print("b) No upstream gaps\n")

    for nx, ny in [
        (100, 20),
        (200, 40),
        (400, 80),
    ]:
        a = solve(
            Pe_b = 15,
            L_over_b = 8,
            up_over_b = 3.0,
            nx = nx,
            ny = ny,
            C_in = 1.0,
            C_wall = 0.0
        )

        b = solve(
            Pe_b = 15,
            L_over_b = 8,
            up_over_b = 0.0,
            nx = nx,
            ny = ny,
            C_in = 1.0,
            C_wall = 0.0
        )

        print(f"Grid of size ({nx:d}, {ny:d})")
        print(f"a) eta_m = {a['eta_m_capture']:.4f}")
        print(f"b) eta_m = {b['eta_m_capture']:.4f}")

    print("\n##Eta_m under different Peclet numbers and upstream length effect##")
    UL = [0, 1, 3, 6]

    print (f"{'Pe':<5} | {'up = 0':<7} | {'up = 1':<7} | {'up = 3':<7} | {'up = 6':<7} | {'up = 12':<7} | up=auto | diffusive/advective inlet (auto)")
    for Pe in (0.5, 1.0, 3.0, 15.0):
        results = [
            solve(
                Pe,
                8,
                up,
                C_in = 1.0,
                C_wall = 0.0
            ) for up in (0.0, 1.0, 3.0, 6.0, 12, None)
        ]

        values = " | ".join(
            f"{x['eta_m_capture']:<7.3f}"
            for x in results
        )

        print(f"{Pe:<5.1f} | {values} | "
              f"{results[-1]['diff_in_over_adv_in']:.2e}")


    print("\n################################################################################")
    print("Plotting the Concentration along the channel for a laminar-like Peclet number ")
    print("and non-uniform wall temperatures following a linear increase along the channel")
    print("################################################################################")

    L = 0.1 # 10 cm
    W = 7 # 7 meters
    b = 0.008 # 8 mm
    nx = 400
    ny = 80

    P = 750 # Pa
    u_bar = 4 # m/s
    C_in = 2.44 * pow(10, -7) # kg / m^3
    x_space = np.linspace(0, L, nx)
    T_wall = x_space * (184 - 178) / L + np.full_like(x_space, 178) #Linear temperature profile from 178 K to 184 K

    r = solve(
        Pe_b = u_bar * b / D_h2o_co2(200, 750),
        L_over_b = 2 * L / b,
        up_over_b = 3,
        nx = 400,
        ny = 80,
        C_in = C_in,
        wall_temperatures = T_wall
    )

    C = r['C']
    dX = (2 * L / b) / nx
    dx = L / nx
    n_up = int(round(3 / dX)) # The number of channels before the inlet (for numerical stability)
    neg_boundary_x = -n_up * dx

    fig, ax = plot.subplots()

    im = ax.imshow(
        C,
        cmap = 'viridis',
        aspect = 'auto',
        origin = 'lower',
        extent = [0, 100 * b/2, 100 * neg_boundary_x, 100 * L]
    )
    cbar = fig.colorbar(im, ax = ax)
    cbar.set_label("Concentration (kg / m^3)")

    ax.set_title("Water vapour in parralel plate channel with linear gradient temperature plates. Coldest at inlet.")
    plot.xlabel("Distance from channel center (cm)")
    plot.ylabel("Distance along channel (cm)")
    plot.tight_layout()
    plot.show()

    print("\n############################################################")
    print("Determining the water flux for this setup")
    print("############################################################")

    #Multiply by 1 million to get mg m^-2 s^-1
    #We choose 200K and 750 Pa just as a test (it will be dynamic along the channel in the future when gas temp changes along flow)
    catch_rate_x = 1000000 * get_capture_rate(C, b, D = D_h2o_co2(200, 750), dy = 1.0 / ny, n_up = n_up, T_wall = T_wall)

    fig2, ax2 = plot.subplots()

    #Multiply by 100 to go to cm
    ax2.plot(100 * x_space, catch_rate_x)

    ax.set_title("Water vapour flux in the same setup's channel")
    plot.xlabel("Distance x along channel (cm)")
    plot.ylabel("Flux of water along the channel (mg m-^2 s^-1)")
    plot.tight_layout()
    plot.show()

    print("\n#############################################################################")
    print("Determining total capture at different flow speeds for same physical config")
    print("#############################################################################")

    u_bar_to_test = [0.05, 0.075, 0.1, 0.125, 0.15, 0.3, 0.6, 1.2, 2.4, 4.8, 10, 15, 20]
    capture_rate = [
        2 * W * dx * np.sum(1000000 * get_capture_rate(
            solve(
                Pe_b = u_bar * b / D_h2o_co2(200, 750),
                L_over_b = 2 * L / b,
                up_over_b = 3,
                nx = 400,
                ny = 80,
                C_in = C_in,
                wall_temperatures = T_wall
            )['C'], 
            b, D = D_h2o_co2(200, 750), dy = 1.0 / ny, n_up = n_up, T_wall = T_wall
        )) for u_bar in u_bar_to_test

    ]

    fig3, ax3 = plot.subplots()

    ax3.plot(u_bar_to_test, capture_rate, marker="o")
    ax3.set_title("Total capture rate of H2O in the entire channel for different gas velocities")
    plot.xlabel("Mean velocity of the gas (m / s)")
    plot.ylabel("Capture rate (mg / s)")
    plot.tight_layout()
    plot.show()
