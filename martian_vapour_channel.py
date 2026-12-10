#!/usr/bin/env python3
"""
Steady water-vapour transport in a symmetric half-channel.

PDE:
    u(y) dC/dx = Dv * (d2C/dx2 + d2C/dy2)

Boundary conditions:
    Inlet x=0:          C = C_in
    Centreline y=0:     dC/dy = 0  (symmetry)
    Cold plate y=b:     C = C_wall
    Outlet x=d:         dC/dx = 0  (zero axial gradient)

The unknowns are C[i,j] for i=1,...,Nx and j=0,...,Ny-1.
The inlet and wall values are prescribed. The PDE is applied at
x-columns 1,...,Nx-1; the final column is set by the outlet condition.

Edit the USER INPUTS section before running. C_in and C_wall must use
the same concentration units (for example mol/m^3 or kg/m^3).
Dv and velocity must use consistent SI units.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve


# ---------------------------------------------------------------------
# USER INPUTS (SI units unless stated otherwise)
# ---------------------------------------------------------------------

CHANNEL_LENGTH = 0.05       # d, m (5 cm)
HALF_GAP = 0.0075           # b, m (half of 1.5 cm plate separation)

NX = 100                    # number of intervals in x
NY = 40                     # number of intervals from centreline to plate

DV = 3.0e-4                 # H2O-CO2 diffusivity, m^2/s -- REPLACE with your value
U_AVG = 0.40                # cross-section average axial velocity, m/s

C_IN = 1.0                  # inlet vapour concentration; choose units
C_WALL = 0.1                # equilibrium wall concentration; same units as C_IN


# ---------------------------------------------------------------------
# Numerical model
# ---------------------------------------------------------------------

def solve_concentration(
    length, half_gap, nx, ny, diffusivity, average_velocity, c_in, c_wall
):
    """Return x, y and the concentration array C[x_index, y_index]."""

    if length <= 0 or half_gap <= 0:
        raise ValueError("Channel length and half-gap must be positive.")
    if nx < 2 or ny < 2:
        raise ValueError("NX and NY must both be at least 2.")
    if diffusivity <= 0:
        raise ValueError("Diffusivity must be positive.")
    if average_velocity < 0:
        raise ValueError("This script assumes flow in the +x direction.")

    dx = length / nx
    dy = half_gap / ny

    x = np.linspace(0.0, length, nx + 1)
    y = np.linspace(0.0, half_gap, ny + 1)

    # Fully developed plane-Poiseuille profile on the half-channel:
    # u(y) = 1.5 * U_average * (1 - (y/b)^2).
    velocity = 1.5 * average_velocity * (1.0 - (y / half_gap) ** 2)

    # Unknowns: C[i,j], i=1,...,nx and j=0,...,ny-1.
    # Flattening order: all y-nodes at x-column 1, then column 2, etc.
    n_unknowns = nx * ny
    A = lil_matrix((n_unknowns, n_unknowns), dtype=float)
    rhs = np.zeros(n_unknowns, dtype=float)

    def idx(i, j):
        """Map physical grid indices to the flattened unknown vector."""
        # i is 1,...,nx; j is 0,...,ny-1
        return (i - 1) * ny + j

    inv_dx2 = 1.0 / dx**2
    inv_dy2 = 1.0 / dy**2

    for i in range(1, nx + 1):
        for j in range(ny):
            row = idx(i, j)

            # Outlet: zero axial gradient, C[nx,j] - C[nx-1,j] = 0.
            # This replaces the PDE at the final x-column.
            if i == nx:
                A[row, idx(nx, j)] = 1.0
                A[row, idx(nx - 1, j)] = -1.0
                continue

            u = velocity[j]

            # Central-difference coefficients for the convection-diffusion PDE.
            a_w = diffusivity * inv_dx2 + u / (2.0 * dx)
            a_e = diffusivity * inv_dx2 - u / (2.0 * dx)
            a_s = diffusivity * inv_dy2
            a_n = diffusivity * inv_dy2
            a_p = -2.0 * diffusivity * (inv_dx2 + inv_dy2)

            A[row, row] = a_p

            # West neighbour: inlet is prescribed when i=1.
            if i == 1:
                rhs[row] -= a_w * c_in
            else:
                A[row, idx(i - 1, j)] = a_w

            # East neighbour is always an unknown (including the outlet column).
            A[row, idx(i + 1, j)] = a_e

            # South neighbour: symmetry at the centreline.
            # Ghost-node relation C[i,-1] = C[i,1] gives 2*a_s*C[i,1].
            if j == 0:
                A[row, idx(i, 1)] += 2.0 * a_s
            else:
                A[row, idx(i, j - 1)] = a_s

            # North neighbour: prescribed cold-wall concentration at j=ny.
            if j == ny - 1:
                rhs[row] -= a_n * c_wall
            else:
                A[row, idx(i, j + 1)] = a_n

    # Central differencing of convection can oscillate if the local cell
    # Peclet number |u|*dx/Dv is too large. Warn so the user can refine the
    # x-grid or switch to an upwind / fitted scheme.
    max_cell_peclet = np.max(np.abs(velocity[:ny])) * dx / diffusivity
    if max_cell_peclet > 2.0:
        print(
            "WARNING: maximum axial cell Peclet number is "
            f"{max_cell_peclet:.2f} (> 2). Central differencing may oscillate. "
            "Increase NX or use an upwind/exponentially-fitted scheme."
        )

    solution = spsolve(A.tocsr(), rhs)

    # Reconstruct the full grid, including prescribed inlet and wall values.
    C = np.empty((nx + 1, ny + 1), dtype=float)
    C[0, :] = c_in
    C[:, ny] = c_wall

    for i in range(1, nx + 1):
        for j in range(ny):
            C[i, j] = solution[idx(i, j)]

    return x, y, C


def main():
    x, y, C = solve_concentration(
        length=CHANNEL_LENGTH,
        half_gap=HALF_GAP,
        nx=NX,
        ny=NY,
        diffusivity=DV,
        average_velocity=U_AVG,
        c_in=C_IN,
        c_wall=C_WALL,
    )

    print(f"Outlet centreline concentration: {C[-1, 0]:.6g}")
    print(f"Outlet near-wall concentration:  {C[-1, -2]:.6g}")
    print(f"Wall concentration:              {C[-1, -1]:.6g}")

    # Heat map: x is horizontal; y is measured from centreline to one plate.
    X, Y = np.meshgrid(x * 100.0, y * 1000.0, indexing="ij")
    fig, ax = plt.subplots(figsize=(10, 4.8))
    mesh = ax.pcolormesh(X, Y, C, shading="auto", cmap="viridis")
    colorbar = fig.colorbar(mesh, ax=ax)
    colorbar.set_label("Water-vapour concentration")
    ax.set_xlabel("Distance along channel, x (cm)")
    ax.set_ylabel("Distance from centreline, y (mm)")
    ax.set_title("Water-vapour concentration in the symmetric half-channel")
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
