"""
Minimal tight-binding model of an Andreev molecule.

Author
------
Jean-Damien Pillet
École Polytechnique
Laboratoire PMC
https://qcmx.fr

Originally developed for research and later simplified
for the PQChips 2026 Summer School.

This code is intended for educational purposes.

This educational version was prepared with assistance
from AI tools for documentation, code organization and visualization. 
The original code, physical model and numerical implementation are the author's own.

Purpose
-------
This script is a pedagogical companion for lectures on Andreev bound states and
Andreev molecules. It builds a Bogoliubov-de Gennes Hamiltonian on a square
lattice with two superconducting constrictions separated by a short
superconducting region.

Geometry
--------
The system is a 2D square lattice. Two vertical barriers define three
superconducting regions with phases

    phi_left      0      phi_right

Each barrier contains a small opening, mimicking a quantum point contact. The two
constrictions can hybridize through the central superconducting region, forming
an elementary Andreev molecule.

What the code does
------------------
For several values of phi_right, the code computes a few eigenstates closest to
zero energy and plots:

1. the barrier geometry,
2. the low-energy spectrum E(phi_right),
3. selected wavefunction densities for several phases,
4. density maps overlaid on the barrier geometry,
5. central line cuts through selected wavefunctions.

Important note
--------------
The code does not compute the Josephson current. A derivative of only the
discrete low-energy states would miss the continuum contribution, which can be
important in superconducting weak links. For this reason, only the spectrum and
wavefunctions are shown.

Copyright and reuse
-------------------
Copyright (c) 2026 Jean-Damien Pillet.
This teaching script is shared for educational use. Please keep the attribution
when reusing or modifying it. See README.md for additional notes.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


@dataclass
class Parameters:
    """Parameters of the tight-binding BdG model."""

    # Lattice size. Increase to 100-200 for nicer figures, but the computation
    # becomes significantly slower.
    N: int = 60

    # Barrier positions. They should be close enough to allow hybridization
    # through the central superconducting region.
    x_barrier_1: int = 28
    x_barrier_2: int = 32

    # BdG parameters.
    t: float = 10.0
    Delta: float = 0.5
    mu_over_t: float = 1.1

    # Barrier and QPC parameters.
    barrier_height: float = 1e4
    qpc_half_width: int = 3

    # Superconducting phases.
    phi_left: float = 0.5 * np.pi
    n_phase_points: int = 41
    phi_right_min: float = 0.0
    phi_right_max: float = 2.0 * np.pi

    # Number of eigenstates computed around zero energy.
    n_eigs: int = 8

    # Optional disorder. Set both to zero for a clean system.
    onsite_disorder_strength: float = 0.0
    hopping_disorder_strength: float = 0.0
    disorder_seed: int = 0

    # Hopping anisotropy. Keep to 1 for an isotropic square lattice.
    anisotropy: float = 1.0

    # Output control.
    make_output_folder: bool = True
    output_folder: str = "figures_andreev_molecule"

    # Visualization control.
    # Percentile used to set the color scale of wavefunction density plots.
    # Using a percentile instead of the absolute maximum makes weak tails easier
    # to see, while avoiding saturation by one very large pixel.
    density_percentile: float = 99.5

    @property
    def mu(self) -> float:
        return self.mu_over_t * self.t

    @property
    def epsilon(self) -> float:
        # Lattice convention used in the original script.
        return 4.0 * self.t - self.mu

    @property
    def phi_values(self) -> np.ndarray:
        return np.linspace(self.phi_right_min, self.phi_right_max, self.n_phase_points)


P = Parameters()


# -----------------------------------------------------------------------------
# Small BdG building blocks
# -----------------------------------------------------------------------------

def bdg_onsite(epsilon: float, Delta: float, phi: float) -> sp.csr_matrix:
    """Single-site BdG block with superconducting phase phi."""
    return sp.csr_matrix(
        [[epsilon, Delta * np.exp(1j * phi)],
         [Delta * np.exp(-1j * phi), -epsilon]],
        dtype=complex,
    )


def hopping_block(t: float) -> sp.csr_matrix:
    """Nearest-neighbour hopping block in electron-hole space."""
    return sp.csr_matrix([[t, 0], [0, -t]], dtype=complex)


def electron_indices(N: int) -> np.ndarray:
    """Indices of the electron component in the BdG vector."""
    return np.arange(0, 2 * N * N, 2)


# -----------------------------------------------------------------------------
# Hamiltonian construction
# -----------------------------------------------------------------------------

def make_disorder(P: Parameters) -> sp.csr_matrix:
    """Construct optional onsite and hopping disorder terms."""
    N = P.N
    tau_z = sp.csr_matrix([[1, 0], [0, -1]], dtype=complex)
    rng = np.random.default_rng(P.disorder_seed)

    onsite_random = rng.standard_normal(N * N)
    onsite_disorder = sp.kron(sp.diags(onsite_random), tau_z, format="csr")
    onsite_disorder *= P.onsite_disorder_strength

    if P.hopping_disorder_strength == 0:
        return onsite_disorder

    vertical_random = rng.standard_normal(N * N - N)
    horizontal_random = rng.standard_normal(N * N)

    vertical_disorder = sp.kron(
        sp.diags(vertical_random, N) + sp.diags(vertical_random, -N),
        tau_z,
        format="csr",
    )

    horizontal_matrix = sp.kron(sp.eye(N), sp.eye(N, k=1), format="csr")
    horizontal_disorder = sp.kron(
        horizontal_matrix @ sp.diags(horizontal_random),
        tau_z,
        format="csr",
    )

    hopping_disorder = horizontal_disorder + horizontal_disorder.T + vertical_disorder
    return onsite_disorder - P.hopping_disorder_strength * hopping_disorder


DISORDER = make_disorder(P)


def make_onsite_matrix(phi_right: float, P: Parameters) -> sp.csr_matrix:
    """Build the onsite BdG part, including the barriers and QPC openings."""
    N = P.N

    left_region = sp.kron(
        sp.eye(P.x_barrier_1),
        bdg_onsite(P.epsilon, P.Delta, P.phi_left),
        format="csr",
    )

    middle_region = sp.kron(
        sp.eye(P.x_barrier_2 - P.x_barrier_1),
        bdg_onsite(P.epsilon, P.Delta, 0.0),
        format="csr",
    )

    right_region = sp.kron(
        sp.eye(N - P.x_barrier_2),
        bdg_onsite(P.epsilon, P.Delta, phi_right),
        format="csr",
    )

    single_chain = sp.bmat(
        [[left_region, None, None],
         [None, middle_region, None],
         [None, None, right_region]],
        format="lil",
    )

    # Add vertical barriers in one chain. The full 2D barrier is obtained below
    # by repeating this chain for all y values.
    for xb in (P.x_barrier_1, P.x_barrier_2):
        single_chain[2 * xb, 2 * xb] = P.barrier_height
        single_chain[2 * xb + 1, 2 * xb + 1] = -P.barrier_height

    onsite = sp.kron(sp.eye(N), single_chain, format="lil")

    # Open the QPCs by restoring the original onsite energy near y = N/2.
    y_center = N // 2
    for dy in range(-P.qpc_half_width, P.qpc_half_width + 1):
        y = y_center + dy
        if not (0 <= y < N):
            continue

        for xb in (P.x_barrier_1, P.x_barrier_2):
            index_e = 2 * (y * N + xb)
            index_h = index_e + 1
            onsite[index_e, index_e] = P.epsilon
            onsite[index_h, index_h] = -P.epsilon

    return onsite.tocsr()


def make_hopping_matrix(P: Parameters) -> sp.csr_matrix:
    """Nearest-neighbour hopping on a 2D square lattice."""
    N = P.N

    hopping_x = sp.kron(
        sp.eye(N),
        sp.kron(sp.eye(N, k=1) + sp.eye(N, k=-1), hopping_block(P.t)),
        format="csr",
    )

    hopping_y = sp.kron(
        sp.eye(N, k=1) + sp.eye(N, k=-1),
        sp.kron(sp.eye(N), hopping_block(P.anisotropy * P.t)),
        format="csr",
    )

    return hopping_x + hopping_y


HOPPING = make_hopping_matrix(P)


def make_hamiltonian(phi_right: float, P: Parameters) -> tuple[sp.csc_matrix, sp.csr_matrix]:
    """Full sparse BdG Hamiltonian for a given right superconducting phase."""
    onsite = make_onsite_matrix(phi_right, P)
    H = -HOPPING + onsite + DISORDER
    return H.tocsc(), onsite


def solve_low_energy_states(phi_right: float, P: Parameters):
    """Compute eigenvalues and eigenvectors closest to zero energy."""
    H, onsite = make_hamiltonian(phi_right, P)
    eigenvalues, eigenvectors = spla.eigsh(
        H,
        k=P.n_eigs,
        sigma=0.0,
        tol=P.Delta * 1e-3,
    )

    order = np.argsort(eigenvalues)
    return eigenvalues[order], eigenvectors[:, order], onsite


# -----------------------------------------------------------------------------
# Plotting functions
# -----------------------------------------------------------------------------

def save_or_show(fig: plt.Figure, filename: str | None, P: Parameters) -> None:
    """Save figures if requested, otherwise just show them."""
    if P.make_output_folder and filename is not None:
        Path(P.output_folder).mkdir(exist_ok=True)
        fig.savefig(Path(P.output_folder) / filename, dpi=180, bbox_inches="tight")
    plt.show()


def potential_map(onsite: sp.csr_matrix, P: Parameters) -> np.ndarray:
    """Electron-sector onsite potential as a 2D array."""
    return onsite.diagonal()[0::2].real.reshape((P.N, P.N))


def plot_geometry(onsite: sp.csr_matrix, P: Parameters) -> None:
    """Plot the electron-sector onsite potential, i.e. the barrier geometry."""
    potential = potential_map(onsite, P)

    # Clip the barrier height for visualization. Otherwise the large barrier
    # dominates the color scale and hides the QPC openings.
    display_potential = np.clip(potential, None, 5 * P.epsilon)

    fig, ax = plt.subplots(figsize=(5.5, 4.8), constrained_layout=True)
    im = ax.imshow(display_potential, origin="lower", interpolation="nearest", cmap="Greys")
    fig.colorbar(im, ax=ax, label="Electron-sector onsite potential, clipped")

    ax.axvline(P.x_barrier_1, linestyle="--", linewidth=1)
    ax.axvline(P.x_barrier_2, linestyle="--", linewidth=1)
    ax.set_title("Two constrictions in a 2D superconducting flake")
    ax.set_xlabel("x lattice coordinate")
    ax.set_ylabel("y lattice coordinate")
    save_or_show(fig, "01_geometry.png", P)


def plot_spectrum(phi_values: np.ndarray, all_energies: np.ndarray, P: Parameters) -> None:
    """Plot low-energy spectrum as a function of the right phase."""
    fig, ax = plt.subplots(figsize=(6.2, 4.5), constrained_layout=True)
    ax.plot(phi_values / np.pi, all_energies, ".-", linewidth=1, markersize=3)
    ax.axhline(P.Delta, linestyle="--", linewidth=1, label=r"$+\Delta$")
    ax.axhline(-P.Delta, linestyle="--", linewidth=1, label=r"$-\Delta$")
    ax.set_xlabel(r"Right superconducting phase $\phi_R/\pi$")
    ax.set_ylabel(r"Energy $E$")
    ax.set_title("Low-energy BdG spectrum")
    ax.legend(loc="best", frameon=False)
    save_or_show(fig, "02_spectrum.png", P)


def electron_wavefunction(eigenvectors: np.ndarray, state_index: int, P: Parameters) -> np.ndarray:
    """Electron-sector wavefunction u(x,y) of one BdG eigenstate."""
    psi_e = eigenvectors[electron_indices(P.N), state_index]
    return psi_e.reshape((P.N, P.N))


def electron_density(eigenvectors: np.ndarray, state_index: int, P: Parameters) -> np.ndarray:
    """Electron-sector probability density |u(x,y)|^2 of one eigenstate."""
    psi_e = electron_wavefunction(eigenvectors, state_index, P)
    return np.abs(psi_e) ** 2


def robust_vmax(arrays: list[np.ndarray], percentile: float) -> float:
    """Robust upper color limit for a list of non-negative arrays."""
    values = np.concatenate([a.ravel() for a in arrays])
    vmax = float(np.percentile(values, percentile))
    if vmax <= 0:
        vmax = float(np.max(values))
    return vmax if vmax > 0 else 1.0


def draw_barriers(ax: plt.Axes, P: Parameters, color: str = "white") -> None:
    """Overlay the two barrier positions and QPC region on an axis."""
    ax.axvline(P.x_barrier_1, linestyle="--", linewidth=0.8, color=color, alpha=0.8)
    ax.axvline(P.x_barrier_2, linestyle="--", linewidth=0.8, color=color, alpha=0.8)
    ax.axhline(P.N // 2 - P.qpc_half_width, linestyle=":", linewidth=0.7, color=color, alpha=0.5)
    ax.axhline(P.N // 2 + P.qpc_half_width, linestyle=":", linewidth=0.7, color=color, alpha=0.5)


def plot_density_grid(
    stored_states: dict[float, tuple[np.ndarray, np.ndarray]],
    phases_to_plot: list[float],
    state_indices: list[int],
    P: Parameters,
) -> None:
    """
    Plot selected wavefunction densities in a grid.

    Each panel is normalized with a robust common scale based on a high
    percentile. This avoids the "nearly black everywhere" problem caused by a
    single large pixel setting the full color scale.
    """
    n_rows = len(phases_to_plot)
    n_cols = len(state_indices)

    densities = []
    for phi in phases_to_plot:
        _, eigenvectors = stored_states[phi]
        for state_index in state_indices:
            densities.append(electron_density(eigenvectors, state_index, P))
    vmax = robust_vmax(densities, P.density_percentile)

    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(3.4 * n_cols, 3.0 * n_rows),
        squeeze=False,
        constrained_layout=True,
    )

    im = None
    for row, phi in enumerate(phases_to_plot):
        eigenvalues, eigenvectors = stored_states[phi]
        for col, state_index in enumerate(state_indices):
            ax = axes[row, col]
            density = electron_density(eigenvectors, state_index, P)
            im = ax.imshow(
                density,
                origin="lower",
                interpolation="nearest",
                cmap="magma",
                vmin=0,
                vmax=vmax,
            )

            draw_barriers(ax, P, color="white")
            ax.set_title(
                rf"$\phi_R/\pi={phi/np.pi:.2f}$, "
                rf"state {state_index}, $E={eigenvalues[state_index]:.3f}$"
            )
            ax.set_xlabel("x")
            ax.set_ylabel("y")

    fig.colorbar(im, ax=axes.ravel().tolist(), label=rf"$|u(x,y)|^2$, clipped at p{P.density_percentile}")
    fig.suptitle("Electron-sector density of selected low-energy states")
    save_or_show(fig, "03_density_grid.png", P)


def plot_density_over_geometry(
    onsite: sp.csr_matrix,
    stored_states: dict[float, tuple[np.ndarray, np.ndarray]],
    phases_to_plot: list[float],
    state_index: int,
    P: Parameters,
) -> None:
    """
    Overlay the wavefunction density on the barrier geometry.

    This is often the most pedagogical plot: the grey background shows the
    constrictions, while the color map shows where the selected low-energy state
    lives.
    """
    potential = potential_map(onsite, P)
    display_potential = np.clip(potential, None, 5 * P.epsilon)

    densities = []
    for phi in phases_to_plot:
        _, eigenvectors = stored_states[phi]
        densities.append(electron_density(eigenvectors, state_index, P))
    vmax = robust_vmax(densities, P.density_percentile)

    n_cols = len(phases_to_plot)
    fig, axes = plt.subplots(
        1,
        n_cols,
        figsize=(3.5 * n_cols, 3.4),
        squeeze=False,
        constrained_layout=True,
    )

    im_density = None
    for col, phi in enumerate(phases_to_plot):
        ax = axes[0, col]
        eigenvalues, eigenvectors = stored_states[phi]
        density = electron_density(eigenvectors, state_index, P)

        ax.imshow(display_potential, origin="lower", interpolation="nearest", cmap="Greys", alpha=0.55)
        im_density = ax.imshow(
            density,
            origin="lower",
            interpolation="nearest",
            cmap="inferno",
            alpha=0.88,
            vmin=0,
            vmax=vmax,
        )
        draw_barriers(ax, P, color="cyan")
        ax.set_title(rf"$\phi_R/\pi={phi/np.pi:.2f}$, $E={eigenvalues[state_index]:.3f}$")
        ax.set_xlabel("x")
        ax.set_ylabel("y")

    fig.colorbar(im_density, ax=axes.ravel().tolist(), label=rf"$|u(x,y)|^2$, clipped at p{P.density_percentile}")
    fig.suptitle(f"Density of state {state_index} overlaid on the constriction geometry")
    save_or_show(fig, f"04_density_over_geometry_state_{state_index}.png", P)


def plot_phase_map(
    stored_states: dict[float, tuple[np.ndarray, np.ndarray]],
    phase_to_plot: float,
    state_indices: list[int],
    P: Parameters,
) -> None:
    """
    Plot the phase arg[u(x,y)] of selected states.

    This is optional but useful for advanced students. The phase is masked where
    the density is very small, because the phase is not meaningful there.
    """
    eigenvalues, eigenvectors = stored_states[phase_to_plot]
    densities = [electron_density(eigenvectors, i, P) for i in state_indices]
    density_scale = robust_vmax(densities, P.density_percentile)

    fig, axes = plt.subplots(
        1,
        len(state_indices),
        figsize=(3.5 * len(state_indices), 3.3),
        squeeze=False,
        constrained_layout=True,
    )

    im = None
    for col, state_index in enumerate(state_indices):
        ax = axes[0, col]
        psi = electron_wavefunction(eigenvectors, state_index, P)
        density = np.abs(psi) ** 2
        phase = np.angle(psi)
        phase = np.ma.masked_where(density < 0.03 * density_scale, phase)

        im = ax.imshow(phase, origin="lower", interpolation="nearest", cmap="twilight", vmin=-np.pi, vmax=np.pi)
        draw_barriers(ax, P, color="black")
        ax.set_title(rf"state {state_index}, $E={eigenvalues[state_index]:.3f}$")
        ax.set_xlabel("x")
        ax.set_ylabel("y")

    fig.colorbar(im, ax=axes.ravel().tolist(), label=r"arg $u(x,y)$")
    fig.suptitle(rf"Electron-wavefunction phase at $\phi_R/\pi={phase_to_plot/np.pi:.2f}$")
    save_or_show(fig, "05_phase_map.png", P)


def plot_central_cuts(
    stored_states: dict[float, tuple[np.ndarray, np.ndarray]],
    phases_to_plot: list[float],
    state_indices: list[int],
    P: Parameters,
) -> None:
    """Plot central line cuts of the selected wavefunction densities."""
    y = P.N // 2

    fig, ax = plt.subplots(figsize=(7.0, 4.8), constrained_layout=True)
    for phi in phases_to_plot:
        _, eigenvectors = stored_states[phi]
        for state_index in state_indices:
            density = electron_density(eigenvectors, state_index, P)
            label = rf"$\phi_R/\pi={phi/np.pi:.2f}$, state {state_index}"
            ax.plot(density[y, :], label=label)

    ax.axvline(P.x_barrier_1, linestyle="--", linewidth=1)
    ax.axvline(P.x_barrier_2, linestyle="--", linewidth=1)
    ax.set_xlabel("x lattice coordinate, at y = N/2")
    ax.set_ylabel(r"$|u(x,y=N/2)|^2$")
    ax.set_title("Central cuts through the selected states")
    ax.legend(fontsize=8, frameon=False)
    save_or_show(fig, "06_central_cuts.png", P)


# -----------------------------------------------------------------------------
# Main program
# -----------------------------------------------------------------------------

def nearest_available_phase(target_phi: float, available_phases: np.ndarray) -> float:
    """Return the phase value from the grid closest to target_phi."""
    return float(available_phases[np.argmin(np.abs(available_phases - target_phi))])


def main() -> None:
    print("Building and diagonalizing a minimal Andreev molecule model.")
    print(f"Matrix dimension: {2 * P.N * P.N} x {2 * P.N * P.N}")
    print(f"Number of phase points: {len(P.phi_values)}")
    print()

    all_energies = []
    stored_states: dict[float, tuple[np.ndarray, np.ndarray]] = {}

    # Phases for which we keep the eigenvectors and plot wavefunctions.
    target_phases = [0.0, 0.5 * np.pi, 1.0 * np.pi, 1.5 * np.pi]
    phases_to_plot = [nearest_available_phase(phi, P.phi_values) for phi in target_phases]

    first_onsite = None

    for phi_right in P.phi_values:
        start = time.time()
        eigenvalues, eigenvectors, onsite = solve_low_energy_states(phi_right, P)
        elapsed = time.time() - start

        all_energies.append(eigenvalues)
        print(
            f"phi_R/pi = {phi_right / np.pi:5.2f} | "
            f"lowest |E| = {np.min(np.abs(eigenvalues)):.4f} | "
            f"time = {elapsed:.2f} s"
        )

        if first_onsite is None:
            first_onsite = onsite

        # Store eigenvectors only for a few representative phases.
        if any(np.isclose(phi_right, p) for p in phases_to_plot):
            stored_states[float(phi_right)] = (eigenvalues, eigenvectors)

    all_energies = np.asarray(all_energies)

    plot_geometry(first_onsite, P)
    plot_spectrum(P.phi_values, all_energies, P)

    # Select the four states closest to zero energy at the first plotted phase.
    reference_phi = phases_to_plot[0]
    reference_eigs, _ = stored_states[reference_phi]
    state_indices = list(np.argsort(np.abs(reference_eigs))[:4])

    plot_density_grid(stored_states, phases_to_plot, state_indices, P)

    # Overlay one representative low-energy state on the geometry.
    representative_state = state_indices[0]
    plot_density_over_geometry(first_onsite, stored_states, phases_to_plot, representative_state, P)

    # Optional advanced visualization: phase of the wavefunction at phi_R = pi.
    phase_for_phase_map = nearest_available_phase(np.pi, P.phi_values)
    plot_phase_map(stored_states, phase_for_phase_map, state_indices[:2], P)

    plot_central_cuts(stored_states, phases_to_plot, state_indices[:2], P)

    print()
    print("Done.")
    if P.make_output_folder:
        print(f"Figures saved in: {Path(P.output_folder).resolve()}")
    print("No Josephson current is plotted: the continuum contribution is not included.")


if __name__ == "__main__":
    main()
