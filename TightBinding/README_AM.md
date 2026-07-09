# Minimal Andreev molecule tight-binding model

This repository contains a compact pedagogical script for exploring Andreev bound
states in a minimal two-dimensional tight-binding model.

The model is a square-lattice Bogoliubov-de Gennes Hamiltonian with two vertical
barriers. Each barrier has a small opening, mimicking a superconducting quantum
point contact. The two constrictions are separated by a short superconducting
region, so that their Andreev states can hybridize and form an elementary
Andreev molecule.

The three superconducting regions have phases

```text
phi_left      0      phi_right
```

The script computes low-energy eigenstates as a function of `phi_right`.

## Author and attribution

This code was written by **Jean-Damien Pillet**  
Ecole Polytechnique / QCMX Lab.

This teaching version was prepared from an original research script by
Jean-Damien Pillet, with assistance from an AI tool for code cleaning,
commenting, and pedagogical presentation.

If you use or adapt this script for teaching, research, or public material,
please keep the attribution above and cite the associated lecture or repository.

Suggested attribution:

```text
Based on a pedagogical Andreev-molecule tight-binding script by
Jean-Damien Pillet, Ecole Polytechnique / QCMX Lab.
```

## Requirements

The code requires:

```bash
numpy
scipy
matplotlib
```

You can run it with:

```bash
python andreev_molecule_teaching.py
```

## Output

The script produces:

1. a plot of the barrier geometry,
2. the low-energy spectrum as a function of the right superconducting phase,
3. a grid of selected wavefunction densities for several phase values,
4. density maps overlaid on the constriction geometry,
5. an optional phase map of the electron component of the wavefunction,
6. central line cuts through selected wavefunctions.

By default, the figures are saved in the folder:

```text
figures_andreev_molecule/
```

## Important note about the current

The script intentionally does **not** plot the Josephson current.

A derivative of only the discrete low-energy levels would miss the contribution
of continuum states. This continuum contribution can be important in
superconducting weak links, so plotting a current-like quantity from this simple
calculation would be potentially misleading.

The pedagogical focus here is therefore on the low-energy spectrum and on the
spatial structure of the wavefunctions.

## Things to try

Some useful parameters to modify are:

- `N`: size of the square lattice,
- `x_barrier_1`, `x_barrier_2`: distance between the two constrictions,
- `qpc_half_width`: width of the openings in the barriers,
- `Delta`: superconducting gap,
- `phi_left`: superconducting phase on the left,
- `onsite_disorder_strength` and `hopping_disorder_strength`: optional disorder,
- `density_percentile`: color-scale clipping used for wavefunction-density plots.

For a quick test, keep `N = 60`. For nicer figures, try `N = 100` or larger,
but the diagonalization will become slower.

## Status and limitations

This is a teaching script, not a general-purpose simulation package. It is meant
to be easy to read, modify, and use as a starting point for exploring Andreev
physics.

The model is intentionally minimal. It should not be interpreted as a complete
or quantitatively predictive simulation of a specific experimental device.

## Reuse notice

Copyright (c) 2026 Jean-Damien Pillet.

This code is shared for educational and non-commercial academic use. You may use
and adapt it for learning, teaching, and exploratory research, provided that the
author attribution is preserved.

Please contact the author before redistributing modified versions as part of a
course, package, publication repository, or public software release.

No warranty is provided; use the code at your own discretion.
