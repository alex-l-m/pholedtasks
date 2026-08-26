from sella import Sella
from ase import Atoms

def optimize_geometry(atoms: Atoms) -> None:
    opt = Sella(atoms, logfile=None, trajectory=None, order=0, internal=True)
    converged = opt.run(fmax=0.05, steps=500)
    if not converged:
        mol_id = atoms.info["name"]
        raise RuntimeError(f"Geometry optimization for {mol_id} not converge within 500 steps.")

def energy(atoms: Atoms) -> float:
    energy = atoms.get_potential_energy()
    return float(energy)

def geometry_energy(atoms: Atoms) -> tuple[Atoms, float]:
    optimize_geometry(atoms)
    return atoms, energy(atoms)

def orca_output(atoms: Atoms) -> str | None:
    """The text of the orca.out the attached calculator last wrote.

    ASE's ORCA calculator exposes only energy, free_energy, forces and dipole,
    and neither orca.property.txt nor orca_2json carries anything else worth
    having -- <S**2>, the SCF convergence trace and the timing breakdown are
    printed in orca.out and nowhere else. Rather than parse each of those out
    separately, keep the file.

    Note this is the *last* ORCA invocation in the run directory. For a single
    point that is the whole calculation; for geometry_energy it is the final
    optimization step, since every step overwrites orca.out in place.

    Returns None if the file is not there to read. geomscreen treats a None
    inside a multi-output tuple as "completed, but no value for this output",
    so a missing log leaves the row complete and keeps the energy that was
    computed, rather than failing a good calculation over its diagnostics.
    """
    path = atoms.calc.directory / "orca.out"
    if not path.is_file():
        return None
    return path.read_text(errors="replace")

def energy_with_output(atoms: Atoms) -> tuple[float, str | None]:
    return energy(atoms), orca_output(atoms)

def geometry_energy_with_output(atoms: Atoms) -> tuple[Atoms, float, str | None]:
    optimized, e = geometry_energy(atoms)
    return optimized, e, orca_output(optimized)
