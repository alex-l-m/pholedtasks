from typing import Literal, cast

import ase.io
from ase import Atoms
from octahedral_embed import octahedral_embed
from rdkit.Chem.rdmolfiles import MolFromMol2File, MolFromSmiles
from octahedral_embed.construction import ligate, make_bonds_dative
from rdkit.Chem.rdmolops import AddHs


def read_xyz(xyz_path: str, mol_id: str) -> Atoms:
    """Read a single-frame extxyz file (as written by ``physics_toxyz.R``).

    The extxyz comment line is expected to carry ``charge=...`` -- the
    geomscreen pipeline serializes ``atoms.info["charge"]`` into it, so any
    .xyz file emitted via ``geomscreen``'s ``_write_extxyz`` on Atoms built by
    ``read_mol2`` will have it.

    ``info["name"]`` is overwritten with the supplied ``mol_id`` rather than
    trusted from the file. Two .xyz files derived from the same source
    molecule (e.g. ``IRPPY3_initial_geom.xyz`` and ``IRPPY3_triplet_geom.xyz``)
    share an embedded ``name``, but ``pholedtasks.setup._orca_setup`` constructs
    its per-job run directory from ``info["name"]``; collisions there raise.
    Using the caller-supplied (filename-stem) ``mol_id`` keeps run dirs
    unique across geometry variants.

    Any ``SinglePointCalculator`` reconstructed from extxyz columns (e.g. the
    UMA energies/forces left behind by ``lit_uma_geom_pipeline.py``) is
    discarded; the next pipeline step is expected to attach its own
    calculator.
    """
    atoms = cast(Atoms, ase.io.read(xyz_path, format="extxyz", index=0))
    if "charge" not in atoms.info:
        raise ValueError(
            f"{xyz_path}: extxyz info line missing required 'charge' field"
        )
    atoms.info["name"] = mol_id
    atoms.info["charge"] = int(atoms.info["charge"])
    atoms.calc = None
    return atoms


def read_mol2(inpath: str, mol_id: str, charge: int, nprocs: int | None = None) -> Atoms:
    rdkit_mol = MolFromMol2File(inpath, sanitize=False, removeHs=False, cleanupSubstructures=False)
    assert rdkit_mol is not None

    pos_uncentered = rdkit_mol.GetConformer().GetPositions()
    elem = [atom.GetSymbol() for atom in rdkit_mol.GetAtoms()]

    # Center on iridium
    ir_index = elem.index("Ir")
    ir_pos = pos_uncentered[ir_index]
    pos = pos_uncentered - ir_pos

    ase_mol = Atoms(positions=pos, symbols=elem)

    ase_mol.info["name"] = mol_id
    ase_mol.info["charge"] = int(charge)
    # Optional fourth column; orca_*_setup_from_info reads it back
    if nprocs is not None:
        ase_mol.info["nprocs"] = int(nprocs)

    return ase_mol

def ligand2homoleptic(smiles: str, isomer: Literal["fac", "mer"], ligand_id: str) -> Atoms:
    ligand = MolFromSmiles(smiles)
    assert ligand is not None

    # Ligation
    tris_nohs = ligate([ligand] * 3)

    # Add hydrogens for embedding
    tris = AddHs(tris_nohs)

    octahedral_embed(tris, isomer=isomer)

    # Convert to ASE Atoms object
    pos = tris.GetConformer().GetPositions()
    elem = [atom.GetSymbol() for atom in tris.GetAtoms()]

    ase_mol = Atoms(positions=pos, symbols=elem)

    mol_id = f'{ligand_id}_homoleptic_{isomer}'

    ase_mol.info["name"] = mol_id
    ase_mol.info["charge"] = 0

    return ase_mol

def test_octahedral_embed(inpath: str, mol_id: str, charge: int, isomer: str) -> Atoms:
    '''Load from mol2, but then throw away the geometry and use octahedral_embed'''
    rdkit_mol_raw = MolFromMol2File(inpath, removeHs = False)
    assert rdkit_mol_raw is not None
    tris = make_bonds_dative(rdkit_mol_raw)

    assert isomer == 'fac' or isomer == 'mer'

    octahedral_embed(tris, isomer=isomer)

    # Convert to ASE Atoms object
    pos = tris.GetConformer().GetPositions()
    elem = [atom.GetSymbol() for atom in tris.GetAtoms()]

    ase_mol = Atoms(positions=pos, symbols=elem)

    ase_mol.info["name"] = mol_id
    ase_mol.info["charge"] = int(charge)

    return ase_mol
