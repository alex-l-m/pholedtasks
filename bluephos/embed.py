from ase import Atoms
from typing import Literal

def read_mol2(inpath: str, mol_id: str, charge: int) -> Atoms:
    from rdkit.Chem.rdmolfiles import MolFromMol2File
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

    return ase_mol

def ligand2homoleptic(smiles: str, isomer: Literal["fac", "mer"], ligand_id: str) -> Atoms:
    from rdkit.Chem.rdmolops import AddHs
    from rdkit.Chem.rdmolfiles import MolFromSmiles
    from octahedral_embed import ligate, octahedral_embed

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

def test_octahedral_embed(inpath: str, mol_id: str, charge: int) -> Atoms:
    '''Load from mol2, but then throw away the geometry and use octahedral_embed'''
    from rdkit.Chem.rdmolfiles import MolFromMol2File
    from rdkit.Chem.rdmolops import AddHs
    from octahedral_embed import ligate, octahedral_embed, make_bonds_dative
    rdkit_mol_raw = MolFromMol2File(inpath, sanitize=False, removeHs=False, cleanupSubstructures=False)
    assert rdkit_mol_raw is not None
    tris = make_bonds_dative(rdkit_mol_raw)

    # I don't actually have a good way of determining the isomer at the moment
    # so just picking one, which may be wrong
    isomer = 'fac'

    octahedral_embed(tris, isomer=isomer)

    # Convert to ASE Atoms object
    pos = tris.GetConformer().GetPositions()
    elem = [atom.GetSymbol() for atom in tris.GetAtoms()]

    ase_mol = Atoms(positions=pos, symbols=elem)

    ase_mol.info["name"] = mol_id
    ase_mol.info["charge"] = int(charge)

    return ase_mol
