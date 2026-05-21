#!/usr/bin/env python3
"""
Produce organic_phos_mol2/ from organic_phos_smiles_energy.csv.

Each SMILES is embedded with RDKit (ETKDGv3) and MMFF94 force-field optimized,
written as a .mol file, then converted to .mol2 by obabel. The intermediate
.mol files are deleted.
"""

import subprocess
import sys
from pathlib import Path

import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem

OUT_DIR = Path("organic_phos_mol2")
OUT_DIR.mkdir(exist_ok=True)

df = pd.read_csv("organic_phos_smiles_energy.csv")

# Rows for an output table of molecule ids, paths, and charge (all 0)
outrows = []

for _, row in df.iterrows():
    mol_id, smiles = row["mol_id"], row["smiles"]

    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))

    params = AllChem.ETKDGv3()
    params.randomSeed = 1146
    AllChem.EmbedMolecule(mol, params)

    if AllChem.MMFFOptimizeMolecule(mol, mmffVariant="MMFF94", maxIters=2000) == 1:
        print(f"warning: MMFF94 did not converge for {mol_id!r}", file=sys.stderr)

    mol_path = OUT_DIR / f"{mol_id}.mol"
    Chem.MolToMolFile(mol, str(mol_path))

    mol2_path = OUT_DIR / f"{mol_id}.mol2"
    subprocess.run(["obabel", str(mol_path), "-O", str(mol2_path)],
                   check=True, capture_output=True)
    mol_path.unlink()

    print(f"{mol_id} -> {mol2_path}")

    outrow = {"mol_id": mol_id, "mol2_path": str(mol2_path), "charge": 0}
    outrows.append(outrow)

pd.DataFrame(outrows).to_csv("organic_phos_mol2.csv", index=False)
