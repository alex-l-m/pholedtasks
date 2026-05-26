"""Build the dft_pipeline.py manifest for the literature benchmark database.

Filters property_db.csv down to entries whose CSD structure matches the
annotated chemistry. Per ``sn-article.tex`` section "Literature OLED benchmark
database": entries with mismatched molecular connectivity, inconsistent
formulas, missing structures, or missing room-temperature emission wavelengths
are excluded from benchmark analyses. ``property_db.csv`` already drops rows
without a wavelength and without a structure, so we only need to filter on
``formulas_match`` and ``structures_match`` here.

Writes ``lit_input_dir/manifest.csv`` with the columns dft_pipeline.py
expects (``mol_id, mol2_path, formal_charge``) and creates a symlink
``lit_input_dir/mol2 -> <repo>/mol2`` so paths like ``mol2/RIJMAA.mol2``
resolve correctly when the pipeline is invoked with
``--input-dir lit_input_dir``.
"""

from pathlib import Path

import pandas as pd


def main() -> None:
    repo = Path(__file__).resolve().parent
    lit_dir = repo / "lit_input_dir"
    lit_dir.mkdir(exist_ok=True)

    mol2_link = lit_dir / "mol2"
    if mol2_link.is_symlink() or mol2_link.exists():
        mol2_link.unlink()
    mol2_link.symlink_to(repo / "mol2")

    df = pd.read_csv(repo / "property_db.csv")
    keep = df["formulas_match"] & df["structures_match"]
    dropped = (~keep).sum()
    df = df[keep]

    manifest = df[["mol_id", "structure_path", "formal_charge"]].rename(
        columns={"structure_path": "mol2_path", "formal_charge": "charge"}
    )
    out = lit_dir / "manifest.csv"
    manifest.to_csv(out, index=False)
    print(f"wrote {out} ({len(manifest)} molecules, dropped {dropped})")


if __name__ == "__main__":
    main()
