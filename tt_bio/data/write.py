import io
import re
from collections.abc import Iterator
from typing import Optional

import ihm
import modelcif
from modelcif import Assembly, AsymUnit, Entity, System, dumper
from modelcif.model import AbInitioModel, Atom, ModelGroup
from rdkit import Chem
from torch import Tensor

from tt_bio.data import const
from tt_bio.data.pdb import chain_map, remarks
from tt_bio.data.types import Structure

_DIGIT_TRANS = str.maketrans("", "", "0123456789")
_CIF_RESERVED_5 = ("data_", "save_", "loop_", "stop_", "?", ".")


def _cif_str(obj: str) -> str:
    """Exact match for ``ihm.format.CifWriter._repr`` on strings."""
    if (
        obj
        and '"' not in obj
        and "'" not in obj
        and " " not in obj
        and not obj.startswith("_")
        and not obj.startswith("global_")
        and not obj.startswith("[")
        and not obj.startswith("]")
        and obj[:5] not in _CIF_RESERVED_5
    ):
        return obj
    return repr(obj)


def _cif_float(val: float) -> str:
    """Exact match for ``ihm.format.CifWriter._repr`` on floats."""
    if abs(val) < 1e-3 and val != 0.0:
        return "%.3g" % val
    return "%.3f" % val


_ATOM_SITE_HEADER = (
    "#\nloop_\n"
    "_atom_site.group_PDB\n"
    "_atom_site.id\n"
    "_atom_site.type_symbol\n"
    "_atom_site.label_atom_id\n"
    "_atom_site.label_alt_id\n"
    "_atom_site.label_comp_id\n"
    "_atom_site.label_seq_id\n"
    "_atom_site.auth_seq_id\n"
    "_atom_site.pdbx_PDB_ins_code\n"
    "_atom_site.label_asym_id\n"
    "_atom_site.Cartn_x\n"
    "_atom_site.Cartn_y\n"
    "_atom_site.Cartn_z\n"
    "_atom_site.occupancy\n"
    "_atom_site.label_entity_id\n"
    "_atom_site.auth_asym_id\n"
    "_atom_site.auth_comp_id\n"
    "_atom_site.B_iso_or_equiv\n"
    "_atom_site.pdbx_PDB_model_num\n"
)


class _FastModelDumper(modelcif.dumper._ModelDumper):
    """Byte-identical fast ``_atom_site`` writer for ``to_mmcif`` (skips per-atom ``Atom`` + ``_LineWriter``)."""

    def dump_atoms(self, system, writer, add_ihm=True):
        fast = getattr(system, "_tt_bio_fast_atoms", None)
        if fast is None or add_ihm or getattr(writer, "_line_wrap", True):
            return super().dump_atoms(system, writer, add_ihm=add_ihm)
        seen_types = {}
        fh = writer.fh
        wrote = False
        ordinal = 0
        for _group, model in system._all_models():
            model_id = str(model._id)
            lines = fast(model_id, seen_types, ordinal)
            if lines:
                if not wrote:
                    fh.write(_ATOM_SITE_HEADER)
                    wrote = True
                fh.write("".join(lines))
                ordinal += len(lines)
        if wrote:
            fh.write("#\n")
        return seen_types


class _FastModelCIFVariant(modelcif.dumper.ModelCIFVariant):
    _dumpers = [
        _FastModelDumper if d is modelcif.dumper._ModelDumper else d
        for d in modelcif.dumper.ModelCIFVariant._dumpers
    ]


def to_mmcif(
    structure: Structure,
    plddts: Optional[Tensor] = None,
    boltz2: bool = False,
) -> str:  # noqa: C901, PLR0915, PLR0912
    """Write a structure into an MMCIF file.

    Parameters
    ----------
    structure : Structure
        The input structure

    Returns
    -------
    str
        the output MMCIF file

    """
    system = System()

    # Load periodic table for element mapping
    periodic_table = Chem.GetPeriodicTable()

    # Map entities to chain_ids
    entity_to_chains = {}
    entity_to_moltype = {}

    for chain in structure.chains:
        entity_id = chain["entity_id"]
        mol_type = chain["mol_type"]
        entity_to_chains.setdefault(entity_id, []).append(chain)
        entity_to_moltype[entity_id] = mol_type

    # Map entities to sequences
    sequences = {}
    for entity in entity_to_chains:
        # Get the first chain
        chain = entity_to_chains[entity][0]

        # Get the sequence
        res_start = chain["res_idx"]
        res_end = chain["res_idx"] + chain["res_num"]
        residues = structure.residues[res_start:res_end]
        sequence = [str(res["name"]) for res in residues]
        sequences[entity] = sequence

    # Create entity objects
    lig_entity = None
    entities_map = {}
    for entity, sequence in sequences.items():
        mol_type = entity_to_moltype[entity]

        if mol_type == const.chain_type_ids["PROTEIN"]:
            alphabet = ihm.LPeptideAlphabet()
            chem_comp = lambda x: ihm.LPeptideChemComp(id=x, code=x, code_canonical="X")  # noqa: E731
        elif mol_type == const.chain_type_ids["DNA"]:
            alphabet = ihm.DNAAlphabet()
            chem_comp = lambda x: ihm.DNAChemComp(id=x, code=x, code_canonical="N")  # noqa: E731
        elif mol_type == const.chain_type_ids["RNA"]:
            alphabet = ihm.RNAAlphabet()
            chem_comp = lambda x: ihm.RNAChemComp(id=x, code=x, code_canonical="N")  # noqa: E731
        elif len(sequence) > 1:
            alphabet = {}
            chem_comp = lambda x: ihm.SaccharideChemComp(id=x)  # noqa: E731
        else:
            alphabet = {}
            chem_comp = lambda x: ihm.NonPolymerChemComp(id=x)  # noqa: E731

        # Handle smiles
        if len(sequence) == 1 and (sequence[0] == "LIG"):
            if lig_entity is None:
                seq = [chem_comp(sequence[0])]
                lig_entity = Entity(seq)
            model_e = lig_entity
        else:
            seq = [
                alphabet[item] if item in alphabet else chem_comp(item)
                for item in sequence
            ]
            model_e = Entity(seq)

        for chain in entity_to_chains[entity]:
            chain_idx = chain["asym_id"]
            entities_map[chain_idx] = model_e

    # We don't assume that symmetry is perfect, so we dump everything
    # into the asymmetric unit, and produce just a single assembly
    asym_unit_map = {}
    for chain in structure.chains:
        # Define the model assembly
        chain_idx = chain["asym_id"]
        chain_tag = str(chain["name"])
        entity = entities_map[chain_idx]
        if entity.type == "water":
            asym = ihm.WaterAsymUnit(
                entity,
                1,
                details="Model subunit %s" % chain_tag,
                id=chain_tag,
            )
        else:
            asym = AsymUnit(
                entity,
                details="Model subunit %s" % chain_tag,
                id=chain_tag,
            )
        asym_unit_map[chain_idx] = asym
    modeled_assembly = Assembly(asym_unit_map.values(), name="Modeled assembly")

    class _LocalPLDDT(modelcif.qa_metric.Local, modelcif.qa_metric.PLDDT):
        name = "pLDDT"
        software = None
        description = "Predicted lddt"

    class _MyModel(AbInitioModel):
        def get_atoms(self) -> Iterator[Atom]:
            # Index into plddt tensor for current residue.
            res_num = 0
            # Tracks non-ligand plddt tensor indices,
            # Initializing to -1 handles case where ligand is resnum 0
            prev_polymer_resnum = -1
            # Tracks ligand indices.
            ligand_index_offset = 0

            # Add all atom sites.
            for chain in structure.chains:
                # We rename the chains in alphabetical order
                het = chain["mol_type"] == const.chain_type_ids["NONPOLYMER"]
                chain_idx = chain["asym_id"]
                res_start = chain["res_idx"]
                res_end = chain["res_idx"] + chain["res_num"]

                record_type = (
                    "ATOM"
                    if chain["mol_type"] != const.chain_type_ids["NONPOLYMER"]
                    else "HETATM"
                )

                residues = structure.residues[res_start:res_end]
                for residue in residues:
                    res_name = str(residue["name"])
                    atom_start = residue["atom_idx"]
                    atom_end = residue["atom_idx"] + residue["atom_num"]
                    atoms = structure.atoms[atom_start:atom_end]
                    atom_coords = atoms["coords"]
                    for i, atom in enumerate(atoms):
                        # This should not happen on predictions, but just in case.
                        if not atom["is_present"]:
                            continue

                        if boltz2:
                            atom_name = str(atom["name"])
                            atom_key = re.sub(r"\d", "", atom_name)
                            if atom_key in const.ambiguous_atoms:
                                if isinstance(const.ambiguous_atoms[atom_key], str):
                                    element = const.ambiguous_atoms[atom_key]
                                elif res_name in const.ambiguous_atoms[atom_key]:
                                    element = const.ambiguous_atoms[atom_key][res_name]
                                else:
                                    element = const.ambiguous_atoms[atom_key]["*"]
                            else:
                                element = atom_key[0]
                        else:
                            atom_name = atom["name"]
                            atom_name = [chr(c + 32) for c in atom_name if c != 0]
                            atom_name = "".join(atom_name)
                            element = periodic_table.GetElementSymbol(
                                atom["element"].item()
                            )
                        element = element.upper()
                        residue_index = residue["res_idx"] + 1
                        pos = atom_coords[i]

                        if record_type != "HETATM":
                            # The current residue plddt is stored at the res_num index unless a ligand has previouly been added.
                            biso = (
                                100.00
                                if plddts is None
                                else round(
                                    plddts[res_num + ligand_index_offset].item() * 100,
                                    3,
                                )
                            )
                            prev_polymer_resnum = res_num
                        else:
                            # If not a polymer resnum, we can get index into plddts by adding offset relative to previous polymer resnum.
                            ligand_index_offset += 1
                            biso = (
                                100.00
                                if plddts is None
                                else round(
                                    plddts[
                                        prev_polymer_resnum + ligand_index_offset
                                    ].item()
                                    * 100,
                                    3,
                                )
                            )

                        yield Atom(
                            asym_unit=asym_unit_map[chain_idx],
                            type_symbol=element,
                            seq_id=residue_index,
                            atom_id=atom_name,
                            x=f"{pos[0]:.5f}",
                            y=f"{pos[1]:.5f}",
                            z=f"{pos[2]:.5f}",
                            het=het,
                            biso=biso,
                            occupancy=1,
                        )

                    if record_type != "HETATM":
                        res_num += 1

        def add_plddt(self, plddts):
            res_num = 0
            prev_polymer_resnum = (
                -1
            )  # -1 handles case where ligand is the first residue
            ligand_index_offset = 0
            for chain in structure.chains:
                chain_idx = chain["asym_id"]
                res_start = chain["res_idx"]
                res_end = chain["res_idx"] + chain["res_num"]
                residues = structure.residues[res_start:res_end]

                record_type = (
                    "ATOM"
                    if chain["mol_type"] != const.chain_type_ids["NONPOLYMER"]
                    else "HETATM"
                )

                # We rename the chains in alphabetical order
                for residue in residues:
                    residue_idx = residue["res_idx"] + 1

                    atom_start = residue["atom_idx"]
                    atom_end = residue["atom_idx"] + residue["atom_num"]

                    if record_type != "HETATM":
                        # The current residue plddt is stored at the res_num index unless a ligand has previouly been added.
                        self.qa_metrics.append(
                            _LocalPLDDT(
                                asym_unit_map[chain_idx].residue(residue_idx),
                                round(
                                    plddts[res_num + ligand_index_offset].item() * 100,
                                    3,
                                ),
                            )
                        )
                        prev_polymer_resnum = res_num
                    else:
                        # If not a polymer resnum, we can get index into plddts by adding offset relative to previous polymer resnum.
                        self.qa_metrics.append(
                            _LocalPLDDT(
                                asym_unit_map[chain_idx].residue(residue_idx),
                                round(
                                    plddts[
                                        prev_polymer_resnum
                                        + ligand_index_offset
                                        + 1 : prev_polymer_resnum
                                        + ligand_index_offset
                                        + residue["atom_num"]
                                        + 1
                                    ]
                                    .mean()
                                    .item()
                                    * 100,
                                    2,
                                ),
                            )
                        )
                        ligand_index_offset += residue["atom_num"]

                    if record_type != "HETATM":
                        res_num += 1

    # Add the model and modeling protocol to the file and write them out:
    plddt_vals = plddts.tolist() if plddts is not None else None
    model = _MyModel(assembly=modeled_assembly, name="Model")
    if plddts is not None:
        model.add_plddt(plddts)

    def _fast_atoms(model_id: str, seen_types: dict, ordinal_start: int) -> list[str]:
        all_atoms = structure.atoms
        all_coords = all_atoms["coords"].tolist()
        all_present = all_atoms["is_present"].tolist()
        all_names = all_atoms["name"].tolist()
        all_elems = None if boltz2 else all_atoms["element"].tolist()
        ambig = const.ambiguous_atoms
        nonpoly_id = const.chain_type_ids["NONPOLYMER"]

        lines: list[str] = []
        append = lines.append
        ordinal = ordinal_start
        res_num = 0
        prev_polymer_resnum = -1
        ligand_index_offset = 0

        for chain in structure.chains:
            is_het = chain["mol_type"] == nonpoly_id
            group_pdb = "HETATM" if is_het else "ATOM"
            chain_idx = chain["asym_id"]
            asym = asym_unit_map[chain_idx]
            asym_id_s = _cif_str(asym._id)
            entity_id_s = str(asym.entity._id)
            strand_id_s = _cif_str(asym.strand_id)
            is_poly = asym.entity.is_polymeric()
            asym_seq = asym.sequence

            res_start = int(chain["res_idx"])
            res_end = res_start + int(chain["res_num"])
            residues = structure.residues[res_start:res_end]
            for residue in residues:
                res_name = str(residue["name"])
                residue_index = int(residue["res_idx"]) + 1
                comp_id_s = _cif_str(asym_seq[residue_index - 1].id)
                label_seq_s = str(residue_index) if is_poly else "."
                auth_seq_id, ins = asym._get_auth_seq_id_ins_code(residue_index)
                auth_seq_s = str(auth_seq_id)
                ins_s = _cif_str(ins) if ins else "?"

                atom_start = int(residue["atom_idx"])
                atom_end = atom_start + int(residue["atom_num"])

                if not is_het:
                    biso_s = (
                        "100.000"
                        if plddt_vals is None
                        else _cif_float(round(plddt_vals[res_num + ligand_index_offset] * 100, 3))
                    )
                    prev_polymer_resnum = res_num

                for idx in range(atom_start, atom_end):
                    if not all_present[idx]:
                        continue
                    if boltz2:
                        atom_name = str(all_names[idx])
                        atom_key = atom_name.translate(_DIGIT_TRANS)
                        if atom_key in ambig:
                            entry = ambig[atom_key]
                            if isinstance(entry, str):
                                element = entry
                            elif res_name in entry:
                                element = entry[res_name]
                            else:
                                element = entry["*"]
                        else:
                            element = atom_key[0]
                    else:
                        raw_name = all_names[idx]
                        atom_name = "".join(chr(c + 32) for c in raw_name if c != 0)
                        element = periodic_table.GetElementSymbol(int(all_elems[idx]))
                    element = element.upper()
                    seen_types[element] = None

                    if is_het:
                        ligand_index_offset += 1
                        biso_s = (
                            "100.000"
                            if plddt_vals is None
                            else _cif_float(round(plddt_vals[prev_polymer_resnum + ligand_index_offset] * 100, 3))
                        )

                    pos = all_coords[idx]
                    ordinal += 1
                    append(
                        f"{group_pdb} {ordinal} {element} {_cif_str(atom_name)} . "
                        f"{comp_id_s} {label_seq_s} {auth_seq_s} {ins_s} {asym_id_s} "
                        f"{pos[0]:.5f} {pos[1]:.5f} {pos[2]:.5f} 1 {entity_id_s} "
                        f"{strand_id_s} {comp_id_s} {biso_s} {model_id}\n"
                    )

                if not is_het:
                    res_num += 1
        return lines

    model_group = ModelGroup([model], name="All models")
    system.model_groups.append(model_group)
    system._tt_bio_fast_atoms = _fast_atoms
    ihm.dumper.set_line_wrap(False)

    fh = io.StringIO()
    dumper.write(fh, [system], variant=_FastModelCIFVariant, check=False)
    return fh.getvalue()






def to_pdb(
    structure: Structure,
    plddts: Optional[Tensor] = None,
    boltz2: bool = False,
) -> str:  # noqa: PLR0915
    """Write a structure into a PDB file.

    Parameters
    ----------
    structure : Structure
        The input structure

    Returns
    -------
    str
        the output PDB file

    """
    pdb_lines = []

    atom_index = 1
    atom_reindex_ter = []

    # The chain column is one character wide and this writer used to drop the structure's own
    # name into it with `{chain_tag:>1}`, which pads but never truncates: a chain named
    # `sample_03` (a bare FASTA header id) shifted every column after it and the file was
    # silently wrong. Relabel first; single-character names map to themselves, so an already
    # legal structure is byte-identical.
    chain_ids = chain_map(str(chain["name"]) for chain in structure.chains)
    shortened_res_names: dict[str, str] = {}

    # Load periodic table for element mapping
    periodic_table = Chem.GetPeriodicTable()

    # Index into plddt tensor for current residue.
    res_num = 0
    # Tracks non-ligand plddt tensor indices,
    # Initializing to -1 handles case where ligand is resnum 0
    prev_polymer_resnum = -1
    # Tracks ligand indices.
    ligand_index_offset = 0

    # Add all atom sites.
    for chain in structure.chains:
        chain_idx = chain["asym_id"]
        chain_tag = chain_ids.get(str(chain["name"]), str(chain["name"]))

        res_start = chain["res_idx"]
        res_end = chain["res_idx"] + chain["res_num"]

        # A non-polymer residue is written "LIG" whatever its code, so only a polymer's
        # truncation is recoverable and only that one is worth a remark.
        is_polymer = chain["mol_type"] != const.chain_type_ids["NONPOLYMER"]

        residues = structure.residues[res_start:res_end]
        for residue in residues:
            res_name = str(residue["name"])
            if is_polymer and len(res_name) > 3:  # noqa: PLR2004 -- resName column is 3 wide
                shortened_res_names[res_name] = res_name[:3]
            atom_start = residue["atom_idx"]
            atom_end = residue["atom_idx"] + residue["atom_num"]
            atoms = structure.atoms[atom_start:atom_end]
            atom_coords = atoms["coords"]
            for i, atom in enumerate(atoms):
                # This should not happen on predictions, but just in case.
                if not atom["is_present"]:
                    continue

                record_type = (
                    "ATOM"
                    if chain["mol_type"] != const.chain_type_ids["NONPOLYMER"]
                    else "HETATM"
                )
                name = str(atom["name"])
                if boltz2:
                    atom_name = str(atom["name"])
                    atom_key = re.sub(r"\d", "", atom_name)
                    if atom_key in const.ambiguous_atoms:
                        if isinstance(const.ambiguous_atoms[atom_key], str):
                            element = const.ambiguous_atoms[atom_key]
                        elif res_name in const.ambiguous_atoms[atom_key]:
                            element = const.ambiguous_atoms[atom_key][res_name]
                        else:
                            element = const.ambiguous_atoms[atom_key]["*"]
                    else:
                        element = atom_key[0]
                else:
                    atom_name = atom["name"]
                    atom_name = [chr(c + 32) for c in atom_name if c != 0]
                    atom_name = "".join(atom_name)
                    name = atom_name
                    element = periodic_table.GetElementSymbol(atom["element"].item())

                name = name if len(name) == 4 else f" {name}"  # noqa: PLR2004
                alt_loc = ""
                insertion_code = ""
                occupancy = 1.00
                element = element.upper()
                charge = ""
                residue_index = residue["res_idx"] + 1
                pos = atom_coords[i]
                res_name_3 = (
                    "LIG" if record_type == "HETATM" else str(residue["name"][:3])
                )

                if record_type != "HETATM":
                    # The current residue plddt is stored at the res_num index unless a ligand has previouly been added.
                    b_factor = (
                        100.00
                        if plddts is None
                        else round(
                            plddts[res_num + ligand_index_offset].item() * 100, 2
                        )
                    )
                    prev_polymer_resnum = res_num
                else:
                    # If not a polymer resnum, we can get index into plddts by adding offset relative to previous polymer resnum.
                    ligand_index_offset += 1
                    b_factor = (
                        100.00
                        if plddts is None
                        else round(
                            plddts[prev_polymer_resnum + ligand_index_offset].item()
                            * 100,
                            2,
                        )
                    )

                # PDB is a columnar format, every space matters here!
                atom_line = (
                    f"{record_type:<6}{atom_index:>5} {name:<4}{alt_loc:>1}"
                    f"{res_name_3:>3} {chain_tag:>1}"
                    f"{residue_index:>4}{insertion_code:>1}   "
                    f"{pos[0]:>8.3f}{pos[1]:>8.3f}{pos[2]:>8.3f}"
                    f"{occupancy:>6.2f}{b_factor:>6.2f}          "
                    f"{element:>2}{charge:>2}"
                )
                pdb_lines.append(atom_line)
                atom_reindex_ter.append(atom_index)
                atom_index += 1

            if record_type != "HETATM":
                res_num += 1

        should_terminate = chain_idx < (len(structure.chains) - 1)
        if should_terminate:
            # Close the chain.
            chain_end = "TER"
            chain_termination_line = (
                f"{chain_end:<6}{atom_index:>5}      "
                f"{res_name_3:>3} "
                f"{chain_tag:>1}{residue_index:>4}"
            )
            pdb_lines.append(chain_termination_line)
            atom_index += 1

    # Dump CONECT records.
    all_bonds = list(structure.bonds)
    if hasattr(structure, "connections"):
        all_bonds.extend(list(structure.connections))

    for bond in all_bonds:
        atom1 = structure.atoms[bond["atom_1"]]
        atom2 = structure.atoms[bond["atom_2"]]
        if not atom1["is_present"] or not atom2["is_present"]:
            continue
        atom1_idx = atom_reindex_ter[bond["atom_1"]]
        atom2_idx = atom_reindex_ter[bond["atom_2"]]
        conect_line = f"CONECT{atom1_idx:>5}{atom2_idx:>5}"
        pdb_lines.append(conect_line)

    pdb_lines.append("END")
    pdb_lines.append("")
    pdb_lines = remarks(chain_ids, shortened_res_names) + pdb_lines
    pdb_lines = [line.ljust(80) for line in pdb_lines]
    return "\n".join(pdb_lines)
