"""What each predict model honours from its input file, as one table.

Every model except Boltz-2 reads the same YAML/FASTA through
``tt_bio.main._read_bio_chains``, and that reader accepts more than any single model can
use: ligand and nucleic-acid chains, ``modifications:``, ``templates:``,
``constraints:``, ``cyclic: true``, ``properties: affinity``. What a model does with a
key it cannot use was decided in five separate validators, each wired per model, so a
model added to one path and not the others dropped the input and still reported success.
ESMFold2 folded a cocrystal YAML as bare protein that way, and ``cyclic: true`` reached
four models as a linear fold before its guard existed.

So the per-model facts are DATA here (``CAPABILITY``), the mechanism is one function
(``check_capabilities``), and tests/test_input_capabilities.py fails when a shipped model has no
row or a predict path does not call the check. Three verdicts:

* ``HONOURED`` -- the input reaches the model and changes the answer.
* ``REFUSED``  -- dropping it would change the STRUCTURE, so the fold is refused. A clear
  error beats a confidently wrong structure.
* ``NOTED``    -- dropping it only omits an extra output, so the fold runs and says so.

A refusal names the models that do honour the key, derived from this table rather than
written by hand, so the hint cannot go stale when a port gains the feature.
"""
from __future__ import annotations

from pathlib import Path

HONOURED = "honoured"
REFUSED = "refused"
NOTED = "noted"

#: feature -> (how it appears in the input, what dropping it would do to the answer)
FEATURES: dict[str, tuple[str, str]] = {
    "ligand": ("a ligand chain", "the complex would fold without the ligand"),
    "ligand_file": ("a ligand read from a 3D file (`ligand: {file: ...}`, upstream `FILE_`)",
                    "the complex would fold without the ligand"),
    "rna": ("an RNA chain", "the complex would fold without the RNA"),
    "dna": ("a DNA chain", "the complex would fold without the DNA"),
    "protein_free": ("an input with no protein chain",
                     "there is no protein for the model to fold it with"),
    "cyclic": ("`cyclic: true`", "the fold would return a linear structure"),
    "modifications": ("`modifications:`", "the fold would return the unmodified residue"),
    "templates": ("a per-chain `templates:` alignment npz",
                  "the fold would ignore the template you supplied"),
    "template_structure": ("a top-level `templates:` structure file",
                           "the fold would ignore the template you supplied"),
    "bond": ("a `bond` constraint", "the fold would ignore the covalent bond"),
    "polymer_bond": ("a `bond` between two standard polymer residues (a disulfide, a "
                     "crosslink)", "the fold would ignore the covalent bond"),
    "pocket": ("a `pocket`/`contact` constraint",
               "the fold would ignore the binding constraint"),
    "affinity": ("`properties: affinity`", "no affinity value is written"),
    "constraint": ("a `constraint:` block (contact pairs or an epitope for guided sampling)",
                   "the fold would ignore the constraint"),
    "condition": ("a `site` / `contact` / `exclusion` condition (Mol-1-constraint)",
                  "the fold would ignore the binding site you declared"),
}

_ALL_HONOURED = dict.fromkeys(FEATURES, HONOURED)


def _row(**overrides) -> dict[str, str]:
    # `constraint:` is OpenDDE 1.2.0's guided-sampling input; only the OpenDDE rows honour it.
    # A ligand from a 3D file is upstream Protenix / Mol-1's `FILE_` ligand; only the Protenix
    # featurizer reads one (protenix_data._file_to_mol).
    # `site`/`contact`/`exclusion` conditioning is Mol-1-constraint's; only the mol1 row honours it.
    return {**_ALL_HONOURED, "constraint": REFUSED, "ligand_file": REFUSED, "condition": REFUSED,
            **overrides}


#: --model -> feature -> verdict. Every id in ``main.PREDICT_MODELS`` needs a row; the
#: completeness test refuses a new port that does not declare one.
#:
#: Boltz-2 honours the rest of the reader: its own upstream parser (tt_bio/data/parse.py), a
#: constraint embedder for pocket/contact, a template pipeline and an affinity head.
#:
#: ``modifications`` reaches the featurizer on every model. Protenix and OpenDDE tokenize a
#: modified residue per atom from its CCD component (``protenix_data.polymer_chain_features``);
#: the OF3 family passes it as ``non_canonical_residues`` and RF3 as a ``(CCD)`` residue in
#: the sequence, each upstream's own field.
#:
#: ``templates`` takes the same alignment npz on the OF3 family and on protenix-v2 / OpenDDE,
#: whose template embedder used to run on ``dummy_template_features`` whatever the input said.
#: ``template_structure`` is Boltz-2's top-level structure-file form, and it reaches all of
#: them too: ``template_cif`` aligns it into that npz. Boltz-2 is the other way round: its
#: parser reads only the structure file, so a per-chain npz folded bit-identically to no
#: template (1a8q, CA-RMSD 9.19 A either way, 0.29 A with the same template as a cif).
#: Both stay REFUSED on protenix-v1, whose v0.5.0 checkpoint ships an EMPTY template pairformer
#: stack, so upstream returns literal 0 from the template embedder and a template could only
#: be dropped (pinned by tests/test_protenix_template_gate.py), and on ESMFold2, which has no
#: template stack at all. RF3 templates by coordinate: the same alignment puts the template's
#: CA positions on the aligned residues (``rf3.featurize.apply_template_ca``).
CAPABILITY: dict[str, dict[str, str]] = {
    "boltz2": _row(templates=REFUSED),
    # ESMFold2 folds ligands, RNA and DNA and applies `modifications:` (one reader, one
    # fold_complex call). A `bond` is upstream's covalent_bonds, which its pair init reads
    # through token_bonds; `cyclic: true` is the head-to-tail amide on the same route, as on
    # Protenix. It has no template, pocket or affinity path, and its trunk is conditioned on
    # the protein language model, so a complex needs at least one protein.
    "esmfold2": _row(protein_free=REFUSED, templates=REFUSED, template_structure=REFUSED,
                     pocket=REFUSED, affinity=NOTED),
    "esmfold2-fast": _row(protein_free=REFUSED, templates=REFUSED, template_structure=REFUSED,
                          pocket=REFUSED, affinity=NOTED),
    # Protenix honours covalent bonds (token_bonds is the only constraint signal its trunk
    # reads); pocket/contact need a constraint embedder no Protenix checkpoint ships.
    # `cyclic: true` reaches it as the head-to-tail amide bond (main._read_bio_bonds), the
    # route upstream documents; it has no relpos wrap. v1's checkpoint does not close it (WHY).
    "protenix-v1": _row(cyclic=REFUSED, templates=REFUSED, template_structure=REFUSED,
                        pocket=REFUSED, affinity=NOTED, ligand_file=HONOURED),
    "protenix-v2": _row(pocket=REFUSED, affinity=NOTED, ligand_file=HONOURED),
    # mol1 alone reads SITE / CONTACT / EXCLUSION, on the Mol-1-constraint weights (tt_bio/mol1_constraint.py).
    "mol1": _row(pocket=REFUSED, affinity=NOTED, ligand_file=HONOURED, condition=HONOURED),
    # OpenDDE's own `constraint:` (contact pairs, epitope) steers its sampler under
    # --use_tfg_guidance (tt_bio/tfg); Boltz-2's `constraints: pocket/contact` it cannot read.
    "opendde": _row(pocket=REFUSED, affinity=NOTED, constraint=HONOURED),
    "opendde-abag": _row(pocket=REFUSED, affinity=NOTED, constraint=HONOURED),
    # opendde-v2 builds its features through the same protenix_data path, FILE_ ligands included
    # (featurization exact vs the drop, perf/opendde_v2/io_parity.py ligand_file case).
    "opendde-v2": _row(pocket=REFUSED, affinity=NOTED, constraint=HONOURED, ligand_file=HONOURED),
    # Ligands stay refused for OF3-preview2 and honoured for OpenBind, the checkpoint
    # upstream trained for co-folding. Templates are opt-in, in either form; there is no
    # template search. `cyclic: true` is upstream's relpos wrap (cyclic_mask); a `bond`
    # joins the atoms before tokenization, where upstream reads them.
    "openfold3": _row(ligand=REFUSED, polymer_bond=REFUSED, pocket=REFUSED, affinity=NOTED),
    "openbind": _row(polymer_bond=REFUSED, pocket=REFUSED, affinity=NOTED),
    # RF3's YAML door writes upstream's own spec fields: `(CCD)` residues in the sequence and
    # top-level `bonds`. Upstream's cyclic_chains does not close the ring (WHY below).
    "rf3": _row(cyclic=REFUSED, polymer_bond=REFUSED, pocket=REFUSED, affinity=NOTED),
    # BioEmu-2 (Microsoft Research, MIT): all-atom equilibrium ensemble and structure predictor
    # for protein, RNA, DNA, and SMILES ligand systems. No template or affinity head.
    "bioemu2": _row(cyclic=REFUSED, modifications=REFUSED, templates=REFUSED,
                    template_structure=REFUSED, bond=REFUSED, polymer_bond=REFUSED,
                    pocket=REFUSED, affinity=NOTED),
    # AF2-IG is the odd one here and the row says why: its input is a DESIGNED COMPLEX, a
    # structure carrying the target and the binder backbone plus the binder's sequence
    # (tt_bio/af2ig.py), not a chain list. So a boltz2-shaped YAML handed to `--model af2ig`
    # is refused by its own reader before this table is consulted, and every column below is
    # about what the model itself has: one sequence per chain, no alignment, no ligand or
    # nucleic-acid featurizer, no constraint embedder and no affinity head. The template
    # columns are REFUSED rather than honoured on purpose -- AF2-IG does template, on its own
    # initial guess, and a second template supplied as an npz or a cif reaches nothing.
    "af2ig": _row(ligand=REFUSED, rna=REFUSED, dna=REFUSED, protein_free=REFUSED,
                  cyclic=REFUSED, modifications=REFUSED, templates=REFUSED,
                  template_structure=REFUSED, bond=REFUSED, polymer_bond=REFUSED,
                  pocket=REFUSED, affinity=NOTED),
    # `tt-bio affinity --model nesso1`, not predict. It returns a scalar and no coordinates,
    # so nothing it drops can come back as a wrong structure, and the docs tell users to
    # reuse their Boltz-2 affinity yaml, which carries msa:, constraints: and properties:
    # blocks. Refusing those would break the documented path for no safety gain, so
    # everything it cannot read is NOTED. Its own vendored parser is the enforcement point
    # for molecule types and refuses a third entity type by name ("Unsupported entity type
    # 'rna' (only protein, ligand)"), which is why the chain columns here record a verdict
    # this module does not apply itself.
    "nesso1": _row(rna=REFUSED, dna=REFUSED, protein_free=REFUSED, cyclic=NOTED,
                   modifications=NOTED, templates=NOTED, template_structure=NOTED, bond=NOTED,
                   polymer_bond=NOTED, pocket=NOTED),
    # `tt-bio dock --model diffdock`, not predict. DiffDock-L places ONE small molecule in a
    # receptor it treats as rigid, so a second ligand chain, RNA, DNA or a receptor-free
    # input is not something it could place; a modified or non-standard receptor residue
    # reaches only its CA-level receptor graph, and there is no template, affinity or
    # constraint input anywhere in the model.
    "diffdock": _row(rna=REFUSED, dna=REFUSED, protein_free=REFUSED, cyclic=NOTED,
                     modifications=NOTED, templates=REFUSED, template_structure=REFUSED,
                     bond=NOTED, polymer_bond=NOTED, pocket=REFUSED, affinity=NOTED,
                     ligand_file=HONOURED),
    # `tt-bio perturb --model cellgemma`, not predict. CellGemma predicts single-cell
    # transcriptional responses (ranked residual DEGs and optional ExpressionDecoder outputs)
    # from cell-sentence inputs and perturbation prompts, not 3D structure chain YAMLs.
    "cellgemma": dict.fromkeys(FEATURES, REFUSED),
}

#: Molecule-type features: they come from the parsed chain list, not from a yaml key.
CHAIN_FEATURES = frozenset({"ligand", "rna", "dna", "protein_free", "ligand_file"})

#: Models whose molecule types their own reader enforces, so check_capabilities is called
#: with no chain list and the chain columns are a record rather than an enforcement. Only
#: nesso1, whose vendored parser refuses a third entity type by name, af2ig, whose reader
#: takes a structure plus a binder sequence and never sees a chain list at all, and cellgemma,
#: whose perturb CLI reads cell-sentence inputs rather than structure chain YAMLs.
CHAINS_ELSEWHERE = frozenset({"nesso1", "af2ig", "cellgemma"})

#: How a user reaches a model, for the "somewhere else to go" hint. predict is the default.
COMMAND: dict[str, str] = {"nesso1": "tt-bio affinity --model nesso1",
                           "diffdock": "tt-bio dock --model diffdock",
                           "cellgemma": "tt-bio perturb --model cellgemma"}


def how(model: str) -> str:
    """The command form a hint should print for ``model``."""
    return COMMAND.get(model, f"--model {model}")

#: (model, feature) -> the reason this refusal exists, replacing the generic "what a silent
#: drop would do" line where that line would be wrong. OF3-preview2's featurizer WOULD build
#: a ligand, and that is exactly the problem.
WHY: dict[tuple[str, str], str] = {
    ("openfold3", "ligand"): (
        "preview2 was released as a polymer model and was never trained to place a ligand, "
        "so it is polymer-only here; the featurizer would build one and the sampler would "
        "return a status=ok structure anyway"),
    # Both upstream data pipelines drop these bonds before training: OF3's
    # cleanup.remove_intra/inter_chain_poly_links, and atomworks, which adds struct_conn
    # `covale` bonds only ("except for disulfides"). Measured: on RF3 a Cys-Cys bond leaves
    # every feature bit-identical; on OF3 it atomizes both residues into tokens it never saw.
    **{(m, "polymer_bond"): (
        f"{fam} was trained with bonds between two standard residues removed from its data, "
        "so it cannot read one; a bond to a ligand or a modified residue does reach it")
       for m, fam in (("openfold3", "OpenFold3"), ("openbind", "OpenFold3"), ("rf3", "RF3"))},
    # perf/mgx_constraints: cyclic QLEDSEVEAVAKG, 5 samples each, N1-C13 on TT and in the
    # upstream torch reference on CPU (rf3_upstream_ring.py; Protenix v0.5.0 folding the
    # same token_bonds its current inference builds, include_discont_poly_poly_bonds).
    ("rf3", "cyclic"): (
        "RF3's cyclic offset brings the chain ends together but does not form the closing "
        "peptide bond: on a cyclic 13-mer the N-C distance stays 2.4-2.9 A, in upstream RF3 "
        "as here, where a closed amide is 1.33 A"),
    ("protenix-v1", "cyclic"): (
        "the v0.5.0 checkpoint reads the closing bond but does not form it: on a cyclic "
        "13-mer the N-C distance stays 2.1-2.2 A, in upstream Protenix as here, where a "
        "closed amide is 1.33 A; protenix-v2 closes it"),
    ("nesso1", "protein_free"): "it scores a protein-ligand pair",
    ("diffdock", "protein_free"): "it docks a ligand INTO a receptor, so the receptor is "
                                  "the input, not an option",
    ("diffdock", "pocket"): (
        "DiffDock takes a pocket as a centre, `docking: {pocket: [x, y, z], pocket_radius: 5}` "
        "or --pocket x,y,z, not as a contact constraint between chains"),
    **{("diffdock", f): "DiffDock has no template input; it docks into the receptor you give it"
       for f in ("templates", "template_structure")},
    **{("diffdock", f): "DiffDock places one small molecule in a protein receptor; it has no "
       f"featurizer for a {f.upper()} chain" for f in ("rna", "dna")},
    **{("af2ig", f): "AF2-IG re-predicts a designed protein complex from its own coordinates; "
       "it has no featurizer for anything else, and its input is a structure plus the binder "
       "sequence rather than a chain list"
       for f in ("ligand", "rna", "dna", "protein_free", "modifications", "bond",
                 "polymer_bond")},
    ("af2ig", "cyclic"): "AF2-IG folds a linear chain from a backbone it is handed; there is "
                         "no ring encoding in its features",
    ("bioemu2", "cyclic"): "BioEmu-2 has no cyclic peptide ring encoding in its featurizer",
    ("cellgemma", "cyclic"): "CellGemma is a virtual-cell transcriptional perturbation model "
                             "(tt-bio perturb --model cellgemma), not a 3D structure predictor",
    **{("af2ig", f): "AF2-IG already templates on the complex you submit -- that is the "
       "initial guess -- and reads no second template"
       for f in ("templates", "template_structure")},
    ("boltz2", "templates"): "Boltz-2 reads a template as a structure file, a top-level "
        "`templates:` entry with `cif:` and `chain_id:`, not as a per-chain alignment npz",
    **{(m, f): "its v0.5.0 checkpoint ships an empty template stack, so upstream Protenix-v1 "
       "ignores a template too; protenix-v2 is the same model with one"
       for m in ("protenix-v1",) for f in ("templates", "template_structure")},
    **{(m, f): "ESMFold2 has no template input"
       for m in ("esmfold2", "esmfold2-fast") for f in ("templates", "template_structure")},
    **{(m, "protein_free"): "its trunk is conditioned on the ESM protein language model, so a "
       "complex needs at least one protein chain" for m in ("esmfold2", "esmfold2-fast")},
}

#: A route the model offers outside the YAML front door, appended to its refusals.
ELSEWHERE: dict[str, str] = {}


def honoured_by(feature: str) -> tuple[str, ...]:
    """The --model ids that honour ``feature``, read off CAPABILITY so a hint cannot go
    stale when a port gains the feature."""
    return tuple(sorted(m for m, caps in CAPABILITY.items() if caps[feature] == HONOURED))


def _alternatives(feature: str, found, model: str) -> list[str]:
    """Where to send an input ``model`` refuses for ``feature``: the models that honour it and
    refuse nothing else the input carries. An RNA-only input on esmfold2 should hear about the
    models that fold RNA with no protein, not about OpenDDE, which takes no RNA at all. Falls
    back to every model that honours the feature when none takes the whole input."""
    every = [m for m in honoured_by(feature) if m != model]
    whole = [m for m in every if all(CAPABILITY[m][f] != REFUSED for f in found)]
    return whole or every


#: Output/limit flags and the --model ids that actually read each one. A flag a model does
#: not read only omits a file or leaves a default in place, so this warns rather than refuses,
#: the same distinction CAPABILITY draws between REFUSED and NOTED. Kept here next to the
#: capability table because it is the same question -- does the output reflect what I asked
#: for -- and the same failure if it is answered per model in five places.
FLAG_READERS: dict[str, tuple[str, ...]] = {
    # One npz for all of them (tt_bio.confidence_export): PAE everywhere, PDE and contact
    # probabilities where the model has the head.
    "--write_pae": ("boltz2", "protenix-v1", "protenix-v2", "mol1", "opendde", "opendde-abag", "opendde-v2",
                    "esmfold2", "esmfold2-fast", "openfold3", "openbind", "rf3", "af2ig"),
    # Contact probabilities are read from a distogram head; these are the models that run one.
    "--contact_cutoff": ("boltz2", "opendde", "opendde-abag", "opendde-v2", "esmfold2", "esmfold2-fast",
                         "openfold3", "openbind", "rf3", "af2ig"),
    "--write_pde": ("boltz2",),
    "--write_embeddings": ("boltz2",),
    # tt_bio.heads: a user's Python on the trunk outputs. main.predict refuses it elsewhere.
    "--head": ("boltz2", "esmfold2", "esmfold2-fast"),
    # Everything that folds from an alignment. Left at its default the flag does nothing to
    # protenix/opendde/rf3/openfold3/openbind: they fold the resolved alignment whole, and
    # taking boltz2's 8192 default to them would change every fold they already produced. Set
    # explicitly, it caps them -- the a3m at `main.cap_a3m_text` for protenix/opendde/rf3,
    # `make_openfold3_msa_features(max_sequences=)` for the OF3 family.
    "--max_msa_seqs": ("boltz2", "esmfold2", "esmfold2-fast", "openfold3", "openbind",
                       "protenix-v1", "protenix-v2", "mol1", "opendde", "opendde-abag", "opendde-v2", "rf3",
                       "bioemu2"),
    "--diffusion_precision": ("protenix-v1", "protenix-v2", "mol1"),
    # OpenDDE 1.2.0's constraint guidance and its trunk cache (tt_bio/tfg, tt_bio.cache).
    "--use_tfg_guidance": ("opendde", "opendde-abag", "opendde-v2"),
    "--trunk_cache": ("opendde", "opendde-abag", "opendde-v2"),
}

#: (flag, model) -> why that model does not read it, when the generic line is not the reason.
FLAG_WHY: dict[tuple[str, str], str] = {
    **{("--contact_cutoff", m): "tt-bio does not run its distogram head, so its "
                                "_pae.npz has PAE and PDE but no contact_probs"
       for m in ("protenix-v1", "protenix-v2", "mol1")},
    **{("--write_pde", m): "--write_pae already writes PDE into the same npz as the PAE"
       for m in ("protenix-v1", "protenix-v2", "mol1", "opendde", "opendde-abag", "opendde-v2", "esmfold2",
                 "esmfold2-fast", "openfold3", "openbind", "rf3")},
    ("--write_pde", "af2ig"): "AF2 has no PDE head",
    ("--max_msa_seqs", "nesso1"): "it conditions on ESM-2 embeddings, not on an alignment, so "
                                  "there is no depth to cap",
    ("--max_msa_seqs", "af2ig"): "AF2-IG is single-sequence on both chains, so there is no "
                                 "depth to cap",
    **{("--diffusion_precision", m): "only Protenix's diffusion precision is selectable per run"
       for m in CAPABILITY if m not in ("protenix-v1", "protenix-v2", "mol1")},
    **{("--use_tfg_guidance", m): "constraint guidance is wired into OpenDDE's sampler only"
       for m in CAPABILITY if m not in ("opendde", "opendde-abag", "opendde-v2")},
    **{("--trunk_cache", m): "the trunk cache is wired into OpenDDE only"
       for m in CAPABILITY if m not in ("opendde", "opendde-abag", "opendde-v2")},
}


def unread_flags(model: str, given: dict[str, bool]) -> list[str]:
    """Warning lines for the flags in ``given`` that ``model`` does not read.

    ``given`` maps a flag name to whether the user passed it, so a caller hands over its own
    parameters and gets back exactly the notes worth printing.
    """
    out = []
    for flag, readers in FLAG_READERS.items():
        if given.get(flag) and model not in readers:
            why = FLAG_WHY.get((flag, model), f"{model} does not emit it")
            out.append(f"Note: --model {model} ignores {flag}: {why}.")
    return out


def _yaml_doc(path) -> dict:
    if Path(path).suffix.lower() not in (".yml", ".yaml"):
        return {}
    import yaml

    try:
        doc = yaml.safe_load(Path(path).read_text())
    except Exception:
        return {}
    return doc if isinstance(doc, dict) else {}


def _ids(sub: dict) -> list[str]:
    ids = sub.get("id", "?")
    return ([str(x) for x in ids] if isinstance(ids, (list, tuple))
            else str(ids).split(","))


def detect(path, chains=None) -> dict[str, str]:
    """Features actually present in ``path``, as feature -> where it was found.

    ``chains`` is ``_read_bio_chains(path)`` output: molecule types come from it, because a
    FASTA expresses those too, and the keyed features come from the YAML document.
    """
    found: dict[str, str] = {}
    for mt in ("ligand", "rna", "dna"):
        hits = [cid for cid, _s, _sp, m, _mo in (chains or []) if m == mt]
        if hits:
            found[mt] = "chain(s) " + ", ".join(hits)
    files = [cid for cid, s, _sp, m, _mo in (chains or []) if m == "ligand" and str(s).startswith("FILE_")]
    if files:
        found["ligand_file"] = "chain(s) " + ", ".join(files)
    if chains and not any(m == "protein" for _c, _s, _sp, m, _mo in chains):
        found["protein_free"] = "chain(s) " + ", ".join(c for c, *_r in chains)
    doc = _yaml_doc(path)
    per_chain: dict[str, list[str]] = {"cyclic": [], "modifications": [], "templates": []}
    for entry in doc.get("sequences") or []:
        if not isinstance(entry, dict):
            continue
        for sub in entry.values():
            if not isinstance(sub, dict):
                continue
            for feature in per_chain:
                if sub.get(feature):
                    per_chain[feature] += _ids(sub)
    # A top-level `templates:` block is the same template given as a structure file
    # (tt_bio/template_cif.py turns it into the per-chain alignment).
    tops = []
    for t in doc.get("templates") or []:
        if isinstance(t, dict):
            ids = t.get("chain_id")
            tops += ([str(x) for x in ids] if isinstance(ids, list)
                     else [str(ids) if ids is not None else "all"])
    per_chain["template_structure"] = tops
    for feature, hits in per_chain.items():
        if hits:
            found[feature] = "chain(s) " + ", ".join(hits)
    # A bond endpoint on a ligand or a modified residue makes that residue atomized upstream;
    # two standard residues (a disulfide) are the separate `polymer_bond` case.
    standard = {cid: (mt, {m["position"] for m in (mods or [])})
                for cid, _s, _sp, mt, mods in (chains or [])}

    def on_standard(atom):
        mt, modded = standard.get(str(atom[0]), ("ligand", ()))
        return mt != "ligand" and atom[1] not in modded

    for c in doc.get("constraints") or []:
        if not isinstance(c, dict):
            continue
        if "bond" in c:
            found.setdefault("bond", "constraints")
            b = c["bond"] if isinstance(c["bond"], dict) else {}
            ends = [b.get("atom1"), b.get("atom2")]
            if all(isinstance(a, (list, tuple)) and len(a) == 3 and on_standard(a) for a in ends):
                found.setdefault("polymer_bond", "constraints: " + " - ".join(
                    "/".join(str(x) for x in a) for a in ends))
        elif _is_condition(c):
            found.setdefault("condition", "constraints: " + ", ".join(sorted(c)))
        elif "pocket" in c or "contact" in c:
            found.setdefault("pocket", "constraints")
    if doc.get("constraint"):
        found["constraint"] = "constraint"
    binders = [str(pr["affinity"].get("binder")) for pr in (doc.get("properties") or [])
               if isinstance(pr, dict) and isinstance(pr.get("affinity"), dict)]
    if binders:
        found["affinity"] = "binder " + ", ".join(binders)
    return found


def _click_note(msg: str) -> None:
    import click

    click.secho(msg, fg="yellow")


def check_chain_ids(chains, model: str, output_format: str | None = None) -> None:
    """Refuse a chain id that ``model`` or the output format cannot carry, before the fold.

    RF3 writes the ids into an mmCIF line unquoted, so whitespace in one fails its parser.
    A PDB names a chain with one character; longer ids are relabelled at write time
    (``tt_bio.data.pdb.chain_map``), which runs out past 62 chains. Raises ValueError.
    """
    ids = [cid for cid, *_r in chains or []]
    spaced = [cid for cid in ids if any(ch.isspace() for ch in cid)]
    if model == "rf3" and spaced:
        raise ValueError(f"{how(model)} cannot take whitespace in a chain id "
                         f"({', '.join(map(repr, spaced))}); rename the chain.")
    if output_format == "pdb":
        from tt_bio.data.pdb import chain_map

        chain_map(ids)


def _is_condition(item: dict) -> bool:
    """A Mol-1-constraint condition rather than a Boltz pocket/contact: `site`, `exclusion`, or a `contact`
    given as `pairs` / `token_pairs` (a Boltz contact names token1 / token2). Mirrors main._is_mol1_condition."""
    if "site" in item or "exclusion" in item:
        return True
    c = item.get("contact")
    return isinstance(c, dict) and bool({"pairs", "token_pairs"} & set(c))


def check_capabilities(path, chains, model: str, echo=_click_note,
                       output_format: str | None = None) -> dict[str, str]:
    """Refuse the structure-changing input ``model`` cannot honour; note the rest.

    Raises RuntimeError naming every refused feature at once, so a user fixing one key does
    not have to run again to find the next, and calls ``echo`` once per NOTED feature.
    Returns the detected features. An unknown model raises KeyError, which is the point: a
    new port has to declare its row. Chain ids go through ``check_chain_ids`` first.
    """
    caps = CAPABILITY[model]
    check_chain_ids(chains, model, output_format)
    found = detect(path, chains)
    refused = [f for f in FEATURES if f in found and caps[f] == REFUSED]
    if refused:
        lines = []
        for f in refused:
            label, generic = FEATURES[f]
            others = ", ".join(how(m) for m in _alternatives(f, found, model))
            lines.append(f"  - {label} ({found[f]}): {WHY.get((model, f), generic)}."
                         + (f" Honoured by: {others}." if others else ""))
        tail = ELSEWHERE.get(model)
        raise RuntimeError(
            f"{how(model)} cannot honour {len(refused)} part(s) of "
            f"{Path(path).name}:\n" + "\n".join(lines) + (f"\n{tail}" if tail else ""))
    if echo is not None:
        for f in FEATURES:
            if f in found and caps[f] == NOTED:
                label, effect = FEATURES[f]
                others = ", ".join(how(m) for m in _alternatives(f, found, model))
                echo(f"Note: {how(model)} ignores {label} ({found[f]} in "
                     f"{Path(path).name}): {effect}."
                     + (f" Use {others} for it." if others else ""))
    return found


#: Column order and heading for the published matrix, so docs/model-capabilities.md and this
#: table can never disagree about what a column means.
DOC_COLUMNS: tuple[tuple[str, str], ...] = (
    ("ligand", "ligand"),
    ("ligand_file", "ligand file"),
    ("rna", "RNA"),
    ("dna", "DNA"),
    ("protein_free", "no protein chain"),
    ("cyclic", "cyclic"),
    ("modifications", "modifications"),
    ("templates", "template npz"),
    ("template_structure", "template cif"),
    ("bond", "bond constraint"),
    ("polymer_bond", "residue-residue bond"),
    ("pocket", "pocket/contact"),
    ("affinity", "affinity"),
    ("constraint", "guided constraint"),
    ("condition", "site/contact/exclusion"),
)

_MARK = {HONOURED: "yes", REFUSED: "refused", NOTED: "ignored, warns"}


def markdown_table() -> str:
    """The capability matrix as the markdown block docs/model-capabilities.md carries.

    Rendered from CAPABILITY, checked against the committed doc by
    tests/test_capabilities_doc.py, and printed by ``python3 -m tt_bio.capabilities`` so
    updating the doc after a table change is one command.
    """
    from tt_bio.main import PREDICT_MODELS

    head = "| model | " + " | ".join(h for _f, h in DOC_COLUMNS) + " |"
    rule = "|" + "---|" * (len(DOC_COLUMNS) + 1)
    rows = ["| `" + m + "` | " + " | ".join(_MARK[CAPABILITY[m][f]] for f, _h in DOC_COLUMNS)
            + " |" for m in PREDICT_MODELS]
    return "\n".join([head, rule, *rows])


if __name__ == "__main__":
    print(markdown_table())
