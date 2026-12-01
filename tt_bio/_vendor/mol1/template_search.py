# Vendored from Mol-1 (https://github.com/molence/Mol-1) @ e6e64866ee89640a91cef7ee777a85f1d8be03bb, Apache-2.0.
# Copyright 2024 ByteDance and/or its affiliates; modifications Copyright 2026 Molence Bio.
# Regenerate with scripts/mol1_io/vendor_templates.py; do not edit by hand.
# Copyright 2024 ByteDance and/or its affiliates.
# Modifications Copyright 2026 Molence Bio
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# This file has been modified by Molence Bio
# Based on Protenix: https://github.com/bytedance/Protenix
# Upstream revision: bd54a05d047b8925a241056f36d619700604068a
# Upstream file: runner/template_search.py

import hashlib
import os
import pathlib
import shutil
import time
from pathlib import Path
from typing import Any, Optional

from .sources import missing_reference_data
from .search import HmmsearchConfig, run_hmmsearch_with_a3m
from .helpers import get_logger

logger = get_logger(__name__)


def ensure_ends_with_newline(s: str) -> str:
    """
    Ensure the string ends with a newline character.

    Args:
        s: The input string.

    Returns:
        The string with a trailing newline if it wasn't empty.
    """
    if not s.endswith("\n") and (len(s) > 0):
        s += "\n"
    return s


def run_template_search(
    msa_for_template_search_dir: Optional[str] = None,
    msa_for_template_search_name: Optional[str] = None,
    hmmsearch_binary_path: Optional[str] = None,
    msa_for_template_search_paths: Optional[list[str]] = None,
    output_path: Optional[str] = None,
    hmmbuild_binary_path: Optional[str] = None,
    seqres_database_path: Optional[str] = None,
) -> None:
    """
    Run template search using hmmsearch with a3m files.

    Args:
        msa_for_template_search_dir: Directory containing MSA files.
            Templates will be saved in the same directory.
        msa_for_template_search_name: Comma-separated names of MSA files to search.
        msa_for_template_search_paths: Exact MSA paths; when given, file names need not follow the
            pairing/non_pairing convention (OpenDDE-v2 upstream, runner/template_search.py).
        output_path: Where the hits go; default hmmsearch.a3m in msa_for_template_search_dir.
        hmmsearch_binary_path: Path to hmmsearch binary.
        hmmbuild_binary_path: Path to hmmbuild binary.
        seqres_database_path: Path to sequence database.
    """
    # msa_for_template_search_dir contains the paired/unpaired MSA files, used for template search
    assert msa_for_template_search_dir is not None, "input msa dir should not be None"

    if msa_for_template_search_paths is None:
        # msa_for_template_search_name is the name of MSA files to search, e.g. pairing,non_pairing
        assert msa_for_template_search_name is not None, "input msa name should not be None"
        msa_paths = [os.path.join(msa_for_template_search_dir, f"{name}.a3m")
                     for name in msa_for_template_search_name.split(",")]
    else:
        msa_paths = list(dict.fromkeys(os.fspath(p) for p in msa_for_template_search_paths))
        if not msa_paths:
            raise ValueError("At least one MSA path is required for template search.")
        missing = [p for p in msa_paths if not os.path.isfile(p)]
        if missing:
            raise FileNotFoundError("Template-search MSA files do not exist: " + ", ".join(missing))

    if hmmsearch_binary_path is None:
        hmmsearch_binary_path = shutil.which("hmmsearch")
        if hmmsearch_binary_path is None:
            raise AssertionError(
                "hmmsearch binary path should not be None. You can install "
                "hmmer using: apt install hmmer or conda install -c bioconda hmmer"
            )
    else:
        if not os.path.exists(hmmsearch_binary_path):
            raise AssertionError(
                f"hmmsearch binary path {hmmsearch_binary_path} does not exist"
            )

    if hmmbuild_binary_path is None:
        hmmbuild_binary_path = shutil.which("hmmbuild")
        if hmmbuild_binary_path is None:
            raise AssertionError(
                "hmmbuild binary path should not be None. You can install "
                "hmmer using: apt install hmmer or conda install -c bioconda hmmer"
            )
    else:
        if not os.path.exists(hmmbuild_binary_path):
            raise AssertionError(
                f"hmmbuild binary path {hmmbuild_binary_path} does not exist"
            )

    if seqres_database_path is None:
        _HOME_DIR = pathlib.Path(os.environ.get("MOL_ROOT_DIR", str(Path.home())))
        _SEQRES_DATABASE_PATH = (
            _HOME_DIR / "search_database" / "pdb_seqres_20261001.fasta"
        )
        seqres_database_path = _SEQRES_DATABASE_PATH.as_posix()
    if not os.path.exists(seqres_database_path):
        raise missing_reference_data([seqres_database_path])

    logger.info("Template search start!")
    template_start_time = time.time()
    hmmsearch_config = HmmsearchConfig(
        hmmsearch_binary_path=hmmsearch_binary_path,
        hmmbuild_binary_path=hmmbuild_binary_path,
        filter_f1=0.1,
        filter_f2=0.1,
        filter_f3=0.1,
        e_value=100,
        inc_e=100,
        dom_e=100,
        incdom_e=100,
        alphabet="amino",
    )
    max_a3m_query_sequences = 300
    msa_a3m = ""
    for unpaired_msa_path in msa_paths:
        logger.info(f"msa path: {unpaired_msa_path}")
        if os.path.exists(unpaired_msa_path):
            with open(unpaired_msa_path, "r") as f:
                unpaired_msa_a3m = f.read()
        else:
            unpaired_msa_a3m = ""

        unpaired_msa_a3m = ensure_ends_with_newline(unpaired_msa_a3m)
        msa_a3m = msa_a3m + unpaired_msa_a3m
    msa_a3m = ensure_ends_with_newline(msa_a3m)
    hmmsearch_a3m = run_hmmsearch_with_a3m(
        database_path=seqres_database_path,
        hmmsearch_config=hmmsearch_config,
        max_a3m_query_sequences=max_a3m_query_sequences,
        a3m=msa_a3m,
    )

    if output_path is None:
        output_path = os.path.join(msa_for_template_search_dir, "hmmsearch.a3m")
    with open(output_path, "w") as f:
        f.write(hmmsearch_a3m)
    template_end_time = time.time()
    logger.info(
        f"Template search done!, using {template_end_time - template_start_time}"
    )
    logger.info(f"Template result is saved at: {output_path}")


def update_template_info(
    json_data: list[dict[str, Any]],
    hmmsearch_binary_path: Optional[str] = None,
    hmmbuild_binary_path: Optional[str] = None,
    seqres_database_path: Optional[str] = None,
) -> bool:
    """
    Update template information in the JSON data.
    If templatesPath is missing, it performs a template search.

    Args:
        json_data (list[dict[str, Any]]): The input JSON data.
        hmmsearch_binary_path (Optional[str]): Path to hmmsearch binary.
        hmmbuild_binary_path (Optional[str]): Path to hmmbuild binary.
        seqres_database_path (Optional[str]): Path to sequence database.

    Returns:
        bool: True if any template information was updated.
    """
    actual_updated = False
    for task_idx, infer_data in enumerate(json_data):
        task_name = infer_data.get("name", f"task_{task_idx}")
        for sequence in infer_data["sequences"]:
            if "proteinChain" in sequence:
                protein_chain = sequence["proteinChain"]
                # Skip if templatesPath already exists and is valid
                if "templatesPath" in protein_chain and os.path.exists(
                    protein_chain["templatesPath"]
                ):
                    continue

                # Search exactly the MSA files the chain names (OpenDDE-v2 upstream): a non-standard
                # name gets its own hmmsearch-<hash>.a3m, and a chain with no MSA file is an error
                # rather than a silently template-free chain.
                msa_paths = list(dict.fromkeys(
                    p for p in (protein_chain.get("pairedMsaPath"), protein_chain.get("unpairedMsaPath"))
                    if p and os.path.isfile(p)))
                if not msa_paths:
                    raise FileNotFoundError(
                        f"Template search for task {task_name!r} needs an existing pairedMsaPath or "
                        "unpairedMsaPath on every protein chain; `tt-bio prep --use_template` searches "
                        "the MSAs first.")
                msa_dir = os.path.dirname(msa_paths[0])
                if {os.path.basename(p) for p in msa_paths} <= {"pairing.a3m", "non_pairing.a3m"}:
                    template_name = "hmmsearch.a3m"
                else:
                    identity = "\0".join(os.path.abspath(p) for p in msa_paths).encode("utf-8")
                    template_name = f"hmmsearch-{hashlib.blake2b(identity, digest_size=8).hexdigest()}.a3m"
                template_path = os.path.join(msa_dir, template_name)
                if not os.path.exists(template_path):
                    logger.info(
                        f"Running template search for task {task_name}, "
                        f"sequence: {protein_chain.get('sequence', '')}"
                    )
                    run_template_search(
                        msa_for_template_search_dir=msa_dir,
                        msa_for_template_search_paths=msa_paths,
                        output_path=template_path,
                        hmmsearch_binary_path=hmmsearch_binary_path,
                        hmmbuild_binary_path=hmmbuild_binary_path,
                        seqres_database_path=seqres_database_path,
                    )
                protein_chain["templatesPath"] = template_path
                actual_updated = True
    return actual_updated


if __name__ == "__main__":
    run_template_search(
        msa_for_template_search_dir="examples/5sak/1",
        msa_for_template_search_name="pairing,non_pairing",
    )
