"""A name read from an input cannot point a load or a write at another directory."""
import pickle
from types import SimpleNamespace

import pytest

from tt_bio.data.mol import load_molecules


@pytest.mark.parametrize("shape", ["../outside", "{tmp}/outside", "a\\b", "a\0b"])
def test_a_path_shaped_molecule_name_is_not_loaded(tmp_path, shape):
    (tmp_path / "lib").mkdir()
    (tmp_path / "outside.pkl").write_bytes(pickle.dumps("marker"))
    with pytest.raises(ValueError, match="Invalid molecule name"):
        load_molecules(str(tmp_path / "lib"), [shape.replace("{tmp}", str(tmp_path))])


def test_library_names_still_load(tmp_path):
    for name in ("ALA", "LIG1", "A1-B_2", "odd name (1)"):
        (tmp_path / f"{name}.pkl").write_bytes(pickle.dumps(name))
        assert load_molecules(str(tmp_path), [name]) == {name: name}


@pytest.mark.parametrize("shape", ["../marker", "{tmp}/marker", "a\\b"])
def test_a_path_shaped_embedding_id_writes_nothing(tmp_path, shape):
    pytest.importorskip("ttnn")
    from tt_bio.esmc import write_npz_many
    out = tmp_path / "out"
    out.mkdir()
    bad = SimpleNamespace(id=shape.replace("{tmp}", str(tmp_path)))
    with pytest.raises(ValueError, match="Invalid sequence id"):
        write_npz_many([SimpleNamespace(id="fine"), bad], out)
    assert sorted(p.name for p in tmp_path.rglob("*")) == ["out"]
