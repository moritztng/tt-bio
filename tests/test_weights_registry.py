"""Regression: a killed download must never be cached as if it were complete.

Every site that resolved a weight file used to gate on ``path.exists()`` alone, so a
download killed mid-flight (worker respawn, watchdog, SIGKILL, network blip) left a
truncated multi-GB file that was then reused forever, surfacing as
``PytorchStreamReader ... failed finding central directory``. pc had a live instance of
this when the registry was written: ``~/.boltz/boltzgen/boltz2_aff.ckpt`` was 1887072256
bytes against the repo's 2061914091.

These tests pin the four properties that make that impossible, and the one property that
makes the fix safe to roll out: an already-populated cache is adopted, never re-fetched.
``perf/weights-unify/repro_poisoning.py`` demonstrates the same five sites against real
artifacts.
"""
from __future__ import annotations

import json
import os
import tarfile
import time
import zipfile
from pathlib import Path

import pytest

from tt_bio import weights


def _zip(path: Path, n: int = 4) -> Path:
    """A valid archive standing in for a .ckpt/.pt (both are zips)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as z:
        for i in range(n):
            z.writestr(f"data/{i}", b"x" * 4096)
    return path


def _truncate(path: Path, frac: float = 0.6) -> Path:
    with open(path, "r+b") as fh:
        fh.truncate(int(path.stat().st_size * frac))
    return path


# --------------------------------------------------------------------------
# The registry is the single source of truth
# --------------------------------------------------------------------------

def test_every_shipped_model_has_artifacts():
    """Anything that needs "every artifact we ship" imports the registry, so a model
    missing from it would silently get no prefetch, no status row and no docs entry.

    The tuples are DISCOVERED, not named. Written against the four that existed then, this
    check was blind to a new CLI verb bringing its own tuple: `tt-bio affinity` added
    AFFINITY_MODELS, so nesso1 shipped with no registry row, no `tt-bio weights` entry and
    no docs row while the check built to make exactly that impossible stayed green. Same
    idiom as scripts/perf_regression.py:_assert_full_model_coverage, which got it right.
    """
    from tt_bio import main as _main

    tuples = {n: getattr(_main, n) for n in dir(_main) if n.endswith("_MODELS")}
    assert len(tuples) >= 5, f"expected main.py's --model tuples, found {sorted(tuples)}"
    for model in sorted(set().union(*tuples.values())):
        assert model in weights.MODEL_ARTIFACTS, f"{model} has no registry row"
        assert weights.artifacts_for(model), model


def test_env_overrides_are_unique_and_complete():
    """Every row takes an override, named mechanically from its key so it cannot drift,
    and the four names that existed before the registry still work."""
    canonical = [a.env for a in weights.ARTIFACTS.values()]
    assert len(canonical) == len(set(canonical))
    legacy = {v for a in weights.ARTIFACTS.values() for v in a.legacy_env}
    assert {"PROTENIX_CKPT", "OF3_CKPT", "RF3_CKPT", "OPENDDE_CKPT"} <= legacy


def test_legacy_override_wins_over_canonical(tmp_path, monkeypatch):
    """A host already exporting $OF3_CKPT must keep working unchanged."""
    ckpt = _zip(tmp_path / "of3.pt")
    monkeypatch.setenv("OF3_CKPT", str(ckpt))
    assert weights.fetch("openfold3") == ckpt


def test_artifacts_for_rejects_unknown_model():
    with pytest.raises(KeyError):
        weights.artifacts_for("no-such-model")


# --------------------------------------------------------------------------
# Integrity: the check that replaces .exists()
# --------------------------------------------------------------------------

def test_intact_rejects_truncated_archives(tmp_path):
    good = _zip(tmp_path / "good.ckpt")
    assert weights.artifact_intact(good)
    assert not weights.artifact_intact(_truncate(_zip(tmp_path / "bad.ckpt")))


def test_intact_rejects_tar_truncated_at_the_end(tmp_path):
    """Reading only the first header would pass a tar cut off at the end, which is
    exactly the shape an interrupted download leaves."""
    src = tmp_path / "src"
    src.mkdir()
    for i in range(20):
        (src / f"f{i}").write_bytes(b"y" * 8192)
    tar = tmp_path / "lib.tar"
    with tarfile.open(tar, "w") as t:
        t.add(src, arcname="lib")
    assert weights.artifact_intact(tar)
    assert not weights.artifact_intact(_truncate(tar, 0.5))


def test_intact_rejects_broken_json(tmp_path):
    (tmp_path / "m.json").write_text('{"a": 1}')
    assert weights.artifact_intact(tmp_path / "m.json")
    (tmp_path / "bad.json").write_text('{"a": ')
    assert not weights.artifact_intact(tmp_path / "bad.json")


# --------------------------------------------------------------------------
# fetch_file: one staged, verified, atomically renamed path for every transport
# --------------------------------------------------------------------------

def _stub_hub(monkeypatch, produce):
    """Replace hf_hub_download with `produce(staging_dir, filename) -> path`."""
    import huggingface_hub

    def fake(repo_id, filename, local_dir, force_download=False, **kw):
        return str(produce(Path(local_dir), filename))

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake)


HUB = "hf://org/repo/w.ckpt"


def test_corrupt_cached_file_is_refetched(tmp_path, monkeypatch):
    dest = _truncate(_zip(tmp_path / "w.ckpt"))
    broken = dest.stat().st_size
    _stub_hub(monkeypatch, lambda d, f: _zip(d / f, n=8))
    out = weights.fetch_file((HUB,), dest)
    assert out == dest
    assert weights.artifact_intact(out) and out.stat().st_size != broken


def test_a_stalled_hub_download_gives_up(tmp_path, monkeypatch):
    """hf_xet ignores the hub's read timeout, so a CDN that sends nothing parked a fold for 30 min.
    The byte watchdog bounds the hub source like every other transport."""
    import threading
    never = threading.Event()
    _stub_hub(monkeypatch, lambda d, f: never.wait())
    monkeypatch.setattr(weights, "NO_START_SECONDS", 1)
    t0 = time.monotonic()
    with pytest.raises(weights.DownloadFailed, match="nothing arrived in 1s"):
        weights.fetch_file((HUB,), tmp_path / "w.ckpt", quiet=True)
    assert time.monotonic() - t0 < 30 and not (tmp_path / "w.ckpt").exists()
    never.set()


def test_intact_cached_file_is_not_refetched(tmp_path, monkeypatch):
    """The property that makes this safe to deploy on hosts holding ~65 GB of weights."""
    dest = _zip(tmp_path / "w.ckpt")
    before = dest.stat().st_mtime_ns
    _stub_hub(monkeypatch, lambda d, f: pytest.fail("re-downloaded an intact artifact"))
    monkeypatch.setattr(weights, "remote_size",
                        lambda *a, **k: pytest.fail("asked the network about a cached file"))
    assert weights.fetch_file((HUB,), dest) == dest
    assert dest.stat().st_mtime_ns == before


def test_truncated_download_never_reaches_the_final_path(tmp_path, monkeypatch):
    """The core guarantee: a bad download raises and leaves the good copy in place."""
    dest = _zip(tmp_path / "w.ckpt")
    keep = dest.read_bytes()
    _stub_hub(monkeypatch, lambda d, f: _truncate(_zip(d / f)))
    with pytest.raises(weights.DownloadFailed, match="truncated"):
        weights.fetch_file((HUB,), dest, force=True)
    assert dest.read_bytes() == keep
    assert not list(tmp_path.glob(".dl-*")), "staging left behind"


def _stub_download(monkeypatch, produce, sizes=None, fail=()):
    """Stand in for the network. ``fail`` sources deliver nothing, as a host that
    cannot be reached from this machine does."""
    monkeypatch.setattr(weights, "remote_size",
                        lambda url, timeout=15.0, deadline=30.0: (sizes or {}).get(url))

    def download(source, dest, *, quiet=False, attempts=None):
        if source in fail:
            if attempts is not None:
                attempts.append((source, "aria2c", "nothing arrived in 60s", 0))
            return False, False
        produce(dest)
        return True, True

    monkeypatch.setattr(weights, "_download_to", download)


def test_url_download_is_staged_then_renamed(tmp_path, monkeypatch):
    dest = tmp_path / "ckpt.pt"
    _stub_download(monkeypatch, lambda d: _zip(d, n=6))
    out = weights.fetch_file(("https://x/ckpt.pt",), dest)
    assert out == dest and weights.artifact_intact(dest)
    assert not list(tmp_path.glob(".*.part")), "staging left behind"


def test_url_size_mismatch_is_rejected(tmp_path, monkeypatch):
    """A zip can be a valid archive and still be the wrong file. Content-Length from
    the source of record catches what the structural check cannot, which is what the
    500 GB MSA tarballs rely on entirely."""
    dest = tmp_path / "db.tar.gz"
    url = "https://x/db.tar.gz"
    _stub_download(monkeypatch, lambda d: d.write_bytes(b"z" * 100) and None,
                   sizes={url: 999})
    with pytest.raises(weights.DownloadFailed, match="server says 999"):
        weights.fetch_file((url,), dest, check_archive=False)
    assert not dest.exists()


# --------------------------------------------------------------------------
# A source that will not serve: bounded, ordered, and loud
# --------------------------------------------------------------------------

def test_a_source_that_delivers_nothing_falls_over_to_the_next_one(tmp_path, monkeypatch):
    """The customer failure, in one test: the first host never sends a byte.

    It has to cost a retry, not the install. Before this, the only source for the
    Protenix checkpoint was a bucket in Beijing and the download waited on it forever."""
    dest = tmp_path / "ckpt.pt"
    dead, alive = "https://dead/ckpt.pt", "https://alive/ckpt.pt"
    _stub_download(monkeypatch, lambda d: _zip(d, n=6), fail=(dead,))
    assert weights.fetch_file((dead, alive), dest) == dest
    assert weights.artifact_intact(dest)


def test_a_hub_source_that_fails_falls_over_to_the_direct_url(tmp_path, monkeypatch):
    """The two transports are one ordered list, so the fallback crosses between them.

    This is the shape `protenix-v1` ships as: the hub copy first, upstream behind it."""
    import huggingface_hub

    dest = tmp_path / "w.ckpt"
    monkeypatch.setattr(huggingface_hub, "hf_hub_download",
                        lambda **kw: (_ for _ in ()).throw(OSError("hub unreachable")))
    monkeypatch.setattr(weights, "remote_size", lambda *a, **k: None)
    monkeypatch.setattr(weights, "_tool_commands",
                        lambda url, d: [("stub", ["cp", str(_zip(tmp_path / "src.ckpt", n=6)),
                                                  str(d)])])
    assert weights.fetch_file((HUB, "https://upstream/w.ckpt"), dest) == dest
    assert weights.artifact_intact(dest)


def test_when_no_source_serves_the_error_names_every_one_of_them(tmp_path, monkeypatch):
    dest = tmp_path / "ckpt.pt"
    urls = ("https://mirror/ckpt.pt", "https://upstream/ckpt.pt")
    _stub_download(monkeypatch, lambda d: None, fail=urls)
    with pytest.raises(weights.DownloadFailed) as e:
        weights.fetch_file(urls, dest)
    for url in urls:
        assert url in str(e.value)
    assert e.value.bytes_received == 0
    assert not dest.exists() and not list(tmp_path.glob(".*.part"))


def test_a_download_that_stops_moving_is_killed(tmp_path, monkeypatch):
    """The bound that actually holds is ours: watch the bytes on disk, not the tool.

    A tool asked to fetch from a host that accepts the connection and sends nothing
    reports nothing and exits never, so the watchdog is what ends it. Driven here with
    a command that simply sleeps, which is indistinguishable from that case on disk."""
    monkeypatch.setattr(weights, "NO_START_SECONDS", 2)
    t0 = time.monotonic()
    good, reason, got, dead = weights._run_tool(
        "sleep", ["sleep", "300"], tmp_path / "ckpt.pt", total=None, quiet=True)
    assert not good and dead and got == 0
    assert "nothing arrived" in reason
    assert time.monotonic() - t0 < 20, "the watchdog did not fire"


def test_no_download_tool_runs_without_a_timeout(tmp_path):
    """--max-tries=0 is aria2's word for "retry forever", and it cost a customer a day.

    Every tool this path can pick must carry a connect timeout and a give-up rule, so
    the assertion is on the commands themselves rather than on one tool."""
    cmds = weights._tool_commands("https://x/ckpt.pt", tmp_path / "ckpt.pt")
    assert cmds, "no download tool found on this host"
    for name, cmd in cmds:
        flat = " ".join(cmd)
        assert "--max-tries=0" not in flat, name
        assert "timeout" in flat or "--speed-time" in flat, name
        assert any(t in flat for t in ("--max-tries=3", "--retry 3", "--tries=3")), name
        if name == "aria2c":
            # The watchdog reads the staging file's size, so nothing may preallocate it.
            assert "--file-allocation=none" in flat


def test_a_wrong_file_is_rejected_by_its_hash(tmp_path, monkeypatch):
    """A mirror can serve the wrong object with a perfectly valid archive in it."""
    dest = tmp_path / "ckpt.pt"
    _stub_download(monkeypatch, lambda d: _zip(d, n=6))
    with pytest.raises(weights.DownloadFailed, match="sha256"):
        weights.fetch_file(("https://x/ckpt.pt",), dest, sha256="00" * 32)
    assert not dest.exists()


def test_protenix_v1_prefers_the_hub_and_keeps_upstream():
    """Order is the fix. Upstream stays: it is where the bytes came from."""
    art = weights.ARTIFACTS["protenix-v1"]
    assert art.sources == (f"hf://{art.repo}/{art.filename}", art.url)
    assert art.repo.startswith("moritztng/")
    assert "volces.com" in art.url
    assert art.sha256 and len(art.sha256) == 64


def test_no_row_names_a_bucket_we_no_longer_publish_to():
    """The interim Protenix mirror lived in a GCS bucket that is now deleted. A row
    still pointing at it would be a source that 404s on every install."""
    for art in weights._ROWS:
        for src in art.sources:
            assert "tt-boltz-artifacts" not in src, art.key


def test_every_row_is_fetchable_by_the_one_path_that_exists():
    """One transport list per row, so `fetch` needs no per-row special case: a `file`
    row has at least one source, and the other three kinds are the hub, a tensor subset of a
    hub repo, and by hand."""
    for art in weights._ROWS:
        assert art.source in ("file", "hf-repo", "hf-tensors", "manual"), art.key
        if art.source == "file":
            assert art.sources, art.key
            assert all(weights.source_host(s) for s in art.sources), art.key
        else:
            assert not art.sources, art.key
        if art.source == "hf-tensors":
            # It is fetched by range request against one pinned shard, so it needs a repo, a
            # pin and something to select; an unpinned one could read a shard that has moved.
            assert art.repo and art.revision and art.tensors, art.key
            assert art.filename, art.key


def test_a_built_derived_output_is_not_re_downloaded(tmp_path, monkeypatch):
    """`tt-bio weights` calls a row with a complete output `present`, so `--download`
    must not then pull the archive again. It used to, for every row whose archive is
    kept: 1.8 GB of CCD library on a host that already had it unpacked."""
    monkeypatch.setattr(weights, "cache_root", lambda root=None: tmp_path)
    monkeypatch.setattr(weights, "fetch_file",
                        lambda *a, **k: pytest.fail("re-downloaded a built output"))
    out = tmp_path / "mols"
    out.mkdir()
    (out / "LIG.pkl").write_bytes(b"x")
    weights._marker(out).write_text("ok\n")
    assert weights.fetch("mols", root=tmp_path) == out


def test_unavailable_weights_say_what_to_do_next(tmp_path):
    """We cannot log in to her machine, so the exception has to carry the next step."""
    art = weights.ARTIFACTS["protenix-v1"]
    failure = weights.DownloadFailed("model_v0.5.0.pt",
                                     [(s, "aria2c", "nothing arrived in 60s", 0)
                                      for s in art.sources])
    msg = str(weights.WeightsUnavailable(art, failure, tmp_path))
    for expected in (art.repo, art.url, art.sha256, art.env,
                     "tt-bio preflight", "Not one byte arrived"):
        assert expected in msg
    assert "hf://" not in msg, "an hf:// source is not a link a person can open"
    assert str(art.dest(tmp_path)) in msg


# --------------------------------------------------------------------------
# Derived directories: the extract-then-discard trap
# --------------------------------------------------------------------------

_EXPECT = ("token_initializer.real_weights.pt", "token_initializer.real_weights.meta.json",
           "diffusion_module.real_weights.pt", "diffusion_module.real_weights.meta.json")
_SPEC = weights.Derived("rfd3/weights", "rfd3", expect=_EXPECT, discard_archive=True)


def _write_outputs(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for name in _EXPECT:
        _zip(out / name) if name.endswith(".pt") else (out / name).write_text('{"n": 1}')


def _stub_produce(monkeypatch, fn):
    monkeypatch.setattr(weights, "_produce",
                        lambda producer, archive, staging, quiet=False, spec=None, root=None: fn(staging))


def test_partial_extraction_is_rebuilt_not_adopted(tmp_path, monkeypatch):
    """The gate used to name one output file: the last and largest one written, so a
    kill during that write left exactly the file it checks, truncated."""
    out = tmp_path / "rfd3" / "weights"
    _write_outputs(out)
    _truncate(out / "diffusion_module.real_weights.pt")
    archive = _zip(tmp_path / "rfd3.ckpt")
    _stub_produce(monkeypatch, _write_outputs)
    result = weights.ensure_derived(archive, _SPEC, root=tmp_path)
    assert all(weights.artifact_intact(result / n) for n in _EXPECT)


def test_archive_is_discarded_only_after_the_output_verifies(tmp_path, monkeypatch):
    """Deleting the checkpoint next to a half-written output is what makes the RFD3
    case permanent rather than merely annoying."""
    archive = _zip(tmp_path / "rfd3.ckpt")
    _stub_produce(monkeypatch, lambda staging: _write_outputs(staging) or
                  _truncate(staging / "diffusion_module.real_weights.pt"))
    with pytest.raises(RuntimeError, match="incomplete"):
        weights.ensure_derived(archive, _SPEC, root=tmp_path)
    assert archive.exists(), "source deleted despite a failed extraction"
    assert not (tmp_path / "rfd3" / "weights").exists()

    _stub_produce(monkeypatch, _write_outputs)
    weights.ensure_derived(archive, _SPEC, root=tmp_path)
    assert not archive.exists(), "source kept after a good extraction"


def test_complete_directory_is_adopted_without_reextracting(tmp_path, monkeypatch):
    """No host may re-download or re-extract what it already has. ~65 GB per host
    times five hosts makes a re-fetch a net loss even when it is technically correct."""
    out = tmp_path / "rfd3" / "weights"
    _write_outputs(out)
    stamps = {p.name: p.stat().st_mtime_ns for p in out.iterdir()}
    archive = tmp_path / "rfd3.ckpt"        # already discarded by an earlier run
    _stub_produce(monkeypatch, lambda staging: pytest.fail("re-extracted a good output"))
    result = weights.ensure_derived(archive, _SPEC, root=tmp_path)
    assert {p.name: p.stat().st_mtime_ns for p in result.iterdir() if p.is_file()} == stamps


def test_tar_extraction_promotes_the_single_top_level_dir(tmp_path, monkeypatch):
    """mols.tar unpacks one top-level mols/, and the staged tree has to be exactly
    what lands at the destination or the rename puts it one level too deep."""
    src = tmp_path / "src" / "mols"
    src.mkdir(parents=True)
    for i in range(30):
        (src / f"m{i}.pkl").write_bytes(b"m")
    tar = tmp_path / "mols.tar"
    with tarfile.open(tar, "w") as t:
        t.add(src, arcname="mols")
    spec = weights.Derived("mols", "tar", min_entries=30)
    out = weights.ensure_derived(tar, spec, root=tmp_path)
    assert out == tmp_path / "mols"
    assert len(list(out.iterdir())) == 30


def test_completion_marker_lives_outside_the_output(tmp_path, monkeypatch):
    """Writing it inside would change the extracted tree; mols/ is globbed by name."""
    archive = _zip(tmp_path / "rfd3.ckpt")
    _stub_produce(monkeypatch, _write_outputs)
    out = weights.ensure_derived(archive, _SPEC, root=tmp_path)
    assert sorted(p.name for p in out.iterdir()) == sorted(_EXPECT)
    assert (out.parent / f".complete-{out.name}").exists()


# --------------------------------------------------------------------------
# Manual rows are verified, never fetched
# --------------------------------------------------------------------------

def test_protenix_v2_is_never_downloaded(tmp_path, monkeypatch):
    """Upstream says the v2 weights may not be redistributed, so nothing fetches them, and
    the refusal says why and what to use instead."""
    monkeypatch.setenv("TT_BIO_CACHE", str(tmp_path))
    for var in weights.ARTIFACTS["protenix-v2"].env_vars:
        monkeypatch.delenv(var, raising=False)
    art = weights.ARTIFACTS["protenix-v2"]
    assert art.source == "manual" and not art.sources
    with pytest.raises(FileNotFoundError) as e:
        weights.fetch("protenix-v2")
    msg = str(e.value)
    assert "does not download it" in msg and "not redistributable" in msg
    assert "protenix-v1" in msg and "huggingface.co" not in msg


def test_protenix_v2_copy_on_disk_still_loads(tmp_path, monkeypatch):
    """A copy already in the cache is left where it is and still resolves."""
    monkeypatch.setenv("TT_BIO_CACHE", str(tmp_path))
    for var in weights.ARTIFACTS["protenix-v2"].env_vars:
        monkeypatch.delenv(var, raising=False)
    ckpt = _zip(tmp_path / "protenix-v2.pt")
    assert weights.fetch("protenix-v2") == ckpt
    assert ckpt.exists()


def test_openfold3_family_downloads_from_upstream():
    """Both parameter sets are Apache-2.0, so they ride the same fetch path as every
    other row, from the consortium's own bucket, to where hand-placed copies already sit."""
    for key in ("openfold3", "openbind"):
        art = weights.ARTIFACTS[key]
        assert art.source == "file" and art.licence.startswith("Apache-2.0"), key
        assert art.sources == (f"{weights.OF3_BASE}/{art.filename}",), key
        assert art.dest() == weights.cache_root() / art.filename, key


def _only_override(monkeypatch, key: str, path: Path) -> None:
    """Point one row at `path` and clear every other override it accepts.

    Setting the canonical var is not enough: `env_vars` lists `legacy_env` first, so a
    stale legacy override in the ambient environment wins and the row silently resolves
    to whatever that names. The release gate's own env.sh exports `OF3_CKPT`, which is
    how a truncated-checkpoint test came to read a real, intact checkpoint and see no
    error at all. Derived from the registry so a new legacy var can't reopen the hole.
    """
    for var in weights.ARTIFACTS[key].env_vars:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv(weights.ARTIFACTS[key].env, str(path))


def test_truncated_manual_checkpoint_is_named_by_tt_bio(tmp_path, monkeypatch):
    """Previously this died inside torch.load with no hint at the cause."""
    ckpt = _truncate(_zip(tmp_path / "protenix-v2.pt"))
    _only_override(monkeypatch, "protenix-v2", ckpt)
    with pytest.raises(RuntimeError, match="truncated or corrupt"):
        weights.fetch("protenix-v2")


# --------------------------------------------------------------------------
# One cache root moves everything
# --------------------------------------------------------------------------

def test_tt_bio_cache_moves_both_halves(monkeypatch, tmp_path):
    monkeypatch.setenv("TT_BIO_CACHE", str(tmp_path))
    for var in ("HF_HUB_CACHE", "HF_HOME"):
        monkeypatch.delenv(var, raising=False)
    assert weights.cache_root() == tmp_path
    assert weights.configure_hf_cache() == tmp_path / "hf"


def test_user_hf_setting_is_never_overridden(monkeypatch, tmp_path):
    monkeypatch.setenv("TT_BIO_CACHE", str(tmp_path))
    monkeypatch.setenv("HF_HOME", "/somewhere/mine")
    assert weights.configure_hf_cache() is None


def test_boltz_cache_keeps_its_historical_reach(monkeypatch, tmp_path):
    """$BOLTZ_CACHE moves the flat half only. Widening it to the hub cache would make
    every host that exports it re-download ~44 GB."""
    monkeypatch.delenv("TT_BIO_CACHE", raising=False)
    monkeypatch.setenv("BOLTZ_CACHE", str(tmp_path))
    for var in ("HF_HUB_CACHE", "HF_HOME"):
        monkeypatch.delenv(var, raising=False)
    assert weights.cache_root() == tmp_path
    assert weights.configure_hf_cache() is None


def test_default_layout_is_unchanged(monkeypatch):
    """The registry adopts today's paths as its defaults; anything else invalidates
    every host's cache."""
    for var in ("TT_BIO_CACHE", "BOLTZ_CACHE"):
        monkeypatch.delenv(var, raising=False)
    root = weights.cache_root()
    assert root == Path.home() / ".boltz"
    assert weights.ARTIFACTS["boltz2-conf"].dest() == root / "boltz2_conf.ckpt"
    assert weights.ARTIFACTS["boltz2-aff"].dest() == root / "boltz2_aff.ckpt"
    assert weights.ARTIFACTS["protenix-v2"].dest() == root / "protenix-v2.pt"
    assert weights.ARTIFACTS["mols"].derived_dest() == root / "mols"
    assert weights.ARTIFACTS["boltzgen-diverse"].dest() == root / "boltzgen/boltzgen1_diverse.ckpt"
    assert weights.ARTIFACTS["rfd3"].derived_dest() == root / "rfd3/weights"
    assert weights.ARTIFACTS["rf3"].dest() == root / "rf3/rf3_foundry_01_24_latest_remapped.ckpt"
    assert weights.ARTIFACTS["openfold3"].filename == "of3-p2-155k.pt"

# ---------------------------------------------------------------------------
# Hub pins: a repo we do not own must never be read at `main`
# ---------------------------------------------------------------------------

def test_third_party_repos_are_revision_pinned():
    """Every hub repo tt-bio does not own is read at a fixed commit.

    2026-09-14: `biohub/ESMFold2` and `biohub/ESMC-6B` were re-published in a new schema
    and JapanFold served nothing but errors for six hours. Both were read at `main`. This
    fails the moment a row goes back to tracking a branch somebody else can push to."""
    unpinned = [(k, a.repo) for k, a in weights.ARTIFACTS.items()
                if a.repo and weights.is_third_party(a.repo) and not a.revision]
    assert not unpinned, f"third-party hub repos read at the default branch: {unpinned}"


def test_pins_are_commits_or_tags_not_branches():
    """`main` in the pin dict would satisfy the row check and pin nothing."""
    branchy = {r: v for r, v in weights.HF_REVISIONS.items()
               if v in ("main", "master", "HEAD")}
    assert not branchy, f"pinned to a moving branch: {branchy}"


def test_rows_on_one_repo_agree_on_the_revision():
    """Two rows of one repo fetching two snapshots is 2.6 GB of duplicate cache and two
    different sets of weights in one process."""
    by_repo: dict[str, set] = {}
    for a in weights.ARTIFACTS.values():
        if a.repo:
            by_repo.setdefault(a.repo, set()).add(a.revision)
    split = {r: v for r, v in by_repo.items() if len(v) > 1}
    assert not split, f"rows disagree about the revision: {split}"


def _fake_hub_module(monkeypatch, **attrs):
    """Stand in for `huggingface_hub`, which weights.py imports inside each function.

    Injected as a module rather than patched onto the real one so these tests run on a
    host that has no hub client installed."""
    import sys
    import types
    mod = types.ModuleType("huggingface_hub")
    for k, v in attrs.items():
        setattr(mod, k, v)
    monkeypatch.setitem(sys.modules, "huggingface_hub", mod)
    return mod


def test_fetch_hf_repo_pins_a_bare_repo_id(monkeypatch):
    """A caller outside the registry (esmc.ESMCLanguageModel.from_pretrained passes a
    bare repo id) is pinned by fetch_hf_repo itself, not by remembering to pass one."""
    seen = {}

    def fake_snapshot_download(repo_id, revision=None, force_download=False, **kw):
        seen["repo"], seen["revision"] = repo_id, revision
        return "/tmp"

    _fake_hub_module(monkeypatch, snapshot_download=fake_snapshot_download)
    weights.fetch_hf_repo("biohub/ESMC-6B")
    assert seen["revision"] == weights.HF_REVISIONS["biohub/ESMC-6B"]

    # Negative control: an unpinned repo still tracks its default branch.
    weights.fetch_hf_repo("moritztng/boltz-2")
    assert seen["revision"] is None

def test_prune_never_deletes_a_pinned_revision(monkeypatch):
    """`--prune` calls "no ref" superseded, which for a pinned repo whose upstream has
    moved is precisely the revision we run on. On the JapanFold Galaxy, the day ESMC-6B
    was re-published, prune would have deleted 26.3 GB including both pins."""
    import types
    pin = weights.HF_REVISIONS["biohub/ESMC-6B"]

    class Rev:
        def __init__(self, h, refs): self.commit_hash, self.refs = h, refs

    class Repo:
        repo_id = "biohub/ESMC-6B"
        revisions = [Rev("7d0f99a8", {"main"}), Rev(pin, set()), Rev("deadbeef", set())]

    deleted = {}

    class Info:
        repos = [Repo()]
        def delete_revisions(self, *hashes):
            deleted["hashes"] = hashes
            return types.SimpleNamespace(expected_freed_size=1)

    _fake_hub_module(monkeypatch, scan_cache_dir=lambda: Info())
    dead, _ = weights.superseded_revisions()
    assert pin not in dead, "prune would delete the revision production runs on"
    assert "deadbeef" in dead, "an unpinned ref-less revision is still reclaimable"


def test_no_hub_download_outside_the_registry_forgets_the_revision():
    """`weights.py` pins for anything that goes through it. A module that calls the hub
    client directly does not, and that is how a repo quietly goes back to `main`.

    Requires a literal `revision=`: a `**kwargs` spread is exactly the call you cannot
    read, so it fails here and the author names the revision. Vendored code is covered
    too: it once was not, and the vendored ESMFold2 `load_ccd` asked for `main` while the
    weights were fetched by commit, so an offline box holding ccd.pkl could not find it."""
    import ast
    root = Path(weights.__file__).parent
    bare = []
    for path in sorted(root.rglob("*.py")):
        if path.name == "weights.py":
            continue
        for node in ast.walk(ast.parse(path.read_text())):
            if not isinstance(node, ast.Call):
                continue
            fn = node.func
            name = fn.attr if isinstance(fn, ast.Attribute) else getattr(fn, "id", None)
            if name in ("hf_hub_download", "snapshot_download") and not any(
                    k.arg == "revision" for k in node.keywords):
                bare.append(f"{path.relative_to(root.parent)}:{node.lineno}")
    assert not bare, f"hub download with no revision, so it reads the default branch: {bare}"


def test_embedding_references_read_the_device_artifact():
    """A parity reference reads the weights through `weights.fetch`, as the device does.

    `scripts/esmc6b_embed_parity.py` called `snapshot_download("biohub/ESMC-6B")` itself,
    which resolves the hub's live `main`. After the 2026-09-14 re-publish that snapshot
    shared no key with the reference module, `load_state_dict(strict=False)` loaded
    nothing, and every 6B parity number scored the device against a random init
    (PCC ~0.00) while the device read the pinned revision."""
    root = Path(__file__).resolve().parents[1]
    files = ["scripts/esmc_embed_parity.py", "scripts/esmc6b_embed_parity.py",
             "scripts/pharma_parity.py", "perf/mgx_embed/accuracy.py"]
    direct = [(f, call) for f in files for call in ("snapshot_download(", "hf_hub_download(")
              if call in (root / f).read_text()]
    assert not direct, f"reference weights fetched around the revision pin: {direct}"


def test_weights_table_and_failure_text_survive_artifacts_with_no_model_name(tmp_path):
    """Mol-1's auxiliary files (constraint checkpoint, CCD components, ...) are loaded
    under no CLI model name, and `tt-bio weights` indexed models[0] on every row: 0.45.0
    died with IndexError on a fresh host before printing the table."""
    from click.testing import CliRunner
    from tt_bio.main import cli

    orphans = [a for a in weights.ARTIFACTS.values() if not a.models]
    assert orphans, "no model-less artifact left; this test no longer covers anything"
    res = CliRunner().invoke(cli, ["weights", "--cache", str(tmp_path)])
    assert res.exit_code == 0, res.output
    assert orphans[0].key in res.output


def test_esmfold2_ccd_is_fetched_by_preflight_and_found_offline(tmp_path, monkeypatch):
    """Both ESMFold2 variants featurize from biohub/ESMFold2's ccd.pkl. Preflight fills the
    hub cache by pinned commit, which writes `snapshots/<sha>/` and no `refs/main`; on a
    box with HF_HUB_OFFLINE=1, `load_ccd` asked for `main` and every fold died in prep with
    "Failed to download CCD pickle file" while the file sat on disk (Tamarind box, 11-24).
    ESMFold2-Fast's own repo has no ccd.pkl, so it also needs a row that fetches it."""
    import huggingface_hub.constants as hfc
    from tt_bio._vendor.esm.models.esmfold2 import conformers

    rev = weights.hf_revision(weights.ESMFOLD2_REPO)
    assert rev, "biohub/ESMFold2 is pinned"
    for model in ("esmfold2", "esmfold2-fast"):
        assert any(a.repo == weights.ESMFOLD2_REPO and a.revision == rev
                   and (not a.allow or "ccd.pkl" in a.allow)
                   for a in weights.artifacts_for(model)), f"preflight {model} skips ccd.pkl"

    # A cache exactly as a pinned snapshot leaves it: the file under the commit, no refs.
    snap = tmp_path / "models--biohub--ESMFold2" / "snapshots" / rev
    snap.mkdir(parents=True)
    (snap / "ccd.pkl").write_bytes(b"stub")
    monkeypatch.setattr(hfc, "HF_HUB_CACHE", str(tmp_path))
    monkeypatch.setattr(hfc, "HF_HUB_OFFLINE", True)
    monkeypatch.setattr(conformers, "CCD_PICKLE_PATH", None)
    monkeypatch.setattr(conformers, "_CCD_MOLECULES", None)
    monkeypatch.setattr("tt_bio.ccd.CcdMols", lambda path: path)

    assert Path(conformers.load_ccd()) == snap / "ccd.pkl"
    monkeypatch.setattr(weights, "configure_hf_cache", lambda *a, **k: None)
    assert weights.cached_path("esmfold2-ccd") == snap / "ccd.pkl"


_ESM2_OFFLINE_CHILD = r"""
import sys
sys.path.insert(0, sys.argv[1])
from tt_bio import nesso1_input, saprot
saprot.load_esm2 = lambda repo, cache_dir=None: None   # the tokenizer is what died on the box
encode = nesso1_input.device_esm(nesso1_input.ESM2_MODEL, None)
print("TOKENIZER_OK")
"""


def test_nesso1_esm2_is_fetched_by_preflight_and_found_offline(tmp_path):
    """`tt-bio affinity` embeds the target with ESM-2 650M through `transformers`, and that
    model had no row: preflight never fetched it, so on a box with HF_HUB_OFFLINE=1 every
    affinity run died loading the tokenizer ("couldn't connect to huggingface.co", Tamarind
    box, 11-24). It now has a pinned row, and the loaders read it at that commit -- a pinned
    snapshot writes no refs/main, so asking for `main` offline would miss it again."""
    pytest.importorskip("transformers")
    import subprocess
    import sys

    from tt_bio import nesso1_input

    repo = weights.ESM2_650M_REPO
    assert nesso1_input.ESM2_MODEL == repo
    rev = weights.hf_revision(repo)
    assert rev, f"{repo} is pinned"
    rows = [a for a in weights.artifacts_for("nesso1") if a.repo == repo]
    assert rows and rows[0].revision == rev, "preflight nesso1 skips ESM-2 650M"
    need = {"config.json", "model.safetensors", "tokenizer_config.json", "vocab.txt",
            "special_tokens_map.json"}
    assert need <= set(rows[0].allow), rows[0].allow

    # The cache exactly as a pinned snapshot leaves it: files under the commit, no refs.
    snap = tmp_path / ("models--" + repo.replace("/", "--")) / "snapshots" / rev
    snap.mkdir(parents=True)
    vocab = ["<cls>", "<pad>", "<eos>", "<unk>", *"LAGVSERTIDPKQNFYMHWCXBUZO.-", "<null_1>", "<mask>"]
    (snap / "vocab.txt").write_text("\n".join(vocab) + "\n")
    (snap / "tokenizer_config.json").write_text('{"model_max_length": 1000000000000000019884624838656, "tokenizer_class": "EsmTokenizer"}')
    (snap / "special_tokens_map.json").write_text('{"cls_token": "<cls>", "eos_token": "<eos>", "mask_token": "<mask>", "pad_token": "<pad>", "unk_token": "<unk>"}')
    (snap / "config.json").write_text('{"model_type": "esm", "architectures": ["EsmForMaskedLM"], "vocab_size": 33, "hidden_size": 64, "num_hidden_layers": 1, "num_attention_heads": 4, "intermediate_size": 128, "pad_token_id": 1, "mask_token_id": 32, "position_embedding_type": "rotary", "token_dropout": true, "emb_layer_norm_before": false}')
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
           "HF_HUB_CACHE": str(tmp_path)}
    env.pop("HF_HOME", None)
    env.pop("TT_BIO_CACHE", None)
    repo_root = str(Path(weights.__file__).parents[1])
    res = subprocess.run([sys.executable, "-c", _ESM2_OFFLINE_CHILD, repo_root], env=env,
                         capture_output=True, text=True, timeout=300)
    assert "TOKENIZER_OK" in res.stdout, res.stderr[-2000:]


def test_hf_repo_partial_snapshot_is_reported_partial(tmp_path, monkeypatch):
    """An interrupted HuggingFace snapshot (missing safetensors shards or far below
    approx_bytes) must report state='partial', never 'present'."""
    snap = tmp_path / "snap"
    snap.mkdir()
    (snap / "model.safetensors.index.json").write_text(
        '{"weight_map": {"a": "model-00001-of-00003.safetensors", "b": "model-00002-of-00003.safetensors"}}'
    )
    (snap / "model-00001-of-00003.safetensors").write_bytes(b"x" * 1024)
    monkeypatch.setattr(weights, "resolve", lambda key, root=None: snap if key == "cellgemma" else None)

    st = weights.status("cellgemma")
    assert st.state == "partial", st
    assert "missing 1/2" in st.extra

    # Even with all indexed shards present, a tiny stub far below approx_bytes is partial.
    (snap / "model-00002-of-00003.safetensors").write_bytes(b"y" * 1024)
    st2 = weights.status("cellgemma")
    assert st2.state == "partial", st2
    assert "incomplete snapshot" in st2.extra


def test_saprot_1_3b_real_snapshot_size_is_not_flagged_incomplete(tmp_path):
    """SaProt 1.3B ships only pytorch_model.bin (~5.20 GB); approx_bytes must match it
    so _hf_snapshot_incomplete does not reject a complete snapshot as partial."""
    art = weights.ARTIFACTS["saprot-1.3b"]
    assert weights._hf_snapshot_incomplete(tmp_path, art, 5_204_102_744) is None
    assert weights._hf_snapshot_incomplete(tmp_path, art, 1024) is not None


def test_opendde_v2_conformers_beside_an_overridden_checkpoint_fetch(tmp_path, monkeypatch):
    # resolve() and the worker read the conformer table beside $TT_BIO_OPENDDE_V2; fetch(), the CLI's
    # pre-check, must accept the same place or a fold is refused before it starts.
    ckpt = tmp_path / "drop" / "opendde_v2.pt"
    ckpt.parent.mkdir()
    for f in (ckpt, ckpt.with_name("ccd_table.npz")):
        with zipfile.ZipFile(f, "w") as z:
            z.writestr("x", "y")
    for v in weights.ARTIFACTS["opendde-v2-ccd"].env_vars:
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setenv("TT_BIO_OPENDDE_V2", str(ckpt))
    assert weights.fetch("opendde-v2-ccd", root=tmp_path / "cache") == ckpt.with_name("ccd_table.npz")
