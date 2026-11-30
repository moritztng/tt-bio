"""runtime.serial_host runs its block on one torch thread and hands the pool back after."""
import torch

from tt_bio import runtime


def test_one_thread_inside_and_restored_after(monkeypatch):
    torch.set_num_threads(4)
    with runtime.serial_host():
        assert torch.get_num_threads() == 1
    assert torch.get_num_threads() == 4


def test_restored_when_the_block_raises():
    torch.set_num_threads(4)
    try:
        with runtime.serial_host():
            raise RuntimeError
    except RuntimeError:
        pass
    assert torch.get_num_threads() == 4


def test_the_switch_leaves_the_pool_alone(monkeypatch):
    monkeypatch.setattr(runtime, "SERIAL_HOST", False)
    torch.set_num_threads(4)
    with runtime.serial_host():
        assert torch.get_num_threads() == 4


def test_host_threads_caps_and_never_widens():
    torch.set_num_threads(4)
    with runtime.host_threads(2):
        assert torch.get_num_threads() == 2
    with runtime.host_threads(8):
        assert torch.get_num_threads() == 4
    assert torch.get_num_threads() == 4


def test_card_share_is_the_cpus_over_the_cards(monkeypatch):
    monkeypatch.setattr(runtime.os, "sched_getaffinity", lambda pid: set(range(16)))
    monkeypatch.setattr(runtime.glob, "glob", lambda pattern: ["/dev/tenstorrent/%d" % i for i in range(4)])
    assert runtime.card_share_threads() == 4
    monkeypatch.setattr(runtime.glob, "glob", lambda pattern: [])  # no card: the whole host
    assert runtime.card_share_threads() == 16
