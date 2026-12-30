#!/usr/bin/env python3
"""Tests for book.py's lapse rule: python3 test_book.py"""
import os, sys, tempfile
d = tempfile.mkdtemp()
# book reads its paths at import; set them only for that import so a pytest run does not leak them into test_feed
_env = {k: os.environ.get(k) for k in ("SPD_WINDOWS", "SPD_FEED_JOBS")}
os.environ["SPD_WINDOWS"] = d + "/w.tsv"
os.environ["SPD_FEED_JOBS"] = d + "/jobs"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import book
for k, v in _env.items():
    os.environ.pop(k) if v is None else os.environ.__setitem__(k, v)

B = book.LAPSE_S
row = lambda s, o, cs: (s, s + 6 * 3600, o, set(cs), "")

def fresh():
    for f in (book.F + ".seen", book.F + ".lapsed"):
        if os.path.exists(f):
            os.remove(f)

# first sample restarts the grace: a booking started 4 h ago is not dropped on deploy
fresh(); t0 = 10**9
rows = [row(t0 - 4 * 3600, "a", [1])]
assert book.lapse(rows, t0, busy=lambda: set()) == rows
# idle LAPSE_S after that, sampled every minute: dropped and logged
for t in range(t0 + 60, t0 + B, 60):
    assert book.lapse(rows, t, busy=lambda: set()) == rows, t
assert book.lapse(rows, t0 + B, busy=lambda: set()) == []
assert "lapsed a cards 1" in open(book.F + ".lapsed").read()

# a card busy at a sample keeps the booking; a multi-card booking lives while any card is busy
fresh()
rows = [row(t0, "b", [1, 2])]
for t in range(t0, t0 + 3 * B, 60):
    assert book.lapse(rows, t, busy=lambda: {2} if (t - t0) % 600 == 0 else set()) == rows, t

# a booking that has not started never lapses
fresh()
rows = [row(t0 + 10 * B, "c", [0])]
for t in range(t0, t0 + 3 * B, 60):
    assert book.lapse(rows, t, busy=lambda: set()) == rows

# a dead release leg's booking goes even before its start; a live leg's, a hand-made release hold and other owners stay
rows = [row(t0 + 60, o, [3]) for o in ("release:spd_qb1_card3:11", "release:spd_qb1_card3:12", "release:lead-supervisor-0632", "x:11")]
assert [r[2] for r in book.drop_dead_legs(rows, alive=lambda p: p == 12)] == [r[2] for r in rows[1:]]
assert book.drop_dead_legs([row(t0, "release:spd_qb1_card3:%d" % os.getpid(), [3])])

# busy_now on this host returns a set and never raises
assert isinstance(book.busy_now(), set)
print("ok")

# a held card flock (a gate leg between two device opens) keeps a window from starting on that card; a waiter does not
import fcntl
book.LOCKS, book.PROC_LOCKS = d + "/spd_qbX_*.lock", d + "/locks"
lk = {c: d + "/spd_qbX_chip%d.lock" % c for c in (0, 1)}
for f in lk.values():
    open(f, "w").close()
ino = lambda c: os.stat(lk[c]).st_ino
open(book.PROC_LOCKS, "w").write("1: FLOCK  ADVISORY  WRITE 42 08:02:%d 0 EOF\n1: -> FLOCK  ADVISORY  WRITE 43 08:02:%d 0 EOF\n"
                                 % (ino(0), ino(1)))
assert book.flocked({0, 1}) == {0} and book.flocked({1}) == set()
# against the real /proc/locks: our own flock on chip 1 is seen
book.PROC_LOCKS = "/proc/locks"
with open(lk[1]) as h:
    fcntl.flock(h, fcntl.LOCK_EX)
    assert book.flocked({0, 1}) == {1}
assert book.flocked({0, 1}) == set()
print("ok")

# active: booking owners first, then running feed jobs, then an unbooked held flock or open node
os.makedirs(book.J, exist_ok=True)
book.PROC_LOCKS = d + "/locks"
open(book.PROC_LOCKS, "w").close()
book.LOCKS = d + "/spd_*.lock"
def job(n, card, start=True, end=False):
    sh = book.J + "/" + n + ".sh"
    open(sh, "w").write("true\n"); open(sh + ".card", "w").write("%d" % card); open(sh + ".until", "w").write("%d" % (t0 + 99))
    for x, on in ((".start", start), (".end", end)):
        if on: open(sh + x, "w").close()
job("8-f-ladr2-qb2-opendde_fast_1", 2)
job("waiting", 3, start=False)
job("finished", 3, end=True)
free = lambda: set()
rows = [row(t0 - 60, "gate", [1]), row(t0 + 600, "later", [0])]
assert book.holders(rows, 1, t0, busy=free) == ["gate"]
assert book.holders(rows, 1, t0, x="gate", busy=free) == []
assert book.holders(rows, 2, t0, busy=free) == ["feed:8-f-ladr2-qb2-opendde_fast_1"]
assert book.holders(rows, 3, t0, busy=free) == []            # waiting and ended jobs hold nothing
assert book.holders(rows, 0, t0, busy=free) == []            # a booking that has not started holds nothing
assert book.holders(rows, 0, t0, busy=lambda: {0}) == ["held:unbooked"]
assert book.holders(rows, 1, t0, x="gate", busy=lambda: {1}) == []   # the caller's own booking holds its node
assert book.feed_end({2}) == t0 + 99 and book.feed_end({3}) == 0
lk = d + "/spd_qb2_card3.lock"; open(lk, "w").close()
open(book.PROC_LOCKS, "w").write("1: FLOCK  ADVISORY  WRITE 4242 00:2a:%d 0 EOF\n" % os.stat(lk).st_ino)
assert book.holders(rows, 3, t0, busy=free) == ["held:unbooked"]
open(book.PROC_LOCKS, "w").write("1: -> FLOCK  ADVISORY  WRITE 4242 00:2a:%d 0 EOF\n" % os.stat(lk).st_ino)
assert book.holders(rows, 3, t0, busy=free) == []            # a waiter on the flock holds nothing
print("ok")

# a cardblock or chipN.BAD keeps every booker off the card: add refuses, next is now, active names the marker
import io, contextlib
bd = tempfile.mkdtemp()
book.BLOCKS, book.BAD, book.BOX = bd, bd, "qb2"
os.environ["TT_SYSFS"] = bd + "/nosysfs"            # no sysfs: card i is node i
open(bd + "/cardblock-qb2-3", "w").write("# holder: fault\n")   # 11-12: qb2 chip 3 faulted, a fold booked it anyway
assert book.blocked(3) == "cardblock-qb2-3" and book.blocked(2) is None
open(bd + "/chip1.BAD", "w").write("feed\n")
assert book.blocked(1) == "chip1.BAD"
err, out = io.StringIO(), io.StringIO()
with contextlib.redirect_stderr(err):
    assert book.main(["add", "fold-c3", "3", "3600"]) == 3
assert "card 3 blocked: cardblock-qb2-3" in err.getvalue()
assert not os.path.exists(book.F) or "fold-c3" not in open(book.F).read()
with contextlib.redirect_stdout(out):
    assert book.main(["active", "3"]) == 0 and book.main(["next", "3"]) == 0
assert out.getvalue().split()[0] == "blocked:cardblock-qb2-3" and int(out.getvalue().split()[1]) > 10**9
os.rename(bd + "/cardblock-qb2-3", bd + "/cardblock-qb2-3.cleared-x-verified")   # chip_recover's clear
with contextlib.redirect_stdout(io.StringIO()):
    assert book.main(["add", "fold-c3", "3", "3600"]) == 0
assert "fold-c3" in open(book.F).read()
# a scoped block: `allow: PREFIX` lets that owner book, keeps everyone else off; chipN.BAD is never scoped
open(bd + "/cardblock-qb2-2", "w").write("# holder: chs\n# allow: grade-\n")
assert book.blocked(2) == book.blocked(2, "fold-c2") == "cardblock-qb2-2" and book.blocked(2, "grade-c2") is None
with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
    assert book.main(["add", "fold-c2", "2", "3600"]) == 3 and book.main(["add", "grade-c2", "2", "3600"]) == 0
out = io.StringIO()
with contextlib.redirect_stdout(out):                  # the allowed owner sees its own window through the block
    assert book.main(["active", "2"]) == 0
assert out.getvalue().split() == ["blocked:cardblock-qb2-2", "grade-c2"]
out = io.StringIO()
with contextlib.redirect_stdout(out):
    book.main(["active", "2", "--except", "grade-c2"])
assert "blocked" not in out.getvalue()
assert book.blocked(1, "grade-c1") == "chip1.BAD"
os.environ.pop("TT_SYSFS")
print("blocked ok")

# take keeps queue order: a leg delays the queue by its own length, a long two-card window is never thrown behind the
# shorter one-card bookings queued after it (11-24: first-fit re-placement slid a two-card re-time 16 h)
H, t0 = 3600, 10**9
q = [(t0, t0 + 3 * H, "fair", {0, 1}, ""), (t0 + 3 * H, t0 + 7 * H, "s9c0", {0}, ""), (t0 + 3 * H, t0 + 6 * H, "s9c1", {1}, ""),
     (t0 - H, t0 - 1, "done", {0}, ""), (t0, t0 + 2 * H, "other", {2}, "")]
log = d + "/moved"
out = {r[2]: r for r in book.take(q, "leg", {0}, H // 2, t0, "", log=log)}
assert out["fair"][:2] == (t0 + H // 2, t0 + 3 * H + H // 2), out["fair"]
assert out["s9c0"][0] == out["s9c1"][0] == t0 + 3 * H + H // 2
assert out["done"] == q[3] and out["other"] == q[4] and out["leg"][:2] == (t0, t0 + H // 2)
assert open(log).read().count("moved") == 3
# a second leg on the other card cascades the same way and again keeps fair first
out = {r[2]: r for r in book.take(list(out.values()), "leg2", {1}, H, t0, "", log=log)}
assert out["fair"][0] == t0 + H and out["s9c0"][0] == out["s9c1"][0] == t0 + 4 * H, out
print("ok")

# next --pull: a card that frees early goes to the booking that would fit from now, not to the feed's next job
if os.path.exists(book.F + ".pull"):
    os.remove(book.F + ".pull")
t0 = 10**9; no_feed = lambda cs: 0
win = lambda s, d, o, cs: (s, s + d, o, set(cs), "")
rows = [win(t0 + 4 * 3600, 4800, "abba", [3]), win(t0 + 5400, 18000, "lease", [3])]
assert book.pull(rows, 3, t0, feed_end=no_feed)                 # 80 min fit before the lease at +90 min
assert not book.pull(rows, 2, t0, feed_end=no_feed)             # another card is not held off
assert not book.pull(rows, 3, t0 + 900, feed_end=no_feed)       # 15 min later they no longer fit
assert not book.pull(rows, 3, t0, x="abba", feed_end=no_feed)   # the 5 h lease does not fit before abba
rows = [win(t0 + 4 * 3600, 4800, "two", [0, 3])]
assert not book.pull(rows, 3, t0, feed_end=lambda cs: t0 + 600 if 0 in cs else 0)   # its other card still runs a feed job
assert book.pull(rows, 3, t0, feed_end=no_feed)
# an owner that does not re-run `add` holds the feed off for PULL_S only; one that moved is asked afresh
rows = [win(t0 + 4 * 3600, 600, "static", [1])]
assert book.pull(rows, 1, t0, feed_end=no_feed) and book.pull(rows, 1, t0 + book.PULL_S - 1, feed_end=no_feed)
assert not book.pull(rows, 1, t0 + book.PULL_S, feed_end=no_feed)
assert not book.pull(rows, 1, t0 + 3600, feed_end=no_feed)
rows = [win(t0 + 5 * 3600, 600, "static", [1])]
assert book.pull(rows, 1, t0 + 3600, feed_end=no_feed)
# a booking already started is not a pull: the feed reads it through `next` as before
assert not book.pull([win(t0 - 60, 600, "on", [1])], 1, t0, feed_end=no_feed)
print("ok pull")
# asking about one card keeps what was asked on another
rows = [win(t0 + 4 * 3600, 600, "p", [1]), win(t0 + 4 * 3600, 600, "q", [2])]
assert book.pull(rows, 1, t0, feed_end=no_feed) and book.pull(rows, 2, t0 + 60, feed_end=no_feed)
assert not book.pull(rows, 1, t0 + book.PULL_S, feed_end=no_feed) and book.pull(rows, 2, t0 + book.PULL_S, feed_end=no_feed)
print("ok pull cards")

# fairness (12-30): a booking that release legs pushed back for FAIR_S goes next, once, and never at a release's expense for long
import contextlib, io, json
def cli(now, *a):
    book.time.time = lambda: now
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        rc = book.main(list(a))
    return rc, out.getvalue().split()
_t, _busy = book.time.time, book.busy_now
book.BLOCKS = book.BAD = d
book.LOCKS, book.lapse.__defaults__ = d + "/none_*", (lambda: {0, 1, 2, 3},)
for f in (book.F, book.F + ".first", book.F + ".seen", book.F + ".pull"):
    os.path.exists(f) and os.remove(f)
FT = 2 * 10**9
assert cli(FT, "take", "release:a", "2", "3600")[0] == 0
assert int(cli(FT, "add", "lane", "2,3", "4000")[1][0]) == FT + 3600
t = FT
while t < FT + 3600 + book.FAIR_S - 600:      # leg after leg, each booked before the last ends
    t += 600
    cli(t, "take", "release:a", "2", "3600")
    assert cli(t, "turn", "2")[0] == 0, "not due yet"
t = FT + 3600 + book.FAIR_S
cli(t - 300, "take", "release:a", "2", "600")
assert cli(t, "turn", "2")[0] == book.NOT_YOUR_TURN and cli(t, "turn", "1")[0] == 0
cli(t + 5, "take", "release:b", "3", "900")   # a leg that already held card 3 delays it by its own length only
start = {r[2]: r[0] for r in book.read(t + 5)}["lane"]
assert start == t + 5 + 900, start - t
cli(t + 10, "rm", "release:a"); cli(t + 10, "rm", "release:b")
s, e = map(int, cli(t + 20, "add", "lane", "2,3", "4000")[1])
assert s <= t + 80
assert cli(e - 5, "turn", "3")[0] == book.NOT_YOUR_TURN      # its turn lasts until its end
assert cli(e + 5, "turn", "3")[0] == 0
# after a turn the releases have the card for FAIR_S, whoever else is due
cli(e + 6, "take", "release:c", "2", "600"); cli(e + 6, "add", "lane2", "2", "3000")
h = json.load(open(book.F + ".first")); h["first"]["lane2"] = e - book.FAIR_S; json.dump(h, open(book.F + ".first", "w"))
assert cli(e + 10, "turn", "2")[0] == 0
for k in range(0, book.FAIR_S + 60, 600):
    cli(e + 10 + k, "take", "release:c", "2", "900")
assert cli(e + book.FAIR_S + 60, "turn", "2")[0] == book.NOT_YOUR_TURN
book.time.time = _t
print("ok fair")
