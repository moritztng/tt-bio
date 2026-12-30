#!/usr/bin/env python3
"""The one card arbiter of a QuietBox (qb1, qb2): a booking file that every runner reads.

~/spd/feed/windows.tsv holds one line per booking, "START END OWNER CARDS NOTE" (epochs, cards comma-separated).
Release-gate legs keep absolute priority and book through `take`, so the booker sees them.

    book.py add OWNER CARDS SECONDS [--now] [--note TEXT]   book a window, print "START END"
    book.py take OWNER CARDS SECONDS [--note TEXT]          book from now ahead of everything (a release leg)
    book.py rm OWNER                                        drop OWNER's booking
    book.py next CARD [--except OWNER] [--pull]             earliest start of a booking on CARD not yet over
    book.py active CARD [--except OWNER]                    who holds CARD now (rc 1 if nobody)
    book.py turn CARD                                       may a release leg take CARD now? rc 9: no, a booking is due
    book.py list

`add` replaces OWNER's booking. Without --now it starts at the earliest time all CARDS are clear: after every feed job
running on them (its worst-case end, ~/spd/feed/jobs/<job>.until) and outside every other booking. A taker re-runs `add`
while it waits, so its start moves earlier when the work ahead ends early and never moves later. --now books from now
regardless (a hold, e.g. the gapboard column on its card); a hold that overlaps a window yields to it at its next
boundary. Feed starts a job on a card only if the job's worst-case end comes before the card's next booking.

A started booking lapses after LAPSE_S with none of its cards busy (a /dev/tenstorrent node open), sampled by every
book.py call (feed waiters call `next` once a minute). A gap of more than GAP_S between samples restarts the grace, so
an unsampled hour never drops a booking. Lapses are logged to windows.tsv.lapsed; the owner books again with `add`.
Why: on 10-23 four RFD4 bookings held all of qb2 with one RFD4 process running and 14 feed jobs queued.
A release leg's booking (release:<lock>:<pid>) goes as soon as its process is gone, started or not. Why: on 12-30 two dead
legs' bookings, pushed later by each new leg's `take` and so never started, kept a two-card window on qb1 off idle cards.

Why: on 10-16 the gapboard chain and a cfd3 take both claimed qb1 through renamed `sleep` sentinels; each yielded only
to "real" legs, and three cards sat idle for hours with 21 feed jobs queued.

`add` also never starts a window on a card whose flock (~/spd_<box>_cardN.lock or _chipN.lock) is held: a release-gate
leg holds it for its whole run, including the gaps between device opens where no node is open.
`take` books [now, now + SECONDS) on CARDS and pushes the bookings behind it later in start order, each after every
earlier booking sharing a card, so the queue keeps its order (11-24: first-fit re-placement threw a two-card 3 h window
behind six shorter one-card bookings, one release leg at a time, and it slid 16 h). It logs
"TIME moved OWNER START -> NEW by TAKER" to windows.tsv.moved so the moved row's runner can read where it went.
scripts/flock_first.sh --book calls it once a release leg holds its card flock and drops it (`rm`) when the leg ends.
Why: on 11-03 release legs on qb1 took the card flocks without a booking, so gate5 and msa-shapes found their booked
windows started under a foreign holder, gave them up and rebooked by hand up to 11.5 h later.

Why: on 10-24 the rfd4-bh-scaling chain read qb2 cards 0-1 as free in such a gap and took them, and two ladder legs of
gate a06d92c6d FAILed on DeviceInUseError.

A booking is pushed back at most FAIR_S. Once its first start is that long ago it is due: it goes next on its cards,
`take` places it right behind the leg that is running, and `turn` answers rc 9, on which scripts/flock_first.sh leaves
the card's flock to it. One due booking at a time, none longer than FAIR_MAX_S, and after a turn the releases have the
card for FAIR_S again, so neither side can starve the other. A due booking whose owner does not come lapses as any other.
FLOCK_FIRST_URGENT=1 (a customer hotfix) skips the question.
Why: on 12-30 rfd4bm-k6cz was first in line on qb1 from 02:06Z and one release leg after another moved it for 12 h.

`next CARD --pull` is the feed's question before it starts a job: it answers "now" while a later booking on CARD would
fit from now (every card it names clear for its whole length), so the freed card goes to that booking's owner, who
re-runs `add` within the minute and lands on it. An owner that has not moved PULL_S after the first such answer does
not re-run `add`, and its booking stops holding the feed off (windows.tsv.pull remembers who was asked when).
Why: on 11-28 an 80 min window on qb2 card 3 waited behind a feed job's worst-case end, the job ended early, and the
feed started the next 90 min job at once; four bookings read 5 h late while the feed back-filled the cards they waited
for.

`active` prints the owners of the bookings started on CARD; with none, the feed jobs running on it as feed:<job>; with
neither, held:unbooked if its flock is held or its node open, unless the caller's own booking (--except) covers CARD.
Why: on 11-05 it printed nothing for qb1 cards 1-3 and qb2 cards 1-2 while feed jobs ran on them, so a caller probing
for a free card read busy cards as free.

A blocked card (blocked(): a fleet cardblock ~/.coworker/state/cardblock-<box>-<node> or the feed's ~/spd/locks/chipN.BAD)
takes no new booking: `add` refuses it (rc 3), `next` prints now, `active` prints blocked:<marker>. Recovery uses the same
marker (scripts/chip_recover.py in the coworker repo: a dirty chip, its draining p300 sibling, a fenced slot), so a chip
comes back to every booker at the moment its block is renamed. A cardblock line `allow: PREFIX` scopes the block:
an owner whose name starts with PREFIX (`add OWNER`, `--except OWNER`) books the card as if unblocked, everyone else stays
off. Why: on 11-30 qb1's hold was released to one grade campaign in prose only and its lanes could never book.
`active` still names an allowed owner behind the marker. `take` (a release leg already holding the card flock) only
warns. Why: on 11-15 a fold booked qb2 chip 3 through `add` while cardblock-qb2-3 (fault since 11-12) stood, and hung
30 min; the block was visible only to fleet.sh.
"""
import fcntl
import glob
import json
import os
import re
import socket
import sys
import time

H = os.path.expanduser("~")
F = os.environ.get("SPD_WINDOWS", H + "/spd/feed/windows.tsv")
J = os.environ.get("SPD_FEED_JOBS", H + "/spd/feed/jobs")
NEVER = 9999999999
LAPSE_S = 1800
GAP_S = 300
PULL_S = 180
FAIR_S = 4 * 3600
FAIR_MAX_S = 3 * 3600
NOT_YOUR_TURN = 9  # not 1: a crash of this script exits 1 and must never hold a release
LOCKS = os.environ.get("SPD_CARD_LOCKS", H + "/spd_*.lock")
PROC_LOCKS = os.environ.get("SPD_PROC_LOCKS", "/proc/locks")
BLOCKS = os.environ.get("SPD_CARDBLOCKS", H + "/.coworker/state")
BAD = os.environ.get("SPD_LOCKS", H + "/spd/locks")
BOX = os.environ.get("SPD_BOX") or {"tt-quietbox": "qb1", "tt-quietbox2": "qb2"}.get(socket.gethostname(),
                                                                                     socket.gethostname())


def read(now):
    out = []
    try:
        lines = open(F).read().splitlines()
    except OSError:
        return out
    for line in lines:
        p = line.split("\t")
        if len(p) >= 4 and p[0].isdigit() and p[1].isdigit() and int(p[1]) > now:
            out.append((int(p[0]), int(p[1]), p[2], {int(c) for c in p[3].split(",") if c.isdigit()},
                        p[4] if len(p) > 4 else ""))
    return out


def write(rows):
    t = F + ".tmp"
    with open(t, "w") as f:
        for s, e, o, cs, n in sorted(rows):
            f.write("\t".join(["%d" % s, "%d" % e, o, ",".join(map(str, sorted(cs)))] + ([n] if n else [])) + "\n")
    os.replace(t, F)


def feed_running(cards):
    """{job: worst-case end} of the feed jobs running on `cards`."""
    out = {}
    for sh in glob.glob(J + "/*.sh"):
        try:
            if (int(open(sh + ".card").read()) in cards and os.path.exists(sh + ".start")
                    and not os.path.exists(sh + ".end")):
                out[os.path.basename(sh)[:-3]] = int(open(sh + ".until").read())
        except (OSError, ValueError):
            pass
    return out


def feed_end(cards):
    """Worst-case end of the feed jobs running on `cards`."""
    return max(feed_running(cards).values(), default=0)


def nodes():
    """/dev/tenstorrent node names in feed numbering (sysfs nodes sorted by PCI address): card i is nodes()[i]."""
    sy = os.environ.get("TT_SYSFS", "/sys/class/tenstorrent")
    try:
        return [n for _, n in sorted((os.path.basename(os.path.realpath(d + "/device")), d.rsplit("!", 1)[-1])
                                     for d in glob.glob(sy + "/*"))]
    except OSError:
        return []


def blocked(card, owner=None):
    """Why `card` takes no new work from `owner` (the marker's name), or None. The one availability check of the box."""
    ns = nodes()
    node = ns[card] if card < len(ns) else str(card)
    for f in ("%s/cardblock-%s-%s" % (BLOCKS, BOX, node), "%s/chip%d.BAD" % (BAD, card)):
        if os.path.isfile(f) and not (owner and "cardblock" in f and any(
                owner.startswith(p) for p in re.findall(r"^#?\s*allow:\s*(\S+)", open(f).read(), re.M))):
            return os.path.basename(f)
    return None


def busy_now():
    """Card indices (feed numbering: sysfs nodes sorted by PCI address) whose device node some process holds open."""
    card = {"/dev/tenstorrent/" + n: i for i, n in enumerate(nodes())}
    out = set()
    for fd in glob.glob("/proc/[0-9]*/fd/*"):
        try:
            c = card.get(os.readlink(fd))
        except OSError:
            continue
        if c is not None:
            out.add(c)
    return out


def flocked(cards):
    """Those of `cards` whose card flock some process holds (a granted FLOCK line in /proc/locks, not a waiter's "->")."""
    ino = {}
    for p in glob.glob(LOCKS):
        m = re.search(r"_(?:card|chip)(\d+)\.lock$", p)
        try:
            if m and int(m[1]) in cards:
                ino[os.stat(p).st_ino] = int(m[1])
        except OSError:
            pass
    out = set()
    try:
        for line in open(PROC_LOCKS):
            f = line.split()
            if len(f) > 5 and f[1] == "FLOCK" and int(f[5].rsplit(":", 1)[-1]) in ino:
                out.add(ino[int(f[5].rsplit(":", 1)[-1])])
    except (OSError, ValueError):
        pass
    return out


def lapse(rows, now, busy=busy_now):
    """Drop started bookings none of whose cards was busy in the last LAPSE_S (see the module doc)."""
    seen = {}
    try:
        for line in open(F + ".seen"):
            k, v = line.split()
            seen[int(k)] = int(v)
    except (OSError, ValueError):
        seen = {}
    if now - seen.get(-1, 0) > GAP_S:
        seen = {}
    for c in busy():
        seen[c] = now
    keep, gone = [], []
    for r in rows:
        s, _, _, cs, _ = r
        for c in cs:
            seen.setdefault(c, now)
        idle = min(now - max(seen[c], s) for c in cs) if cs else 0
        (gone if s <= now and idle >= LAPSE_S else keep).append(r)
    seen[-1] = now
    t = F + ".seen.tmp"
    with open(t, "w") as f:
        f.writelines("%d %d\n" % kv for kv in sorted(seen.items()))
    os.replace(t, F + ".seen")
    if gone:
        with open(F + ".lapsed", "a") as f:
            for s, e, o, cs, _ in gone:
                f.write("%s lapsed %s cards %s, idle %d s\n" % (time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime(now)), o,
                                                                ",".join(map(str, sorted(cs))), LAPSE_S))
    return keep


def drop_dead_legs(rows, alive=lambda pid: os.path.exists("/proc/%d" % pid)):
    """`rows` without the bookings of release legs whose process is gone (flock_first.sh names them release:<lock>:<pid>)."""
    return [r for r in rows if not (m := re.fullmatch(r"release:.+:(\d+)", r[2])) or alive(int(m[1]))]


def holders(rows, card, now, x=None, busy=busy_now):
    """Who holds `card` now, for `active` (see the module doc)."""
    on = [r[2] for r in rows if card in r[3] and r[0] <= now]
    if [o for o in on if o != x]:
        return [o for o in on if o != x]
    jobs = ["feed:" + j for j in sorted(feed_running({card}))]
    if jobs or x in on:
        return jobs
    return ["held:unbooked"] if card in flocked({card}) or card in busy() else []


def earliest(rows, cards, dur, start):
    """First start >= `start` at which [start, start + dur) overlaps no booking on `cards`."""
    while True:
        hit = [e for s, e, _, cs, _ in rows if cs & cards and s < start + dur and e > start]
        if not hit:
            return start
        start = max(hit)


def pull(rows, card, now, x=None, feed_end=feed_end):
    """True while a booking on `card` that starts later would fit from now (see the module doc)."""
    try:
        seen = dict(l.rsplit(" ", 1) for l in open(F + ".pull").read().splitlines())
    except (OSError, ValueError):
        seen = {}
    live = {"%s %d" % (r[2], r[0]) for r in rows}
    keep, hit = {k: int(v) for k, v in seen.items() if k in live}, False
    for r in rows:
        s, e, o, cs, _ = r
        if card not in cs or o == x or s <= now:
            continue
        rest = [q for q in rows if q is not r]
        if earliest(rest, cs, e - s, max(now, feed_end(cs))) > now:
            continue
        k = "%s %d" % (o, s)
        keep.setdefault(k, now)
        hit = hit or now - keep[k] < PULL_S
    if keep != {k: int(v) for k, v in seen.items()}:
        with open(F + ".pull.tmp", "w") as f:
            f.writelines("%s %d\n" % kv for kv in keep.items())
        os.replace(F + ".pull.tmp", F + ".pull")
    return hit


def history(rows, now):
    """{"first": {owner: its first promised start}, "turn": {card: [end, owner] of the last due booking there}}."""
    try:
        h = json.load(open(F + ".first"))
    except (OSError, ValueError):
        h = {"first": {}, "turn": {}}
    live = {r[2]: r[0] for r in rows if not r[2].startswith(("release:", "feed:"))}
    new = {"first": {o: min(s, h["first"].get(o, s)) for o, s in live.items()}, "turn": dict(h["turn"])}
    r = due(rows, new, now)
    if r and r[0] <= now:
        new["turn"].update({str(c): [r[1], r[2]] for c in r[3]})
    if new != h:
        with open(F + ".first.tmp", "w") as f:
            json.dump(new, f)
        os.replace(F + ".first.tmp", F + ".first")
    return new


def due(rows, h, now, card=None):
    """The booking (on `card`) that was pushed back for FAIR_S and goes next, longest waiting first, or None."""
    def rests(c, o):   # the releases have this card again after another booking's turn
        end, who = h["turn"].get(str(c), (0, o))
        return who != o and now < end + FAIR_S
    out = [r for r in rows if now - h["first"].get(r[2], now) >= FAIR_S and r[1] - r[0] <= FAIR_MAX_S
           and not any(rests(c, r[2]) for c in r[3])]
    r = min(out, key=lambda r: h["first"][r[2]], default=None)
    return r if r and (card is None or card in r[3]) else None


def give_turn(rows, r, now, clear=0):
    """`rows` with the due booking `r` placed first after what already runs, the rest behind it in order."""
    if r[0] <= now:
        return rows
    out = [q for q in rows if q[0] <= now]
    s = earliest(out, r[3], r[1] - r[0], max(now, clear))
    out.append((s, s + r[1] - r[0]) + r[2:])
    for q in sorted(q for q in rows if q[0] > now and q is not r):
        s = earliest(out, q[3], q[1] - q[0], q[0])
        out.append((s, s + q[1] - q[0]) + q[2:])
    return out


def take(rows, owner, cards, dur, now, note, log=None):
    """`rows` with OWNER booked on `cards` for [now, now + dur) and the queue behind it pushed later, order kept.

    Bookings are re-placed in start order, each no earlier than its own start and after every booking already placed
    that shares a card, so a leg delays the queue by its own length and never reorders it."""
    out, moved = [(now, now + dur, owner, cards, note)], []
    for s, e, o, cs, n in sorted(r for r in rows if r[2] != owner):
        s2 = earliest(out, cs, e - s, s) if e > now else s
        out.append((s2, s2 + e - s, o, cs, n))
        if s2 != s:
            moved.append("%s moved %s %d -> %d by %s\n" % (time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime(now)), o, s, s2, owner))
    if moved:
        with open(log or F + ".moved", "a") as f:
            f.writelines(moved)
    return out


def main(a):
    now = int(time.time())
    os.makedirs(os.path.dirname(F), exist_ok=True)
    with open(F + ".lock", "a") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        rows = read(now)
        kept = lapse(drop_dead_legs(rows), now)
        if kept != rows:
            rows = kept
            write(rows)
        hist = history(rows, now)
        opt = lambda k: a[a.index(k) + 1] if k in a else None
        if a[0] == "add":
            owner, cards, dur = a[1], {int(c) for c in a[2].split(",")}, int(a[3])
            why = {c: b for c in sorted(cards) if (b := blocked(c, owner))}
            if why:
                print(" ".join("card %d blocked: %s" % kv for kv in why.items()), file=sys.stderr)
                return 3
            mine = due(rows, hist, now)
            rows = [r for r in rows if r[2] != owner]
            if mine and mine[2] == owner and dur <= FAIR_MAX_S and cards <= mine[3]:
                rows.append((now + 1, now + 1 + dur, owner, cards, opt("--note") or ""))
                rows = give_turn(rows, rows[-1], now, max(feed_end(cards), now + 60 if flocked(cards) else 0))
                write(rows)
                history(rows, now)
                print(*next(r[:2] for r in rows if r[2] == owner))
                return 0
            s = now if "--now" in a else earliest(rows, cards, dur, max(now, feed_end(cards),
                                                                        now + 60 if flocked(cards) else 0))
            rows.append((s, s + dur, owner, cards, opt("--note") or ""))
            write(rows)
            history(rows, now)
            print(s, s + dur)
        elif a[0] == "take":
            owner, cards, dur = a[1], {int(c) for c in a[2].split(",")}, int(a[3])
            for c in sorted(cards):
                if blocked(c):
                    print("warning: card %d blocked: %s" % (c, blocked(c)), file=sys.stderr)
            rows = take(rows, owner, cards, dur, now, opt("--note") or "")
            if r := due(rows, hist, now):
                rows = give_turn(rows, r, now)
            write(rows)
            print(now, now + dur)
        elif a[0] == "turn":
            r = due(rows, hist, now, int(a[1]))
            if r:
                rows = give_turn(rows, r, now, now + 60 if flocked(r[3]) else 0)
                write(rows)
                history(rows, now)
                print("%s is due: first promised %s" % (r[2], time.strftime("%m-%d %H:%MZ", time.gmtime(hist["first"][r[2]]))))
                return NOT_YOUR_TURN
        elif a[0] == "rm":
            write([r for r in rows if r[2] != a[1]])
        elif a[0] in ("next", "active"):
            c, x = int(a[1]), opt("--except")
            if a[0] == "next":
                print(now if blocked(c, x) or "--pull" in a and pull(rows, c, now, x) else
                      min([r[0] for r in rows if c in r[3] and r[2] != x], default=NEVER))
            else:
                b = blocked(c, x)   # a scoped block still names the allowed owners that hold the card
                on = (["blocked:" + b] if b else []) + [h for h in holders(rows, c, now, x) if not blocked(c, h)]
                print(" ".join(on))
                return 0 if on else 1
        elif a[0] == "list":
            for s, e, o, cs, n in sorted(rows):
                print("%s  %s  %-20s cards %-8s %s" % (time.strftime("%H:%MZ", time.gmtime(s)),
                                                      time.strftime("%H:%MZ", time.gmtime(e)), o,
                                                      ",".join(map(str, sorted(cs))), n))
        else:
            print(__doc__, file=sys.stderr)
            return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:] or ["help"]))
