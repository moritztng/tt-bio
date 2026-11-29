"""Put this directory on PYTHONPATH and set REST512_STACKS=<dir>: every Python process (the harness spawns one per
chip) dumps all its threads' stacks to <dir>/stacks-<pid>.txt every 2 s, each dump stamped with the time and how
late the dumper woke (a late wake is the GIL held past the switch interval)."""
import os

if os.environ.get("REST512_STACKS"):
    import faulthandler, threading, time

    def _dump(period=2.0):
        out = open(os.path.join(os.environ["REST512_STACKS"], f"stacks-{os.getpid()}.txt"), "w")
        due = time.time() + period
        while True:
            time.sleep(max(0.0, due - time.time()))
            out.write(f"\n=== {time.time():.3f} late {time.time() - due:.3f}\n")
            out.flush()
            faulthandler.dump_traceback(out, all_threads=True)
            due += period

    threading.Thread(target=_dump, daemon=True, name="stacks").start()
