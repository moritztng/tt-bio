"""Put this directory on PYTHONPATH and set REST512_STACKS=<dir>: every Python process (the harness spawns one per
chip) dumps all its threads' stacks to <dir>/stacks-<pid>.txt every 2 s, each dump stamped with the time and how
late the dumper woke (a late wake is the GIL held past the switch interval). It also times the confidence stage
into <dir>/conf-<pid>.txt: when `Protenix._confidences` returns, when the lane finishes the last sample (the tail
confidence_later takes off the fold) and when the finisher's collect is called and returns."""
import os

if os.environ.get("REST512_STACKS"):
    import faulthandler, sys, threading, time

    def _time_confidences(mod, path):
        orig = mod.Protenix._confidences
        log = open(path, "w", buffering=1)

        def timed(self, *a, **kw):
            t0 = time.time()
            r = orig(self, *a, **kw)
            t1 = time.time()
            log.write(f"confidences enter {t0:.3f} return {t1:.3f} took {t1 - t0:.3f}\n")
            if not callable(r):
                return r
            try:
                reads = r.__closure__[r.__code__.co_freevars.index("reads")].cell_contents
                reads[-1].add_done_callback(
                    lambda _: log.write(f"lane last sample done {time.time():.3f} tail {time.time() - t1:.3f}\n"))
            except Exception as exc:   # a probe never fails the fold
                log.write(f"no lane tail: {exc!r}\n")

            def collect():
                c0 = time.time()
                v = r()
                log.write(f"collect called {c0:.3f} after return {c0 - t1:.3f} returned {time.time():.3f} "
                          f"after return {time.time() - t1:.3f}\n")
                return v
            return collect

        mod.Protenix._confidences = timed

    def _dump(period=2.0):
        d, pid = os.environ["REST512_STACKS"], os.getpid()
        out = open(os.path.join(d, f"stacks-{pid}.txt"), "w")
        due, hooked = time.time() + period, False
        while True:
            time.sleep(max(0.0, due - time.time()))
            mod = sys.modules.get("tt_bio.protenix")
            if not hooked and hasattr(mod, "_conf_shape"):
                hooked = True
                try:
                    _time_confidences(mod, os.path.join(d, f"conf-{pid}.txt"))
                except Exception as exc:
                    out.write(f"confidence timing not hooked: {exc!r}\n")
            out.write(f"\n=== {time.time():.3f} late {time.time() - due:.3f}\n")
            out.flush()
            faulthandler.dump_traceback(out, all_threads=True)
            due += period

    threading.Thread(target=_dump, daemon=True, name="stacks").start()
