"""Run xmodel_ab with module defaults forced first: ISO_FORCE="mod:NAME=0,mod:NAME=1" (applies before the cold fold)."""
import importlib, os, runpy, sys
for item in filter(None, os.environ.get("ISO_FORCE", "").split(",")):
    mod, rest = item.split(":")
    name, val = rest.split("=")
    setattr(importlib.import_module(mod), name, bool(int(val)))
    print(f"[iso] {mod}.{name} = {bool(int(val))}", flush=True)
script = sys.argv[1]
sys.argv = sys.argv[1:]
runpy.run_path(script, run_name="__main__")
