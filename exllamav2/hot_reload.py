"""
DEV hot-reload: apply changed Python modules onto a LIVE model without a restart.

Method-level edits to exllamav2 modules are re-bound onto existing instances (the
model, its submodules, the drafter) by swapping ``__class__`` to the reloaded class.
Weights, KV cache and instance attributes are preserved; only the code changes.
Captured CUDA graphs are dropped so they recapture with the new code, and TP workers
reload + re-bind through the process group.

NOT a substitute for a restart on structural changes (new ``__init__`` attributes,
config/architecture edits, C++/CUDA extensions). Gated by ``developer.hot_reload``.
"""

import importlib
import sys


def _classes_of(module):
    return {n: c for n, c in vars(module).items()
            if isinstance(c, type) and c.__module__ == module.__name__}


def reload_modules(module_names):
    """Reload the named modules in place. Returns {name: (old_classes, new_classes)}
    for modules that actually reloaded; a module that fails to reload is skipped
    (the old code keeps running) and reported."""
    out = {}
    for name in module_names:
        mod = sys.modules.get(name)
        if mod is None:
            continue
        old = _classes_of(mod)
        try:
            importlib.reload(mod)
        except Exception as ex:
            print(f"[hot-reload] FAILED to reload {name}: {ex!r} -- keeping old code",
                  flush=True)
            continue
        out[name] = (old, _classes_of(mod))
    return out


def _rebind_instance(obj, class_map):
    """Swap obj's class to the reloaded version (same name) if its module reloaded.
    Preserves the instance __dict__ (weights / state). Returns True if re-bound."""
    cls = type(obj)
    new_cls = class_map.get((cls.__module__, cls.__name__))
    if new_cls is None or new_cls is cls:
        return False
    try:
        obj.__class__ = new_cls
        return True
    except TypeError:
        # layout mismatch (e.g. __slots__ changed) -- leave the old class in place
        return False


def _walk(obj, class_map, seen, depth=0):
    if obj is None or id(obj) in seen or depth > 6:
        return 0
    seen.add(id(obj))
    n = 0
    if hasattr(obj, "__dict__"):
        if _rebind_instance(obj, class_map):
            n += 1
        for v in list(vars(obj).values()):
            if isinstance(v, (list, tuple)):
                for it in v:
                    n += _walk(it, class_map, seen, depth + 1)
            elif isinstance(v, dict):
                for it in v.values():
                    n += _walk(it, class_map, seen, depth + 1)
            elif hasattr(v, "__dict__"):
                n += _walk(v, class_map, seen, depth + 1)
    elif isinstance(obj, (list, tuple)):
        for it in obj:
            n += _walk(it, class_map, seen, depth + 1)
    return n


def invalidate_graphs(model, drafter=None):
    """Drop captured CUDA graphs so the next round recaptures with the new code."""
    tg = getattr(model, "tp_graph", None)
    if tg is not None and hasattr(tg, "clear"):
        try:
            tg.clear()
        except Exception:
            pass
    for d in (drafter, getattr(drafter, "d", None)):
        if d is None:
            continue
        for attr in ("_dg_graphs", "_draft_graphs", "_dg_failed"):
            g = getattr(d, attr, None)
            if hasattr(g, "clear"):
                try:
                    g.clear()
                except Exception:
                    pass


def apply_reload(model, drafter, tp_group, module_names):
    """Reload modules + re-bind live instances + invalidate graphs + sync TP workers.
    Returns the list of module names that reloaded. Safe to call with no model."""
    reloaded = reload_modules(module_names)
    if not reloaded:
        return []
    class_map = {}
    for name, (old, new) in reloaded.items():
        for cname, c in new.items():
            class_map[(name, cname)] = c
    seen = set()
    n = 0
    if model is not None:
        n += _walk(model, class_map, seen)
    if drafter is not None:
        n += _walk(drafter, class_map, seen)
    invalidate_graphs(model, drafter)
    if tp_group is not None and hasattr(tp_group, "hot_reload"):
        try:
            tp_group.hot_reload(list(reloaded.keys()))
        except Exception as ex:
            print(f"[hot-reload] TP worker sync failed: {ex!r}", flush=True)
    print(f"[hot-reload] reloaded {len(reloaded)} module(s), re-bound {n} instance(s): "
          f"{', '.join(sorted(reloaded.keys()))}", flush=True)
    return list(reloaded.keys())
