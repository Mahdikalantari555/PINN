"""Ordered process graph with fail-fast unit, dependency, shape, and provenance checks."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from .contracts import Quantity
from .modules import ProcessModule


class PhysicsGraph:
    """Evaluate an ordered DAG of pure modules; no implicit unit conversion.

    Modules are supplied in topological order. Each derived quantity is added
    to the context for downstream modules; overriding an input is forbidden.
    """
    def __init__(self, modules: Sequence[ProcessModule]):
        self.modules=tuple(modules)
        if not self.modules: raise ValueError("PhysicsGraph requires at least one module")
        names=[m.name for m in self.modules]
        if len(names)!=len(set(names)): raise ValueError("module names must be unique")

    def evaluate(self, inputs: Mapping[str,Quantity]) -> dict[str,Quantity]:
        context=dict(inputs)
        if any(not isinstance(v,Quantity) for v in context.values()):
            raise TypeError("all graph inputs must be Quantity instances")
        for module in self.modules:
            for key,unit in module.requires.items():
                if key not in context:
                    raise KeyError(f"module {module.name!r} requires unavailable {key!r}; check graph order")
                if context[key].unit != unit:
                    raise ValueError(f"module {module.name!r}: {key} expects {unit!r}, got {context[key].unit!r}")
            result=module.evaluate(context)
            if set(result) != set(module.provides):
                raise ValueError(f"module {module.name!r} returned keys {set(result)}, expected {set(module.provides)}")
            for key,q in result.items():
                if key in context: raise ValueError(f"module {module.name!r} would overwrite {key!r}")
                if not isinstance(q,Quantity): raise TypeError(f"module output {key!r} must be Quantity")
                if q.unit != module.provides[key]:
                    raise ValueError(f"module {module.name!r} declares {module.provides[key]!r} for {key}, returned {q.unit!r}")
            context.update(result)
        return context
