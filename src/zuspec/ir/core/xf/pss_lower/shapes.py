"""The shape table: what inference may add, as templates (dv-solve
``docs/design/scenario-shapes-design.md`` §5.1, step G4a).

A SHAPE is an action type in a component instance, projected onto what
bears on its flow-object references (its PORTS):

1. Seeds: the object slots of every buffer, stream and state reference.
2. Closure: every constraint of the type's own solve problem that reads a
   slot in the shape, and every slot that constraint reads, to a fixpoint.
3. The rest of the object is the RESIDUAL. It shares no constraint with
   the shape, so any value of the shape extends to the whole action exactly
   when the residual can be solved alone (§5.1).

Each input port lists its CANDIDATES, from the one binding walk
(``pools.py``) through the ICL tables: for a buffer or state input, the
producers into its pool whose output type fits; for a stream, the partners
on the other side. A candidate is explicit when the activity traverses its
action, which can then supply the port as a traversal; it may still be
inferred as a shape for a consumer the traversal does not serve. A
stream partner is never explicit (each is a new node, as in the planner).

The static filter is a fixpoint over shapes, not over paths: a shape is
VIABLE when every buffer input has an explicit candidate or a viable shape
among its candidates (the least fixpoint, so a cycle of shapes with no way
in is not viable). There is no depth or slot cap: growth (dv-solve
``arrange``) bounds an arrangement by instance count. State and stream
inputs do not make a shape unviable, as in the planner (``infer.py``).

Built beside the hidden inference tree, which it is to replace (G4b-G4d).
Not built here yet, and noted on the shape: a compound action's
sub-actions, the component-choice variable, constraints from an enclosing
scope, resource claims as ports, and whether the residual is satisfiable
(bc checks it, as it holds a solver).
"""
from __future__ import annotations

import dataclasses as dc
from typing import Any, Dict, List, Optional, Tuple

from ...data_type import DataTypeArray
from ...fields import FieldKind
from ... import expr as E
from .constraints import leaf_domain, list_elem_domain, read_slots, ref_path
from .icl import IclTable
from .infer import FlowTypes
from .layout import action_fields, object_layout
from .pools import PoolInst

BUFFER, STREAM, STATE = "buffer", "stream", "state"

Key = Tuple[int, str]       # (component instance, action type)


@dc.dataclass(frozen=True)
class ShapeCand:
    """Action *action* in instance *inst* may serve the port through its
    reference *field*; *explicit* when the activity traverses it."""
    inst: int
    action: str
    field: str
    explicit: bool


@dc.dataclass(frozen=True)
class ShapePort:
    """A flow-object reference of a shape. *slots* are its leaves' object
    slots, in layout order; *index* the same leaves as shape variables."""
    field: str
    kind: str                       # BUFFER, STREAM or STATE
    output: bool
    pool: PoolInst
    slots: Tuple[int, ...]
    index: Tuple[int, ...]
    cands: Tuple[ShapeCand, ...] = ()
    #: each leaf's path below the reference (``v``, ``hdr.len``), which
    #: pairs it with the other side's leaf, and whether it is rand (a
    #: non-rand leaf is the producer's exec's to set: never matched)
    names: Tuple[str, ...] = ()
    rand: Tuple[bool, ...] = ()


@dc.dataclass
class ScShape:
    """An action type in a component instance, projected onto its ports
    (see the module)."""
    inst: int
    action: str
    slots: Tuple[int, ...]          # object slots in the shape, ascending
    constraints: List[Any]          # the type problem's constraints in it
    ports: List[ShapePort]
    residual: Tuple[int, ...]       # the object's other slots
    #: non-rand slots the shape's constraints read: values pre_solve may set
    #: that decide bind legality, so they are pinned per instance (§5.4)
    inputs: Tuple[int, ...] = ()
    compound: bool = False          # has an activity: sub-actions not in it
    viable: bool = False
    #: G4d: a component attribute a constraint reads (``comp.f``), as a
    #: slot past the object's: ``{slot: (component object slot, width,
    #: signed)}`` in this shape's instance, its value pinned at run time
    comp_reads: Dict[int, Tuple[int, int, bool]] = dc.field(default_factory=dict)

    @property
    def key(self) -> Key:
        return (self.inst, self.action)

    def var(self, slot: int) -> int:
        """The shape variable of object slot *slot*."""
        return self.slots.index(slot)

    def port(self, field: str) -> Optional[ShapePort]:
        return next((p for p in self.ports if p.field == field), None)


class ShapeTable(FlowTypes):
    """A shape per action type and component instance with a flow-object
    reference in a pool, and the static filter (see the module).

    *problems* maps an action type to its own solve problem (the
    ``ScSolveProblem`` the pass puts at the head of its coroutine), or
    omits it when the type has nothing to solve."""

    def __init__(self, icl: IclTable, problems: Dict[str, Any]):
        super().__init__(icl)
        self.problems = problems
        self.shapes: Dict[Key, ScShape] = {}
        for inst in sorted(self.table.insts):
            for action in icl.actions_of(inst):
                sh = self._shape(inst, action)
                if sh is not None:
                    self.shapes[sh.key] = sh
        self._filter()

    def of(self, inst: int, action: str) -> Optional[ScShape]:
        return self.shapes.get((inst, action))

    def viable(self) -> List[ScShape]:
        return [s for s in self.shapes.values() if s.viable]

    def feedable(self, inst: int, action: str, field: str) -> bool:
        """Whether buffer input *field* of *action* in *inst* has an
        explicit or a viable candidate: whether inference can ever feed
        it (what the planner's non-empty ``slots`` said, without caps)."""
        f = self._field(action, field)
        if f is None:
            return False
        return any(c.explicit or self._viable(c) for c in self._cands(inst, action, f))

    # -- building -------------------------------------------------------------

    def _kind(self, f) -> Optional[str]:
        k = getattr(getattr(self._elem(f), "flow_kind", None), "name", None)
        return {"BUFFER": BUFFER, "STREAM": STREAM, "STATE": STATE}.get(k)

    def _cands(self, inst: int, action: str, f) -> Tuple[ShapeCand, ...]:
        pool = self.table.pool_of(inst, action, f)
        if pool is None:
            return ()
        mine = self._elem(f)
        out = f.kind == FieldKind.Output
        ents = self.icl.consumers(pool) if out else self.icl.producers(pool)
        cands = []
        for e in ents:
            pf = self._field(e.action, e.field)
            if pf is None:
                continue
            if out and self._fits(mine, self._elem(pf)) or \
                    not out and self._fits(self._elem(pf), mine):
                # a stream partner is always a new node: never explicit
                cands.append(ShapeCand(e.inst, e.action, e.field,
                                       e.explicit and self._kind(f) != STREAM))
        return tuple(cands)

    def _shape(self, inst: int, action: str) -> Optional[ScShape]:
        dt = self.types.get(action)
        if dt is None:
            return None
        leaves = object_layout(action_fields(dt, self.types), self.types)
        seeds, ports = set(), []
        for f in self.icl.ref_fields(action, (FieldKind.Input, FieldKind.Output)):
            kind = self._kind(f)
            pool = self.table.pool_of(inst, action, f)
            if kind is None or pool is None:
                continue
            slots = tuple(i for i, lf in enumerate(leaves) if lf.path[0] == f.name)
            seeds.update(slots)
            out = f.kind == FieldKind.Output
            # an output's candidates are only a stream's partners
            cands = self._cands(inst, action, f) if (not out or kind == STREAM) else ()
            # 4k2b2b: each element of an array (`x[2]`) is a port of its
            # own, `x[0]` and `x[1]`, named as the pick of that element
            elems = {}
            if isinstance(self._type(f.datatype), DataTypeArray):
                for i in slots:
                    elems.setdefault(leaves[i].path[1], []).append(i)
            for e, sl in (sorted(elems.items(), key=lambda x: int(x[0])) if elems
                          else [(None, slots)]):
                name = f.name if e is None else "%s[%s]" % (f.name, e)
                pre = len(f.name) + 1 + (0 if e is None else len(e) + 1)
                ports.append((name, kind, out, pool, tuple(sl), cands,
                              tuple(leaves[i].name[pre:] for i in sl),
                              tuple(bool(leaves[i].rand) for i in sl)))
        if not ports:
            return None
        prob = self.problems.get(action)
        cons = list(getattr(prob, "constraints", None) or [])
        comp_reads: Dict[int, Tuple[int, int, bool]] = {}
        for c in getattr(prob, "comp_constraints", None) or ():
            c = self._comp_subst(c, inst, len(leaves), comp_reads)
            if c is not None:
                cons.append(c)
        reads = [read_slots([c]) for c in cons]
        shape, taken = set(seeds), [False] * len(cons)
        grew = True
        while grew:
            grew = False
            for i, r in enumerate(reads):
                if not taken[i] and r & shape:
                    taken[i] = grew = True
                    shape |= r
        slots = tuple(sorted(shape))
        pos = {s: k for k, s in enumerate(slots)}
        return ScShape(
            inst=inst, action=action, slots=slots,
            constraints=[c for c, t in zip(cons, taken) if t],
            ports=[ShapePort(n, k, o, p, sl, tuple(pos[s] for s in sl), c, nm, r)
                   for n, k, o, p, sl, c, nm, r in ports],
            residual=tuple(i for i in range(len(leaves)) if i not in pos),
            inputs=tuple(s for s in slots if s < len(leaves) and not leaves[s].rand),
            compound=getattr(dt, "activity_ir", None) is not None,
            comp_reads={s: v for s, v in comp_reads.items() if s in pos})

    def _comp_subst(self, c, inst: int, n: int, reads: Dict[int, tuple]):
        """Constraint *c* with each ``comp.<f>`` it reads made a slot past
        the object's *n* (shared by all the shape's constraints), recorded
        in *reads*; None when one is a list, or not an attribute of the
        component type of instance *inst*."""
        ctype = self.table.insts[inst][0]
        lay = self.table.comps.get(ctype)
        base = 0 if inst == 0 else next(
            sub.slot for sub in self.table.comps.get(self.table.root).subs.values()
            if sub.inst == inst)
        by_off = {v[0] - base: s for s, v in reads.items()}
        bad = []

        def sub(x):
            if bad:
                return x
            rp = ref_path(x) if isinstance(x, (E.ExprAttribute, E.ExprSubscript)) else None
            if rp is not None and rp[0] == "self" and len(rp[1]) > 1 and rp[1][0] == "comp":
                name = ".".join(rp[1][1:])
                off = lay.slot_of(name) if lay is not None else None
                if off is None:
                    bad.append(name)
                    return x
                leaf = lay.slots[off][1]
                if list_elem_domain(leaf, self.types) is not None:
                    bad.append(name)
                    return x
                s = by_off.get(off)
                if s is None:
                    dom = leaf_domain(leaf, self.types)
                    s = by_off[off] = n + len(reads)
                    reads[s] = (base + off, dom.width, dom.signed)
                return E.ExprRefField(base=E.TypeExprRefSelf(), index=s)
            if dc.is_dataclass(x) and not isinstance(x, type):
                ch = {}
                for f in dc.fields(x):
                    v = getattr(x, f.name)
                    if isinstance(v, list):
                        nv = [sub(y) for y in v]
                        if any(a is not b for a, b in zip(nv, v)):
                            ch[f.name] = nv
                    elif dc.is_dataclass(v) and not isinstance(v, type):
                        nv = sub(v)
                        if nv is not v:
                            ch[f.name] = nv
                return dc.replace(x, **ch) if ch else x
            return x
        got = sub(c)
        return None if bad else got

    # -- the static filter ----------------------------------------------------

    def _viable(self, c: ShapeCand) -> bool:
        sh = self.shapes.get((c.inst, c.action))
        return sh is not None and sh.viable

    def _filter(self) -> None:
        """Viable: every buffer input fed, at a finite depth (the least
        fixpoint), and every stream port partnered by another viable shape
        (G4c: a partner starts together with it, so the two may need each
        other; shapes are dropped until that holds, a greatest fixpoint)."""
        banned: set = set()
        while True:
            for sh in self.shapes.values():
                sh.viable = False
            changed = True
            while changed:
                changed = False
                for sh in self.shapes.values():
                    if sh.viable or sh.key in banned:
                        continue
                    if all(any(c.explicit or self._viable(c) for c in p.cands)
                           for p in sh.ports if p.kind == BUFFER and not p.output):
                        sh.viable = changed = True
            drop = {sh.key for sh in self.shapes.values() if sh.viable and any(
                not any(self._viable(c) and (c.inst, c.action) != sh.key for c in p.cands)
                for p in sh.ports if p.kind == STREAM)}
            if not drop:
                return
            banned |= drop


__all__ = ["BUFFER", "STATE", "STREAM", "ScShape", "ShapeCand", "ShapePort",
           "ShapeTable"]
