"""The elaborated component tree under the root component (P1.5).

**One object (P1-D1).** Every component instance of the tree -- the root, each
component field, each element of a component array -- owns a slot range of ONE
flattened component object. An instance's slots are its type's data
attributes (``layout.field_leaves``: a struct attribute is one slot per
scalar), with each sub-instance's subtree in place of its field, in
declaration order, base type's fields first. So a component type's subtree has
the same shape wherever it is instantiated: a sub-instance is at a static slot
offset, and a static instance-number offset, from its parent.

**Instances are numbered in pre-order.** An action's ``comp`` is an instance
number; ``comp.sub1`` is ``comp`` plus ``sub1``'s offset in the type of
``comp`` -- a linear expression, which is what lets the solve choose an
action's instance (P1-D4).

**Construction (9.1.4.1 d, 20.1.3).** Every instance's declared initial
values, then each ``exec init_down`` top-down, then each ``exec init_up``
bottom-up: the order LRM Example 281 lists.

**A channel is state of its instance.** ``channel_c<T, D>`` (21.9.1) is
``2 + D`` slots of the instance that declares it: ``c.$count``, ``c.$head``
and ``c.$buf0`` .. ``c.$buf<D-1>``, a ring of scalar elements, all 0 at
construction. A channel whose element is not a scalar stays one opaque slot.

**A register group's handle is state of its instance.** A
``reg_group_c`` (21.14.4) has one more slot, ``$handle``, after its fields:
the address ``set_handle()`` binds it to, 0 at construction.
"""
from __future__ import annotations

import dataclasses as dc
from typing import Any, Dict, List, Optional, Tuple

from ... import expr as E
from ...data_type import (DataTypeArray, DataTypeChandle, DataTypeChannel,
                          DataTypeComponent, DataTypeInt, DataTypeRef,
                          DataTypeRegister, DataTypeRegisterGroup)
from ...scenario import ScCompInit, ScCompInstance, ScComponentTree, ScField
from ...stmt import StmtAssign
from ..validate import UnsupportedConstructError
from .layout import Leaf, field_leaves, is_struct, prefix_self, resolve

#: The core-library types every register is (21.14.1), by IR name.
REGISTER_BASES = frozenset(("addr_reg_pkg::reg_base_c", "addr_reg_pkg::reg_sized_c"))

#: A component instance's ``uid`` is this plus its instance id.
COMP_UID_BASE = 0x40000000


def _type_text(dt) -> str:
    """Short text for register value type *dt*, for a type-map key."""
    if isinstance(dt, DataTypeInt):
        return "%s[%d]" % ("int" if dt.signed else "bit", dt.bits)
    if isinstance(dt, DataTypeRef):
        return dt.ref_name
    return getattr(dt, "name", None) or type(dt).__name__


def _loc(n):
    return getattr(n, "loc", None)


#: the type of a channel's count and head slots
CHANNEL_INDEX = DataTypeInt(bits=32, signed=False)


def channel_leaves(f, types) -> Optional[List[Leaf]]:
    """The slots of channel attribute *f* (see the module docstring), or
    None if *f* is not a channel bc-style consumers can hold."""
    dt = f.datatype
    if not isinstance(dt, DataTypeChannel) or not dt.depth or dt.depth < 1:
        return None
    elem = dt.element_type
    if elem is None or is_struct(elem, types) or isinstance(elem, DataTypeArray):
        return None
    out = [Leaf((f.name, "$count"), CHANNEL_INDEX, f, False),
           Leaf((f.name, "$head"), CHANNEL_INDEX, f, False)]
    out += [Leaf((f.name, "$buf%d" % i), elem, f, False) for i in range(dt.depth)]
    return out


#: the slot of a register group's address handle
HANDLE = "$handle"


@dc.dataclass
class Sub:
    """A component instance inside a component type's subtree."""
    type_qname: str
    slot: int          # its first slot, from the enclosing type's base
    inst: int          # its instance number, from the enclosing type's


@dc.dataclass
class CompLayout:
    """The static layout of one component type's subtree."""
    qname: str
    dt: Any
    #: every slot: (path from the type, leaf), in slot order
    slots: List[Tuple[str, Leaf]] = dc.field(default_factory=list)
    #: every instance below the type, by path (``a``, ``a.sub``, ``ch[2]``)
    subs: Dict[str, Sub] = dc.field(default_factory=dict)
    #: the component-array fields, by name: their element count
    arrays: Dict[str, int] = dc.field(default_factory=dict)
    count: int = 1

    @property
    def size(self) -> int:
        return len(self.slots)

    def slot_of(self, path: str) -> Optional[int]:
        for i, (name, _) in enumerate(self.slots):
            if name == path:
                return i
        return None


class CompLayouts:
    """Every component type's :class:`CompLayout`, computed once."""

    def __init__(self, types: Dict[str, Any]):
        self.types = types
        self._done: Dict[str, CompLayout] = {}
        self._open: List[str] = []

    # -- types ----------------------------------------------------------------

    def qname_of(self, dt: Any) -> Optional[str]:
        """The type map's name for component type object *dt*."""
        for q, t in self.types.items():
            if t is dt and "::" in q:
                return q
        for q, t in self.types.items():
            if t is dt:
                return q
        return getattr(dt, "name", None)

    def field_type(self, f) -> Optional[str]:
        """The component type field *f* instantiates, or None if it is data."""
        dt = f.datatype
        if isinstance(dt, DataTypeArray):
            dt = dt.element_type
        if isinstance(dt, DataTypeRef):
            dt = self.types.get(dt.ref_name)
        if not isinstance(dt, DataTypeComponent):
            return None
        tq = getattr(f, "type_qname", None)
        if tq is not None and isinstance(self.types.get(tq), DataTypeComponent):
            return tq
        if not any(t is dt for t in self.types.values()):
            return self._add_anonymous(dt)
        return self.qname_of(dt)

    def _add_anonymous(self, dt) -> str:
        """A key in the type map for *dt*, a specialization the type map
        does not name: a field declared ``reg_c<bit[32], READWRITE, 32> R;``
        (21.14) carries its own ``reg_c<None>`` object."""
        base = getattr(dt, "name", None) or "anon"
        if isinstance(dt, DataTypeRegister):
            base = "reg_c<%s, %s, %s>" % (
                _type_text(dt.register_value_type),
                getattr(dt.access_mode, "name", dt.access_mode), dt.size_bits)
        key, n = base, 1
        while key in self.types:
            n += 1
            key = "%s#%d" % (base, n)
        self.types[key] = dt
        return key

    def chain(self, qname: str) -> List[Any]:
        """Component type *qname* and its bases, base first."""
        out = []
        dt = self.types.get(qname)
        while dt is not None:
            if any(c is dt for c in out):
                raise UnsupportedConstructError(
                    "component %r inherits from itself" % qname, loc=_loc(dt))
            out.append(dt)
            sup = getattr(dt, "super", None)
            dt = resolve(sup, self.types) if sup is not None else None
        return list(reversed(out))

    def is_a(self, qname: str, base: str, templates: bool = True) -> bool:
        """Is component type *qname* *base* or derived from it?

        A specialization (``w_c<base_c>``, translated as ``w_c_base_c``) is
        its template too; with *templates* False it is not -- it carries its
        own copy of each of the template's members.

        A register (``reg_c<R, ACC, SZ>``, a ``DataTypeRegister``) carries
        no super type, but it is a ``reg_sized_c<SZ>`` and so a
        ``reg_base_c`` (21.14.1): a reference of either type may refer to
        it. ``reg_sized_c``'s width is the caller's to check
        (``DataTypeEntityRef.size_bits``)."""
        b = self.types.get(base)
        if b is None:
            return False
        if any(t is b or (templates and getattr(t, "template", None) == base)
               for t in self.chain(qname)):
            return True
        return (isinstance(self.types.get(qname), DataTypeRegister)
                and getattr(b, "name", None) in REGISTER_BASES)

    def function(self, qname: str, name: str, functions: Dict[str, Any]):
        """Function *name* of component type *qname*: its own, else the
        nearest base's (component functions are virtual)."""
        for dt in reversed(self.chain(qname)):
            fn = functions.get("%s::%s" % (self.qname_of(dt), name))
            if fn is not None:
                return fn
        return None

    def exec_block(self, qname: str, kind: str):
        """The ``exec`` block of *kind* type *qname* runs: its own, else the
        nearest base's."""
        for dt in reversed(self.chain(qname)):
            for fn in getattr(dt, "functions", []) or []:
                meta = getattr(fn, "metadata", None) or {}
                if meta.get("exec_kind") == kind:
                    return fn
        return None

    # -- layouts --------------------------------------------------------------

    def get(self, qname: str, loc=None) -> CompLayout:
        lay = self._done.get(qname)
        if lay is not None:
            return lay
        if qname in self._open:
            chain = " -> ".join(self._open[self._open.index(qname):] + [qname])
            raise UnsupportedConstructError(
                "component %r is instantiated under its own subtree (%s; LRM "
                "9.1.4.1 a)" % (qname, chain), loc=loc)
        if not isinstance(self.types.get(qname), DataTypeComponent):
            raise UnsupportedConstructError(
                "%r is not a component type" % qname, loc=loc)
        self._open.append(qname)
        try:
            lay = self._build(qname)
        finally:
            self._open.pop()
        self._done[qname] = lay
        return lay

    def _build(self, qname: str) -> CompLayout:
        lay = CompLayout(qname=qname, dt=self.types[qname])
        for dt in self.chain(qname):
            for f in getattr(dt, "fields", []) or []:
                tq = self.field_type(f)
                if tq is None:
                    for leaf in (channel_leaves(f, self.types)
                                 or field_leaves(f, self.types)):
                        lay.slots.append((leaf.name, leaf))
                    continue
                if isinstance(f.datatype, DataTypeArray):
                    n = f.datatype.size
                    if n is None or n < 0:
                        raise UnsupportedConstructError(
                            "component array %r has no static size" % f.name,
                            loc=_loc(f))
                    lay.arrays[f.name] = n
                    keys = ["%s[%d]" % (f.name, i) for i in range(n)]
                else:
                    keys = [f.name]
                for key in keys:
                    self._place(lay, key, self.get(tq, loc=_loc(f)))
        if isinstance(lay.dt, DataTypeRegisterGroup):
            lay.slots.append((HANDLE, Leaf((HANDLE,), DataTypeChandle(), None, False)))
        return lay

    @staticmethod
    def _place(lay: CompLayout, key: str, sub: CompLayout) -> None:
        slot, inst = lay.size, lay.count
        lay.subs[key] = Sub(sub.qname, slot, inst)
        for path, s in sub.subs.items():
            lay.subs["%s.%s" % (key, path)] = Sub(s.type_qname, slot + s.slot, inst + s.inst)
        for name, leaf in sub.slots:
            lay.slots.append(("%s.%s" % (key, name), leaf))
        lay.count += sub.count

    def instances(self, ctx: str, comp: str) -> List[Tuple[int, str]]:
        """``(offset, type)`` of each instance of component type *comp* in
        *ctx*'s instance and its subtree, in pre-order (see
        :meth:`candidates`)."""
        lay = self.get(ctx)
        out = [(0, ctx)] if self.is_a(ctx, comp) else []
        out += sorted((s.inst, s.type_qname) for s in lay.subs.values()
                      if self.is_a(s.type_qname, comp))
        return out

    def candidates(self, ctx: str, comp: str, action: Optional[str] = None) -> List[int]:
        """The instances of component type *comp* an action may run in from
        an action of *ctx* (9.1.5.1): *ctx*'s instance itself, if it is a
        *comp*, and every *comp* in its subtree -- as instance offsets from
        *ctx*'s, in pre-order.

        With *action*, the instances that run *action* itself: one whose type
        overrides it (``override action``, 9.2.2) runs the override, a
        different action, there (:meth:`dispatch`)."""
        return [i for i, t in self.instances(ctx, comp)
                if action is None or self.dispatch(t, action) == action]

    def dispatch(self, comp: str, action: str) -> str:
        """The action a traversal of *action* runs as in an instance of
        component type *comp* (LRM 9.2.2, Ex 61): the ``override action`` of
        the same name declared by the most derived of *comp*'s types below
        *action*'s own component that overrides it, else *action*."""
        if "::" not in action:
            return action
        owner, name = action.rsplit("::", 1)
        for dt in reversed(self.chain(comp)):
            cq = self.qname_of(dt)
            if cq == owner:
                break
            oq = "%s::%s" % (cq, name)
            if getattr(self.types.get(oq), "is_override", False) \
                    and self._action_is_a(oq, action):
                return oq
        return action

    def _action_is_a(self, q: str, base: str) -> bool:
        seen = set()
        while q is not None and q not in seen:
            if q == base:
                return True
            seen.add(q)
            q = getattr(getattr(self.types.get(q), "super", None), "ref_name", None)
        return False


def build_comp_tree(layouts: CompLayouts, root: str) -> ScComponentTree:
    """The :class:`ScComponentTree` of root component *root*."""
    lay = layouts.get(root, loc=_loc(layouts.types.get(root)))
    tree = ScComponentTree(root=root, size=lay.size)
    tree.instances.append(ScCompInstance(id=0, path="", type_qname=root, base=0,
                                         size=lay.size, count=lay.count))
    by_inst: Dict[int, str] = {0: ""}
    for path, sub in sorted(lay.subs.items(), key=lambda kv: kv[1].inst):
        sl = layouts.get(sub.type_qname)
        parent = path.rsplit(".", 1)[0] if "." in path else ""
        pid = next(i for i, p in by_inst.items() if p == parent)
        tree.instances.append(ScCompInstance(
            id=sub.inst, path=path, type_qname=sub.type_qname, base=sub.slot,
            size=sl.size, count=sl.count, parent=pid))
        by_inst[sub.inst] = path
    tree.instances.sort(key=lambda i: i.id)
    for slot, (name, leaf) in enumerate(lay.slots):
        tree.fields.append(ScField(name=name, slot=slot, datatype=leaf.datatype,
                                   rand=False, loc=getattr(leaf.field, "loc", None)))

    # Initial values: each instance's own attributes, written against it.
    for inst in tree.instances:
        stmts = []
        for dt in layouts.chain(inst.type_qname):
            for f in getattr(dt, "fields", []) or []:
                if layouts.field_type(f) is not None:
                    continue
                # A struct attribute with its own initializer (a struct
                # literal) is one assignment; its leaves are its members.
                finit = getattr(f, "initial_value", None)
                if finit is not None:
                    stmts.append(StmtAssign(
                        targets=[E.ExprAttribute(value=E.TypeExprRefSelf(),
                                                 attr=f.name)],
                        value=finit))
                    continue
                done = set()
                for leaf in field_leaves(f, layouts.types):
                    init = getattr(leaf.field, "initial_value", None)
                    if init is None:
                        continue
                    # An array's leaves share its field: its initializer
                    # (an aggregate literal) is one assignment to the array.
                    path = tuple(leaf.path)
                    while path and path[-1].isdigit():
                        path = path[:-1]
                    if path in done:
                        continue
                    done.add(path)
                    target: Any = E.TypeExprRefSelf()
                    for p in path:
                        target = E.ExprAttribute(value=target, attr=p)
                    stmts.append(StmtAssign(targets=[target],
                                            value=prefix_self(init, path[:-1])))
                if f.name == "uid" and getattr(dt, "super", None) is None:
                    # The built-in uid (pssc ast2ir `_add_uid_fields`),
                    # above any action uid (a run counter from 1).
                    stmts.append(StmtAssign(
                        targets=[E.ExprAttribute(value=E.TypeExprRefSelf(),
                                                 attr="uid")],
                        value=E.ExprConstant(value=COMP_UID_BASE + inst.id)))
        if stmts:
            tree.init.append(ScCompInit(instance=inst.id, kind="init", stmts=stmts))
    for inst in tree.instances:
        fn = layouts.exec_block(inst.type_qname, "init_down")
        if fn is not None and fn.body:
            tree.init.append(ScCompInit(instance=inst.id, kind="init_down",
                                        stmts=list(fn.body)).copy_loc(fn))
    for inst in _post_order(tree):
        fn = layouts.exec_block(inst.type_qname, "init_up")
        if fn is not None and fn.body:
            tree.init.append(ScCompInit(instance=inst.id, kind="init_up",
                                        stmts=list(fn.body)).copy_loc(fn))
    # Around the root action: run_start top-down, run_end
    # bottom-up.
    for kind, order, blocks in (("run_start", tree.instances, tree.run_start),
                                ("run_end", _post_order(tree), tree.run_end)):
        for inst in order:
            fn = layouts.exec_block(inst.type_qname, kind)
            if fn is not None and fn.body:
                blocks.append(ScCompInit(instance=inst.id, kind=kind,
                                         stmts=list(fn.body)).copy_loc(fn))
    return tree


def _post_order(tree: ScComponentTree) -> List[ScCompInstance]:
    children: Dict[Optional[int], List[ScCompInstance]] = {}
    for inst in tree.instances:
        children.setdefault(inst.parent, []).append(inst)
    out: List[ScCompInstance] = []

    def walk(inst):
        for c in children.get(inst.id, []):
            walk(c)
        out.append(inst)
    walk(tree.instances[0])
    return out


__all__ = ["CompLayout", "CompLayouts", "Sub", "build_comp_tree"]
