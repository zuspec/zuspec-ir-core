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
construction; an array of channels has each element's under its index
(``c[1].$count``), and a struct element its leaves (``c.$buf0.x``). A
channel whose element is an array stays one opaque slot.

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
from ...stmt import StmtAnnAssign, StmtAssign, StmtReturn, StmtSuper
from ..validate import UnsupportedConstructError
from .layout import (Leaf, field_leaves, is_struct, prefix_self, resolve,
                     value_leaves)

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
    dt, names = f.datatype, [f.name]
    if (isinstance(dt, DataTypeArray) and dt.size and dt.size > 0
            and isinstance(dt.element_type, DataTypeChannel)):
        # an array of channels: each element's slots under its index (``ch[1].$count``)
        dt, names = dt.element_type, ["%s[%d]" % (f.name, i) for i in range(dt.size)]
    if not isinstance(dt, DataTypeChannel) or not dt.depth or dt.depth < 1:
        return None
    elem = dt.element_type
    if elem is None or isinstance(resolve(elem, types), DataTypeArray):
        return None
    out = []
    for n in names:
        out += [Leaf((n, "$count"), CHANNEL_INDEX, f, False),
                Leaf((n, "$head"), CHANNEL_INDEX, f, False)]
        for i in range(dt.depth):
            if is_struct(elem, types):
                # a struct element: its leaves under the buffer (``c.$buf0.x``)
                out += value_leaves(elem, types, (n, "$buf%d" % i), f, False)
            else:
                out.append(Leaf((n, "$buf%d" % i), elem, f, False))
    return out


#: the slot of a register group's address handle
HANDLE = "$handle"
#: the slot holding an instance's type tag, in a type whose functions a
#: derived type overrides: ``comp.f()`` dispatches on it at run time (INH.9)
TYPE_TAG = "$type"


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
    #: the multi-dimensional ones (PSS 3.1), by name: every dimension's size
    dims: Dict[str, List[int]] = dc.field(default_factory=dict)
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
        self._tags: Dict[int, bool] = {}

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
        while isinstance(dt, DataTypeArray):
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

    def tags_at(self, dt) -> bool:
        """Does component type *dt* hold the :data:`TYPE_TAG` slot? The
        first type of a chain that declares (or inherits) a function another
        type derived from it overrides does: the slot is then at the same
        place in every type below it."""
        cache = self._tags
        if id(dt) not in cache:
            chain = self.chain(self.qname_of(dt))
            cache[id(dt)] = (self._overridden(chain)
                             and not any(self.tags_at(b) for b in chain[:-1]))
        return cache[id(dt)]

    def _overridden(self, chain) -> bool:
        def names(t):
            return {f.name for f in getattr(t, "functions", []) or []
                    if not (getattr(f, "metadata", None) or {}).get("exec_kind")
                    and not (getattr(f, "metadata", None) or {}).get("static")}
        mine = set().union(*(names(t) for t in chain))
        if not mine:
            return False
        seen = []
        for t in self.types.values():
            if t is chain[-1] or not isinstance(t, DataTypeComponent) \
                    or any(t is s for s in seen):
                continue
            seen.append(t)
            try:
                sup = self.chain(self.qname_of(t))
            except (AssertionError, UnsupportedConstructError):
                continue        # a template's, over a parameter: never built

            at = next((i for i, s in enumerate(sup) if s is chain[-1]), None)
            if at is not None and any(names(s) & mine for s in sup[at + 1:]):
                return True
        return False

    def exec_block(self, qname: str, kind: str):
        """The ``exec`` block of *kind* type *qname* runs: its own, else the
        nearest base's."""
        for dt in reversed(self.chain(qname)):
            for fn in getattr(dt, "functions", []) or []:
                meta = getattr(fn, "metadata", None) or {}
                if meta.get("exec_kind") == kind:
                    return fn
        return None

    def exec_parts(self, qname: str, kind: str) -> List[Tuple[Any, List[Any]]]:
        """The blocks of *kind* type *qname* runs, in order, as ``(function,
        statements)``: :meth:`exec_block`, each top-level ``super;`` in it
        replaced by its base's parts (LRM 20.1.4.2). Each part runs as a
        block of its own, so a ``return;`` in a base's block ends that block
        only. A block split at a ``super;`` may hold no ``return;`` and no
        local declared before the ``super;``: neither would reach across the
        split."""
        chain = self.chain(qname)
        return self._parts(chain, len(chain) - 1, kind)

    def _parts(self, chain: List[Any], i: int, kind: str) -> List[Tuple[Any, List[Any]]]:
        fn = None
        while i >= 0 and fn is None:
            fn = next((f for f in getattr(chain[i], "functions", []) or []
                       if (getattr(f, "metadata", None) or {}).get("exec_kind") == kind),
                      None)
            i -= 1
        if fn is None or not fn.body:
            return []
        body = list(fn.body)
        if not any(isinstance(s, StmtSuper) for s in body):
            return [(fn, body)]
        ret = _find(body, StmtReturn)
        if ret is not None:
            raise UnsupportedConstructError(
                "`return;` in an exec %s that holds `super;` is not supported"
                % kind, loc=_loc(ret) or _loc(fn))
        last = max(k for k, s in enumerate(body) if isinstance(s, StmtSuper))
        for s in body[:last]:
            if isinstance(s, StmtAnnAssign) and isinstance(s.target, E.ExprRefLocal):
                raise UnsupportedConstructError(
                    "local %r declared before `super;` in exec %s is not "
                    "supported" % (s.target.name, kind), loc=_loc(s) or _loc(fn))
        out: List[Tuple[Any, List[Any]]] = []
        seg: List[Any] = []
        for s in body:
            if isinstance(s, StmtSuper):
                if seg:
                    out.append((fn, seg))
                seg = []
                out.extend(self._parts(chain, i, kind))
            else:
                seg.append(s)
        if seg:
            out.append((fn, seg))
        return out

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
            if self.tags_at(dt):
                lay.slots.append((TYPE_TAG, Leaf((TYPE_TAG,), CHANNEL_INDEX, None, False)))
            for f in getattr(dt, "fields", []) or []:
                tq = self.field_type(f)
                if tq is None:
                    for leaf in (channel_leaves(f, self.types)
                                 or field_leaves(f, self.types)):
                        lay.slots.append((leaf.name, leaf))
                    continue
                if isinstance(f.datatype, DataTypeArray):
                    dims, at = [], f.datatype
                    while isinstance(at, DataTypeArray):
                        if at.size is None or at.size < 0:
                            raise UnsupportedConstructError(
                                "component array %r has no static size" % f.name,
                                loc=_loc(f))
                        dims.append(at.size)
                        at = at.element_type
                    # A multi-dimensional array (PSS 3.1) is keyed row-major,
                    # ``codecs[i][j]``; ``arrays`` holds its outer size.
                    lay.arrays[f.name] = dims[0]
                    if len(dims) > 1:
                        lay.dims[f.name] = dims
                    keys = [f.name]
                    for n in dims:
                        keys = ["%s[%d]" % (k, i) for k in keys for i in range(n)]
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

    # -- instance refs (PSS 3.1 9.1.5.3) ---------------------------------------

    def instance_refs(self, root: str) -> Dict[Tuple[int, str], Tuple[Optional[int], Any]]:
        """Each ``instance ref`` field of *root*'s tree, by ``(instance,
        field)``: ``(target, loc)``, the instance ``init_down`` binds it to, or
        None while it is null. A ref is read statically: only a top-level
        ``a.r = b;`` (or ``= a.other_ref``) is followed; one assigned anywhere
        else has target ``-1``, unknown, with that assignment's location."""
        if root in getattr(self, "_irefs", {}):
            return self._irefs[root]
        lay = self.get(root)
        paths = {"": (0, root)}
        paths.update((p, (s.inst, s.type_qname)) for p, s in lay.subs.items())
        by_inst = {i: (p, t) for p, (i, t) in paths.items()}
        refs: Dict[Tuple[int, str], Tuple[Optional[int], Any]] = {}
        for i, (p, t) in sorted(by_inst.items()):
            for dt in self.chain(t):
                for f in getattr(dt, "fields", []) or []:
                    if (getattr(f, "pragmas", None) or {}).get("pss_instance") \
                            and self.field_type(f) is None:
                        refs[(i, f.name)] = (None, _loc(f))

        def chain(e) -> Optional[List[str]]:
            out: List[str] = []
            while isinstance(e, E.ExprAttribute):
                out.insert(0, e.attr)
                e = e.value
            return out if isinstance(e, E.TypeExprRefSelf) else None

        def ref_of(i: int, names: List[str]) -> Optional[Tuple[int, str]]:
            base = by_inst[i][0]
            owner = ".".join(([base] if base else []) + names[:-1])
            hit = paths.get(owner)
            return (hit[0], names[-1]) if hit and (hit[0], names[-1]) in refs else None

        def walk(i: int, s: Any, top: bool) -> None:
            if isinstance(s, StmtAssign) and len(s.targets) == 1:
                tc = chain(s.targets[0])
                key = ref_of(i, tc) if tc else None
                if key is not None:
                    vc = chain(s.value)
                    base = by_inst[i][0]
                    vpath = ".".join(([base] if base else []) + (vc or []))
                    vref = ref_of(i, vc) if vc else None
                    if not top or vc is None:
                        refs[key] = (-1, _loc(s))
                    elif vref is not None:
                        refs[key] = (refs[vref][0], _loc(s))
                    elif vpath in paths:
                        refs[key] = (paths[vpath][0], _loc(s))
                    else:
                        refs[key] = (-1, _loc(s))
                    return
            for v in (vars(s).values() if dc.is_dataclass(s) else ()):
                for x in (v if isinstance(v, list) else [v]):
                    if dc.is_dataclass(x) and not isinstance(x, type):
                        walk(i, x, False)

        if refs:
            for kind, order in (("init_down", sorted(by_inst)),
                                ("init_up", sorted(by_inst, reverse=True))):
                for i in order:
                    for _, stmts in self.exec_parts(by_inst[i][1], kind):
                        for s in stmts:
                            walk(i, s, True)
        self.__dict__.setdefault("_irefs", {})[root] = refs
        return refs

    def ref_contexts(self, root: str, at: int, comp: str, loc=None) -> List[int]:
        """The instances of type *comp* outside instance *at*'s subtree
        (in *root*'s tree) that an action of *at* may run in through
        ``instance ref`` fields (3.1 9.1.5.3): each bound instance's subtree,
        and the refs in that, in turn. A ref whose target is not static, or
        one that leads back to an instance holding it (9.1.5.3 b), is refused
        here, where it would be a context."""
        refs = self.instance_refs(root)
        if not refs:
            return []
        lay = self.get(root)
        types = {0: root}
        types.update((s.inst, s.type_qname) for s in lay.subs.values())
        span = lambda i: range(i, i + self.get(types[i]).count)
        seen = set(span(at))
        todo = list(span(at))
        out: List[int] = []
        while todo:
            i = todo.pop(0)
            for (holder, name), (t, rloc) in sorted(refs.items()):
                if holder != i or t is None:
                    continue
                if t == -1:
                    raise UnsupportedConstructError(
                        "instance ref %r is a possible action-traversal context, "
                        "but its target is not static: only a top-level "
                        "assignment in exec init_down is followed (9.1.5.3)"
                        % name, loc=rloc or loc)
                if holder in span(t):
                    raise UnsupportedConstructError(
                        "instance ref %r leads back to the instance that holds "
                        "it: a reference cycle in an action-traversal context "
                        "(9.1.5.3 b)" % name, loc=rloc or loc)
                for j in span(t):
                    if j not in seen:
                        seen.add(j)
                        todo.append(j)
                        if self.is_a(types[j], comp):
                            out.append(j)
        return out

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
    for kind, order in (("init_down", tree.instances),
                        ("init_up", _post_order(tree))):
        for inst in order:
            for fn, stmts in layouts.exec_parts(inst.type_qname, kind):
                tree.init.append(ScCompInit(instance=inst.id, kind=kind,
                                            stmts=stmts).copy_loc(fn))
    # Around the root action: run_start top-down, run_end
    # bottom-up.
    for kind, order, blocks in (("run_start", tree.instances, tree.run_start),
                                ("run_end", _post_order(tree), tree.run_end)):
        for inst in order:
            for fn, stmts in layouts.exec_parts(inst.type_qname, kind):
                blocks.append(ScCompInit(instance=inst.id, kind=kind,
                                         stmts=stmts).copy_loc(fn))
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


def _find(node: Any, cls: type) -> Any:
    """The first *cls* statement in *node* (a statement or a list), or None."""
    for x in (node if isinstance(node, (list, tuple)) else [node]):
        if isinstance(x, cls):
            return x
        if dc.is_dataclass(x) and not isinstance(x, type):
            for f in dc.fields(x):
                v = getattr(x, f.name)
                if isinstance(v, (list, tuple)) or (
                        dc.is_dataclass(v) and type(v).__name__.startswith("Stmt")):
                    hit = _find(v, cls)
                    if hit is not None:
                        return hit
    return None
