"""The action tree of an exported action, and its solve cones (P1.2).

**The tree (P1-D1).** Every action an activation can run -- the root, each
handle (an attribute ``B b1;``, an element of ``B bs[2];``, a declaration in
an activity block), each anonymous traversal site (``do B``), and each
iteration's instance under a labeled ``replicate`` -- is a node with its own
slot range in ONE flattened object. A node's slots are its type's layout
(``layout.object_layout``); its children follow it, in declaration order. So
an action type's subtree has the same shape wherever it is instantiated, and
the offset of a child from its parent is static (``ScInvoke.child_base``).
An action that traverses itself, directly or not, has no finite tree and is a
located error.

A site inside a loop (``repeat``, ``foreach``, an unlabeled ``replicate``) is
ONE node, reset on each iteration (13.4.8); only a labeled ``replicate``
names each iteration's instances (``R[0].#0``), so only it multiplies nodes,
and only with a constant count (O4).

**Components (P1.5, P1-D4).** Each node runs in a component instance: one
of its candidates, the instances of its action's component type in the
subtree of its parent's instance (9.1.5.1; none is a located error, LRM
Ex 51). With one candidate the instance is static, relative to the parent's.
With more, the node's ``comp`` is a variable of its cone, in a slot after
the action subtrees (``ScActionNode.comp_slot``), constrained to the
candidates (``ScopeConstraintKind.COMP``) and by a traversal's
``comp == X`` (a ``with``).

**The cones (P1-D2, P1-D3).** Every constraint that can be in force on the
activation -- each node type's own (and its struct attributes'), each
activity ``constraint`` (13.1.9), each inline ``with`` (13.1.4) -- is
resolved to slots of the object and tagged with when it holds. Nodes tied by a
constraint form a cone, an :class:`~...scenario.ScScopeProblem`. A node
nothing ties to another, with only its type's constraints, is in no cone: it
keeps the solve its coroutine already has.
"""
from __future__ import annotations

import bisect
import dataclasses as dc
from typing import Any, Dict, List, Optional, Tuple

from ... import expr as E
from ...expr_phase2 import ExprIfExp
from ...activity import (
    ActivityAnonTraversal, ActivityAtomic, ActivityBind, ActivityConstraint, ActivityDoWhile,
    ActivityFieldDecl, ActivityForeach, ActivityIfElse, ActivityMatch,
    ActivityParallel, ActivityRepeat, ActivityReplicate, ActivitySchedule, ActivitySchedulingConstraint,
    ActivitySelect, ActivitySequenceBlock, ActivityTraversal, ActivityWhileDo, MatchCase,
)
from ...data_type import DataTypeArray, DataTypeClass, DataTypeComponent, DataTypeRef
from ...fields import FieldKind
from ...scenario import (
    BUSY_WORD_BITS, ScActionNode, ScActionTree, ScActivityScope, ScBufferPick, ScClaim, ScPool,
    ScScopeConstraint, ScStateWrite,
    ScScopeProblem, ScScopeVar, ScTraversalSite, ScopeConstraintKind, ScopeKind,
)
from ...constraint import ConstraintExpr, ConstraintImplies, ConstraintSoft
from ..validate import UnsupportedConstructError
from . import defaults as D
from .constraints import (constraint_sites, default_path, expr_to_constraints, list_elem_domain,
                          mentions_prev, resolve_refs, slot_resolver, stmt_to_constraints,
                          type_constraints)
from .layout import resolve as _rtype
from .layout import (action_fields, domain_expr, is_ref, leaf_domain, object_layout, resolve,
                     struct_functions, subst_names, object_leaves)
from .flow_checks import FlowChecks, FlowProblem
from .flow_order import NO_LOOKAHEAD_CAUSES, FlowOrder, hidden
from .icl import IclTable
from .shapes import BUFFER, STREAM, ShapeTable
from .infer import MAX_DEPTH, MAX_SLOTS, InferPlanner
from .pools import PoolTable

_LOOPS = (ActivityRepeat, ActivityForeach, ActivityDoWhile, ActivityWhileDo)


def _runs_once(s) -> bool:
    """Does loop *s* surely run its body: a do-while, or a positive constant
    count?"""
    if isinstance(s, ActivityDoWhile):
        return True
    count = getattr(s, "count", None)
    return (isinstance(s, (ActivityRepeat, ActivityReplicate))
            and isinstance(count, E.ExprConstant)
            and isinstance(count.value, int) and count.value > 0)


#: ``ScNodeArray.count_kind`` (replicate design §3.2): a constant; a count
#: with a capacity that reads a rand attribute (SOLVED) or none (KNOWN); or
#: a count with no capacity (UNBOUNDED).
CONST, SOLVED, KNOWN, UNBOUNDED = "const", "solved", "known", "unbounded"
#: The largest capacity a non-constant count may get (design D5): a bound
#: above it is no bound.
CAPACITY_MAX = 64
#: ``ScNodeArray.realization`` (§3.3): one node per copy, or one reused node;
#: or one node per copy up to the capacity, copy k run only when k < count
#: (BOUNDED, §3.7).
UNROLL, LOOP, BOUNDED = "unroll", "loop", "bounded"


def _has_guard(c, count, k) -> bool:
    """Does constraint *c* contain ``count > k`` (the guard that copy k of
    a BOUNDED label array exists)?"""
    if (isinstance(c, E.ExprBin) and c.op == E.BinOp.Gt and c.lhs == count
            and isinstance(c.rhs, E.ExprConstant) and c.rhs.value == k):
        return True
    if dc.is_dataclass(c) and not isinstance(c, type):
        for f in dc.fields(c):
            v = getattr(c, f.name)
            for y in (v if isinstance(v, list) else [v]):
                if dc.is_dataclass(y) and _has_guard(y, count, k):
                    return True
    return False


@dc.dataclass
class ScNodeArray:
    """The one record of a ``replicate`` site (replicate design §3.2): every
    consumer (the walker, the lowering) reads its realization from here
    rather than re-testing the statement."""
    site: Any                                   # the ActivityReplicate
    count: Any                                  # the count expression
    count_kind: str                             # CONST | SOLVED | KNOWN | UNBOUNDED
    capacity: Optional[int]                     # n for CONST; an upper bound; or None
    realization: str                            # UNROLL | LOOP | BOUNDED
    coupling: Tuple[str, ...] = ()              # why it is coupled, or ()
    floor: int = 0                              # a lower bound of the count

    @property
    def const(self) -> Optional[int]:
        return self.capacity if self.count_kind == CONST else None

    @property
    def copies(self) -> Optional[int]:
        """How many copies are laid out: the count (UNROLL) or the
        capacity (BOUNDED); None for LOOP."""
        return self.capacity if self.realization in (UNROLL, BOUNDED) else None


def _path(e) -> Optional[Tuple[str, ...]]:
    """``self.a.b`` -> ``("a", "b")``; anything else None."""
    out: List[str] = []
    while isinstance(e, E.ExprAttribute):
        out.append(e.attr)
        e = e.value
    return tuple(reversed(out)) if out and isinstance(e, E.TypeExprRefSelf) else None


def _int(e) -> Optional[int]:
    if isinstance(e, E.ExprConstant) and isinstance(e.value, int) \
            and not isinstance(e.value, bool):
        return e.value
    return None


def _leaf_bounds(leaves, constraints, types) -> Dict[Tuple[str, ...], list]:
    """``path -> [lo, hi, rand]`` for each scalar leaf: its declared range,
    narrowed by the unary constraints in *constraints* (``self.n < 4``,
    ``self.n in [2..4]``, and their ``&&``) that hold unconditionally."""
    out: Dict[Tuple[str, ...], list] = {}
    for leaf in leaves or []:
        try:
            d = leaf_domain(leaf, types)
        except UnsupportedConstructError:
            continue
        if d.runs:
            lo, hi = d.runs[0][0], d.runs[-1][1]
        elif d.signed:
            lo, hi = -(1 << (d.width - 1)), (1 << (d.width - 1)) - 1
        else:
            lo, hi = 0, (1 << d.width) - 1
        out[tuple(leaf.path)] = [lo, hi, bool(leaf.rand)]

    def narrow(p, lo=None, hi=None):
        b = out.get(p)
        if b is None:
            return
        if lo is not None:
            b[0] = max(b[0], lo)
        if hi is not None:
            b[1] = min(b[1], hi)

    flip = {"Lt": "Gt", "LtE": "GtE", "Gt": "Lt", "GtE": "LtE", "Eq": "Eq"}

    def visit(e):
        if isinstance(e, E.ExprBin):
            op = getattr(e.op, "name", None)
            if op == "And":
                visit(e.lhs), visit(e.rhs)
                return
            p, v = _path(e.lhs), _int(e.rhs)
            if p is None or v is None:
                p, v, op = _path(e.rhs), _int(e.lhs), flip.get(op)
            if p is None or v is None:
                return
            if op == "Lt":
                narrow(p, hi=v - 1)
            elif op == "LtE":
                narrow(p, hi=v)
            elif op == "Gt":
                narrow(p, lo=v + 1)
            elif op == "GtE":
                narrow(p, lo=v)
            elif op == "Eq":
                narrow(p, v, v)
        elif isinstance(e, getattr(E, "ExprIn", ())) and \
                isinstance(getattr(e, "container", None), E.ExprRangeList):
            p = _path(e.value)
            bounds = []
            for r in e.container.ranges:
                lo = _int(r.lower)
                hi = lo if r.upper is None else _int(r.upper)
                if lo is None or hi is None:
                    return
                bounds.append((lo, hi))
            if p is not None and bounds:
                narrow(p, min(b[0] for b in bounds), max(b[1] for b in bounds))

    for fn in constraints or []:
        for st in getattr(fn, "body", None) or []:
            if isinstance(st, (ConstraintImplies, ConstraintSoft)):
                continue
            e = getattr(st, "expr", None)
            if e is not None:
                visit(e)
    return out


def count_capacity(count, leaves, constraints=None, types=None,
                   cap_max: int = CAPACITY_MAX) -> Tuple[Optional[int], bool]:
    """``(capacity, rand)`` of non-constant replicate count *count* (design
    §3.2 "Capacity"): the largest value it can take, from the declared
    ranges of the attributes it reads (*leaves*, the action's
    ``layout.Leaf`` list) narrowed by *constraints*, through ``+ - *``;
    None when unknown or above *cap_max*. *rand*: it reads a rand
    attribute."""
    r, rand = _count_interval(count, leaves, constraints, types)
    if r is None or r[1] > cap_max:
        return None, rand
    return max(0, r[1]), rand


def count_floor(count, leaves, constraints=None, types=None) -> int:
    """A lower bound (>= 0) of replicate count *count*, as for
    `count_capacity`; 0 when unknown."""
    r, _ = _count_interval(count, leaves, constraints, types)
    return max(0, r[0]) if r is not None else 0


def _count_interval(count, leaves, constraints, types):
    """``((lo, hi) or None, rand)`` of *count* (see `count_capacity`)."""
    bounds = _leaf_bounds(leaves, constraints, types)
    rand = [False]

    def iv(e) -> Optional[Tuple[int, int]]:
        v = _int(e)
        if v is not None:
            return v, v
        p = _path(e)
        if p is not None:
            b = bounds.get(p)
            if b is None or b[0] > b[1]:
                return None
            rand[0] = rand[0] or b[2]
            return b[0], b[1]
        if isinstance(e, E.ExprBin):
            op = getattr(e.op, "name", None)
            a, b = iv(e.lhs), iv(e.rhs)
            if a is None or b is None:
                return None
            if op == "Add":
                return a[0] + b[0], a[1] + b[1]
            if op == "Sub":
                return a[0] - b[1], a[1] - b[0]
            if op == "Mult":
                ps = [x * y for x in a for y in b]
                return min(ps), max(ps)
        return None

    return iv(count), rand[0]


def node_array(s, branches_of: Optional[str] = None, leaves=None,
               constraints=None, types=None) -> ScNodeArray:
    """Classify replicate *s*. With an iteration label (``R[]``) each copy
    has its own nodes: UNROLL for a constant count, BOUNDED (``capacity``
    copies, copy k run when k < count) for a count with a capacity; else
    the copies share one reused node (LOOP). A coupled unlabeled site was
    already rewritten by `_unroll_coupled_loops`.

    A non-constant count gets a capacity (`count_capacity`) from *leaves*
    and *constraints*, its action's slots and constraint blocks, when given.

    *branches_of* (``"select"``, ``"parallel"``, ``"schedule"``): *s* sits
    directly inside one, so its copies become that statement's branches
    (UNROLL, coupled by it), which needs a constant count."""
    count = s.count
    if isinstance(count, E.ExprConstant) and isinstance(count.value, int):
        kind, cap = CONST, count.value
    else:
        cap, rand = (count_capacity(count, leaves, constraints, types)
                     if leaves is not None else (None, False))
        kind = UNBOUNDED if cap is None else (SOLVED if rand else KNOWN)
    floor = (min(cap, count_floor(count, leaves, constraints, types))
             if kind in (SOLVED, KNOWN) else 0)
    if branches_of is not None:
        if kind != CONST:
            raise UnsupportedConstructError(
                "replicate directly inside %s expands into one branch per "
                "copy, so its count must be a constant" % branches_of,
                loc=_loc(s))
        return ScNodeArray(s, count, kind, cap, UNROLL, (branches_of,))
    if s.label is not None:
        if kind in (SOLVED, KNOWN):
            return ScNodeArray(s, count, kind, cap, BOUNDED, ("label",), floor)
        if kind != CONST:
            raise _cap_refusal(s, "its iteration label (%s[]) gives each copy "
                               "its own nodes" % s.label)
        return ScNodeArray(s, count, kind, cap, UNROLL, ("label",))
    return ScNodeArray(s, count, kind, cap, LOOP, (), floor)


def _count_text(e) -> str:
    """Source-like text of replicate count *e*, for messages."""
    v = _int(e)
    if v is not None:
        return str(v)
    p = _path(e)
    if p is not None:
        return ".".join(p)
    if isinstance(e, E.ExprRefLocal):
        return e.name
    ops = {"Add": "+", "Sub": "-", "Mult": "*", "Div": "/"}
    if isinstance(e, E.ExprBin) and getattr(e.op, "name", None) in ops:
        return "%s %s %s" % (_count_text(e.lhs), ops[e.op.name], _count_text(e.rhs))
    return "<expression>"


def _cap_refusal(s, reason: str, cap_max: int = CAPACITY_MAX):
    """E-cap (design §4): replicate *s* needs a capacity it has not got."""
    line = getattr(_loc(s), "line", None)
    where = " at line %d" % line if line else ""
    return UnsupportedConstructError(
        "replicate%s needs a bounded count because %s; its count '%s' has no "
        "upper bound below %d (constrain its domain, e.g. rand int in [0..8])"
        % (where, reason, _count_text(s.count), cap_max), loc=_loc(s))


def _reads_prev(*xs) -> bool:
    """Whether a constraint of action or state type *xs* (the last item
    is the type table) reads a state object's ``prev`` (13.3)."""
    types = xs[-1]

    def walk(x) -> bool:
        if isinstance(x, E.ExprAttribute) and x.attr == "prev":
            return True
        if dc.is_dataclass(x) and not isinstance(x, type):
            return any(walk(y) for f in dc.fields(x)
                       for y in (getattr(x, f.name) if isinstance(getattr(x, f.name), list)
                                 else [getattr(x, f.name)]))
        return False
    return any(walk(s) for dt in xs[:-1] for fn in struct_functions(dt, types)
               if (getattr(fn, "metadata", None) or {}).get("_is_constraint")
               for s in getattr(fn, "body", []) or [])


def _loc(n):
    return getattr(n, "loc", None)


def _is_eq_zero(c, slot: int) -> bool:
    """*c* is ``slot == 0`` (``false``)."""
    e = getattr(c, "expr", None) if isinstance(c, ConstraintExpr) else None
    return (isinstance(e, E.ExprBin) and e.op == E.BinOp.Eq
            and isinstance(e.lhs, E.ExprRefField) and e.lhs.index == slot
            and isinstance(e.rhs, E.ExprConstant) and not e.rhs.value)


def _is_action_type(dt: Any) -> bool:
    return (isinstance(dt, DataTypeClass) and not isinstance(dt, DataTypeComponent)
            and getattr(dt, "flow_kind", None) is None)


# --------------------------------------------------------------------------- #
# Per-type layout: the same wherever the type is instantiated
# --------------------------------------------------------------------------- #

@dc.dataclass
class _Decl:
    """A child an action type declares."""
    key: str                  # its path element(s): "b1", "bs[1]", "#0", "R[0].#0"
    type_qname: str
    rel_base: int = 0         # its subtree's offset from the parent's base
    scope: int = 0            # local scope declaring it (0: the activity)


@dc.dataclass
class _Site:
    """A traversal statement of the type's activity."""
    stmt: Any
    key: Optional[str]        # the child it traverses; None: no single one
    scope: int                # local scope holding it
    names: Dict[str, str]     # handle name -> key, where the statement is
    iters: Tuple[int, ...] = ()   # its labeled-replicate iteration(s)
    consts: Dict[str, int] = dc.field(default_factory=dict)  # their index vars
    indices: Tuple[str, ...] = ()  # the index variables of the loops around it


@dc.dataclass
class _Constraint:
    stmt: ActivityConstraint
    scope: int
    names: Dict[str, str]
    consts: Dict[str, int] = dc.field(default_factory=dict)
    #: 3d2: the if branch scope whose being blocked puts it in force
    blocked: Optional[int] = None


@dc.dataclass
class _Bind:
    """An activity ``bind`` (11.9): its operands are one object."""
    stmt: ActivityBind
    scope: int
    names: Dict[str, str]
    consts: Dict[str, int] = dc.field(default_factory=dict)


@dc.dataclass
class TypeLayout:
    """The static layout of one action type's subtree.

    ``scopes`` are the type's activity blocks in walk order, local index 0 the
    activity itself: ``(kind, local parent)``.
    """
    qname: str
    dt: Any
    own: list                                   # layout.Leaf, slot order
    types: Any = None                           # the type table
    decls: List[_Decl] = dc.field(default_factory=list)
    sites: List[_Site] = dc.field(default_factory=list)
    constraints: List[_Constraint] = dc.field(default_factory=list)
    binds: List[_Bind] = dc.field(default_factory=list)
    scopes: List[Tuple[ScopeKind, Optional[int]]] = dc.field(default_factory=list)
    fields: Dict[str, str] = dc.field(default_factory=dict)  # handle field -> key
    size: int = 0
    #: (id(block), part) -> local scope index, for the scenario pass to mark
    #: the statements that open each block (``ScSeq.scope``, ...)
    scope_of: Dict[Tuple[int, Any], int] = dc.field(default_factory=dict)
    #: P5.7: guarded copies of a bounded replicate that are branches of a
    #: parallel: ``(parallel scope, then scope, else scope, replicate id,
    #: count, k)``, scopes local to the layout
    copy_guards: List[Tuple[int, int, int, int, Any, int]] = dc.field(default_factory=list)
    #: SELECT_BRANCH local scope -> its select's first branch scope (bug 26:
    #: which branches are alternatives of one select)
    select_of: Dict[int, int] = dc.field(default_factory=dict)
    #: handle array -> its sizes, outermost first, when it has more than one
    #: dimension (PSS 3.1 ``A a[3][2]``); a traversal's index is row-major
    dims: Dict[str, Tuple[int, ...]] = dc.field(default_factory=dict)
    #: id(ActivityReplicate) -> its ScNodeArray, one per site
    node_arrays: Dict[int, ScNodeArray] = dc.field(default_factory=dict)

    def node_array(self, s) -> ScNodeArray:
        """The record of replicate site *s*, made on first use."""
        rec = self.node_arrays.get(id(s))
        if rec is None or rec.site is not s:
            rec = self.node_arrays[id(s)] = node_array(
                s, leaves=self.own,
                constraints=type_constraints(self.dt, self.types), types=self.types)
        return rec

    def elem_key(self, base: str, handle: str, flat: int) -> str:
        """The node key of element *flat* (row-major) of handle array
        *handle*, named *base* in the scope: ``a[1][0]``."""
        dims = self.dims.get(handle)
        if not dims:
            return "%s[%d]" % (base, flat)
        subs = []
        for n in reversed(dims):
            subs.append(flat % n)
            flat //= n
        return base + "".join("[%d]" % i for i in reversed(subs))

    def _site(self, stmt, iters=()) -> Optional[_Site]:
        found = [s for s in self.sites if s.stmt is stmt and s.iters == tuple(iters)]
        return found[0] if len(found) == 1 and found[0].key is not None else None

    def child_base(self, stmt, iters=()) -> Optional[int]:
        """``ScInvoke.child_base`` of traversal *stmt* (in labeled-replicate
        iteration *iters*), or None if it has no single node."""
        site = self._site(stmt, iters)
        if site is None:
            return None
        for d in self.decls:
            if d.key == site.key:
                return d.rel_base
        return None

    def site_index(self, stmt, iters=()) -> Optional[int]:
        """``ScInvoke.site``: the traversal's index among the sites that have
        a node, in walk order -- the order ``TreeBuilder`` numbers them."""
        site = self._site(stmt, iters)
        if site is None:
            return None
        keyed = [s for s in self.sites if s.key is not None]
        return next(i for i, s in enumerate(keyed) if s is site)

    def scope(self, block, part=()) -> Optional[int]:
        """The local scope *block* (with *part*: ``"then"``/``"else"``, a
        replicate iteration) opens."""
        return self.scope_of.get((id(block), part))


class Layouts:
    """Every action type's :class:`TypeLayout`, computed once."""

    def __init__(self, types: Dict[str, Any]):
        self.types = types
        self._done: Dict[str, TypeLayout] = {}
        self._open: List[str] = []
        #: why a type has no layout (``try_get`` returned None)
        self.errors: Dict[str, UnsupportedConstructError] = {}

    def get(self, qname: str, loc=None) -> TypeLayout:
        lay = self._done.get(qname)
        if lay is not None:
            return lay
        if qname in self._open:
            chain = " -> ".join(self._open[self._open.index(qname):] + [qname])
            raise UnsupportedConstructError(
                "action %r traverses itself (%s): a recursive activity has no "
                "finite action tree" % (qname, chain), loc=loc)
        self._open.append(qname)
        try:
            lay = self._build(qname)
        finally:
            self._open.pop()
        self._done[qname] = lay
        return lay

    def try_get(self, qname: Optional[str]) -> Optional[TypeLayout]:
        """The layout, or None if there is none (no such action, or one that
        is recursive -- refused where a tree is built)."""
        if qname is None or not _is_action_type(self.types.get(qname)):
            return None
        try:
            return self.get(qname)
        except UnsupportedConstructError as e:
            self.errors[qname] = e
            return None

    # -- building -----------------------------------------------------------

    def subtree(self, qname: str) -> List[Tuple[str, int, Any]]:
        """Every slot of *qname*'s subtree: ``(path name, slot relative to
        its base, layout.Leaf)``. The type's own leaves, then each child's
        subtree under its key (``b1.x``, ``#0.s.f``)."""
        lay = self.get(qname)
        out = [(leaf.name, i, leaf) for i, leaf in enumerate(lay.own)]
        for d in lay.decls:
            for name, slot, leaf in self.subtree(d.type_qname):
                out.append(("%s.%s" % (d.key, name), d.rel_base + slot, leaf))
        return out

    def handle_type(self, f) -> Optional[str]:
        """The action type of handle field *f*, or None if it is not one."""
        tq = getattr(f, "type_qname", None)
        if tq is None:
            dt = f.datatype
            while isinstance(dt, DataTypeArray):
                dt = dt.element_type
            if isinstance(dt, DataTypeRef):
                tq = dt.ref_name
        return tq if _is_action_type(self.types.get(tq)) else None

    def _build(self, qname: str) -> TypeLayout:
        dt = self.types[qname]
        lay = TypeLayout(qname=qname, dt=dt, types=self.types,
                         own=object_layout(action_fields(dt, self.types), self.types))
        for f in action_fields(dt, self.types):
            tq = self.handle_type(f)
            if tq is None:
                continue
            lay.fields[f.name] = f.name
            if isinstance(f.datatype, DataTypeArray):
                dims = _array_dims(f.datatype)
                if any(n is None or n < 0 for n in dims):
                    raise UnsupportedConstructError(
                        "handle array %r has no static size" % f.name, loc=_loc(f))
                if len(dims) > 1:
                    lay.dims[f.name] = dims
                # Nested arrays row-major: `a[0][0]`, `a[0][1]`, `a[1][0]`, ...
                for i in range(_prod(dims)):
                    lay.decls.append(_Decl(lay.elem_key(f.name, f.name, i), tq))
            else:
                lay.decls.append(_Decl(f.name, tq))
        act = getattr(dt, "activity_ir", None)
        if act is not None:
            lay.scopes.append((ScopeKind.ACTIVITY, None))
            stmts = act.stmts if isinstance(act, ActivitySequenceBlock) else [act]
            sizes = {f.name: _prod(_array_dims(f.datatype))
                     for f in action_fields(dt, self.types)
                     if isinstance(f.datatype, DataTypeArray)
                     and self.handle_type(f) is not None}
            if sizes:
                # `foreach (a[i])` over `A a[3][2]` counts the rows: 3.
                outer = {f.name: f.datatype.size for f in action_fields(dt, self.types)
                         if f.name in sizes}
                _pick_elements(stmts, sizes, {}, outer)
            _expand_bounded_branches(stmts, lay.node_array)
            _unroll_coupled_loops(stmts, lambda r: lay.node_array(r).capacity)
            if not isinstance(act, ActivitySequenceBlock):
                dt.activity_ir = stmts[0]
            w = _Walker(self, lay)
            w.sched_cons = scheduling_constraints(stmts)
            top = w.walk(stmts, "", [dict(lay.fields)], 0)
            # Paths into named sub-activities, from outside the action
            # (11.8.3); the top activity scope itself is unnamed.
            lay.fields.update((k, v) for k, v in top.items() if "." in k)
        rel = len(lay.own)
        for d in lay.decls:
            d.rel_base = rel
            rel += self.get(d.type_qname, loc=_loc(dt)).size
        lay.size = rel
        return lay


def _calls(e) -> bool:
    """Whether expression *e* holds a function call anywhere."""
    if isinstance(e, E.ExprCall):
        return True
    if dc.is_dataclass(e):
        for f in dc.fields(e):
            v = getattr(e, f.name)
            for x in (v if isinstance(v, list) else [v]):
                if isinstance(x, E.Expr) and _calls(x):
                    return True
    return False


def _select_lookahead(s) -> Optional[E.Expr]:
    """Lookahead over a ``select`` whose every branch opens with activity
    constraints (``select { d1; d2; }``, LRM 16.4.11, Ex 157): the values
    chosen before it must leave one branch's constraints satisfiable, so
    ``(g1 && c1...) || (g2 && c2...)`` holds in the select's own scope.
    Each branch's constraints are those in its body (through plain
    ``sequence`` blocks), each of which must hold if it is taken. None when a branch has none (it is then always
    possible), or one is a soft, dist, unique or foreach."""
    if s.allow_none:
        return None
    arms = []
    for br in s.branches:
        if br.infeasible is not None:
            continue
        conj = [] if br.guard is None else [br.guard]
        body = list(br.body)
        while body:
            st = body.pop(0)
            if isinstance(st, ActivitySequenceBlock):
                body[:0] = st.stmts
            elif isinstance(st, ActivityConstraint):
                for e in st.constraints:
                    if isinstance(e, E.ExprCall):
                        return None
                    conj.append(e)
        if len(conj) == (br.guard is not None):
            return None
        arms.append(conj[0] if len(conj) == 1 else E.ExprBool(op=E.BoolOp.And, values=conj))
    if not arms:
        return None
    return arms[0] if len(arms) == 1 else E.ExprBool(op=E.BoolOp.Or, values=arms)


def _array_dims(dt) -> Tuple[int, ...]:
    """The sizes of nested array type *dt*, outermost first."""
    dims = []
    while isinstance(dt, DataTypeArray):
        dims.append(dt.size)
        dt = dt.element_type
    return tuple(dims)


def _prod(dims) -> int:
    n = 1
    for d in dims:
        n *= d
    return n


def _fold_index(e):
    """A row-major index ``i*2 + j`` folded to a constant once its names
    are fixed (an unrolled loop iteration), else *e* itself."""
    if isinstance(e, E.ExprBin) and e.op in (E.BinOp.Add, E.BinOp.Mult):
        lhs, rhs = _fold_index(e.lhs), _fold_index(e.rhs)
        if isinstance(lhs, E.ExprConstant) and isinstance(rhs, E.ExprConstant) \
                and isinstance(lhs.value, int) and isinstance(rhs.value, int):
            return E.ExprConstant(value=lhs.value + rhs.value if e.op is E.BinOp.Add
                                  else lhs.value * rhs.value)
    return e


def _pick_elements(stmts, sizes: Dict[str, int], counts: Dict[str, int],
                   outer: Optional[Dict[str, int]] = None) -> None:
    """Rewrite, in place, each traversal ``aa[i]`` of a handle array with a
    computed index into ``match (i) { [0]: aa[0]; ... }``.

    Each element of a handle array is its own node of the action tree; a
    computed index picks one at run time. *counts* holds the constant counts
    of the ``repeat (i : N)`` loops around, so an index that would run past
    the array is refused here (an out-of-range index is an error, 8.8.2).
    """
    for k, s in enumerate(stmts):
        if isinstance(s, ActivityTraversal) and s.handle in sizes \
                and isinstance(s.index, E.ExprBin):
            s = stmts[k] = dc.replace(s, index=_fold_index(s.index))
            if isinstance(s.index, E.ExprConstant) and s.index.value >= sizes[s.handle]:
                raise UnsupportedConstructError(
                    "an element past the end of the handle array %r (%d elements) "
                    "is traversed" % (s.handle, sizes[s.handle]), loc=_loc(s))
        if isinstance(s, ActivityTraversal) and s.index is not None \
                and s.handle in sizes and not (
                    isinstance(s.index, E.ExprConstant) and isinstance(s.index.value, int)):
            n = sizes[s.handle]
            var = (s.index.name if isinstance(s.index, E.ExprRefLocal) else
                   s.index.attr if isinstance(s.index, E.ExprAttribute)
                   and isinstance(s.index.value, E.TypeExprRefSelf) else None)
            if var in counts and counts[var] > n:
                raise UnsupportedConstructError(
                    "%s[%s] runs past the end of the handle array %r (size %d): "
                    "the loop counts to %d" % (s.handle, var, s.handle, n, counts[var]),
                    loc=_loc(s))
            cases = [MatchCase(pattern=E.ExprConstant(value=i),
                               body=[dc.replace(s, index=E.ExprConstant(value=i))])
                     for i in range(n)]
            m = ActivityMatch(subject=s.index, cases=cases)
            for n_ in [m] + cases + [c.body[0] for c in cases]:
                n_.loc = getattr(s, "loc", None)
            stmts[k] = m
            continue
        coll = getattr(s, "collection", None)
        if isinstance(s, ActivityForeach) and isinstance(coll, E.ExprAttribute) \
                and isinstance(coll.value, E.TypeExprRefSelf) and coll.attr in sizes:
            # `foreach (h : aa)` over a handle array: a counted loop of its
            # size, the body's `h` already read as `aa[<index>]`.
            s = stmts[k] = ActivityRepeat(
                count=E.ExprConstant(value=(outer or sizes)[coll.attr]),
                index_var=s.index_var, body=s.body, loc=getattr(s, "loc", None))
        if isinstance(s, ActivityRepeat):
            if s.index_var and _indexes_handles(s.body, s.index_var, sizes):
                # The index picks a different element, a different node, on
                # each iteration. A loop body's nodes are reset on each
                # iteration (13.4.8), so `c[i]` in one body would leave no
                # element committed for the next to be constrained against:
                # unroll it, as a labeled `replicate` is, one block per
                # iteration with the index fixed.
                if not (isinstance(s.count, E.ExprConstant)
                        and isinstance(s.count.value, int)):
                    raise UnsupportedConstructError(
                        "a loop whose index %r picks elements of a handle array "
                        "must have a constant count" % s.index_var, loc=_loc(s))
                n, h = _index_bound(s.body, s.index_var, sizes)
                if h is not None and s.count.value > n:
                    raise UnsupportedConstructError(
                        "%s[%s] runs past the end of the handle array %r (size %d): "
                        "the loop counts to %d" % (h, s.index_var, h, n, s.count.value),
                        loc=_loc(s))
                its = [ActivitySequenceBlock(
                    stmts=subst_names(list(s.body), {s.index_var: i}),
                    loc=getattr(s, "loc", None)) for i in range(s.count.value)]
                stmts[k] = ActivitySequenceBlock(stmts=its, loc=getattr(s, "loc", None))
                for it in its:
                    _pick_elements(it.stmts, sizes, counts, outer)
                continue
            c = dict(counts)
            if s.index_var:
                c.pop(s.index_var, None)
                if isinstance(s.count, E.ExprConstant) and isinstance(s.count.value, int):
                    c[s.index_var] = s.count.value
            _pick_elements(s.body, sizes, c, outer)
            continue
        if isinstance(s, ActivityReplicate):
            _check_replicate_elements(s, sizes)
            c = dict(counts)
            if s.index_var:
                c.pop(s.index_var, None)
                if isinstance(s.count, E.ExprConstant) and isinstance(s.count.value, int):
                    c[s.index_var] = s.count.value
            _pick_elements(s.body, sizes, c, outer)
            continue
        for attr in ("stmts", "body", "if_body", "else_body"):
            sub = getattr(s, attr, None)
            if isinstance(sub, list):
                _pick_elements(sub, sizes, counts, outer)
        for br in getattr(s, "branches", None) or []:
            _pick_elements(getattr(br, "body", None) or [], sizes, counts, outer)
        for case in getattr(s, "cases", None) or []:
            _pick_elements(case.body, sizes, counts, outer)


def _self_roots(x, out: set) -> set:
    """The names ``n`` of every ``self.n...`` path under expression *x*."""
    if isinstance(x, E.ExprAttribute) and isinstance(x.value, E.TypeExprRefSelf):
        out.add(x.attr)
    if isinstance(x, (list, tuple)):
        for y in x:
            _self_roots(y, out)
    elif dc.is_dataclass(x) and not isinstance(x, type):
        for f in dc.fields(x):
            if f.name not in ("loc", "provenance", "doc", "doc_trailing", "ref"):
                _self_roots(getattr(x, f.name), out)
    return out


def _body_constraint_roots(body) -> set:
    """The outer names the constraints of loop body *body* read: its
    activity constraints and the ``with`` blocks of its traversals."""
    out: set = set()
    for s in _activity_stmts(body):
        if isinstance(s, ActivityConstraint):
            _self_roots(s.constraints, out)
        _self_roots(getattr(s, "inline_constraints", None) or [], out)
    return out


def _expand_bounded_branches(stmts, lay_rec) -> None:
    """A ``replicate`` with a non-constant count directly inside a
    ``parallel`` or ``schedule`` (left there by lower.py
    `_expand_select_replicates`): its copies are that statement's own
    branches (L3). With a capacity (*lay_rec*: replicate -> its
    `ScNodeArray`) they are BOUNDED (design §3.7): ``capacity`` branches, branch k
    ``if (count > k) { body }`` (unguarded below the count's lower
    bound), so an inactive copy is an empty branch.
    That is a member that does nothing, which a join of all branches (or
    none) ignores. ``join_first``/``join_select``/``join_branch`` would count
    it as a finished branch, so there the block becomes one alternative per
    possible count (`_join_alternatives`). Without a capacity, refused
    (E-cap) until SPAWN (P5.5). In place."""
    from ...activity import JoinKind
    while True:
        sel = next(((br, x) for _, _, x in _stmt_slots(stmts)
                    if isinstance(x, ActivitySelect)
                    for br in x.branches
                    if len(br.body) == 1 and isinstance(br.body[0], ActivityReplicate)), None)
        if sel is not None:
            _select_alternatives(sel[1], sel[0], lay_rec)
            continue
        found = next(((lst, i, x) for lst, i, x in _stmt_slots(stmts)
                      if isinstance(x, (ActivityParallel, ActivitySchedule))
                      and any(isinstance(st, ActivityReplicate) for st in x.stmts)), None)
        if found is None:
            return
        lst, pos, x = found
        kind = "parallel" if isinstance(x, ActivityParallel) else "schedule"
        if x.join_spec is not None and x.join_spec.kind in (
                JoinKind.FIRST, JoinKind.SELECT, JoinKind.BRANCH):
            lst[pos] = _join_alternatives(x, kind, lay_rec)
            continue
        out = []
        for st in x.stmts:
            if not isinstance(st, ActivityReplicate):
                out.append(st)
                continue
            loc = _loc(st)
            _stray_stmt_label(st, kind)
            rec = lay_rec(st)
            n = rec.capacity
            if n is None:
                raise _cap_refusal(st, "its copies are the branches of the "
                                   "enclosing %s" % kind)
            for i in range(n):
                one = _branch_copy(st, i)
                if i < rec.floor:
                    out.append(one)
                    continue
                guard = ActivityIfElse(
                    condition=E.ExprBin(lhs=_deep_copy_stmts([st.count])[0], op=E.BinOp.Gt,
                                        rhs=E.ExprConstant(value=i)),
                    if_body=[one], else_body=[], loc=loc)
                if kind == "parallel":
                    # P5.7: the count is limited by the locks the copies need
                    guard.copy_guard = (id(st), st.count, i)
                if st.label is not None:
                    # copy `R[i]` of a BOUNDED label array: its scope is a
                    # replicate iteration, as in a sequence (`_Walker._stmt`),
                    # so a constraint naming it stays in force and implies
                    # it exists (D3) rather than lapsing with the branch
                    guard.bounded_copy = True
                out.append(guard)
        x.stmts = out


def _select_alternatives(x, br, lay_rec) -> None:
    """Branch *br* of ``select`` *x* is a lone ``replicate`` with a
    non-constant count (left by lower.py `_expand_select_replicates`, P5.4):
    its copies are alternatives of the select (LRM 11.4.4), only the live
    ones (k < count) eligible. With a capacity they are BOUNDED: branch k
    has *br*'s weight and guard ``br.guard && count > k`` (no count term
    below the count's lower bound). Count 0 with no other branch enabled is
    the select's no-branch error, as for any guards. Without a capacity,
    refused (E-cap). In place."""
    import copy
    st = br.body[0]
    _stray_stmt_label(st, "select")
    rec = lay_rec(st)
    n = rec.capacity
    if n is None:
        raise _cap_refusal(st, "its copies are the branches of the "
                           "enclosing select")
    out = []
    for i in range(n):
        g = None if br.guard is None else copy.deepcopy(br.guard)
        if i >= rec.floor:
            live = E.ExprBin(lhs=_deep_copy_stmts([st.count])[0], op=E.BinOp.Gt,
                             rhs=E.ExprConstant(value=i))
            g = live if g is None else E.ExprBool(op=E.BoolOp.And, values=[g, live])
        out.append(dc.replace(br, guard=g, weight=copy.deepcopy(br.weight),
                              body=[_branch_copy(st, i)]))
    k = next(j for j, b in enumerate(x.branches) if b is br)
    x.branches[k:k + 1] = out


def _stray_stmt_label(st, kind: str) -> None:
    """Refuse ``L: replicate (n) {...}`` (a statement label, no ``R[]``)
    directly inside *kind*: its copies are the enclosing statement's
    branches, so ``L`` names nothing (as lower.py `_replicate_copies`)."""
    if st.label is None and getattr(st, "stmt_label", None) is not None:
        raise UnsupportedConstructError(
            "a label on a replicate (%s:) directly inside %s needs an "
            "iteration label (%s: replicate (N) R[]: ...): its copies become "
            "the %s's own branches" % (st.stmt_label, kind, st.stmt_label, kind),
            loc=_loc(st))


def _branch_copy(st, i: int):
    """Copy *i* of replicate *st* as one statement, a branch of the
    enclosing parallel/schedule. With an iteration label it is the named
    sub-activity ``R[i]`` (``L.R[i]``), as lower.py `_replicate_copies` names
    a constant count's copies, so ``R[i].h`` reaches it (P5.3); the site's
    BOUNDED record (from the caller's ``lay_rec``) stays in the layout for
    ``R.size()``, ``foreach`` and the D3 existence constraint."""
    body = (subst_names(list(st.body), {st.index_var: i})
            if st.index_var else _deep_copy_stmts(st.body))
    if st.label is not None:
        name = "%s[%d]" % (st.label, i)
        if getattr(st, "stmt_label", None) is not None:
            name = "%s.%s" % (st.stmt_label, name)
        return ActivitySequenceBlock(stmts=list(body), label=name, loc=_loc(st))
    return (body[0] if len(body) == 1 else
            ActivitySequenceBlock(stmts=body, loc=_loc(st)))


def _stmt_slots(stmts):
    """Every activity statement under *stmts*, depth first, as
    ``(list, index, stmt)``: the list that holds it, so it can be replaced."""
    for i, s in enumerate(stmts or []):
        yield stmts, i, s
        for attr in ("stmts", "body", "if_body", "else_body"):
            sub = getattr(s, attr, None)
            if isinstance(sub, list):
                yield from _stmt_slots(sub)
        for br in getattr(s, "branches", None) or []:
            yield from _stmt_slots(getattr(br, "body", None))
        for case in getattr(s, "cases", None) or []:
            yield from _stmt_slots(getattr(case, "body", None))


def _join_alternatives(x, kind: str, lay_rec):
    """``parallel``/``schedule`` *x* with a ``join_first``/``join_select``/
    ``join_branch`` and a BOUNDED replicate among its branches (P5.2): an
    inactive copy must not be a branch at all, or it would finish first and
    count. So *x* becomes ``if (count == floor) {x with floor copies} else if
    ... else {x with capacity copies}``: each alternative a copy of *x* whose
    replicate is that many plain branches, so the join (count, branch
    indices) sees only the live copies. Further replicates in *x* stay in
    each alternative for the caller's next round."""
    import copy
    loc = _loc(x)
    if getattr(x, "label", None) is not None or getattr(x, "stmt_label", None) is not None:
        raise UnsupportedConstructError(
            "a labeled %s with a join specification over a replicate with a "
            "non-constant count is not yet supported" % kind, loc=loc)
    k = next(i for i, st in enumerate(x.stmts) if isinstance(st, ActivityReplicate))
    st = x.stmts[k]
    _stray_stmt_label(st, kind)
    rec = lay_rec(st)
    n = rec.capacity
    if n is None:
        raise _cap_refusal(st, "its copies are the branches of the "
                           "enclosing %s" % kind)
    alts = []
    for m in range(rec.floor, n + 1):
        copies = [_branch_copy(st, i) for i in range(m)]
        alt = copy.copy(x)
        alt.stmts = (_deep_copy_stmts(x.stmts[:k]) + copies
                     + _deep_copy_stmts(x.stmts[k + 1:]))
        alt.join_spec = copy.deepcopy(x.join_spec)
        alts.append((m, alt))
    out = alts[-1][1]
    for m, alt in reversed(alts[:-1]):
        out = ActivityIfElse(
            condition=E.ExprBin(lhs=_deep_copy_stmts([st.count])[0], op=E.BinOp.Eq,
                                rhs=E.ExprConstant(value=m)),
            if_body=[alt], else_body=[out], loc=loc)
    return out


def _unroll_coupled_loops(stmts, lay_cap=None) -> None:
    """Risk K1 (replicate design §3.3 rule 2): a loop body is one reused node
    per traversal, so a constraint in the body over a node the activity
    traverses *later* would see the last iteration only. Rewrite, in place,
    such an unlabeled ``replicate`` with a constant count into one block per
    copy (UNROLL), as a labeled one is; refuse such a ``repeat`` (D7) and
    such a ``replicate`` with a non-constant count and no capacity. With a
    capacity (*lay_cap*: replicate -> its capacity or None) the copies are
    BOUNDED: copy k sits in ``if (count > k)``."""
    while _unroll_one_coupled(stmts, lay_cap):
        pass


def _unroll_one_coupled(stmts, lay_cap=None) -> bool:
    """One rewrite of `_unroll_coupled_loops`; True if it changed *stmts*
    (the copies are new statements, so the caller starts again)."""
    order = list(_activity_stmts(stmts))
    pos = {id(s): k for k, s in enumerate(order)}

    def later(end: int) -> set:
        return {n for s in order[end:]
                for n in (getattr(s, "label", None), getattr(s, "handle", None))
                if n is not None}

    def coupled(s) -> set:
        inner = list(_activity_stmts(s.body))
        end = pos[id(s)] + len(inner) + 1
        own = {n for t in inner
               for n in (getattr(t, "label", None), getattr(t, "handle", None)) if n}
        return (_body_constraint_roots(s.body) - own) & later(end)

    def visit(xs) -> bool:
        for k, s in enumerate(xs):
            rec = node_array(s) if isinstance(s, ActivityReplicate) \
                and s.label is None else None
            loop = isinstance(s, ActivityRepeat) or (rec is not None
                                                     and rec.realization == LOOP)
            names = coupled(s) if loop and id(s) in pos else set()
            if names:
                what = "replicate" if rec is not None else "repeat"
                which = ", ".join(sorted(names))
                const = rec is not None and rec.count_kind == CONST
                if what == "repeat":
                    raise UnsupportedConstructError(
                        "a constraint in this repeat body reads %s, traversed after "
                        "the loop: each iteration would need its own node, but repeat "
                        "iterations reuse one; use replicate with a constant count, "
                        "or move the constraint" % which, loc=_loc(s))
                n = rec.const if const else (lay_cap(s) if lay_cap else None)
                if n is None:
                    raise _cap_refusal(
                        s, "a constraint in its body reads %s, traversed after the "
                        "replicate, so every copy must be solved with it" % which)
                its = [ActivitySequenceBlock(
                    stmts=subst_names(list(s.body), {s.index_var: i}) if s.index_var
                    else _deep_copy_stmts(s.body),
                    loc=getattr(s, "loc", None)) for i in range(n)]
                if not const:
                    # BOUNDED (§3.7): copy i runs, and binds the later node,
                    # only when i < count.
                    its = [ActivityIfElse(
                        condition=E.ExprBin(lhs=s.count, op=E.BinOp.Gt,
                                            rhs=E.ExprConstant(value=i)),
                        if_body=[b], else_body=[], loc=getattr(s, "loc", None))
                        for i, b in enumerate(its)]
                xs[k] = ActivitySequenceBlock(stmts=its, loc=getattr(s, "loc", None),
                                              label=getattr(s, "stmt_label", None))
                return True
            subs = [getattr(s, a, None) for a in ("stmts", "body", "if_body", "else_body")]
            subs += [getattr(b, "body", None) for b in getattr(s, "branches", None) or []]
            subs += [getattr(c, "body", None) for c in getattr(s, "cases", None) or []]
            if any(visit(sub) for sub in subs if isinstance(sub, list)):
                return True
        return False

    return visit(stmts)


def _deep_copy_stmts(stmts):
    import copy
    return copy.deepcopy(list(stmts))


def _index_name(x) -> Optional[str]:
    return (x.name if isinstance(x, E.ExprRefLocal) else
            x.attr if isinstance(x, E.ExprAttribute)
            and isinstance(x.value, E.TypeExprRefSelf) else None)


def _indexes_handles(body, var: str, sizes: Dict[str, int]) -> bool:
    """Whether a traversal in *body* indexes a handle array by *var*."""
    return any(isinstance(s, ActivityTraversal) and s.handle in sizes
               and var in _index_names(s.index) for s in _activity_stmts(body))


def _index_names(x) -> set:
    """The names in index *x*, a row-major ``i*2 + j`` included."""
    if isinstance(x, E.ExprBin):
        return _index_names(x.lhs) | _index_names(x.rhs)
    name = _index_name(x)
    return {name} if name else set()


def _check_replicate_elements(r, sizes: Dict[str, int]) -> None:
    """Refuse, for a ``replicate`` with a constant count, a copy whose
    ``c[e(i)]`` names an element past the end of the handle array, and two
    copies that traverse the same element (LRM 11.5.1.1 g, 11.3.1.1 c)."""
    if not (isinstance(r.count, E.ExprConstant) and isinstance(r.count.value, int)):
        return
    line = getattr(_loc(r), "line", None)
    where = " at line %d" % line if line else ""
    seen: Dict[Tuple[str, int], int] = {}
    for i in range(r.count.value):
        body = subst_names(list(r.body), {r.index_var: i}) if r.index_var else r.body
        for t in _copy_traversals(body):
            if not (isinstance(t, ActivityTraversal) and t.handle in sizes
                    and t.index is not None):
                continue
            k = _fold_index(t.index)
            if not (isinstance(k, E.ExprConstant) and isinstance(k.value, int)):
                continue
            k = k.value
            if k >= sizes[t.handle]:
                raise UnsupportedConstructError(
                    "%s[%d] does not exist: the handle array %r has %d elements, and "
                    "copy %d of the replicate%s traverses it"
                    % (t.handle, k, t.handle, sizes[t.handle], i, where), loc=_loc(t))
            j = seen.setdefault((t.handle, k), i)
            if j != i:
                raise UnsupportedConstructError(
                    "handle '%s[%d]' traversed by copies %d and %d of the replicate%s "
                    "(LRM 11.5.1.1 g, 11.3.1.1 c)" % (t.handle, k, j, i, where),
                    loc=_loc(t))


def _copy_traversals(stmts):
    """The traversals under *stmts* that one copy may run: of a ``match`` on
    a constant (``c[i]`` already picked, with ``i`` fixed), only the case it
    selects."""
    for s in stmts or []:
        subj = _fold_index(s.subject) if isinstance(s, ActivityMatch) else None
        if isinstance(subj, E.ExprConstant):
            for case in s.cases or []:
                p = getattr(case, "pattern", None)
                if isinstance(p, E.ExprConstant) and p.value == subj.value:
                    yield from _copy_traversals(case.body)
            continue
        yield s
        for attr in ("stmts", "body", "if_body", "else_body"):
            sub = getattr(s, attr, None)
            if isinstance(sub, list):
                yield from _copy_traversals(sub)
        for br in getattr(s, "branches", None) or []:
            yield from _copy_traversals(getattr(br, "body", None))
        for case in getattr(s, "cases", None) or []:
            yield from _copy_traversals(getattr(case, "body", None))


def _index_bound(body, var: str, sizes: Dict[str, int]) -> Tuple[int, Optional[str]]:
    """The size and name of the smallest handle array *body* indexes by
    *var*: the count the loop may not exceed (8.8.2)."""
    return min(((sizes[s.handle], s.handle) for s in _activity_stmts(body)
                if isinstance(s, ActivityTraversal) and s.handle in sizes
                and _index_name(s.index) == var), default=(0, None))


def _activity_stmts(stmts):
    """Every activity statement under *stmts*, depth first."""
    for s in stmts or []:
        yield s
        for attr in ("stmts", "body", "if_body", "else_body"):
            sub = getattr(s, attr, None)
            if isinstance(sub, list):
                yield from _activity_stmts(sub)
        for br in getattr(s, "branches", None) or []:
            yield from _activity_stmts(getattr(br, "body", None))
        for case in getattr(s, "cases", None) or []:
            yield from _activity_stmts(getattr(case, "body", None))


def schedule_members(s) -> list:
    """The members of ``schedule`` *s*: its statements that are not
    activity constraints, binds or declarations."""
    return [st for st in s.stmts
            if not isinstance(st, (ActivityConstraint, ActivityBind, ActivityFieldDecl,
                                   ActivitySchedulingConstraint))]


def scheduling_constraints(stmts) -> list:
    """The ``constraint sequence|parallel`` statements anywhere in an
    activity (LRM 16.2); each applies to the schedule its targets are in."""
    return [st for st in _activity_stmts(stmts)
            if isinstance(st, ActivitySchedulingConstraint)]


def _target_path(e) -> Optional[List[str]]:
    names = []
    while isinstance(e, E.ExprAttribute):
        names.append(e.attr)
        e = e.value
    return names[::-1] or None


def traversed_names(stmts) -> set:
    """The labels and handles of every statement an activity traverses or
    labels, at any depth: a scheduling-constraint target not in it is never
    traversed, and its constraint holds vacuously (LRM 16.2 d)."""
    out = set()
    for st in _activity_stmts(stmts):
        out |= {getattr(st, "label", None), getattr(st, "handle", None)} - {None}
    return out


def live_target(t, traversed) -> bool:
    """Whether scheduling-constraint target *t* may be traversed: anything
    but a plain name missing from *traversed*."""
    p = _target_path(t)
    return not (p and len(p) == 1 and p[0] not in traversed)


_BRANCHY = (ActivityIfElse, ActivitySelect, ActivityMatch, ActivitySequenceBlock)


def _branch_names(m) -> set:
    """The labels and handles under schedule member *m* that it reaches at
    most once: through ``if``, ``select``, ``match`` and sequence blocks, not
    loops nor nested ``parallel``/``schedule`` blocks."""
    out = set()
    if not isinstance(m, _BRANCHY):
        return out
    subs = []
    for attr in ("stmts", "if_body", "else_body"):
        sub = getattr(m, attr, None)
        if isinstance(sub, list):
            subs.extend(sub)
    for br in list(getattr(m, "branches", None) or []) + \
            list(getattr(m, "cases", None) or []):
        subs.extend(getattr(br, "body", None) or [])
    for st in subs:
        out |= {getattr(st, "label", None), getattr(st, "handle", None)} - {None}
        out |= _branch_names(st)
    return out


def schedule_order(members, cons, traversed=None) -> Tuple[list, list, set]:
    """What the scheduling constraints *cons* ask of these schedule
    *members*: ``sequence`` edges ``(i, j)``, ``parallel`` member lists, and
    the ids of the constraints that apply here. A constraint applies when
    one of its targets names a member (its label, or its traversed handle),
    or a statement a member reaches in one of its branches; a ``sequence``
    target in a branch orders the whole member. A target not in
    *traversed* (the activity's :func:`traversed_names`) is never traversed
    and is dropped (LRM 16.2 d). v0 needs every other target to name a
    member of this schedule (LRM 16.2: not one traversed more than once,
    nor a member's sub-action)."""
    names: Dict[str, int] = {}
    twice = set()
    for i, m in enumerate(members):
        for n in {getattr(m, "label", None), getattr(m, "handle", None)} - {None}:
            if n in names:
                twice.add(n)
            names[n] = i
    nested: Dict[str, int] = {}
    for i, m in enumerate(members):
        for n in _branch_names(m):
            if n in nested or n in names:
                twice.add(n)
            nested[n] = i
    before, together, used = [], [], set()
    for c in cons:
        paths = [_target_path(t) for t in c.targets]
        if traversed is not None:
            paths = [p for p in paths
                     if not (p and len(p) == 1 and p[0] not in traversed)]
        if not any(p and (p[0] in names or p[0] in nested) for p in paths):
            continue
        idx, seen_in = [], {}
        for p in paths:
            if p is None or len(p) != 1 or (p[0] not in names and p[0] not in nested):
                raise UnsupportedConstructError(
                    "scheduling constraint target %r is not a member of the same "
                    "schedule; relating sub-actions of compound members, or members "
                    "of different blocks, needs their activities to synchronize "
                    "with each other: not supported (LRM 16.2)"
                    % ".".join(p or ["?"]), loc=_loc(c))
            if p[0] in twice:
                raise UnsupportedConstructError(
                    "scheduling constraint target %r is traversed more than once "
                    "(LRM 16.2 c)" % p[0], loc=_loc(c))
            i = names[p[0]] if p[0] in names else nested[p[0]]
            if p[0] in nested and c.is_parallel:
                raise UnsupportedConstructError(
                    "parallel constraint target %r is inside schedule member %d; "
                    "only whole members can be made to start together"
                    % (p[0], i + 1), loc=_loc(c))
            other = seen_in.setdefault(i, p[0])
            if other != p[0]:
                raise UnsupportedConstructError(
                    "scheduling constraint targets %r and %r are in the same "
                    "schedule member %d; ordering within a member is not "
                    "supported yet" % (other, p[0], i + 1), loc=_loc(c))
            idx.append(i)
        used.add(id(c))
        if c.is_parallel:
            together.append(idx)
        else:
            before.extend((a, b) for a, b in zip(idx, idx[1:]) if a != b)
    return before, together, used


def plan_of_schedule(s, cons, types, traversed=None):
    """``schedule`` *s*'s members, their plan (xf/plan) under the
    scheduling constraints *cons* of the activity, and the ids of those that
    apply to *s*. Raises the plan's errors (CycleError, ParallelError)."""
    from ..plan import plan_schedule
    members = schedule_members(s)
    before, together, used = schedule_order(members, cons, traversed)
    plan = plan_schedule(schedule_footprints(members, types), before, together)
    return members, plan, used


def schedule_footprints(members, types) -> list:
    """The :class:`~..plan.Footprint` of each schedule member: the flow
    objects and resources the actions it traverses (directly or through a
    compound action's activity) exchange and claim, by type identity.
    Raises for a member with a flow-object reference of no known kind."""
    from ..plan import Footprint
    out = []
    for m in members:
        fp, seen = Footprint(), set()
        for st in _activity_stmts([m]):
            qname = getattr(st, "type_qname", None)
            if isinstance(st, (ActivityTraversal, ActivityAnonTraversal)) \
                    and qname is not None:
                why = _footprint(qname, types, seen, fp)
                if why is not None:
                    raise UnsupportedConstructError(
                        "schedule with interacting members (%s) needs the "
                        "planner (P3/P4, design D4)" % why, loc=_loc(st))
        out.append(fp)
    return out


def _footprint(qname: str, types, seen: set, fp) -> Optional[str]:
    """Add what action *qname* (and what its activity traverses) reads,
    writes and claims to *fp*; why it cannot be planned, or None."""
    if qname in seen:
        return None
    seen.add(qname)
    dt = types.get(qname)
    chain = dt
    while chain is not None:
        for f in getattr(chain, "fields", []) or []:
            if f.kind not in (FieldKind.Input, FieldKind.Output,
                              FieldKind.Lock, FieldKind.Share):
                continue
            ft = f.datatype
            if isinstance(ft, DataTypeArray):       # lock R r[2]
                ft = ft.element_type
            if getattr(ft, "ref_name", None) is not None:
                ft = types.get(ft.ref_name)
            tname = id(ft)          # the object type, by identity
            if f.kind in (FieldKind.Lock, FieldKind.Share):
                (fp.res_lock if f.kind == FieldKind.Lock else fp.res_share).add(tname)
                continue
            fk = getattr(getattr(ft, "flow_kind", None), "name", None)
            out = f.kind == FieldKind.Output
            if fk == "BUFFER":
                (fp.buf_out if out else fp.buf_in).add(tname)
            elif fk == "STATE":
                (fp.state_out if out else fp.state_in).add(tname)
            elif fk == "STREAM":
                (fp.stream_out if out else fp.stream_in).add(tname)
            else:
                return "%s has flow-object reference %r" % (qname, f.name)
        sup = getattr(chain, "super", None)
        chain = types.get(getattr(sup, "ref_name", None))
    act = getattr(dt, "activity_ir", None)
    for st in _activity_stmts(act.stmts if act is not None else []):
        sub = (st.type_qname if isinstance(
            st, (ActivityTraversal, ActivityAnonTraversal)) else None)
        if sub is not None:
            why = _footprint(sub, types, seen, fp)
            if why is not None:
                return why
    return None


class _Walker:
    """One walk of a type's activity: its declarations, traversal sites,
    activity constraints and blocks."""

    def __init__(self, layouts: Layouts, lay: TypeLayout):
        self.layouts = layouts
        self.lay = lay
        self.anon: Dict[str, int] = {}
        #: the activity's scheduling constraints (LRM 16.2)
        self.sched_cons: list = []
        #: the index variables of the (unrolled-at-run-time) loops being walked
        self.loop_vars: List[str] = []
        #: the names each finished ``walk`` declared, for the statement that
        #: opened it
        self.opened: List[Dict[str, str]] = []

    def _scope(self, kind: ScopeKind, parent: int, block=None, part=None) -> int:
        self.lay.scopes.append((kind, parent))
        idx = len(self.lay.scopes) - 1
        if block is not None:
            self.lay.scope_of[(id(block), part)] = idx
        return idx

    def _key(self, want: str) -> str:
        taken = {d.key for d in self.lay.decls}
        key, n = want, 1
        while key in taken:
            key, n = "%s@%d" % (want, n), n + 1
        return key

    @staticmethod
    def _names(chain) -> Dict[str, str]:
        out: Dict[str, str] = {}
        for scope in chain:
            out.update(scope)
        return out

    def walk(self, stmts, prefix: str, chain, scope: int, iters=(), consts=None) -> dict:
        chain = chain + [{}]
        for s in stmts or []:
            self.stmt(s, prefix, chain, scope, iters, consts or {})
        self.opened.append(chain[-1])
        return chain[-1]

    def stmt(self, s, prefix, chain, scope, iters=(), consts=None) -> None:
        # A labeled block is a named sub-activity (11.8.3): the handles
        # declared directly in it are `label.h` in the enclosing scope, and
        # its own named sub-activities `label.inner.h`. An unnamed block
        # passes on only the named paths.
        mark = len(self.opened)
        self._stmt(s, prefix, chain, scope, iters, consts)
        inner, self.opened[mark:] = self.opened[mark:], []
        label = getattr(s, "label", None)
        rep = isinstance(s, ActivityReplicate) and label is not None
        # `L: replicate (N) R[]: S` is a named sub-activity `L` holding the
        # copies: its paths are `L.R[i].h`. Without `R[]` the copies share
        # one walk, so (as unlabeled) only the dotted paths pass on.
        if isinstance(s, ActivityReplicate):
            outer = getattr(s, "stmt_label", None)
        else:
            outer, label = label, None
        for i, names in enumerate(inner):
            for k, v in names.items():
                if rep:
                    k = "%s[%d].%s" % (label, i, k)
                elif "." not in k and isinstance(s, ActivityReplicate):
                    continue
                if outer is not None:
                    chain[-1]["%s.%s" % (outer, k)] = v
                elif "." in k:
                    chain[-1][k] = v

    def _stmt(self, s, prefix, chain, scope, iters=(), consts=None) -> None:
        consts = consts or {}
        lay = self.lay
        if isinstance(s, ActivityFieldDecl):
            if s.type_qname is not None:
                key = self._key(prefix + s.field.name)
                lay.decls.append(_Decl(key, s.type_qname, scope=scope))
                chain[-1][s.field.name] = key
            return
        if isinstance(s, ActivityAnonTraversal):
            tq = s.type_qname
            if tq is None and _is_action_type(self.layouts.types.get(s.action_type)):
                tq = s.action_type
            if tq is None:
                return                          # the pass refuses it
            if s.label is not None:
                key = self._key(prefix + s.label)
                # `l1: do A;` names its action `l1` in the block (11.8):
                # `l1.val` in a constraint or a `with` after it is that node.
                chain[-1][s.label] = key
            else:
                n = self.anon.get(prefix, 0)
                self.anon[prefix] = n + 1
                key = self._key("%s#%d" % (prefix, n))
            lay.decls.append(_Decl(key, tq, scope=scope))
            lay.sites.append(_Site(s, key, scope, self._names(chain), tuple(iters),
                                   dict(consts), tuple(self.loop_vars)))
            return
        if isinstance(s, ActivityTraversal):
            base = self._names(chain).get(s.handle)
            key = base
            if base is not None and s.index is not None:
                idx = s.index
                key = (lay.elem_key(base, s.handle, idx.value)
                       if isinstance(idx, E.ExprConstant) and isinstance(idx.value, int)
                       else None)
            if key is not None \
                    and any(o.key == key and o.scope == scope and o.iters == tuple(iters)
                            for o in lay.sites):
                # 11.3.1.1 c: a named handle is traversed once in a
                # sequential/parallel/schedule scope (O-P1-3: and which
                # traversal would a constraint over it see?). A block of its
                # own is a new scope entry that resets it (13.4.8).
                raise UnsupportedConstructError(
                    "handle %r is traversed again in the same activity scope "
                    "(LRM 11.3.1.1 c); traverse it in a block of its own "
                    "(13.4.8)" % s.handle, loc=_loc(s))
            lay.sites.append(_Site(s, key, scope, self._names(chain), tuple(iters),
                                   dict(consts), tuple(self.loop_vars)))
            return
        if isinstance(s, ActivityConstraint):
            lay.constraints.append(_Constraint(s, scope, self._names(chain), dict(consts)))
            return
        if isinstance(s, ActivityBind):
            lay.binds.append(_Bind(s, scope, self._names(chain), dict(consts)))
            return
        if isinstance(s, ActivityReplicate) and lay.node_array(s).copies is not None:
            for i in range(lay.node_array(s).copies):
                it = tuple(iters) + (i,)
                sub = self._scope(ScopeKind.REPLICATE_ITER, scope, s, it)
                ic = dict(consts, **({s.index_var: i} if s.index_var else {}))
                self.walk(s.body, "%s%s[%d]." % (prefix, s.label, i), chain, sub, it, ic)
            return
        if isinstance(s, ActivityReplicate) or isinstance(s, _LOOPS):
            kind = (ScopeKind.LOOP_BODY_CERTAIN if _runs_once(s)
                    else ScopeKind.LOOP_BODY)
            iv = getattr(s, "index_var", None)
            self.loop_vars.append(iv)
            try:
                self.walk(s.body, prefix, chain, self._scope(kind, scope, s, iters),
                          iters, consts)
            finally:
                self.loop_vars.pop()
            return
        kinds = {ActivitySequenceBlock: ScopeKind.SEQUENCE,
                 ActivityParallel: ScopeKind.PARALLEL,
                 ActivitySchedule: ScopeKind.SCHEDULE,
                 ActivityAtomic: ScopeKind.ATOMIC}
        if isinstance(s, ActivitySchedule):
            # Members the planner ties (xf/plan) run as one sequence, so
            # each such group is a SEQUENCE scope: its members are ordered,
            # not concurrent. A member the planner refuses is reported, with
            # its location, by the scenario pass.
            sched = self._scope(ScopeKind.SCHEDULE, scope, s, iters)
            where: Dict[int, int] = {}
            try:
                members, plan, _ = plan_of_schedule(s, self.sched_cons,
                                                    self.layouts.types)
                for gi, group in enumerate(plan.groups):
                    if len(group) > 1:
                        sub = self._scope(ScopeKind.SEQUENCE, sched, s,
                                          ("group", gi) + tuple(iters))
                        where.update((id(members[i]), sub) for i in group)
            except Exception:
                where = {}
            for st in s.stmts:
                self.walk([st], prefix, chain, where.get(id(st), sched), iters, consts)
            return
        if type(s) in kinds:
            self.walk(s.stmts, prefix, chain,
                      self._scope(kinds[type(s)], scope, s, iters), iters, consts)
            return
        if isinstance(s, ActivitySelect):
            first = None
            for br in s.branches:
                sub = self._scope(ScopeKind.SELECT_BRANCH, scope, br, iters)
                first = sub if first is None else first
                self.lay.select_of[sub] = first
                if br.infeasible is None:       # a branch that can never run has no nodes
                    self.walk(br.body, prefix, chain, sub, iters, consts)
            either = _select_lookahead(s)
            if either is not None:
                self.lay.constraints.append(_Constraint(
                    ActivityConstraint(constraints=[either]), scope,
                    self._names(chain), dict(consts)))
            return
        cg = getattr(s, "copy_guard", None) if isinstance(s, ActivityIfElse) else None
        if cg is not None and self.lay.scopes[scope][0] != ScopeKind.PARALLEL:
            cg = None
        if isinstance(s, ActivityIfElse) and getattr(s, "bounded_copy", False):
            # a guarded copy `R[k]` under parallel (`_expand_bounded_branches`)
            then = self._scope(ScopeKind.REPLICATE_ITER, scope, s, ("then",) + tuple(iters))
            self.walk(s.if_body, prefix, chain, then, iters, consts)
            other = self._scope(ScopeKind.IF_ELSE, scope, s, ("else",) + tuple(iters))
            if cg is not None:
                self.lay.copy_guards.append((scope, then, other) + tuple(cg))
            return
        if isinstance(s, ActivityIfElse):
            then = self._scope(ScopeKind.IF_THEN, scope, s, ("then",) + tuple(iters))
            self.walk(s.if_body, prefix, chain, then, iters, consts)
            other = self._scope(ScopeKind.IF_ELSE, scope, s, ("else",) + tuple(iters))
            if cg is not None:
                self.lay.copy_guards.append((scope, then, other) + tuple(cg))
            self.walk(s.else_body, prefix, chain, other, iters, consts)
            if not iters and not _calls(s.condition):
                # 3d2: a branch no chain can feed is not taken when the
                # condition is still free (IF_BLOCKED)
                arms = [(E.ExprUnary(op=E.UnaryOp.Not, operand=s.condition), then)]
                if s.else_body:
                    arms.append((s.condition, other))
                for e, br in arms:
                    self.lay.constraints.append(_Constraint(
                        ActivityConstraint(constraints=[e]), scope,
                        self._names(chain), dict(consts), blocked=br))
            return
        if isinstance(s, ActivityMatch):
            for case in s.cases:
                self.walk(case.body, prefix, chain,
                          self._scope(ScopeKind.MATCH_CASE, scope, case, iters), iters, consts)
            return
        # Anything else holds no action and no constraint the tree needs; the
        # scenario pass lowers or refuses it.


# --------------------------------------------------------------------------- #
# The tree of one export, and its cones
# --------------------------------------------------------------------------- #

class _Find:
    """Union-find over node ids."""

    def __init__(self):
        self.up: Dict[int, int] = {}

    def find(self, x: int) -> int:
        self.up.setdefault(x, x)
        while self.up[x] != x:
            self.up[x] = self.up[self.up[x]]
            x = self.up[x]
        return x

    def union(self, a: int, b: int) -> None:
        self.up[self.find(a)] = self.find(b)


def _owner(qname: str) -> str:
    """The component type an action is declared in."""
    return qname.rsplit("::", 1)[0]


class TreeBuilder:
    """Builds the :class:`ScActionTree` of one exported action."""

    def __init__(self, layouts: Layouts, comps=None, root_comp: Optional[str] = None,
                 claims=None, problems: Optional[Dict[str, Any]] = None):
        self.layouts = layouts
        #: each action type's own solve problem, for the shape table
        #: (shapes.py), through which a buffer input or an unpartnered
        #: stream is inferred (G4d); None: as if every type had none
        self.problems = problems if problems is not None else {}
        #: ``comp_tree.CompLayouts``; None: every node runs in instance 0
        self.comps = comps
        self.root_comp = root_comp
        #: executor claims (24.6.2.3): ``claims(action type, instance id,
        #: [claim trait type, ...], loc)`` -> the ``(executor id, instance
        #: id)`` of each member of the group a claim of the action matches
        #: there; it raises for a claim that matches none (the backend's
        #: executor groups). None: claims are not assigned
        self.claims = claims

    def _reads_prev(self, adt, sdt) -> bool:
        """``_reads_prev`` of an action and a state type, memoized."""
        key = (id(adt), id(sdt))
        got = self._rp_memo.get(key)
        if got is None or got[0] is not adt or got[1] is not sdt:
            got = self._rp_memo[key] = (adt, sdt, _reads_prev(adt, sdt, self.layouts.types))
        return got[2]

    def build(self, root: str, qname: str) -> ScActionTree:
        self.tree = ScActionTree(root=root, type_qname=qname)
        self._slots_memo: Dict[int, tuple] = {}
        self._prev_memo: Dict[int, tuple] = {}
        self._rp_memo: Dict[tuple, tuple] = {}
        self._lay: Dict[int, TypeLayout] = {}
        self._scope_base: Dict[int, int] = {}
        self._child: Dict[Tuple[int, str], int] = {}
        self._site_src: Dict[int, _Site] = {}
        dt = self.layouts.types.get(qname)
        lay = self.layouts.get(qname, loc=_loc(dt))
        self._node(lay, 0, "", None, None, None, _loc(dt))
        self.tree.size = lay.size
        # A node choosing among instances holds its choice in a slot of its own.
        self._aux: Dict[int, int] = {}
        #: nodes solved in a cone even with nothing tying them to another
        self._needs_cone: set = set()
        #: (node, key) -> the slot past the subtrees holding a value its
        #: constraints read: ``comp.<path>`` (key: the path), or a loop's
        #: index (key: ``"$" + name``)
        self._aux_reads: Dict[Tuple[int, Any], int] = {}
        #: node -> the variables those reads add to its cone
        self._aux_vars: Dict[int, List[ScScopeVar]] = {}
        #: (node, state output ref) -> its ``prev`` object: leaf -> slot
        self._prev: Dict[Tuple[int, str], Dict[str, int]] = {}
        #: (node, constraint) tying a read to the node's choice of instance
        self._comp_ties: List[Tuple[int, Any, str]] = []
        #: an inferred node -> the instance of its consumer it was inferred
        #: for: its own offset holds only there (``_instances``)
        self._inst_for: Dict[int, int] = {}
        for n in self.tree.nodes:
            if len(n.comp) > 1:
                n.comp_slot = self.tree.size
                self._aux[n.comp_slot] = n.id
                self.tree.size += 1
        #: B5: constraints flow objects and claims add, as ``add`` takes them
        self._flow_cons: List[Tuple[list, ScopeConstraintKind, int, Optional[int], str]] = []
        #: B5: a state input's leaf slot -> its pool's current-object slot
        self._live_from: Dict[int, int] = {}
        #: B5d: a picked buffer input's leaf slot -> the node's pick index
        self._pick_of: Dict[int, int] = {}
        #: 1e (INF.10, 14.1): the two sides' leaf slots of each ``a == b``
        #: on aggregates (``constraints._aggregate_compare``)
        self._same_obj: List[Tuple[list, list]] = []
        #: each state input and ``prev``: (node, pool id, current-object
        #: slot -> the slot reading it), for the flow ties (``_ties``)
        self._state_reads: List[Tuple[int, int, Dict[int, int]]] = []
        self._flow()
        self._exec_claims()
        self._claim_disjoint()
        self._cones()
        self._same_objects()
        return self.tree

    def _claim_disjoint(self) -> None:
        """Transparent address claims of two nodes that may run at once are
        disjoint (F7.3c2): nodes in different branches of one ``parallel`` or
        ``schedule``, or one inside the other (a compound's claim spans its
        activity). A claim is one a type constraint function marks
        ``_claim_alloc`` (its field path) and ``_claim_space`` (pssc
        ``_place_claims``); only claims of one space are kept apart. Nodes
        apart in a sequence may share addresses. Not covered: the iterations
        of a ``replicate`` in a parallel (one node)."""
        tree = self.tree
        #: (permanent slot, constraints, owner) for claims in sequence
        self._perm_cons: List[Tuple[int, list, int]] = []
        claims: Dict[int, List[Tuple[str, int, int]]] = {}
        for n in tree.nodes:
            dt = self.layouts.types.get(n.type_qname)
            slot = {tuple(lf.path): n.base + i for i, lf in enumerate(self._lay[n.id].own)}
            for fn in getattr(dt, "functions", None) or ():
                md = getattr(fn, "metadata", None) or {}
                if md.get("_flow_carry"):
                    n.flow_carry.extend(tuple(x) for x in md["_flow_carry"])
                if md.get("_claim_space") is None:
                    continue
                # bug 29: a buffer output that carries this claim
                n.addr_carry.extend((len(n.addr_claims), r)
                                    for r in md.get("_claim_carry") or ())
                p = tuple(md["_claim_alloc"].split("."))
                a, s = slot.get(p + ("addr",)), slot.get(p + ("size",))
                if a is None and s is not None:
                    # contiguous (F7.3e): no addr to solve; the run places
                    # it first-fit after the solve, in the ledger
                    n.addr_contig.append((len(n.addr_claims), slot.get(p + ("alignment",)), tuple(
                        (".".join(fp[len(p) + 1:]), sl) for fp, sl in sorted(slot.items())
                        if fp[:len(p) + 1] == p + ("trait",) and len(fp) > len(p) + 1),
                        # where the run writes the placed address (F7.4b)
                        slot.get(p + ("$addr",))))
                    n.addr_claims.append((md["_claim_space"], None, s,
                                          slot.get(p + ("permanent",))))
                    self._needs_cone.add(n.id)
                elif a is not None and s is not None:
                    claims.setdefault(n.id, []).append((md["_claim_space"], a, s))
                    # the run's ledger keeps it apart from claims still
                    # live when a later node is solved (F7.3d)
                    n.addr_claims.append((md["_claim_space"], a, s,
                                          slot.get(p + ("permanent",))))
                    # only a cone's solve consults the ledger
                    self._needs_cone.add(n.id)
        for n in tree.nodes:
            # bug 29: the consumers bound to an output that carries an
            # allocation (an own claim, or an input's carried on)
            outs = {r for _, r in n.addr_carry} | {o for _, o in n.flow_carry}
            n.carry_binds = [(oref, inode, iref) for onode, oref, inode, iref, kind
                             in getattr(tree, "flow_binds", ())
                             if onode == n.id and kind == "buffer" and oref in outs]
        if len(claims) < 2:
            return
        site_of: Dict[int, int] = {}
        for st in tree.sites:
            site_of.setdefault(st.target, st.scope)

        def chain(nid):
            # the scopes around node *nid*'s traversal, innermost first,
            # through its owners' traversals up to the root
            out, seen = [], set()
            while nid in site_of and nid not in seen:
                seen.add(nid)
                sc = site_of[nid]
                while sc is not None and sc not in out:
                    out.append(sc)
                    sc = tree.scopes[sc].parent
                nid = tree.scopes[out[-1]].node
            return out

        def ancestors(nid):
            out = []
            while tree.nodes[nid].parent is not None:
                nid = tree.nodes[nid].parent
                out.append(nid)
            return out

        def ref(slot):
            return E.ExprRefField(base=E.TypeExprRefSelf(), index=slot)

        def ge(lhs, rhs):
            return E.ExprBin(lhs=lhs, op=E.BinOp.GtE, rhs=rhs)

        def apart(a, sa, b, sb):
            # a starts at or after b's end, or b at or after a's end. No
            # conjunction inside the ``||``: that needs selector variables,
            # which a constraint added to a cone's base blob cannot declare.
            # The claims' region bounds the sums
            def add(x, y):
                return E.ExprBin(lhs=ref(x), op=E.BinOp.Add, rhs=ref(y))
            return E.ExprBin(lhs=ge(ref(a), add(b, sb)), op=E.BinOp.Or,
                             rhs=ge(ref(b), add(a, sa)))

        ids = sorted(claims)
        chains = {nid: chain(nid) for nid in ids}
        perm = {n.id: n.addr_claims for n in tree.nodes if n.addr_claims}
        for i, n in enumerate(ids):
            for m in ids[i + 1:]:
                if n in ancestors(m):
                    owner = n
                else:
                    common = [sc for sc in chains[n] if sc in set(chains[m])]
                    if not common:
                        continue
                    if tree.scopes[common[0]].kind not in (
                            ScopeKind.PARALLEL, ScopeKind.SCHEDULE):
                        # In sequence (nodes are made in traversal order, so
                        # n runs first): a permanent claim of n outlives it,
                        # so m's claims keep out of it (F7.3d1b). Added in
                        # `_constraints` only if n's permanent may be true.
                        for sp, a, sa, ps in perm[n]:
                            if ps is None or a is None:
                                continue
                            cs = [E.ExprBin(lhs=E.ExprBin(
                                      lhs=ref(ps), op=E.BinOp.Eq,
                                      rhs=E.ExprConstant(value=0)),
                                  op=E.BinOp.Or, rhs=apart(a, sa, b, sb))
                                  for sq, b, sb in claims[m] if sp == sq]
                            if cs:
                                self._perm_cons.append(
                                    (ps, [ConstraintExpr(expr=e) for e in cs],
                                     tree.scopes[common[0]].node))
                        continue
                    owner = tree.scopes[common[0]].node
                cs = [ConstraintExpr(expr=apart(a, sa, b, sb))
                      for sp, a, sa in claims[n] for sq, b, sb in claims[m] if sp == sq]
                if cs:
                    self._flow_cons.append((cs, ScopeConstraintKind.TYPE, owner, None,
                                            "addr-claim"))

    def _exec_claims(self) -> None:
        """A node with an executor claim (its ``$exec`` leaf) is assigned one
        executor of the group the claim matches in the node's instance, with
        a trait equal to the claim's: ``(comp == k && $exec == x &&
        trait == x.trait) || ...`` over instances *k* and members *x*, the
        members' trait fields pinned from the component object."""
        if self.claims is None or self.comps is None:
            return
        types = self.layouts.types
        root = self.comps.get(self.root_comp)
        for n in self.tree.nodes:
            own = self._lay[n.id].own
            at = [i for i, lf in enumerate(own) if lf.path[-1] == "$exec"]
            if not at:
                continue
            claims = [own[i].path[:-1] for i in at]
            dts = [self._field_type(n.type_qname, p + ("trait",)) for p in claims]
            traits = [getattr(d, "ref_name", None) or getattr(d, "name", None) or ""
                      for d in dts]
            insts = self._instances(n.id)
            # the last claim: the one that is too many, or the only one
            loc = (_loc(self._field(n.type_qname, claims[-1]))
                   or _loc(self.layouts.types.get(n.type_qname)))
            members = {k: self.claims(n.type_qname, k, traits, loc) for k in insts}
            pre = claims[0] + ("trait",)
            mine = [(".".join(lf.path[len(pre):]), n.base + i) for i, lf in enumerate(own)
                    if lf.path[:len(pre)] == pre and len(lf.path) > len(pre)]
            exe = E.ExprRefField(base=E.TypeExprRefSelf(), index=n.base + at[0])
            comp = self._comp_expr(*self._comp_of(n.id))
            inputs: Dict[int, int] = {}
            terms = []
            for k in insts:
                for row, x in members[k]:
                    if x == 0:
                        base, tq = 0, self.root_comp
                    else:
                        sub = next(s for s in root.subs.values() if s.inst == x)
                        base, tq = sub.slot, sub.type_qname
                    lay = self.comps.get(tq)
                    conj = [E.ExprBin(lhs=exe, op=E.BinOp.Eq, rhs=E.ExprConstant(value=row))]
                    if len(insts) > 1:
                        conj.insert(0, E.ExprBin(lhs=comp, op=E.BinOp.Eq,
                                                 rhs=E.ExprConstant(value=k)))
                    for name, slot in mine:
                        read = base + lay.slot_of("trait." + name)
                        if read not in inputs:
                            dom = leaf_domain(lay.slots[lay.slot_of("trait." + name)][1],
                                              types)
                            inputs[read] = self._new_aux(n.id)
                            self._aux_vars.setdefault(n.id, []).append(ScScopeVar(
                                name="%s$exec@%d" % ((n.path + ".") if n.path else "", read),
                                node=n.id, slot=inputs[read], width=dom.width,
                                signed=dom.signed, rand=False, comp_read=read))
                        conj.append(E.ExprBin(
                            lhs=E.ExprRefField(base=E.TypeExprRefSelf(), index=slot),
                            op=E.BinOp.Eq,
                            rhs=E.ExprRefField(base=E.TypeExprRefSelf(),
                                               index=inputs[read])))
                    terms.append(conj[0] if len(conj) == 1 else
                                 E.ExprBool(op=E.BoolOp.And, values=conj))
            self._needs_cone.add(n.id)
            self._comp_ties.append((n.id, ConstraintExpr(
                expr=terms[0] if len(terms) == 1 else
                E.ExprBool(op=E.BoolOp.Or, values=terms)), "executor-claim"))

    def _field_type(self, qname: str, path: Tuple[str, ...]) -> Any:
        """The declared type (unresolved) of attribute *path* of action *qname*."""
        return self._field(qname, path).datatype

    def _field(self, qname: str, path: Tuple[str, ...]) -> Any:
        """The declaration of attribute *path* of action *qname*."""
        types = self.layouts.types
        fields, f = action_fields(types.get(qname), types), None
        for name in path:
            f = next(f for f in fields if f.name == name)
            # a resource's `trait` is in its executor_claim_s base (Ex 294)
            sub = resolve(f.datatype, types)
            fields = action_fields(sub, types) if getattr(sub, "fields", None) is not None else []
        return f

    def _candidates(self, qname: str, parent: Optional[int], loc) -> List[int]:
        if self.comps is None:
            return [0]
        ctx = (_owner(self.tree.nodes[parent].type_qname) if parent is not None
               else self.root_comp)
        cands = self.comps.candidates(ctx, _owner(qname), action=qname)
        cands += self._ref_candidates(qname, parent, loc)
        if not cands and self.comps.candidates(ctx, _owner(qname)):
            raise UnsupportedConstructError(
                "action %r runs in no instance of %r in the subtree of %r: "
                "every one overrides it (override action, 9.2.2)"
                % (qname, _owner(qname), ctx), loc=loc)
        if not cands:
            raise UnsupportedConstructError(
                "action %r runs in component %r, which is not instantiated in "
                "the subtree of %r, its context (9.1.5.1)"
                % (qname, _owner(qname), ctx), loc=loc)
        return cands

    def _abs_comps(self, nid: Optional[int]) -> List[int]:
        """The instances (in the root's tree) node *nid* may run in."""
        if nid is None:
            return [0]
        n = self.tree.nodes[nid]
        return sorted({a + r for a in self._abs_comps(n.parent) for r in n.comp})

    def _ref_candidates(self, qname: str, parent: Optional[int], loc) -> List[int]:
        """The instances reached through ``instance ref`` fields (3.1
        9.1.5.3) that run *qname*, as offsets from the context's instance:
        negative when the bound instance is outside its subtree. One set of
        offsets serves every instance the context may be."""
        comp = _owner(qname)
        out: Optional[List[int]] = None
        for a in self._abs_comps(parent):
            rels = [j - a for j in self.comps.ref_contexts(self.root_comp, a, comp, loc)
                    if self.comps.dispatch(self._comp_type(j), qname) == qname]
            if out is not None and rels != out:
                raise UnsupportedConstructError(
                    "action %r reaches its instances through instance refs "
                    "that differ between the instances its context may be in "
                    "(9.1.5.3)" % qname, loc=loc)
            out = rels
        return out or []

    def _comp_type(self, inst: int) -> str:
        if inst == 0:
            return self.root_comp
        return next(s.type_qname for s in self.comps.get(self.root_comp).subs.values()
                    if s.inst == inst)

    # -- nodes, scopes, sites -------------------------------------------------

    def _node(self, lay: TypeLayout, base: int, path: str, parent: Optional[int],
              decl_scope: Optional[int], activity_parent: Optional[int], loc=None,
              comp: Optional[List[int]] = None) -> int:
        tree = self.tree
        nid = len(tree.nodes)
        cands = comp if comp is not None else self._candidates(lay.qname, parent, loc)
        tree.nodes.append(ScActionNode(id=nid, path=path, type_qname=lay.qname,
                                       base=base, size=len(lay.own), parent=parent,
                                       decl_scope=decl_scope, comp=cands))
        self._lay[nid] = lay
        sbase = len(tree.scopes)
        self._scope_base[nid] = sbase
        for i, (kind, lparent) in enumerate(lay.scopes):
            sel = lay.select_of.get(i)
            tree.scopes.append(ScActivityScope(
                id=sbase + i, kind=kind, node=nid,
                parent=(sbase + lparent) if lparent is not None else activity_parent,
                select=(sbase + sel) if sel is not None else None))
        # A site's scope, for the ACTIVITY scope of the child it first reaches.
        first_site: Dict[str, int] = {}
        first_loc: Dict[str, Any] = {}
        for st in lay.sites:
            if st.key is not None:
                first_site.setdefault(st.key, sbase + st.scope)
                first_loc.setdefault(st.key, _loc(st.stmt))
        for d in lay.decls:
            # A handle declared in the action body is reset on entry to the
            # activity; one declared in a block, on entry to that block.
            dscope = (sbase + d.scope) if lay.scopes else None
            cid = self._node(self.layouts.get(d.type_qname), base + d.rel_base,
                             (path + "." if path else "") + d.key, nid, dscope,
                             first_site.get(d.key), first_loc.get(d.key, loc))
            tree.nodes[nid].children.append(cid)
            self._child[(nid, d.key)] = cid
        for st in lay.sites:
            if st.key is None:
                continue
            self._site_src[len(tree.sites)] = st
            tree.sites.append(ScTraversalSite(
                id=len(tree.sites), owner=nid, target=self._child[(nid, st.key)],
                scope=sbase + st.scope))
        return nid

    # -- resolution ---------------------------------------------------------

    def _resolver(self, nid: int, names: Dict[str, str], target: Optional[int] = None,
                  indices: Tuple[str, ...] = ()):
        def where(root):
            if root == "traversed":
                return (target, dict(self._lay[target].fields)) if target is not None \
                    else (None, None)
            return nid, names

        def resolve(root, path):
            # A loop's index variable shadows an attribute of the same name.
            if (root == "self" and len(path) == 1 and path[0] in indices
                    and target is not None):
                return self._loop_var(target, nid, path[0])
            n, nm = where(root)
            return None if n is None else self._lookup(n, path, nm)

        def leaves(root, path):
            # The scalars of a struct attribute (not of a child action: its
            # own layout's leaves, wherever the path leads).
            n, nm = where(root)
            if n is None:
                return None
            found = self._leaves_under(n, path, nm)
            owners = {self._owner_of(s) for _, s, _ in found}
            if len(owners) != 1 or any(not name for name, _, _ in found):
                return None
            owner = owners.pop()
            lay = self._lay[owner]
            base = self.tree.nodes[owner].base
            if any(lay.own[s - base].name.count(".") == 0 for _, s, _ in found):
                return None                     # a child action, not a struct
            return [(name, s) for name, s, _ in found]
        def copies(root, path):
            # The copies of label array *path* (``R`` -> ``R[0].p``, ...,
            # in the label-path names), for ``R.size()`` (replicate P3.3).
            n, nm = where(root)
            if n is None or not nm:
                return 0
            base, k = ".".join(path), 0
            while any(x == "%s[%d]" % (base, k) or x.startswith("%s[%d]." % (base, k))
                      for x in nm):
                k += 1
            return k
        def live(root, path):
            # The count of a BOUNDED label array *path*, resolved to slots:
            # only copies k < count exist (replicate P4.2); None otherwise.
            n, _ = where(root)
            if n is None:
                return None
            lay = self._lay[n]
            for rec in lay.node_arrays.values():
                if (rec.realization == BOUNDED
                        and getattr(rec.site, "label", None) == ".".join(path)):
                    return resolve_refs(rec.count, self._resolver(n, dict(lay.fields)))
            return None
        resolve.leaves = leaves
        resolve.copies = copies
        resolve.live = live
        resolve.tie = lambda a, b: self._same_obj.append((a, b))
        return resolve

    def _same_objects(self) -> None:
        """``tree.same_objects``: ``(node, node)`` for each ``a == b``
        between two traversals' whole picked buffer inputs, which makes
        them one object (14.1, Ex 191): the activation lets the second
        pick only the first's object, and infers one producer for both."""
        def pick(slots):
            nodes = {self._owner_of(s) for s in slots}
            if len(nodes) != 1 or any(s not in self._pick_of for s in slots):
                return None
            nid = nodes.pop()
            pk = self.tree.nodes[nid].picks[self._pick_of[slots[0]]]
            return nid if sorted(pk.slots) == sorted(slots) else None
        out = []
        for a, b in self._same_obj:
            na, nb = pick(a), pick(b)
            if na is not None and nb is not None and na != nb and (na, nb) not in out:
                for nid in (na, nb):
                    n = self.tree.nodes[nid]
                    if len(n.picks) > 1:
                        # 4k2b2a: the activation ties one input per node
                        raise UnsupportedConstructError(
                            "an '==' between buffer inputs of %r, which picks "
                            "%d buffer objects, is not supported yet" % (
                                n.type_qname, len(n.picks)),
                            loc=_loc(self.layouts.types.get(n.type_qname)))
                out.append((na, nb))
        self.tree.same_objects = out

    def _lookup(self, nid: int, path, names: Dict[str, str]) -> Optional[int]:
        """The absolute slot *path* names from node *nid*, or None."""
        if len(path) > 1 and path[0] == "comp":
            return self._comp_attr(nid, tuple(path[1:]))
        if len(path) > 2 and path[1] == "prev" and (nid, path[0]) in self._prev:
            return self._prev[(nid, path[0])].get(".".join(path[2:]))
        node = self.tree.nodes[nid]
        lay = self._lay[nid]
        name = ".".join(path)
        for i, leaf in enumerate(lay.own):
            if leaf.name == name:
                return node.base + i
        child, rest = self._head(nid, path, names)
        if child is None or not rest:
            return None
        return self._lookup(child, rest, dict(self._lay[child].fields))

    def _head(self, nid: int, path, names: Dict[str, str]):
        """``(child, rest)``: the child of node *nid* that the longest head
        of *path* names -- a handle, or a path through named sub-activities
        (``my_seq.my_rep.a``, 11.8.3) -- and the rest of *path*; or
        ``(None, None)``."""
        path = list(path)
        for j in range(len(path), 0, -1):
            base, br, idx = path[j - 1].partition("[")
            key = names.get(".".join(path[:j - 1] + [base]))
            if key is None:
                key = names.get(".".join(path[:j]))
                br = idx = ""
            child = self._child.get((nid, key + br + idx)) if key is not None else None
            if child is not None:
                return child, path[j:]
        return None, None

    def _leaves_under(self, nid: int, path, names: Dict[str, str]) -> list:
        """``[(name, slot, layout.Leaf)]``: the scalar *path* names from node
        *nid*, or each scalar under it if it names an aggregate (a struct
        attribute, or a child action). *name* is relative to *path*: ``""``
        for the scalar itself, ``"f"`` for ``path.f``."""
        node = self.tree.nodes[nid]
        lay = self._lay[nid]
        name = ".".join(path)
        own = [("" if lf.name == name else lf.name[len(name) + 1:], node.base + i, lf)
               for i, lf in enumerate(lay.own)
               if lf.name == name or lf.name.startswith(name + ".")]
        if own:
            return own
        child, rest = self._head(nid, path, names)
        if child is None:
            return []
        if rest:
            return self._leaves_under(child, rest, dict(self._lay[child].fields))
        return self._subtree_leaves(child)

    def _subtree_leaves(self, nid: int) -> list:
        """``[(name, slot, layout.Leaf)]`` of node *nid* and its children."""
        base = self.tree.nodes[nid].base
        lay = self._lay[nid]
        out = [(lf.name, base + i, lf) for i, lf in enumerate(lay.own)]
        for d in lay.decls:
            out.extend(("%s.%s" % (d.key, n), s, lf) for n, s, lf in
                       self._subtree_leaves(self._child[(nid, d.key)]))
        return out

    def _depth(self, nid: int) -> int:
        d = 0
        while self.tree.nodes[nid].parent is not None:
            nid = self.tree.nodes[nid].parent
            d += 1
        return d

    def _owner_of(self, slot: int) -> Optional[int]:
        if slot in self._aux:
            return self._aux[slot]
        nodes = self.tree.nodes
        idx = getattr(self, "_owner_idx", None)
        if idx is None or idx[0] != len(nodes):
            # Ranges ascending and apart (a node's own layout, its subtree's
            # nodes after it): a bisect, not a scan per slot, which made a
            # tree of N handles O(N^2) to lower. Otherwise, the scan.
            order = sorted(nodes, key=lambda n: n.base)
            apart = all(a.base + a.size <= b.base for a, b in zip(order, order[1:]))
            idx = self._owner_idx = (len(nodes), apart, [n.base for n in order], order)
        _, apart, bases, order = idx
        if apart:
            k = bisect.bisect_right(bases, slot) - 1
            if k >= 0 and slot < order[k].base + order[k].size:
                return order[k].id
            return None
        for n in nodes:
            if n.base <= slot < n.base + n.size:
                return n.id
        return None

    def _slots(self, c) -> Tuple[int, ...]:
        """The slots *c* reads. Memoized: each constraint is asked several
        times (its nodes, the cone's variables, the ties)."""
        got = self._slots_memo.get(id(c))
        if got is not None and got[0] is c:
            return got[1]
        sl = self._slots_of(c)
        self._slots_memo[id(c)] = (c, sl)
        return sl

    @staticmethod
    def _slots_of(c) -> Tuple[int, ...]:
        out: List[int] = []

        def walk(x):
            if isinstance(x, E.ExprRefField):
                out.append(x.index)
                return
            if dc.is_dataclass(x) and not isinstance(x, type):
                for f in dc.fields(x):
                    v = getattr(x, f.name)
                    if isinstance(v, list):
                        for y in v:
                            walk(y)
                    else:
                        walk(v)
        walk(c)
        return tuple(out)

    def _mentions_prev(self, st) -> bool:
        """``mentions_prev``, memoized: a type's statements are asked once
        per node of the type."""
        got = self._prev_memo.get(id(st))
        if got is None or got[0] is not st:
            got = self._prev_memo[id(st)] = (st, mentions_prev(st))
        return got[1]

    # -- components -----------------------------------------------------------

    def _instances(self, nid: int) -> List[int]:
        """Every component instance node *nid* may run in, by id."""
        node = self.tree.nodes[nid]
        if nid in self._inst_for:
            # inferred for its consumer in one instance (12.3 over an array)
            return [self._inst_for[nid] + c for c in node.comp]
        parents = self._instances(node.parent) if node.parent is not None else [0]
        return sorted({p + c for p in parents for c in node.comp})

    def _loop_var(self, target: int, owner: int, name: str) -> int:
        """The slot of loop index *name*, read by a ``with`` of a traversal
        of *target* in *owner*'s activity (G6): a variable of *target*,
        pinned when it is solved to the loop's counter in *owner*'s frame."""
        key = (target, "$" + name)
        if key not in self._aux_reads:
            node = self.tree.nodes[target]
            slot = self._new_aux(target)
            self._aux_vars.setdefault(target, []).append(ScScopeVar(
                name="%s$%s" % ((node.path + ".") if node.path else "", name),
                node=target, slot=slot, width=32, signed=False, rand=True,
                loop_local=name, loop_node=owner))
            self._aux_reads[key] = slot
        return self._aux_reads[key]

    def _new_aux(self, nid: int) -> int:
        slot = self.tree.size
        self.tree.size += 1
        self._aux[slot] = nid
        return slot

    def _comp_attr(self, nid: int, apath: Tuple[str, ...]) -> Optional[int]:
        """The slot that holds ``comp.<apath>`` for a constraint of node
        *nid* (G4). A component attribute is fixed once the tree is
        constructed, so each instance the node may run in gives an input,
        pinned from the component object when the cone is solved. With one
        instance the read IS that input; with several, it is a variable tied
        to the input of the instance the node's ``comp`` chooses."""
        key = (nid, apath)
        if key in self._aux_reads:
            return self._aux_reads[key]
        node = self.tree.nodes[nid]
        name = ".".join(apath)
        if self.comps is None:
            return None             # no component tree: left for the backend
        root = self.comps.get(self.root_comp)
        prefix = (node.path + "." if node.path else "") + "comp." + name
        insts = self._instances(nid)
        inputs: List[ScScopeVar] = []
        for k in insts:
            if k == 0:
                base, tq = 0, self.root_comp
            else:
                sub = next(s for s in root.subs.values() if s.inst == k)
                base, tq = sub.slot, sub.type_qname
            lay = self.comps.get(tq)
            off = lay.slot_of(name)
            if off is None:
                raise UnsupportedConstructError(
                    "component %r has no attribute %r (read as comp.%s in %r)"
                    % (tq, name, name, node.type_qname), loc=None)
            leaf = lay.slots[off][1]
            dom = list_elem_domain(leaf, self.layouts.types)
            array = dom is not None
            if array and len(insts) > 1:
                raise UnsupportedConstructError(
                    "a constraint of %r reads list comp.%s, and the action may "
                    "run in more than one component instance" % (node.type_qname, name),
                    loc=None, remedy="read the list from one instance")
            if not array:
                dom = leaf_domain(leaf, self.layouts.types)
            inputs.append(ScScopeVar(
                name=prefix if len(insts) == 1 else "%s@%d" % (prefix, k),
                node=nid, slot=self._new_aux(nid), width=dom.width,
                signed=dom.signed, rand=False, comp_read=base + off, array=array))
        self._aux_vars.setdefault(nid, []).extend(inputs)
        self._needs_cone.add(nid)
        if len(inputs) == 1:
            val = inputs[0].slot
        else:
            val = self._new_aux(nid)
            wide = max(inputs, key=lambda v: (v.width, v.signed))
            self._aux_vars[nid].append(ScScopeVar(
                name=prefix, node=nid, slot=val, width=wide.width,
                signed=wide.signed, rand=True))
            # One value, chosen by the instance: `comp == k0 ? in0 : ...`,
            # the last instance unconditional (the choice constraint holds
            # comp to its candidates). As a value the solver bounds it by
            # the inputs before comp is chosen; one implication per
            # instance left it the attribute type's whole range, so a
            # read like `io.lane == comp.lane_id` was drawn from 0..255
            # and rejected value by value.
            comp = self._comp_expr(*self._comp_of(nid))
            sel: Any = E.ExprRefField(base=E.TypeExprRefSelf(), index=inputs[-1].slot)
            for k, v in reversed(list(zip(insts, inputs))[:-1]):
                sel = ExprIfExp(
                    test=E.ExprBin(lhs=comp, op=E.BinOp.Eq, rhs=E.ExprConstant(value=k)),
                    body=E.ExprRefField(base=E.TypeExprRefSelf(), index=v.slot),
                    orelse=sel)
            self._comp_ties.append((nid, ConstraintExpr(expr=E.ExprBin(
                lhs=E.ExprRefField(base=E.TypeExprRefSelf(), index=val),
                op=E.BinOp.Eq, rhs=sel)), "comp-attr"))
        self._aux_reads[key] = val
        return val

    def _comp_of(self, nid: int) -> Tuple[Optional[int], int]:
        """Node *nid*'s instance as ``(slot, offset)``: the value of the slot
        holding the nearest choice on its path (None: no choice, so the
        root component's instance 0), plus a static offset."""
        node = self.tree.nodes[nid]
        if node.comp_slot is not None:
            return node.comp_slot, 0
        slot, off = (self._comp_of(node.parent) if node.parent is not None
                     else (None, 0))
        return slot, off + node.comp[0]

    @staticmethod
    def _comp_expr(slot: Optional[int], off: int) -> Any:
        if slot is None:
            return E.ExprConstant(value=off)
        ref = E.ExprRefField(base=E.TypeExprRefSelf(), index=slot)
        if off == 0:
            return ref
        return E.ExprBin(lhs=ref, op=E.BinOp.Add, rhs=E.ExprConstant(value=off))

    def _comp_choice(self, nid: int) -> Any:
        """A choice node's instance is one of its candidates."""
        node = self.tree.nodes[nid]
        pslot, poff = (self._comp_of(node.parent) if node.parent is not None
                       else (None, 0))
        me = E.ExprRefField(base=E.TypeExprRefSelf(), index=node.comp_slot)
        return E.ExprBool(op=E.BoolOp.Or, values=[
            E.ExprBin(lhs=me, op=E.BinOp.Eq, rhs=self._comp_expr(pslot, poff + c))
            for c in node.comp])

    def _comp_path(self, e, owner: int, target: int, loc) -> Tuple[Optional[int], int, str]:
        """``(slot, offset, type)`` of the instance component reference *e*
        names, in a ``with`` of a traversal of *target* from *owner*:
        ``this.comp`` (*owner*'s), ``comp`` (*target*'s), and sub-instance
        paths below them (``this.comp.sub1``, ``comp.ch[1]``)."""
        if isinstance(e, E.ExprAttribute) and e.attr == "comp" and isinstance(
                e.value, (E.TypeExprRefSelf, E.TypeExprRefTraversed)):
            nid = owner if isinstance(e.value, E.TypeExprRefSelf) else target
            slot, off = self._comp_of(nid)
            return slot, off, _owner(self.tree.nodes[nid].type_qname)
        if isinstance(e, E.ExprRefUnresolved) and e.name == "comp":
            slot, off = self._comp_of(target)
            return slot, off, _owner(self.tree.nodes[target].type_qname)
        key = None
        base = None
        if isinstance(e, E.ExprAttribute):
            base, key = e.value, e.attr
        else:
            # ``codecs[2][1]``: constant subscripts, innermost first
            idx, v = [], e
            while (isinstance(v, E.ExprSubscript) and isinstance(v.slice, E.ExprConstant)
                   and isinstance(v.slice.value, int)):
                idx.insert(0, v.slice.value)
                v = v.value
            if idx and isinstance(v, E.ExprAttribute):
                base, key = v.value, v.attr + "".join("[%d]" % i for i in idx)
        if base is not None:
            slot, off, tq = self._comp_path(base, owner, target, loc)
            sub = self.comps.get(tq).subs.get(key)
            if sub is not None:
                return slot, off + sub.inst, sub.type_qname
        raise UnsupportedConstructError(
            "`comp == ...` names something that is not a component instance "
            "this action can reach (this.comp, comp, or a sub-instance path "
            "below one)", loc=loc)

    def _comp_with(self, site) -> Optional[Any]:
        """A traversal's ``comp == X``, as a constraint over instances; None
        when it holds whatever is chosen."""
        stmt = self._site_src[site.id].stmt
        x = getattr(stmt, "comp_expr", None)
        if x is None:
            return None
        if self.comps is None:
            raise UnsupportedConstructError(
                "`comp == ...` needs the component tree", loc=_loc(stmt))
        lhs = self._comp_of(site.target)
        rslot, roff, _ = self._comp_path(x, site.owner, site.target, _loc(stmt))
        if lhs[0] is None and rslot is None:
            if lhs[1] != roff:
                raise UnsupportedConstructError(
                    "`comp == ...` can never hold: the action's only instance "
                    "is not the one named", loc=_loc(stmt))
            return None
        return E.ExprBin(lhs=self._comp_expr(*lhs), op=E.BinOp.Eq,
                         rhs=self._comp_expr(rslot, roff))

    # -- flow objects and resources (B5) --------------------------------------

    def _flow(self) -> None:
        """Every node's flow-object references and claims: explicit binds
        as equalities, state inputs and outputs through their pool's current
        object, claims through their pool's instances."""
        tree = self.tree
        self._pool_ids: Dict[Any, int] = {}
        #: resource pool id -> attribute -> one root variable per instance
        self._res_attrs: Dict[int, Dict[str, List[int]]] = {}
        self.table = (PoolTable(self.comps, self.root_comp)
                      if self.comps is not None else None)
        #: FlowProblems no schedule of this tree can get past (14.2, 13.2 c):
        #: lowering refuses an explicit export with one; the VM refuses an
        #: auto-export at its first solve, so the other entries still run
        icl = (IclTable(self.table, root_action=tree.type_qname)
               if self.table is not None else None)
        #: inference candidates per buffer input (M9a2; bc picks among them)
        self._infer = InferPlanner(icl) if icl is not None else None
        tree.flow_problems = (FlowChecks(icl).problems + self._infer.problems
                              if icl is not None else [])
        #: the shapes inference may add (G4a); in memory only, as
        #: flow_problems
        tree.shapes = ShapeTable(icl, self.problems) if icl is not None else None
        #: the problems it was built from, for a rebuild of this tree
        tree.shape_problems = self.problems
        #: G4b: hidden node -> the shape it runs (``_shape_nodes``)
        tree.shape_nodes = {}
        #: G4c: (node, stream field) -> [(instance, [hidden node, ...])]
        tree.stream_shapes = {}
        bound = set()
        #: each bind's two (node, reference) operands
        self._bind_pairs: List[tuple] = []
        for node in list(tree.nodes):
            self._binds(node, bound)
        # M9a6: pair stream references first; an unpaired one gets
        # inferred partners
        unpaired = self._stream_pairing(self._stream_refs(tree.nodes), bound)
        for node in self._infer_nodes(bound, unpaired):
            self._binds(node, bound)
        outputs = []
        #: (node, ref) -> (is an output, flow kind name) for the plan's flow_binds
        flow_refs: Dict[tuple, tuple] = {}
        for node in tree.nodes:
            lay = self._lay[node.id]
            for f in action_fields(lay.dt, self.layouts.types):
                if not is_ref(f):
                    continue
                leaves = [(node.base + i, leaf) for i, leaf in enumerate(lay.own)
                          if leaf.path[0] == f.name]
                kind = getattr(resolve(f.datatype, self.layouts.types), "flow_kind", None)
                if kind is not None:
                    flow_refs[(node.id, f.name)] = (f.kind == FieldKind.Output,
                                                    kind.name.lower())
                if f.kind not in (FieldKind.Lock, FieldKind.Share) \
                        and isinstance(f.datatype, DataTypeArray):
                    # 4k2b: a flow-object array (`input s_t x[2]`) is one
                    # reference per element, `x[0]` and `x[1]`
                    for ref, et, el, ix in self._ref_elems(node, f, leaves):
                        ekind = getattr(resolve(et, self.layouts.types), "flow_kind", None)
                        if f.kind == FieldKind.Output:
                            self._cov_pools(node, f, ref, et, ix)
                        if ekind is not None:
                            flow_refs[(node.id, ref)] = (f.kind == FieldKind.Output,
                                                         ekind.name.lower())
                        if ekind is not None and ekind.name == "STATE":
                            self._state(node, f, el, ref, et, ix)
                        elif ekind is not None and ekind.name == "BUFFER" \
                                and f.kind == FieldKind.Input:
                            if (node.id, f.name) not in bound \
                                    and (node.id, ref) not in bound:
                                self._pick(node, f, el, ref, et, ix)
                        elif ekind is not None and ekind.name == "BUFFER" \
                                and f.kind == FieldKind.Output:
                            outputs.append((node, f, el, ref, et, ix))
                        else:
                            raise UnsupportedConstructError(
                                "%s array %r of %r: not supported yet"
                                % ((ekind.name.lower() if ekind else "reference"),
                                   f.name, node.type_qname), loc=_loc(f))
                    continue
                if f.kind in (FieldKind.Output, FieldKind.Lock, FieldKind.Share):
                    if isinstance(f.datatype, DataTypeArray):
                        for i in range(max(f.datatype.size, 0)):
                            self._cov_pools(node, f, "%s[%d]" % (f.name, i),
                                            f.datatype.element_type)
                    else:
                        self._cov_pools(node, f, f.name, f.datatype)
                if f.kind in (FieldKind.Lock, FieldKind.Share):
                    self._claims(node, f, leaves)
                elif kind is not None and kind.name == "STATE":
                    self._state(node, f, leaves)
                elif kind is not None and kind.name == "STREAM":
                    if node.inferred_for is not None and node.id not in tree.shape_nodes:
                        raise UnsupportedConstructError(
                            "stream %r of %r, an action that may be inferred, "
                            "would need a partner of its own: not supported "
                            "(18.2)" % (f.name, node.type_qname), loc=_loc(f))
                elif f.kind == FieldKind.Input and (node.id, f.name) not in bound:
                    self._pick(node, f, leaves)
                elif f.kind == FieldKind.Output:
                    outputs.append((node, f, leaves, f.name, f.datatype))
        for pid, field, play, nid, ref in self._prev_infer_pending:
            # M9a5c: an inferred writer's object is the next writer's prev
            into = self._prev[(nid, ref)]
            pn = self.tree.nodes[pid]
            self._flow_cons.append(([ConstraintExpr(expr=E.ExprBin(
                lhs=E.ExprRefField(base=E.TypeExprRefSelf(), index=pn.base + i),
                op=E.BinOp.Eq,
                rhs=E.ExprRefField(base=E.TypeExprRefSelf(),
                                   index=into[leaf.name[len(field) + 1:]])))
                for i, leaf in enumerate(play.own)
                if leaf.path[0] == field and leaf.name[len(field) + 1:] in into],
                ScopeConstraintKind.INFER, pid, None, "inference"))
        self._flow_tail(outputs, flow_refs, bound)

    def _infer_nodes(self, bound, unpaired=()) -> List[ScActionNode]:
        """The hidden nodes of inference, laid out past every slot so far,
        each traversed from its consumer by a site of its own. A buffer
        input no ``bind`` connects, and a stream reference in *unpaired*,
        is fed through shapes (G4d, :meth:`_shape_nodes`): one node per
        shape that may take part, run once per instance of an arrangement
        bc solves when no completed object fits. M9a5: a state input gets
        one node per writer of its pool, whose INFER constraints make its
        output the input, run when the pool's current object cannot
        satisfy it (``state_infer``). M9a5c: an inferred writer that reads
        the current object (a state input, or ``prev``) gets writers of
        its own in turn: a state chain, which may repeat an action, at most
        MAX_DEPTH deep and MAX_SLOTS nodes per read; a writer's buffer
        inputs are shapes. Returns the new nodes, their subtrees
        included."""
        tree = self.tree
        #: (consumer, ref) -> [(instance, [inferred node, ...])], for _pick
        self._inferred: Dict[Tuple[int, str], List[Tuple[int, List[int]]]] = {}
        #: (inferred writer, its output, its layout, next writer, its output):
        #: INFER links to the next writer's ``prev``, made once it has one
        self._prev_infer_pending: List[tuple] = []
        #: G4b: (consumer, instance, input field) fed through shapes; G4c:
        #: or an unpaired stream partnered through them
        shape_work = []
        for r in unpaired:
            node, f = r[0], r[1]
            cands = [(k, self._infer.stream_slots(k, node.type_qname, f.name))
                     for k, _ in r[4]] if self._infer is not None else []
            if not any(c for _, c in cands):
                raise UnsupportedConstructError(
                    "%s has no partner of its type and pool in a parallel or "
                    "schedule block with it (LRM 13.2 c), and no partner can "
                    "be inferred: no action of the component tree %s it "
                    "(18.2)" % (r[6], "inputs" if f.kind == FieldKind.Output
                                else "outputs"), loc=_loc(f))
            for k, _ in r[4]:
                shape_work.append((node, k, f, f.name))
        if self._infer is None:
            return []
        n0 = len(tree.nodes)
        site_of = {st.target: st for st in tree.sites}
        #: (consumer, instance, state input or output field, candidates,
        #: chain depth, chain budget, prev of output) still to lay out
        work = []
        for node in tree.nodes[:n0]:
            lay = self._lay[node.id]
            if node.id not in site_of:
                continue
            for f in action_fields(lay.dt, self.layouts.types):
                if not is_ref(f) or f.kind != FieldKind.Input or (node.id, f.name) in bound:
                    continue
                kind = getattr(resolve(f.datatype, self.layouts.types), "flow_kind", None)
                if kind is not None and kind.name == "STATE" \
                        and isinstance(f.datatype, DataTypeArray) \
                        and any(self.table.elem_bound(k, node.type_qname, f)
                                for k in self._instances(node.id)):
                    # 4k2c: each element reads its own pool's current
                    # object; no writer is inferred for it
                    continue
                if kind is not None and kind.name == "STATE":
                    # M9a5: writers inferred when the current object
                    # cannot satisfy the read
                    for k, _ in self._ref_pools(node, f):
                        work.append((node, k, f,
                                     self._infer.state_slots(k, node.type_qname, f.name),
                                     0, [MAX_SLOTS], None))
                    continue
                if kind is None and isinstance(f.datatype, DataTypeArray):
                    # 4k2b2b: a buffer input array is fed through its
                    # shape port, which every element picks from
                    kind = getattr(resolve(f.datatype.element_type, self.layouts.types),
                                   "flow_kind", None)
                if kind is None or kind.name != "BUFFER":
                    continue
                refs = [f.name]
                if isinstance(f.datatype, DataTypeArray):
                    refs = ["%s[%d]" % (f.name, i)
                            for i in range(_prod(_array_dims(f.datatype)))
                            if (node.id, "%s[%d]" % (f.name, i)) not in bound]
                for k, _ in self._ref_pools(node, f):
                    shape_work.extend((node, k, f, r) for r in refs)
        while work or shape_work:
            if not work:
                # 3a: a shape node's own state inputs get writers too
                node, k, f, ref = shape_work.pop(0)
                for pid, inst in self._shape_nodes(node, k, f, site_of, ref):
                    pn = tree.nodes[pid]
                    play = self._lay[pid]
                    for g in action_fields(play.dt, self.layouts.types):
                        gk = getattr(resolve(g.datatype, self.layouts.types), "flow_kind", None)
                        if is_ref(g) and gk is not None and gk.name == "STATE" \
                                and g.kind == FieldKind.Input \
                                and not isinstance(g.datatype, DataTypeArray):
                            work.append((pn, inst, g,
                                         self._infer.state_slots(inst, pn.type_qname, g.name),
                                         0, [MAX_SLOTS], None))
                continue
            # M9a5: a state chain's writers (buffer inputs and streams are
            # shapes, G4d)
            node, k, f, cands, depth, budget, prev_of = work.pop(0)
            lay = self._lay[node.id]
            into = {leaf.name[len(f.name) + 1:]: node.base + i
                    for i, leaf in enumerate(lay.own) if leaf.path[0] == f.name}
            nids = []
            for j, c in enumerate(cands):
                if depth:
                    if budget[0] <= 0:
                        break
                    budget[0] -= 1
                play = self.layouts.get(c.action)
                pid = self._node(play, tree.size, "%s%s$infer%d" % (
                    (node.path + ".") if node.path else "", f.name, len(nids)),
                    node.id, None, None, _loc(f), comp=[c.inst - k])
                self._inst_for[pid] = k
                tree.size += play.size
                tree.nodes[pid].inferred_for = (node.id, f.name, j)
                site = ScTraversalSite(id=len(tree.sites), owner=node.id, target=pid,
                                       scope=site_of[node.id].scope)
                tree.sites.append(site)
                site_of[pid] = site
                pn = tree.nodes[pid]
                cs = [ConstraintExpr(expr=E.ExprBin(
                          lhs=E.ExprRefField(base=E.TypeExprRefSelf(), index=pn.base + i),
                          op=E.BinOp.Eq,
                          rhs=E.ExprRefField(base=E.TypeExprRefSelf(),
                                             index=into[leaf.name[len(c.field) + 1:]])))
                      for i, leaf in enumerate(play.own)
                      if leaf.path[0] == c.field
                      and leaf.name[len(c.field) + 1:] in into
                      ]
                # M9b1c: a consumer whose instance is a choice runs in *k*
                # when this producer (laid out relative to *k*) feeds it
                cslot, coff = self._comp_of(node.id)
                if cslot is not None:
                    cs.append(ConstraintExpr(expr=E.ExprBin(
                        lhs=self._comp_expr(cslot, coff), op=E.BinOp.Eq,
                        rhs=E.ExprConstant(value=k))))
                if prev_of is not None:
                    self._prev_infer_pending.append((pid, c.field, play, node.id, prev_of))
                else:
                    self._flow_cons.append((cs, ScopeConstraintKind.INFER, pid, None,
                                            "inference"))
                nids.append(pid)
                pf = {g.name: g for g in action_fields(play.dt, self.layouts.types)}
                for d in c.needs:
                    # its own buffer inputs are fed through shapes
                    shape_work.append((pn, c.inst, pf[d.field], d.field))
                if depth + 1 < MAX_DEPTH:
                    # M9a5c: a writer reading the current object
                    for g in pf.values():
                        gk = getattr(resolve(g.datatype, self.layouts.types), "flow_kind", None)
                        if not is_ref(g) or gk is None or gk.name != "STATE":
                            continue
                        if g.kind == FieldKind.Input:
                            work.append((pn, c.inst, g,
                                         self._infer.state_slots(c.inst, c.action, g.name),
                                         depth + 1, budget, None))
                        elif g.kind == FieldKind.Output and self._reads_prev(
                                play.dt, resolve(g.datatype, self.layouts.types)):
                            work.append((pn, c.inst, g,
                                         self._infer.state_slots(c.inst, c.action, g.name),
                                         depth + 1, budget, g.name))
            if nids:
                lst = node.state_infer
                by_ref = dict(lst)
                if f.name not in by_ref:
                    lst.append((f.name, []))
                    by_ref[f.name] = lst[-1][1]
                by_ref[f.name].append((k, nids))
        for n in tree.nodes[n0:]:
            if len(n.comp) > 1:
                n.comp_slot = tree.size
                self._aux[n.comp_slot] = n.id
                tree.size += 1
        return tree.nodes[n0:]

    def _shape_nodes(self, node, k, f, site_of, ref=None) -> None:
        """G4b (dv-solve scenario-shapes design 5.2): buffer input *f* of
        *node*, in instance *k*, is fed by an arrangement of shapes that bc
        solves when no completed object fits. Each viable shape that may
        take part (a candidate of the port, or of a shape's input in turn,
        at any depth) gets ONE hidden node, which runs every instance of
        it in the arrangement, one after another, its shape's values
        pinned. No INFER constraint ties it to *node*: it solves alone.
        Recorded as ``tree.shape_nodes`` (node -> shape key) and as the
        pick's ``infer_nodes``.

        G4c: *f* may be a stream of *node* that nothing in the activity
        partners; its partners are then shapes too, recorded as
        ``tree.stream_shapes[(node, f)]``. A shape's stream port is one
        more demand, partnered by another shape (not its own: one node runs
        one instance at a time, and a pair runs together). Stage A takes
        shapes with at most one stream port, so a stream group is a pair."""
        tree = self.tree
        st = tree.shapes
        me = st.of(k, node.type_qname)
        ref = ref or f.name
        port = me.port(ref) if me is not None else None
        if port is None:
            return []
        reach, seen, todo, multi = [], set(), [port], []
        while todo:
            p = todo.pop(0)
            for c in p.cands:
                sh = st.of(c.inst, c.action)
                if sh is None or not sh.viable or sh.key in seen:
                    continue
                if sum(q.kind == STREAM for q in sh.ports) > 1:
                    if p is port:
                        multi.append(sh.action)
                    continue
                seen.add(sh.key)
                reach.append(sh)
                todo.extend(q for q in sh.ports
                            if q.kind == STREAM or q.kind == BUFFER and not q.output)
        if multi and not any(c.explicit or (c.inst, c.action) in seen for c in port.cands):
            # Stage A: a stream group is a pair (scenario-shapes 5.2c)
            raise UnsupportedConstructError(
                "%s %r of %r: only %s may be inferred for it, and an action "
                "with more than one stream reference is not inferred yet" % (
                    "stream" if port.kind == STREAM else "buffer input", f.name,
                    node.type_qname, ", ".join(sorted(set(multi)))), loc=_loc(f))
        nids = []
        # numbered across the consumer's instances (one call per instance)
        j0 = sum(len(n) for _, n in (tree.stream_shapes.get((node.id, ref))
                                     or self._inferred.get((node.id, ref)) or ()))
        for j, sh in enumerate(reach, j0):
            play = self.layouts.get(sh.action)
            pid = self._node(play, tree.size, "%s%s$shape%d" % (
                (node.path + ".") if node.path else "", ref, j),
                node.id, None, None, _loc(f), comp=[sh.inst - k])
            self._inst_for[pid] = k
            tree.size += play.size
            tree.nodes[pid].inferred_for = (node.id, ref, j)
            site = ScTraversalSite(id=len(tree.sites), owner=node.id, target=pid,
                                   scope=site_of[node.id].scope)
            tree.sites.append(site)
            site_of[pid] = site
            self._needs_cone.add(pid)
            tree.shape_nodes[pid] = sh.key
            nids.append(pid)
            # M9b1c: a consumer whose instance is a choice runs in *k* when
            # this node (laid out relative to *k*) feeds it
            cslot, coff = self._comp_of(node.id)
            if cslot is not None:
                self._flow_cons.append(([ConstraintExpr(expr=E.ExprBin(
                    lhs=self._comp_expr(cslot, coff), op=E.BinOp.Eq,
                    rhs=E.ExprConstant(value=k)))], ScopeConstraintKind.INFER, pid, None,
                    "inference"))
        if nids and port.kind == STREAM:
            tree.stream_shapes.setdefault((node.id, ref), []).append((k, nids))
            self._needs_cone.add(node.id)       # its solve arranges
        elif nids:
            self._inferred.setdefault((node.id, ref), []).append((k, nids))
        return [(pid, sh.inst) for pid, sh in zip(nids, reach)]

    def _binds(self, node, bound) -> None:
        """*node*'s ``bind`` statements, as equalities; adds each bound
        ``(node, reference)`` to *bound*."""
        lay = self._lay[node.id]
        sbase = self._scope_base[node.id]
        for b in lay.binds:
            # `bind a.out b.inp`: the two references are one object, so
            # each scalar of one equals the other's (D-B13).
            e = E.ExprBin(lhs=subst_names(b.stmt.src, b.consts), op=E.BinOp.Eq,
                          rhs=subst_names(b.stmt.dst, b.consts))
            cs = expr_to_constraints(e, self._resolver(node.id, b.names))
            refs = set()
            for c in cs:
                for s in self._slots(c):
                    nid = self._owner_of(s)
                    if nid is not None and s < self.tree.nodes[nid].base \
                            + self.tree.nodes[nid].size:
                        leaf = self._lay[nid].own[s - self.tree.nodes[nid].base]
                        refs.add((nid, self._leaf_ref(nid, leaf)))
            if len(refs) != 2 or not cs:
                raise UnsupportedConstructError(
                    "bind operands must be two flow-object references of "
                    "actions this activity traverses (11.9)", loc=_loc(b.stmt))
            cs = self._bind_buffer_leaves(cs, refs)
            # 4k4 (ACT-BIND.4): `bind i c.i` passes the compound's own
            # input on to its child's; the compound's input is still
            # its context's to bind, pick or infer
            kinds = {r: getattr(self._ref_type(*r)[0], "kind", None) for r in refs}
            inputs = all(k == FieldKind.Input for k in kinds.values())
            # 4a: `bind k.i v.i` of two children's inputs makes them one
            # object, which still needs a producer: the first node's input
            # is left to pick or infer one, and the equality ties the other
            first = min(refs) if inputs and node.id not in {r[0] for r in refs} \
                else None
            bound.update(r for r in refs
                         if r != first and not (r[0] == node.id and inputs))
            self._bind_pairs.append(tuple(sorted(refs)))
            self._flow_cons.append((cs, ScopeConstraintKind.ACTIVITY, node.id,
                                    sbase + b.scope, "bind"))

    def _leaf_ref(self, nid: int, leaf) -> str:
        """The reference *leaf* of node *nid* belongs to: its field, or
        the element ``x[1]`` of a flow-object array (4k3, FLOW.11)."""
        f = next((g for g in action_fields(self._lay[nid].dt, self.layouts.types)
                  if g.name == leaf.path[0]), None)
        if f is not None and is_ref(f) and isinstance(f.datatype, DataTypeArray) \
                and len(leaf.path) > 1:
            return "%s[%s]" % (leaf.path[0], leaf.path[1])
        return leaf.path[0]

    def _ref_type(self, nid: int, ref: str):
        """``(field, type)`` of reference *ref* (``x`` or ``x[1]``)."""
        name = ref.partition("[")[0]
        f = next((g for g in action_fields(self._lay[nid].dt, self.layouts.types)
                  if g.name == name), None)
        if f is None:
            return None, None
        dt = f.datatype
        if name != ref and isinstance(dt, DataTypeArray):
            dt = dt.element_type
        return f, dt

    def _bind_buffer_leaves(self, cs, refs) -> list:
        """P1.6a: a bound buffer input is the producer's object. A non-rand
        leaf (a handle) is the producer's exec's to set, after its solve:
        no equality for it; the input reads the output's value when its
        node is solved, like a state input. Rand leaves stay equalities."""
        kind = {}
        for nid, name in refs:
            f, dt = self._ref_type(nid, name)
            fk = getattr(resolve(dt, self.layouts.types), "flow_kind", None) \
                if f is not None else None
            if fk is None or fk.name != "BUFFER":
                return cs
            kind[(nid, name)] = f.kind

        def split(c):
            # `a == b` of two objects is one conjunction of leaf equalities
            x = c.expr if isinstance(c, ConstraintExpr) else None
            if isinstance(x, E.ExprBin) and x.op == E.BinOp.And:
                return split(dc.replace(c, expr=x.lhs)) + split(dc.replace(c, expr=x.rhs))
            if isinstance(x, E.ExprBool) and x.op == E.BoolOp.And:
                return [p for v in x.values for p in split(dc.replace(c, expr=v))]
            return [c]
        out = []
        for c in [p for c in cs for p in split(c)]:
            sl = self._slots(c)
            leaves = {}
            for s in sl:
                nid = self._owner_of(s)
                if nid is None or s >= self.tree.nodes[nid].base + self.tree.nodes[nid].size:
                    continue
                leaf = self._lay[nid].own[s - self.tree.nodes[nid].base]
                leaves[kind.get((nid, self._leaf_ref(nid, leaf)))] = (s, leaf)
            inp, outp = leaves.get(FieldKind.Input), leaves.get(FieldKind.Output)
            if len(sl) == 2 and inp and outp and not inp[1].rand and not outp[1].rand:
                self._live_from[inp[0]] = outp[0]
                continue
            out.append(c)
        return out

    def _cov_pools(self, node, f, ref: str, dt, elem: Optional[int] = None) -> None:
        """5b3: the pool path output or claim *ref* of *node* uses in each
        component instance it may run in, when its object type has
        covergroups: a per_instance one is collected per pool (LRM 18.7.1)."""
        if not getattr(resolve(dt, self.layouts.types), "covergroups", None):
            return
        out = []
        for k, p in self._ref_pools(node, f, strict=False, elem=elem):
            root, path = self.table.insts[0][0], self.table.insts[p.inst][1]
            out.append((k, ".".join([root.rpartition("::")[2]]
                                    + ([path] if path else []) + [p.name])))
        if out:
            node.cov_pools[ref] = out

    def _flow_tail(self, outputs, flow_refs, bound) -> None:
        """Stream pairs, the plan's flow binds, and the buffer outputs a
        pick may read."""
        tree = self.tree
        self._stream_cons()
        # M8b6b: the bound pairs, (output node, ref, input node, ref, kind),
        # for a run's plan log (in memory only, like flow_problems)
        tree.flow_binds = []
        for a, b in self._bind_pairs:
            if a in flow_refs and b in flow_refs and flow_refs[a][0] != flow_refs[b][0]:
                o, i = (a, b) if flow_refs[a][0] else (b, a)
                tree.flow_binds.append((o[0], o[1], i[0], i[1], flow_refs[o][1]))
        tree.flow_binds.extend(self._stream_pairs)
        # An output is kept for picking only in a pool something picks from.
        picked = {pid for n in tree.nodes for pk in n.picks for _, pid in pk.pools}
        for node, f, leaves, ref, dt, *ix in outputs:
            pools = self._ref_pools(node, f, strict=False, elem=ix[0] if ix else None)
            if not pools or not any(self._pool_ids.get(p) in picked for _, p in pools):
                continue
            pids = [(k, self._pool(p, "buffer", dt)) for k, p in pools]
            pool = self.tree.pools[pids[0][1]]
            by_name = {leaf.name[len(f.name) + 1:]: slot for slot, leaf in leaves}
            node.buffer_writes.append(ScStateWrite(
                ref=ref, src=[by_name[n] for n in pool.leaves], pools=pids))

    def _ref_elems(self, node, f, leaves) -> list:
        """``(ref, element type, leaves, index)`` per element of flow-object array
        *f*; each element's leaves are renamed as if *f* were one object
        (``x.0.v`` -> ``x.v``), like an array claim's (:meth:`_claims`)."""
        dt = f.datatype
        if isinstance(dt.element_type, DataTypeArray):
            raise UnsupportedConstructError(
                "multi-dimensional flow-object array %r of %r: not supported "
                "yet" % (f.name, node.type_qname), loc=_loc(f))
        elems: Dict[str, list] = {}
        for s, leaf in leaves:
            elems.setdefault(leaf.path[1], []).append(
                (s, leaf._replace(path=leaf.path[:1] + leaf.path[2:])))
        return [("%s[%s]" % (f.name, i), dt.element_type, el, int(i))
                for i, el in sorted(elems.items(), key=lambda e: int(e[0]))]

    def _stream_refs(self, nodes) -> list:
        """The ``(node, field, leaves)`` of each stream reference of *nodes*."""
        out = []
        for node in nodes:
            lay = self._lay[node.id]
            for f in action_fields(lay.dt, self.layouts.types):
                if not is_ref(f):
                    continue
                kind = getattr(resolve(f.datatype, self.layouts.types), "flow_kind", None)
                if kind is not None and kind.name == "STREAM":
                    out.append((node, f, [(node.base + i, leaf)
                                          for i, leaf in enumerate(lay.own)
                                          if leaf.path[0] == f.name]))
        return out

    def _stream_pairing(self, streams, bound) -> list:
        """Pair each stream output with one stream input (LRM 13.2 c, d,
        M8b4): their actions run in the same ``parallel`` or ``schedule``
        and start together. A ``bind`` names the pair; otherwise the
        outputs and inputs of one pool and type in one such block pair up
        in walk order. Keeps the pairs for :meth:`_stream_cons`; returns
        the references left without a partner, for which partners are
        inferred (M9a6): one not in such a block, or left over in it."""
        tree = self.tree
        site_of: Dict[int, List[int]] = {}
        for st in tree.sites:
            site_of.setdefault(st.target, []).append(st.scope)
        refs = {}
        for node, f, leaves in streams:
            where = "stream %s %r of %r" % (
                "output" if f.kind == FieldKind.Output else "input",
                f.name, node.type_qname)
            scopes = site_of.get(node.id, [])
            if len(scopes) > 1 and self.tree.shapes is not None \
                    and (node.id, f.name) not in bound \
                    and not any(self._starts_together(s) for s in scopes):
                # G4c: no partner in the activity at any of its traversals,
                # so each is partnered through shapes at its solve
                scopes = scopes[:1]
            if not scopes:
                # 4p: the root itself (an auto-export, often one that only
                # serves as an inferred partner): nothing can start with it,
                # so this entry is refused at its first solve and the
                # others still lower
                tree.flow_problems.append(FlowProblem(
                    "stream", "%s: an action with a stream reference cannot "
                    "run as the root action; its partner must start together "
                    "with it in a parallel or schedule block (LRM 13.2 c)"
                    % where, loc=_loc(f) or _loc(self._lay[node.id].dt)))
                continue
            if len(scopes) != 1:
                # M9a6 infers a partner for an action traversed once only
                raise UnsupportedConstructError(
                    "%s: its action is traversed %s; a stream partner is "
                    "only found for an action traversed once (M9 infers the "
                    "rest)" % (where, "more than once" if scopes else "nowhere"),
                    loc=_loc(f))
            sc = scopes[0]
            if (node.id, f.name) in bound and not self._starts_together(sc):
                raise UnsupportedConstructError(
                    "%s: its action must start together with the partner it "
                    "is bound to, as a branch of a parallel or schedule block "
                    "(LRM 13.2 d)" % where, loc=_loc(f))
            # (instance, pool) per component instance the node may run in;
            # a component instantiated twice gives each its own pool (M8b4b).
            pools = self._ref_pools(node, f)
            dt = resolve(f.datatype, self.layouts.types)
            refs[(node.id, f.name)] = (node, f, leaves, sc, pools, dt, where)
        pairs = []
        for (a, b) in [r for r in self._bind_pairs if r[0] in refs or r[1] in refs]:
            if a not in refs or b not in refs:
                raise UnsupportedConstructError(
                    "a stream reference is bound to a reference that is not "
                    "a stream (13.2)", loc=_loc(refs.get(a, refs.get(b))[1]))
            ra, rb = refs[a], refs[b]
            if ra[1].kind == rb[1].kind or ra[3] != rb[3] or a[0] == b[0] \
                    or not self._starts_together(ra[3]):
                raise UnsupportedConstructError(
                    "bound %s and %s must be an output and an input of two "
                    "actions that start together, in one parallel or schedule "
                    "block (LRM 13.2 d)"
                    % (ra[6], rb[6]), loc=_loc(ra[1]))
            pairs.append((ra, rb) if ra[1].kind == FieldKind.Output else (rb, ra))
        groups: Dict[tuple, Tuple[list, list]] = {}
        unpaired = []
        for key, r in refs.items():
            if key in bound:
                continue
            if not self._starts_together(r[3]):
                unpaired.append(r)
                continue
            reach = frozenset((p.inst, p.name) for _, p in r[4])
            g = groups.setdefault((r[3], reach, id(r[5])), ([], []))
            g[0 if r[1].kind == FieldKind.Output else 1].append(r)
        for outs, ins in groups.values():
            unpaired.extend(outs[len(ins):] + ins[len(outs):])
            for o, i in zip(outs, ins):
                if o[0].id == i[0].id:
                    raise UnsupportedConstructError(
                        "%s: an action cannot be its own stream partner "
                        "(LRM 13.2 d)" % o[6], loc=_loc(o[1]))
                pairs.append((o, i))
        self._stream_pairs = [(o[0].id, o[1].name, i[0].id, i[1].name, "stream")
                              for o, i in pairs if (o[0].id, o[1].name) not in bound]
        self._spairs = pairs
        return unpaired

    def _starts_together(self, sc) -> bool:
        return self.tree.scopes[sc].kind in (ScopeKind.PARALLEL, ScopeKind.SCHEDULE)

    def _stream_cons(self) -> None:
        """Each stream pair exchanges one object: each leaf of the output
        equals the input's."""
        tree = self.tree
        for o, i in self._spairs:
            ob = {leaf.name[len(o[1].name) + 1:]: slot for slot, leaf in o[2]}
            ib = {leaf.name[len(i[1].name) + 1:]: slot for slot, leaf in i[2]}
            cs = [ConstraintExpr(expr=E.ExprBin(
                lhs=E.ExprRefField(base=E.TypeExprRefSelf(), index=ob[n]),
                op=E.BinOp.Eq,
                rhs=E.ExprRefField(base=E.TypeExprRefSelf(), index=ib[n])))
                for n in sorted(set(ob) & set(ib))]
            cs.extend(self._same_pool(o, i))
            if cs:
                sc = o[3]
                self._flow_cons.append((cs, ScopeConstraintKind.ACTIVITY,
                                        tree.scopes[sc].node, sc, "stream"))

    def _same_pool(self, o, i) -> list:
        """Stream partners exchange through one pool (LRM 13.2 c): where
        either may run in several component instances, rule out each pair
        of instances whose pools differ."""
        co, ci = self._comp_of(o[0].id), self._comp_of(i[0].id)
        key = lambda p: (p.inst, p.name)
        cs = []
        for k1, p1 in o[4]:
            for k2, p2 in i[4]:
                if key(p1) == key(p2) or (co == ci and k1 != k2):
                    continue
                if co[0] is None and ci[0] is None:
                    raise UnsupportedConstructError(
                        "%s and its partner %s reach different pools "
                        "(LRM 13.2 c)" % (o[6], i[6]), loc=_loc(o[1]))
                eo = E.ExprBin(lhs=self._comp_expr(*co), op=E.BinOp.Eq,
                               rhs=E.ExprConstant(value=k1))
                ni = E.ExprBin(lhs=self._comp_expr(*ci), op=E.BinOp.NotEq,
                               rhs=E.ExprConstant(value=k2))
                cs.append(ConstraintExpr(expr=E.ExprBin(
                    lhs=self._comp_expr(*co), op=E.BinOp.NotEq,
                    rhs=E.ExprConstant(value=k1))) if co == ci
                    else ConstraintImplies(antecedent=eo, body=[ConstraintExpr(expr=ni)]))
        return cs

    def _ref_pools(self, node, f, strict: bool = True,
                   elem: Optional[int] = None) -> List[Tuple[int, Any]]:
        """``(instance, pool)`` for each component instance *node* may run
        in: the pool reference *f* then uses (LRM 12.3). Not *strict*: an
        empty list where a pool is missing. With *elem*, the pool of that
        element of array *f*, which a bind may name alone (4k2c, Ex 116)."""
        if self.table is None and not strict:
            return []
        if self.table is None:
            raise UnsupportedConstructError(
                "reference %r of %r needs a pool, and there is no component "
                "tree to find one in" % (f.name, node.type_qname), loc=_loc(f))
        out = []
        for k in self._instances(node.id):
            if elem is None and self.table.elem_bound(k, node.type_qname, f):
                raise UnsupportedConstructError(
                    "reference array %r of %r has its elements bound to pools "
                    "one by one; not supported yet" % (f.name, node.type_qname),
                    loc=_loc(f) or _loc(self.layouts.types.get(node.type_qname)))
            p = self.table.pool_of(k, node.type_qname, f, elem=elem)
            if p is None and not strict:
                return []
            if p is None:
                raise UnsupportedConstructError(
                    "reference %r of %r is bound to no pool in component "
                    "instance %r (12.3)" % (f.name if elem is None
                                            else "%s[%d]" % (f.name, elem),
                                            node.type_qname,
                                            self.table.insts[k][1] or "<root>"),
                    loc=_loc(f))
            out.append((k, p))
        return out

    def _pool(self, p, kind: str, dt=None) -> int:
        """The id of pool instance *p* in the tree; a state pool gets its
        current object's slots, and its initial object as variables of the
        root (D-B14)."""
        pid = self._pool_ids.get(p)
        if pid is not None:
            return pid
        pid = len(self.tree.pools)
        self._pool_ids[p] = pid
        sp = ScPool(id=pid, inst=p.inst, name=p.name, kind=kind, size=p.size)
        self.tree.pools.append(sp)
        types = self.layouts.types
        if kind == "buffer":
            sp.leaves = [leaf.name for leaf in object_leaves(dt, types)]
        if kind != "state":
            return pid
        st = resolve(dt, types)
        leaves = object_leaves(st, types)
        where = "%s@%s" % (p.name, self.table.insts[p.inst][1] or "<root>")
        init: Dict[str, int] = {}
        for leaf in leaves:
            sp.leaves.append(leaf.name)
            sp.slots.append(self._new_aux(0))
            slot = self._new_aux(0)
            init[leaf.name] = slot
            dom = leaf_domain(leaf, types)
            self._aux_vars.setdefault(0, []).append(ScScopeVar(
                name="%s.$init.%s" % (where, leaf.name), node=0, slot=slot,
                width=dom.width, signed=dom.signed, rand=True))
            held = domain_expr(slot, dom)
            if held is not None:
                self._flow_cons.append(([ConstraintExpr(expr=held)],
                                        ScopeConstraintKind.TYPE, 0, None, "pool"))
        sp.init_slots = [init[n] for n in sp.leaves]
        # The initial object: `initial` is true, and the type's constraints
        # hold on it (12.5).
        resolve_init = slot_resolver(init)
        cs = []
        if "initial" in init:
            cs.append(ConstraintExpr(expr=E.ExprBin(
                lhs=E.ExprRefField(base=E.TypeExprRefSelf(), index=init["initial"]),
                op=E.BinOp.Eq, rhs=E.ExprConstant(value=1))))
        for fn in struct_functions(st, types):
            meta = getattr(fn, "metadata", None) or {}
            if not meta.get("_is_constraint"):
                continue
            for s in getattr(fn, "body", []) or []:
                if not mentions_prev(s):        # vacuous on the initial object
                    cs.extend(stmt_to_constraints(s, resolve_init, fn))
        self._flow_cons.append((cs, ScopeConstraintKind.TYPE, 0, None, "state-initial"))
        self._needs_cone.add(0)
        return pid

    def _state(self, node, f, leaves, ref=None, dt=None, elem=None) -> None:
        """A state input reads its pool's current object, pinned when its
        node is solved; a state output is not the initial object, and is
        copied into the current object when its node completes (12.5).
        *ref*, *dt* and *elem* name one element of an array *f* (4k2b)."""
        ref, dt = ref or f.name, dt or f.datatype
        pools = self._ref_pools(node, f, elem=elem)
        distinct = {p for _, p in pools}
        if len(distinct) != 1:
            raise UnsupportedConstructError(
                "state reference %r of %r reaches a different pool in each "
                "component instance it may run in; not supported yet"
                % (f.name, node.type_qname), loc=_loc(f))
        pid = self._pool(next(iter(distinct)), "state", dt)
        pool = self.tree.pools[pid]
        by_name = {leaf.name[len(f.name) + 1:]: slot for slot, leaf in leaves}
        if f.kind == FieldKind.Input:
            for name, cur in zip(pool.leaves, pool.slots):
                self._live_from[by_name[name]] = cur
            self._state_reads.append((node.id, pid, {
                cur: by_name[name] for name, cur in zip(pool.leaves, pool.slots)}))
        else:
            if "initial" in by_name:
                self._flow_cons.append(([ConstraintExpr(expr=E.ExprBin(
                    lhs=E.ExprRefField(base=E.TypeExprRefSelf(), index=by_name["initial"]),
                    op=E.BinOp.Eq, rhs=E.ExprConstant(value=0)))],
                    ScopeConstraintKind.TYPE, node.id, None, "state-input"))
            # `prev` (13.3): the pool's current object when the node is
            # solved, read like a state input.
            dom_of = {leaf.name[len(f.name) + 1:]: leaf for _, leaf in leaves}
            prev = self._prev.setdefault((node.id, ref), {})
            for name, cur in zip(pool.leaves, pool.slots):
                dom = leaf_domain(dom_of[name], self.layouts.types)
                aux = self._new_aux(node.id)
                prev[name] = aux
                self._aux_vars.setdefault(node.id, []).append(ScScopeVar(
                    name="%s%s.prev.%s" % (node.path + "." if node.path else "", ref, name),
                    node=node.id, slot=aux, width=dom.width, signed=dom.signed,
                    rand=False, live_from=cur))
            self._state_reads.append((node.id, pid, {
                cur: prev[name] for name, cur in zip(pool.leaves, pool.slots)}))
            node.state_writes.append(ScStateWrite(
                ref=ref, src=[by_name[n] for n in pool.leaves],
                pools=[(k, pid) for k, _ in pools]))
        self._needs_cone.add(node.id)

    def _pick(self, node, f, leaves, ref=None, dt=None, elem=None) -> None:
        """A buffer input no ``bind`` connects is one of the objects its
        pool already holds (B5d): its leaves, and the pool it is picked
        from, are free until its node is solved, when the activation tries
        the pool's completed objects in a seeded order (D-B5). *ref* and
        *dt* (and *elem*, its index) name one element of an array *f* (4k2b)."""
        ref, dt = ref or f.name, dt or f.datatype
        pools = self._ref_pools(node, f, elem=elem)
        pids = [(k, self._pool(p, "buffer", dt)) for k, p in pools]
        pool = self.tree.pools[pids[0][1]]
        by_name = {leaf.name[len(f.name) + 1:]: slot for slot, leaf in leaves}
        sel = self._new_aux(node.id)
        idx = len(node.picks)
        node.picks.append(ScBufferPick(ref=ref, slots=[by_name[n] for n in pool.leaves],
                                       sel_slot=sel, pools=pids,
                                       infer_nodes=self._inferred.get((node.id, ref), [])))
        for slot in by_name.values():
            self._pick_of[slot] = idx
        self._aux_vars.setdefault(node.id, []).append(ScScopeVar(
            name="%s%s$pool" % ((node.path + ".") if node.path else "", ref),
            node=node.id, slot=sel, width=32, rand=True, pick=idx))
        comp = self._comp_expr(*self._comp_of(node.id))
        ref = E.ExprRefField(base=E.TypeExprRefSelf(), index=sel)
        cs = []
        for k, pid in pids:
            eq = ConstraintExpr(expr=E.ExprBin(lhs=ref, op=E.BinOp.Eq,
                                               rhs=E.ExprConstant(value=pid)))
            cs.append(eq if len(pids) == 1 else ConstraintImplies(
                antecedent=E.ExprBin(lhs=comp, op=E.BinOp.Eq, rhs=E.ExprConstant(value=k)),
                body=[eq]))
        self._flow_cons.append((cs, ScopeConstraintKind.TYPE, node.id, None, "buffer-pick"))
        self._needs_cone.add(node.id)

    def _claims(self, node, f, leaves) -> None:
        """A claim's ``instance_id`` is one of its pool's instances (12.4),
        and not one a claim in force holds: a bit mask of those, pinned when
        the node is solved (D-B12). An array claim (``lock R r[2]``) is one
        claim per element; the claims of one node on one pool hold distinct
        instances (15.2)."""
        if any(leaf.path[1].isdigit() for _, leaf in leaves if len(leaf.path) > 2):
            elems: Dict[str, list] = {}
            for s, leaf in leaves:
                elems.setdefault(leaf.path[1], []).append(
                    (s, leaf._replace(path=leaf.path[:1] + leaf.path[2:])))
            for i, el in elems.items():
                self._claim(node, f, el, "%s[%s]" % (f.name, i))
            return
        self._claim(node, f, leaves, f.name)

    def _claim(self, node, f, leaves, ref_name) -> None:
        lock = f.kind == FieldKind.Lock
        iid = next((s for s, leaf in leaves if leaf.path[1:] == ("instance_id",)), None)
        if iid is None:
            raise UnsupportedConstructError(
                "resource %r of %r has no instance_id" % (f.name, node.type_qname),
                loc=_loc(f))
        attrs = [(s, leaf) for s, leaf in leaves
                 if leaf.rand and leaf.path[1:] != ("instance_id",)]
        pools = self._ref_pools(node, f)
        comp = self._comp_expr(*self._comp_of(node.id))
        ref = E.ExprRefField(base=E.TypeExprRefSelf(), index=iid)
        masks: Dict[Any, int] = {}
        claim = ScClaim(ref=ref_name, lock=lock, iid_slot=iid)
        for k, p in pools:
            if not p.size or p.size < 1:
                raise UnsupportedConstructError(
                    "resource pool %s has no instances (12.4)" % p, loc=_loc(f))
            pid = self._pool(p, "resource")
            claim.pools.append((k, pid))
            if p not in masks:
                # The busy mask, one variable per BUSY_WORD_BITS instances.
                masks[p] = []
                for w in range(-(-p.size // BUSY_WORD_BITS)):
                    slot = self._new_aux(node.id)
                    masks[p].append(slot)
                    self._aux_vars.setdefault(node.id, []).append(ScScopeVar(
                        name="%s%s$busy@%d%s" % ((node.path + ".") if node.path else "",
                                                 ref_name, pid, ("." + str(w)) if w else ""),
                        node=node.id, slot=slot, width=min(BUSY_WORD_BITS, p.size - BUSY_WORD_BITS * w), rand=True,
                        busy_pool=pid, busy_lock=lock, busy_word=w))
            body = [ConstraintExpr(expr=E.ExprBin(lhs=ref, op=E.BinOp.Lt,
                                                  rhs=E.ExprConstant(value=p.size)))]
            for w, slot in enumerate(masks[p]):
                mask = E.ExprRefField(base=E.TypeExprRefSelf(), index=slot)
                bit = ref if not w else E.ExprBin(lhs=ref, op=E.BinOp.Sub,
                                                  rhs=E.ExprConstant(value=BUSY_WORD_BITS * w))
                free = ConstraintExpr(expr=E.ExprBin(
                    lhs=E.ExprBin(lhs=E.ExprBin(lhs=mask, op=E.BinOp.RShift, rhs=bit),
                                  op=E.BinOp.BitAnd, rhs=E.ExprConstant(value=1)),
                    op=E.BinOp.Eq, rhs=E.ExprConstant(value=0)))
                if len(masks[p]) == 1:
                    body.append(free)
                else:
                    lo = E.ExprBin(lhs=ref, op=E.BinOp.GtE, rhs=E.ExprConstant(value=BUSY_WORD_BITS * w))
                    hi = E.ExprBin(lhs=ref, op=E.BinOp.Lt, rhs=E.ExprConstant(value=BUSY_WORD_BITS * (w + 1)))
                    body.append(ConstraintImplies(
                        antecedent=E.ExprBin(lhs=lo, op=E.BinOp.And, rhs=hi), body=[free]))
            body.extend(self._claim_attrs(p, pid, ref, attrs))
            cs = body if len(pools) == 1 else [ConstraintImplies(
                antecedent=E.ExprBin(lhs=comp, op=E.BinOp.Eq, rhs=E.ExprConstant(value=k)),
                body=body)]
            self._flow_cons.append((cs, ScopeConstraintKind.TYPE, node.id, None,
                                    "resource-claim"))
        for other in node.claims:
            # one action never claims one instance twice
            ne = [ConstraintExpr(expr=E.ExprBin(
                lhs=ref, op=E.BinOp.NotEq,
                rhs=E.ExprRefField(base=E.TypeExprRefSelf(), index=other.iid_slot)))]
            same = [k for k, pid in claim.pools if (k, pid) in other.pools]
            if len(same) == len(claim.pools) == len(other.pools):
                cs = ne
            else:
                cs = [ConstraintImplies(antecedent=E.ExprBin(
                    lhs=comp, op=E.BinOp.Eq, rhs=E.ExprConstant(value=k)), body=ne)
                    for k in same]
            if cs:
                self._flow_cons.append((cs, ScopeConstraintKind.TYPE, node.id, None,
                                        "resource-claim"))
        node.claims.append(claim)
        self._needs_cone.add(node.id)

    def _claim_attrs(self, p, pid, ref, attrs) -> list:
        """A resource instance's rand attributes are one value per instance,
        whichever actions claim it (16.4.4): variables of the root, one per
        instance and attribute, solved with every claim that may take it.
        A claim's attribute equals that of the instance it holds."""
        if not attrs:
            return []
        table = self._res_attrs.setdefault(pid, {})
        where = "%s@%s" % (p.name, self.table.insts[p.inst][1] or "<root>")
        types = self.layouts.types
        out = []
        for s, leaf in attrs:
            name = ".".join(leaf.path[1:])
            slots = table.get(name)
            if slots is None:
                dom = leaf_domain(leaf, types)
                slots = table[name] = []
                for k in range(p.size):
                    slot = self._new_aux(0)
                    slots.append(slot)
                    self._aux_vars.setdefault(0, []).append(ScScopeVar(
                        name="%s[%d].%s" % (where, k, name), node=0, slot=slot,
                        width=dom.width, signed=dom.signed, rand=True,
                        attr_pool=pid, attr_inst=k))
                    held = domain_expr(slot, dom)
                    if held is not None:
                        self._flow_cons.append(([ConstraintExpr(expr=held)],
                                                ScopeConstraintKind.TYPE, 0, None,
                                                "resource-attr"))
                self._needs_cone.add(0)
            mine = E.ExprRefField(base=E.TypeExprRefSelf(), index=s)
            for k, slot in enumerate(slots):
                out.append(ConstraintImplies(
                    antecedent=E.ExprBin(lhs=ref, op=E.BinOp.Eq,
                                         rhs=E.ExprConstant(value=k)),
                    body=[ConstraintExpr(expr=E.ExprBin(
                        lhs=mine, op=E.BinOp.Eq,
                        rhs=E.ExprRefField(base=E.TypeExprRefSelf(), index=slot)))]))
        return out

    # -- constraints and cones ----------------------------------------------

    def _existence(self, out) -> None:
        """Replicate D3: a hard constraint of a node's type that reads copy
        k of a BOUNDED label array ``R`` (``R[k].p.v == 4``) implies the copy
        exists, so the cone also gets ``count > k``."""
        def under(nid):
            yield nid
            for c in self.tree.nodes[nid].children:
                yield from under(c)
        for node in self.tree.nodes:
            lay = self._lay[node.id]
            recs = [r for r in lay.node_arrays.values() if r.realization == BOUNDED]
            if not recs:
                continue
            resolve = self._resolver(node.id, dict(lay.fields))
            mine = [sc for sc in out if sc.owner == node.id
                    and sc.kind == ScopeConstraintKind.TYPE
                    and not isinstance(sc.constraint, ConstraintSoft)]
            for rec in recs:
                cnt = resolve_refs(rec.count, resolve)
                for k in range(rec.copies):
                    tag = "%s[%d]" % (rec.site.label, k)
                    # the copy's nodes: keyed `R[k].h` (sequential), or
                    # named so in the scope (a branch `R[k]` of a parallel,
                    # P5.3, keeps its plain keys)
                    named = {v for nm, v in lay.fields.items()
                             if isinstance(nm, str) and isinstance(v, str)
                             and tag in nm.split(".")}
                    copy = {n for (p, key), cid in self._child.items() if p == node.id
                            and (tag in key.split(".") or key in named)
                            for n in under(cid)}
                    # a reference already guarded by `count > k` (an
                    # unrolled foreach or variable index, P4.2) implies nothing
                    tied = {n for sc in mine if copy.intersection(sc.nodes)
                            and not _has_guard(sc.constraint, cnt, k)
                            for n in sc.nodes}
                    if not tied:
                        continue
                    for c in expr_to_constraints(E.ExprBin(
                            lhs=rec.count, op=E.BinOp.Gt, rhs=E.ExprConstant(value=k)),
                            resolve):
                        # in the referencing constraint's cone, so the
                        # count is solved with it
                        nodes = sorted(tied | {self._owner_of(x) for x in self._slots(c)}
                                       - {None})
                        out.append(ScScopeConstraint(
                            constraint=c, nodes=nodes, kind=ScopeConstraintKind.TYPE,
                            owner=node.id, cause="exists"))

    def _lock_limits(self, out) -> None:
        """P5.7: the copies of a bounded replicate that are branches of a
        ``parallel`` lock at once (LRM 11.3.4 a), so its count is no more
        than the copies a pool's instances allow beside the other branches:
        ``count <= k0 + (size - fixed) // per`` (k0 the first guarded copy,
        *per* one copy's locks, *fixed* the other branches'). A lower bound
        of the locks (a traversal's own claims, on scopes that surely run),
        so where it is too lax the run time still reports the conflict."""
        tree = self.tree
        K = ScopeKind
        sure = (K.SEQUENCE, K.ATOMIC, K.LOOP_BODY_CERTAIN, K.REPLICATE_ITER)
        for node in tree.nodes:
            lay = self._lay[node.id]
            if not lay.copy_guards:
                continue
            base = self._scope_base[node.id]
            groups: Dict[Tuple[int, int], list] = {}
            for par, then, other, rid, cnt, k in lay.copy_guards:
                groups.setdefault((base + par, rid), []).append(
                    (base + then, base + other, cnt, k))
            for (par, rid), guards in groups.items():
                # branch scope of each site under *par*, if it surely runs
                # whenever its branch does
                demand: Dict[Any, Dict[int, int]] = {}
                for site in tree.sites:
                    if site.owner != node.id:
                        continue
                    sc, ok = site.scope, True
                    branch = ("site", site.id) if sc == par else None
                    while branch is None and sc is not None:
                        parent = tree.scopes[sc].parent
                        if parent == par:
                            branch = sc
                            break
                        if tree.scopes[sc].kind not in sure:
                            ok = False
                        sc = parent
                    if branch is None or not ok:
                        continue
                    d = demand.setdefault(branch, {})
                    for c in tree.nodes[site.target].claims:
                        pids = {pid for _, pid in c.pools}
                        if c.lock and len(pids) == 1:
                            pid = next(iter(pids))
                            d[pid] = d.get(pid, 0) + 1
                copies = {t for t, _, _, _ in guards} | {o for _, o, _, _ in guards}
                k0 = min(k for _, _, _, k in guards)
                cap = max(k for _, _, _, k in guards) + 1
                limit = None
                for pid, pool in enumerate(tree.pools):
                    per = min(demand.get(t, {}).get(pid, 0) for t, _, _, _ in guards)
                    if not per or not pool.size:
                        continue
                    fixed = sum(d.get(pid, 0) for b, d in demand.items()
                                if b not in copies)
                    lim = k0 + max(pool.size - fixed, 0) // per
                    limit = lim if limit is None else min(limit, lim)
                if limit is None or limit >= cap:
                    continue
                resolve = self._resolver(node.id, dict(lay.fields))
                cnt = guards[0][2]
                for c in expr_to_constraints(E.ExprBin(
                        lhs=cnt, op=E.BinOp.Lt, rhs=E.ExprConstant(value=limit + 1)),
                        resolve):
                    nodes = sorted({self._owner_of(x) for x in self._slots(c)} - {None})
                    out.append(ScScopeConstraint(
                        constraint=c, nodes=nodes or [node.id],
                        kind=ScopeConstraintKind.TYPE, owner=node.id, cause="locks"))

    def _constraints(self) -> List[ScScopeConstraint]:
        tree = self.tree
        out: List[ScScopeConstraint] = []

        def add(cs, kind, owner, scope=None, site=None, cause=""):
            for c in cs:
                nodes = sorted({self._owner_of(s) for s in self._slots(c)} - {None})
                out.append(ScScopeConstraint(constraint=c, nodes=nodes, kind=kind,
                                             owner=owner, scope=scope, site=site,
                                             cause=cause or kind.value))

        defaults: List[D.DefaultStmt] = []
        softs = []
        seq = 0
        for node in tree.nodes:
            lay = self._lay[node.id]
            sbase = self._scope_base[node.id]
            resolve = self._resolver(node.id, dict(lay.fields))
            depth = self._depth(node.id)
            # bug 29: a buffer input's object was solved by its producer,
            # its type's defaults with it (a producer's hard constraint may
            # have overridden one): they are not applied again here
            buf_in = {f.name for f in action_fields(lay.dt, self.layouts.types)
                      if is_ref(f) and f.kind == FieldKind.Input
                      and getattr(getattr(_rtype(f.datatype, self.layouts.types),
                                          "flow_kind", None), "name", None) == "BUFFER"}
            # a flow object's own type constraints, which its producer's
            # output holds too (the cut report tells them apart); not one
            # over `prev`, which ties the object to the one before it
            refs = {f.name for f in action_fields(lay.dt, self.layouts.types) if is_ref(f)}
            flow_in = {s for f in action_fields(lay.dt, self.layouts.types)
                       if is_ref(f) and f.kind == FieldKind.Input
                       for _, s, _ in self._leaves_under(node.id, (f.name,), dict(lay.fields))}
            for prefix, fn in constraint_sites(type_constraints(lay.dt, self.layouts.types), lay.dt,
                                               self.layouts.types):
                for st in getattr(fn, "body", []) or []:
                    if D.is_default(st) and prefix and prefix[0] in buf_in:
                        continue
                    if D.is_default(st):
                        # Higher in the tree, then shallower in the node's
                        # own structs, then later, wins (13.1.11 d).
                        seq += 1
                        path = default_path(st, prefix)
                        defaults.append(D.default_stmt(
                            st, (-depth, -len(prefix), seq), node.id,
                            [(s, lf) for _, s, lf in
                             self._leaves_under(node.id, path, dict(lay.fields))],
                            lambda v, r=resolve, p=prefix: resolve_refs(v, r, p)))
                        continue
                    if (self._mentions_prev(st) and prefix
                            and (node.id, prefix[0]) not in self._prev):
                        # A state input's `prev` held when it was written.
                        continue
                    seq += 1
                    cs = stmt_to_constraints(st, resolve, fn, prefix, soft=True)
                    # A soft ranks as a default does: higher in the tree,
                    # then shallower, then later wins. At one node, the
                    # type's softs rank below its activity constraints',
                    # and those below its `with` blocks' (TYPE < ACTIVITY < WITH).
                    # A flow input's soft ranks below every other: the
                    # object's producer, which solves it first, wins (CS.45).
                    softs.extend(((0 if flow_in.intersection(self._slots(c)) else 1,
                                   -depth, 0, -len(prefix), seq), c) for c in cs
                                 if isinstance(c, ConstraintSoft))
                    add(cs, ScopeConstraintKind.TYPE, node.id,
                        cause="object" if prefix and prefix[0] in refs
                        and not self._mentions_prev(st) else "")
            # A rand leaf holds only its type's values (an enum's members),
            # wherever it is solved.
            for i, leaf in enumerate(lay.own):
                held = leaf.rand and domain_expr(
                    node.base + i, leaf_domain(leaf, self.layouts.types))
                if held:
                    add([ConstraintExpr(expr=held)], ScopeConstraintKind.TYPE, node.id,
                        cause="domain")
            for ac in lay.constraints:
                r = self._resolver(node.id, ac.names)
                for e in ac.stmt.constraints:
                    seq += 1
                    cs = expr_to_constraints(subst_names(e, ac.consts), r, soft=True)
                    softs.extend(((1, -depth, 1, 0, seq), c) for c in cs
                                 if isinstance(c, ConstraintSoft))
                    if ac.blocked is None:
                        add(cs, ScopeConstraintKind.ACTIVITY, node.id, scope=sbase + ac.scope)
                    else:
                        # a constant condition no solve can change: none
                        add([c for c in cs if self._slots(c)],
                            ScopeConstraintKind.IF_BLOCKED, node.id,
                            scope=sbase + ac.blocked)
        # A default, or a disable, that another node wrote changes what this
        # node's own problem would solve: the node is solved in a cone.
        for d in defaults:
            for s in d.slots:
                if self._owner_of(s) != d.owner:
                    self._needs_cone.add(self._owner_of(s))
        for d, c in D.equalities(defaults):
            add([c], ScopeConstraintKind.TYPE, d.owner, cause="default")
        for node in tree.nodes:
            if node.comp_slot is not None:
                add([ConstraintExpr(expr=self._comp_choice(node.id))],
                    ScopeConstraintKind.COMP, node.id, cause="comp-choice")
        for site in tree.sites:
            if site.id not in self._site_src:
                continue                     # an inferred node's (M9a3)
            ce = self._comp_with(site)
            if ce is not None:
                add([ConstraintExpr(expr=ce)], ScopeConstraintKind.WITH,
                    site.owner, site=site.id, cause="comp-with")
            stmt = self._site_src[site.id]
            if not getattr(stmt.stmt, "inline_constraints", None):
                continue
            r = self._resolver(site.owner, stmt.names, target=site.target,
                               indices=tuple(v for v in stmt.indices if v))
            depth = self._depth(site.owner)
            for e in stmt.stmt.inline_constraints:
                seq += 1
                cs = expr_to_constraints(subst_names(e, stmt.consts), r, soft=True)
                for c in cs:
                    if c.loc is None:
                        c.loc = e.loc
                # Written in the owner's activity: above the traversed
                # action's type (one level down) and the owner's own.
                softs.extend(((1, -depth, 2, 0, seq), c) for c in cs
                             if isinstance(c, ConstraintSoft))
                add(cs, ScopeConstraintKind.WITH, site.owner, site=site.id)
        self._existence(out)
        self._lock_limits(out)
        for rank, (_, c) in enumerate(sorted(softs, key=lambda kc: kc[0])):
            c.rank = rank
        for nid, tie, cause in self._comp_ties:
            add([tie], ScopeConstraintKind.COMP, nid, cause=cause)
        for cs, kind, owner, scope, cause in self._flow_cons:
            add(cs, kind, owner, scope=scope, cause=cause)
        # A permanent field held only by `== 0` (the library's default) never
        # outlives its action: its claims in sequence need no solve together.
        held_false = {}
        for c in out:
            for s in self._slots(c.constraint):
                held_false[s] = held_false.get(s, True) and _is_eq_zero(c.constraint, s)
        for ps, cs, owner in self._perm_cons:
            if not held_false.get(ps, False):
                add(cs, ScopeConstraintKind.TYPE, owner, cause="addr-claim-permanent")
        for cs, reader in self._ties(out):
            add(cs, ScopeConstraintKind.FLOW, reader, cause="flow-tie")
        return out

    def _rand_leaf(self, slot: int) -> bool:
        nid = self._owner_of(slot)
        if nid is None or slot in self._aux:
            return False
        return self._lay[nid].own[slot - self.tree.nodes[nid].base].rand

    @staticmethod
    def _eq(a: int, b: int) -> ConstraintExpr:
        return ConstraintExpr(expr=E.ExprBin(
            lhs=E.ExprRefField(base=E.TypeExprRefSelf(), index=a), op=E.BinOp.Eq,
            rhs=E.ExprRefField(base=E.TypeExprRefSelf(), index=b)))

    def _ties(self, cons) -> List[Tuple[list, int]]:
        """Flow ties (pssc cut-points step 6): a state input, a ``prev``, or
        an unbound buffer input is what its producer outputs, as a
        ``bind`` is, so the producer's solve looks ahead to the reader's
        constraints on it (13.4.9). One is added only where a constraint
        needing lookahead reads the input (not its object type's) and the
        activity says which producer that is (``FlowOrder``): for a state,
        the latest writer before the reader; for a buffer, every producer
        that may run before it, each surely once, one of them picked by a
        selector. The reader owns the tie, which holds until it is solved;
        bc drops a tie that leaves no solution (inference may still find a
        producer). Leaves an exec computes are not tied (a granted cut).
        Returns ``(constraints, reader)`` pairs."""
        tree = self.tree
        needs = set()
        for c in cons:
            if c.cause not in NO_LOOKAHEAD_CAUSES:
                needs.update(self._slots(c.constraint))
        order = FlowOrder(tree)
        out: List[Tuple[list, int]] = []
        writers: Dict[int, List[int]] = {}
        for n in tree.nodes:
            if hidden(n.path):
                continue                     # inferred: runs only when a read fails
            for w in n.state_writes:
                for pid in {p for _, p in w.pools}:
                    writers.setdefault(pid, []).append(n.id)
        for nid, pid, by_cur in self._state_reads:
            if hidden(tree.nodes[nid].path) or not needs.intersection(by_cur.values()):
                continue
            w = order.latest(nid, sorted(set(writers.get(pid, ()))))
            if w is None:
                continue
            sw = [x for x in tree.nodes[w].state_writes if {p for _, p in x.pools} == {pid}]
            if len(sw) != 1:
                continue
            eqs = [self._eq(by_cur[cur], src) for cur, src
                   in zip(tree.pools[pid].slots, sw[0].src)
                   if cur in by_cur and self._rand_leaf(src)]
            if eqs:
                out.append((eqs, nid))
        for n in tree.nodes:
            for pk in n.picks:
                pids = {p for _, p in pk.pools}
                if hidden(n.path) or len(pids) != 1 or not needs.intersection(pk.slots):
                    continue
                prods = [(m, w) for m in tree.nodes if not hidden(m.path)
                         for w in m.buffer_writes if pids & {p for _, p in w.pools}
                         and order.may_precede(m.id, n.id)]
                if not prods or not all(
                        {p for _, p in w.pools} == pids
                        and order.certain_before(m.id, n.id, once=True)
                        for m, w in prods):
                    continue
                terms = [[self._eq(s, src) for s, src in zip(pk.slots, w.src)
                          if self._rand_leaf(s) and self._rand_leaf(src)] for _, w in prods]
                if not all(terms):
                    continue
                if len(terms) == 1:
                    out.append((terms[0], n.id))
                    continue
                # which producer's object it will pick: free until it is
                # picked, so a later producer looks ahead only when no
                # earlier one's object will do
                sel = self._new_aux(n.id)
                self._aux_vars.setdefault(n.id, []).append(ScScopeVar(
                    name="%s%s$src" % ((n.path + ".") if n.path else "", pk.ref),
                    node=n.id, slot=sel, width=32, rand=True))
                ref = E.ExprRefField(base=E.TypeExprRefSelf(), index=sel)
                cs = [ConstraintExpr(expr=E.ExprBin(lhs=ref, op=E.BinOp.Lt,
                                                    rhs=E.ExprConstant(value=len(terms))))]
                cs += [ConstraintImplies(
                    antecedent=E.ExprBin(lhs=ref, op=E.BinOp.Eq, rhs=E.ExprConstant(value=k)),
                    body=t) for k, t in enumerate(terms)]
                out.append((cs, n.id))
        return out

    def _cones(self) -> None:
        tree = self.tree
        cons = self._constraints()
        uf = _Find()
        for n in tree.nodes:
            uf.find(n.id)
        for c in cons:
            members = c.nodes or [c.owner]
            for m in members[1:]:
                uf.union(members[0], m)
        groups: Dict[int, List[int]] = {}
        for n in tree.nodes:
            groups.setdefault(uf.find(n.id), []).append(n.id)
        for members in groups.values():
            mset = set(members)
            cs = [c for c in cons if set(c.nodes or [c.owner]) <= mset]
            trivial = len(members) == 1 and all(
                c.kind == ScopeConstraintKind.TYPE and c.owner == members[0]
                for c in cs) and members[0] not in self._needs_cone
            if trivial:
                continue
            tree.cones.append(ScScopeProblem(
                id=len(tree.cones), nodes=sorted(members),
                vars=self._vars(sorted(members), cs), constraints=cs))

    def _vars(self, members: List[int], cs) -> List[ScScopeVar]:
        read = set()
        for c in cs:
            read.update(self._slots(c.constraint))
        out: List[ScScopeVar] = []
        for nid in members:
            node = self.tree.nodes[nid]
            for i, leaf in enumerate(self._lay[nid].own):
                slot = node.base + i
                if not leaf.rand and slot not in read and slot not in self._live_from:
                    continue
                # A list is an array: read, or solved when rand (F6.10e).
                dom = list_elem_domain(leaf, self.layouts.types)
                array = dom is not None
                if not array:
                    dom = leaf_domain(leaf, self.layouts.types)
                out.append(ScScopeVar(
                    name=(node.path + "." if node.path else "") + leaf.name,
                    node=nid, slot=slot, width=dom.width, signed=dom.signed,
                    rand=leaf.rand, live_from=self._live_from.get(slot),
                    pick=self._pick_of.get(slot), array=array))
            if node.comp_slot is not None:
                out.append(ScScopeVar(
                    name=(node.path + "." if node.path else "") + "comp",
                    node=nid, slot=node.comp_slot, width=32, rand=True))
            # (A state pool's initial object is the root's, read or not.)
            out.extend(v for v in self._aux_vars.get(nid, ())
                       if v.slot in read or (v.rand and v.busy_pool is None
                                             and v.loop_local is None))
        return out


def build_tree(layouts: Layouts, root: str, qname: str, comps=None,
               root_comp: Optional[str] = None, claims=None,
               problems: Optional[Dict[str, Any]] = None) -> ScActionTree:
    """The :class:`ScActionTree` of action *qname*, exported as *root*.

    *comps* (``comp_tree.CompLayouts``) and *root_comp*, the root component
    type, place each node in its component instances; without them every
    node runs in the root's. *claims* assigns executor claims
    (:attr:`TreeBuilder.claims`). *problems*, each action type's own solve
    problem, gives the tree's shape table (``tree.shapes``) its templates;
    a buffer input or an unpartnered stream is fed through it (G4d,
    :meth:`TreeBuilder._shape_nodes`)."""
    return TreeBuilder(layouts, comps, root_comp, claims,
                       problems).build(root, qname)


__all__ = ["Layouts", "TypeLayout", "TreeBuilder", "build_tree"]
