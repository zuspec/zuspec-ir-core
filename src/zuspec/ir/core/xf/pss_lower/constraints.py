"""ConstraintCollect (Phase 3) — gather an action's rand fields + constraints
into an explicit :class:`~...scenario.ScSolveProblem`.

For iteration 1 the solve group is a single atomic action: its rand fields
become solver variables (with a fixed field↔var-id map), and its named
constraint blocks (carried on ``ScCoroutine.pending_constraints`` from Phase 1)
become structured constraint IR.

The constraint *bodies* arrive as ``Stmt`` nodes (``StmtExpr`` / ``StmtIf`` /
``StmtUnique`` / ``StmtForeach``) whose field references are name-based
(``ExprAttribute(TypeExprRefSelf(), attr)`` or ``ExprRefUnresolved(name)``). This
pass does two things a solver backend needs:

* **converts** each statement into the first-class :class:`~...constraint.Constraint`
  form (``StmtExpr`` -> ``ConstraintExpr`` / ``ConstraintImplies``; ``StmtIf`` ->
  ``ConstraintIfElse``; ``StmtUnique`` -> ``ConstraintUnique``), and
* **resolves** every field reference to ``ExprRefField(index=slot)`` where ``slot``
  is the field's index in the full field list — the form the solver lowering
  (``build_solve_blob``) addresses variables by.

``foreach`` over a fixed-size array is unrolled, one copy of its body per
element; ``solve...before`` is deferred and reported, not silently dropped. A top-level ``soft``/``dist`` (``StmtSoft``/
``StmtDist``) becomes ``ConstraintSoft``/``ConstraintDist``; one under a
condition is lifted out as ``soft (!c || e)`` (4e); a ``dist`` there is
refused, by the statement's line. ``default`` and ``default
disable`` are resolved over the whole object first (``defaults.py``).
"""
from __future__ import annotations

import dataclasses as dc
import re
from typing import Dict, List, Optional

from ... import constraint as C
from ... import expr as E
from ... import stmt as S
from ...data_type import (DataTypeClass, DataTypeEnum, DataTypeInt, DataTypeList, DataTypeRef,
                          DataTypeSet,
                          DataTypeString)
from ...fields import FieldKind
from ...scenario import ScCoroutine, ScSolveArray, ScSolveProblem, ScSolveVar
from ..validate import UnsupportedConstructError
from ...expr_phase2 import ExprList
from . import defaults as D
from .layout import (action_fields, chain_renames, domain_expr, is_ref, is_struct, leaf_domain,
                     object_layout, rename_members, resolve, struct_chain, struct_fields,
                     struct_functions)


#: ranks below this are a flow input's softs (a producer's soft outranks them)
_INPUT_SOFT_SPAN = 256


def _slots_read(c) -> set:
    """The object slots constraint *c* reads."""
    out = set()

    def walk(x):
        if isinstance(x, E.ExprRefField):
            out.add(x.index)
        elif dc.is_dataclass(x) and not isinstance(x, type):
            for f in dc.fields(x):
                v = getattr(x, f.name)
                for y in (v if isinstance(v, list) else [v]):
                    walk(y)
    walk(c)
    return out


def collect_solve_problem(coro: ScCoroutine, dt: DataTypeClass,
                          types: Optional[Dict[str, object]] = None,
                          handles: Optional[set] = None,
                          sizes: Optional[Dict[str, object]] = None
                          ) -> Optional[ScSolveProblem]:
    """Build a :class:`ScSolveProblem` for *coro* from action *dt*.

    Returns ``None`` when there is nothing to solve (no rand fields and no
    constraints).  Does not mutate *coro*; the caller decides placement.

    Slots come from the flattened layout (``layout.object_layout``): a rand
    struct attribute is one variable per rand leaf, and the constraints its
    struct type declares are in force on it, with ``self`` meaning the
    attribute (``self.f`` in ``struct S`` is ``self.s.f`` on the action).

    *handles* names the action's sub-action handle fields. A constraint
    that reads through one (``a.val < b.val``) ties nodes of the action
    tree: it belongs to the tree's cone (``action_tree``), which solves it
    with lookahead, so it is left out here. *sizes* maps a BOUNDED label
    array to its count expression: ``R.size()`` reads the count (P4.2).
    """
    leaves = object_layout(action_fields(dt, types), types)
    rand_leaves = [(i, leaf) for i, leaf in enumerate(leaves) if leaf.rand]

    # dotted leaf path -> object slot, for reference resolution.
    slots = {leaf.name: i for i, leaf in enumerate(leaves)}
    resolve = slot_resolver(slots)
    if sizes:
        resolve.live = lambda root, path: (
            resolve_refs(sizes[".".join(path)], resolve)
            if root == "self" and ".".join(path) in sizes else None)
    # A flow input's object: its producer's softs outrank the consumer's
    # (CS.45), in this problem and in one composed with the producer's.
    in_slots = {i for f in action_fields(dt, types)
                if is_ref(f) and f.kind == FieldKind.Input
                for i, leaf in enumerate(leaves)
                if leaf.name == f.name or leaf.name.startswith(f.name + ".")}

    constraints: List[C.Constraint] = []
    defaults: List[D.DefaultStmt] = []
    softs = []
    #: constraints reading a component attribute: the cone's, and the
    #: shape table's (``comp_constraints``), not this problem's
    comp_cons: List[C.Constraint] = []
    for seq, (prefix, fn) in enumerate(constraint_sites(coro.pending_constraints, dt, types)):
        for st in getattr(fn, "body", []) or []:
            if D.is_default(st):
                # The action is the highest-level context here; a struct
                # attribute's type is lower the deeper it is (13.1.11 d).
                path = default_path(st, prefix)
                if handles and path[0].partition("[")[0] in handles:
                    continue                    # a child's: the tree's cone
                defaults.append(D.default_stmt(
                    st, (-len(prefix), seq), None, leaves_under(leaves, path),
                    lambda v: resolve_refs(v, resolve, prefix)))
                continue
            if mentions_prev(st):
                # A state's `prev` (13.3) is only known in the action tree,
                # which pins it; the initial object satisfies it vacuously.
                continue
            # One through a sub-action handle, or reading a component
            # attribute, belongs to the action tree's cone, and a node whose
            # type reads `comp.f` is always solved in one.
            if handles and isinstance(st, S.StmtForeach) and reads_handle(st.iter, handles):
                # `foreach (R[i])` over a replicate label array (or a
                # handle array): unrolled over the copies in the tree's cone.
                continue
            for c in stmt_to_constraints(st, resolve, fn, prefix, soft=True):
                if handles and reads_handle(c, handles):
                    continue
                if reads_comp(c):
                    # kept aside for the shape table (G4d), whose shapes
                    # are per component instance
                    comp_cons.append(c)
                    continue
                if isinstance(c, C.ConstraintSoft):
                    # Shallower in the object, then later, wins (as for
                    # defaults); ranks are numbered once all are seen.
                    low = bool(in_slots.intersection(_slots_read(c)))
                    softs.append(((not low, -len(prefix), seq, len(softs)), c))
                constraints.append(c)
    for rank, (k, c) in enumerate(sorted(softs, key=lambda kc: kc[0])):
        # an input's softs below _INPUT_SOFT_SPAN, every other above it
        c.rank = rank + (_INPUT_SOFT_SPAN if k[0] else 0)
    constraints.extend(c for _, c in D.equalities(defaults))

    if not rand_leaves and not constraints:
        return None

    vars_: List[ScSolveVar] = []
    writeback = {}
    arrays: List[ScSolveArray] = []
    for slot, leaf in rand_leaves:
        # A rand list's elements are solved, as many as it holds (F6.10e).
        dom = list_elem_domain(leaf, types)
        if dom is not None:
            arrays.append(ScSolveArray(name=leaf.name, array_id=len(arrays), slot=slot,
                                       width=dom.width, signed=dom.signed, rand=True))
    rand_leaves = [(s, lf) for s, lf in rand_leaves if s not in {a.slot for a in arrays}]
    for vid, (slot, leaf) in enumerate(rand_leaves):
        f = leaf.field
        if getattr(f, "domain", None) is not None:
            # Inline field domains (`rand bit[8] x in [0..9]`) are not wired up
            # yet — fail loudly rather than solve an unconstrained var.
            raise UnsupportedConstructError(
                "inline field domain on %r is not supported in iteration 1"
                % leaf.name, loc=getattr(f, "loc", None),
                remedy="express the range as a named constraint for now")
        dt = resolve(leaf.datatype, types) if isinstance(leaf.datatype, DataTypeRef) \
            else leaf.datatype
        if isinstance(dt, DataTypeString):
            # 7.1: a string is randomizable, but the solver has integers only
            raise UnsupportedConstructError(
                "rand string %r is not solved on bc" % leaf.name,
                loc=getattr(f, "loc", None),
                remedy="assign it in pre_solve or post_solve instead")
        dom = leaf_domain(leaf, types)
        vars_.append(ScSolveVar(name=leaf.name, var_id=vid, slot=slot,
                                width=dom.width, signed=dom.signed))
        writeback[leaf.name] = vid
        held = domain_expr(slot, dom)
        if held is not None:
            constraints.append(C.ConstraintExpr(expr=held))

    # A non-rand field a constraint reads (set in pre_solve, say) is an
    # input: pinned to its value when the action is solved.
    # A list it reads (`x in l`, `l.size()`) is an input array, as long as
    # the list is when the action is solved.
    rand_slots = {slot for slot, _ in rand_leaves} | {a.slot for a in arrays}
    for slot in sorted(read_slots(constraints) - rand_slots):
        if not 0 <= slot < len(leaves):
            continue
        leaf = leaves[slot]
        dom = list_elem_domain(leaf, types)
        if dom is not None:
            arrays.append(ScSolveArray(name=leaf.name, array_id=len(arrays), slot=slot,
                                       width=dom.width, signed=dom.signed))
            continue
        dom = leaf_domain(leaf, types)
        vars_.append(ScSolveVar(name=leaf.name, var_id=len(vars_), slot=slot,
                                width=dom.width, signed=dom.signed, input=True))

    problem = ScSolveProblem(vars=vars_, constraints=constraints, writeback=writeback,
                             input_arrays=arrays)
    # in memory only (an image does not carry shapes: scenario-shapes G7)
    problem.comp_constraints = comp_cons
    return problem


def list_elem_domain(leaf, types):
    """The solver domain of the elements of list *leaf*, or None when the
    leaf is not a list. A list a constraint reads is an input array of the
    solve (``x in l``, ``l.size()``), so its elements must be integers. A
    set is read the same way, its elements in insertion order (an activity
    ``foreach (e : s)`` reads ``s[i]`` by position, 11.4.3)."""
    dt = resolve(leaf.datatype, types) if isinstance(leaf.datatype, DataTypeRef) \
        else leaf.datatype
    if not isinstance(dt, (DataTypeList, DataTypeSet)):
        return None
    elem = dt.element_type
    if isinstance(elem, DataTypeRef):
        elem = resolve(elem, types)
    if not isinstance(elem, (DataTypeInt, DataTypeEnum)):
        raise UnsupportedConstructError(
            "a constraint reads list %r, whose elements are not integers or "
            "enums" % leaf.name, loc=getattr(leaf.field, "loc", None))
    return leaf_domain(leaf._replace(datatype=elem), types)


def read_slots(cons) -> set:
    """The object slots the constraints *cons* read (``ExprRefField``)."""
    found = set()

    def walk(x):
        if isinstance(x, E.ExprRefField) and isinstance(x.base, E.TypeExprRefSelf):
            found.add(x.index)
            return
        if dc.is_dataclass(x) and not isinstance(x, type):
            for f in dc.fields(x):
                v = getattr(x, f.name)
                for y in (v if isinstance(v, list) else [v]):
                    walk(y)
    for c in cons:
        walk(c)
    return found


def mentions_prev(x) -> bool:
    """Whether *x* reads a state object's ``prev`` (13.3): a constraint that
    does is vacuously satisfied by the initial object."""
    if isinstance(x, E.ExprAttribute) and x.attr == "prev" \
            and isinstance(x.value, E.TypeExprRefSelf):
        return True
    if dc.is_dataclass(x) and not isinstance(x, type):
        for f in dc.fields(x):
            v = getattr(x, f.name)
            if any(mentions_prev(y) for y in (v if isinstance(v, list) else [v])):
                return True
    return False


#: Function names that are part of an action's lifecycle, not constraints.
LIFECYCLE_FUNCS = ("body", "pre_body", "pre_solve", "post_solve")


def is_pending_constraint(f) -> bool:
    """Does function *f* hold constraints that are in force on its type?

    A non-lifecycle function on an action is assumed to be a named constraint
    block. The exception is a generic constraint (PSS 3.1 §13.1.2), which is a
    template: it is inert until referenced, so collecting it here would put a
    body -- and its unbound parameters -- into the solve problem.
    """
    if getattr(f, "name", None) in LIFECYCLE_FUNCS:
        return False
    meta = getattr(f, "metadata", None) or {}
    # A function declared in an action (a pssc extension) is called, not
    # solved: ``ScenarioModule.functions`` has it.
    return not (meta.get("_is_generic_constraint") or meta.get("action_function"))


def type_constraints(dt, types=None) -> list:
    """The constraint blocks in force on action *dt*: its own and, given
    *types*, its bases' -- a derived block replacing a base's of the same
    name (LRM 16.1.3), a base's members renamed as the layout renames them."""
    try:
        chain = struct_chain(dt, types) if types is not None else [dt]
    except UnsupportedConstructError:
        chain = [dt]
    out = []
    for t, ren in zip(chain, chain_renames(chain)):
        for f in getattr(t, "functions", []) or []:
            if is_pending_constraint(f):
                name = getattr(f, "name", None)
                out[:] = [g for g in out if not name or getattr(g, "name", None) != name]
                out.append(rename_members(f, *ren))
    return out


def constraint_sites(pending, dt, types):
    """``(prefix, constraint function)`` for every constraint in force on an
    object of action *dt*: its own (prefix ``()``), then each struct
    attribute's type's, at that attribute's path, recursively -- and each
    flow-object reference's or claim's type's, at the reference.

    A struct's or flow object's ``pre_solve``/``post_solve`` runs with its
    action's (``lower.py`` ``_struct_solve_execs``); a resource object's is
    refused rather than skipped.
    """
    for fn in pending:
        yield (), fn
    yield from _struct_sites(action_fields(dt, types), types, ())


def _struct_sites(fields, types, prefix, claim=None):
    for f in fields:
        # A flow-object reference or a claim holds its object in the
        # action, so the object's type's constraints are in force on it.
        if not (is_struct(f.datatype, types) or (not prefix and is_ref(f))):
            continue
        path = prefix + (f.name,)
        held = (f if not prefix and f.kind in (FieldKind.Lock, FieldKind.Share)
                else claim)
        for fn in struct_functions(f.datatype, types):
            name = getattr(fn, "name", None)
            meta = getattr(fn, "metadata", None) or {}
            if name in ("pre_solve", "post_solve"):
                if held is None:
                    continue
                # A pool's object is shared by every action claiming it; its
                # blocks would run before all of theirs (16.4.12 d).
                raise UnsupportedConstructError(
                    "exec %s of resource %r (claim %r) is not supported yet"
                    % (name, getattr(resolve(held.datatype, types), "name", "?"),
                       ".".join(path)), loc=getattr(fn, "loc", None))
            if meta.get("_is_generic_constraint"):
                continue
            if not meta.get("_is_constraint"):
                raise UnsupportedConstructError(
                    "%r in struct %r (attribute %r) is not supported yet"
                    % (name, getattr(resolve(f.datatype, types), "name", "?"),
                       ".".join(path)), loc=getattr(fn, "loc", None))
            yield path, fn
        yield from _struct_sites(struct_fields(f.datatype, types), types, path, held)


# --------------------------------------------------------------------------- #
# Stmt -> structured Constraint conversion
# --------------------------------------------------------------------------- #

def default_path(stmt, prefix=()) -> tuple:
    """The ``self`` path a ``default``/``default disable`` names."""
    rp = ref_path(stmt.target)
    if rp is None and isinstance(stmt.target, E.ExprRefUnresolved):
        rp = ("self", (stmt.target.name,))
    if rp is None or rp[0] != "self":
        raise UnsupportedConstructError(
            "'default' target is not an attribute path", loc=getattr(stmt, "loc", None))
    return tuple(prefix) + rp[1]


def leaves_under(leaves, path) -> list:
    """``[(slot, Leaf)]``: the scalar *path* names in *leaves* (one object's
    layout), or every scalar under it if it names an aggregate."""
    name = ".".join(path)
    return [(i, lf) for i, lf in enumerate(leaves)
            if lf.name == name or lf.name.startswith(name + ".")]


def slot_resolver(slots: Dict[str, int]):
    """A resolver over one object: ``self`` paths only, by dotted leaf name."""
    def resolve(root: str, path) -> Optional[int]:
        return slots.get(".".join(path)) if root == "self" else None

    def leaves(root: str, path):
        if root != "self":
            return None
        name = ".".join(path)
        return [(n[len(name) + 1:], s) for n, s in slots.items()
                if n.startswith(name + ".")]
    resolve.leaves = leaves
    return resolve


def stmt_to_constraints(stmt, resolve, fn, prefix=(), soft=False) -> List[C.Constraint]:
    """:func:`_stmt_to_constraints`, each result carrying *stmt*'s source
    location (an unsat solve names its conflicting constraints by it)."""
    out = _stmt_to_constraints(stmt, resolve, fn, prefix, soft)
    loc = getattr(stmt, "loc", None)
    if loc is not None:
        for c in out:
            if getattr(c, "loc", None) is None:
                c.loc = loc
    return out


def _stmt_to_constraints(stmt, resolve, fn, prefix=(), soft=False) -> List[C.Constraint]:
    """Convert one constraint-body statement into resolved structured
    constraints. *prefix* is the path of the struct attribute the
    statement's ``self`` stands for (``()`` for the action itself);
    *resolve* maps a reference (see :func:`resolve_refs`) to a slot.

    *soft* accepts a top-level ``soft`` statement (a ``ConstraintSoft`` of
    rank 0; the caller ranks it) and a top-level ``dist`` (a
    ``ConstraintDist``). Without it, or under a condition, both are refused:
    the caller cannot rank a soft, and the solver takes a dist only at top
    level."""
    def res(e):
        return resolve_refs(e, resolve, prefix)

    if isinstance(stmt, S.StmtExpr):
        return expr_to_constraints(stmt.expr, resolve, prefix)

    # A top-level default is resolved with the object's others (defaults.py);
    # one that reaches here is under a condition.
    D.check_unconditioned(stmt, fn)

    if isinstance(stmt, S.StmtIf):
        # A soft under the condition is lifted out as `soft (c -> e)`
        # (`soft (!c -> e)` for the else), ranked with the block's other
        # softs in statement order (LRM 13.1.12).
        cond = res(stmt.test)
        then_body = _lift_softs(stmt.body, resolve, fn, prefix, soft)
        else_body = _lift_softs(stmt.orelse, resolve, fn, prefix, soft)
        lifted = ([_guard_soft(cond, c) for c in then_body if isinstance(c, C.ConstraintSoft)]
                  + [_guard_soft(E.ExprUnary(op=E.UnaryOp.Not, operand=cond), c)
                     for c in else_body if isinstance(c, C.ConstraintSoft)])
        then_body = [c for c in then_body if not isinstance(c, C.ConstraintSoft)]
        else_body = [c for c in else_body if not isinstance(c, C.ConstraintSoft)]
        out = []
        if then_body or else_body or not lifted:
            out.append(C.ConstraintIfElse(cond=cond, then_body=then_body,
                                          else_body=else_body))
        return out + lifted

    if isinstance(stmt, S.StmtUnique):
        if stmt.items:
            loc = getattr(stmt, "loc", None)
            items = []                              # (guard or None, item)
            for x in stmt.items:
                g = _slice_guarded(x, resolve, prefix, loc)
                if g is None:
                    elems = _unique_elements(x, resolve, prefix, loc)
                    g = [(None, y) for y in (elems if elems is not None else [res(x)])]
                items.extend(g)
            if all(g is None for g, _ in items):
                return [C.ConstraintUnique(items=[y for _, y in items])]
            # A slice with random bounds (CS.26): each pair of items differs
            # when both are in their slices.
            out = []
            for i, (ga, a) in enumerate(items):
                for gb, b in items[i + 1:]:
                    ne = C.ConstraintExpr(expr=E.ExprBin(lhs=a, op=E.BinOp.NotEq, rhs=b))
                    gs = [g for g in (ga, gb) if g is not None]
                    out.append(ne if not gs else C.ConstraintIfElse(
                        cond=gs[0] if len(gs) == 1 else E.ExprBool(op=E.BoolOp.And, values=gs),
                        then_body=[ne]))
            return out
        items = []
        for v in stmt.vars:
            slot = resolve("self", prefix + (v,))
            if slot is None:
                raise UnsupportedConstructError(
                    "unique names field %r which is not a field of this type" % v,
                    loc=getattr(stmt, "loc", None))
            items.append(E.ExprRefField(base=E.TypeExprRefSelf(), index=slot))
        return [C.ConstraintUnique(items=items)]

    if soft and isinstance(stmt, S.StmtSoft):
        return [C.ConstraintSoft(expr=res(var_index_expand(stmt.expr, resolve, prefix)))]

    if soft and isinstance(stmt, S.StmtDist):
        return [C.ConstraintDist(
            target=res(stmt.target),
            weights=[C.DistWeight(rng=res(w.rng),
                                  weight=None if w.weight is None else res(w.weight),
                                  per_value=w.per_value)
                     for w in stmt.weights])]

    if isinstance(stmt, (S.StmtSoft, S.StmtDist)):
        # Not lowered to the solver yet; solving without it would be a weaker
        # problem than the one written.
        refuse_soft_dist(stmt, fn)

    if isinstance(stmt, S.StmtForeach):
        return foreach_to_constraints(stmt, resolve, fn, prefix, soft)

    raise UnsupportedConstructError(
        "constraint %r holds an unsupported statement %s"
        % (getattr(fn, "name", "?"), type(stmt).__name__),
        loc=getattr(stmt, "loc", None))


def _unique_elements(e, resolve, prefix, loc=None, what="unique"):
    """The element slots of a fixed-size array of scalars that a ``unique``
    operand names (``unique {arr}``: every element distinct, F6.2c), in index
    order, or None if *e* is not such an array.

    A slice ``arr[lo..hi]`` with constant bounds names elements lo to hi of
    such an array (3.1, 8.5.9); none if lo > hi (an empty slice). Random
    bounds are :func:`_slice_guarded`'s; here they are refused, as is a slice
    of anything else: it is never one item."""
    if isinstance(e, E.ExprSubscript) and isinstance(e.slice, E.ExprSlice) \
            and not e.slice.is_bit_slice:
        loc = getattr(e, "loc", None) or getattr(e.slice, "loc", None) or loc
        elems = _unique_elements(e.value, resolve, prefix)
        if elems is None:
            raise UnsupportedConstructError(
                "%s over a slice of something other than a fixed-size "
                "array of scalars is not supported" % what, loc=loc)
        lo = 0 if e.slice.lower is None else const_int(e.slice.lower)
        hi = len(elems) - 1 if e.slice.upper is None else const_int(e.slice.upper)
        if lo is None or hi is None:
            raise UnsupportedConstructError(
                "%s over a slice with non-constant bounds is not supported"
                % what, loc=loc)
        if lo > hi:
            return []                            # empty: names no element
        if lo < 0 or hi >= len(elems):
            raise UnsupportedConstructError(
                "%s over slice [%d..%d] of a %d-element array: the slice "
                "is out of bounds" % (what, lo, hi, len(elems)), loc=loc)
        return elems[lo:hi + 1]
    rp = ref_path(e)
    leaves = getattr(resolve, "leaves", None)
    if rp is None or leaves is None:
        return None
    root, path = rp
    if root == "self":
        path = prefix + path
    if resolve(root, path) is not None:
        return None                              # a scalar
    elems = leaves(root, index_path(path)) or []
    if not elems or not all(n.isdigit() for n, _ in elems):
        return None
    return [E.ExprRefField(base=E.TypeExprRefSelf(), index=s)
            for _, s in sorted(elems, key=lambda ns: int(ns[0]))]


def _slice_guarded(e, resolve, prefix, loc=None, what="unique"):
    """A slice ``arr[lo..hi]`` of a fixed-size array of scalars with a
    non-constant bound (CS.26, EX-CON.7), as ``(guard, element)`` per element
    of the array: *guard* holds when the element's index is in ``lo..hi``
    (None when it always is). None if *e* is not such a slice."""
    if not (isinstance(e, E.ExprSubscript) and isinstance(e.slice, E.ExprSlice)
            and not e.slice.is_bit_slice):
        return None
    sl = e.slice
    if all(b is None or const_int(b) is not None for b in (sl.lower, sl.upper)):
        return None
    loc = getattr(e, "loc", None) or getattr(sl, "loc", None) or loc
    elems = _unique_elements(e.value, resolve, prefix)
    if elems is None:
        raise UnsupportedConstructError(
            "%s over a slice of something other than a fixed-size "
            "array of scalars is not supported" % what, loc=loc)
    bounds = []
    for b, op in ((sl.lower, E.BinOp.LtE), (sl.upper, E.BinOp.GtE)):
        if b is not None and const_int(b) is None:
            bounds.append((resolve_refs(b, resolve, prefix), op))
    out = []
    for k, y in enumerate(elems):
        lo, hi = const_int(sl.lower) if sl.lower is not None else 0, \
            const_int(sl.upper) if sl.upper is not None else len(elems) - 1
        if (lo is not None and k < lo) or (hi is not None and k > hi):
            continue                             # a constant bound excludes it
        gs = [E.ExprBin(lhs=b, op=op, rhs=E.ExprConstant(value=k)) for b, op in bounds]
        out.append((gs[0] if len(gs) == 1 else E.ExprBool(op=E.BoolOp.And, values=gs), y))
    return out


def foreach_to_constraints(stmt, resolve, fn, prefix=(), soft=False) -> List[C.Constraint]:
    """``foreach (v : a[i]) { body }`` over a fixed-size array, unrolled: the
    body once per element, ``i`` the element's index and ``v`` the element
    (``a[k]``), so each copy names scalar slots and the solver needs no
    array support (F6.2a)."""
    loc = getattr(stmt, "loc", None)
    rp = ref_path(stmt.iter)
    leaves = getattr(resolve, "leaves", None)
    count = None
    if rp is not None and leaves is not None:
        root, path = rp
        if root == "self":
            path = prefix + path
        idx = {n.split(".", 1)[0] for n, _ in (leaves(root, index_path(path)) or [])}
        if idx and all(i.isdigit() for i in idx):
            count = max(int(i) for i in idx) + 1
    copies = getattr(resolve, "copies", None)
    live = None
    if count is None and rp is not None and copies is not None:
        # `foreach (R[i])` over a replicate label array: one body per copy
        # (P3.4); `R[k]` in the body names copy k. Over a BOUNDED array
        # copy k's body holds only while the copy exists (P4.2).
        root, path = rp
        n = copies(root, prefix + path if root == "self" else path)
        if n:
            count = n
            live = _live(resolve, root, path, prefix)
    tgt = stmt.target.name if isinstance(stmt.target, E.ExprRefLocal) else None
    ix = stmt.index_var.name if isinstance(stmt.index_var, E.ExprRefLocal) else None
    if count is None and rp is not None:
        # A list is one slot, as long as it is when solved: the foreach is
        # kept for the solver, which loops over the list's elements (F6.10e).
        root, path = rp
        slot = resolve(root, prefix + path if root == "self" else path)
        if slot is not None:
            ix = ix or "__foreach_ix%d" % id(stmt)
            binds = {}
            if tgt is not None and tgt != ix:
                binds[tgt] = E.ExprSubscript(value=stmt.iter, slice=E.ExprRefLocal(name=ix))
            body = []
            for s in bind_locals(stmt.body or [], binds):
                body.extend(stmt_to_constraints(s, resolve, fn, prefix))
            return [C.ConstraintForeach(array=E.ExprRefField(base=E.TypeExprRefSelf(), index=slot),
                                        index_var=ix, body=body)]
    if count is None:
        raise UnsupportedConstructError(
            "constraint foreach in %r iterates over something other than a "
            "fixed-size array field or list" % getattr(fn, "name", "?"), loc=loc)
    out: List[C.Constraint] = []
    for k in range(count):
        binds = {}
        if tgt is not None and tgt != ix:
            binds[tgt] = E.ExprSubscript(value=stmt.iter, slice=E.ExprConstant(value=k))
        if ix is not None:
            binds[ix] = E.ExprConstant(value=k)
        body = prune_ifs(bind_locals(stmt.body or [], binds))
        if live is not None and body:
            for s in body:
                if isinstance(s, S.StmtDist):
                    refuse_soft_dist(s, fn)
            body = [S.StmtIf(test=_live_guard(live, k), body=body, orelse=[])]
        for s in body:
            # A soft in the body is one soft per element, the later element
            # ranked higher (LRM 13.1.12); a dist is still refused.
            if isinstance(s, S.StmtDist):
                refuse_soft_dist(s, fn)
            out.extend(stmt_to_constraints(s, resolve, fn, prefix, soft))
    return out


def _live(resolve, root, path, prefix=()):
    """The resolved count of BOUNDED label array *path* (only copies
    k < count exist, replicate P4.2), else None."""
    live = getattr(resolve, "live", None)
    if live is None:
        return None
    return live(root, prefix + path if root == "self" else path)


def _live_guard(count, k):
    """``count > k``: copy k of a BOUNDED label array exists. The
    action tree's existence rule (D3) recognises this guard."""
    return E.ExprBin(lhs=count, op=E.BinOp.Gt, rhs=E.ExprConstant(value=k))


_FOLD = {
    E.BinOp.Add: lambda a, b: a + b, E.BinOp.Sub: lambda a, b: a - b,
    E.BinOp.Mult: lambda a, b: a * b,
    E.BinOp.Div: lambda a, b: int(a / b) if b else None,
    E.BinOp.Mod: lambda a, b: a % b if b else None,
    E.BinOp.Eq: lambda a, b: int(a == b), E.BinOp.NotEq: lambda a, b: int(a != b),
    E.BinOp.Lt: lambda a, b: int(a < b), E.BinOp.LtE: lambda a, b: int(a <= b),
    E.BinOp.Gt: lambda a, b: int(a > b), E.BinOp.GtE: lambda a, b: int(a >= b),
    E.BinOp.And: lambda a, b: int(bool(a and b)), E.BinOp.Or: lambda a, b: int(bool(a or b)),
}


def const_int(e) -> Optional[int]:
    """*e*'s value if it is built from integer constants alone (an unrolled
    foreach index and arithmetic or comparisons on it), else None."""
    if isinstance(e, E.ExprConstant):
        return e.value if isinstance(e.value, int) and not isinstance(e.value, bool) else None
    if isinstance(e, E.ExprBin) and e.op in _FOLD:
        a, b = const_int(e.lhs), const_int(e.rhs)
        return None if a is None or b is None else _FOLD[e.op](a, b)
    if isinstance(e, E.ExprUnary) and e.op in (E.UnaryOp.USub, E.UnaryOp.Not):
        a = const_int(e.operand)
        return None if a is None else (-a if e.op is E.UnaryOp.USub else int(not a))
    return None


def prune_ifs(stmts) -> list:
    """*stmts* with each ``if`` whose condition is a constant (once a
    foreach index is fixed) replaced by the branch it takes: ``if (i > 0)
    a[i] > a[i-1];`` must not name ``a[-1]`` in the first copy."""
    out = []
    for s in stmts:
        if isinstance(s, S.StmtIf):
            v = const_int(s.test)
            if v is not None:
                out.extend(prune_ifs((s.body if v else s.orelse) or []))
                continue
            s = dc.replace(s, body=prune_ifs(s.body or []), orelse=prune_ifs(s.orelse or []))
        out.append(s)
    return out


def bind_locals(x, binds):
    """*x* (an expression, statement or list of them) with each local
    ``ExprRefLocal`` named in *binds* replaced by its expression."""
    if isinstance(x, E.ExprRefLocal) and x.name in binds:
        return binds[x.name]
    if isinstance(x, list):
        return [bind_locals(y, binds) for y in x]
    if dc.is_dataclass(x) and not isinstance(x, (type, DataTypeClass)):
        repl = {}
        for f in dc.fields(x):
            if not f.init:
                continue
            val = getattr(x, f.name)
            if isinstance(val, (E.Expr, S.Stmt, list)):
                new = bind_locals(val, binds)
                if new is not val:
                    repl[f.name] = new
        x = dc.replace(x, **repl) if repl else x
        if isinstance(x, E.ExprSubscript) and not isinstance(x.slice, E.ExprConstant):
            v = const_int(x.slice)
            if v is not None:
                x = dc.replace(x, slice=E.ExprConstant(value=v))
    return x


def _lift_softs(stmts, resolve, fn, prefix, soft) -> List[C.Constraint]:
    """The constraints of an ``if`` branch *stmts*. With *soft*, a ``soft``
    in it (at any depth of ``if``/unrolled ``foreach``) comes back as a
    ``ConstraintSoft`` for the caller to guard; a ``dist`` is still refused."""
    out: List[C.Constraint] = []
    for s in (stmts or []):
        if isinstance(s, S.StmtDist):
            refuse_soft_dist(s, fn)
        out.extend(stmt_to_constraints(s, resolve, fn, prefix, soft))
    return out


def _guard_soft(cond, c):
    """``soft e`` under *cond* as ``soft (!cond || e)``, keeping its location."""
    g = C.ConstraintSoft(expr=E.ExprBool(op=E.BoolOp.Or, values=[
        E.ExprUnary(op=E.UnaryOp.Not, operand=cond), c.expr]))
    g.loc = getattr(c, "loc", None)
    return g


def refuse_soft_dist(stmt, fn) -> None:
    """Refuse a ``soft`` or ``dist`` statement, by its line."""
    kind = "soft" if isinstance(stmt, S.StmtSoft) else "dist"
    loc = getattr(stmt, "loc", None)
    where = "line %d: " % loc.line if loc is not None and loc.line else ""
    raise UnsupportedConstructError(
        "%s'%s' constraint in %r is not supported yet"
        % (where, kind, getattr(fn, "name", "?")),
        loc=loc or getattr(fn, "loc", None))


def expr_to_constraints(e, resolve, prefix=(), soft=False) -> List[C.Constraint]:
    """One boolean constraint expression, resolved. *soft* accepts a
    ``soft e`` (``ExprCall(soft, [e])`` from a ``with`` or an activity
    constraint) as a ``ConstraintSoft`` of rank 0, for the caller to rank,
    and a ``dist`` call as a ``ConstraintDist``; without it both are refused."""
    # `soft e` in a `with` or an activity constraint: ExprCall(soft, [e]).
    if _is_call(e, "soft", 1):
        if not soft:
            loc = getattr(e, "loc", None) or getattr(e.args[0], "loc", None)
            raise UnsupportedConstructError(
                "'soft' constraint here is not supported yet", loc=loc)
        return [C.ConstraintSoft(expr=resolve_refs(
            var_index_expand(e.args[0], resolve, prefix), resolve, prefix))]
    # `dist x in [...]` there: ExprCall(dist, [x, item...]), an item a bare
    # range (weight 1) or ExprCall(':=' / ':/', [range, weight]).
    if (isinstance(e, E.ExprCall) and isinstance(e.func, E.ExprRefUnresolved)
            and e.func.name == "dist" and len(e.args) >= 2):
        if not soft:
            loc = getattr(e, "loc", None) or getattr(e.args[0], "loc", None)
            raise UnsupportedConstructError(
                "'dist' constraint here is not supported yet", loc=loc)
        res = lambda x: resolve_refs(x, resolve, prefix)
        weights = []
        for it in e.args[1:]:
            if _is_call(it, ":=", 2) or _is_call(it, ":/", 2):
                weights.append(C.DistWeight(rng=res(it.args[0]), weight=res(it.args[1]),
                                            per_value=it.func.name == ":/"))
            else:
                weights.append(C.DistWeight(rng=res(it), weight=None, per_value=False))
        return [C.ConstraintDist(target=res(e.args[0]), weights=weights)]
    # `unique {a, b}` there: ExprCall(unique, [a, b]).
    if (isinstance(e, E.ExprCall) and isinstance(e.func, E.ExprRefUnresolved)
            and e.func.name == "unique" and len(e.args) >= 2):
        return [C.ConstraintUnique(
            items=[resolve_refs(x, resolve, prefix) for x in e.args])]
    # `foreach (v : a[i]) { ... }` there: ExprCall(foreach, [a, body...],
    # keywords target / index), unrolled like a type-level one (4d).
    if (isinstance(e, E.ExprCall) and isinstance(e.func, E.ExprRefUnresolved)
            and e.func.name == "foreach" and e.args):
        kw = {k.arg: k.value for k in e.keywords}
        st = S.StmtForeach(target=kw.get("target"), iter=e.args[0],
                           index_var=kw.get("index"),
                           body=[_as_stmt(b) for b in e.args[1:]])
        st.loc = getattr(e, "loc", None)
        return foreach_to_constraints(st, resolve, None, prefix, soft)
    # `a -> b` is carried as ExprCall(implies, [cond, body]) by ast2ir.
    if _is_implies_call(e):
        return [C.ConstraintImplies(
            antecedent=resolve_refs(var_index_expand(e.args[0], resolve, prefix),
                                    resolve, prefix),
            body=[C.ConstraintExpr(expr=resolve_refs(
                var_index_expand(e.args[1], resolve, prefix), resolve, prefix))])]
    return [C.ConstraintExpr(expr=resolve_refs(var_index_expand(e, resolve, prefix),
                                               resolve, prefix))]


#: The most elements a variable index is expanded over (``R[k].p.v``).
VAR_INDEX_MAX = 4096


def _var_index_site(e, resolve, prefix):
    """``(sub, n)``: the first ``x[k]`` in boolean expression *e* with a
    non-constant k, under a member access (``R[k].p.v``), whose reference
    resolves for constant ``k`` in ``0..n-1``; None when there is none."""
    def ref_resolves(top):
        rp = ref_path(top)
        if rp is None:
            return False
        root, path = rp
        if root == "self":
            path = prefix + path
        return (resolve(root, path) is not None
                or (index_path(path) != path
                    and resolve(root, index_path(path)) is not None))

    def chain(top):
        # the nonconstant subscripts along a reference chain below *top*
        v = top
        while isinstance(v, (E.ExprAttribute, E.ExprSubscript)):
            if isinstance(v, E.ExprSubscript) and not isinstance(v.slice, E.ExprConstant) \
                    and v is not top and ref_path(v.value) is not None:
                yield v
            v = v.value

    def walk(x):
        if isinstance(x, E.ExprAttribute):
            for sub in chain(x):
                n = 0
                while n < VAR_INDEX_MAX and ref_resolves(
                        _replace_node(x, sub, dc.replace(sub, slice=E.ExprConstant(value=n)))):
                    n += 1
                if n:
                    return sub, n
        if dc.is_dataclass(x) and not isinstance(x, type):
            for f in dc.fields(x):
                val = getattr(x, f.name)
                for y in (val if isinstance(val, list) else [val]):
                    if isinstance(y, E.Expr):
                        r = walk(y)
                        if r is not None:
                            return r
        return None
    return walk(e)


def _replace_node(x, old, new):
    """*x* with node *old* (by identity) replaced by *new*."""
    if x is old:
        return new
    if not (dc.is_dataclass(x) and not isinstance(x, type)):
        return x
    repl = {}
    for f in dc.fields(x):
        val = getattr(x, f.name)
        if isinstance(val, E.Expr):
            nv = _replace_node(val, old, new)
            if nv is not val:
                repl[f.name] = nv
        elif isinstance(val, list) and any(isinstance(y, E.Expr) for y in val):
            nl = [_replace_node(y, old, new) if isinstance(y, E.Expr) else y for y in val]
            if any(a is not b for a, b in zip(nl, val)):
                repl[f.name] = nl
    return dc.replace(x, **repl) if repl else x


def var_index_expand(e, resolve, prefix=()):
    """Boolean *e* with each element reference by a variable index
    (``R[k].p.v``, a label array's copy or a struct array's element)
    expanded over the elements: ``or_i (k == i && e[R[i]])``. An index past
    the end makes *e* false: the reference implies the element exists
    (replicate design D3)."""
    site = _var_index_site(e, resolve, prefix)
    if site is None:
        return e
    sub, n = site
    rp = ref_path(sub.value)
    live = _live(resolve, rp[0], rp[1], prefix) if rp is not None else None
    alts = []
    for i in range(n):
        ei = _replace_node(e, sub, dc.replace(sub, slice=E.ExprConstant(value=i)))
        # over a BOUNDED label array the index names a live copy (P4.2)
        alts.append(E.ExprBool(op=E.BoolOp.And, values=[
            E.ExprBin(lhs=sub.slice, op=E.BinOp.Eq, rhs=E.ExprConstant(value=i))]
            + ([_live_guard(live, i)] if live is not None else [])
            + [var_index_expand(ei, resolve, prefix)]))
    return alts[0] if len(alts) == 1 else E.ExprBool(op=E.BoolOp.Or, values=alts)


def _as_stmt(e):
    """A ``with`` constraint expression as a statement: ``c -> b`` as an
    ``if``, so an unrolled ``foreach`` drops a copy whose condition folds
    false (``i > 0 -> a[i - 1] < v`` at ``i == 0``)."""
    if _is_implies_call(e):
        st = S.StmtIf(test=e.args[0], body=[_as_stmt(e.args[1])])
    elif _is_call(e, "soft", 1):
        st = S.StmtSoft(expr=e.args[0])
    else:
        st = S.StmtExpr(expr=e)
    st.loc = getattr(e, "loc", None)
    return st


def _is_implies_call(e) -> bool:
    return _is_call(e, "implies", 2)


def _is_call(e, name, nargs) -> bool:
    return (isinstance(e, E.ExprCall)
            and isinstance(e.func, E.ExprRefUnresolved)
            and e.func.name == name
            and len(e.args) == nargs)


# --------------------------------------------------------------------------- #
# Field-reference resolution: name-based ref -> ExprRefField(index=slot)
# --------------------------------------------------------------------------- #

def reads_handle(c, handles) -> bool:
    """Does constraint *c* read through one of the action handles *handles*
    (``self.b1.x``, ``self.bs[1].x``)?"""
    found = []

    def walk(x):
        if found:
            return
        rp = ref_path(x) if isinstance(x, (E.ExprAttribute, E.ExprSubscript)) else None
        if rp is not None and rp[0] == "self" and rp[1][0].partition("[")[0] in handles:
            found.append(x)
            return
        if dc.is_dataclass(x) and not isinstance(x, type):
            for f in dc.fields(x):
                v = getattr(x, f.name)
                for y in (v if isinstance(v, list) else [v]):
                    walk(y)
    walk(c)
    return bool(found)


def reads_comp(c) -> bool:
    """Does constraint *c* read a component attribute (``comp.f``)?"""
    found = []

    def walk(x):
        if found:
            return
        rp = ref_path(x) if isinstance(x, (E.ExprAttribute, E.ExprSubscript)) else None
        if rp is not None and len(rp[1]) > 1 and rp[1][0] == "comp":
            found.append(x)
            return
        if dc.is_dataclass(x) and not isinstance(x, type):
            for f in dc.fields(x):
                v = getattr(x, f.name)
                for y in (v if isinstance(v, list) else [v]):
                    walk(y)
    walk(c)
    return bool(found)


def ref_path(e):
    """``(root, path)`` of a reference, else None.

    *root* is ``"self"`` (``TypeExprRefSelf``) or ``"traversed"``
    (``TypeExprRefTraversed``: the action a ``with`` block or an initializer
    applies to). An element of an array with constant indices is one path
    element, ``"arr[1]"`` (``"m[1][2]"``); any other index makes it not a
    path. A data array's leaves are named by index instead (``("arr", "1")``):
    :func:`index_path` gives that form.
    """
    path = []
    while True:
        if isinstance(e, E.ExprAttribute):
            path.append(e.attr)
            e = e.value
            continue
        idx = []
        v = e
        while (isinstance(v, E.ExprSubscript) and isinstance(v.slice, E.ExprConstant)
                and isinstance(v.slice.value, int)):
            idx.insert(0, v.slice.value)
            v = v.value
        if not idx or not isinstance(v, E.ExprAttribute):
            break
        path.append(v.attr + "".join("[%d]" % i for i in idx))
        e = v.value
    if not path:
        return None
    if isinstance(e, E.TypeExprRefSelf):
        return "self", tuple(reversed(path))
    if isinstance(e, E.TypeExprRefTraversed):
        return "traversed", tuple(reversed(path))
    return None


_INDEXED = re.compile(r"^([^\[]+)((?:\[\d+\])+)$")


def index_path(path):
    """*path* with each ``"a[1][2]"`` element split into ``"a", "1", "2"``:
    the path of a data array's leaf (F6.1a; ``layout.value_leaves``)."""
    out = []
    for p in path:
        m = _INDEXED.match(p)
        if m is None:
            out.append(p)
        else:
            out.append(m.group(1))
            out.extend(re.findall(r"\d+", m.group(2)))
    return tuple(out)


def _aggregate_compare(e, resolve, prefix):
    """``a == b`` (``a != b``) on two struct attributes: each scalar of
    ``a`` equal to the same scalar of ``b`` (any one of them differing), or
    None if *e* is not such a comparison. *resolve* lays out aggregates
    through its ``leaves(root, path)``: ``[(name under path, slot)]``."""
    if not (isinstance(e, E.ExprBin) and e.op in (E.BinOp.Eq, E.BinOp.NotEq)):
        return None
    leaves = getattr(resolve, "leaves", None)
    lit = _literal_compare(e, resolve, prefix)
    if lit is not None:
        return lit
    lp, rp = ref_path(e.lhs), ref_path(e.rhs)
    if leaves is None or lp is None or rp is None:
        return None
    sides = []
    for root, path in (lp, rp):
        if root == "self":
            path = prefix + path
        if resolve(root, path) is not None:
            return None                          # a scalar
        got = leaves(root, path)
        if not got and index_path(path) != path:
            # 4k3: an element of a flow-object array (`a.x[1]`)
            got = leaves(root, index_path(path))
        sides.append(got or [])
    if not sides[0] or not sides[1]:
        return None
    lhs, rhs = dict(sides[0]), dict(sides[1])
    if sorted(lhs) != sorted(rhs):
        raise UnsupportedConstructError(
            "'%s' compares two aggregates of different types (%s vs %s)"
            % ("==" if e.op is E.BinOp.Eq else "!=", ".".join(lp[1]), ".".join(rp[1])),
            loc=getattr(e, "loc", None))

    tie = getattr(resolve, "tie", None)
    if tie is not None and e.op is E.BinOp.Eq:
        tie([lhs[n] for n in sorted(lhs)], [rhs[n] for n in sorted(lhs)])

    def ref(slot):
        return E.ExprRefField(base=E.TypeExprRefSelf(), index=slot)
    terms = [E.ExprBin(lhs=ref(lhs[n]), op=e.op, rhs=ref(rhs[n])) for n in sorted(lhs)]
    if len(terms) == 1:
        return terms[0]
    return E.ExprBool(op=E.BoolOp.And if e.op is E.BinOp.Eq else E.BoolOp.Or,
                      values=terms)


def _literal_leaves(lit, out, base=""):
    """``{leaf name: value expr}`` of a struct literal, nested literals
    flattened to dotted names (the form ``leaves`` gives)."""
    for f in lit.fields:
        name = base + f.name
        if isinstance(f.value, E.ExprStructLiteral):
            _literal_leaves(f.value, out, name + ".")
        else:
            out[name] = f.value
    return out


def _literal_compare(e, resolve, prefix):
    """``s == {.a = 2}`` (``!=``; either side): the literal is typed by the
    struct attribute on the other side (8.4.3), and compared leaf by leaf.
    A leaf the literal does not name is not constrained, unless it gives a
    ``default``. None if *e* is not such a comparison."""
    if isinstance(e.rhs, E.ExprStructLiteral):
        ref, lit = e.lhs, e.rhs
    elif isinstance(e.lhs, E.ExprStructLiteral):
        ref, lit = e.rhs, e.lhs
    else:
        return None
    loc = getattr(e, "loc", None)
    leaves = getattr(resolve, "leaves", None)
    rp = ref_path(ref)
    lv = None
    if leaves is not None and rp is not None:
        root, path = rp
        if root == "self":
            path = prefix + path
        if resolve(root, path) is None:
            lv = dict(leaves(root, path) or [])
    if rp is None or (lv is None and leaves is not None
                      and resolve(rp[0], path) is not None):
        raise UnsupportedConstructError(
            "a struct literal is compared with something that is not a "
            "struct attribute", loc=loc)
    if not lv:
        # A path this resolver does not lay out (``c.s`` through a
        # sub-action handle, in the action's own problem): left for the
        # action tree's cone, which does.
        return None
    vals = _literal_leaves(lit, {})
    for n in vals:
        if n not in lv:
            raise UnsupportedConstructError(
                "struct literal names %r, which is not a scalar field of %s"
                % (n, ".".join(rp[1])), loc=loc)
    if lit.default is not None:
        for n in lv:
            if n not in vals and not any(n.startswith(v + ".") for v in vals):
                vals[n] = lit.default
    if not vals:
        return E.ExprConstant(value=1 if e.op is E.BinOp.Eq else 0)

    def ref_(slot):
        return E.ExprRefField(base=E.TypeExprRefSelf(), index=slot)
    terms = [E.ExprBin(lhs=ref_(lv[n]), op=e.op,
                       rhs=resolve_refs(vals[n], resolve, prefix))
             for n in sorted(vals)]
    if len(terms) == 1:
        return terms[0]
    return E.ExprBool(op=E.BoolOp.And if e.op is E.BinOp.Eq else E.BoolOp.Or,
                      values=terms)


def _select(e, resolve, prefix):
    """``arr[i]`` of a fixed-size array of scalars by a non-constant index
    (a loop index a ``with`` reads, F8.4a): a choice among the elements'
    slots, ``i == 0 ? arr[0] : i == 1 ? arr[1] : ... arr[n-1]``. None when
    the base is not such an array (a list resolves to one slot instead).
    An index past the end reads the last element."""
    rp = ref_path(e.value)
    if rp is None:
        return None
    root, path = rp
    if root == "self":
        path = prefix + path
    if resolve(root, path) is not None:
        return None
    elems = []
    while True:
        p = path[:-1] + ("%s[%d]" % (path[-1], len(elems)),)
        slot = resolve(root, p)
        if slot is None and index_path(p) != p:
            slot = resolve(root, index_path(p))
        if slot is None:
            break
        elems.append(slot)
    if not elems:
        return None
    idx = resolve_refs(e.slice, resolve, prefix)

    def ref(slot):
        return E.ExprRefField(base=E.TypeExprRefSelf(), index=slot)
    out = ref(elems[-1])
    for k in reversed(range(len(elems) - 1)):
        out = E.ExprIfExp(test=E.ExprBin(lhs=idx, op=E.BinOp.Eq,
                                         rhs=E.ExprConstant(value=k)),
                          body=ref(elems[k]), orelse=out)
    return out


def resolve_refs(e, resolve, prefix=()):
    """Rewrite ``e``, replacing each resolvable reference with an ``ExprRefField``.

    The frontend renders a field ``x`` as ``ExprAttribute(TypeExprRefSelf(), 'x')``
    and a field of a struct attribute as ``self.s.f`` (or, for ``unique``
    members, ``ExprRefUnresolved('x')``); the solver lowering addresses
    variables by their object slot via ``ExprRefField(index=slot)``.
    ``resolve(root, path)`` gives the slot (see :func:`ref_path`), or None.
    *prefix* is prepended to every ``self`` path (a struct type's constraint,
    applied to one attribute). A reference that does not resolve is left in
    place, for the backend to report. This walks the expression tree
    structurally (over dataclass fields), so it reaches every nested reference.
    """
    agg = _aggregate_compare(e, resolve, prefix)
    if agg is not None:
        return agg
    if isinstance(e, E.ExprIn) and isinstance(e.container, E.ExprSubscript) \
            and isinstance(e.container.slice, E.ExprSlice) \
            and not e.container.slice.is_bit_slice:
        # `v in arr[lo..hi]` (3.1, 8.5.9): with constant bounds, membership in
        # the slice's elements, one value each; with a random bound, one of
        # the elements whose index is in the slice equals v (EX-CON.7)
        g = _slice_guarded(e.container, resolve, prefix, getattr(e, "loc", None),
                           what="membership")
        if g is not None:
            v = resolve_refs(e.value, resolve, prefix)
            alts = [E.ExprBool(op=E.BoolOp.And, values=[
                        c, E.ExprBin(lhs=v, op=E.BinOp.Eq, rhs=y)]) for c, y in g]
            if not alts:
                return E.ExprConstant(value=0)
            return alts[0] if len(alts) == 1 else E.ExprBool(op=E.BoolOp.Or, values=alts)
        elems = _unique_elements(e.container, resolve, prefix,
                                 getattr(e, "loc", None), what="membership")
        if elems is None:
            raise UnsupportedConstructError(
                "membership in a slice of something other than a fixed-size "
                "array of scalars is not supported", loc=getattr(e, "loc", None))
        if not elems:
            return E.ExprConstant(value=0)       # an empty slice holds no value
        return dc.replace(e, value=resolve_refs(e.value, resolve, prefix),
                          container=ExprList(elts=elems))
    if (isinstance(e, E.ExprCall) and not e.args and isinstance(e.func, E.ExprAttribute)
            and e.func.attr == "size"):
        # `l.size()`: the list resolves to its slot, read as an input array.
        base = resolve_refs(e.func.value, resolve, prefix)
        if isinstance(base, E.ExprRefField):
            return dc.replace(e, func=E.ExprAttribute(value=base, attr="size"))
        # `R.size()` of a replicate label array: its number of copies
        rp = ref_path(e.func.value)
        copies = getattr(resolve, "copies", None)
        live = _live(resolve, rp[0], rp[1], prefix) if rp is not None else None
        if live is not None:
            return live                         # BOUNDED: the count (P4.2)
        if rp is not None and copies is not None:
            root, path = rp
            n = copies(root, prefix + path if root == "self" else path)
            if n:
                return E.ExprConstant(value=n)
        return e
    if isinstance(e, E.ExprSubscript) and not isinstance(e.slice, E.ExprConstant):
        sel = _select(e, resolve, prefix)
        if sel is not None:
            return sel
    rp = ref_path(e)
    if rp is not None:
        root, path = rp
        if root == "self":
            path = prefix + path
        slot = resolve(root, path)
        if slot is None and index_path(path) != path:
            slot = resolve(root, index_path(path))
        if slot is not None:
            return E.ExprRefField(base=E.TypeExprRefSelf(), index=slot)
        if isinstance(e, E.ExprSubscript):
            # `l[1]` of a list, one slot: an element the solver reads.
            base = resolve_refs(e.value, resolve, prefix)
            if isinstance(base, E.ExprRefField):
                return dc.replace(e, value=base)
        if prefix and root == "self":
            # Not a scalar (a struct-valued path, or a name the layout does
            # not hold): keep it, rooted at the attribute, for the backend to
            # report. Left as `self.x` it would name the action's own `x`.
            out = E.TypeExprRefSelf()
            for p in path:
                out = E.ExprAttribute(value=out, attr=p)
            return out
        return e
    if isinstance(e, E.ExprRefUnresolved):
        slot = resolve("self", prefix + (e.name,))
        if slot is not None:
            return E.ExprRefField(base=E.TypeExprRefSelf(), index=slot)

    if dc.is_dataclass(e) and not isinstance(e, type):
        repl = {}
        for f in dc.fields(e):
            val = getattr(e, f.name)
            if isinstance(val, E.Expr):
                repl[f.name] = resolve_refs(val, resolve, prefix)
            elif isinstance(val, list) and any(isinstance(x, E.Expr) for x in val):
                repl[f.name] = [resolve_refs(x, resolve, prefix) if isinstance(x, E.Expr)
                                else x for x in val]
        return dc.replace(e, **repl) if repl else e
    return e
