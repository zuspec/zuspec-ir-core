"""The flattened storage layout of an action object (P1-D1).

An action object is a flat list of scalar slots. A plain-data ``struct``
attribute takes one slot per scalar it holds, recursively, base struct's
fields first (LRM 8.3, 8.5.3: a struct is a value; assignment copies it). Every
consumer that addresses a slot -- the scenario pass (``ScField``), the solve
problem (``ScSolveVar.slot``), bc's procedural lowering and its locals -- takes
the layout from here, so a slot means the same thing to all of them.

A flow-object reference or a resource claim is laid out the same way: one slot
per scalar of the object it references (``inp.tag``, ``chan.instance_id``),
in the action that declares it (``ref_leaves``).

A fixed-size array of plain data (scalars or plain-data structs, LRM 7.9.2) is
laid out like a struct whose fields are its indices: ``a[2]`` is the leaf with
path ``("a", "2")``, ``ss[1].f`` the leaf ``("ss", "1", "f")``. One larger than
:data:`MAX_ARRAY_LEAVES` slots stays one opaque slot.

A leaf is named by its dotted path from the object (``s.csr.eol``). Anything
else that is not a plain-data struct or array -- a scalar, an action handle,
an array too large to flatten -- is one opaque slot, exactly as before; what an
opaque slot may be used for is each consumer's business.
"""
from __future__ import annotations

import dataclasses as dc
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

from ... import expr as E
from ...data_type import (DataType, DataTypeArray, DataTypeClass, DataTypeEnum,
                          DataTypeRef, DataTypeStruct)
from ..validate import UnsupportedConstructError


class Leaf(NamedTuple):
    """One scalar slot of a flattened value."""
    #: path from the value's root: ``("csr", "eol")``
    path: Tuple[str, ...]
    #: the leaf's Layer-0 type (scalar, or opaque)
    datatype: Any
    #: the ``Field`` declaring it
    field: Any
    #: randomized when its object is solved: it is ``rand`` and so is every
    #: struct attribute on its path (LRM 8.3.2)
    rand: bool

    @property
    def name(self) -> str:
        return ".".join(self.path)


Types = Optional[Dict[str, Any]]


def resolve(dt: Any, types: Types) -> Any:
    """*dt* with a by-name reference replaced by the type it names."""
    seen = 0
    while isinstance(dt, DataTypeRef):
        target = (types or {}).get(dt.ref_name)
        if target is None:
            raise UnsupportedConstructError(
                "type %r is not known to the layout" % dt.ref_name,
                loc=getattr(dt, "loc", None))
        dt = target
        seen += 1
        if seen > 64:
            raise UnsupportedConstructError(
                "type reference %r does not resolve" % dt.ref_name)
    return dt


def is_struct(dt: Any, types: Types = None) -> bool:
    """Is *dt* a plain-data struct, the one kind of type that is flattened?

    Actions and components are classes; a flow object or resource is a struct
    with a ``flow_kind`` and is reached through a reference, so it is not.
    """
    if isinstance(dt, DataTypeRef):
        try:
            dt = resolve(dt, types)
        except UnsupportedConstructError:
            return False
    return (isinstance(dt, DataTypeStruct) and not isinstance(dt, DataTypeClass)
            and getattr(dt, "flow_kind", None) is None)


#: The most slots a flattened data array may take (F6.1a).
MAX_ARRAY_LEAVES = 1024


def is_array(dt: Any, types: Types = None) -> bool:
    """Is *dt* a fixed-size array of plain data, flattened one slot per
    element leaf? An array of action handles, flow objects or components
    is not (those are laid out by their own passes), nor one of unknown size."""
    if isinstance(dt, DataTypeRef):
        try:
            dt = resolve(dt, types)
        except UnsupportedConstructError:
            return False
    if not isinstance(dt, DataTypeArray) or dt.size is None or dt.size <= 0:
        return False
    elem = dt.element_type
    if isinstance(elem, DataTypeRef):
        try:
            elem = resolve(elem, types)
        except UnsupportedConstructError:
            return False
    if not (is_array(elem, types) or is_struct(elem, types)
            or not isinstance(elem, (DataTypeStruct, DataTypeArray))):
        return False
    try:
        return dt.size * slot_count(elem, types) <= MAX_ARRAY_LEAVES
    except UnsupportedConstructError:
        return False


def struct_chain(dt: Any, types: Types) -> List[Any]:
    """*dt* and its bases, base first."""
    chain = []
    dt = resolve(dt, types)
    while dt is not None:
        if any(c is dt for c in chain):
            raise UnsupportedConstructError(
                "struct %r inherits from itself" % getattr(dt, "name", "?"),
                loc=getattr(dt, "loc", None))
        chain.append(dt)
        sup = getattr(dt, "super", None)
        dt = resolve(sup, types) if sup is not None else None
    return list(reversed(chain))


def struct_fields(dt: Any, types: Types) -> List[Any]:
    """The fields of struct *dt*, its bases' first (LRM 8.3)."""
    out = []
    for t in struct_chain(dt, types):
        out.extend(getattr(t, "fields", []) or [])
    return out


def action_fields(dt: Any, types: Types) -> List[Any]:
    """The fields of action (or other class) *dt*, its bases' first: an
    attribute is inherited (LRM 10.2). A base the layout does not know
    (``types`` incomplete) ends the chain. A base attribute a derived type
    re-declares keeps its own slot, under its hidden name (``shadowed``)."""
    out: List[Any] = []
    try:
        chain = struct_chain(dt, types)
    except UnsupportedConstructError:
        chain = [dt]
    for t, hidden in zip(chain, shadowed(chain)):
        out.extend(dc.replace(f, name=hidden[f.name]) if f.name in hidden else f
                   for f in getattr(t, "fields", []) or [])
    return out


#: A base attribute shadowed by a derived type's attribute of the same name
#: is ``<SUPER_PREFIX><base>_<name>`` in the derived object (as pssc names a
#: component's hidden base members).
SUPER_PREFIX = "_pss_super_"


def shadowed(chain: List[Any]) -> List[Dict[str, str]]:
    """For each type of *chain* (base first): its attributes a later type
    re-declares, each mapped to its hidden name."""
    out = []
    for i, t in enumerate(chain):
        later = {f.name for u in chain[i + 1:]
                 for f in getattr(u, "fields", []) or []}
        base = (getattr(t, "name", "") or "").rpartition("::")[2]
        out.append({f.name: "%s%s_%s" % (SUPER_PREFIX, base, f.name)
                    for f in getattr(t, "fields", []) or [] if f.name in later})
    return out


def chain_renames(chain: List[Any]) -> List[Tuple[Dict[str, str], Dict[str, str]]]:
    """For each type of *chain*: ``(self, super)`` attribute renames for code
    it declares, run on an object of the chain's last type. ``self.v`` in a
    base whose ``v`` is shadowed is the hidden slot; ``super.v`` is the
    nearest base's ``v``, under whatever name it has in the object."""
    hidden = shadowed(chain)
    out = []
    sup: Dict[str, str] = {}
    for i, t in enumerate(chain):
        out.append((hidden[i], dict(sup)))
        for f in getattr(t, "fields", []) or []:
            sup[f.name] = hidden[i].get(f.name, f.name)
    return out


def rename_members(x: Any, self_names: Dict[str, str],
                   super_names: Dict[str, str]) -> Any:
    """*x* (an expression, statement, function, or list of them) with
    ``self.<n>`` for each *self_names* key, and ``super.<n>`` for each
    *super_names* key, both made ``self.<new name>``."""
    if not self_names and not super_names:
        return x
    if isinstance(x, E.ExprAttribute):
        if isinstance(x.value, E.TypeExprRefSelf) and x.attr in self_names:
            return dc.replace(x, attr=self_names[x.attr])
        if isinstance(x.value, E.TypeExprRefSuper) and x.attr in super_names:
            return dc.replace(x, value=E.TypeExprRefSelf(loc=x.value.loc),
                              attr=super_names[x.attr])
    if isinstance(x, (list, tuple)):
        new = [rename_members(y, self_names, super_names) for y in x]
        if all(a is b for a, b in zip(new, x)):
            return x
        return type(x)(new) if isinstance(x, tuple) else new
    if dc.is_dataclass(x) and not isinstance(x, (type, DataType)):
        repl = {}
        for f in dc.fields(x):
            if not f.init:
                continue
            val = getattr(x, f.name)
            new = rename_members(val, self_names, super_names)
            if new is not val:
                repl[f.name] = new
        return dc.replace(x, **repl) if repl else x
    return x


def struct_functions(dt: Any, types: Types) -> List[Any]:
    """The functions (constraint and exec blocks) of struct *dt*, bases' first.

    A named constraint block replaces a base's of the same name (13.1.3), as
    ``constraints.type_constraints`` does for actions; exec blocks and
    unnamed constraints add up."""
    from .constraints import is_pending_constraint
    out = []
    for t in struct_chain(dt, types):
        for f in getattr(t, "functions", []) or []:
            name = getattr(f, "name", None)
            if name and is_pending_constraint(f):
                out[:] = [g for g in out if getattr(g, "name", None) != name]
            out.append(f)
    return out


def value_leaves(dt: Any, types: Types, path: Tuple[str, ...] = (),
                 field: Any = None, rand: bool = False,
                 _open: Tuple[int, ...] = ()) -> List[Leaf]:
    """The leaves of a value of type *dt* rooted at *path*."""
    if is_array(dt, types):
        dt = resolve(dt, types)
        elems: List[Leaf] = []
        for i in range(dt.size):
            elems.extend(value_leaves(dt.element_type, types, path + (str(i),),
                                      field, rand, _open))
        return elems
    if not is_struct(dt, types):
        return [Leaf(path, dt, field, rand)]
    dt = resolve(dt, types)
    if id(dt) in _open:
        raise UnsupportedConstructError(
            "struct %r contains itself" % getattr(dt, "name", "?"),
            loc=getattr(dt, "loc", None))
    out: List[Leaf] = []
    for f in struct_fields(dt, types):
        out.extend(value_leaves(
            f.datatype, types, path + (f.name,), f,
            rand and getattr(f, "rand_kind", None) is not None,
            _open + (id(dt),)))
    return out


def is_ref(f: Any) -> bool:
    """Is *f* a flow-object reference (``input``/``output``) or a resource
    claim (``lock``/``share``)?"""
    from ...fields import FieldKind
    return getattr(f, "kind", None) in (FieldKind.Input, FieldKind.Output,
                                        FieldKind.Lock, FieldKind.Share)


def ref_leaves(f: Any, types: Types) -> List[Leaf]:
    """The leaves of reference *f*: the object it references, laid out in its
    action like a struct attribute (``inp.tag``). Its ``rand`` attributes are
    randomized with the action (LRM 9.3, 9.4); a claim's ``instance_id`` is
    chosen with it (12.4), and so is a state's ``initial`` (12.5): pinned to
    the pool's current object for an input, false for an output."""
    return object_leaves(f.datatype, types, (f.name,))


def object_leaves(dt: Any, types: Types, path: Tuple[str, ...] = ()) -> List[Leaf]:
    """The leaves of a flow object or resource of type *dt*, rooted at
    *path* (see :func:`ref_leaves`); an array of them (``lock R r[2]``,
    15.2) has each element's leaves under its index (``r.0.instance_id``)."""
    dt = resolve(dt, types)
    out: List[Leaf] = []
    if isinstance(dt, DataTypeArray):
        if not dt.size or dt.size <= 0:
            raise UnsupportedConstructError(
                "a flow-object or resource array needs a fixed size",
                loc=getattr(dt, "loc", None))
        for i in range(dt.size):
            out.extend(object_leaves(dt.element_type, types, path + (str(i),)))
        return out
    for sub in struct_fields(dt, types):
        kind = getattr(getattr(dt, "flow_kind", None), "name", None)
        rand = (getattr(sub, "rand_kind", None) is not None
                or (sub.name == "instance_id" and kind == "RESOURCE")
                or (sub.name == "initial" and kind == "STATE"))
        out.extend(value_leaves(sub.datatype, types, path + (sub.name,), sub, rand,
                                (id(dt),)))
    return out


def field_leaves(f: Any, types: Types) -> List[Leaf]:
    """The leaves of attribute *f*, rooted at its name."""
    if is_ref(f):
        return ref_leaves(f, types)
    return value_leaves(f.datatype, types, (f.name,), f,
                        getattr(f, "rand_kind", None) is not None)


def object_layout(fields: List[Any], types: Types) -> List[Leaf]:
    """The slots of an object with *fields*, in slot order."""
    out: List[Leaf] = []
    for f in fields or []:
        out.extend(field_leaves(f, types))
    return out


def slot_count(dt: Any, types: Types) -> int:
    """How many slots a value of type *dt* takes."""
    return len(value_leaves(dt, types))


class Domain(NamedTuple):
    """What a scalar leaf may hold, as the solver sees it."""
    width: int
    signed: bool
    #: the legal values, as ``(lo, hi)`` runs, or None for every value of
    #: *width* bits
    runs: Optional[Tuple[Tuple[int, int], ...]]


def leaf_domain(leaf: Leaf, types: Types) -> Domain:
    """The solver domain of scalar *leaf*.

    The one place a solver variable's width and legal values come from: the
    per-type problem (``constraints.collect_solve_problem``) and the action
    tree's cones (``action_tree``) both ask here. An enum is limited to its
    members (LRM 7.5) and is as wide as its widest member needs; anything
    else is its declared width (32 when it has none) with every value legal.
    """
    dt = leaf.datatype
    if isinstance(dt, DataTypeRef):
        try:
            dt = resolve(dt, types)
        except UnsupportedConstructError:
            pass
    if isinstance(dt, DataTypeEnum):
        vals = sorted({int(v) for v in (dt.items or {}).values()})
        if not vals:
            raise UnsupportedConstructError(
                "enum %r has no members, so a rand %r has no legal value"
                % (getattr(dt, "name", "?"), leaf.name),
                loc=getattr(leaf.field, "loc", None))
        signed = vals[0] < 0
        width = dt.width or max(_bits(v, signed) for v in vals)
        runs: List[Tuple[int, int]] = []
        for v in vals:
            if runs and runs[-1][1] + 1 == v:
                runs[-1] = (runs[-1][0], v)
            else:
                runs.append((v, v))
        full = (-(1 << (width - 1)), (1 << (width - 1)) - 1) if signed \
            else (0, (1 << width) - 1)
        return Domain(width, signed, None if runs == [full] else tuple(runs))
    width = getattr(dt, "bits", 32)
    if width is None or width <= 0:
        width = 32
    return Domain(width, bool(getattr(dt, "signed", False)), None)


def _bits(v: int, signed: bool) -> int:
    """Bits that hold *v*: one more than its magnitude needs when signed."""
    if signed:
        return (v if v >= 0 else ~v).bit_length() + 1
    return max(1, v.bit_length())


def domain_expr(slot: int, dom: Domain) -> Optional[Any]:
    """``slot in [runs]``, the constraint that holds slot *slot* to *dom*, or
    None when every value of its width is legal."""
    if dom.runs is None:
        return None
    return E.ExprIn(
        value=E.ExprRefField(base=E.TypeExprRefSelf(), index=slot),
        container=E.ExprRangeList(ranges=[
            E.ExprRange(lower=E.ExprConstant(value=lo),
                        upper=None if lo == hi else E.ExprConstant(value=hi))
            for lo, hi in dom.runs]))


def prefix_self(e: Any, prefix: Tuple[str, ...]) -> Any:
    """*e* with ``self`` meaning the struct attribute at *prefix*.

    A struct type's constraints and field initializers are written against
    the struct (``self.f``); applied to the attribute ``s`` of an action they
    mean ``self.s.f``.
    """
    if not prefix:
        return e
    if isinstance(e, E.TypeExprRefSelf):
        out: Any = E.TypeExprRefSelf()
        for p in prefix:
            out = E.ExprAttribute(value=out, attr=p)
        return out
    if dc.is_dataclass(e) and not isinstance(e, type):
        repl = {}
        for f in dc.fields(e):
            val = getattr(e, f.name)
            if isinstance(val, E.Expr):
                repl[f.name] = prefix_self(val, prefix)
            elif isinstance(val, list) and any(isinstance(x, E.Expr) for x in val):
                repl[f.name] = [prefix_self(x, prefix) if isinstance(x, E.Expr)
                                else x for x in val]
        return dc.replace(e, **repl) if repl else e
    return e


def subst_names(x: Any, consts: Dict[str, int]) -> Any:
    """*x* (an expression, statement, or list of them) with each name in
    *consts* replaced by its value: an iteration of a labeled ``replicate``
    with its index variable (``self.j``, as the front end spells it) fixed."""
    if not consts:
        return x
    name = None
    if isinstance(x, E.ExprAttribute) and isinstance(x.value, E.TypeExprRefSelf):
        name = x.attr
    elif isinstance(x, (E.ExprRefLocal, E.ExprRefUnresolved)):
        name = x.name
    if name is not None and name in consts:
        return E.ExprConstant(value=consts[name])
    if isinstance(x, (list, tuple)):
        new = [subst_names(y, consts) for y in x]
        if all(a is b for a, b in zip(new, x)):
            return x
        return type(x)(new) if isinstance(x, tuple) else new
    if dc.is_dataclass(x) and not isinstance(x, (type, DataType)):
        repl = {}
        for f in dc.fields(x):
            if not f.init:
                continue
            val = getattr(x, f.name)
            new = subst_names(val, consts)
            if new is not val:
                repl[f.name] = new
        return dc.replace(x, **repl) if repl else x
    return x


__all__ = [
    "subst_names",
    "prefix_self",
    "Leaf", "resolve", "is_struct", "struct_chain", "struct_fields",
    "struct_functions", "value_leaves", "field_leaves", "object_layout",
    "is_ref", "ref_leaves", "object_leaves",
    "slot_count", "Domain", "leaf_domain", "domain_expr",
]
