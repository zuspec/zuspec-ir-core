"""The replicate site record (replicate design §3.2): count kind and
realization, read by the action-tree walker and the lowering."""
import pytest

from zuspec.ir.core import expr as E
from zuspec.ir.core.activity import ActivityReplicate
from zuspec.ir.core.xf.validate import UnsupportedConstructError
from zuspec.ir.core.xf.pss_lower.action_tree import (
    CONST, LOOP, UNBOUNDED, UNROLL, TypeLayout, node_array)


def test_unlabeled_constant_is_loop():
    r = node_array(ActivityReplicate(count=E.ExprConstant(value=3)))
    assert (r.count_kind, r.capacity, r.const, r.realization) == (CONST, 3, 3, LOOP)


def test_labeled_constant_is_unroll():
    r = node_array(ActivityReplicate(count=E.ExprConstant(value=2), label="R"))
    assert (r.count_kind, r.const, r.realization) == (CONST, 2, UNROLL)


def test_nonconstant_count():
    r = node_array(ActivityReplicate(count=E.ExprRefLocal(name="n")))
    assert (r.count_kind, r.capacity, r.const, r.realization) == (UNBOUNDED, None, None, LOOP)


def test_labeled_nonconstant_refused():
    with pytest.raises(UnsupportedConstructError, match=r"needs a bounded count.*'n' has no upper bound"):
        node_array(ActivityReplicate(count=E.ExprRefLocal(name="n"), label="R"))


def test_layout_keeps_one_record_per_site():
    lay = TypeLayout(qname="A", dt=None, own=[])
    s = ActivityReplicate(count=E.ExprConstant(value=2), label="R")
    assert lay.node_array(s) is lay.node_array(s)
    assert list(lay.node_arrays) == [id(s)]


def test_branches_of_select_is_unroll_and_coupled():
    r = node_array(ActivityReplicate(count=E.ExprConstant(value=2)), branches_of="select")
    assert (r.count_kind, r.const, r.realization, r.coupling) == (CONST, 2, UNROLL, ("select",))


def test_branches_of_nonconstant_refused():
    with pytest.raises(UnsupportedConstructError, match="inside parallel .* count must be a constant"):
        node_array(ActivityReplicate(count=E.ExprRefLocal(name="n"), label="R"),
                   branches_of="parallel")


# P2.3: a capacity for a non-constant count (design §3.2 "Capacity")

from types import SimpleNamespace as _NS

from zuspec.ir.core.data_type import DataTypeInt
from zuspec.ir.core.xf.pss_lower.action_tree import KNOWN, SOLVED, count_capacity
from zuspec.ir.core.xf.pss_lower.layout import Leaf


def _self(*path):
    e = E.TypeExprRefSelf()
    for p in path:
        e = E.ExprAttribute(value=e, attr=p)
    return e


def _leaf(name, bits=3, signed=False, rand=True):
    return Leaf((name,), DataTypeInt(bits=bits, signed=signed), None, rand)


def _c(*exprs):
    return [_NS(body=[_NS(expr=e) for e in exprs])]


def _k(v):
    return E.ExprConstant(value=v)


def test_capacity_from_width():
    assert count_capacity(_self("n"), [_leaf("n")]) == (7, True)


def test_capacity_through_add():
    n1 = E.ExprBin(lhs=_self("n"), op=E.BinOp.Add, rhs=_k(1))
    assert count_capacity(n1, [_leaf("n")]) == (8, True)


def test_capacity_from_in_range():
    rng = E.ExprIn(value=_self("n"), container=E.ExprRangeList(
        ranges=[E.ExprRange(lower=_k(2), upper=_k(4))]))
    assert count_capacity(_self("n"), [_leaf("n", 32, True)], _c(rng)) == (4, True)


def test_capacity_from_less_than():
    lt = E.ExprBin(lhs=_self("n"), op=E.BinOp.Lt, rhs=_k(4))
    assert count_capacity(_self("n"), [_leaf("n", 32, True)], _c(lt)) == (3, True)


def test_capacity_too_wide_is_none():
    assert count_capacity(_self("n"), [_leaf("n", 32, True)]) == (None, True)


def test_capacity_unknown_leaf_is_none():
    assert count_capacity(_self("p", "v"), [_leaf("n")])[0] is None


def test_node_array_kinds_with_capacity():
    s = ActivityReplicate(count=_self("n"))
    r = node_array(s, leaves=[_leaf("n")])
    assert (r.count_kind, r.capacity, r.const, r.realization) == (SOLVED, 7, None, LOOP)
    r = node_array(s, leaves=[_leaf("n", rand=False)])
    assert (r.count_kind, r.capacity) == (KNOWN, 7)
    r = node_array(s, leaves=[_leaf("n", 32)])
    assert (r.count_kind, r.capacity) == (UNBOUNDED, None)
