"""The cut report: which pieces an activation is solved in, and why.

A *piece* is what one solve spans (pssc ``docs/design/cut-points.md``):
a cone of the action tree (:class:`ScScopeProblem`), or a node solved alone.
For each cone the report says what merged its nodes, at the constraint's
source location, and how the cone's size scales:

``O(1)``
    The same size whatever the scenario's counts.
``O(count)``
    Two or more instances of one repeated site (``a[0]``, ``a[1]``;
    ``R[0].x``, ``R[1].x``) are tied together, so the cone grows with the
    array size or replicate count (LRM 13.4.9 lookahead forbids cutting it).
``hub``
    Joined through a variable the root owns: a resource attribute (13.4.4),
    a state pool's initial object (12.5) or the root's component choice.
    Every node touching it is in one piece on its first solve.
``model``
    Grown by inference (14.1): bounded by the model's producer types and
    ``infer.MAX_DEPTH``, not by the scenario's length.

It also lists the *inexact* cuts bc takes (cut-points §3, step 5): a state
input or an unbound buffer input reads an object its producer chose
before, without lookahead to the consumer's constraints on it (13.4.9).
Where what was chosen fails them, bc infers a producer if one can be
inferred, else the run fails.

The report reads the tree only. It changes nothing that is solved.
"""
from __future__ import annotations

import dataclasses as dc
import re
from typing import Dict, List, Optional, Tuple

from ... import expr as E
from ...scenario import (ScActionTree, ScScopeConstraint, ScScopeProblem, ScopeConstraintKind,
                         ScopeKind)

#: Causes that join through a variable the root owns (``hub``).
HUB_CAUSES = ("resource-attr", "state-initial", "pool")

#: What each cause is, in the report's words, with the LRM clause that
#: requires the tie.
CAUSE_TEXT = {
    "sub-action": ("a constraint over sub-action fields", "13.4.10"),
    "activity": ("an activity constraint", "13.4.11"),
    "with": ("an inline `with`", "13.4.9"),
    "bind": ("a `bind`", "13.4.3"),
    "stream": ("a stream pairing", "14.4"),
    "inference": ("an inferred producer", "14.1"),
    "comp": ("a component choice", "13.4.5"),
    "comp-choice": ("a component choice", "13.4.5"),
    "comp-with": ("a `with` on `comp`", "13.4.5"),
    "comp-attr": ("a read of a chosen component's attribute", "13.4.5"),
    "executor-claim": ("an executor claim", "24.6"),
    "resource-claim": ("a resource claim", "13.4.4"),
    "resource-attr": ("a resource attribute shared by its claimers", "13.4.4"),
    "pool": ("a state pool", "12.5"),
    "state-initial": ("a state pool's initial object", "12.5"),
    "state-input": ("a state input", "13.3"),
    "buffer-pick": ("a buffer input", "13.4.3"),
    "addr-claim": ("address claims that may overlap", "21.11.6"),
    "addr-claim-permanent": ("a permanent address claim", "21.11.6"),
    "default": ("a `default` set from another action", "13.1.11"),
    "object": ("a constraint of a flow object's type", "13.4.9"),
    "type": ("a constraint of the action's type", "13.4.9"),
    "domain": ("a field's domain", "13.4.9"),
}

_INDEX = re.compile(r"\[\d+\]")


@dc.dataclass
class Merge:
    """Constraints of one cause that tie nodes of a cone together."""
    cause: str
    nodes: List[str]                       # node paths, "" is the root
    locs: List[Tuple[Optional[str], int, int]]  # where written, if known
    count: int


@dc.dataclass
class Piece:
    """One cone: its size, how it scales, and what merged it."""
    cone: int
    nodes: List[str]
    n_vars: int
    n_rand: int
    n_constraints: int
    scaling: str                           # O(1), O(count), hub, model
    repeated: List[str]                    # the repeated sites, for O(count)
    merges: List[Merge]


@dc.dataclass
class Inexact:
    """A flow input whose producers choose its values without lookahead to
    the constraints its consumer puts on it."""
    kind: str                              # "state" or "buffer"
    consumer: str                          # node path
    ref: str                               # its input reference
    pool: str
    producers: List[str]                   # explicit nodes outputting to the pool
    locs: List[Tuple[Optional[str], int, int]]  # the consumer's constraints on it
    count: int                             # how many such constraints
    inferred: bool                         # a producer can be inferred instead


@dc.dataclass
class CutReport:
    """The pieces of one exported action's activation."""
    export: str
    n_nodes: int
    alone: List[str]                       # nodes solved by themselves
    pieces: List[Piece]
    inexact: List[Inexact] = dc.field(default_factory=list)

    def largest(self) -> Optional[Piece]:
        return max(self.pieces, key=lambda p: (len(p.nodes), p.n_vars), default=None)

    def not_o1(self) -> List[Piece]:
        return [p for p in self.pieces if p.scaling != "O(1)"]


def _loc_of(c: ScScopeConstraint) -> Tuple[Optional[str], int, int]:
    for x in (c.constraint, getattr(c.constraint, "expr", None)):
        loc = getattr(x, "loc", None)
        if loc is not None and getattr(loc, "line", 0):
            return (loc.file, loc.line, loc.pos)
    return (None, 0, 0)


def _slots(x, out: List[int]) -> List[int]:
    if isinstance(x, E.ExprRefField):
        out.append(x.index)
    elif dc.is_dataclass(x) and not isinstance(x, type):
        for f in dc.fields(x):
            v = getattr(x, f.name)
            for y in (v if isinstance(v, list) else (v,)):
                if dc.is_dataclass(y) and not isinstance(y, type):
                    _slots(y, out)
    return out


def _cause(c: ScScopeConstraint, attr_slots: set) -> str:
    if attr_slots and attr_slots.intersection(_slots(c.constraint, [])):
        return "resource-attr"
    cause = c.cause or c.kind.value
    if cause == "type" and set(c.nodes) - {c.owner}:
        return "sub-action"
    return cause


def piece_of(tree: ScActionTree, cone: ScScopeProblem) -> Piece:
    path = {n.id: n.path for n in tree.nodes}
    attr_slots = {v.slot for v in cone.vars if v.attr_pool is not None}
    merges: Dict[str, Merge] = {}
    causes = set()
    for c in cone.constraints:
        members = set(c.nodes or [c.owner])
        if len(members) < 2:
            continue
        cause = _cause(c, attr_slots)
        causes.add(cause)
        m = merges.setdefault(cause, Merge(cause=cause, nodes=[], locs=[], count=0))
        m.count += 1
        for nid in sorted(members):
            if path[nid] not in m.nodes:
                m.nodes.append(path[nid])
        loc = _loc_of(c)
        if loc[1] and loc not in m.locs:
            m.locs.append(loc)
    # A repeated site: two nodes whose paths differ only in their indices.
    by_site: Dict[str, set] = {}
    for nid in cone.nodes:
        by_site.setdefault(_INDEX.sub("[*]", path[nid]), set()).add(path[nid])
    repeated = sorted(s for s, ps in by_site.items() if len(ps) > 1 and "[*]" in s)
    if repeated:
        scaling = "O(count)"
    elif causes & set(HUB_CAUSES) or 0 in cone.nodes and causes & {"comp-choice", "comp-attr"}:
        scaling = "hub"
    elif "inference" in causes:
        scaling = "model"
    else:
        scaling = "O(1)"
    return Piece(cone=cone.id, nodes=[path[n] for n in cone.nodes],
                 n_vars=len(cone.vars), n_rand=sum(1 for v in cone.vars if v.rand),
                 n_constraints=len(cone.constraints), scaling=scaling,
                 repeated=repeated, merges=sorted(merges.values(), key=lambda m: -m.count))


#: Constraints on an input that its producer's output holds as well, or
#: that the flow machinery generates: they need no lookahead.
_NOT_LOOKAHEAD = ("object", "domain", "state-input", "state-initial", "buffer-pick",
                  "inference", "pool")


def _hidden(path: str) -> bool:
    return "$infer" in path


_LOOPS = (ScopeKind.LOOP_BODY, ScopeKind.LOOP_BODY_CERTAIN)
_CONCURRENT = (ScopeKind.PARALLEL, ScopeKind.SCHEDULE)


class _Order:
    """Whether one node's traversal may complete before another's starts,
    from the activity's structure alone: a site is numbered in statement
    order among its owner's, a loop repeats what it holds, and a parallel
    or schedule block's branches run in either order."""

    def __init__(self, tree: ScActionTree):
        self.tree = tree
        self.sites: Dict[int, list] = {}
        for st in tree.sites:
            self.sites.setdefault(st.target, []).append(st)

    def _chain(self, st) -> list:
        """*st* and the first site of each node above it, the root's first."""
        out = [st]
        while out[-1].owner in self.sites:
            out.append(self.sites[out[-1].owner][0])
        return out[::-1]

    def _up(self, scope) -> List[int]:
        out = []
        while scope is not None:
            out.append(scope)
            scope = self.tree.scopes[scope].parent
        return out

    def _looped(self, scopes) -> bool:
        return any(self.tree.scopes[x].kind in _LOOPS for x in scopes)

    def may_precede(self, p: int, c: int) -> bool:
        for sp in self.sites.get(p, ()):
            for sc in self.sites.get(c, ()):
                if p == c:
                    if self._looped(self._up(sc.scope)):
                        return True
                    continue
                kp, kc = self._chain(sp), self._chain(sc)
                i = 0
                while i < min(len(kp), len(kc)) and kp[i] is kc[i]:
                    i += 1
                if i == len(kp) or i == len(kc):
                    # one holds the other: the inner runs inside the outer's
                    # traversal, unless a loop repeats the outer
                    if self._looped(self._up((kp if i == len(kp) else kc)[-1].scope)):
                        return True
                    continue
                a, b = kp[i], kc[i]
                ub = set(self._up(b.scope))
                common = next(x for x in self._up(a.scope) if x in ub)
                if (self._looped(self._up(common))
                        or self.tree.scopes[common].kind in _CONCURRENT or a.id < b.id):
                    return True
        return False


def inexact_cuts(tree: ScActionTree) -> List[Inexact]:
    """The flow inputs bc passes between nodes without lookahead (§3): a
    state input reads its pool's current object and an unbound buffer
    input picks a completed one, each pinned when the consumer is solved.
    One is listed when an explicit action outputs to its pool and a
    constraint of the consumer's, other than its object type's, reads it."""
    nodes = tree.nodes
    pool_of = {s: p.id for p in tree.pools for s in p.slots}
    pools = {p.id: p for p in tree.pools}
    order = _Order(tree)

    def producers(attr: str, pids: set, c: int) -> List[str]:
        return [n.path for n in nodes if not _hidden(n.path)
                and any(pid in pids for w in getattr(n, attr) for _, pid in w.pools)
                and order.may_precede(n.id, c)]

    def ref_of(node, name: str) -> str:
        rest = name[len(node.path) + 1:] if node.path else name
        return rest.split(".")[0].split("$")[0]

    out: List[Inexact] = []
    for cone in tree.cones:
        # each consumer input: (kind, node, ref) -> (slots, pool ids, inferred)
        inputs: Dict[tuple, list] = {}
        for v in cone.vars:
            if v.live_from is None or v.live_from not in pool_of:
                continue
            node = nodes[v.node]
            if _hidden(node.path):
                continue
            key = ("state", v.node, ref_of(node, v.name))
            ent = inputs.setdefault(key, [set(), set(), False])
            ent[0].add(v.slot)
            ent[1].add(pool_of[v.live_from])
        for nid in cone.nodes:
            node = nodes[nid]
            if _hidden(node.path):
                continue
            for pk in node.picks:
                inputs[("buffer", nid, pk.ref)] = [set(pk.slots), {p for _, p in pk.pools},
                                                   bool(pk.infer_nodes)]
        for (kind, nid, ref), (slots, pids, inferred) in inputs.items():
            node = nodes[nid]
            if kind == "state":
                hid = (node.path + "." if node.path else "") + ref + "$infer"
                inferred = any(nodes[m].path.startswith(hid) for m in cone.nodes)
            prods = producers("state_writes" if kind == "state" else "buffer_writes", pids, nid)
            if not prods:
                continue
            locs, count = [], 0
            for c in cone.constraints:
                if (c.cause or c.kind.value) in _NOT_LOOKAHEAD:
                    continue
                if not slots.intersection(_slots(c.constraint, [])):
                    continue
                count += 1
                loc = _loc_of(c)
                if loc[1] and loc not in locs:
                    locs.append(loc)
            if count:
                out.append(Inexact(
                    kind=kind, consumer=node.path, ref=ref,
                    pool=", ".join(sorted({pools[p].name for p in pids})),
                    producers=prods, locs=locs, count=count, inferred=inferred))
    return out


def cut_report(tree: ScActionTree, export: str = "") -> CutReport:
    """The cut report of one exported action's tree."""
    in_cone = {n for c in tree.cones for n in c.nodes}
    return CutReport(
        export=export or tree.root,
        n_nodes=len(tree.nodes),
        alone=[n.path for n in tree.nodes if n.id not in in_cone],
        pieces=[piece_of(tree, c) for c in tree.cones],
        inexact=inexact_cuts(tree))


def _where(loc) -> str:
    f, line, col = loc
    return "%s:%d:%d: " % (f or "<unknown>", line, col) if line else ""


def _name(p: str) -> str:
    return p or "<root>"


def render(rep: CutReport, verbose: bool = False) -> List[str]:
    """The report as text. Every piece that is not O(1) gets a located
    warning per merge; with *verbose*, O(1) pieces are listed too."""
    out = ["%s: %d nodes, %d pieces, %d solved alone"
           % (rep.export, rep.n_nodes, len(rep.pieces), len(rep.alone))]
    for p in sorted(rep.pieces, key=lambda p: (p.scaling == "O(1)", -len(p.nodes))):
        if p.scaling == "O(1)" and not verbose:
            continue
        out.append("  piece %d [%s]: %d nodes, %d vars (%d rand), %d constraints"
                   % (p.cone, p.scaling, len(p.nodes), p.n_vars, p.n_rand,
                      p.n_constraints))
        if p.repeated:
            out.append("    grows with: %s" % ", ".join(p.repeated))
        for m in p.merges:
            what, clause = CAUSE_TEXT.get(m.cause, (m.cause, "13.4.9"))
            # Hidden inferred nodes (``x.i$infer0``) are summarised: their
            # count and how deep the tree of candidates goes.
            shown = [x for x in m.nodes if "$infer" not in x]
            hidden = [x for x in m.nodes if "$infer" in x]
            nodes = ", ".join(_name(x) for x in shown[:6])
            if len(shown) > 6:
                nodes += ", ... (%d)" % len(shown)
            if hidden:
                depth = max(x.count("$infer") for x in hidden)
                nodes += "%s%d inferred candidate%s, %d deep" % (
                    " and " if shown else "", len(hidden),
                    "" if len(hidden) == 1 else "s", depth)
            lead = _where(m.locs[0]) if m.locs else ""
            out.append("    %s%s ties %s (%d constraint%s; LRM %s)"
                       % (lead, what, nodes, m.count, "" if m.count == 1 else "s", clause))
            for loc in m.locs[1:4]:
                out.append("      also at %s" % _where(loc).rstrip(": "))
    n_o1 = sum(1 for p in rep.pieces if p.scaling == "O(1)")
    if n_o1 and not verbose:
        out.append("  %d O(1) piece%s not shown" % (n_o1, "" if n_o1 == 1 else "s"))
    for x in rep.inexact:
        prods = ", ".join(_name(p) for p in x.producers[:4])
        if len(x.producers) > 4:
            prods += ", ... (%d)" % len(x.producers)
        lead = _where(x.locs[0]) if x.locs else ""
        out.append("  %sinexact cut: %s %s input %s.%s is chosen by %s (pool %s) "
                   "without lookahead to %d constraint%s on it (LRM 13.4.9); "
                   "when it fails %s"
                   % (lead, "the" if x.kind == "state" else "unbound", x.kind,
                      _name(x.consumer), x.ref, prods, x.pool, x.count,
                      "" if x.count == 1 else "s",
                      "them, bc tries to infer a producer that meets them" if x.inferred
                      else "them, the run fails"))
        for loc in x.locs[1:4]:
            out.append("      also at %s" % _where(loc).rstrip(": "))
    return out
