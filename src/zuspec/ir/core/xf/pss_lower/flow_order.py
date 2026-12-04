"""Which flow producer a consumer reads, from the activity's structure.

A state input reads its pool's current object, and an unbound buffer input
picks one of the objects already output to its pools. Both are pinned when
the consumer is solved, so the producer chose them without lookahead to the
consumer's constraints (pssc ``docs/design/cut-points.md`` §3). Where the
structure says which producer that is, the tree ties the two with a flow
tie (``cause="flow-tie"``, step 6), and the cut is exact; elsewhere the cut
report lists it as inexact. Both ask this module, so they agree.

The analysis is static and conservative: a site is numbered in statement
order among its owner's, a loop repeats what it holds, a parallel or
schedule block's branches run in either order, and a branch may not run.
"""
from __future__ import annotations

from typing import Dict, List, Optional

from ...scenario import ScActionTree, ScopeKind

#: Causes of a constraint that do not make a consumer's input need
#: lookahead: its object type's (which the producer's output holds too),
#: a domain, the pool's own bookkeeping, inference, and the tie itself.
NO_LOOKAHEAD_CAUSES = ("object", "domain", "state-input", "state-initial", "buffer-pick",
                       "inference", "pool", "flow-tie")

_LOOPS = (ScopeKind.LOOP_BODY, ScopeKind.LOOP_BODY_CERTAIN)
_CONCURRENT = (ScopeKind.PARALLEL, ScopeKind.SCHEDULE)
#: Scopes whose traversals surely run, once, when the scope is entered
_CERTAIN = (ScopeKind.ACTIVITY, ScopeKind.SEQUENCE, ScopeKind.PARALLEL,
            ScopeKind.SCHEDULE, ScopeKind.ATOMIC, ScopeKind.REPLICATE_ITER)


def hidden(path: str) -> bool:
    """An inferred node's path (``x.i$infer0``, a state writer; ``x.i$shape0``,
    a shape, G4d)."""
    return "$infer" in path or "$shape" in path


class FlowOrder:
    """Whether one node's traversal may, or surely does, complete before
    another's starts."""

    def __init__(self, tree: ScActionTree):
        self.tree = tree
        self.sites: Dict[int, list] = {}
        for st in tree.sites:
            self.sites.setdefault(st.target, []).append(st)
        # memos: a written-out sequence of N writers asks O(N^2) questions
        self._chains: Dict[int, tuple] = {}
        self._ups: Dict[Optional[int], tuple] = {}
        self._ancs: Dict[int, frozenset] = {}
        self._in_loop: Dict[int, bool] = {}

    def _chain(self, st) -> tuple:
        """*st* and the first site of each node above it, the root's first."""
        got = self._chains.get(st.id)
        if got is None:
            out = [st]
            while out[-1].owner in self.sites:
                out.append(self.sites[out[-1].owner][0])
            got = self._chains[st.id] = tuple(out[::-1])
        return got

    def _up(self, scope) -> tuple:
        got = self._ups.get(scope)
        if got is None:
            out, x = [], scope
            while x is not None:
                out.append(x)
                x = self.tree.scopes[x].parent
            got = self._ups[scope] = tuple(out)
        return got

    def _loops(self, scope) -> bool:
        """A loop holds *scope*, or *scope* is one."""
        got = self._in_loop.get(scope)
        if got is None:
            got = self._in_loop[scope] = self._looped(self._up(scope))
        return got

    def _looped(self, scopes) -> bool:
        return any(self.tree.scopes[x].kind in _LOOPS for x in scopes)

    def _split(self, sp, sc):
        """The first sites of *sp*'s and *sc*'s chains that differ, and the
        innermost scope holding both; None when one chain holds the other."""
        kp, kc = self._chain(sp), self._chain(sc)
        i = 0
        while i < min(len(kp), len(kc)) and kp[i] is kc[i]:
            i += 1
        if i == len(kp) or i == len(kc):
            return kp, kc, i, None
        ub = self._ancs.get(kc[i].scope)
        if ub is None:
            ub = self._ancs[kc[i].scope] = frozenset(self._up(kc[i].scope))
        common = next(x for x in self._up(kp[i].scope) if x in ub)
        return kp, kc, i, common

    def _siblings(self, p: int, c: int):
        """The sites of *p* and *c*, when each has one and both are in one
        block: then ``_split`` is that block, the two sites, and no
        ``select`` between them, so the questions below need no walk (a
        written-out sequence of N writers asks O(N^2) of them)."""
        sps, scs = self.sites.get(p, ()), self.sites.get(c, ())
        if p != c and len(sps) == 1 and len(scs) == 1 and sps[0].scope == scs[0].scope:
            return sps[0], scs[0]
        return None

    def may_precede(self, p: int, c: int) -> bool:
        sib = self._siblings(p, c)
        if sib is not None:
            sp, sc = sib
            return (self._loops(sp.scope) or self.tree.scopes[sp.scope].kind in _CONCURRENT
                    or sp.id < sc.id)
        for sp in self.sites.get(p, ()):
            for sc in self.sites.get(c, ()):
                if p == c:
                    if self._loops(sc.scope):
                        return True
                    continue
                kp, kc, i, common = self._split(sp, sc)
                if common is None:
                    # one holds the other: the inner runs inside the outer's
                    # traversal, unless a loop repeats the outer
                    if self._loops((kp if i == len(kp) else kc)[-1].scope):
                        return True
                    continue
                a, b = kp[i], kc[i]
                if self._loops(common):
                    return True
                if self._exclusive(a.scope, b.scope, common):
                    continue
                if self.tree.scopes[common].kind in _CONCURRENT or a.id < b.id:
                    return True
        return False

    def _exclusive(self, sa: int, sb: int, common: int) -> bool:
        """*sa* and *sb* are in different branches of one ``select``."""
        def below(x):
            prev = None
            for y in self._up(x):
                if y == common:
                    return prev
                prev = y
            return None
        xa, xb = below(sa), below(sb)
        if xa is None or xb is None:
            return False
        a, b = self.tree.scopes[xa], self.tree.scopes[xb]
        return (a.kind == b.kind == ScopeKind.SELECT_BRANCH and xa != xb
                and a.select is not None and a.select == b.select)

    def certain_before(self, p: int, c: int, once: bool = False) -> bool:
        """Whenever *c* runs, *p* has run and completed, once, since the
        innermost block holding both was entered. *p* has one site, and
        it and every node above it below that block are traversed in
        blocks that surely run (no branch, no loop). With *once*, no loop
        repeats that block either, so *p* ran once in the whole run."""
        sib = self._siblings(p, c)
        if sib is not None:
            sp, sc = sib
            return (self.tree.scopes[sp.scope].kind not in _CONCURRENT and sp.id < sc.id
                    and not (once and self._loops(sp.scope)))
        sps, scs = self.sites.get(p, ()), self.sites.get(c, ())
        if len(sps) != 1 or not scs or p == c:
            return False
        for sc in scs:
            kp, kc, i, common = self._split(sps[0], sc)
            if common is None:
                return False
            if self.tree.scopes[common].kind in _CONCURRENT or kp[i].id > kc[i].id:
                return False
            if once and self._loops(common):
                return False
            if any(len(self.sites[st.target]) != 1 for st in kp[i:]):
                return False
            for x in self._up(sps[0].scope):
                if x == common:
                    break
                if self.tree.scopes[x].kind not in _CERTAIN:
                    return False
        return True

    def latest(self, c: int, writers: List[int]) -> Optional[int]:
        """The writer among *writers* that *c* surely reads: it surely
        completes before *c* starts, and no other writer may run between
        them. None when the structure does not say."""
        cand = [w for w in writers if self.may_precede(w, c)]
        # later writers first: one that is not the latest meets one that
        # may follow it at once, so this costs O(writers), not their square
        rev = cand[::-1]
        for w in cand:
            if self.certain_before(w, c) and not any(
                    o != w and self.may_precede(w, o) for o in rev):
                return w
        return None


__all__ = ["FlowOrder", "NO_LOOKAHEAD_CAUSES", "hidden"]
