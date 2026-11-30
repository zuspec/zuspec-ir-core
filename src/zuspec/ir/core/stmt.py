from __future__ import annotations
import dataclasses as dc
from typing import Any, Dict, Optional, List
from .base import Base
from .expr import Expr, AugOp
from .constraint import DistWeight

@dc.dataclass(kw_only=True)
class Alias(Base):
    name: str = dc.field()
    asname: Optional[str] = dc.field(default=None)

@dc.dataclass(kw_only=True)
class Arg(Base):
    arg: str = dc.field()
    #: The argument's type as written: a Python-style type annotation, not a
    #: PSS annotation (those are ``Base.annotations``).
    annotation: Optional[Expr] = dc.field(default=None)
    #: The argument's type, when the front end resolved one (``annotation``
    #: holds the type as written, if anything).
    datatype: Optional[Any] = dc.field(default=None)
    #: The argument's direction (a ``fields.SignalDirection``: ``INPUT``,
    #: ``OUTPUT`` or ``INOUT``), when the source gives one; None otherwise.
    direction: Optional[Any] = dc.field(default=None)

@dc.dataclass(kw_only=True)
class Arguments(Base):
    posonlyargs: List[Arg] = dc.field(default_factory=list)
    args: List[Arg] = dc.field(default_factory=list)
    vararg: Optional[Arg] = dc.field(default=None)
    kwonlyargs: List[Arg] = dc.field(default_factory=list)
    kw_defaults: List[Optional[Expr]] = dc.field(default_factory=list)
    kwarg: Optional[Arg] = dc.field(default=None)
    defaults: List[Expr] = dc.field(default_factory=list)

@dc.dataclass(kw_only=True)
class Stmt(Base):
    #: Comment written above the statement, one entry per source line.
    comment: Optional[str] = dc.field(default=None)

    #: Comment written after the statement on the same line -- `x = 1; // note`.
    comment_trailing: Optional[str] = dc.field(default=None)

@dc.dataclass(kw_only=True)
class StmtExpr(Stmt):
    expr: Expr = dc.field()

@dc.dataclass(kw_only=True)
class StmtTargetCode(Stmt):
    """Target-language text written in the source -- PSS ``exec body C =
    \"\"\"...\"\"\"`` (LRM 20.5). ``parts`` is the text in order: a ``str``
    is copied verbatim, an ``Expr`` is a mustache reference (``{{e}}``) whose
    value a generator substitutes. Only a backend for ``lang`` can run it."""
    lang: str = dc.field()
    parts: List[Any] = dc.field(default_factory=list)

@dc.dataclass(kw_only=True)
class StmtAssign(Stmt):
    targets: List[Expr] = dc.field(default_factory=list)
    value: Expr = dc.field()
    pragmas: Dict[str, Any] = dc.field(default_factory=dict)

@dc.dataclass(kw_only=True)
class StmtAnnAssign(Stmt):
    target: Expr = dc.field()
    annotation: Expr = dc.field()
    value: Optional[Expr] = dc.field(default=None)
    ir_type: Optional[Any] = dc.field(default=None)  # DataType for typed locals (e.g. DataTypeAction)

@dc.dataclass(kw_only=True)
class StmtAugAssign(Stmt):
    target: Expr = dc.field()
    op: AugOp = dc.field()
    value: Expr = dc.field()

@dc.dataclass(kw_only=True)
class StmtReturn(Stmt):
    value: Optional[Expr] = dc.field(default=None)

@dc.dataclass(kw_only=True)
class StmtIf(Stmt):
    test: Expr = dc.field()
    body: List[Stmt] = dc.field(default_factory=list)
    orelse: List[Stmt] = dc.field(default_factory=list)
    pragmas: Dict[str, Any] = dc.field(default_factory=dict)

@dc.dataclass(kw_only=True)
class StmtIfClause(Base):
    """One ``if (test) body`` link of a :class:`StmtIfChain`."""
    test: Expr = dc.field()
    body: List[Stmt] = dc.field(default_factory=list)

@dc.dataclass(kw_only=True)
class StmtIfChain(Stmt):
    """``if (c0) b0 else if (c1) b1 ... else orelse``, flat.

    The first clause whose test holds runs; if none does, ``orelse`` runs.
    A clause's test is evaluated only when every earlier one was false.

    The same thing as a :class:`StmtIf` nested in each ``orelse``, which is
    how a chain was held before: one level per link, so a generated chain of
    thousands of links was thousands of levels deep for every walker. A front
    end produces this for an ``if`` with at least one ``else if``; a consumer
    accepts any number of clauses from one.
    """
    clauses: List[StmtIfClause] = dc.field(default_factory=list)
    orelse: List[Stmt] = dc.field(default_factory=list)

@dc.dataclass(kw_only=True)
class StmtFor(Stmt):
    target: Expr = dc.field()
    iter: Expr = dc.field()
    body: List[Stmt] = dc.field(default_factory=list)
    orelse: List[Stmt] = dc.field(default_factory=list)

@dc.dataclass(kw_only=True)
class StmtWhile(Stmt):
    test: Expr = dc.field()
    body: List[Stmt] = dc.field(default_factory=list)
    orelse: List[Stmt] = dc.field(default_factory=list)

@dc.dataclass(kw_only=True)
class StmtBreak(Stmt):
    pass

@dc.dataclass(kw_only=True)
class StmtContinue(Stmt):
    pass

@dc.dataclass(kw_only=True)
class StmtPass(Stmt):
    pass

@dc.dataclass(kw_only=True)
class StmtFork(Stmt):
    """Fork/join in procedural (timed) code: the branches run concurrently
    from this point. ``join``: ``all`` continues when every branch has
    finished, ``any`` when the first has (the others run on), ``none`` at
    once. (Activity-level parallelism is ``ActivityParallel``.)"""
    branches: List[List[Stmt]] = dc.field(default_factory=list)
    join: str = dc.field(default="all")

@dc.dataclass(kw_only=True)
class StmtRaise(Stmt):
    exc: Optional[Expr] = dc.field(default=None)
    cause: Optional[Expr] = dc.field(default=None)

@dc.dataclass(kw_only=True)
class StmtAssert(Stmt):
    test: Expr = dc.field()
    msg: Optional[Expr] = dc.field(default=None)

@dc.dataclass(kw_only=True)
class StmtAssume(Stmt):
    """Represents an assumption (formal verification)"""
    test: Expr = dc.field()
    msg: Optional[Expr] = dc.field(default=None)

@dc.dataclass(kw_only=True)
class StmtCover(Stmt):
    """Represents a coverage goal (formal verification)"""
    test: Expr = dc.field()
    msg: Optional[Expr] = dc.field(default=None)

@dc.dataclass(kw_only=True)
class StmtUnique(Stmt):
    """Represents a uniqueness constraint: all listed variables must have distinct values.

    ``items`` holds every operand as an expression (a path such as ``s.x`` too);
    ``vars`` holds the names only when every operand is a field of this type."""
    vars: List[str] = dc.field(default_factory=list)
    items: List[Expr] = dc.field(default_factory=list)

@dc.dataclass(kw_only=True)
class StmtDefault(Stmt):
    """A default value constraint, ``default target == value;`` (LRM 13.1.11).

    It holds as ``target == value`` unless a default or a ``default disable``
    of higher precedence applies to the same attribute (13.1.11 d). Which one
    wins depends on every context that reaches the attribute, so a consumer
    resolves defaults over the whole object before solving; it is never a
    constraint on its own."""
    target: Expr = dc.field()
    value: Expr = dc.field()

@dc.dataclass(kw_only=True)
class StmtDefaultDisable(Stmt):
    """``default disable target;`` (LRM 13.1.11): removes the defaults of
    lower precedence on *target*, or on every scalar under it."""
    target: Expr = dc.field()

@dc.dataclass(kw_only=True)
class StmtSoft(Stmt):
    """``soft expr;`` in a constraint block (LRM 13.1.12): a constraint the
    solver drops when it contradicts a hard one or a soft one of higher
    priority. Priority follows declaration (later, derived, extension
    outranks), so a consumer keeps the statements in the order given."""
    expr: Expr = dc.field()

@dc.dataclass(kw_only=True)
class StmtDist(Stmt):
    """``dist target in [items];`` in a constraint block (LRM 13.1.13).

    Each item is a :class:`~zuspec.ir.core.constraint.DistWeight`: ``rng`` an
    ``ExprRange`` (``upper`` None for one value), ``weight`` None for the
    default weight 1, ``per_value`` True for ``:/`` (the weight divided
    across the range) and False for ``:=`` (the weight given to each value).
    It is a soft preference below every ``soft`` constraint; it does not
    itself require ``target`` to be in the list."""
    target: Expr = dc.field()
    weights: List[DistWeight] = dc.field(default_factory=list)

# Phase3: With/Try/Except + Phase2 module-level nodes
@dc.dataclass(kw_only=True)
class WithItem(Base):
    context_expr: Expr = dc.field()
    optional_vars: Optional[Expr] = dc.field(default=None)

@dc.dataclass(kw_only=True)
class StmtWith(Stmt):
    items: List[WithItem] = dc.field(default_factory=list)
    body: List[Stmt] = dc.field(default_factory=list)

@dc.dataclass(kw_only=True)
class StmtExceptHandler(Base):
    type: Optional[Expr] = dc.field(default=None)
    name: Optional[str] = dc.field(default=None)
    body: List[Stmt] = dc.field(default_factory=list)

@dc.dataclass(kw_only=True)
class StmtTry(Stmt):
    body: List[Stmt] = dc.field(default_factory=list)
    handlers: List[StmtExceptHandler] = dc.field(default_factory=list)
    orelse: List[Stmt] = dc.field(default_factory=list)
    finalbody: List[Stmt] = dc.field(default_factory=list)

@dc.dataclass(kw_only=True)
class TypeIgnore(Base):
    lineno: int = dc.field()
    tag: str = dc.field()

@dc.dataclass(kw_only=True)
class Module(Base):
    body: List[Stmt] = dc.field(default_factory=list)
    type_ignores: List[TypeIgnore] = dc.field(default_factory=list)

# Phase4: Pattern Matching
@dc.dataclass(kw_only=True)
class StmtMatch(Stmt):
    subject: Expr = dc.field()
    cases: List['StmtMatchCase'] = dc.field(default_factory=list)
    pragmas: Dict[str, Any] = dc.field(default_factory=dict)

@dc.dataclass(kw_only=True)
class StmtMatchCase(Base):
    pattern: 'Pattern' = dc.field()
    guard: Optional[Expr] = dc.field(default=None)
    body: List[Stmt] = dc.field(default_factory=list)

@dc.dataclass(kw_only=True)
class Pattern(Base):
    pass

@dc.dataclass(kw_only=True)
class PatternValue(Pattern):
    value: Expr = dc.field()

@dc.dataclass(kw_only=True)
class PatternAs(Pattern):
    pattern: Optional[Pattern] = dc.field(default=None)
    name: Optional[str] = dc.field(default=None)

@dc.dataclass(kw_only=True)
class PatternOr(Pattern):
    patterns: List[Pattern] = dc.field(default_factory=list)

@dc.dataclass(kw_only=True)
class PatternSequence(Pattern):
    patterns: List[Pattern] = dc.field(default_factory=list)


# ============================================================================
# PSS-Specific Statements (Phase 2)
# ============================================================================

@dc.dataclass(kw_only=True)
class StmtRepeat(Stmt):
    """PSS repeat statement with count: repeat (count) { body }
    
    Examples:
        repeat (10) { ... }
        repeat (i : 10) { array[i] = i; }
    """
    count: Expr = dc.field()
    iterator: Optional[Expr] = dc.field(default=None)  # Optional loop variable
    body: List[Stmt] = dc.field(default_factory=list)


@dc.dataclass(kw_only=True)
class StmtRepeatWhile(Stmt):
    """PSS repeat-while statement: repeat while (condition) { body }
    
    Similar to do-while, but PSS-specific syntax.
    
    Example:
        repeat while (!done) { process(); }
    """
    condition: Expr = dc.field()
    body: List[Stmt] = dc.field(default_factory=list)


@dc.dataclass(kw_only=True)
class StmtForeach(Stmt):
    """PSS foreach statement: foreach (item : collection) { body }
    
    Iterates over elements in a collection with optional index.
    
    Examples:
        foreach (item : array) { process(item); }
        foreach (item[idx] : array) { data[idx] = item; }
    """
    target: Expr = dc.field()  # Iterator variable
    iter: Expr = dc.field()    # Collection to iterate
    body: List[Stmt] = dc.field(default_factory=list)
    index_var: Optional[Expr] = dc.field(default=None)  # Optional index variable


@dc.dataclass(kw_only=True)
class StmtYield(Stmt):
    """PSS yield statement for activity scheduling
    
    Suspends execution and returns control to scheduler.
    
    Example:
        yield;
    """
    value: Optional[Expr] = dc.field(default=None)


@dc.dataclass(kw_only=True)
class StmtSuper(Stmt):
    """PSS `super;` in a procedural exec block (LRM 17.1, 20.1.4)

    Runs the base type's exec block of the same kind at this point. Which block
    that is follows from where the statement sits, so the node has no operands;
    a consumer that does not know the enclosing type's base must refuse it.

    Example:
        action A1 : A { exec body { super; message(NONE, "A1"); } }
    """


@dc.dataclass(kw_only=True)
class StmtRandomize(Stmt):
    """PSS randomize statement with inline constraints
    
    Randomizes an object with optional inline constraints.
    
    Examples:
        randomize(obj);
        randomize(obj) with { x > 10; y < 20; }
    """
    target: Optional[Expr] = dc.field(default=None)
    # Note: constraints will need constraint IR (future phase)
    constraints: List[Stmt] = dc.field(default_factory=list)


# =============================================================================
# Interface-Protocol Statement Nodes (IfProtocol, Completion, Queue, spawn, select)
# =============================================================================

@dc.dataclass(kw_only=True)
class SpawnStmt(Stmt):
    """Represents ``zdc.spawn(self._handler(req, done))``."""
    coro_call: Expr = dc.field()


@dc.dataclass(kw_only=True)
class SelectStmt(Stmt):
    """Represents ``(item, tag) = await zdc.select(...)``."""
    queues: List[Any] = dc.field(default_factory=list)  # List[Tuple[Expr, Any]]
    result_var: str = dc.field(default="")
    tag_var: str = dc.field(default="")


@dc.dataclass(kw_only=True)
class CompletionSetStmt(Stmt):
    """Represents ``done.set(value)``."""
    completion_expr: Expr = dc.field()
    value_expr: Expr = dc.field()


@dc.dataclass(kw_only=True)
class QueuePutStmt(Stmt):
    """Represents ``await queue.put(item)``."""
    queue_expr: Expr = dc.field()
    value_expr: Expr = dc.field()

