"""Process-block IR (fw-hdl layer 2, core-layer2 §7, "Z8").

A component's clocked and combinational logic, as the class writes it
(spec ``semantics/processes.md``):

- a **step block** (``ProcKind.STEP``: ``step()`` or a `` `fw_step(name)``
  block) lowers to an ``always_ff`` on the rising edge of its ``clock``
  domain. ``reset_body`` is the block's part of ``reset_state()``: the
  reset branch, taken while its ``reset`` domain is asserted. An empty
  ``reset_body`` (or ``reset`` of ``None``) is a block without one;
  its ``body`` then handles reset itself through ``ExprInReset``.
- a **comb block** (``ProcKind.COMB``: ``comb()`` or `` `fw_comb(name)``)
  lowers to an ``always_comb``. It has no domain.

``func`` names the component function the block runs (``"step"``,
``"comb"`` or the macro block's function); ``body`` is that function's
body. ``writes`` are the paths of the signals and component fields the
block writes: what a step block writes is a register, what a comb block
writes is a wire. The front end has checked that each has one writer.
``state`` names the component's fields that are plain state variables
(class properties, not signals) a step block writes: a write to one is
seen at once by the block's later statements, as in the class, and the
register takes the value the block ends with.

The reset's polarity and synchronous/asynchronous style are the reset
domain's params; like the rest of the domain IR they are resolved by a
pass (structural flattening, from the class's domain ports), which fills
the ``*_net`` fields: ``clock_net``/``reset_net`` of a block and ``net``
of an ``ExprInReset`` name the module's net, ``*_active_low`` its
polarity, ``reset_async`` the style. A back end emits from those.

A **task block** (``ProcKind.TASK``: ``run()`` and the code it calls) is
simulation-only and not lowered to RTL (but see ``lower``); its
``clock``/``reset`` stay ``None``. Its ``body`` and ``args`` are the
task's code, for a back end that generates the class side of a lowered
transactor (its bridge): a crossing call as in a step body, a blocking
call (a crossing's ``put``/``get``, a task called through an API port) in
``ExprAwait``, and a call through an API port or export as a call on the
endpoint, named by its path from the component (``ExprHierarchical``; SV's
``i = p.get_if(); i.m(...)`` is ``p.m(...)``). A front end that cannot map
a task's code leaves ``body`` empty. A ``run()`` block with ``lower`` set
is lowered after all: a front end sets it under its lowering option, once
the code is within the lowered subset, and zuspec-synth's run lowering
(``passes/run_lower``) replaces it with step and comb blocks of the same
component (fw-hdl ``docs/design/run-lowering-plan.md``).
``reads`` and ``writes`` are the paths of the signals it touches (a front
end fills ``reads`` for task blocks; it is optional for the others). Task
code touches no signal (spec ``semantics/processes.md``, "Task code"): a
task block's ``reads``/``writes`` are what a pass reports as
``FW-E-TASK-SIGNAL`` (``zuspec.synth.passes.task_signal``). Its
``port_calls`` are the API methods it calls through the component's
ports (:class:`PortCall`); the pass follows them to the implementing
component's :class:`ApiImpl`, which runs on the caller's thread and so is
task code too, a function as well as a task.
"""
from __future__ import annotations
import dataclasses as dc
import enum
from typing import Any, Dict, List, Optional

from .base import Base
from .data_type import DataType, SyncXingDir
from .domain import DomainRef, PathElem
from .expr import Expr
from .stmt import Arg, Stmt


class ProcKind(enum.Enum):
    """The kind of a process block."""
    STEP = enum.auto()   # clocked: always_ff, writes registers
    COMB = enum.auto()   # combinational: always_comb, writes wires
    TASK = enum.auto()   # task code (run()): simulation-only, unless ``lower``


@dc.dataclass(kw_only=True)
class ProcBlock(Base):
    """One ``step``, ``comb`` or task block of a component (see the
    module)."""
    name: str = dc.field()
    kind: ProcKind = dc.field()
    func: str = dc.field(default="")
    body: List[Stmt] = dc.field(default_factory=list)
    clock: Optional[DomainRef] = dc.field(default=None)
    reset: Optional[DomainRef] = dc.field(default=None)
    reset_body: List[Stmt] = dc.field(default_factory=list)
    writes: List[List[PathElem]] = dc.field(default_factory=list)
    reads: List[List[PathElem]] = dc.field(default_factory=list)
    state: List[str] = dc.field(default_factory=list)
    clock_net: str = dc.field(default="")
    reset_net: str = dc.field(default="")
    reset_active_low: bool = dc.field(default=False)
    reset_async: bool = dc.field(default=True)
    # The task-to-sync crossing methods the block calls (with the component
    # functions and tasks it calls), in order of first use.
    xing_uses: List["SyncXingUse"] = dc.field(default_factory=list)
    # A task block's formal arguments (``stmt.Arg``: name, ``datatype``,
    # ``direction``), in order; empty for ``run()`` and the other kinds.
    args: List["Arg"] = dc.field(default_factory=list)
    # The API methods the block calls through ports (task code: run(), an
    # API task), with those of the component functions and tasks it calls.
    port_calls: List["PortCall"] = dc.field(default_factory=list)
    # A task block to lower to RTL (``run()`` under a front end's lowering
    # option; see the module).
    lower: bool = dc.field(default=False)
    # What the source says about the block, by name. ``fw_choice``: its result
    # may depend on when items arrive (an arbiter), and any of them is right.
    pragmas: Dict[str, Any] = dc.field(default_factory=dict)


@dc.dataclass(kw_only=True)
class PortCall(Base):
    """A call of API method ``method`` through endpoint ``path`` (a port
    or socket, from the component: ``[p]``); ``i = p.get_if(); i.m()`` is
    ``PortCall(path=[p], method="m")``."""
    path: List[PathElem] = dc.field(default_factory=list)
    method: str = dc.field(default="")


@dc.dataclass(kw_only=True)
class ApiImpl(Base):
    """A component's implementation of an API method it implements (a task
    or a function; ``DataTypeComponent.api_impls``): the signals it and the
    component code it calls read and write, and the API methods they call
    through ports. Calls through a port that resolves to the component run
    it on the caller's thread (see the module)."""
    name: str = dc.field()
    task: bool = dc.field(default=False)
    reads: List[List[PathElem]] = dc.field(default_factory=list)
    writes: List[List[PathElem]] = dc.field(default_factory=list)
    port_calls: List[PortCall] = dc.field(default_factory=list)


@dc.dataclass(kw_only=True)
class ProcConst(Base):
    """A constant table the process blocks or their functions read by
    name (``ExprRefParam``; ``DataTypeComponent.proc_consts``): an SV
    package's unpacked-array ``localparam``. ``datatype`` is the element
    type, ``left``/``right`` the bounds as declared (``[64]`` is 0 and 63),
    ``values`` the elements from ``left`` to ``right``."""
    name: str = dc.field()
    datatype: DataType = dc.field()
    left: int = dc.field(default=0)
    right: int = dc.field(default=0)
    values: List[int] = dc.field(default_factory=list)


@dc.dataclass(kw_only=True)
class SharedObject(Base):
    """An object outside the component that its blocks use by name
    (``DataTypeComponent.shared_objects``): an SV interface instance above
    the module, with methods in simulation only. Several components may use
    the same one: those with the same ``path``.

    A call is ``ExprCall(ExprAttribute(ExprHierarchical([name]), method),
    args)``, inside ``ExprAwait`` for a task; a read of a variable of the
    object is the same call with no arguments.

    - ``name``: the receiver in the calls; ``path``: the instance, from the
      top of the design;
    - ``api``: the interface's name;
    - ``methods``: the signatures of what the blocks use (``Function`` with
      no body; ``is_task``; a variable has no arguments and its type as
      ``returns``). ``returns`` is None for a task or a void function."""
    name: str = dc.field()
    path: str = dc.field()
    api: str = dc.field()
    methods: List["Function"] = dc.field(default_factory=list)


@dc.dataclass(kw_only=True)
class SyncXingUse(Base):
    """A call of a task-to-sync crossing's method (``DataTypeSyncXing``)
    by a block: ``path`` names the crossing from the component (``[x]`` for
    its own, ``[child, x]`` for a child's), ``method`` the method
    (``put``, ``valid``, ``take``, ...)."""
    path: List[PathElem] = dc.field(default_factory=list)
    method: str = dc.field(default="")


@dc.dataclass(kw_only=True)
class SyncXingRecord(Base):
    """A lowered task-to-sync crossing of a component, as the ports that
    replaced it (``DataTypeComponent.sync_xings``), recorded by the
    crossing lowering pass so that a back end can build the task side
    (an SV interface, a cocotb bridge) from the IR alone.

    ``path`` names the crossing from the component (``[x]`` for its own,
    ``[child, x]`` for one lifted from a child, as ``SyncXingUse``);
    ``direction``, ``element_type`` and ``depth`` are the crossing's
    (``DataTypeSyncXing``); ``ports`` maps each port role (``valid``,
    ``ready``, ``data``, ``wait``, ``busy``) to the component's port name."""
    path: List[PathElem] = dc.field(default_factory=list)
    direction: SyncXingDir = dc.field(default=SyncXingDir.TO_SYNC)
    element_type: Optional[DataType] = dc.field(default=None)
    depth: int = dc.field(default=1)
    ports: Dict[str, str] = dc.field(default_factory=dict)
    held: bool = False          # DataTypeSyncXing.held (role ``busy``)


@dc.dataclass(kw_only=True)
class ExprInReset(Expr):
    """``fw_reset_domain::in_reset(...)`` in a lowered body: true while
    ``reset`` is asserted, whatever the net's polarity."""
    reset: DomainRef = dc.field()
    net: str = dc.field(default="")
    active_low: bool = dc.field(default=False)
