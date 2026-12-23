# Changelog

## Unreleased

### Added
- **`ItemChannel`** (`item_channel.py`, `DataTypeComponent.item_channels`): a valid/ready channel between two instances, or an instance and the pins (`ChannelEnd`), with the buffer at each end, the slots between them and the capacity.

### Changed (PSS lowering)
- **An `import target` function with a result is blocking**, as a void one is: `ScImportDecl.blocking` is set for every target import. The host may take time over it and completes it with the value.

## 0.6.0 — replicate

### Added (PSS lowering)
- **`ScNodeArray`** (`xf/pss_lower/action_tree.py`, LRM 11.5.1): one record per `replicate` site, classified once by coupling into UNROLL (constant count), BOUNDED (rand count with a bound of at most 64, copy k guarded by `count > k`) or LOOP (one reused node). A later node reaching into the copies is checked against every copy. Label-array paths (by index, `size()`, `foreach`), rand counts with label arrays and lookahead (Ex 115), and concurrent copies under `parallel`/`schedule`/`select` and the counting joins; a rand count under `parallel` is bounded by the free instances of the pools its copies lock.

## 0.5.0 — scenario shapes and flow cones

### Added (PSS lowering)
- **Scenario shapes** (`xf/pss_lower/shapes.py`, G4a-G4d): a shape per inferable action type and component instance, projected onto its ports, with the static filter as a least fixpoint and no depth cap. The action tree adds one hidden node per shape that may take part (`ScBufferPick.infer_nodes`, `tree.stream_shapes`); buffer producers and stream partners are inferred only through shapes. Shape nodes carry their state inputs and bound inputs.
- **Flow cones:** linear cone lowering; state chains tie producer to consumer in one cone (flow ties); the cut report says what merged each cone, how it scales, and lists inexact flow cuts.
- **`FlowOrder`**, with a sibling fast path and memoized lowering.
- **Lowering of more constructs:** array flow refs, named sub-activities, inheritance, PSS 3.1 constructs, blocked `if` branches; `foreach` over a handle array visits each element.
- **IR for `run()` lowering** in `proc_block` and `data_type`.

## 0.4.0 — results as IR; PSS lowering for flow, resources and the pssvm

### Added (PSS lowering and IR)
- **Static elaboration of flow objects and resources** (`xf/pss_lower`): ICL tables (who produces and consumes into each pool), constraint cones, inference, flow checks and sample points, read by every target. Claim lifetime through buffers (carried-claim lists); INFER equates rand fields only; an explicit buffer bind hands over the producer's object.
- **`pss_top` root references and executor handles** (pssvm step 8e): a path through `pss_top` is the root instance (`TypeExprRefRoot`); an executor handle dispatches over the executor instances of its type.
- **Lowering details:** import arguments are evaluated in their exec scope; action `ref` fields; registers are `reg_sized_c`; register groups carry their `$handle` slot; anonymous register specializations are in the type map; inherited action fields are in layouts.
- **`select`**: which branch scopes are one select's alternatives. **Override actions** are marked, and a base traversal dispatches to the override.
- **IR:** `DataTypeFloat`, `ref`, `soft`/`dist` constraint statements, solve arrays, `run_start`/`run_end`; `StmtFork` (fork/join: all, any, none); `StmtTargetCode`, a target-template exec body's text with its expression parts (W9).
- **Coverage IR:** a pure-data covergroup model.
- **`xf.plan`:** seed-time ordering of schedule members (LRM 13.3.5).

### Added (results as IR)
- **Lowered transactor inputs** (fw-hdl xtor-shell-plan T1/T2/T4): `SyncXingRecord` (a lowered crossing: path, direction, item type, depth, port name per role), in the new `DataTypeComponent.sync_xings`; `ProcBlock.args` (a task block's formal arguments), and a task block's `body` now holds its code; `DataTypeComponent.task_blocks`, the task blocks the crossing lowering keeps apart from the RTL blocks; `ApiEndpoint.api_params` (a parameterized API's specialization) and `ApiEndpoint.api_scope` (the scope that declares the API), for the bridge (T4). All of it round-trips through the serializer.
- **`Arg.direction`** (fw-hdl protocol-kit K5.2c): an argument's direction, a `SignalDirection`, or None.
- **Anchors** (`anchor.py`, `docs/anchors.md`): stable, name-first identity for every type, member, statement and expression.
  - `assign_anchors` and `AnchorTable` (format `zuspec.anchor-table` v2), with scope hashes.
  - Named locals: `v:<name>`, `v:<name>+K`.
  - Synthesized nodes: `x:<reason>`, marked with `mark_synthesized`.
- **`Base.anchor`:** inert, and ignored by equality.
- **`Loc.key()`:** 1-based, absolute paths.
- **Results** (`results/`, `docs/results.md`):
  - `Fact` with the qualities `exact`, `merged`, `derived`, `partial` and `unmapped`
  - core fact kinds `iface.*`, `sched.*`, `timing.*` and `rtl.*`, plus registration through the `zuspec.fact_kinds` entry point
  - columnar `Overlay` (`zuspec.overlay` v1)
  - `ResultStore`, which reports each fact as valid, stale or orphan
  - IR bundles (`zuspec.ir-bundle` v1)
- **Engine interface** (`engine.py`, `docs/engine.md`): `Engine`, `Constraints`, `BuildResult` and `Verdict`, and a registry under the `zuspec.engines` entry point.
- **Domain IR** (`domain.py`, fw-hdl core-domains-plan §6.2): `DataTypeDomainKind` (a kind, stored once in `type_m`; clock and reset are instances), `DataTypeDomain`, `DomainRef`, `DomainDecl`, `DomainAssoc`, `DomainDriver`, `DomainWaiver`, and the enums `DomainRel` and `DomainSeverity`. `DataTypeComponent` gains `domains`, `domain_assocs`, `domain_drivers` and `domain_waivers`; `ExternPin` gains `domain`, `domain_kind`, `domain_attr` and `output`. All of it round-trips through the serializer. `clock_domain`/`reset_domain` are unchanged.
  - Later (D5): `DomainPortName` and `DomainProvides`, in the new `DataTypeComponent.domain_port_names` and `domain_provides`; `DataTypeDomainKind.pin_default`, and `port_names` keyed by `port_name_key(assoc, attr)`.
  - Later (D6): `DataTypeDomainKind.polarity`, the pin attribute that is a net's polarity, for the inverted nets of emission.
  - Later (D8): `DataTypeComponent.clock_domain`/`reset_domain` (a front end's own domain objects) are no longer serialized; the domain IR is what a serialized component has. `Serializer` and `JsonConverter` skip a field whose metadata has `serialize: False`.
- **Protocol IR** (`protocol_hub.py`, fw-hdl protocol-kit-plan §8.11): an API is the existing `DataTypeProtocol`. `DataTypeProtocolHub` (a protocol family, stored once in `type_m`: template params and `apis` by `ProtoDir`), `ProtocolRef` (a specialization: family and named params), `ProtocolApi`, `ProtocolConverter` (transactor or abstractor), `BundleProtocol`, `ApiEndpoint`, `ApiConnection`, `CfgPublisher`, `CfgConsumer` and `CfgConnection`. `DataTypeClass` gains `implements` and `bundle_protocol`; `DataTypeComponent` gains `converter`, `bundle_protocols`, `api_endpoints`, `api_connections`, `cfg_publishers`, `cfg_consumers` and `cfg_connections`. All of it round-trips through the serializer.
  - Later (fw-hdl protocol-kit-followups F3): `DataTypeProtocolHub` loses `cfg_type`, `functions`, `xfer_time` and `mismatch`. The spec puts configuration on endpoints and timing on channels, and nothing set them. `DataTypeBundle` gains `bundle_protocol` (fw-hdl-fe-sv writes bundle classes as `DataTypeBundle`).
  - Later (F4): `CfgListener` (a listener registered on a configuration sink) in the new `DataTypeComponent.cfg_listeners`. The IR connects a change to the sinks and listeners it reaches; it does not carry values.
- **Process-block IR** (`proc_block.py`, fw-hdl core-layer2 §7): `ProcBlock` (a class-written component's `step` or `comb` block, `ProcKind`: its function and body, the `clock` and `reset` `DomainRef`s of a step block, its `reset_body` from `reset_state()`, and the paths it `writes`) in the new `DataTypeComponent.proc_blocks`; `ExprInReset`, a reset domain's assertion in a lowered body. Round-trips through the serializer.
  - Later (fw-hdl sync-task-domains X1): `ProcKind.TASK`, a component's task code (`run()`), never lowered; `ProcBlock.reads`, the signals a block reads; `XingPort`, a crossing port (fw-hdl-spec `processes.md`, Crossings) that a pass derives from a component's blocks, with the step block that gives its default. Round-trips through the serializer.
  - Later (fw-hdl protocol-docs-rewrite 9.6): `XingPort` removed with crossing ports (task code touches no signal, `FW-E-TASK-SIGNAL`). `ProcBlock.port_calls` (`PortCall`: an API method called through a port) and `DataTypeComponent.api_impls` (`ApiImpl`: a component's implementation of an API method, the signals it touches and its port calls), so that a pass can follow task code through API calls, to functions as well as tasks.
- **Packages** (`package.py`, fw-hdl protocol-kit-followups §18, Q19): `Package` (its `items` in source order: `PackageImport`, `PackageConst`, package-scope `Function` and `PackageType`, a type named by its qualified name and defined in `type_m`), with `imports`/`constants`/`functions`/`types` accessors; `Context.packages`. `ExprRefPackage` refers to a package member (`pkg::name`). All of it round-trips through the serializer.
- **Class-scope types** (§18, Q20): `TypeDef` (a local name for a type), in `DataTypeClass.typedefs` and `DataTypeProtocol.typedefs` (source order, written over a template's parameters), and `DataTypeMemberRef` (`member` of `base`: SV `axi4_types #(P)::aw_t`, `t::aw_t`).
- **`DataTypeParameterized.body`** (fw-hdl protocol-kit-plan K5.2): a template's body (an SV parameterized class), written over its parameters.
- **JSON Schemas** for all four formats (`schemas/`, `docs/formats.md`), and `jsonschema` as a `test` extra.

### Changed
- `BlockSignature` format v2: channels gain `stage` and `flop_kind`; struct and array payloads are supported. v1 files are still read.
