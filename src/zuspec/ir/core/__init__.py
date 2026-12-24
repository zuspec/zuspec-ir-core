"""
The zuspec.ir module defines a set of classes that provide a type model
to represent time-consuming behaviors. The data model targets behavioral
models of hardware-centric systems.

Several conventions are used by this data model, and extensions, to 
textually represent content within the datamodel and constraints on
that content.

"""
import dataclasses as dc
from typing import dataclass_transform

def profile(modname, super=None):
    """Register a profile"""
    from .profile_rgy import ProfileRgy
    ProfileRgy.register_profile(modname, super)


from .base import Annotation, AnnotationEnum, Base, BaseP, Loc
from .context import Context
from .visitor import Visitor
from .json_converter import JsonConverter

@dataclass_transform()
def visitor_dataclass(pmod, *args, **kwargs):
    """Decorator for datamodel Visitor class"""
    def closure(T):
        c = dc.dataclass(T, *args, **kwargs)
        setattr(c, "__new__", lambda cls,pmod=pmod: Visitor.__new__(cls,pmod))
        return c
    return closure

def visitor(pmod, *args, **kwargs):
    """Decorator for non-datamodel Visitor class"""
    def closure(T):
        setattr(T, "__new__", lambda cls,pmod=pmod: Visitor.__new__(cls,pmod))
        return T
    return closure

def json_converter(pmod, *args, **kwargs):
    """Decorator for JsonConverter class"""
    def closure(T):
        setattr(T, "__new__", lambda cls,pmod=pmod: JsonConverter.__new__(cls,pmod))
        return T
    return closure


# M0 additions: provenance, pass infrastructure, connections, RTL IR
from .provenance import Provenance
from .domain_node import DomainNode
from .connection import Connection, Signal, Bundle, MethodInterface, PortConnection, ModuleInstance, NetAssign, GenerateFor, GenerateIf
from .signature import (BlockSignature, ChannelSignature, DataPortSignature, load_signature, save_signature,
                        signature_from_json, signature_to_json)
from .anchor import (AnchorEntry, AnchorTable, assign_anchors, mark_synthesized,
                     synthesized_reason)

# Re-export data model types
from .fields import Bind, BindSet, Field, FieldInOut, FieldKind, SignalDirection, RandKind, FieldMetaKind, ClaimMode, Pool, PoolBind
from .data_type import (
    DataType, DataTypeInt, DataTypeUptr, DataTypeStruct, DataTypeClass, DataTypeAction, DataTypeComponent, DataTypeExtern, DataTypeBundle, ExternPin, BundleRole,
    DataTypeExpr, DataTypeEnum, DataTypeString, DataTypeChandle, DataTypeFloat, DataTypeEntityRef,
    DataTypeList, DataTypeArray, DataTypeMap, DataTypeSet,
    DataTypeLock, DataTypeEvent, DataTypeMemory,
    DataTypeAddressSpace, DataTypeAddrHandle, DataTypeProtocol, DataTypeRef, DataTypeMemberRef, TypeDef,
    DataTypeGetIF, DataTypePutIF, DataTypeChannel, DataTypeTuple, DataTypeTupleReturn,
    DataTypeClaimPool,
    Function, Process, ProcessKind, FlowKind, AccessMode,
    # Template support
    TemplateParamKind, TemplateParam, TemplateParamType, TemplateParamValue, TemplateParamEnum,
    TemplateArg, TemplateArgType, TemplateArgValue, TemplateArgEnum,
    DataTypeParameterized, DataTypeSpecialized,
    # Register support
    DataTypeRegister, DataTypeRegisterGroup,
    # Interface-protocol types
    IfProtocolProperties, IfProtocolType, CompletionType, QueueType,
    SyncXingDir, DataTypeSyncXing,
)
from .domain import (
    DomainRel, DomainSeverity, DomainDerivDecl, DataTypeDomainKind, DataTypeDomain,
    DomainRef, DomainDecl, DomainAssoc, DomainDriver, DomainWaiver,
    DomainPortName, DomainProvides, port_name_key,
)
from .protocol_hub import (
    ProtoDir, ProtocolRef, ProtocolApi, DataTypeProtocolHub, ProtocolConverter,
    BundleProtocol, ApiEndpoint, ApiConnection, CfgPublisher, CfgConsumer, CfgConnection,
    CfgListener,
)
from .item_channel import ChannelEnd, ItemChannel
from .proc_block import ProcKind, ProcBlock, ExprInReset, PortCall, ApiImpl, ProcConst, SharedObject, SyncXingUse, SyncXingRecord
from .package import Package, PackageImport, PackageConst, PackageType
from .expr import (
    Expr, BinOp, UnaryOp, BoolOp, CmpOp, AugOp,
    ExprBin, ExprRef, ExprConstant, int_literal_type, TypeExprRefSelf, TypeExprRefSuper, TypeExprRefRoot, TypeExprRefTraversed,
    ExprRefField,
    ExprRefParam, ExprRefLocal, ExprRefUnresolved, ExprRefPackage, ExprRefPy,
    ExprRefBottomUp, ExprUnary, ExprBool, ExprCompare,
    ExprAttribute, ExprSlice, ExprSubscript, ExprCall, Keyword, ExprAwait,
    # PSS-specific expressions (Phase 1)
    ExprRange, ExprRangeList, ExprIn, ExprStructField, ExprStructLiteral,
    # Advanced expressions (Phase 3)
    ExprCast, ExprStringMethod, ExprHierarchical, ExprHierarchicalElem,
    ExprStaticRef, ExprCompileHas, ExprNull,
    # Interface-protocol expressions
    CompletionAwaitExpr, QueueGetExpr,
    # zdc built-in typed IR nodes
    ExprSext, ExprZext, ExprCbit, ExprSigned,
    ExprConcat, ExprReplicate, ExprPartSelect,
    # class-model (non-synthesizable) nodes
    ExprNew,
)
from .expr_phase2 import (
    ExprList, ExprTuple, ExprDict, ExprSet, Comprehension, ExprListComp,
    ExprDictComp, ExprSetComp, ExprGeneratorExp, ExprIfExp, ExprLambda, ExprNamedExpr,
    ExprJoinedStr, ExprFormattedValue
)
from .stmt import (
    Stmt, StmtExpr, StmtTargetCode, StmtAssign, StmtAnnAssign, StmtAugAssign, StmtReturn, StmtIf, StmtIfClause, StmtIfChain, StmtFor,
    StmtWhile, StmtBreak, StmtContinue, StmtPass, StmtFork, StmtRaise, StmtAssert, Alias, Arg, Arguments,
    StmtAssume, StmtCover, StmtUnique, StmtDefault, StmtDefaultDisable, StmtSoft, StmtDist,
    WithItem, StmtWith, StmtExceptHandler, StmtTry, TypeIgnore, Module,
    StmtMatch, StmtMatchCase, Pattern, PatternValue, PatternAs, PatternOr, PatternSequence,
    # PSS-specific statements
    StmtRepeat, StmtRepeatWhile, StmtForeach, StmtYield, StmtSuper, StmtRandomize,
    # Interface-protocol statements
    SpawnStmt, SelectStmt, CompletionSetStmt, QueuePutStmt,
)
from .activity import (
    JoinKind,
    JoinSpec,
    ActivityStmt,
    ActivitySequenceBlock,
    ActivityParallel,
    ActivitySchedule,
    ActivityAtomic,
    ActivityTraversal,
    ActivityAnonTraversal,
    ActivitySuper,
    ActivityRepeat,
    ActivityDoWhile,
    ActivityWhileDo,
    ActivityForeach,
    ActivityReplicate,
    SelectBranch,
    ActivitySelect,
    ActivityIfElse,
    MatchCase,
    ActivityMatch,
    ActivityConstraint,
    ActivityFieldDecl,
    ActivityBind,
    ActivitySchedulingConstraint,
)
from .pipeline_async import (
    HazardOpKind, AccessDir,
    IrPipeline, IrStage, IrHazardOp, IrIngressOp, IrEgressOp,
    IrStall, IrBubble, IrInFlightSearch,
)

# Scenario Runtime IR — Layer-1 `scenario` dialect (PSS lowering waist)
from .scenario import (
    ScStmt, ScCoroutine, ScField, ScExecBlock,
    ScSeq, ScPar, ScSelectBranch, ScSelect, ScLoop, ScAtomic,
    ScIf, ScMatchCase, ScMatch,
    ScInvoke, ScSpawn, ScJoin, ScWait, ScImport, ScImportDecl,
    ScSolveVar, ScSolveArray, SolveStrategy, SolveInject, ScSolveProblem,
    ScopeKind, COMMITTING_SCOPES, ScActivityScope, ScActionNode,
    ScPool, ScClaim, ScStateWrite, ScBufferPick,
    ScTraversalSite, ScopeConstraintKind, ScScopeVar, ScScopeConstraint,
    ScScopeProblem, ScActionTree,
    ScActionInst, ScComponentInst,
    HarnessKind, SeedSource, ScRootAction, ScHarness, ScenarioModule,
)

# Structured constraint IR (D3) — first-class constraint model for SV emission
from .constraint import (
    Constraint, ConstraintExpr, ConstraintImplies, ConstraintIfElse,
    ConstraintForeach, ConstraintUnique, ConstraintSoft, DistWeight,
    ConstraintDist, ConstraintSolveBefore, ConstraintBlock,
)

# Abstraction lowering infrastructure (interface-dispatch architecture)
from .interfaces import (
    Lowerable,
    ElaboratableInterface,
    SVEmittableInterface,
    SVAEmittableInterface,
    CSimEmittableInterface,
)
from .abstraction_field_ir import AbstractionFieldIR
from .registry import (LoweringRegistry, global_registry, ExternalEntry, Recognized,
                       RecognitionError, PluginLoadError)

__all__ = [
    "AnchorEntry", "AnchorTable", "assign_anchors", "mark_synthesized", "synthesized_reason",
    "profile","Annotation","AnnotationEnum","Base","BaseP","Loc","Visitor","JsonConverter","json_converter",
    "Bind","BindSet","Field","FieldInOut","FieldKind","SignalDirection",
    "RandKind","FieldMetaKind","ClaimMode","Pool","PoolBind",
    "DataType","DataTypeInt","DataTypeUptr","DataTypeStruct","DataTypeClass","DataTypeAction","DataTypeComponent","DataTypeExtern","DataTypeBundle","ExternPin","BundleRole",
    "DomainRel","DomainSeverity","DomainDerivDecl","DataTypeDomainKind","DataTypeDomain",
    "DomainRef","DomainDecl","DomainAssoc","DomainDriver","DomainWaiver",
    "DomainPortName","DomainProvides","port_name_key",
    "ProtoDir","ProtocolRef","ProtocolApi","DataTypeProtocolHub","ProtocolConverter",
    "BundleProtocol","ApiEndpoint","ApiConnection","CfgPublisher","CfgConsumer","CfgConnection",
    "CfgListener",
    "ChannelEnd","ItemChannel",
    "ProcKind","ProcBlock","ExprInReset","PortCall","ApiImpl","ProcConst","SharedObject","SyncXingUse","SyncXingRecord",
    "Package","PackageImport","PackageConst","PackageType",
    "DataTypeExpr","DataTypeEnum","DataTypeString","DataTypeChandle","DataTypeFloat","DataTypeEntityRef",
    "DataTypeList","DataTypeArray","DataTypeMap","DataTypeSet",
    "DataTypeLock","DataTypeEvent","DataTypeMemory",
    "DataTypeAddressSpace","DataTypeAddrHandle","DataTypeProtocol","DataTypeRef","DataTypeMemberRef","TypeDef",
    "DataTypeGetIF","DataTypePutIF","DataTypeChannel","DataTypeTuple","DataTypeTupleReturn",
    "DataTypeClaimPool",
    "Function","Process","ProcessKind","FlowKind","AccessMode",
    # Template support
    "TemplateParamKind","TemplateParam","TemplateParamType","TemplateParamValue","TemplateParamEnum",
    "TemplateArg","TemplateArgType","TemplateArgValue","TemplateArgEnum",
    "DataTypeParameterized","DataTypeSpecialized",
    # Register support
    "DataTypeRegister","DataTypeRegisterGroup",
    # Interface-protocol types
    "IfProtocolProperties","IfProtocolType","CompletionType","QueueType",
    "SyncXingDir","DataTypeSyncXing",
    "Expr","BinOp","UnaryOp","BoolOp","CmpOp","AugOp","ExprBin","ExprRef","ExprConstant","int_literal_type",
    "TypeExprRefSelf","TypeExprRefSuper","TypeExprRefRoot","TypeExprRefTraversed","ExprRefField","ExprRefParam","ExprRefLocal","ExprRefUnresolved","ExprRefPackage",
    "ExprRefPy","ExprRefBottomUp","ExprUnary",
    "ExprBool","ExprCompare","ExprAttribute","ExprSlice","ExprSubscript","ExprCall","Keyword","ExprAwait",
    # PSS-specific expressions
    "ExprRange","ExprRangeList","ExprIn","ExprStructField","ExprStructLiteral",
    # Advanced expressions (Phase 3)
    "ExprCast","ExprStringMethod","ExprHierarchical","ExprHierarchicalElem",
    "ExprStaticRef","ExprCompileHas","ExprNull",
    # Interface-protocol expressions
    "CompletionAwaitExpr","QueueGetExpr",
    # zdc built-in typed IR nodes
    "ExprSext","ExprZext","ExprCbit","ExprSigned","ExprNew",
    "ExprConcat","ExprReplicate","ExprPartSelect",
    "Stmt","StmtExpr","StmtTargetCode","StmtAssign","StmtAnnAssign","StmtAugAssign","StmtReturn","StmtIf","StmtIfClause","StmtIfChain","StmtFor","StmtWhile",
    "StmtBreak","StmtContinue","StmtPass","StmtFork","StmtRaise","StmtAssert","StmtAssume","StmtCover","StmtUnique","StmtDefault","StmtDefaultDisable","StmtSoft","StmtDist","Alias","Arg","Arguments",
    # PSS-specific statements
    "StmtRepeat","StmtRepeatWhile","StmtForeach","StmtYield","StmtSuper","StmtRandomize",
    # Interface-protocol statements
    "SpawnStmt","SelectStmt","CompletionSetStmt","QueuePutStmt",
"ExprList","ExprTuple","ExprDict","ExprSet","Comprehension","ExprListComp","ExprDictComp",
"ExprSetComp","ExprGeneratorExp","ExprIfExp","ExprLambda","ExprNamedExpr",
"WithItem","StmtWith","StmtExceptHandler","StmtTry","TypeIgnore","Module",
"ExprJoinedStr","ExprFormattedValue","StmtMatch","StmtMatchCase","Pattern","PatternValue","PatternAs","PatternOr","PatternSequence",
"Context",
    # Activity IR nodes
    "JoinKind","JoinSpec",
    "ActivityStmt","ActivitySequenceBlock","ActivityParallel","ActivitySchedule","ActivityAtomic",
    "ActivityTraversal","ActivityAnonTraversal","ActivitySuper",
    "ActivityRepeat","ActivityDoWhile","ActivityWhileDo","ActivityForeach","ActivityReplicate",
    "SelectBranch","ActivitySelect",
    "ActivityIfElse","MatchCase","ActivityMatch",
    "ActivityConstraint","ActivityFieldDecl","ActivityBind","ActivitySchedulingConstraint",
    # M0 foundations
    "Provenance","DomainNode","Connection","Signal","Bundle","MethodInterface",
    "PortConnection","ModuleInstance","NetAssign","GenerateFor","GenerateIf",
    # Pipeline async IR
    "HazardOpKind","AccessDir",
    "IrPipeline","IrStage","IrHazardOp","IrIngressOp","IrEgressOp",
    "IrStall","IrBubble","IrInFlightSearch",
    # Structured constraint IR (D3)
    "Constraint","ConstraintExpr","ConstraintImplies","ConstraintIfElse",
    "ConstraintForeach","ConstraintUnique","ConstraintSoft","DistWeight",
    "ConstraintDist","ConstraintSolveBefore","ConstraintBlock",
    # Scenario Runtime IR (Layer-1 `scenario` dialect)
    "ScStmt","ScCoroutine","ScField","ScExecBlock",
    "ScSeq","ScPar","ScSelectBranch","ScSelect","ScLoop","ScAtomic",
    "ScIf","ScMatchCase","ScMatch",
    "ScInvoke","ScSpawn","ScJoin","ScWait","ScImport","ScImportDecl",
    "ScSolveVar","ScSolveArray","SolveStrategy","SolveInject","ScSolveProblem",
    "ScActionInst","ScComponentInst",
    "HarnessKind","SeedSource","ScRootAction","ScHarness","ScenarioModule",
    # Abstraction lowering interfaces
    "Lowerable","ElaboratableInterface","SVEmittableInterface",
    "SVAEmittableInterface","CSimEmittableInterface",
    "AbstractionFieldIR","LoweringRegistry","global_registry",
    "ExternalEntry","Recognized","RecognitionError","PluginLoadError",
    # Engine-neutral block signature
    "BlockSignature","ChannelSignature","DataPortSignature","signature_to_json","signature_from_json",
    "save_signature","load_signature",
]

# Important to place after all data-model classes have been imported
profile(__name__)

# Note: 'fe' module is only available in zuspec.ir.core, not the old zuspec.dataclasses.ir
# from . import fe

# R3: stable IR serialization boundary
from .serializer import IRSerializer
from .deserializer import IRDeserializer, IRDeserializeError
