"""Product Consistency Video Harness (>=99.0% Closed-Loop Video Consistency)."""

from consistency_harness.config import (
    BudgetExceededError,
    BudgetGuardConfig,
    HarnessConfig,
    HarnessPaths,
    LiveApiDisabledError,
)
from consistency_harness.methodology import (
    MethodologyRule,
    MethodologyStore,
    StrategyRecommendation,
    get_rules_for_phase,
    load_methodology,
    recommend_strategy,
)
from consistency_harness.models import (
    AuditReport,
    CandidateRecord,
    Defect,
    IterationState,
    ProductBible,
    RepairAction,
    RepairRecord,
    ShotIterationState,
    ShotPlan,
    ShotRunState,
    ShotSpec,
)
from consistency_harness.schema_utils import (
    SchemaValidationError,
    dump_validated_json,
    load_schema,
    validate_instance,
    validate_json_file,
    validate_model,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "BudgetExceededError",
    "BudgetGuardConfig",
    "HarnessConfig",
    "HarnessPaths",
    "LiveApiDisabledError",
    "MethodologyRule",
    "MethodologyStore",
    "StrategyRecommendation",
    "get_rules_for_phase",
    "load_methodology",
    "recommend_strategy",
    "AuditReport",
    "CandidateRecord",
    "Defect",
    "IterationState",
    "ProductBible",
    "RepairAction",
    "RepairRecord",
    "ShotIterationState",
    "ShotPlan",
    "ShotRunState",
    "ShotSpec",
    "SchemaValidationError",
    "dump_validated_json",
    "load_schema",
    "validate_instance",
    "validate_json_file",
    "validate_model",
]
