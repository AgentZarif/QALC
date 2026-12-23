"""Unified engine registry, typed artifacts, and experiment dispatch for QALC."""

from .artifacts import (
    ARTIFACT_SCHEMA,
    ARTIFACT_SCHEMA_VERSION,
    ARTIFACT_TYPES,
    ArtifactValidationError,
    artifact_sha256,
    create_artifact,
    extract_superatom_radial_eigensystem,
    extract_furqan_pde_run_diagnostics,
    extract_qalc_core_validation_report,
    extract_qalc_core_wavefunction_state,
    extract_qalc_core_hamiltonian_matrix,
    diagonalize_hermitian_hamiltonian_artifact,
    validate_artifact,
)
from .artifact_store import ArtifactStore, ArtifactStoreError
from .ingestion import (
    ArtifactIngestionError,
    INGESTION_SCHEMA,
    INGESTION_SCHEMA_VERSION,
    ingest_experiment_artifacts,
)
from .project import PROJECT_SCHEMA, PROJECT_SCHEMA_VERSION, ProjectError, ProjectWorkspace
from .registry import EngineError, get_engine_info, list_engines
from .research_workflow import (
    WORKFLOW_SCHEMA,
    WORKFLOW_SCHEMA_VERSION,
    WORKFLOW_RESULT_SCHEMA,
    WORKFLOW_RESULT_SCHEMA_VERSION,
    run_research_workflow,
)
from .runner import run_engine, superatom_dependencies_available, superatom_dependency_status
from .furqan_adapter import furqan_runtime_status, validate_furqan_configuration
from .superatom_adapter import superatom_resource_policy, validate_superatom_workload
from .workflow import run_experiment

__all__ = [
    "ARTIFACT_SCHEMA",
    "ARTIFACT_SCHEMA_VERSION",
    "ARTIFACT_TYPES",
    "ArtifactValidationError",
    "ArtifactStore",
    "ArtifactStoreError",
    "ArtifactIngestionError",
    "PROJECT_SCHEMA",
    "PROJECT_SCHEMA_VERSION",
    "ProjectError",
    "ProjectWorkspace",
    "INGESTION_SCHEMA",
    "INGESTION_SCHEMA_VERSION",
    "ingest_experiment_artifacts",
    "EngineError",
    "artifact_sha256",
    "create_artifact",
    "extract_superatom_radial_eigensystem",
    "extract_furqan_pde_run_diagnostics",
    "extract_qalc_core_validation_report",
    "extract_qalc_core_wavefunction_state",
    "extract_qalc_core_hamiltonian_matrix",
    "diagonalize_hermitian_hamiltonian_artifact",
    "get_engine_info",
    "list_engines",
    "run_engine",
    "run_experiment",
    "WORKFLOW_SCHEMA",
    "WORKFLOW_SCHEMA_VERSION",
    "WORKFLOW_RESULT_SCHEMA",
    "WORKFLOW_RESULT_SCHEMA_VERSION",
    "run_research_workflow",
    "superatom_dependencies_available",
    "superatom_dependency_status",
    "furqan_runtime_status",
    "validate_furqan_configuration",
    "superatom_resource_policy",
    "validate_superatom_workload",
    "validate_artifact",
]
