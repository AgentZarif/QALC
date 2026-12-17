"""Python interface to the Superatom spherical hard-wall TI toolkit."""
from .api import (
    TIModel,
    argument_principle_study,
    __version__,
    compare_sector_family,
    compare_spectra,
    convergence_study,
    determinant_residual,
    finite_difference_levels,
    finite_difference_eigensystem,
    scan_energy_levels,
    scan_zero_mode_family,
    scan_zero_modes,
    resolution_stability_study,
    signed_determinant_residual,
    validate_sign_change_bracket,
    scan_sign_change_candidates,
    validate_installation,
)

__all__ = [
    "TIModel",
    "argument_principle_study",
    "__version__",
    "compare_sector_family",
    "compare_spectra",
    "convergence_study",
    "determinant_residual",
    "finite_difference_levels",
    "finite_difference_eigensystem",
    "scan_energy_levels",
    "scan_zero_mode_family",
    "scan_zero_modes",
    "resolution_stability_study",
    "signed_determinant_residual",
    "validate_sign_change_bracket",
    "scan_sign_change_candidates",
    "validate_installation",
]

from .workflow import (
    RESULT_SCHEMA,
    RESULT_SCHEMA_VERSION,
    WorkflowConfigError,
    execute_config,
)

__all__ += [
    "RESULT_SCHEMA",
    "RESULT_SCHEMA_VERSION",
    "WorkflowConfigError",
    "execute_config",
]
