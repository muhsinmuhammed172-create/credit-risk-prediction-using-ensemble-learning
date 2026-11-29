"""
Credit Risk Assessment with Ensemble Learning, Swarm Intelligence, and Soft Computing.
MCA Final Year Project — Public API.
"""

from .preprocessing import (
    CreditDataPreprocessor,
    ANFIS_FEATURE_NAMES,
    ANFIS_FEATURE_NAMES_4,
    ANFIS_FEATURE_NAMES_6,
    SAVINGS_ORDINAL_MAP,
    ACCOUNT_ORDINAL_MAP,
    CREDIT_HIST_ORDINAL_MAP,
)
from .ensemble import BaseModelsTrainer, WeightedEnsembleClassifier, compute_metrics
from .aco_optimizer import ACOOptimizer, GridSearchACOBaseline, Ant, Colony
from .qp_optimizer import QPWeightOptimizer, SmoothFitnessOptimizer, evaluate_fitness_qp
from .anfis_system import (
    ANFIS,
    GaussianMembershipFunction,
    RuleBase,
    ANFISForwardPass,
    LeastSquaresSolver,
    ANFISBackwardPass,
)
from .visualization import (
    plot_model_comparison,
    plot_confusion_matrices,
    plot_aco_convergence,
    plot_anfis_training,
    plot_anfis_membership_functions,
    plot_weight_comparison,
    plot_roc_curves,
    plot_dashboard,
)

__all__ = [
    # Preprocessing
    "CreditDataPreprocessor",
    "ANFIS_FEATURE_NAMES",
    "SAVINGS_ORDINAL_MAP",
    # Ensemble / Base Models
    "BaseModelsTrainer",
    "WeightedEnsembleClassifier",
    "compute_metrics",
    # Swarm Intelligence
    "ACOOptimizer",
    "GridSearchACOBaseline",
    "Ant",
    "Colony",
    # Mathematical Optimization (QP)
    "QPWeightOptimizer",
    "SmoothFitnessOptimizer",
    "evaluate_fitness_qp",
    # Soft Computing (ANFIS)
    "ANFIS",
    "GaussianMembershipFunction",
    "RuleBase",
    "ANFISForwardPass",
    "LeastSquaresSolver",
    "ANFISBackwardPass",
    # Visualization
    "plot_model_comparison",
    "plot_confusion_matrices",
    "plot_aco_convergence",
    "plot_anfis_training",
    "plot_anfis_membership_functions",
    "plot_weight_comparison",
    "plot_roc_curves",
    "plot_dashboard",
]
