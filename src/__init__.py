"""
Shared utilities for the fraud detection notebooks.
"""

from .data_loader import load_data
from .splits import get_train_test_split, RANDOM_STATE, TEST_SIZE
from .baselines import MajorityClassBaseline, RandomGuessBaseline, AmountThresholdBaseline
from .metrics import (
    evaluate_classifier,
    print_evaluation_report,
    plot_confusion_matrix,
    plot_class_distribution,
    plot_metrics_comparison,
    cost_weighted_score,
    create_metrics_summary_table,
    FIGURES_DIR
)

__all__ = [
    'load_data',
    'get_train_test_split',
    'RANDOM_STATE',
    'TEST_SIZE',
    'MajorityClassBaseline',
    'RandomGuessBaseline', 
    'AmountThresholdBaseline',
    'evaluate_classifier',
    'print_evaluation_report',
    'plot_confusion_matrix',
    'plot_class_distribution',
    'plot_metrics_comparison',
    'cost_weighted_score',
    'create_metrics_summary_table',
    'FIGURES_DIR'
]