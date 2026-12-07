"""Basanos: verification budgets and fragility for paired comparisons of frozen prediction rules.

Reference implementation of the methods evaluated in Jamil, "How many outcomes must be checked to trust a
small improvement?" (preregistered at osf.io/qgrvm).
"""
from .core import EPS, Certificate, PairedBrier
from .budgets import (apriori_budget, disagreement_concentration, first_resolution, hindsight_budget,
                      replay_certificate, replay_certificate_many)
from .fragility import (assay_difference_check, error_widened_bounds, fragility_count, linear_conversion,
                        multiplicative_shift, prevalence_restricted_bounds, relabel)
from .stattests import WeightedTest, replay_weighted_test, uniform_test_budgets

__version__ = "0.1.0"
__all__ = ["PairedBrier", "Certificate", "EPS", "first_resolution", "replay_certificate", "replay_certificate_many",
           "hindsight_budget", "apriori_budget", "disagreement_concentration", "fragility_count",
           "error_widened_bounds", "relabel", "multiplicative_shift", "linear_conversion", "assay_difference_check",
           "prevalence_restricted_bounds", "uniform_test_budgets", "WeightedTest", "replay_weighted_test"]
