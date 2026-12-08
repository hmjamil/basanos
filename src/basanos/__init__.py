"""Basanos: verification budgets and fragility for paired comparisons of frozen prediction rules.

Reference implementation of the methods evaluated in Jamil, Uddin and Ghose, "Checking where models disagree:
verification budgets and fragility of small gains in laboratory prediction" (preregistered at osf.io/qgrvm).
"""
from .core import EPS, Certificate, PairedBrier
from .budgets import (apriori_budget, certificate_cost, cost_aware_order, disagreement_concentration,
                      first_resolution, hindsight_budget, replay_certificate, replay_certificate_many)
from .fragility import (assay_difference_check, error_widened_bounds, fragility_count, linear_conversion,
                        multiplicative_shift, prevalence_restricted_bounds, relabel,
                        constrained_fragility)
from .stattests import (WeightedTest, predicted_variance_weights, replay_weighted_test, uniform_test_budgets,
                        unit_rise, weighted_wor_test)

__version__ = "0.3.2"
__all__ = ["PairedBrier", "Certificate", "EPS", "first_resolution", "replay_certificate", "replay_certificate_many",
           "hindsight_budget", "apriori_budget", "disagreement_concentration", "fragility_count",
           "error_widened_bounds", "relabel", "multiplicative_shift", "linear_conversion", "assay_difference_check",
           "prevalence_restricted_bounds", "uniform_test_budgets", "WeightedTest", "replay_weighted_test", "weighted_wor_test",
           "predicted_variance_weights", "unit_rise", "certificate_cost", "cost_aware_order",
           "constrained_fragility"]
