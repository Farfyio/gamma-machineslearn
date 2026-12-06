
"""Logistic Regression model builder."""

from sklearn.linear_model import LogisticRegression


def logistic_regression_factory(**kwargs):
    """Create a Logistic Regression classifier."""
    return LogisticRegression(**kwargs)
