"""Typed errors raised by the public interface."""


class AirlineRMError(Exception):
    """Base class for all errors raised by this package."""


class ScenarioError(AirlineRMError, ValueError):
    """The scenario is malformed or violates a modelling assumption."""


class ScenarioMismatchError(AirlineRMError):
    """A table was built for a different scenario."""


class PolicyError(AirlineRMError):
    """A policy returned an offer that the simulator cannot honour."""
