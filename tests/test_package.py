from importlib.metadata import version

import airline_rm


def test_version_matches_package_metadata() -> None:
    assert version("airline-rm") == airline_rm.__version__
