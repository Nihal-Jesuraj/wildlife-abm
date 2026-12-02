import warnings

import pytest

from wildlife import Params, ParkModel


@pytest.fixture(autouse=True)
def _warnings_as_errors():
    # M0 acceptance: the API smoke test passes with warnings as errors.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        yield


def make(seed=0, check=False, **kw):
    return ParkModel(Params(**kw), seed=seed, check=check)
