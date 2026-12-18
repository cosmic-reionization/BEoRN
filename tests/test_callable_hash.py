"""Hashes of callable parameters (solver.clumping_model, solver.mfp_model; issues #60, #61).

The cache keys must change whenever the function does. Hashing the source code is not enough:
closures with different parameters, or lambdas on one line, share their source.
"""
import sys
import types

# Optional dependency stub: importing beorn may pull in the pylians backend.
if "MAS_library" not in sys.modules:
    sys.modules["MAS_library"] = types.SimpleNamespace(MASL=None)

import numpy as np
import pytest

from beorn.structs.parameters import Parameters, callable_fingerprint, callable_to_str, to_dict

HASHES = ['profiles_hash', 'profiles_fstar_hash', 'beorn_hash', 'unique_hash']


def _params(**solver_overrides):
    params = Parameters()
    for key, value in solver_overrides.items():
        setattr(params.solver, key, value)
    return params


def _make_clumping(C0):
    return lambda z: C0 * ((1 + z) / 6) ** -1.1


def _make_mfp(L0):
    return lambda z: L0 * ((1 + z) / 7) ** -5


def _hashes(params):
    return {name: getattr(params, name)() for name in HASHES if hasattr(params, name)}


@pytest.mark.parametrize("field, make", [('clumping_model', _make_clumping), ('mfp_model', _make_mfp)])
def test_closures_with_different_parameters_do_not_collide(field, make):
    a, b = _hashes(_params(**{field: make(2.0)})), _hashes(_params(**{field: make(5.0)}))
    assert a and all(a[name] != b[name] for name in a)


@pytest.mark.parametrize("field", ['clumping_model', 'mfp_model'])
def test_lambdas_on_one_line_do_not_collide(field):
    funcs = [lambda z: 2.0 + 0 * z, lambda z: 3.0 + 0 * z]
    a, b = (_hashes(_params(**{field: f})) for f in funcs)
    assert all(a[name] != b[name] for name in a)


@pytest.mark.parametrize("field, make", [('clumping_model', _make_clumping), ('mfp_model', _make_mfp)])
def test_same_function_gives_same_profile_hash(field, make):
    # profile hashes depend only on the values, so equal functions share cached profiles
    assert _params(**{field: make(3.0)}).profiles_hash() == _params(**{field: make(3.0)}).profiles_hash()
    assert _params(**{field: make(3.0)}).beorn_hash() == _params(**{field: make(3.0)}).beorn_hash()


def test_scalar_only_and_callable_objects_are_hashed():
    def scalar_only(z):
        if not np.isscalar(z):
            raise TypeError('scalars only')
        return 1.0 + z

    vec = np.vectorize(lambda z: 1.0 + z)
    assert callable_fingerprint(scalar_only) == callable_fingerprint(vec)
    assert '<numpy.vectorize>' in callable_to_str(vec)
    for name in HASHES:
        if hasattr(Parameters, name):
            getattr(_params(clumping_model=vec), name)()


def test_failing_points_enter_as_nan():
    def log_model(z):
        return np.log(z)     # -inf at z = 0, finite elsewhere

    def raises_at_zero(z):
        if np.any(np.asarray(z) == 0):
            raise ZeroDivisionError
        return 1.0 / np.asarray(z)

    assert callable_fingerprint(log_model) != callable_fingerprint(lambda z: np.log(z + 1))
    callable_fingerprint(raises_at_zero)  # must not raise


def test_to_dict_keeps_source_and_values():
    entry = to_dict(_params(clumping_model=_make_clumping(2.0)).solver)['clumping_model']
    assert 'C0 * ((1 + z) / 6) ** -1.1' in entry
    assert entry.endswith(callable_fingerprint(_make_clumping(2.0)))
