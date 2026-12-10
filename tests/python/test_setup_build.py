import os
import runpy
from pathlib import Path
from unittest.mock import patch

import pytest
from setuptools import Distribution


ROOT = Path(__file__).resolve().parents[2]
with patch('setuptools.setup'):
    SETUP_NAMESPACE = runpy.run_path(str(ROOT / 'setup.py'))


def _build_calls(tmp_path, *, system, machine, environment):
    command_class = SETUP_NAMESPACE['CMakeBuild']
    extension_class = SETUP_NAMESPACE['CMakeExtension']
    distribution = Distribution({'name': 'CityFlow', 'version': '0.1'})
    command = command_class(distribution)
    command.initialize_options()
    command.build_temp = str(tmp_path)
    command.build_lib = str(tmp_path)
    command.finalize_options()

    calls = []
    with patch.dict(os.environ, environment, clear=True), \
            patch('platform.system', return_value=system), \
            patch('platform.machine', return_value=machine), \
            patch('subprocess.check_call',
                  side_effect=lambda args, **kwargs: calls.append(args)):
        command.build_extension(extension_class('cityflow', sourcedir=str(tmp_path)))
    return calls


@pytest.mark.parametrize('jobs', [3, 192])
def test_windows_ninja_honors_max_jobs_without_visual_studio_flags(tmp_path, jobs):
    configure_call, build_call = _build_calls(
        tmp_path,
        system='Windows',
        machine='AMD64',
        environment={'CMAKE_GENERATOR': 'Ninja', 'MAX_JOBS': str(jobs)},
    )

    assert '-A' not in configure_call
    assert '/m' not in build_call
    assert build_call[-2:] == ['--parallel', str(jobs)]


def test_windows_uses_native_parallelism_when_max_jobs_is_unset(tmp_path):
    _, build_call = _build_calls(
        tmp_path,
        system='Windows',
        machine='AMD64',
        environment={'CMAKE_GENERATOR': 'Ninja'},
    )

    assert build_call[-1] == '--parallel'


def test_windows_rejects_non_positive_max_jobs(tmp_path):
    command_class = SETUP_NAMESPACE['CMakeBuild']
    extension_class = SETUP_NAMESPACE['CMakeExtension']
    distribution = Distribution({'name': 'CityFlow', 'version': '0.1'})
    command = command_class(distribution)
    command.initialize_options()
    command.build_temp = str(tmp_path)
    command.build_lib = str(tmp_path)
    command.finalize_options()

    with patch.dict(os.environ, {'MAX_JOBS': '0'}, clear=True), \
            patch('platform.system', return_value='Windows'):
        with pytest.raises(RuntimeError, match='MAX_JOBS must be a positive integer'):
            command.build_extension(extension_class('cityflow', sourcedir=str(tmp_path)))
