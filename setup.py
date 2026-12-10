import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


def _version_tuple(value):
    """Convert a dotted version string into a comparable integer tuple."""
    return tuple(int(part) for part in re.findall(r'\d+', value))


def _parse_cmake_version(raw_bytes):
    """Extract a version tuple from `cmake --version` output."""
    match = re.search(
        rb'version\s*([0-9]+(?:\.[0-9]+)+)',
        raw_bytes,
        re.IGNORECASE,
    )
    return _version_tuple(match.group(1).decode()) if match else (0,)


class CMakeExtension(Extension):
    """A setuptools Extension whose build is delegated to CMake."""

    def __init__(self, name, sourcedir='', target='cityflow'):
        super().__init__(name, sources=[])
        self.sourcedir = os.path.abspath(sourcedir or '.')
        self.target = target


class CMakeBuild(build_ext):
    def run(self):
        cmake = shutil.which('cmake')
        if cmake is None:
            raise RuntimeError(
                'CMake must be installed to build the following extensions: '
                + ', '.join(ext.name for ext in self.extensions)
            )

        try:
            output = subprocess.check_output(
                [cmake, '--version'],
                stderr=subprocess.STDOUT,
            )
        except subprocess.CalledProcessError as error:
            raise RuntimeError('Could not determine the CMake version.') from error

        cmake_version = _parse_cmake_version(output)
        minimum = (3, 12, 0) if platform.system() == 'Windows' else (3, 5, 0)
        if cmake_version < minimum:
            raise RuntimeError(
                'CMake >= {} is required (found {}).'.format(
                    '.'.join(map(str, minimum)),
                    '.'.join(map(str, cmake_version)),
                )
            )

        for ext in self.extensions:
            self.build_extension(ext)

    def build_extension(self, ext):
        ext_fullpath = Path(self.get_ext_fullpath(ext.name)).resolve()
        extdir = ext_fullpath.parent
        extdir.mkdir(parents=True, exist_ok=True)

        cmake_args = [
            f'-DCMAKE_LIBRARY_OUTPUT_DIRECTORY={extdir}',
            f'-DPYTHON_EXECUTABLE={sys.executable}',
            f'-DPython_EXECUTABLE={sys.executable}',
            f'-DVERSION={self.distribution.get_version()}',
            '-DCMAKE_EXPORT_COMPILE_COMMANDS=ON',
        ]

        cfg = os.environ.get(
            'CMAKE_BUILD_TYPE',
            'Debug' if self.debug else 'Release',
        )
        build_args = ['--config', cfg]
        jobs = os.environ.get('MAX_JOBS') or getattr(self, 'parallel', None)
        if jobs:
            try:
                jobs = int(jobs)
            except (TypeError, ValueError) as error:
                raise RuntimeError('MAX_JOBS must be a positive integer.') from error
            if jobs < 1:
                raise RuntimeError('MAX_JOBS must be a positive integer.')

        if platform.system() == 'Windows':
            cmake_args.append(
                f'-DCMAKE_LIBRARY_OUTPUT_DIRECTORY_{cfg.upper()}={extdir}'
            )

            generator = os.environ.get('CMAKE_GENERATOR')
            if generator is None or generator.startswith('Visual Studio'):
                if not os.environ.get('CMAKE_GENERATOR_PLATFORM'):
                    architectures = {
                        'amd64': 'x64',
                        'x86_64': 'x64',
                        'x86': 'Win32',
                        'i386': 'Win32',
                        'i686': 'Win32',
                        'arm64': 'ARM64',
                        'aarch64': 'ARM64',
                        'arm': 'ARM',
                        'armv7l': 'ARM',
                    }
                    architecture = architectures.get(platform.machine().lower())
                    if architecture:
                        cmake_args += ['-A', architecture]

            build_args += ['--parallel']
            if jobs:
                build_args.append(str(jobs))
        else:
            cmake_args += [f'-DCMAKE_BUILD_TYPE={cfg}']

            if jobs:
                build_args += ['--', f'-j{jobs}']

        build_temp = Path(self.build_temp) / ext.name.replace('.', '-')
        build_temp.mkdir(parents=True, exist_ok=True)

        env = os.environ.copy()

        try:
            subprocess.check_call(
                ['cmake', ext.sourcedir] + cmake_args,
                cwd=str(build_temp),
                env=env,
            )
            subprocess.check_call(
                ['cmake', '--build', '.', '--target', ext.target] + build_args,
                cwd=str(build_temp),
                env=env,
            )
        except subprocess.CalledProcessError as error:
            raise RuntimeError(
                f"CMake build of '{ext.name}' failed (exit {error.returncode}). "
                f'See {build_temp} for the full log.'
            ) from error


setup(
    ext_modules=[CMakeExtension('cityflow')],
    cmdclass={'build_ext': CMakeBuild},
    zip_safe=False,
)
