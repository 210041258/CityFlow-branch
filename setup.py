import os
import re
import sys
import platform
import subprocess
from pathlib import Path

from setuptools import setup, Extension
from setuptools.command.build_ext import build_ext

def _version_tuple(s):
    """Convert 'X.Y.Z' (or 'X.Y.Z-rc1') into a comparable tuple.

    Example: '3.21.0' -> (3, 21, 0)
             '3.21.0-rc1' -> (3, 21, 0, 'rc1')
    """
    return tuple(int(p) if p.isdigit() else p for p in re.split(r'[._\-]', s))
def _parse_cmake_version(raw_bytes):
    """Extract a version tuple from `cmake --version` output."""
    m = re.search(rb'version\s*([\d.]+)', raw_bytes)
    return _version_tuple(m.group(1).decode()) if m else (0,)



class CMakeExtension(Extension):
    """A setuptools Extension whose build is delegated to CMake."""
    def __init__(self, name, sourcedir='', target='cityflow'):
        Extension.__init__(self, name, sources=[])
        self.sourcedir = os.path.abspath(sourcedir or '.')
        self.target    = target


class CMakeBuild(build_ext):
    def run(self):
        try:
            out = subprocess.check_output(
                ['cmake', '--version'],
                stderr=subprocess.STDOUT,
            )
        except (OSError, subprocess.CalledProcessError):
            raise RuntimeError(
                "CMake must be installed to build the following extensions: "
                + ", ".join(e.name for e in self.extensions)
            )

        cmake_version = _parse_cmake_version(out)
        min_required  = (3, 12, 0) if platform.system() == "Windows" else (3, 5, 0)
        if cmake_version < min_required:
            raise RuntimeError(
                "CMake >= {} is required (found {}).".format(
                    '.'.join(map(str, min_required)),
                    '.'.join(map(str, cmake_version)),
                )
            )

        for ext in self.extensions:
            self.build_extension(ext)

    def build_extension(self, ext):
        ext_fullpath = Path(self.get_ext_fullpath(ext.name)).resolve()
        extdir       = ext_fullpath.parent


        cmake_args = [
            f'-DCMAKE_LIBRARY_OUTPUT_DIRECTORY={extdir}',
            f'-DPYTHON_EXECUTABLE={sys.executable}',
            f'-DVERSION={self.distribution.get_version()}',
            '-DCMAKE_EXPORT_COMPILE_COMMANDS=ON',
        ]

        cfg = os.environ.get('CMAKE_BUILD_TYPE',
                             'Debug' if self.debug else 'Release')
        build_args = ['--config', cfg]

        if platform.system() == "Windows":
            cmake_args.append(f'-DCMAKE_LIBRARY_OUTPUT_DIRECTORY_{cfg.upper()}={extdir}')

            machine = platform.machine().lower()
            if machine in ('amd64', 'x86_64'):
                cmake_args += ['-A', 'x64']
            elif machine in ('arm64', 'aarch64'):
                cmake_args += ['-A', 'ARM64']

            build_args += ['--', '/m']
        else:
            cmake_args += [f'-DCMAKE_BUILD_TYPE={cfg}']

            jobs = os.environ.get('MAX_JOBS') or getattr(self, 'parallel', None)
            if jobs:
                build_args += ['--', f'-j{jobs}']

        build_temp = Path(self.build_temp)
        build_temp.mkdir(parents=True, exist_ok=True)

        env = os.environ.copy()

        try:
            subprocess.check_call(
                ['cmake', ext.sourcedir] + cmake_args,
                cwd=str(build_temp), env=env,
            )
            subprocess.check_call(
                ['cmake', '--build', '.', '--target', ext.target] + build_args,
                cwd=str(build_temp), env=env,
            )
        except subprocess.CalledProcessError as e:
            raise RuntimeError(
                f"CMake build of '{ext.name}' failed (exit {e.returncode}). "
                f"See {build_temp} for the full log."
            ) from e



here = Path(__file__).parent.resolve()
long_description = ''
for name in ('README.md', 'README.rst', 'README.txt', 'README'):
    p = here / name
    if p.exists():
        long_description = p.read_text(encoding='utf-8')
        break


setup(
    name                 = 'CityFlow',
    version              = '0.1',
    author               = 'Huichu Zhang',
    author_email         = 'zhc@apex.sjtu.edu.cn',
    description          = ('CityFlow: A Multi-Agent Reinforcement Learning '
                            'Environment for Large Scale City Traffic Scenario'),
    long_description     = long_description,
    long_description_content_type = 'text/markdown',
    url                  = 'https://github.com/cityflow-project/CityFlow',
    license              = 'Apache-2.0',
    python_requires      = '>=3.7',
    install_requires     = [],
    ext_modules          = [CMakeExtension('cityflow')],
    cmdclass             = dict(build_ext=CMakeBuild),
    zip_safe             = False,
    classifiers          = [
        'Programming Language :: Python :: 3',
        'Programming Language :: Python :: 3 :: Only',
        'Programming Language :: C++',
        'Operating System :: POSIX :: Linux',
        'Operating System :: MacOS',
        'Operating System :: Microsoft :: Windows',
        'Intended Audience :: Science/Research',
        'Topic :: Scientific/Engineering :: Artificial Intelligence',
    ],
    extras_require       = {
        'dev': ['pytest', 'numpy', 'pandas'],
    },
)
