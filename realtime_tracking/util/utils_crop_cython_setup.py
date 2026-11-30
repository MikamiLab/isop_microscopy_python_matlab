# setup.py
# from distutils.core import setup
from setuptools import setup
from Cython.Build import cythonize
import numpy as np

setup(
    ext_modules = cythonize("utils_crop_cython_v2.pyx"),
    include_dirs=[np.get_include()]
)
