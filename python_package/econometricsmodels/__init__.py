"""Top-level package for `econometricsmodels`, a programmatic Python API
for econometric analysis.

Exposes a Python API that accepts polars DataFrames, as a thin wrapper
around the native extension (`econometricsmodels._lib`) built by
`engine_pybind`.
"""

from __future__ import annotations

from ._lib import ComputationError, ValidationError
from .causal.did import DID, DIDOptions, DIDResults
from .diagnostics import (
    BreuschGodfreyTestResult,
    BreuschPaganTestResult,
    ChiSquareFResult,
    CraggDonaldResult,
    CStatisticResult,
    CutpointIdentificationResult,
    DiagnosticResult,
    DurbinWatsonTestResult,
    EffectiveFResult,
    JarqueBeraTestResult,
    KleibergenPaapResult,
    PreTrendTestResult,
    ResetTestResult,
    WhiteTestResult,
)
from .error_codes import ErrorCode
from .iv.iv import IV, IVOptions, IVResults
from .linear.ols import OLS, OLSOptions, OLSResults
from .linear.wls import WLS, WLSOptions, WLSResults
from .nonlinear.heckman import Heckman, HeckmanOptions, HeckmanResults
from .nonlinear.logit import Logit, LogitOptions, LogitResults
from .nonlinear.multinomial_logit import (
    MultinomialLogit,
    MultinomialLogitOptions,
    MultinomialLogitResults,
)
from .nonlinear.ordered_logit import (
    OrderedLogit,
    OrderedLogitOptions,
    OrderedLogitResults,
)
from .nonlinear.ordered_probit import (
    OrderedProbit,
    OrderedProbitOptions,
    OrderedProbitResults,
)
from .nonlinear.probit import Probit, ProbitOptions, ProbitResults
from .nonlinear.tobit import Tobit, TobitOptions, TobitResults
from .panel.fe import FE, FEOptions, FEResults
from .panel.fe_iv import FEIV, FEIVOptions, FEIVResults
from .panel.re import RE, REOptions, REResults

__all__ = [
    "DID",
    "FE",
    "FEIV",
    "IV",
    "OLS",
    "RE",
    "WLS",
    "BreuschGodfreyTestResult",
    "BreuschPaganTestResult",
    "CStatisticResult",
    "ChiSquareFResult",
    "ComputationError",
    "CraggDonaldResult",
    "CutpointIdentificationResult",
    "DIDOptions",
    "DIDResults",
    "DiagnosticResult",
    "DurbinWatsonTestResult",
    "EffectiveFResult",
    "ErrorCode",
    "FEIVOptions",
    "FEIVResults",
    "FEOptions",
    "FEResults",
    "Heckman",
    "HeckmanOptions",
    "HeckmanResults",
    "IVOptions",
    "IVResults",
    "JarqueBeraTestResult",
    "KleibergenPaapResult",
    "Logit",
    "LogitOptions",
    "LogitResults",
    "MultinomialLogit",
    "MultinomialLogitOptions",
    "MultinomialLogitResults",
    "OLSOptions",
    "OLSResults",
    "OrderedLogit",
    "OrderedLogitOptions",
    "OrderedLogitResults",
    "OrderedProbit",
    "OrderedProbitOptions",
    "OrderedProbitResults",
    "PreTrendTestResult",
    "Probit",
    "ProbitOptions",
    "ProbitResults",
    "REOptions",
    "REResults",
    "ResetTestResult",
    "Tobit",
    "TobitOptions",
    "TobitResults",
    "ValidationError",
    "WLSOptions",
    "WLSResults",
    "WhiteTestResult",
]

__version__ = "0.11.0"
