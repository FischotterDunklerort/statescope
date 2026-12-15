"""Select reviewed sklearn observers without enumerating the whole library."""

import functools
import inspect
import sys


def registered_candidates():
    """Return the reviewed receivers that can supplement the fixed hook list."""
    import sklearn
    from .component_registry import builtin_specs, extension_specs

    specs = (*builtin_specs(), *extension_specs())
    candidates = [cls for spec in specs if spec.library_version == sklearn.__version__
                  for cls in spec.classes]
    if sklearn.__version__ == "1.8.0":
        from sklearn.decomposition import IncrementalPCA
        from sklearn.feature_extraction.text import HashingVectorizer
        from sklearn.linear_model import (ElasticNet, GammaRegressor, HuberRegressor, Lasso,
                                          MultiTaskElasticNet, MultiTaskLasso, PassiveAggressiveClassifier,
                                          PassiveAggressiveRegressor, Perceptron, PoissonRegressor,
                                          SGDOneClassSVM, TweedieRegressor)
        from sklearn.naive_bayes import BernoulliNB, CategoricalNB, ComplementNB, MultinomialNB
        from sklearn.neural_network import MLPRegressor
        from sklearn.preprocessing import MaxAbsScaler

        # Its exact-class native stateless contract validates each transform independently.
        candidates.extend([HashingVectorizer, IncrementalPCA, ElasticNet, GammaRegressor, HuberRegressor, Lasso,
                           MultiTaskElasticNet, MultiTaskLasso, PassiveAggressiveClassifier,
                           PassiveAggressiveRegressor, Perceptron, PoissonRegressor, SGDOneClassSVM,
                           TweedieRegressor, BernoulliNB, CategoricalNB, ComplementNB, MultinomialNB,
                           MLPRegressor, MaxAbsScaler])
    return sorted(set(candidates), key=lambda cls: cls.__name__)


def guard_uncovered_calls(capture):
    """Report ordinary sklearn receiver calls without registered evidence hooks."""
    from sklearn.base import BaseEstimator, TransformerMixin
    from sklearn.feature_extraction import FeatureHasher
    from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer, TfidfVectorizer
    from .stateless_transforms import configuration as reviewed_hashing_configuration
    import sklearn
    from sklearn.linear_model._logistic import _logistic_regression_path
    from sklearn.metrics import _classification
    from sklearn.preprocessing import LabelEncoder
    from sklearn.utils.class_weight import compute_class_weight
    from .capture import _INHERITED_ATTRIBUTE
    from .state_lineage import observed_identity_transformer

    methods = {"fit", "partial_fit", "fit_transform", "fit_predict", "transform"}
    original = BaseEstimator.__getattribute__
    restore = vars(BaseEstimator).get("__getattribute__", _INHERITED_ATTRIBUTE)
    mixin = inspect.unwrap(TransformerMixin.fit_transform)
    # The outer TF-IDF contract observes the inner transformer as owned state.
    # Capture the native caller codes before installing this receiver guard.
    tfidf_callers = {inspect.unwrap(getattr(TfidfVectorizer, method)).__code__
                     for method in ("fit", "fit_transform", "transform")}
    hashing_code = inspect.unwrap(HashingVectorizer.transform).__code__
    reporting_callers = {inspect.unwrap(getattr(_classification, name)).__code__
                         for name in ("multilabel_confusion_matrix", "matthews_corrcoef", "hinge_loss")
                         } if sklearn.__version__ == "1.8.0" else set()
    fit_local_callers = {inspect.unwrap(fn).__code__ for fn in (_logistic_regression_path, compute_class_weight)}
    capture._unsupported_context_operations = []

    def guarded(receiver, name):
        value = original(receiver, name)
        if name not in methods or not callable(value):
            return value
        function = getattr(value, "__func__", value)
        if function in capture._registered_hooks:
            return value
        if name == "fit_transform" and inspect.unwrap(function) is mixin:
            return value  # TransformerMixin delegates to the guarded fit and transform.
        if type(receiver) is LabelEncoder:
            if name in {"fit", "fit_transform"}:
                return value  # Existing CoverageGuard classifies these fits.
            caller = sys._getframe(1)
            if caller.f_code in reporting_callers and any(
                caller.f_locals.get(variable) is receiver for variable in ("le", "lb")
            ):
                return value
            # These encoders map labels within an observed fit. The native
            # functions return coefficients or weights, never the encoder.
            if (sklearn.__version__ == "1.8.0" and caller.f_code in fit_local_callers
                and caller.f_locals.get("le") is receiver and any(capture._fit_depth.values())):
                return value
        if type(receiver) is FeatureHasher and name == "transform":
            caller = sys._getframe(1)
            if caller.f_code is hashing_code and reviewed_hashing_configuration(caller.f_locals.get("self")) is not None:
                # This native implementation constructs and consumes a local FeatureHasher.
                # The enclosing reviewed transform still must verify its input and output.
                return value
        if type(receiver) is TfidfTransformer and sys._getframe(1).f_code in tfidf_callers:
            return value
        if type(receiver).__name__ == "FunctionTransformer" and observed_identity_transformer(receiver):
            return value

        @functools.wraps(value)
        def report_uncovered(*args, **kwargs):
            cls = type(receiver)
            members = capture._known_members(args[0]) if args else None
            caller = sys._getframe(1)
            capture._unsupported_context_operations.append({
                "operation": f"{cls.__module__}.{cls.__qualname__}.{name}",
                "object_id": hex(id(receiver)),
                "input_member_count": len(members) if members is not None else None,
                "scope": "registered-only discovery has no observation hook for this call",
                "caller": caller.f_globals.get("__name__", "") + "." + caller.f_code.co_name,
            })
            return value(*args, **kwargs)

        return report_uncovered

    BaseEstimator.__getattribute__ = guarded
    capture._patches.append((BaseEstimator, "__getattribute__", restore))
