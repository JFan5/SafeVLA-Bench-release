"""Evaluation runners, safety loggers, and multi-model policy registry.

Imports are lazy so downstream packages with incompatible deps (e.g. the
robocasa venv has robosuite 1.5 but not LIBERO) can still import the
logger module without forcing the LIBERO stack to load.
"""


def __getattr__(name):
    if name == "LiberoEvalRunner":
        from safevla.eval.libero_runner import LiberoEvalRunner
        return LiberoEvalRunner
    if name == "RoboCasaSafetyLogger":
        from safevla.eval.robocasa_safety_logger import RoboCasaSafetyLogger
        return RoboCasaSafetyLogger
    if name in ("load_policy", "list_models", "register_model"):
        from safevla.eval import policy_registry
        return getattr(policy_registry, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "LiberoEvalRunner",
    "RoboCasaSafetyLogger",
    "load_policy",
    "list_models",
    "register_model",
]
