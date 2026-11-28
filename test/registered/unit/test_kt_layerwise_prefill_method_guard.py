"""CPU-only checks for ignoring --kt-gpu-prefill-token-threshold on KT methods
whose kt-kernel backend cannot write experts into GPU buffers."""

from __future__ import annotations

import ast
import importlib
import sys
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[3]
SERVER_ARGS_PATH = REPO_ROOT / "python/sglang/srt/server_args.py"
GUARD_NAME = "_disable_kt_layerwise_prefill_for_unsupported_methods"
HELPER_NAME = "_kt_backend_lacks_layerwise_prefill"
BACKENDS_NAME = "KT_NON_NATIVE_BACKENDS"
BUFFER_WRITE = "submit_write_weight_scale_to_buffer"


def _server_args_tree() -> ast.Module:
    return ast.parse(
        SERVER_ARGS_PATH.read_text(encoding="utf-8"), filename=str(SERVER_ARGS_PATH)
    )


def _server_args_class(tree: ast.Module) -> ast.ClassDef:
    return next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "ServerArgs"
    )


def _class_function(tree: ast.Module, name: str) -> ast.FunctionDef:
    return next(
        node
        for node in _server_args_class(tree).body
        if isinstance(node, ast.FunctionDef) and node.name == name
    )


def _module_nodes(tree: ast.Module):
    backends = next(
        node
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == BACKENDS_NAME
            for target in node.targets
        )
    )
    helper = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == HELPER_NAME
    )
    return backends, helper


class _RecordingLogger:
    def __init__(self):
        self.warnings = []

    def warning(self, msg, *args, **kwargs):
        self.warnings.append(msg % args if args else msg)


def _compile(logger):
    tree = _server_args_tree()
    backends, helper = _module_nodes(tree)
    guard = _class_function(tree, GUARD_NAME)
    module = ast.fix_missing_locations(
        ast.Module(body=[backends, helper, guard], type_ignores=[])
    )
    namespace = {"__builtins__": __builtins__, "importlib": importlib, "logger": logger}
    exec(compile(module, str(SERVER_ARGS_PATH), "exec"), namespace)
    return namespace


def _fake_kt_kernel(*, llamafile_writes=False):
    """kt-kernel as of today: only NativeMoEWrapper writes GPU buffers."""

    def backend(name, writes):
        attrs = {BUFFER_WRITE: lambda self, *a: None} if writes else {}
        return type(name, (), attrs)

    amx = ModuleType("kt_kernel.utils.amx")
    amx.AMXMoEWrapper = backend("AMXMoEWrapper", False)
    amx.NativeMoEWrapper = backend("NativeMoEWrapper", True)
    llamafile = ModuleType("kt_kernel.utils.llamafile")
    llamafile.LlamafileMoEWrapper = backend("LlamafileMoEWrapper", llamafile_writes)
    moe_kernel = ModuleType("kt_kernel.utils.moe_kernel")
    moe_kernel.GeneralMoEWrapper = backend("GeneralMoEWrapper", False)
    return {
        "kt_kernel": ModuleType("kt_kernel"),
        "kt_kernel.utils": ModuleType("kt_kernel.utils"),
        "kt_kernel.utils.amx": amx,
        "kt_kernel.utils.llamafile": llamafile,
        "kt_kernel.utils.moe_kernel": moe_kernel,
    }


def _args(**overrides):
    values = dict(
        kt_weight_path="/weights/cpu",
        kt_method="AMXINT4",
        kt_gpu_prefill_token_threshold=4096,
        kt_enable_dynamic_expert_update=False,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


class TestKTLayerwisePrefillMethodGuard(unittest.TestCase):
    def _run(self, modules=None, **overrides):
        logger = _RecordingLogger()
        guard = _compile(logger)[GUARD_NAME]
        args = _args(**overrides)
        with mock.patch.dict(
            sys.modules, _fake_kt_kernel() if modules is None else modules
        ):
            guard(args)
        return args, logger.warnings

    def test_backends_without_buffer_writes_drop_the_threshold(self):
        for method in ("AMXINT4", "AMXINT8", "LLAMAFILE", "MOE_INT4", "MOE_INT8"):
            with self.subTest(method=method):
                args, warnings = self._run(kt_method=method)
                self.assertEqual(args.kt_gpu_prefill_token_threshold, 0)
                self.assertEqual(len(warnings), 1)
                self.assertIn("--kt-gpu-prefill-token-threshold=4096", warnings[0])
                self.assertIn(method, warnings[0])

    def test_a_backend_that_gains_buffer_writes_keeps_the_threshold(self):
        modules = _fake_kt_kernel(llamafile_writes=True)
        args, warnings = self._run(modules, kt_method="LLAMAFILE")
        self.assertEqual(args.kt_gpu_prefill_token_threshold, 4096)
        self.assertEqual(warnings, [])
        args, _ = self._run(modules, kt_method="AMXINT4")
        self.assertEqual(args.kt_gpu_prefill_token_threshold, 0)

    def test_native_methods_keep_the_threshold(self):
        for method in ("FP8", "BF16", "RAWINT4", "FP8_PERCHANNEL", "MXFP4", "MXFP8"):
            with self.subTest(method=method):
                args, warnings = self._run(kt_method=method)
                self.assertEqual(args.kt_gpu_prefill_token_threshold, 4096)
                self.assertEqual(warnings, [])

    def test_unimportable_kt_kernel_leaves_the_threshold_alone(self):
        # A None entry in sys.modules makes the import raise ImportError.
        args, warnings = self._run(dict.fromkeys(_fake_kt_kernel()))
        self.assertEqual(args.kt_gpu_prefill_token_threshold, 4096)
        self.assertEqual(warnings, [])

    def test_method_name_is_case_insensitive(self):
        args, warnings = self._run(kt_method="amxint8")
        self.assertEqual(args.kt_gpu_prefill_token_threshold, 0)
        self.assertEqual(len(warnings), 1)

    def test_no_threshold_or_no_kt_is_left_alone(self):
        for overrides in (
            {"kt_gpu_prefill_token_threshold": None},
            {"kt_gpu_prefill_token_threshold": 0},
            {"kt_weight_path": None},
        ):
            with self.subTest(**overrides):
                args, warnings = self._run(**overrides)
                expected = overrides.get("kt_gpu_prefill_token_threshold", 4096)
                self.assertEqual(args.kt_gpu_prefill_token_threshold, expected)
                self.assertEqual(warnings, [])

    def test_warning_mentions_dynamic_expert_update_only_when_enabled(self):
        _, warnings = self._run(kt_enable_dynamic_expert_update=True)
        self.assertIn("--kt-enable-dynamic-expert-update", warnings[0])
        _, warnings = self._run(kt_enable_dynamic_expert_update=False)
        self.assertNotIn("--kt-enable-dynamic-expert-update", warnings[0])

    def test_post_init_runs_the_guard(self):
        post_init = _class_function(_server_args_tree(), "__post_init__")
        called = {
            node.func.attr
            for node in ast.walk(post_init)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "self"
        }
        self.assertIn(GUARD_NAME, called)


class TestKTBackendTableMatchesKTKernel(unittest.TestCase):
    def test_every_listed_backend_resolves(self):
        try:
            from kt_kernel.experts import INFERENCE_METHODS
        except ImportError as exc:
            self.skipTest(f"kt_kernel is not importable: {exc}")
        backends = ast.literal_eval(_module_nodes(_server_args_tree())[0].value)
        for method, (module_name, class_name) in backends.items():
            with self.subTest(method=method):
                self.assertIn(method, INFERENCE_METHODS)
                # A rename in kt-kernel would otherwise switch the guard off.
                self.assertTrue(
                    hasattr(importlib.import_module(module_name), class_name)
                )


if __name__ == "__main__":
    unittest.main()
