"""Package-level rules: version in one place, LiteLLM only in the provider, examples consistent."""

from __future__ import annotations

import ast
import os
import re
import unittest

import litellm_openai_siwc as pkg
from tests import helpers  # noqa: F401

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src", "litellm_openai_siwc")


def modules():
    for name in sorted(os.listdir(SRC)):
        if name.endswith(".py"):
            with open(os.path.join(SRC, name), encoding="utf-8") as f:
                yield name, ast.parse(f.read())


class Package(unittest.TestCase):
    def test_version_and_changelog(self):
        self.assertRegex(pkg.__version__, r"^\d+\.\d+\.\d+$")
        with open(os.path.join(ROOT, "CHANGELOG.md"), encoding="utf-8") as f:
            first = re.search(r"^## \[?(\d+\.\d+\.\d+)", f.read(), re.M)
        self.assertEqual(first.group(1), pkg.__version__)

    def test_only_the_provider_imports_litellm_and_nothing_outside_the_standard_library(self):
        import sys
        for name, tree in modules():
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    roots = [a.name.split(".")[0] for a in node.names]
                elif isinstance(node, ast.ImportFrom) and node.level == 0:
                    roots = [(node.module or "").split(".")[0]]
                else:
                    continue
                for root in roots:
                    if root == "litellm":
                        self.assertEqual(name, "provider.py", f"{name} imports litellm")
                    elif root not in ("litellm_openai_siwc", "__future__"):
                        self.assertIn(root, sys.stdlib_module_names, f"{name} imports {root}")

    def test_examples_name_the_provider_and_handler(self):
        for rel in ("examples/litellm-config.yaml", "tests/integration/litellm-config.yaml"):
            with open(os.path.join(ROOT, rel), encoding="utf-8") as f:
                text = f.read()
            self.assertIn(f"provider: {pkg.PROVIDER}", text, rel)
            self.assertIn("custom_handler: litellm_openai_siwc.provider.handler", text, rel)
            for model in re.findall(r"model: (\S+)", text):
                self.assertTrue(model.startswith(pkg.PROVIDER + "/"), (rel, model))

    def test_no_private_deployment_details(self):
        """No private addresses, host paths or issued client IDs in what is published."""
        issued_client_id = r"oaiapp_(?=[A-Za-z0-9]*\d)[A-Za-z0-9]{16,}"     # a real one, not a test name
        pattern = re.compile(r"\b192\.168\.\d|\b172\.(?:1[6-9]|2\d|3[01])\.\d|/mnt/|" + issued_client_id)
        for base in ("src", "examples", "tests", "README.md", "SECURITY.md", "CHANGELOG.md"):
            path = os.path.join(ROOT, base)
            files = [path] if os.path.isfile(path) else [os.path.join(d, n) for d, _, ns in os.walk(path) for n in ns]
            for name in files:
                if name.endswith((".py", ".json", ".yaml", ".sh", ".md")) and not name.endswith("test_package.py"):
                    with open(name, encoding="utf-8") as f:
                        self.assertIsNone(pattern.search(f.read()), name)


if __name__ == "__main__":
    unittest.main()
