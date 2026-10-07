"""Phase 23 validation of the GitHub Actions workflow.

PyYAML is deliberately NOT a project dependency, so this script is run with a
throwaway interpreter that has PyYAML installed:

    python -m venv %TEMP%\\yamlcheck
    %TEMP%\\yamlcheck\\Scripts\\python.exe -m pip install pyyaml
    %TEMP%\\yamlcheck\\Scripts\\python.exe phase23\\validate_ci_workflow.py

It parses the workflow and reports its structure. It does NOT execute the
workflow: that is GitHub Actions' job, and this repository is not a git remote.
"""

from __future__ import annotations

import sys
from pathlib import Path

WORKFLOW = Path(__file__).resolve().parent.parent / ".github" / "workflows" / "ci.yml"

try:
    import yaml
except ImportError:
    print("PyYAML is not installed in this interpreter.")
    print("Install it in a throwaway environment; it is intentionally not a project dependency.")
    sys.exit(2)

document = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))

# PyYAML follows YAML 1.1 and resolves the `on:` key to the boolean True.
# GitHub Actions uses its own parser, where the key is the string "on".
triggers = document[True] if True in document else document["on"]

print("YAML PARSE: OK")
print("name:", document["name"])
print("triggers:", sorted(triggers.keys()))
if isinstance(triggers, dict):
    print("  push branches:", triggers.get("push", {}).get("branches"))
print("permissions:", document["permissions"])
print("concurrency:", document["concurrency"])

failures = 0
for job, spec in document["jobs"].items():
    print()
    print(f"job {job}:")
    print(f"  runs-on: {spec.get('runs-on')}  needs: {spec.get('needs')}  timeout: {spec.get('timeout-minutes')} min")
    if "strategy" in spec:
        print(f"  matrix: {spec['strategy'].get('matrix')}")
    for step in spec["steps"]:
        print(f"  - {step.get('name') or step.get('uses')}")
    for step in spec["steps"]:
        if "continue-on-error" in step:
            print(f"  FAIL: step {step.get('name')} suppresses failures")
            failures += 1

print()
if failures:
    print(f"RESULT: FAIL - {failures} issue(s)")
    sys.exit(1)
print("RESULT: PASS - workflow parses and contains no failure suppression")
print("NOTE: this validates configuration only. The workflow has not been executed by GitHub Actions.")
