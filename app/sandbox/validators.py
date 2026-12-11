"""
AST-based pre-execution security validators.

Walks the Python AST to detect policy violations *before* the code is sent
to the sandbox subprocess.  This is Layer 2 of the defense-in-depth model.

Validators:
    1. ImportValidator       — blocked / whitelisted module imports
    2. BuiltinValidator      — blocked builtin function calls
    3. AttributeValidator    — dangerous dunder attribute access
    4. CallPatternValidator  — dangerous module.function() calls
    5. ComplexityValidator    — excessive nesting / recursion (warn only)

Usage:
    result = validate_code(source_code, policy)
    if not result.is_safe:
        ...  # refuse execution
"""

from __future__ import annotations

import ast
from typing import Sequence

from app.sandbox.models import ValidationResult, Violation, ViolationLevel
from app.sandbox.policy import SecurityPolicy


# ---------------------------------------------------------------------------
# Individual validators
# ---------------------------------------------------------------------------


def _validate_imports(
    tree: ast.Module,
    policy: SecurityPolicy,
) -> list[Violation]:
    """Check every import statement against blocked / allowed modules."""
    violations: list[Violation] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                _check_module(alias.name, node.lineno, policy, violations)

        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            _check_module(module, node.lineno, policy, violations)
            for alias in node.names:
                if alias.name == "*":
                    # `from os import *` pulls system/popen/... in unnamed.
                    if any(call.startswith(f"{module}.") for call in policy.blocked_calls):
                        violations.append(
                            Violation(
                                level=ViolationLevel.BLOCK,
                                rule="blocked_star_import",
                                detail=f"Star import from '{module}' is blocked by security policy",
                                line=node.lineno,
                            )
                        )
                    continue
                dotted = f"{module}.{alias.name}" if module else alias.name
                if dotted in policy.blocked_calls:
                    violations.append(
                        Violation(
                            level=ViolationLevel.BLOCK,
                            rule="blocked_call",
                            detail=f"Import of '{dotted}' is blocked by security policy",
                            line=node.lineno,
                        )
                    )
                elif dotted in policy.blocked_modules:
                    _check_module(dotted, node.lineno, policy, violations)

    return violations


def _check_module(
    module_name: str,
    lineno: int,
    policy: SecurityPolicy,
    violations: list[Violation],
) -> None:
    """Test a single module name (or dotted prefix) against policy."""
    top_level = module_name.split(".")[0]

    # Hard-blocked modules
    if module_name in policy.blocked_modules or top_level in policy.blocked_modules:
        violations.append(
            Violation(
                level=ViolationLevel.BLOCK,
                rule="blocked_import",
                detail=f"Import of '{module_name}' is blocked by security policy",
                line=lineno,
            )
        )
        return

    # Whitelist mode: if allowed_modules is set, everything not listed is blocked
    if policy.allowed_modules is not None:
        if module_name not in policy.allowed_modules and top_level not in policy.allowed_modules:
            violations.append(
                Violation(
                    level=ViolationLevel.BLOCK,
                    rule="unlisted_import",
                    detail=(
                        f"Import of '{module_name}' is not in the allowed modules whitelist"
                    ),
                    line=lineno,
                )
            )

    # Network module detection (when network is disallowed)
    if not policy.allow_network:
        network_modules = {
            "requests", "httpx", "aiohttp", "urllib", "urllib.request",
            "urllib3", "socket", "http", "http.client",
        }
        if module_name in network_modules or top_level in network_modules:
            violations.append(
                Violation(
                    level=ViolationLevel.BLOCK,
                    rule="network_import",
                    detail=(
                        f"Import of '{module_name}' requires network access which "
                        "is disabled by policy"
                    ),
                    line=lineno,
                )
            )


_BUILTINS_OBJECT_NAMES = {"builtins", "__builtins__"}


def _validate_builtins(
    tree: ast.Module,
    policy: SecurityPolicy,
) -> list[Violation]:
    """Detect calls to (or references of) blocked builtin functions."""
    violations: list[Violation] = []
    seen: set[tuple[str, int | None]] = set()

    def _flag(name: str, node: ast.AST, verb: str) -> None:
        key = (name, getattr(node, "lineno", None))
        if key in seen:
            return
        seen.add(key)
        violations.append(
            Violation(
                level=ViolationLevel.BLOCK,
                rule="blocked_builtin",
                detail=f"{verb} builtin '{name}()' is blocked by security policy",
                line=getattr(node, "lineno", None),
            )
        )

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name) and func.id in policy.blocked_builtins:
                _flag(func.id, node, "Use of")
            elif (
                isinstance(func, ast.Attribute)
                and func.attr in policy.blocked_builtins
                and isinstance(func.value, ast.Name)
                and func.value.id in _BUILTINS_OBJECT_NAMES
            ):
                # builtins.eval(...) / __builtins__.exec(...). Methods that merely
                # share a name (re.compile, df.eval) are not builtins.
                _flag(func.attr, node, "Use of")
        elif (
            isinstance(node, ast.Name)
            and isinstance(node.ctx, ast.Load)
            and node.id in policy.blocked_builtins
        ):
            # `e = eval; e("...")` aliases the builtin without calling it by name.
            _flag(node.id, node, "Reference to")

    return violations


_RESERVED_PREFIX = "_sandbox"


def _validate_attributes(
    tree: ast.Module,
    policy: SecurityPolicy,
) -> list[Violation]:
    """Detect access to dangerous dunder attributes (sandbox escape vectors)."""
    violations: list[Violation] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            if node.attr in policy.blocked_attributes:
                violations.append(
                    Violation(
                        level=ViolationLevel.BLOCK,
                        rule="blocked_attribute",
                        detail=(
                            f"Access to '{node.attr}' is blocked — "
                            "potential sandbox escape vector"
                        ),
                        line=getattr(node, "lineno", None),
                    )
                )
            elif node.attr.startswith(_RESERVED_PREFIX):
                violations.append(_reserved_violation(node.attr, node))
        elif isinstance(node, ast.Name):
            if node.id in policy.blocked_attributes:
                violations.append(
                    Violation(
                        level=ViolationLevel.BLOCK,
                        rule="blocked_attribute",
                        detail=(
                            f"Access to '{node.id}' is blocked — "
                            "potential sandbox escape vector"
                        ),
                        line=getattr(node, "lineno", None),
                    )
                )
            elif node.id.startswith(_RESERVED_PREFIX):
                violations.append(_reserved_violation(node.id, node))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.name.startswith(_RESERVED_PREFIX):
                violations.append(_reserved_violation(node.name, node))
        elif isinstance(node, ast.alias):
            bound = node.asname or node.name.split(".")[0]
            if bound.startswith(_RESERVED_PREFIX):
                violations.append(_reserved_violation(bound, node))

    return violations


def _reserved_violation(name: str, node: ast.AST) -> Violation:
    # The safe preamble keeps its own os/sys handles under these names.
    return Violation(
        level=ViolationLevel.BLOCK,
        rule="reserved_name",
        detail=f"Name '{name}' is reserved for the sandbox runtime",
        line=getattr(node, "lineno", None),
    )


def _collect_aliases(tree: ast.Module) -> dict[str, str]:
    """Map local names to the dotted module paths they stand for."""
    aliases: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.asname:
                    aliases[alias.asname] = alias.name
                else:
                    root = alias.name.split(".")[0]
                    aliases.setdefault(root, root)
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            for alias in node.names:
                if alias.name != "*":
                    aliases[alias.asname or alias.name] = f"{node.module}.{alias.name}"

    # Follow plain re-bindings such as `o = os` or `p = os.path` (a few rounds
    # are enough for chains like `a = os; b = a`).
    for _ in range(3):
        changed = False
        for node in ast.walk(tree):
            if not (
                isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
            ):
                continue
            dotted = _dotted_name(node.value, aliases)
            target = node.targets[0].id
            if dotted and aliases.get(target) != dotted and dotted.split(".")[0] in _known_roots(aliases):
                aliases[target] = dotted
                changed = True
        if not changed:
            break
    return aliases


def _known_roots(aliases: dict[str, str]) -> set[str]:
    return {value.split(".")[0] for value in aliases.values()} | set(aliases)


def _dotted_name(node: ast.AST, aliases: dict[str, str]) -> str | None:
    """Rebuild `a.b.c` from an expression, resolving the first part via *aliases*."""
    parts: list[str] = []
    current = node
    while isinstance(current, ast.Attribute):
        parts.append(current.attr)
        current = current.value
    if not isinstance(current, ast.Name):
        return None
    root = aliases.get(current.id, current.id)
    parts.append(root)
    return ".".join(reversed(parts))


def _validate_call_patterns(
    tree: ast.Module,
    policy: SecurityPolicy,
) -> list[Violation]:
    """Detect dangerous module.function() call patterns like os.system().

    Aliases are resolved (`import os as o; o.system()`), and a bare reference
    (`run = os.system`) is blocked as well as a direct call.
    """
    violations: list[Violation] = []
    aliases = _collect_aliases(tree)
    seen: set[tuple[str, int | None]] = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            dotted = _dotted_name(node, aliases)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id in aliases:
            dotted = aliases[node.id]
        else:
            continue
        if not dotted or dotted not in policy.blocked_calls:
            continue
        key = (dotted, getattr(node, "lineno", None))
        if key in seen:
            continue
        seen.add(key)
        violations.append(
            Violation(
                level=ViolationLevel.BLOCK,
                rule="blocked_call",
                detail=f"Call to '{dotted}()' is blocked by security policy",
                line=getattr(node, "lineno", None),
            )
        )

    return violations


def _validate_string_patterns(
    source: str,
    policy: SecurityPolicy,
) -> list[Violation]:
    """Catch bypass attempts that hide inside string literals or comments."""
    violations: list[Violation] = []

    # Detect common code-injection via string eval patterns
    danger_fragments = [
        ("__import__", "blocked_string_import", "String contains '__import__' which may bypass import blocks"),
        ("os.system", "blocked_string_call", "String contains 'os.system' — possible eval-based bypass"),
        ("subprocess", "blocked_string_module", "String contains 'subprocess' — possible dynamic import bypass"),
    ]

    source_lower = source.lower()
    for fragment, rule, detail in danger_fragments:
        if fragment in source_lower:
            # Only warn — the AST validators already block actual usage.
            # String occurrences might be in comments or docstrings.
            violations.append(
                Violation(
                    level=ViolationLevel.WARN,
                    rule=rule,
                    detail=detail,
                )
            )

    return violations


_MAX_NESTING = 8


def _validate_complexity(
    tree: ast.Module,
    _policy: SecurityPolicy,
) -> list[Violation]:
    """Warn on code that is excessively nested (potential DoS via deep loops)."""
    violations: list[Violation] = []

    def _walk_depth(node: ast.AST, depth: int = 0) -> None:
        if isinstance(node, (ast.For, ast.While, ast.If, ast.With, ast.Try)):
            depth += 1
            if depth > _MAX_NESTING:
                violations.append(
                    Violation(
                        level=ViolationLevel.WARN,
                        rule="high_complexity",
                        detail=(
                            f"Code has nesting depth >{_MAX_NESTING} at line "
                            f"{getattr(node, 'lineno', '?')} — potential DoS risk"
                        ),
                        line=getattr(node, "lineno", None),
                    )
                )
                return  # stop descending

        for child in ast.iter_child_nodes(node):
            _walk_depth(child, depth)

    _walk_depth(tree)
    return violations


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

_VALIDATORS = [
    _validate_imports,
    _validate_builtins,
    _validate_attributes,
    _validate_call_patterns,
    _validate_complexity,
]


def validate_code(
    source: str,
    policy: SecurityPolicy,
) -> ValidationResult:
    """
    Run all security validators against *source* under *policy*.

    Returns a ``ValidationResult`` whose ``.is_safe`` property is ``False``
    when any blocking violation was found.
    """
    result = ValidationResult()

    # 0. Parse the source to AST
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        result.add(
            Violation(
                level=ViolationLevel.BLOCK,
                rule="syntax_error",
                detail=f"Code has a syntax error and cannot be validated: {exc}",
                line=getattr(exc, "lineno", None),
            )
        )
        return result

    # 1. Run AST validators
    for validator in _VALIDATORS:
        for violation in validator(tree, policy):
            result.add(violation)

    # 2. Run string-level checks (supplementary)
    for violation in _validate_string_patterns(source, policy):
        result.add(violation)

    return result
