"""
Code Best Practices Evaluator for LangSmith.

Designed for coding-agent traces where the output contains a `messages`
list from a multi-turn thread. The agent writes and edits files via
tool calls (write_file, edit_file). This evaluator:

  1. Walks the messages list in order.
  2. Pairs each write_file / edit_file tool_use with its tool result to
     confirm success (skips failed writes).
  3. Reconstructs the final state of every Python file by replaying
     writes (full content) and edits (old_string -> new_string patches).
  4. Runs each file through a suite of AST + text best-practice checks.
  5. Returns per-rule scores and a weighted overall score.

The function signature follows the LangSmith custom code evaluator
contract:
    def perform_eval(run, example) -> dict

Where:
    run['outputs']['messages']  - the agent's conversation messages
    example['outputs']          - optional reference outputs (unused)
"""

import ast
import json
import re


PYTHON_EXTENSIONS = (".py",)


# ---------------------------------------------------------------------------
# Reconstruct files from the agent message history
# ---------------------------------------------------------------------------

def _extract_files_from_messages(messages):
    """Walk messages and reconstruct the final state of every Python file.

    Returns a dict of {filepath: file_content_str}.

    Message shapes handled:
      - AI messages have content=[...parts...] where each part can be a
        tool_use with name write_file / edit_file / read_file.  The
        arguments live in part['partial_json'] (a JSON string) or
        part['input'] (a dict).
      - Tool-result messages have type='tool', a matching tool_call_id,
        and a status field ('success' / 'error').
      - read_file results seed file state so later edit_file patches
        can be applied even when the file existed before the agent ran.
    """
    tool_call_index = {}
    files = {}

    for msg in messages:
        mtype = msg.get("type", "")
        content = msg.get("content", "")

        if mtype == "ai" and isinstance(content, list):
            for part in content:
                if not isinstance(part, dict):
                    continue
                if part.get("type") != "tool_use":
                    continue
                name = part.get("name", "")
                if name not in ("write_file", "edit_file", "read_file"):
                    continue
                tc_id = part.get("id", "")
                args = _parse_tool_args(part)
                if args and tc_id:
                    tool_call_index[tc_id] = {"name": name, "args": args}
                elif name == "read_file" and tc_id:
                    tool_call_index[tc_id] = {"name": name, "args": args or {}}

        elif mtype == "tool":
            tc_id = msg.get("tool_call_id", "")
            status = msg.get("status", "")
            tool_name = msg.get("name", "")

            if tool_name not in ("write_file", "edit_file", "read_file"):
                continue

            pending = tool_call_index.get(tc_id)

            if tool_name == "read_file" and status == "success":
                if pending:
                    file_path = pending["args"].get("file_path", "")
                else:
                    file_path = ""
                if file_path and any(
                    file_path.endswith(ext) for ext in PYTHON_EXTENSIONS
                ):
                    raw = msg.get("content", "")
                    if isinstance(raw, str) and raw.strip():
                        cleaned = _strip_line_numbers(raw)
                        if file_path not in files:
                            files[file_path] = cleaned
                continue

            if status != "success":
                continue
            if not pending:
                continue

            args = pending["args"]
            file_path = args.get("file_path", "")
            if not file_path:
                continue
            if not any(file_path.endswith(ext) for ext in PYTHON_EXTENSIONS):
                continue

            if pending["name"] == "write_file":
                new_content = args.get("content", "")
                if new_content:
                    files[file_path] = new_content

            elif pending["name"] == "edit_file":
                old_string = args.get("old_string", "")
                new_string = args.get("new_string", "")
                if old_string:
                    if file_path in files:
                        files[file_path] = files[file_path].replace(
                            old_string, new_string, 1
                        )
                    else:
                        files[file_path] = new_string

    return files


def _strip_line_numbers(text):
    """Remove leading line-number prefixes from read_file output.

    read_file returns lines like '     1\\tdef main():\\n     2\\t...'
    """
    lines = text.split("\n")
    cleaned = []
    for line in lines:
        stripped = re.sub(r"^\s*\d+\t", "", line)
        cleaned.append(stripped)
    return "\n".join(cleaned)


def _parse_tool_args(part):
    """Extract tool arguments from a tool_use content part.

    The coding agent stores args in partial_json (a JSON-encoded string)
    or in input (a dict).
    """
    pj = part.get("partial_json")
    if pj and isinstance(pj, str):
        try:
            return json.loads(pj)
        except (json.JSONDecodeError, ValueError):
            pass

    inp = part.get("input")
    if isinstance(inp, dict) and inp:
        return inp

    return None


# ---------------------------------------------------------------------------
# Individual best-practice checks
# ---------------------------------------------------------------------------

MAX_LINE_LENGTH = 120
MAX_FUNCTION_LINES = 50
MAX_PARAMS = 5
MAX_NESTING_DEPTH = 4
MAX_METHODS_PER_CLASS = 10
MIN_VAR_NAME_LENGTH = 3
ALLOWED_SHORT_NAMES = {
    "i", "j", "k", "n", "x", "y", "z", "f", "e", "_",
    "fd", "fn", "ok", "id", "db", "ip", "os", "re",
}


def _check_triple_nested_loops(tree):
    violations = []

    def _walk(node, depth):
        if isinstance(node, (ast.For, ast.While)):
            depth += 1
            if depth >= 3:
                violations.append(node.lineno)
        for child in ast.iter_child_nodes(node):
            _walk(child, depth)

    _walk(tree, 0)
    return violations


def _check_line_length(source):
    violations = []
    for lineno, line in enumerate(source.splitlines(), 1):
        if len(line) > MAX_LINE_LENGTH:
            violations.append((lineno, len(line)))
    return violations


def _check_function_length(tree):
    violations = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if hasattr(node, "end_lineno") and node.end_lineno is not None:
                length = node.end_lineno - node.lineno + 1
            else:
                length = len(ast.dump(node).splitlines())
            if length > MAX_FUNCTION_LINES:
                violations.append((node.name, length))
    return violations


def _check_too_many_params(tree):
    violations = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            params = [
                a.arg for a in node.args.args if a.arg not in ("self", "cls")
            ]
            if len(params) > MAX_PARAMS:
                violations.append((node.name, len(params)))
    return violations


def _check_bare_except(tree):
    violations = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ExceptHandler) and node.type is None:
            violations.append(node.lineno)
    return violations


def _check_mutable_default_args(tree):
    violations = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for default in node.args.defaults + node.args.kw_defaults:
                if isinstance(default, (ast.List, ast.Dict, ast.Set)):
                    violations.append((node.name, node.lineno))
                    break
    return violations


def _check_wildcard_imports(tree):
    violations = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name == "*":
                    violations.append((node.module or "<unknown>", node.lineno))
    return violations


def _check_god_classes(tree):
    violations = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            method_count = sum(
                1
                for child in node.body
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
            )
            if method_count > MAX_METHODS_PER_CLASS:
                violations.append((node.name, method_count))
    return violations


def _check_deep_nesting(tree):
    violations = []
    nesting_types = (ast.If, ast.For, ast.While, ast.With, ast.Try)

    def _walk(node, depth):
        if isinstance(node, nesting_types):
            depth += 1
            if depth > MAX_NESTING_DEPTH:
                violations.append((node.lineno, depth))
        for child in ast.iter_child_nodes(node):
            _walk(child, depth)

    _walk(tree, 0)
    return violations


def _check_missing_docstrings(tree):
    violations = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.name.startswith("_"):
                continue
            if not (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, (ast.Constant, ast.Str))
            ):
                violations.append((type(node).__name__, node.name, node.lineno))
    return violations


def _check_short_variable_names(tree):
    violations = []
    seen = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    name = target.id
                    if (
                        len(name) < MIN_VAR_NAME_LENGTH
                        and name not in ALLOWED_SHORT_NAMES
                        and name not in seen
                    ):
                        violations.append((name, node.lineno))
                        seen.add(name)
    return violations


def _check_magic_numbers(tree):
    trivial = {0, 1, -1, 2, 0.0, 1.0, -1.0, 2.0, 0.5, 100, 1000}
    violations = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            if node.value not in trivial:
                violations.append((node.value, getattr(node, "lineno", "?")))
    return violations


# ---------------------------------------------------------------------------
# Score a single Python file
# ---------------------------------------------------------------------------

def _score_file(source):
    """Run all checks on a single Python source string.

    Returns (results_dict, weighted_score).
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return {"parses": False}, 0.0

    checks = {
        "no_triple_nested_loops":  (3, _check_triple_nested_loops(tree)),
        "line_length_ok":          (2, _check_line_length(source)),
        "function_length_ok":      (2, _check_function_length(tree)),
        "param_count_ok":          (2, _check_too_many_params(tree)),
        "no_bare_except":          (3, _check_bare_except(tree)),
        "no_mutable_defaults":     (3, _check_mutable_default_args(tree)),
        "no_wildcard_imports":     (2, _check_wildcard_imports(tree)),
        "no_god_classes":          (2, _check_god_classes(tree)),
        "nesting_depth_ok":        (2, _check_deep_nesting(tree)),
        "has_docstrings":          (1, _check_missing_docstrings(tree)),
        "variable_names_ok":       (1, _check_short_variable_names(tree)),
        "no_magic_numbers":        (1, _check_magic_numbers(tree)),
    }

    results = {"parses": True}
    total_weight = 0
    weighted_sum = 0.0

    for name, (weight, violations) in checks.items():
        passed = 1.0 if not violations else 0.0
        results[name] = passed
        total_weight += weight
        weighted_sum += weight * passed

    score = round(weighted_sum / total_weight, 3) if total_weight else 0.0
    return results, score


# ---------------------------------------------------------------------------
# Main evaluator entry point
# ---------------------------------------------------------------------------

def perform_eval(run, example):
    """LangSmith custom code evaluator for coding-agent traces.

    Extracts all Python files the agent wrote/edited from the message
    history, scores each against best-practice rules, and returns
    per-file and aggregate metrics.
    """
    outputs = run.get("outputs") or {}
    messages = outputs.get("messages")

    if not messages or not isinstance(messages, list):
        return {
            "code_quality_overall": None,
            "no_code_yet": True,
            "files_found": 0,
        }

    files = _extract_files_from_messages(messages)

    if not files:
        return {
            "code_quality_overall": None,
            "no_code_yet": True,
            "files_found": 0,
        }

    all_rule_totals = {}
    all_rule_counts = {}
    file_scores = {}
    parse_failures = 0

    for filepath, source in files.items():
        short_name = filepath.rsplit("/", 1)[-1] if "/" in filepath else filepath
        result, score = _score_file(source)

        if not result.get("parses", False):
            parse_failures += 1
            file_scores[short_name] = 0.0
            continue

        file_scores[short_name] = score

        for rule_name, value in result.items():
            if rule_name == "parses":
                continue
            all_rule_totals[rule_name] = all_rule_totals.get(rule_name, 0.0) + value
            all_rule_counts[rule_name] = all_rule_counts.get(rule_name, 0) + 1

    num_files = len(files)
    avg_rules = {}
    for rule_name in all_rule_totals:
        avg_rules[rule_name] = round(
            all_rule_totals[rule_name] / all_rule_counts[rule_name], 3
        )

    overall_scores = list(file_scores.values())
    overall = round(sum(overall_scores) / len(overall_scores), 3) if overall_scores else 0.0

    feedback = {
        "code_quality_overall": overall,
        "files_found": num_files,
        "files_parsed": num_files - parse_failures,
    }
    feedback.update(avg_rules)

    for short_name, sc in file_scores.items():
        safe_key = "file__" + re.sub(r"[^a-zA-Z0-9_]", "_", short_name)
        feedback[safe_key] = sc

    return feedback
