"""Physics-integrity static auditor for PINN / physics-guided model code.

Purpose (owner request 2026-12-09): catch, before any training run or commit,
the class of defects found in the 2026-12-09 review of train_real_pinn.py /
train_residual.py:

  R1 TARGET_IN_PHYSICS   observed target (y, tgt, obs, ndvi_obs ...) feeds a
                          physics quantity (apar, fapar, growth, phys_*, dB...)
  R2 LOCKED_STRESS       a stress / limitation factor (f_w, f_vpd, ks, s_vig ...)
                          is set to ones / 1.0 inside model code
  R3 DEAD_PHYSICS        physics term multiplied by 0.0, or `loss = <one term>`
                          in a file that defines a physics loss
  R4 PLACEHOLDER_CONST   `fixed_*` / `*placeholder*` numeric constant, or a
                          line commented as placeholder, in model code
  R5 LEARNABLE_PHYS_GAIN nn.Parameter that scales the physics prediction
                          (lets the optimiser switch physics off)
  R6 HARDCODED_PATH      absolute user path (/home/..., C:\\...) in code
  R7 INDEX_AS_TIME       time built as arange(n)/n (row index, not days)
  R8 EVAL_NO_SPLIT       an eval/score function with no split/holdout/mask/test
                          token (likely scored on training data)

Static heuristics only: a finding is a question to answer, not a verdict.
False positives are silenced per line with `# audit-ok: R<n> <reason>`;
the reason is mandatory and is listed in the report.

Usage (geo env, from repo root PINN/):
    python -X utf8 scratch/audit/physics_audit.py [paths...] [--json out.json]
        [--fail-on HIGH|MEDIUM|NONE]
Default paths: scratch/*.py excluding tests. Exit 1 if any finding at or above
--fail-on (default HIGH) is not waived.

Stdlib only.
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

SEVERITY = {
    "R1": "HIGH", "R2": "HIGH", "R3": "HIGH", "R4": "MEDIUM",
    "R5": "HIGH", "R6": "MEDIUM", "R7": "HIGH", "R8": "MEDIUM",
}
TITLE = {
    "R1": "observed target used inside the physics term (leakage)",
    "R2": "stress/limitation factor locked to 1 (stress cannot be represented)",
    "R3": "physics term is dead (x0.0 or omitted from loss)",
    "R4": "placeholder constant in model code",
    "R5": "learnable gain on the physics prediction (physics can be switched off)",
    "R6": "hardcoded absolute path",
    "R7": "row index used as time (irregular sampling ignored, not days)",
    "R8": "evaluation function without a held-out split",
}
RANK = {"NONE": 99, "HIGH": 2, "MEDIUM": 1, "LOW": 0}

TARGET_NAMES = {"y", "y_b", "y_t", "tgt", "target", "targets", "obs",
                "y_obs", "ndvi_obs", "y_true", "label", "labels"}
PHYS_LHS = re.compile(r"^(apar|fapar|par|growth|phys\w*|db\w*|d_b\w*|biomass\w*|"
                      r"\w*_phys|rhs\w*)$", re.I)
STRESS_LHS = re.compile(r"^(f_?w|f_?vpd|ks|k_s|s_vig|s_stress|fw|fvpd|"
                        r"water_lim\w*|stress\w*)$", re.I)
WAIVE = re.compile(r"#\s*audit-ok:\s*(R\d)\s+(\S.*)$")


@dataclass
class Finding:
    rule: str
    severity: str
    file: str
    line: int
    code: str
    title: str
    waived: bool = False
    waiver_reason: str = ""


def _names(node: ast.AST) -> set[str]:
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


def _lhs_names(node: ast.AST) -> list[str]:
    out = []
    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
    for t in targets:
        for n in ast.walk(t):
            if isinstance(n, ast.Name):
                out.append(n.id)
    return out


def _is_ones(value: ast.AST) -> bool:
    if isinstance(value, ast.Constant) and value.value in (1, 1.0):
        return True
    if isinstance(value, ast.Call):
        f = value.func
        name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")
        if name in {"ones", "ones_like"}:
            return True
    return False


def audit_source(src: str, fname: str = "<src>") -> list[Finding]:
    lines = src.splitlines()
    found: list[Finding] = []

    def add(rule: str, lineno: int) -> None:
        code = lines[lineno - 1].strip() if 0 < lineno <= len(lines) else ""
        f = Finding(rule, SEVERITY[rule], fname, lineno, code[:160], TITLE[rule])
        m = WAIVE.search(lines[lineno - 1]) if 0 < lineno <= len(lines) else None
        if m and m.group(1) == rule:
            f.waived, f.waiver_reason = True, m.group(2).strip()
        found.append(f)

    try:
        tree = ast.parse(src)
    except SyntaxError as e:  # report, do not crash the audit
        found.append(Finding("R0", "HIGH", fname, e.lineno or 0, str(e), "syntax error"))
        return found

    # a physics/latent head exists in this file (then a single-term loss means it is unused)
    has_phys_loss = bool(re.search(r"\b(L_phys|phys_loss|loss_phys|l_phys|phys|fw|f_w|bio|latent)\b", src))

    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
            lhs = _lhs_names(node)
            rhs_names = _names(node.value)
            # R1
            if any(PHYS_LHS.match(n) for n in lhs) and rhs_names & TARGET_NAMES:
                add("R1", node.lineno)
            # R2
            if any(STRESS_LHS.match(n) for n in lhs) and _is_ones(node.value):
                add("R2", node.lineno)
            # R3: loss = <single name> while a physics loss exists in file
            if has_phys_loss and lhs == ["loss"] and isinstance(node.value, ast.Name):
                add("R3", node.lineno)
            # R4
            if any(re.match(r"^(fixed_\w+|\w*placeholder\w*)$", n, re.I) for n in lhs) \
                    and isinstance(node.value, ast.Constant) \
                    and isinstance(node.value.value, (int, float)):
                add("R4", node.lineno)
            # R7: arange(n) / n
            divs = [b for b in ast.walk(node.value) if isinstance(b, ast.BinOp) and isinstance(b.op, ast.Div)]
            if divs:
                if "arange" in ast.unparse(node.value) and any("time" in n.lower() or n.lower() in {"t", "tt"}
                                            for n in lhs):
                    add("R7", node.lineno)
        # R3: something * 0.0 where something mentions phys / fw
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
            for a, b in ((node.left, node.right), (node.right, node.left)):
                if isinstance(b, ast.Constant) and b.value == 0.0 and \
                        re.search(r"phys|fw|f_w|stress", ast.unparse(a), re.I):
                    add("R3", node.lineno)
        # R5: nn.Parameter assigned to *physics_scale* / *phys_gain*
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            fn = ast.unparse(node.value.func)
            tgt = ast.unparse(node.targets[0])
            if fn.endswith("Parameter") and re.search(r"phys\w*(scale|gain|weight|mult)", tgt, re.I):
                add("R5", node.lineno)
        # R8
        if isinstance(node, ast.FunctionDef) and re.search(r"eval|score", node.name, re.I):
            body = ast.unparse(node).lower()
            if not re.search(r"(?<!\.)\b(split\w*(?!\()|holdout|held_out|heldout|test\w*|masks?|masked|fold\w*|val_\w*|is_test)\b", body):
                add("R8", node.lineno)

    for i, ln in enumerate(lines, 1):
        stripped = ln.split("#", 1)[0]
        if re.search(r"""["'](/home/|/Users/|[A-Za-z]:\\\\)""", stripped):
            add("R6", i)
        if re.search(r"#.*\bplaceholder\b", ln, re.I) and re.search(r"=\s*[-\d.]+", stripped):
            if not any(f.rule == "R4" and f.line == i for f in found):
                add("R4", i)
    # de-duplicate (rule, line)
    uniq = {}
    for f in found:
        uniq.setdefault((f.rule, f.line), f)
    return sorted(uniq.values(), key=lambda f: (f.file, f.line, f.rule))


def default_paths(root: Path) -> list[Path]:
    return sorted(p for p in (root / "scratch").glob("*.py") if not p.name.startswith("test_"))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("paths", nargs="*")
    ap.add_argument("--json", default=None)
    ap.add_argument("--fail-on", default="HIGH", choices=["HIGH", "MEDIUM", "NONE"])
    a = ap.parse_args(argv)
    root = Path(__file__).resolve().parents[2]
    paths = [Path(p) for p in a.paths] or default_paths(root)
    findings: list[Finding] = []
    for p in paths:
        rel = str(p.resolve().relative_to(root)) if p.resolve().is_relative_to(root) else str(p)
        findings += audit_source(p.read_text(encoding="utf-8"), rel)
    open_f = [f for f in findings if not f.waived]
    for f in findings:
        tag = "WAIVED" if f.waived else f.severity
        print(f"[{tag}] {f.rule} {f.file}:{f.line}  {f.title}\n        {f.code}"
              + (f"\n        waiver: {f.waiver_reason}" if f.waived else ""))
    counts = {s: sum(1 for f in open_f if f.severity == s) for s in ("HIGH", "MEDIUM")}
    print(f"\nfiles={len(paths)} findings={len(findings)} open HIGH={counts['HIGH']} "
          f"MEDIUM={counts['MEDIUM']} waived={len(findings) - len(open_f)}")
    if a.json:
        Path(a.json).write_text(json.dumps([asdict(f) for f in findings], indent=2), encoding="utf-8")
    worst = max((RANK[f.severity] for f in open_f), default=-1)
    return 1 if worst >= RANK[a.fail_on] else 0


if __name__ == "__main__":
    sys.exit(main())
