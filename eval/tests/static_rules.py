"""Rules read from the source alone (standard library and PyYAML, a few seconds, no import of the code): every one stands
for bugs that reached a cluster. `python eval/tests/static_rules.py [folder]` prints the findings of a checkout;
eval/tests/test_static_rules.py holds them at zero.

  import   `from eval.x import y`, and `x.y` of an imported module, name what exists (moved, renamed, quarantined code)
  call     a call of a function of this repository fits its signature (an argument added on one side only); classes,
           decorated functions and names bound in more than one way are not judged
  help     argparse help texts format: a bare % makes --help and every usage error crash
  yaml     every YAML file parses, and no mapping holds a key twice (the first value is lost without a word)
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path

import yaml

PACKAGES = ("eval", "manual_inference", "interp", "health", "tools", "scripts")
# retired code, and a copy that is installed under another package's name
LEFT_OUT = ("_quarantine", "archive", "attic", "manual_inference_legacy_ds", "notebooks", ".git")
STILL_IMPORTED = ("archive",)   # retired, not checked, but its names count as there

HELP_NAMES = dict.fromkeys(("prog", "default", "type", "choices", "dest", "metavar", "const", "nargs", "required", "help",
                            "option_strings"), 1)   # 1 fits %s, %d and %.2f


class _Module:
    def __init__(self, path: Path, tree: ast.Module):
        self.path, self.tree = path, tree
        self.names, self.functions, self.open = set(), {}, False
        self._collect(tree.body)
        self.names |= {x for n in ast.walk(tree) if isinstance(n, ast.Global) for x in n.names}

    def _collect(self, body):
        for n in body:
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                # defined twice (a fallback in try / except, an overload): no single signature to check
                self.functions[n.name] = n if n.name not in self.names and isinstance(n, ast.FunctionDef) else None
                self.names.add(n.name)
            elif isinstance(n, (ast.Import, ast.ImportFrom)):
                for a in n.names:
                    self.open |= a.name == "*"
                    self.names.add((a.asname or a.name).split(".")[0])
            else:
                if isinstance(n, ast.If) and "TYPE_CHECKING" in ast.unparse(n.test):
                    self._collect(n.orelse)
                    continue
                for t in ast.walk(n):
                    if isinstance(t, ast.Name) and isinstance(t.ctx, ast.Store):
                        self.names.add(t.id)
                        self.functions[t.id] = None
                for part in ("body", "orelse", "finalbody"):
                    self._collect(getattr(n, part, []) or [])
                for h in getattr(n, "handlers", []):
                    self._collect(h.body)
        self.open |= "__getattr__" in self.names  # a module that answers any name (forwarders)


def tracked(root: Path, pattern: str, but=LEFT_OUT):
    for top in PACKAGES:
        for p in sorted((root / top).rglob(pattern)):
            if not set(p.relative_to(root).parts) & set(but):
                yield p


def _load(root: Path) -> tuple[dict, list]:
    modules, bad = {}, []
    for p in tracked(root, "*.py", set(LEFT_OUT) - set(STILL_IMPORTED)):
        parts = p.relative_to(root).with_suffix("").parts
        name = ".".join(parts[:-1] if parts[-1] == "__init__" else parts)
        try:
            modules[name] = _Module(p, ast.parse(p.read_text(encoding="utf-8")))
        except SyntaxError as err:
            bad.append(f"syntax {p.relative_to(root)}:{err.lineno}: {err.msg}")
    return modules, bad


def _misfit(fn: ast.FunctionDef, call: ast.Call) -> str:
    """Why the call does not fit the function, or ''."""
    if fn.decorator_list or any(isinstance(a, ast.Starred) for a in call.args) or any(k.arg is None for k in call.keywords):
        return ""
    a = fn.args
    pos = [x.arg for x in a.posonlyargs + a.args]
    given = {k.arg for k in call.keywords}
    if len(call.args) > len(pos) and not a.vararg:
        return f"{len(call.args)} positional arguments, takes {len(pos)}"
    if not a.kwarg and (extra := given - set(pos) - {x.arg for x in a.kwonlyargs}):
        return f"no argument {', '.join(sorted(extra))}"
    need = set(pos[len(call.args):len(pos) - len(a.defaults)])
    need |= {x.arg for x, d in zip(a.kwonlyargs, a.kw_defaults) if d is None}
    return f"argument {', '.join(sorted(need - given))} not given" if need - given else ""


def _dotted(node) -> str:
    """a.b.c of a chain of names, '' for anything else."""
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    return ".".join([node.id, *reversed(parts)]) if isinstance(node, ast.Name) else ""


def _guarded(tree) -> set:
    """Imports inside `try` (optional by design) and in `if TYPE_CHECKING`."""
    return {id(x) for n in ast.walk(tree)
            if (isinstance(n, ast.Try) and n.handlers) or (isinstance(n, ast.If) and "TYPE_CHECKING" in ast.unparse(n.test))
            for x in ast.walk(n) if isinstance(x, (ast.Import, ast.ImportFrom))}


def _check_module(name: str, m: _Module, modules: dict, folders: set, root: Path) -> list:
    out, where = [], m.path.relative_to(root)
    tops = {k.split(".")[0] for k in modules}
    optional = _guarded(m.tree)
    either = {id(x) for n in ast.walk(m.tree) if isinstance(n, (ast.If, ast.Try)) for x in ast.walk(n) if isinstance(x, ast.ImportFrom)}

    def known(target):
        return target in modules or target in folders

    def report(kind, node, text):
        out.append(f"{kind} {where}:{node.lineno}: {text}")

    def read_import(n, functions, aliases):
        said = report if id(n) not in optional else (lambda *a: None)
        if isinstance(n, ast.Import):
            for a in n.names:
                if a.name.split(".")[0] in tops and not known(a.name):
                    said("import", n, f"no module {a.name}")
                functions[a.asname or a.name] = None
                aliases[a.asname or a.name] = modules.get(a.name)
            return
        base = n.module or ""
        if n.level:
            parts = name.split(".")
            up = n.level - (m.path.name == "__init__.py")
            base = ".".join(parts[:len(parts) - up] + ([n.module] if n.module else []))
        src = modules.get(base) if base.split(".")[0] in tops else None
        if base.split(".")[0] in tops and not known(base):
            said("import", n, f"no module {base}")
        for a in n.names:
            here = a.asname or a.name
            aliases[here] = modules.get(f"{base}.{a.name}") if id(n) not in either else None
            functions[here] = src.functions.get(a.name) if src and id(n) not in either and not known(f"{base}.{a.name}") else None
            if src and a.name != "*" and a.name not in src.names and not src.open and not known(f"{base}.{a.name}"):
                said("import", n, f"{base} has no {a.name}")

    def check_call(c, functions, aliases):
        f, fn = c.func, None
        if isinstance(f, ast.Name):
            fn = functions.get(f.id)
        elif isinstance(f, ast.Attribute) and (owner := aliases.get(_dotted(f.value))):
            fn = owner.functions.get(f.attr)
        if fn is not None and (why := _misfit(fn, c)):
            report("call", c, f"{ast.unparse(f)}: {why}")
        if isinstance(f, ast.Attribute) and f.attr in ("add_argument", "add_parser"):
            for k in c.keywords:
                if k.arg == "help" and isinstance(k.value, ast.Constant) and isinstance(k.value.value, str):
                    try:
                        _ = k.value.value % HELP_NAMES
                    except (ValueError, TypeError, KeyError) as err:
                        report("help", c, f"{err} (write %% for a percent sign)")

    def visit(node, functions, aliases):
        """One scope: its own imports and names first, then its calls, then the scopes inside it."""
        inside, scopes = [], []
        todo = list(ast.iter_child_nodes(node))
        while todo:
            c = todo.pop()
            if isinstance(c, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
                scopes.append(c)
                todo += [*getattr(c, "decorator_list", []), *getattr(getattr(c, "args", None), "defaults", [])]
                continue
            inside.append(c)
            todo += ast.iter_child_nodes(c)
        if node is not m.tree:
            functions, aliases = dict(functions), dict(aliases)
            other = {x.arg for x in ast.walk(node.args) if isinstance(x, ast.arg)} if hasattr(node, "args") else set()
            other |= {x.id for x in inside if isinstance(x, ast.Name) and isinstance(x.ctx, ast.Store)}
            other |= {x.name for x in scopes if hasattr(x, "name")}
            if not isinstance(node, ast.ClassDef):   # the names of a class body are not seen from its methods
                for x in other:
                    functions[x] = aliases[x] = None
        for c in inside:
            if isinstance(c, (ast.Import, ast.ImportFrom)):
                read_import(c, functions, aliases)
        if node is m.tree:   # an imported name that is bound again
            for c in inside:
                if isinstance(c, ast.Name) and isinstance(c.ctx, ast.Store):
                    functions[c.id] = aliases[c.id] = None
        for c in inside:
            if isinstance(c, ast.Call):
                check_call(c, functions, aliases)
            elif isinstance(c, ast.Attribute) and isinstance(c.ctx, ast.Load) and (owner := aliases.get(_dotted(c.value))):
                dotted = ".".join(owner.path.relative_to(root).with_suffix("").parts).removesuffix(".__init__")
                if c.attr not in owner.names and not owner.open and not c.attr.startswith("__") and not known(f"{dotted}.{c.attr}"):
                    report("import", c, f"{dotted} has no {c.attr}")
        for c in scopes:
            visit(c, functions, aliases)

    visit(m.tree, dict(m.functions), {})
    return out


class _Strict(yaml.SafeLoader):
    pass


def _no_twice(loader, node, deep=False):
    seen = set()
    for k, _ in node.value:
        key = str(loader.construct_object(k, deep=True)) if not isinstance(k, yaml.ScalarNode) else loader.construct_object(k)
        if key != "<<" and key in seen:
            raise yaml.constructor.ConstructorError(None, None, f"key {key!r} twice", k.start_mark)
        seen.add(key)
    return yaml.SafeLoader.construct_mapping(loader, node, deep)


_Strict.add_constructor("tag:yaml.org,2002:map", lambda ld, n: _no_twice(ld, n, deep=True))


def _check_yaml(root: Path) -> list:
    out = []
    for p in [*tracked(root, "*.yaml"), *tracked(root, "*.yml")]:
        text = p.read_text(encoding="utf-8")
        if "{{" in text or "{%" in text:   # a template
            continue
        try:
            for _ in yaml.load_all(text, _Strict):
                pass
        except yaml.constructor.ConstructorError as err:
            if "could not determine a constructor" not in str(err):   # a tag of another program
                out.append(f"yaml {p.relative_to(root)}:{err.problem_mark.line + 1}: {err.problem}")
        except yaml.YAMLError as err:
            out.append(f"yaml {p.relative_to(root)}: {' '.join(str(err).split())}")
    return out


def findings(root: Path) -> list:
    modules, out = _load(root)
    folders = {".".join(p.parts) for m in modules.values() for p in m.path.relative_to(root).parents}
    for name, m in modules.items():
        if set(m.path.relative_to(root).parts) & set(STILL_IMPORTED):
            continue
        out += _check_module(name, m, modules, folders, root)
    return sorted(out + _check_yaml(root))


if __name__ == "__main__":
    print("\n".join(findings(Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve())))
