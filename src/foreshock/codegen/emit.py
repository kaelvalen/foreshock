"""IR → readable PyTorch.

Each node type has a template that produces constructor lines and a forward
expression. Nodes are emitted in topological order and every emitted line
carries a ``# node: <id>`` comment; ``line_map`` maps model.py line numbers back
to node ids so runtime errors land on the canvas.
"""

from __future__ import annotations

import keyword
import textwrap
from dataclasses import dataclass, field
from typing import Any

from foreshock.core import ir
from foreshock.core.registry import REGISTRY, expand_defaults
from foreshock.core.shapes import fmt_shape
from foreshock.core.validate import Analysis, analyze

from .blocks import BLOCKS
from .node_code import LOSS_BLOCKS, Sym, forward_expr, literal, loss_expr, module_ctor

_RESERVED = {
    "self", "training", "forward", "parameters", "modules", "children", "state_dict", "train", "eval", "to", "cuda",
    "float", "half", "type", "apply", "zero_grad", "buffers", "named_parameters", "out", "loss", "F", "nn", "torch",
    "math", "input", "sum", "min", "max", "len", "range", "list", "dict", "id",
}


class CodegenError(Exception):
    def __init__(self, analysis: Analysis):
        msgs = "; ".join(f"{i.node or ''}: {i.message}" for i in analysis.errors[:5])
        super().__init__(f"graph does not validate: {msgs}")
        self.analysis = analysis


def py_name(node_id: str) -> str:
    name = node_id.replace("-", "_")
    if keyword.iskeyword(name) or name in _RESERVED:
        name += "_"
    return name


def class_name(graph_name: str) -> str:
    parts = [p for p in "".join(c if c.isalnum() else " " for c in graph_name).split() if p]
    name = "".join(p[:1].upper() + p[1:] for p in parts) or "Block"
    return name if name[0].isalpha() else "B" + name


@dataclass
class Emitter:
    lines: list[str] = field(default_factory=list)
    line_nodes: dict[int, str] = field(default_factory=dict)

    def emit(self, text: str = "", node: str | None = None) -> None:
        for ln in text.split("\n"):
            self.lines.append(ln)
            if node is not None:
                self.line_nodes[len(self.lines)] = node

    def source(self) -> str:
        return "\n".join(self.lines).rstrip() + "\n"


@dataclass
class Body:
    """Shared emission state for the top-level model and for subgraph classes."""

    nodes: dict[str, ir.Node]
    edges: list[ir.Edge]
    analysis: Analysis
    scope: str  # "" for top level, "<subgraph>/" inside a subgraph class
    blocks: set[str] = field(default_factory=set)
    user_code: dict[str, str] = field(default_factory=dict)  # class name → source
    symbolic: bool = False  # parametric subgraph: $params render as Python names

    def params(self, n: ir.Node) -> dict[str, Any]:
        p = expand_defaults(n["type"], n.get("params", {}))
        return ir.substitute(p, {}, render=Sym) if self.symbolic else p

    def incoming(self) -> dict[str, str]:
        return {dst: src for src, dst in self.edges}


def _shape_note(analysis: Analysis, nid: str, port: str) -> str:
    t = analysis.ports.get(f"{nid}.{port}")
    return f"  {fmt_shape(t.shape)}" if t else ""


def _emit_init(e: Emitter, body: Body, subclasses: dict[str, str], ind: str) -> None:
    for nid in body.analysis.order:
        n = body.nodes[nid]
        t = n["type"]
        p = body.params(n)
        tag = body.scope + nid
        name = py_name(nid)
        if n.get("disabled") or REGISTRY[t].loss or t in ("Input", "Output"):
            continue
        if t == "Subgraph":
            cls = subclasses[p["graph"]]
            kw = ", ".join(f"{k}={literal(v)}" for k, v in (p.get("args") or {}).items())
            if p["repeat"] == 1:
                e.emit(f"{ind}self.{name} = {cls}({kw})  # node: {nid}", tag)
            elif p["tie_weights"]:
                e.emit(f"{ind}self.{name} = {cls}({kw})  # node: {nid}, applied {p['repeat']}× with tied weights", tag)
            else:
                e.emit(f"{ind}self.{name} = nn.ModuleList([{cls}({kw}) for _ in range({p['repeat']})])  # node: {nid}", tag)
            if p.get("capacity", 1.0) < 1:
                first = body.analysis.signatures[nid]["inputs"][0]
                d = body.analysis.ports[f"{nid}.{first}"].shape[-1]
                e.emit(f"{ind}self.{name}_router = nn.Linear({d}, 1, bias=False)  # node: {nid}, Mixture-of-Depths router", tag)
                if n.get("trainable") is False:
                    e.emit(f"{ind}self.{name}_router.requires_grad_(False)  # node: {nid}, frozen", tag)
            if p.get("inject") and (p["repeat"] > 1 or p.get("repeat_train")):
                n_out = len(body.analysis.signatures[nid]["outputs"])
                for ci, port in enumerate(body.analysis.signatures[nid]["inputs"][:n_out]):
                    d = body.analysis.ports[f"{nid}.{port}"].shape[-1]
                    attr = f"{name}_inject" if n_out == 1 else f"{name}_inject_{ci}"
                    if isinstance(d, int):
                        e.emit(f"{ind}self.{attr} = nn.Linear({2 * d}, {d}, bias=False)  # node: {nid}, input injection adapter", tag)
                    else:
                        e.emit(f"{ind}self.{attr} = nn.LazyLinear({d}, bias=False)  # node: {nid}, input injection adapter", tag)
                    if n.get("trainable") is False:
                        e.emit(f"{ind}self.{attr}.requires_grad_(False)  # node: {nid}, frozen", tag)
        elif t == "PythonModule":
            kwargs = ", ".join(f"{k}={literal(v)}" for k, v in (p.get("init") or {}).items())
            body.user_code[p["class_name"]] = p["code"]
            e.emit(f"{ind}self.{name} = {p['class_name']}({kwargs})  # node: {nid}, python", tag)
        else:
            ctor, needs = module_ctor(t, p)
            body.blocks |= needs
            if ctor is None:
                continue
            e.emit(f"{ind}self.{name} = {ctor}  # node: {nid}", tag)
            if t == "Embedding":
                e.emit(f"{ind}nn.init.normal_(self.{name}.weight, std=0.02)  # node: {nid}", tag)
            if t == "Linear" and p.get("tie_to"):
                e.emit(f"{ind}self.{name}.weight = self.{py_name(p['tie_to'])}.weight  # node: {nid}, tied to {p['tie_to']}", tag)
        _emit_trainability(e, n, name, nid, tag, ind)
        _emit_adapters(e, n, p, name, nid, tag, body, ind)


def _emit_trainability(e: Emitter, n: ir.Node, name: str, nid: str, tag: str, ind: str) -> None:
    if n.get("trainable") is False:
        e.emit(f"{ind}self.{name}.requires_grad_(False)  # node: {nid}, frozen", tag)
    for mask in n.get("frozen_params", []):
        e.emit(f"{ind}self.{name}.{mask}.requires_grad_(False)  # node: {nid}, frozen_params", tag)


def _emit_adapters(e: Emitter, n: ir.Node, p: dict[str, Any], name: str, nid: str, tag: str, body: Body, ind: str) -> None:
    t = REGISTRY[n["type"]]
    for i, ad in enumerate(n.get("adapt", [])):
        ad = {**ir.adapt_defaults(ad["kind"]), **ad}
        if body.symbolic:
            ad = ir.substitute(ad, {}, render=Sym)
        if ad.get("disabled"):
            e.emit(f"{ind}# adapt[{i}] {ad['kind']} disabled (ablation)  # node: {nid}", tag)
            continue
        tgt = ad.get("target", "weight")
        path = f"self.{name}" if tgt in ("weight", "out") else f"self.{name}.{tgt}"
        if ad["kind"] == "lora":
            body.blocks.add("LoRALinear")
            args = f"r={ad['r']}, alpha={literal(ad['alpha'])}"
            if ad["dropout"]:
                args += f", dropout={literal(ad['dropout'])}"
            if not ad["freeze"]:
                args += ", freeze=False"
            if ad["init"] != "zeros_b":
                args += f", init={literal(ad['init'])}"
            e.emit(f"{ind}{path} = LoRALinear({path}, {args})  # node: {nid}, adapt[{i}]", tag)
        elif ad["kind"] == "adapter":
            body.blocks.add("BottleneckAdapter")
            feats = t.out_features(p)
            frz = "" if ad["freeze"] else ", freeze=False"
            e.emit(f"{ind}{path} = BottleneckAdapter({path}, {feats}, {ad['bottleneck']}{frz})  # node: {nid}, adapt[{i}]", tag)
        elif ad["kind"] == "custom":
            cls = ad.get("class_name") or "CustomAdapter"
            body.user_code[cls] = ad["code"]
            e.emit(f"{ind}{path} = {cls}().wrap({path})  # node: {nid}, adapt[{i}] custom", tag)


def _emit_forward(e: Emitter, body: Body, ind: str, var_of_input: dict[str, str]) -> dict[str, str]:
    """Emit forward statements. Returns output-port ref → variable name."""
    inc = body.incoming()
    var: dict[str, str] = {}
    for nid in body.analysis.order:
        n = body.nodes[nid]
        t = n["type"]
        nt = REGISTRY[t]
        p = body.params(n)
        tag = body.scope + nid
        name = py_name(nid)
        sig = body.analysis.signatures[nid]
        args = {port: var[inc[f"{nid}.{port}"]] for port in sig["inputs"] if f"{nid}.{port}" in inc}
        if t == "Input":
            var[f"{nid}.out"] = var_of_input[nid]
            continue
        if t == "Output" or nt.loss:
            continue
        outs = sig["outputs"]
        if t not in ("Subgraph", "PythonModule"):  # optional outputs exist only when connected
            extra = {o.name for o in nt.outputs if o.optional}
            used = {src for src, _ in body.edges}
            outs = [o for o in outs if o not in extra or f"{nid}.{o}" in used]
        target = name if len(outs) == 1 else ", ".join(f"{name}_{o}" for o in outs)
        note = _shape_note(body.analysis, nid, outs[0]) if len(outs) == 1 and not body.symbolic else ""
        if n.get("disabled"):
            first = args.get(sig["inputs"][0]) if sig["inputs"] else None
            e.emit(f"{ind}{name} = {first}  # node: {nid}, disabled (ablation){note}", tag)
            var[f"{nid}.{outs[0]}"] = name
            continue
        if t == "Subgraph" and _uses_loop_emitter(p):
            body.blocks |= {"route_tokens"} if p.get("capacity", 1.0) < 1 else set()
            _emit_depth_loop(e, p, name, nid, tag, ind, target, [args[i] for i in sig["inputs"]], len(outs), note)
        elif t == "Subgraph":
            call_args = ", ".join(args[i] for i in sig["inputs"])
            if p["repeat"] == 1:
                e.emit(f"{ind}{target} = self.{name}({call_args})  # node: {nid}{note}", tag)
            else:
                carried = [args[i] for i in sig["inputs"][: len(outs)]]
                side = [args[i] for i in sig["inputs"][len(outs) :]]  # same value for every repeat
                e.emit(f"{ind}{target} = {', '.join(carried)}  # node: {nid}", tag)
                e.emit(f"{ind}for block in self.{name}:  # node: {nid}, {p['repeat']}×", tag)
                e.emit(f"{ind}    {target} = block({', '.join([target, *side])})  # node: {nid}{note}", tag)
        elif t == "PythonModule":
            call_args = ", ".join(f"{k}={v}" for k, v in args.items())
            if len(outs) == 1:
                e.emit(f"{ind}{name} = self.{name}({call_args})  # node: {nid}, python{note}", tag)
            else:
                e.emit(f"{ind}{name}_out = self.{name}({call_args})  # node: {nid}, python", tag)
                for o in outs:
                    e.emit(f"{ind}{name}_{o} = {name}_out[{o!r}]  # node: {nid}", tag)
        else:
            src = body.analysis.ports.get(f"{nid}.in")
            msrc = body.analysis.ports.get(f"{nid}.mask")
            rank = len(src.shape) if src is not None else None
            mrank = len(msrc.shape) if msrc is not None else None
            e.emit(f"{ind}{target} = {forward_expr(t, p, 'self.' + name, args, rank, mrank, outs)}  # node: {nid}{note}", tag)
        for o in outs:
            var[f"{nid}.{o}"] = name if len(outs) == 1 else f"{name}_{o}"
    return var


def _uses_loop_emitter(p: dict[str, Any]) -> bool:
    return bool(
        p.get("repeat_train")
        or p.get("grad_last")
        or p.get("exit_tol")
        or p.get("capacity", 1.0) < 1
        or (p["repeat"] > 1 and (p.get("tie_weights") or p.get("inject")))
    )


def _needs_cache_attr(nodes: dict[str, ir.Node]) -> bool:
    for n in nodes.values():
        if n["type"] != "Subgraph" or n.get("disabled"):
            continue
        p = expand_defaults("Subgraph", n.get("params", {}))
        if (p["repeat"] > 1 and p.get("tie_weights")) or p.get("exit_tol"):
            return True
    return False


def _emit_depth_loop(e: Emitter, p: dict[str, Any], name: str, nid: str, tag: str, ind: str, target: str,
                     args: list[str], n_out: int, note: str) -> None:
    """A Subgraph repeated with tied weights, input injection, recurrent depth, or Mixture-of-Depths."""
    carried, side = args[:n_out], args[n_out:]
    names = [v.strip() for v in target.split(",")]
    use_inject = bool(p.get("inject") and (p["repeat"] > 1 or p.get("repeat_train")))
    if use_inject:
        e.emit(f"{ind}{', '.join(f'{v}_x0' for v in names)} = {', '.join(carried)}  # node: {nid}, saved input for uniform injection", tag)
        inits = ", ".join(
            f"(torch.randn_like({v}_x0) * ({v}_x0.shape[-1] ** -0.5) if self.training else torch.zeros_like({v}_x0))" for v in names
        )
        e.emit(f"{ind}{target} = {inits}  # node: {nid}", tag)
    else:
        e.emit(f"{ind}{target} = {', '.join(carried)}  # node: {nid}", tag)
    steps = str(p["repeat"])
    if p.get("repeat_train"):
        lo, hi = p["repeat_train"]
        steps = f"{name}_steps"
        e.emit(f"{ind}{steps} = int(torch.randint({lo}, {hi + 1}, (), device='cpu')) if self.training else {p['repeat']}  # node: {nid}, recurrent depth", tag)
    elif p.get("exit_tol"):
        steps = f"{name}_steps"
        e.emit(f"{ind}{steps} = int(torch.randint(1, {p['repeat'] + 1}, (), device='cpu')) if self.training else {p['repeat']}  # node: {nid}, depth sampling for early exit", tag)
    blk = f"self.{name}" if p["tie_weights"] or p["repeat"] == 1 else f"self.{name}[k]"
    track_cache = bool(p["tie_weights"] and p["repeat"] > 1)
    need_cache = track_cache or bool(p.get("exit_tol"))
    loop_ind = ind
    if need_cache:
        e.emit(f"{ind}{name}_cache = self.kv_cache", tag)
    if track_cache:
        e.emit(f"{ind}{name}_prev_key = {name}_cache.get('step_key') if {name}_cache is not None else None", tag)
        e.emit(f"{ind}try:", tag)
        loop_ind = ind + "    "
    e.emit(f"{loop_ind}for k in range({steps}):  # node: {nid}", tag)
    if track_cache:
        e.emit(f"{loop_ind}    if {name}_cache is not None:", tag)
        e.emit(f"{loop_ind}        {name}_cache['step_key'] = ({name}_prev_key, {nid!r}, k)", tag)
    if use_inject:
        fed = []
        for ci, v in enumerate(names):
            attr = f"{name}_inject" if n_out == 1 else f"{name}_inject_{ci}"
            fed.append(
                f"self.{attr}(torch.cat([F.rms_norm({v}, ({v}.shape[-1],), eps=1e-6), F.rms_norm({v}_x0, ({v}_x0.shape[-1],), eps=1e-6)], dim=-1))"
            )
    else:
        fed = names
    if p.get("capacity", 1.0) < 1:
        call = f"route_tokens(self.{name}_router, {blk}, {fed[0]}, {literal(p['capacity'])})"
    else:
        call = f"{blk}({', '.join([*fed, *side])})"
    inner = loop_ind + "    "
    if p.get("grad_last"):
        e.emit(f"{inner}with torch.set_grad_enabled(torch.is_grad_enabled() and k >= max(0, {steps} - {p['grad_last']})):  # node: {nid}, truncated backprop", tag)
        inner += "    "
    e.emit(f"{inner}{name}_step = {call}  # node: {nid}{note}", tag)
    if p.get("exit_tol"):
        new, old = (f"{name}_step" if n_out == 1 else f"{name}_step[0]"), names[0]
        k_guard = " and k > 0" if use_inject else ""
        e.emit(f"{loop_ind}    if not self.training and {name}_cache is None{k_guard}:  # node: {nid}, convergence check", tag)
        e.emit(f"{loop_ind}        {name}_diff = ({new} - {old}).flatten(1).norm(dim=1)", tag)
        e.emit(f"{loop_ind}        {name}_base = {old}.flatten(1).norm(dim=1).clamp_min(1e-8)", tag)
        e.emit(f"{loop_ind}        if ({name}_diff <= {literal(p['exit_tol'])} * {name}_base).all():", tag)
        e.emit(f"{loop_ind}            {target} = {name}_step", tag)
        e.emit(f"{loop_ind}            break", tag)
    e.emit(f"{loop_ind}    {target} = {name}_step  # node: {nid}", tag)
    if track_cache:
        e.emit(f"{ind}finally:", tag)
        e.emit(f"{ind}    if {name}_cache is not None:", tag)
        e.emit(f"{ind}        if {name}_prev_key is None:", tag)
        e.emit(f"{ind}            {name}_cache.pop('step_key', None)", tag)
        e.emit(f"{ind}        else:", tag)
        e.emit(f"{ind}            {name}_cache['step_key'] = {name}_prev_key", tag)


@dataclass
class Compiled:
    model_py: str
    line_map: dict[int, str]
    inputs: dict[str, str]  # forward arg → dataset field (same name)
    targets: list[str]  # dataset fields used as loss targets when not connected
    outputs: dict[str, str]  # output name → port ref
    analysis: Analysis
    graph_hash: str


def compile_graph(graph: ir.Graph, analysis: Analysis | None = None, python=None) -> Compiled:
    graph = ir.migrate(graph)
    analysis = analysis or analyze(graph, python)
    if not analysis.ok:
        raise CodegenError(analysis)
    ghash = ir.content_hash(graph)
    e = Emitter()
    nodes = ir.node_index(graph)
    subs = graph.get("subgraphs") or {}
    used_subs = _used_subgraphs(graph["nodes"], subs)
    subclasses = {s: class_name(s) for s in used_subs}

    # Render bodies first (into separate emitters) to learn which blocks are needed.
    sub_emitters: list[tuple[Emitter, Body]] = []
    all_blocks: set[str] = set()
    user_code: dict[str, str] = {}
    for s in used_subs:
        se, sb = _render_subgraph(s, subs[s], analysis.subgraphs[s], subclasses[s], subclasses)
        sub_emitters.append((se, sb))
        all_blocks |= sb.blocks
        user_code |= sb.user_code

    body = Body(nodes, graph["edges"], analysis, "")
    me = Emitter()
    _render_model(me, body, graph, subclasses)
    all_blocks |= body.blocks
    user_code |= body.user_code

    # the name is free text: it must not end the docstring it is written into
    name = " ".join((graph.get("name") or "graph").split()).replace("\\", "/").replace('"', "'")
    e.emit(f'"""{name}, generated by Foreshock from graph {ghash[:12]}.')
    e.emit("")
    e.emit("Readable on purpose: edit it, or keep working on the canvas. Each line notes the")
    e.emit('node it came from (`# node: <id>`) and the inferred output shape."""')
    e.emit("")
    e.emit("import math")
    e.emit("")
    e.emit("import torch")
    e.emit("import torch.nn.functional as F")
    e.emit("from torch import nn")
    e.emit("")
    for b in BLOCKS:
        if b in all_blocks:
            _gap(e)
            e.emit(BLOCKS[b].strip("\n"))
    for cls, code in user_code.items():
        _gap(e)
        e.emit(f"# ---- user code: {cls}")
        e.emit(textwrap.dedent(code).strip("\n"))
    for se, _ in sub_emitters:
        _append(e, se)
    _append(e, me)

    inputs = _input_args(graph, analysis)
    targets = _target_fields(graph, analysis)
    outputs = _output_names(graph, analysis)
    return Compiled(e.source(), e.line_nodes, inputs, targets, outputs, analysis, ghash)


def _gap(e: Emitter) -> None:
    """Exactly two blank lines before the next top-level definition."""
    while e.lines and e.lines[-1] == "":
        e.lines.pop()
    e.emit("")
    e.emit("")


def _append(dst: Emitter, src: Emitter) -> None:
    _gap(dst)
    offset = len(dst.lines)
    dst.lines.extend(src.lines)
    for ln, node in src.line_nodes.items():
        dst.line_nodes[ln + offset] = node


def _used_subgraphs(nodes: list[ir.Node], subs: dict[str, Any]) -> list[str]:
    """Every body the model reaches, through nested Subgraph nodes too, each after the bodies it uses
    (a class must be defined before the class that builds it). The validator has ruled out cycles."""
    out: list[str] = []

    def visit(name: str) -> None:
        if name in out:
            return
        for m in sorted(m["params"]["graph"] for m in subs[name]["nodes"] if m["type"] == "Subgraph"):
            visit(m)
        out.append(name)

    for name in sorted({n["params"]["graph"] for n in nodes if n["type"] == "Subgraph"}):
        visit(name)
    return out


def _render_subgraph(name: str, body_def: dict[str, Any], analysis: Analysis, cls: str, subclasses: dict[str, str]) -> tuple[Emitter, Body]:
    e = Emitter()
    nodes = {n["id"]: n for n in body_def["nodes"]}
    bparams = body_def.get("params") or {}
    body = Body(nodes, body_def["edges"], analysis, f"{name}/", symbolic=bool(bparams))
    in_ids = [n["id"] for n in body_def["nodes"] if n["type"] == "Input"]
    out_ids = [n["id"] for n in body_def["nodes"] if n["type"] == "Output"]
    e.emit(f"class {cls}(nn.Module):")
    doc = body_def.get("doc") or f"Subgraph {name!r}."
    e.emit(f'    """{doc}"""')
    e.emit("")
    if _needs_cache_attr(nodes):
        e.emit("    kv_cache = None")
        e.emit("")
    sig = "".join(f", {k}={literal(v)}" for k, v in bparams.items())
    e.emit(f"    def __init__(self{sig}):")
    e.emit("        super().__init__()")
    n0 = len(e.lines)
    _emit_init(e, body, subclasses, "        ")
    if len(e.lines) == n0:
        e.emit("        pass")
    e.emit("")
    args = ", ".join(py_name(i) for i in in_ids)
    e.emit(f"    def forward(self, {args}):")
    var = _emit_forward(e, body, "        ", {i: py_name(i) for i in in_ids})
    inc = body.incoming()
    rets = [var[inc[f"{o}.in"]] for o in out_ids]
    e.emit(f"        return {', '.join(rets)}")
    return e, body


def _input_args(graph: ir.Graph, analysis: Analysis) -> dict[str, str]:
    out = {}
    for nid in analysis.order:
        n = ir.node_index(graph)[nid]
        if n["type"] == "Input":
            f = expand_defaults("Input", n.get("params", {}))["field"]
            out[f] = nid
    return out


def _target_fields(graph: ir.Graph, analysis: Analysis) -> list[str]:
    nodes = ir.node_index(graph)
    connected = {dst for _, dst in graph["edges"]}
    fields = []
    for lid in analysis.losses:
        n = nodes[lid]
        if "target" in analysis.signatures[lid]["optional"] and f"{lid}.target" not in connected:
            f = expand_defaults(n["type"], n.get("params", {}))["target_field"]
            if f not in fields:
                fields.append(f)
    return fields


def _output_names(graph: ir.Graph, analysis: Analysis) -> dict[str, str]:
    """Model output name → the port ref whose tensor it is."""
    nodes = ir.node_index(graph)
    names: dict[str, str] = {}
    for e in graph["edges"]:
        dn, dp = ir.split_ref(e[1])
        t = REGISTRY.get(nodes[dn]["type"]) if dn in nodes else None
        if t is None:
            continue
        if t.name == "Output":
            names.setdefault(dn, e[0])
        elif t.loss and dp != "target":
            sn, sp = ir.split_ref(e[0])
            if nodes[sn]["type"] == "Input":
                continue
            names.setdefault(sn if len(analysis.signatures[sn]["outputs"]) == 1 else f"{sn}_{sp}", e[0])
    return names


def _render_model(e: Emitter, body: Body, graph: ir.Graph, subclasses: dict[str, str]) -> None:
    analysis = body.analysis
    inputs = _input_args(graph, analysis)
    targets = [f for f in _target_fields(graph, analysis) if f not in inputs]
    e.emit("class Model(nn.Module):")
    in_doc = ", ".join(f"{f} ({fmt_shape(analysis.ports[f'{nid}.out'].shape)})" for f, nid in inputs.items())
    e.emit(f'    """Inputs: {in_doc}. Returns a dict of outputs; includes "loss" when targets are given."""')
    e.emit("")
    if _needs_cache_attr(body.nodes):
        e.emit("    kv_cache = None")
        e.emit("")
    e.emit("    def __init__(self):")
    e.emit("        super().__init__()")
    n0 = len(e.lines)
    _emit_init(e, body, subclasses, "        ")
    if len(e.lines) == n0:
        e.emit("        pass")
    e.emit("")
    sig = ", ".join([*inputs] + [f"{t}=None" for t in targets])
    e.emit(f"    def forward(self, {sig}, **unused):")
    var_of_input = {}
    for f, nid in inputs.items():
        var_of_input[nid] = py_name(f)
    var = _emit_forward(e, body, "        ", var_of_input)

    inc = body.incoming()
    nodes = body.nodes
    outs = []
    for oname, ref in _output_names(graph, analysis).items():
        outs.append((oname, var[ref]))
    items = ", ".join(f"{k!r}: {v}" for k, v in outs)
    e.emit(f"        out = {{{items}}}")

    losses = analysis.losses
    if losses:
        conds = []
        for lid in losses:
            if "target" in analysis.signatures[lid]["optional"] and f"{lid}.target" not in inc:
                f = expand_defaults(nodes[lid]["type"], nodes[lid].get("params", {}))["target_field"]
                if f not in inputs and f not in conds:
                    conds.append(f)
        guard = " and ".join(f"{c} is not None" for c in conds)
        ind = "        "
        if guard:
            e.emit(f"        if {guard}:")
            ind = "            "
        terms = []
        for lid in losses:
            n = nodes[lid]
            p = expand_defaults(n["type"], n.get("params", {}))
            sig_in = analysis.signatures[lid]["inputs"]
            args = {}
            for port in sig_in:
                ref = f"{lid}.{port}"
                if ref in inc:
                    args[port] = var[inc[ref]]
                elif port == "target":
                    args[port] = py_name(p["target_field"])
            lname = py_name(lid)
            if n["type"] == "CrossEntropy" and p.get("z_loss"):
                ls = f", label_smoothing={literal(p['label_smoothing'])}" if p["label_smoothing"] else ""
                ign = p.get("ignore_index", -100)
                ls += f", ignore_index={ign}" if ign != -100 else ""
                k = p.get("shift", 0)
                lg = f"{args['logits']}[:, :-{k}]" if k else args["logits"]
                tg = f"{args['target']}[:, {k}:]" if k else args["target"]
                e.emit(f"{ind}_logits = {lg}.flatten(0, -2).float()  # node: {lid}", lid)
                e.emit(f"{ind}_targets = {tg}.flatten()  # node: {lid}", lid)
                e.emit(f"{ind}{lname} = F.cross_entropy(_logits, _targets{ls}) + {literal(p['z_loss'])} * _logits.logsumexp(-1)[_targets != {ign}].pow(2).mean()  # node: {lid}", lid)
            else:
                e.emit(f"{ind}{lname} = {loss_expr(n['type'], p, args)}  # node: {lid}", lid)
            if n["type"] in LOSS_BLOCKS:
                body.blocks.add(LOSS_BLOCKS[n["type"]])
            if len(losses) > 1:
                e.emit(f"{ind}out[{lid!r}] = {lname}", lid)
            terms.append(lname if p["weight"] == 1 else f"{literal(p['weight'])} * {lname}")
        e.emit(f"{ind}out['loss'] = {' + '.join(terms)}")
    e.emit("        return out")
