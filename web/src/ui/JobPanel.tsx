import { useEffect, useState } from "react";
import { Select } from "./Select";
import { api, type Budget, type DataPreview, type HfInspect, type NightCheck } from "../api/client";
import { TYPES } from "../ir/registry";
import { reshapeInput } from "../ir/smart";
import { nightKey, useAnalysis, useIssues, useStore } from "../state/store";
import { DiffList } from "./DiffList";
import { expandGrid, parseGrid, runSteps, withSeeds } from "./grid";
import { Field, FixButtons, Row, Section, fmtCount } from "./Inspector";

const num = (v: string) => (v.trim() === "" ? undefined : Number.isNaN(Number(v)) ? v : Number(v));

/** Share of trainable parameters; LoRA-sized fractions keep two decimals instead of rounding to 0.0%. */
export const fmtPct = (pct: number) => (pct === 0 || pct >= 0.1 ? `${pct.toFixed(1)}%` : pct >= 0.01 ? `${pct.toFixed(2)}%` : "<0.01%");

function TrainField({ k, label, path, placeholder }: { k: string; label?: string; path?: string; placeholder?: string }) {
  const train = useStore((s) => s.job().train);
  const setJob = useStore((s) => s.setJob);
  const keys = (path ? `${path}.${k}` : k).split(".");
  let v: any = train;
  for (const x of keys) v = v?.[x];
  const commit = (s: string) => {
    const next = structuredClone(train);
    let o: any = next;
    for (const x of keys.slice(0, -1)) o = o[x] = o[x] ?? {};
    const val = num(s);
    if (val === undefined) delete o[keys[keys.length - 1]];
    else o[keys[keys.length - 1]] = val;
    setJob("train", next);
  };
  return (
    <Row label={label ?? k}>
      <Field mono value={v === undefined || v === null ? "" : String(v)} placeholder={placeholder ?? "default"} onCommit={commit} />
    </Row>
  );
}

function TrainSelect({ k, options, path, label }: { k: string; options: string[]; path?: string; label?: string }) {
  const train = useStore((s) => s.job().train);
  const setJob = useStore((s) => s.setJob);
  const v = path ? train[path]?.[k] : train[k];
  return (
    <Row label={label ?? k}>
      <Select
        value={v ?? ""}
        options={[{ value: "", label: "default" }, ...options]}
        ariaLabel={label ?? k}
        onChange={(val) => {
          const next = structuredClone(train);
          const target = path ? (next[path] = { ...(next[path] ?? {}) }) : next;
          if (val === "") delete target[k];
          else target[k] = val;
          setJob("train", next);
        }}
      />
    </Row>
  );
}

function TrainJson({ k, label, hint }: { k: string; label: string; hint: string }) {
  const train = useStore((s) => s.job().train);
  const setJob = useStore((s) => s.setJob);
  const [bad, setBad] = useState(false);
  return (
    <div className="mb-2">
      <div className="mb-1 text-small text-muted" title={hint}>
        {label}
      </div>
      <textarea
        key={JSON.stringify(train[k] ?? null)}
        rows={3}
        className="num !text-[11px]"
        style={{ borderColor: bad ? "var(--error)" : undefined }}
        defaultValue={train[k] ? JSON.stringify(train[k], null, 1) : ""}
        placeholder={hint}
        onBlur={(e) => {
          const t = e.target.value.trim();
          try {
            const next = { ...train };
            if (t) next[k] = JSON.parse(t);
            else delete next[k];
            setBad(false);
            setJob("train", next);
          } catch {
            setBad(true);
          }
        }}
        aria-label={label}
      />
    </div>
  );
}

function InitPanel() {
  const init = useStore((s) => s.job().init) ?? {}; // default outside the selector: a fresh {} each call would loop
  const setJob = useStore((s) => s.setJob);
  return (
    <Section title="Start from">
      <Row label="weights" hint="safetensors or .pt with the model's parameter names (foreshock import writes these)">
        <Field mono value={init.weights ?? ""} placeholder="random initialisation" onCommit={(v) => setJob("init", v ? { weights: v } : {})} />
      </Row>
      <p className="m-0 mt-1 text-label text-muted">LoRA and adapters start fresh; every other tensor must be in the file.</p>
    </Section>
  );
}

function TrainBool({ k }: { k: string }) {
  const train = useStore((s) => s.job().train);
  const setJob = useStore((s) => s.setJob);
  return (
    <Row label={k}>
      <input type="checkbox" checked={!!train[k]} onChange={(e) => setJob("train", { ...train, [k]: e.target.checked })} />
    </Row>
  );
}

const SOURCE_FIELDS: Record<string, string[]> = {
  mnist: ["limit"],
  synthetic: ["kind", "n", "dim", "classes", "length", "vocab", "seed"],
  text: ["uri", "length", "tokenizer"],
  tokens: ["uri", "length", "dtype"],
  csv: ["uri", "fields"],
  parquet: ["uri", "fields"],
  safetensors: ["uri"],
  hf: ["uri", "subset", "split_name", "task", "tokenizer", "length", "size", "fields", "limit"],
  imagefolder: ["uri", "size", "mode"],
  sft: ["tokenizer", "records", "uri", "repeat", "system"],
  triplets: ["tokenizer", "records", "uri", "max_length"],
  preference: ["tokenizer", "records", "uri", "repeat", "system"],
};

const JSON_FIELDS = new Set(["fields", "records"]);

const DATA_PRESETS: { label: string; tip: string; data: Record<string, any> }[] = [
  {
    label: "TinyShakespeare",
    tip: "Karpathy TinyShakespeare over HTTPS (cached locally, char-level or add tokenizer)",
    data: { source: "text", uri: "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt", length: 128 },
  },
  {
    label: "WikiText-2",
    tip: "Hugging Face wikitext-2-raw-v1, GPT-2 BPE next-token windows",
    data: { source: "hf", uri: "wikitext", subset: "wikitext-2-raw-v1", split_name: "train", task: "lm", tokenizer: "gpt2", length: 128 },
  },
  {
    label: "TinyStories",
    tip: "Hugging Face roneneldan/TinyStories, GPT-2 BPE next-token windows (streamed)",
    data: { source: "hf", uri: "roneneldan/TinyStories", split_name: "train", task: "lm", tokenizer: "gpt2", length: 128, limit: 2000 },
  },
  {
    label: "CIFAR-10",
    tip: "Hugging Face uoft-cs/cifar10 (3×32×32 RGB images, 10 classes)",
    data: { source: "hf", uri: "uoft-cs/cifar10", split_name: "train" },
  },
  {
    label: "MNIST",
    tip: "Handwritten digits (1×28×28, 10 classes)",
    data: { source: "mnist" },
  },
];

function cleanUri(raw: string): string {
  const s = raw.trim();
  const m = /^\[[^\]]*\]\(([^)\s]+)\)$/.exec(s);
  return m ? m[1].trim() : s;
}

function isRemoteUri(uri: unknown): boolean {
  if (typeof uri !== "string") return false;
  const s = cleanUri(uri);
  return s.startsWith("http://") || s.startsWith("https://");
}

function DataPanel() {
  const data = useStore((s) => s.job().data);
  const setJob = useStore((s) => s.setJob);
  const daemon = useStore((s) => s.daemon);
  const src = data.source ?? "synthetic";
  const [hfInfo, setHfInfo] = useState<{ busy: boolean; res?: HfInspect }>({ busy: false });
  useEffect(() => setHfInfo({ busy: false }), [src, data.uri, data.subset, data.split_name]);

  const set = (k: string, v: any) => {
    const next = { ...data };
    if (v === undefined || v === "") delete next[k];
    else next[k] = v;
    setJob("data", next);
  };

  const inspectHf = () => {
    if (!data.uri || daemon !== "online") return;
    setHfInfo({ busy: true });
    api
      .hfInspect(data)
      .then((res) => setHfInfo({ busy: false, res }))
      .catch((e) => setHfInfo({ busy: false, res: { ok: false, error: e.message ?? String(e) } }));
  };

  const mapField = (target: "x" | "y", col: string) => {
    const cur = typeof data.fields === "object" && data.fields ? { ...data.fields } : {};
    cur[target] = col;
    set("fields", cur);
  };

  const hintFor = (k: string): string | undefined => {
    if (k === "fields") return 'Optional JSON: {"x": "text"} or {"x": "img", "y": "label"}. Leave empty to auto-detect on hf.';
    if (k === "records")
      return 'JSON list: {"prompt", "completion"} (sft), {"prompt", "chosen", "rejected"} (preference), {"anchor", "positive", "negative"} (triplets)';
    if (k === "uri")
      return src === "hf"
        ? "Hugging Face dataset repo id (e.g. wikitext, uoft-cs/cifar10, roneneldan/TinyStories)"
        : "Local path, file:// or http(s):// URL (downloaded and cached automatically)";
    if (k === "tokenizer") return "Hugging Face tokenizer name or path (e.g. gpt2); omit on text/lm for character-level";
    if (k === "task") return "auto detects LM, classification, images, or numeric arrays from columns";
    if (k === "size") return "Optional resize for PIL image columns (e.g. 32 for 32×32)";
    return undefined;
  };

  const placeholderFor = (k: string): string => {
    if (k === "kind") return "classification | reverse";
    if (k === "uri") return src === "hf" ? "wikitext or org/dataset" : "path or https://...";
    if (k === "split_name") return "train";
    if (k === "tokenizer") return src === "text" || src === "hf" ? "optional (e.g. gpt2)" : "e.g. gpt2";
    if (k === "length") return "128";
    if (k === "size") return "optional (e.g. 32)";
    if (k === "fields") return src === "hf" ? "auto" : '{"x": "col", "y": "label"}';
    return "";
  };

  return (
    <Section title="Data">
      <div className="mb-2 flex flex-wrap items-center gap-1">
        <span className="mr-1 text-label text-muted">presets</span>
        {DATA_PRESETS.map((p) => (
          <button
            key={p.label}
            className="!h-5 !px-1.5 text-label"
            title={p.tip}
            onClick={() => setJob("data", { ...p.data, split: data.split })}
          >
            {p.label}
          </button>
        ))}
      </div>
      <Row label="source">
        <Select value={src} options={Object.keys(SOURCE_FIELDS)} onChange={(v) => setJob("data", { source: v, split: data.split })} ariaLabel="data source" />
      </Row>
      {SOURCE_FIELDS[src].map((k) => (
        <Row key={k} label={k} hint={hintFor(k)}>
          {k === "task" && src === "hf" ? (
            <Select
              value={String(data.task ?? "auto")}
              options={["auto", "lm", "classify", "raw"]}
              ariaLabel="hf task"
              onChange={(v) => set("task", v === "auto" ? undefined : v)}
            />
          ) : (
            <Field
              mono
              value={data[k] === undefined ? "" : typeof data[k] === "object" ? JSON.stringify(data[k]) : String(data[k])}
              placeholder={placeholderFor(k)}
              onCommit={(v) => {
                if (JSON_FIELDS.has(k)) {
                  try {
                    set(k, v ? JSON.parse(v) : undefined);
                  } catch {
                    /* keep */
                  }
                } else if (k === "uri") {
                  const cleaned = cleanUri(v);
                  set(k, cleaned || undefined);
                } else set(k, num(v) ?? (v || undefined));
              }}
            />
          )}
        </Row>
      ))}
      {src === "hf" && (
        <div className="mt-2 mb-2 border-t border-line pt-2">
          <div className="flex items-center justify-between gap-2">
            <span className="text-label text-muted">Hugging Face schema</span>
            <button
              className="!h-5 !px-2 text-label"
              disabled={!data.uri || hfInfo.busy || daemon !== "online"}
              onClick={inspectHf}
              title="Stream 1 row from the Hub to inspect subsets, splits, and column types"
            >
              {hfInfo.busy ? "inspecting…" : "Inspect columns"}
            </button>
          </div>
          {hfInfo.res?.error && <p className="num m-0 mt-1 text-label text-error">{hfInfo.res.error}</p>}
          {hfInfo.res?.ok && (
            <div className="mt-1.5 flex flex-col gap-1.5 text-label">
              {!!hfInfo.res.subsets?.length && (
                <div className="flex flex-wrap items-center gap-1">
                  <span className="text-muted">subsets</span>
                  {hfInfo.res.subsets.slice(0, 8).map((s) => (
                    <button
                      key={s}
                      className="link num"
                      style={{ color: data.subset === s ? "var(--ink)" : undefined, fontWeight: data.subset === s ? 500 : 400 }}
                      onClick={() => set("subset", s)}
                    >
                      {s}
                    </button>
                  ))}
                </div>
              )}
              {!!hfInfo.res.splits?.length && (
                <div className="flex flex-wrap items-center gap-1">
                  <span className="text-muted">splits</span>
                  {hfInfo.res.splits.map((s) => (
                    <button
                      key={s}
                      className="link num"
                      style={{ color: (data.split_name ?? hfInfo.res?.split) === s ? "var(--ink)" : undefined }}
                      onClick={() => set("split_name", s)}
                    >
                      {s}
                    </button>
                  ))}
                </div>
              )}
              {!!hfInfo.res.columns?.length && (
                <div className="flex flex-col gap-0.5">
                  {hfInfo.res.columns.map((c) => (
                    <div key={c.name} className="num flex items-baseline justify-between gap-2" title={c.sample}>
                      <span className="truncate text-ink">
                        {c.name} <span className="text-muted">{c.kind}</span>
                      </span>
                      <span className="flex shrink-0 gap-1.5">
                        <button className="link" onClick={() => mapField("x", c.name)} title={`Map ${c.name} to field x`}>
                          set x
                        </button>
                        <button className="link" onClick={() => mapField("y", c.name)} title={`Map ${c.name} to field y`}>
                          set y
                        </button>
                      </span>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}
        </div>
      )}
      <Row label="val split">
        <Field mono value={String(data.split?.val ?? 0.1)} onCommit={(v) => set("split", { ...(data.split ?? {}), val: Number(v) })} />
      </Row>
      <p className="m-0 mt-1 text-label text-muted">Inputs bind to dataset fields by name (Input.field); unconnected loss targets read field y.</p>
    </Section>
  );
}

/** A data change the daemon proposed (generated sources only), applied as is. */
function DataFix({ fix }: { fix: { label: string; patch: Record<string, unknown> } }) {
  const data = useStore((s) => s.job().data);
  const setJob = useStore((s) => s.setJob);
  const what = Object.entries(fix.patch).map(([k, v]) => `${k} ${v}`).join(", ");
  return (
    <span className="mt-1 flex pl-4">
      <button className="!h-5 !px-1.5 text-label" onClick={() => setJob("data", { ...data, ...fix.patch })}>
        {fix.label} ({what})
      </button>
    </span>
  );
}

/** Ways to make data and graph agree: change the Input, or (for generated data) the data. */
function MismatchFix({ node, have }: { node: string; have: number[] }) {
  const apply = useStore((s) => s.apply);
  const data = useStore((s) => s.job().data);
  const setJob = useStore((s) => s.setJob);
  const graph = useStore((s) => s.graph());
  const params = graph.nodes.find((n) => n.id === node)?.params as any;
  const want = params?.shape?.slice(1) ?? [];
  const synth = (data.source ?? "synthetic") === "synthetic" && have.length === 1 && want.length === 1 && typeof want[0] === "number";
  // an integer Input reads token ids: generated data has to be token sequences, whatever kind it was
  const tokens = params?.dtype === "i64" || params?.dtype === "i32" || (data.kind ?? "classification") === "reverse";
  const key = tokens ? "length" : "dim";
  return (
    <span className="mt-1 flex flex-wrap gap-1 pl-4">
      <button className="!h-5 !px-1.5 text-label" onClick={() => apply(`fit ${node} to the data`, (g) => reshapeInput(g, node, have))}>
        Set {node} to [{have.join(", ")}]
      </button>
      {synth && (
        <button
          className="!h-5 !px-1.5 text-label"
          onClick={() => setJob("data", { ...data, ...(tokens ? { kind: "reverse" } : {}), [key]: want[0] })}
        >
          Generate {key} {want[0]}
        </button>
      )}
    </span>
  );
}

function PreviewPanel({ preview, refresh }: { preview: PreviewState; refresh: () => void }) {
  const r = preview.result;
  return (
    <Section
      title="What the model will see"
      aside={
        <button className="link text-label" onClick={refresh} disabled={preview.busy}>
          {preview.busy ? "loading…" : r ? "reload" : "load preview"}
        </button>
      }
    >
      {!r && !preview.busy && (
        <div className="flex flex-wrap items-center gap-2">
          <p className="m-0 text-small text-muted">{preview.why ?? "Load a few samples to check them against the graph."}</p>
          <button onClick={refresh}>Load preview</button>
        </div>
      )}
      {r?.error && <p className="num m-0 text-small text-error">{r.error}</p>}
      {r?.fields && (
        <>
          <DataSummary r={r} />
          {!!r.samples?.length && (
            <div className="mt-2 overflow-x-auto">
              <table className="num w-full border-collapse text-small" data-testid="data-samples">
                <thead>
                  <tr className="text-left text-label text-muted">
                    <th className="py-0.5 pr-3 font-normal">#</th>
                    {r.fields.map((f) => (
                      <th key={f.name} className="py-0.5 pr-3 font-normal" title={`${f.dtype} [${f.shape.join(", ")}] per sample`}>
                        {f.name} <span className="opacity-70">{f.dtype}{f.shape.length ? `[${f.shape.join(",")}]` : ""}</span>
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {r.samples.map((row, i) => (
                    <tr key={i} className="border-t border-line">
                      <td className="py-0.5 pr-3 text-muted">{i}</td>
                      {r.fields!.map((f) => (
                        <td key={f.name} className="whitespace-nowrap py-0.5 pr-3">
                          {row[f.name]}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </>
      )}
      {!!r?.checks?.length && (
        <ul className="m-0 mt-2 flex list-none flex-col gap-0.5 p-0 text-small">
          {r.checks.map((c, i) => (
            <li key={i} className="num" style={{ color: c.ok ? undefined : "var(--error)" }}>
              {c.ok ? "✓ " : "✕ "}
              {c.message}
              {!c.ok && c.node && c.have && <MismatchFix node={c.node} have={c.have} />}
              {!c.ok && c.data_fix && <DataFix fix={c.data_fix} />}
            </li>
          ))}
        </ul>
      )}
    </Section>
  );
}

const fmtNum = (v: number | null | undefined) => (v == null ? "—" : Number.isInteger(v) ? String(v) : v.toPrecision(3));

/** Split sizes, then one line per field: range, distinct values for integer fields, non-finite counts. */
function DataSummary({ r }: { r: DataPreview }) {
  const sp = r.split;
  return (
    <div className="num grid grid-cols-[auto_1fr] gap-x-3 gap-y-0.5 text-small">
      {sp && (
        <>
          <span className="text-muted">split</span>
          <span>
            {sp.exact ? "" : "≥ "}
            {sp.train.toLocaleString()} train / {sp.val.toLocaleString()} val
            <span className="text-muted">, checked on {r.capped ? `the first ${r.rows}` : r.rows} rows</span>
          </span>
        </>
      )}
      {r.fields!.map((f) => {
        const s = f.stats ?? {};
        const bad = (s.nan ?? 0) + (s.inf ?? 0);
        return (
          <div key={f.name} className="contents">
            <span className="text-muted">{f.name}</span>
            <span>
              {fmtNum(s.min)} to {fmtNum(s.max)}
              {s.unique != null && <span className="text-muted">, {s.unique} distinct</span>}
              {s.nan != null &&
                (bad ? <span style={{ color: "var(--error)" }}>, {s.nan} NaN, {s.inf} Inf</span> : <span className="text-muted">, finite</span>)}
            </span>
          </div>
        );
      })}
    </div>
  );
}

interface PreviewState {
  busy: boolean;
  result?: DataPreview;
  why?: string;
}

/** Sources that are cheap enough to preview on every change; remote URLs and HF wait for a click. */
const AUTO_PREVIEW = new Set(["synthetic", "mnist", "csv", "parquet", "safetensors", "text", "tokens", "sft", "triplets", "preference"]);
const previewCache = new Map<string, DataPreview>();

function canAutoPreview(data: Record<string, any>): boolean {
  const src = data.source ?? "synthetic";
  if (!AUTO_PREVIEW.has(src)) return false;
  if (isRemoteUri(data.uri)) return false;
  return true;
}

function usePreview(): [PreviewState, () => void] {
  const data = useStore((s) => s.job().data);
  const graph = useStore((s) => s.graph());
  const daemon = useStore((s) => s.daemon);
  const key = JSON.stringify([data, graph.nodes, graph.edges]);
  const [state, setState] = useState<PreviewState>(() => ({ busy: false, result: previewCache.get(key) }));
  const load = () => {
    if (daemon !== "online") return setState({ busy: false, why: "The daemon is offline; start it with foreshock serve." });
    setState((s) => ({ ...s, busy: true }));
    api
      .dataPreview(data, graph)
      .then((r) => {
        previewCache.set(key, r);
        setState({ busy: false, result: r });
      })
      .catch((e) => setState({ busy: false, result: { ok: false, error: e.message ?? String(e) } }));
  };
  useEffect(() => {
    const hit = previewCache.get(key);
    if (hit) return setState({ busy: false, result: hit });
    const auto = canAutoPreview(data);
    setState({ busy: false, why: auto ? undefined : "This source fetches remote data; click Load preview when ready." });
    if (!auto || daemon !== "online") return;
    const t = setTimeout(load, 500);
    return () => clearTimeout(t);
  }, [key, daemon]);
  return [state, load];
}


function Check({ ok, pending, children, action }: { ok: boolean; pending?: boolean; children: React.ReactNode; action?: React.ReactNode }) {
  return (
    <li className="grid grid-cols-[16px_1fr_auto] items-baseline gap-1 text-small">
      <span aria-hidden style={{ color: pending ? "var(--muted)" : ok ? "var(--ink)" : "var(--error)" }}>
        {pending ? "·" : ok ? "✓" : "✕"}
      </span>
      <span className={ok || pending ? "" : "text-ink"}>{children}</span>
      {action}
    </li>
  );
}

/** "Ready to train?": what is missing, each item linking to the stage that fixes it, and Run. */
function Readiness({ preview }: { preview: PreviewState }) {
  const view = useStore((s) => s.view);
  const go = useStore((s) => s.setView);
  const graph = useStore((s) => s.graph());
  const daemon = useStore((s) => s.daemon);
  const run = useStore((s) => s.run);
  const analysis = useAnalysis();
  const errors = useIssues().filter((i) => i.severity === "error");
  const hasInput = graph.nodes.some((n) => n.type === "Input");
  const hasLoss = analysis.losses.length > 0 || graph.nodes.some((n) => TYPES[n.type]?.loss);
  const r = preview.result;
  const dataOk = !!r && r.ok && !r.error;
  const ready = hasInput && hasLoss && !errors.length && daemon === "online" && (dataOk || !r);
  const fail = r?.error ?? r?.checks?.find((c) => !c.ok)?.message;
  const night = useStore((s) => s.night[nightKey(s)]);
  return (
    <Section title="Ready to train?">
      <ul className="m-0 flex list-none flex-col gap-1 p-0">
        <Check ok={hasInput}>{hasInput ? "graph has an input" : "add an Input node"}</Check>
        <Check ok={hasLoss}>{hasLoss ? "graph has a loss" : "add a loss (CrossEntropy, MSE…) after the output"}</Check>
        <Check ok={!errors.length}>{errors.length ? `${errors.length} error${errors.length > 1 ? "s" : ""} in the graph, listed below` : "graph validates"}</Check>
        <Check
          ok={dataOk}
          pending={!r}
          action={
            view !== "data" && (
              <button className="link text-label" onClick={() => go("data")}>
                Data
              </button>
            )
          }
        >
          {preview.busy ? "checking the data…" : !r ? "data not checked yet" : dataOk ? "data fits the inputs" : fail}
        </Check>
        <Check ok={daemon === "online"}>{daemon === "online" ? "daemon online" : "daemon offline: foreshock serve"}</Check>
        <Check
          ok={!!night && night !== "busy" && night.verdict === "ok"}
          pending={!night || night === "busy" || night.verdict === "unchecked"}
          action={
            view !== "train" && (
              <button className="link text-label" onClick={() => go("train")}>
                Train
              </button>
            )
          }
        >
          {night === "busy" ? "goodnight is checking…" : !night ? "not checked for a long run (optional)" : NIGHT[night.verdict]}
        </Check>
      </ul>
      <div className="mt-3 flex items-center gap-2">
        <button className="primary" onClick={() => run()} disabled={!ready}>
          Run
        </button>
        {view !== "train" && (
          <button className="link text-label" onClick={() => go("train")}>
            training settings
          </button>
        )}
      </div>
    </Section>
  );
}

function VariantsPanel() {
  const project = useStore((s) => s.project);
  const switchVariant = useStore((s) => s.switchVariant);
  const v = project.variants[project.active];
  const [diff, setDiff] = useState<any>(null);
  const daemon = useStore((s) => s.daemon);
  useEffect(() => {
    setDiff(null);
    if (!v.parent || !project.variants[v.parent] || daemon !== "online") return;
    const t = setTimeout(() => api.diff(project.variants[v.parent!].graph, v.graph).then(setDiff).catch(() => undefined), 300);
    return () => clearTimeout(t);
  }, [v.graph, v.parent, daemon]);
  return (
    <Section title="Variants">
      {Object.entries(project.variants).map(([name, x]) => (
        <div key={name} className="flex items-baseline justify-between text-small">
          <button className="link" style={{ color: name === project.active ? "var(--ink)" : undefined }} onClick={() => switchVariant(name)}>
            {name === project.active ? "● " : ""}
            {name}
          </button>
          <span className="text-muted">{x.parent ? `from ${x.parent}` : "root"}</span>
        </div>
      ))}
      {Object.entries(project.variants).filter(([n, x]) => x.note && n !== project.active).length > 0 && <div className="h-2" />}
      {Object.entries(project.variants).map(([name, x]) => (
        x.note && name !== project.active ? (
          <p key={`note-${name}`} className="m-0 text-label text-muted">
            <span className="text-ink">{name}</span>: {x.note}
          </p>
        ) : null
      ))}
      {diff && (
        <div className="mt-2">
          <div className="mb-1 text-label text-muted">changes vs {v.parent}</div>
          <DiffList diff={diff} />
        </div>
      )}
    </Section>
  );
}

function ShuffleToggle() {
  const train = useStore((s) => s.job().train);
  const setJob = useStore((s) => s.setJob);
  return <input type="checkbox" checked={train.shuffle !== false} onChange={(e) => setJob("train", { ...train, shuffle: e.target.checked })} />;
}

/** Model stage, nothing selected: is it ready, the project, this variant, its issues and the other variants. */
export function ModelOverview() {
  const graph = useStore((s) => s.graph());
  const apply = useStore((s) => s.apply);
  const select = useStore((s) => s.select);
  const setScope = useStore((s) => s.setScope);
  const remote = useStore((s) => s.remote);
  const analysis = useAnalysis();
  const issues = useIssues().filter((i) => i.severity !== "peer");
  const t = analysis.totals;
  const project = useStore((s) => s.project);
  const setDescription = useStore((s) => s.setDescription);
  const setNote = useStore((s) => s.setNote);
  const variant = project.variants[project.active];
  const [preview] = usePreview();
  return (
    <div>
      <Readiness preview={preview} />
      <Section title="Project">
        <textarea
          key={project.slug}
          rows={3}
          placeholder="What this project is about"
          defaultValue={project.description ?? ""}
          onBlur={(e) => e.target.value !== (project.description ?? "") && setDescription(e.target.value)}
          aria-label="Project description"
        />
      </Section>
      <div className="border-t border-line px-4 pt-3 pb-3">
        <div className="mb-1 text-label text-muted">variant {project.active}</div>
        <Field value={graph.name ?? ""} placeholder="graph name" onCommit={(v) => apply("rename graph", (g) => ({ ...g, name: v }))} />
        <textarea
          key={`${project.slug}/${project.active}`}
          className="mt-2"
          rows={2}
          placeholder="Note: what this variant changes and why"
          defaultValue={variant.note ?? ""}
          onBlur={(e) => e.target.value !== (variant.note ?? "") && setNote(e.target.value)}
          aria-label="Variant note"
        />
        <div className="num mt-2 grid grid-cols-2 gap-y-1 text-small">
          <span className="text-muted">parameters</span>
          <span>{fmtCount(t.total)}{t.known ? "" : "+"}</span>
          <span className="text-muted">trainable</span>
          <span>
            {fmtCount(t.trainable)}
            {t.total ? <span className="text-muted">, {fmtPct((100 * t.trainable) / t.total)}</span> : null}
          </span>
          <span className="text-muted">hash</span>
          <span title={remote?.hash ?? ""}>{remote?.hash?.slice(0, 12) ?? "—"}</span>
        </div>
      </div>
      <Section title={issues.length ? `Issues (${issues.length})` : "Issues"}>
        {!issues.length && <p className="m-0 text-small text-muted">Graph validates.</p>}
        {issues.map((i, k) => (
          <div key={k} className="mb-1">
          <button
            className="link block w-full truncate text-left text-small"
            style={{ color: i.severity === "error" ? "var(--error)" : undefined }}
            title={i.message}
            onClick={() => {
              if (!i.node) return;
              const [scope] = i.node.includes("/") ? i.node.split("/") : [""];
              if (scope) setScope(scope);
              select([i.node.split("/").pop()!]);
            }}
          >
            <span className="num">{[i.node, i.port].filter(Boolean).join(".") || "graph"}</span> {i.message}
          </button>
          <FixButtons issue={i} block />
          </div>
        ))}
      </Section>
      <VariantsPanel />
    </div>
  );
}

/** Data stage: where the data comes from (left) and what the model will see (right). */
export function DataStage() {
  const project = useStore((s) => s.project);
  const setVariantJob = useStore((s) => s.setVariantJob);
  const variant = project.variants[project.active];
  const [preview, refresh] = usePreview();
  return (
    <div className="grid h-full min-h-0 grid-cols-[minmax(320px,420px)_minmax(0,1fr)]">
      <div className="min-h-0 overflow-y-auto border-r border-line">
        <div className="border-b border-line px-4 py-2">
          <label className="flex items-center gap-2 text-small">
            <input type="checkbox" checked={!!variant.job} onChange={(e) => setVariantJob(e.target.checked)} />
            own data and training config for variant {project.active}
          </label>
        </div>
        <InitPanel />
        <DataPanel />
      </div>
      <div className="min-h-0 overflow-y-auto">
        <PreviewPanel preview={preview} refresh={refresh} />
      </div>
    </div>
  );
}

/** Train stage: the settings (left) and the checklist with Run (right). */
export function TrainStage() {
  const [preview] = usePreview();
  const [sweep, setSweep] = useState("");
  const [seeds, setSeeds] = useState(1);
  const seed = useStore((s) => Number(s.job().train?.seed ?? 0));
  const grid = withSeeds(parseGrid(sweep), seeds, seed);
  return (
    <div className="grid h-full min-h-0 grid-cols-[minmax(320px,480px)_minmax(0,1fr)]">
      <div className="min-h-0 overflow-y-auto border-r border-line">
        <TrainingPanel sweep={<SweepPanel text={sweep} setText={setSweep} seeds={seeds} setSeeds={setSeeds} grid={grid} />} />
      </div>
      <div className="min-h-0 max-w-[560px] overflow-y-auto">
        <Readiness preview={preview} />
        <Goodnight preview={preview} />
        <SweepPreview grid={grid} preview={preview} />
        <LrFinder />
        <p className="m-0 px-4 text-small text-muted">Runs appear in the strip at the bottom while they train; Runs has the curves, Diagnose explains spikes.</p>
      </div>
    </div>
  );
}

const budgetCache = new Map<string, Budget>();
const fmtFlops = (n: number) => (n >= 1e12 ? `${(n / 1e12).toFixed(2)} TFLOP` : n >= 1e9 ? `${(n / 1e9).toFixed(2)} GFLOP` : `${(n / 1e6).toFixed(1)} MFLOP`);
const fmtBytes = (n: number) => (n >= 2 ** 30 ? `${(n / 2 ** 30).toFixed(2)} GB` : n >= 2 ** 20 ? `${(n / 2 ** 20).toFixed(0)} MB` : `${(n / 2 ** 10).toFixed(0)} KB`);

/** One training step's FLOPs and memory, measured by the daemon on the meta device (nothing is allocated). */
function useBudget(): [Budget | undefined, string | undefined] {
  const job = useStore((s) => s.job());
  const graph = useStore((s) => s.graph());
  const daemon = useStore((s) => s.daemon);
  const valid = !useIssues().some((i) => i.severity === "error");
  const key = JSON.stringify([graph.nodes, graph.edges, graph.subgraphs, job.data, job.train]);
  const [b, setB] = useState<Budget | undefined>(() => budgetCache.get(key));
  useEffect(() => {
    const hit = budgetCache.get(key);
    if (hit) return setB(hit);
    setB(undefined);
    if (daemon !== "online" || !valid) return;
    const t = setTimeout(() => {
      api
        .estimate(graph, job.data, job.train)
        .then((r) => {
          budgetCache.set(key, r);
          setB(r);
        })
        .catch((e) => setB({ ok: false, error: e.message ?? String(e) }));
    }, 600);
    return () => clearTimeout(t);
  }, [key, daemon, valid]);
  const why = daemon !== "online" ? "needs the daemon" : !valid ? "fix the graph's errors first" : !b ? "measuring…" : b.error;
  return [b, why];
}

function BudgetPanel() {
  const [b, why] = useBudget();
  if (why || !b?.flops || !b.memory) {
    return (
      <Section title="Budget">
        <p className="m-0 text-small text-muted">{why ?? "no estimate"}</p>
      </Section>
    );
  }
  const m = b.memory;
  const top = Object.entries(b.flops.forward_by_node).slice(0, 3);
  const dims = Object.entries(b.dims ?? {}).map(([k, v]) => `${k}=${v}`).join(" ");
  return (
    <Section title="Budget" aside={<span className="text-small text-muted">{dims}</span>}>
      <Row label="per step" hint="forward + backward of one optimizer step (grad_accum micro-batches)">
        <span className="text-small">{fmtFlops(b.flops.step)}</span>
      </Row>
      <Row label="memory" hint="weights + gradients + optimizer state + saved activations; plus a CUDA workspace on top">
        <span className="text-small">{fmtBytes(m.total)}</span>
      </Row>
      <p className="m-0 mb-1 text-small text-muted">
        weights {fmtBytes(m.weights)}, grads {fmtBytes(m.grads)}, optimizer {fmtBytes(m.optimizer)}, activations {fmtBytes(m.activations)}
        {b.grad_checkpointing ? " (before checkpointing)" : ""}
      </p>
      {top.length > 0 && (
        <p className="m-0 text-small text-muted">
          forward: {top.map(([n, f]) => `${n} ${Math.round((100 * f) / Math.max(b.flops!.forward, 1))}%`).join(", ")}
        </p>
      )}
    </Section>
  );
}

const NIGHT: Record<string, string> = {
  ok: "safe to sleep",
  warn: "sleep at your own risk",
  fail: "don't go to bed yet",
  unchecked: "goodnight could not check this job",
};

/** goodnight: a few minutes of the real training script under probes, before a run nobody will be watching. */
function Goodnight({ preview }: { preview: PreviewState }) {
  const daemon = useStore((s) => s.daemon);
  const valid = !useIssues().some((i) => i.severity === "error");
  const night = useStore((s) => s.night[nightKey(s)]);
  const elsewhere = useStore((s) => Object.values(s.night).includes("busy")) && night !== "busy";
  const check = useStore((s) => s.checkNight);
  const train = useStore((s) => s.job().train);
  const rows = preview.result?.split?.train;
  const action =
    night === "busy" || elsewhere ? (
      <button className="link text-label" onClick={() => api.stopGoodnight()}>stop</button>
    ) : (
      <button className="link text-label" disabled={daemon !== "online" || !valid} onClick={() => check(rows != null ? runSteps(train, rows) : train.max_steps || undefined)}>
        {night ? "check again" : "check"}
      </button>
    );
  return (
    <Section title="Before a long run" aside={action}>
      <div data-testid="goodnight" className="text-small">
        {night === "busy" ? (
          <p className="m-0 text-muted">goodnight is running the real training script under probes, at most 5 minutes. Runs you start now wait for it.</p>
        ) : elsewhere ? (
          <p className="m-0 text-muted">goodnight is still checking the job as it was before your last change.</p>
        ) : !night ? (
          <p className="m-0 text-muted">Up to 5 minutes of the real training: does it diverge at the peak lr or twice that, go NaN, or fail at the end of an epoch?</p>
        ) : (
          <NightReport night={night} />
        )}
      </div>
    </Section>
  );
}

function NightReport({ night }: { night: NightCheck }) {
  const select = useStore((s) => s.select);
  const setScope = useStore((s) => s.setScope);
  const go = useStore((s) => s.setView);
  const show = (ref: string) => {
    const at = ref.lastIndexOf("/");
    go("model");
    setScope(at < 0 ? "" : ref.slice(0, at));
    select([ref.slice(at + 1)]);
  };
  const risks = night.findings.filter((f) => f.level !== "UNSEEN");
  const unseen = night.findings.filter((f) => f.level === "UNSEEN");
  return (
    <>
      <p className={`m-0 ${night.verdict === "fail" ? "text-error" : ""}`}>
        {NIGHT[night.verdict]}
        {night.verdict !== "fail" && night.eta_s && night.eta_s >= 60 ? <span className="text-muted">, the full run takes about {fmtDuration(night.eta_s)}</span> : null}
      </p>
      {night.error && <p className="m-0 mt-1 text-muted">{night.error}</p>}
      {risks.map((f, i) => (
        <div key={i} className="mt-2">
          <span className={f.level === "FAIL" ? "text-error" : ""}>{f.title}</span>
          {f.node && (
            <button className="link num ml-2" onClick={() => show(f.node!)}>
              {f.node}
            </button>
          )}
          {f.evidence.map((e, k) => (
            <div key={k} className="num text-muted">{e}</div>
          ))}
        </div>
      ))}
      {unseen.length > 0 && (
        <details className="mt-2 text-muted">
          <summary>{unseen.length} not checked</summary>
          {unseen.map((f, i) => (
            <p key={i} className="m-0 mt-1">{f.title}</p>
          ))}
        </details>
      )}
    </>
  );
}

const fmtDuration = (s: number) => (s < 90 ? `${Math.round(s)} s` : s < 5400 ? `${Math.round(s / 60)} min` : `${(s / 3600).toFixed(1)} h`);

const LR_FIND_STEPS = 200;

/** LR range test: a short run whose lr climbs from 1e-7 to 1; the loss curve suggests where to start. */
function LrFinder() {
  const project = useStore((s) => s.project);
  const runs = useStore((s) => s.runs);
  const setJob = useStore((s) => s.setJob);
  const train = useStore((s) => s.job().train);
  const run = useStore((s) => s.run);
  const last = runs
    .filter((r) => r.project === project.slug && r.variant === project.active && r.summary?.lr_find)
    .sort((a, b) => (b.updated ?? 0) - (a.updated ?? 0))[0];
  const found = last?.summary?.lr_find as { suggestion: number | null; lr_at_min?: number } | undefined;
  const live = runs.some((r) => r.project === project.slug && r.name?.endsWith("lr finder") && ["queued", "preparing", "running"].includes(r.status));
  const go = () =>
    run({
      train: { ...train, max_steps: LR_FIND_STEPS, eval_every: null, early_stop: null, ema: null, scheduler: { name: "lr_find", start: 1e-7, end: 1 } },
      name: `${project.name}/${project.active}: lr finder`,
    });
  return (
    <Section title="Learning rate finder" aside={<button className="link text-label" onClick={go} disabled={live}>{live ? "running…" : found ? "run again" : "find"}</button>}>
      {!found ? (
        <p className="m-0 text-small text-muted">{LR_FIND_STEPS} steps with the lr rising from 1e-7 to 1; it stops once the loss blows up.</p>
      ) : found.suggestion == null ? (
        <p className="m-0 text-small text-muted">Too few steps before the loss diverged to suggest an lr.</p>
      ) : (
        <div className="num flex items-baseline gap-3 text-small">
          <span>suggested lr {found.suggestion.toPrecision(2)}</span>
          <span className="text-muted">loss lowest at {found.lr_at_min?.toPrecision(2)}</span>
          <button className="link text-label" onClick={() => setJob("train", { ...train, optimizer: { ...(train.optimizer ?? {}), lr: Number(found.suggestion!.toPrecision(2)) } })}>
            use it
          </button>
        </div>
      )}
    </Section>
  );
}

/** What a filled Sweep box will queue: the combinations, each run's steps and the total compute at the current per-step budget. */
function SweepPreview({ grid, preview }: { grid: Record<string, any[]>; preview: PreviewState }) {
  const train = useStore((s) => s.job().train);
  const [b] = useBudget();
  const runs = expandGrid(grid);
  if (!runs.length) return null;
  const rows = preview.result?.split?.train;
  const steps = rows != null ? runs.map((r) => runSteps(train, rows, r.set)) : null;
  const total = steps?.reduce((a, v) => a + v, 0);
  const perStep = b?.flops?.step;
  // anything but optimizer settings, seed or run length changes the per-step cost itself
  const costSwept = runs[0].set.some(([p]) => !/^train\.(optimizer\.|scheduler\.|seed$|epochs$|max_steps$)/.test(p));
  const SHOW = 6;
  return (
    <Section title="Sweep preview" aside={<span className="num text-small text-muted">{runs.length} run{runs.length > 1 ? "s" : ""}</span>}>
      <ol className="num m-0 list-none p-0 text-small" data-testid="sweep-preview">
        {runs.slice(0, SHOW).map((r, i) => (
          <li key={i} className="flex justify-between gap-3">
            <span className="truncate">{r.name}</span>
            {steps && <span className="text-muted">{steps[i].toLocaleString()} steps</span>}
          </li>
        ))}
        {runs.length > SHOW && <li className="text-muted">+{runs.length - SHOW} more</li>}
      </ol>
      <div className="num mt-2 grid grid-cols-[auto_1fr] gap-x-3 gap-y-0.5 text-small">
        <span className="text-muted">total steps</span>
        <span>{total != null ? total.toLocaleString() : "load the data preview to count"}</span>
        <span className="text-muted">total compute</span>
        <span>
          {total != null && perStep ? `≈ ${fmtFlops(perStep * total)}` : "needs the budget estimate"}
          {total != null && perStep && costSwept ? <span className="text-muted"> at the current per-step cost</span> : null}
        </span>
      </div>
      {runs.length > 32 && <p className="m-0 mt-1 text-small text-error">at most 32 runs per sweep</p>}
    </Section>
  );
}

/** One run per combination of a small grid and per seed; the runs open side by side in Compare. */
function SweepPanel(props: { text: string; setText: (t: string) => void; seeds: number; setSeeds: (n: number) => void; grid: Record<string, any[]> }) {
  const { text, setText, seeds, setSeeds, grid } = props;
  const [busy, setBusy] = useState(false);
  const notify = useStore((s) => s.notify);
  const n = Object.keys(grid).length ? Object.values(grid).reduce((a, v) => a * v.length, 1) : 0;
  const go = async () => {
    const st = useStore.getState();
    const job = st.job();
    setBusy(true);
    try {
      const recs = await api.sweep({ graph: st.graph(), data: job.data, train: job.train, init: job.init ?? {}, project: st.project.slug,
        variant: st.project.active, name: `${st.project.name}/${st.project.active}`, grid });
      await st.refreshRuns();
      useStore.setState({ compare: recs.map((r) => r.id), activeRun: recs[0]?.id ?? null });
      st.setRunsTab("compare");
      st.setView("runs");
    } catch (e: any) {
      notify(e.message ?? String(e), true);
    } finally {
      setBusy(false);
    }
  };
  return (
    <Section title="Sweep" aside={<span className="text-small text-muted">{n ? `${n} run${n > 1 ? "s" : ""}` : ""}</span>}>
      <textarea
        className="num w-full text-small"
        rows={3}
        value={text}
        placeholder={"train.optimizer.lr: 1e-3, 3e-4\nnode.blocks.repeat: 2, 4\nnode.fc1.out,node.fc2.in: 64, 128"}
        onChange={(e) => setText(e.target.value)}
        aria-label="sweep grid"
      />
      <label className="mt-1 flex items-center gap-2 text-small">
        seeds per setup
        <input
          type="number"
          min={1}
          max={32}
          value={seeds}
          disabled={"train.seed" in parseGrid(text)}
          onChange={(e) => setSeeds(Math.max(1, Math.floor(Number(e.target.value) || 1)))}
          className="num !w-14"
        />
        <span className="text-muted">{seeds > 1 ? "Compare shows mean and spread" : "3 or more tell a real gain from luck"}</span>
      </label>
      <button className="mt-1" disabled={!n || busy || n > 32} onClick={go}>
        {n > 32 ? "at most 32 runs" : busy ? "queuing…" : `Run ${n || ""} and compare`}
      </button>
    </Section>
  );
}

function TrainingPanel({ sweep }: { sweep: React.ReactNode }) {
  return (
    <>
      <BudgetPanel />
      {sweep}
      <Section title="Schedule">
        <TrainField k="epochs" />
        <TrainField k="max_steps" />
        <TrainField k="batch_size" label="batch" />
        <TrainField k="grad_accum" label="grad accum" />
      </Section>
      <Section title="Optimiser">
        <TrainSelect k="name" path="optimizer" label="optimizer" options={["adamw", "adam", "sgd"]} />
        <TrainField k="lr" path="optimizer" />
        <TrainField k="weight_decay" path="optimizer" label="weight decay" />
        <TrainSelect k="name" path="scheduler" label="schedule" options={["cosine", "linear", "constant"]} />
        <TrainField k="warmup_steps" path="scheduler" label="warmup" />
        <TrainField k="grad_clip" label="grad clip" />
        <TrainField k="ema" label="EMA decay" />
      </Section>
      <Section title="Early stopping">
        <TrainField k="patience" path="early_stop" label="patience" />
        <TrainField k="min_delta" path="early_stop" label="min delta" />
        <p className="m-0 text-small text-muted">Counted in evals (eval every). The best weights are kept as best.pt and restored when it stops.</p>
      </Section>
      <Section title="Runtime">
        <TrainSelect k="precision" options={["bf16", "f16", "f32"]} />
        <TrainField k="seed" />
        <TrainField k="log_every" label="log every" />
        <TrainField k="eval_every" label="eval every" />
        <TrainField k="every_steps" path="checkpoint" label="ckpt steps" />
        <TrainField k="every_minutes" path="checkpoint" label="ckpt minutes" placeholder="15, unless steps are set" />
        <TrainBool k="grad_checkpointing" />
        <TrainBool k="compile" />
        <TrainSelect k="weights_dtype" label="frozen dtype" options={["bf16", "f16"]} />
        <Row label="shuffle">
          <ShuffleToggle />
        </Row>
      </Section>
      <Section title="Pretrained models">
        <TrainJson k="kl_to_base" label="KL to the base model" hint='{"lambda": 1, "prompts": ["..."], "system": "..."}' />
        <TrainJson k="gate" label="Divergence gate" hint='{"prompts": ["..."], "system": "...", "kappa": 0.968}' />
      </Section>
    </>
  );
}
