// The ticked runs side by side. Runs that differ only in their seed count as one setup: its curve is
// their mean with the range around it, and the table says whether the setups differ by more than the seeds do.

import { useEffect, useMemo, useState } from "react";
import { RunRecord, api, daemonBase } from "../api/client";
import { WhyPanel } from "../scope/WhyPanel";
import { useStore } from "../state/store";
import { DiffList } from "./DiffList";
import { fmtCount } from "./Inspector";
import { LineChart, Series } from "./LineChart";
import { LIVE, f4, series, short } from "./runs";
import { Setup, difference, groupBySetup, meanCurve, spread, verdict } from "./seeds";

const bestVal = (r: RunRecord) => r.summary?.best_val_loss;
const lastLoss = (r: RunRecord) => r.summary?.last?.loss;
// a run its divergence gate rejected still trained to the end
const DONE = ["completed", "rejected"];
const isNumber = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v);

export function Compare() {
  const compare = useStore((s) => s.compare);
  const runs = useStore((s) => s.runs);
  const events = useStore((s) => s.events);
  const watch = useStore((s) => s.watchRun);
  const [details, setDetails] = useState<Record<string, RunRecord>>({});
  const [diffs, setDiffs] = useState<Record<string, any>>({});
  const list = compare.map((id) => runs.find((r) => r.id === id)).filter(Boolean) as RunRecord[];
  const setups = groupBySetup(list);
  const heads = setups.map((s) => s.runs[0].id); // seeds share a graph, so one run stands for its setup
  const seeded = setups.some((s) => s.runs.length > 1);
  const label = (s: Setup) => (seeded || setups.every((x) => x.label !== s.label || x === s) ? s.label : `${short(s.runs[0].id)} ${s.label}`);
  useEffect(() => {
    heads.forEach((id) => {
      if (!details[id]) api.run(id).then((r) => setDetails((d) => ({ ...d, [id]: r })));
    });
  }, [heads.join()]);
  // a sweep ticks its runs without opening them, so their curves are still to be fetched
  useEffect(() => compare.forEach(watch), [compare.join()]);
  const base = heads[0];
  useEffect(() => {
    const b = details[base]?.job?.graph;
    if (!b) return;
    heads.slice(1).forEach((id) => {
      const g = details[id]?.job?.graph;
      const key = `${base}:${id}`;
      if (g && !diffs[key]) api.diff(b, g).then((d) => setDiffs((x) => ({ ...x, [key]: d })));
    });
  }, [details, heads.join()]);
  const charts = useMemo(() => {
    const mk = (type: string, key: string): Series[] =>
      setups.map((s, i) => {
        const c = meanCurve(s.runs.map((r) => series(events[r.id], type, key)));
        return { id: s.key, label: label(s), points: c.mean, range: s.runs.length > 1 ? c.range : undefined, focus: i === 0 };
      });
    const acc = mk("eval", "val_accuracy");
    return acc.some((s) => s.points.length) ? { loss: mk("metric", "loss"), eval: acc, name: "val accuracy" } : { loss: mk("metric", "loss"), eval: mk("eval", "val_loss"), name: "val loss" };
  }, [events, compare.join(), runs]);
  if (!list.length) return <p className="m-0 p-4 text-small text-muted">Tick runs in the table above to compare them. The first one is the baseline.</p>;
  const mean = seeded ? ", mean over seeds" : "";
  return (
    <div className="grid h-full min-h-0 grid-cols-[1fr_1fr_400px] gap-6 overflow-y-auto px-4 py-2">
      <LineChart title={`train loss${mean}`} series={charts.loss} height={240} />
      <LineChart title={`${charts.name}${mean}`} series={charts.eval} height={240} />
      <div className="min-w-0">
        {seeded ? <SetupTable setups={setups} label={label} /> : <RunTable runs={list} />}
        <div className="mt-3">
          <WhyPanel base={`${daemonBase()}/api/scope`} runs={list.map((r) => r.id)} />
        </div>
        {setups.slice(1).map((s) => {
          const diff = diffs[`${base}:${s.runs[0].id}`];
          return (
            <div key={s.key} className="mt-3">
              <div className="text-label text-muted">
                {label(s)} vs {label(setups[0])}
              </div>
              {diff ? <DiffList diff={diff} /> : <span className="text-label text-muted">…</span>}
            </div>
          );
        })}
      </div>
    </div>
  );
}

function RunTable({ runs }: { runs: RunRecord[] }) {
  return (
    <table className="num w-full border-collapse text-small">
      <thead className="text-label text-muted">
        <tr className="text-left">
          <th className="font-normal">run</th>
          <th className="text-right font-normal">params</th>
          <th className="text-right font-normal">trainable</th>
          <th className="text-right font-normal">samples/s</th>
          <th className="text-right font-normal">best val</th>
        </tr>
      </thead>
      <tbody>
        {runs.map((r, i) => (
          <tr key={r.id} className="border-t border-line">
            <td style={{ color: i === 0 ? "var(--accent)" : undefined }}>{short(r.id)}</td>
            <td className="text-right">{fmtCount(r.summary?.params ?? 0)}</td>
            <td className="text-right">{fmtCount(r.summary?.trainable ?? 0)}</td>
            <td className="text-right">{f4(r.summary?.last?.throughput)}</td>
            <td className="text-right">{f4(bestVal(r))}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

function SetupTable({ setups, label }: { setups: Setup[]; label: (s: Setup) => string }) {
  const done = setups.map((s) => s.runs.filter((r) => DONE.includes(r.status)));
  // one metric for the whole table: validation loss when every finished run has it
  const all = done.flat();
  const metric = all.length && all.every((r) => isNumber(bestVal(r))) ? bestVal : lastLoss;
  const stats = done.map((rs) => {
    const values = rs.map(metric).filter(isNumber);
    return values.length ? spread(values) : null;
  });
  const others = setups.length - 1;
  return (
    <>
      <table className="num w-full border-collapse text-small" data-testid="setups">
        <thead className="text-label text-muted">
          <tr className="text-left">
            <th className="font-normal">setup</th>
            <th className="text-right font-normal">seeds</th>
            <th className="text-right font-normal">{metric === bestVal ? "best val loss" : "last train loss"}</th>
            <th className="text-right font-normal">vs first</th>
          </tr>
        </thead>
        <tbody>
          {setups.map((s, i) => {
            const st = stats[i];
            const d = i > 0 && st && stats[0] ? difference(stats[0], st, others) : null;
            const failed = s.runs.filter((r) => !LIVE.includes(r.status) && !DONE.includes(r.status)).length;
            return (
              <tr key={s.key} className="border-t border-line align-top">
                <td className="max-w-[140px] truncate" title={label(s)} style={{ color: i === 0 ? "var(--accent)" : undefined }}>
                  {label(s)}
                </td>
                <td className="text-right">
                  {done[i].length < s.runs.length ? `${done[i].length} of ${s.runs.length}` : s.runs.length}
                  {failed > 0 && <div className="text-error">{failed} unfinished</div>}
                </td>
                <td className="text-right">
                  {st ? f4(st.mean) : "—"}
                  {st?.sd != null && <span className="text-muted"> ± {st.sd.toPrecision(2)}</span>}
                </td>
                <td className="text-right">
                  {d && (
                    <>
                      {d.mean > 0 ? "+" : ""}
                      {d.mean.toPrecision(2)}
                      {d.margin != null && <span className="text-muted"> ± {d.margin.toPrecision(2)}</span>}
                      <div className="font-sans">{verdict(d)}</div>
                    </>
                  )}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
      <p className="m-0 mt-1 text-label text-muted">
        After the loss: standard deviation over seeds. After the difference: 95% interval
        {others > 1 ? `, for all ${others} comparisons together` : ""}. Only completed runs count.
      </p>
    </>
  );
}
