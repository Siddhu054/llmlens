import { createRoot } from 'react-dom/client'
import { ReactNode, useEffect, useState } from 'react'
import { Bar, BarChart, CartesianGrid, Cell, ErrorBar, LabelList, Legend, Line, LineChart, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis } from 'recharts'
import './style.css'

type J = Record<string, any>
type Cols = [string, (r: J) => ReactNode][]
const usd = (x?: number | null) => x == null ? '–' : x >= 1 ? `$${x.toFixed(2)}` : `$${x.toFixed(4)}`
const ms = (x?: number) => x == null ? '–' : x >= 1000 ? `${(x / 1000).toFixed(2)} s` : `${x.toFixed(0)} ms`
const pc = (x?: number | null) => x == null ? '–' : `${(100 * x).toFixed(1)}%`
const n3 = (x?: number | null) => x == null ? '–' : x.toFixed(3)
const tm = (t: number) => new Date(t * 1000).toLocaleString([], { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' })
const hm = (t: number) => new Date(t * 1000).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })

function useApi<T = any>(path: string | null): [T | null, string, () => void] {
  const [d, setD] = useState<T | null>(null), [e, setE] = useState(''), [k, setK] = useState(0)
  useEffect(() => {
    if (!path) return
    let live = true
    setE('')
    fetch('/api' + path)
      .then(r => r.ok ? r.json() : r.text().then(t => { throw Error(`${r.status} ${t.slice(0, 200)}`) }))
      .then(x => live && setD(x)).catch(x => live && setE(String(x.message)))
    return () => { live = false }
  }, [path, k])
  return [d, e, () => setK(k + 1)]
}
const post = async (path: string, body?: J) => {
  const r = await fetch('/api' + path, { method: 'POST', headers: { 'content-type': 'application/json' }, body: body && JSON.stringify(body) })
  if (!r.ok) throw Error((await r.json()).detail ?? r.statusText)
  return r.json()
}
const State = ({ e, d, children }: { e: string; d: any; children: ReactNode }) => e ? <p className="err">Could not load: {e}</p> : d == null ? <p className="muted">Loading…</p> : <>{children}</>
const Tile = ({ t, v, s }: { t: string; v: ReactNode; s?: string }) => <div className="card tile"><small>{t}</small><b>{v}</b>{s && <small>{s}</small>}</div>
const Health = ({ h }: { h: string }) => h === 'ok' ? <span><i style={{ color: 'var(--good)' }}>●</i> OK</span> : h === 'warn' ? <span><i style={{ color: 'var(--warn)' }}>▲</i> Alert</span> : <span><i style={{ color: 'var(--bad)' }}>■</i> Failing</span>

function Table({ cols, rows, onRow }: { cols: Cols; rows: J[]; onRow?: (r: J) => void }) {
  return <div className="scroll"><table><thead><tr>{cols.map(c => <th key={c[0]}>{c[0]}</th>)}</tr></thead>
    <tbody>{rows.map((r, i) => <tr key={i} className={onRow ? 'click' : ''} onClick={() => onRow?.(r)}>{cols.map(c => <td key={c[0]}>{c[1](r)}</td>)}</tr>)}</tbody></table>
    {!rows.length && <p className="muted">Nothing here yet.</p>}</div>
}

const tip = { background: 'var(--surface)', border: '1px solid var(--grid)', color: 'var(--ink)' }
const tick = { fill: 'var(--ink2)', fontSize: 11 }
const SERIES = ['var(--s1)', 'var(--s2)', 'var(--s3)']
function Chart({ title, data, keys, fmt }: { title: string; data: J[]; keys: [string, string][]; fmt: (x: number) => string }) {
  return <div className="card"><h3>{title}</h3><ResponsiveContainer width="100%" height={190}><LineChart data={data} margin={{ left: 4, right: 12, top: 4 }}>
    <CartesianGrid stroke="var(--grid)" vertical={false} />
    <XAxis dataKey="t" tickFormatter={hm} stroke="var(--axis)" tick={tick} minTickGap={40} />
    <YAxis tickFormatter={fmt} stroke="var(--axis)" tick={tick} width={62} />
    <Tooltip labelFormatter={t => tm(Number(t))} formatter={(v: any) => fmt(Number(v))} contentStyle={tip} />
    {keys.length > 1 && <Legend formatter={v => <span style={{ color: 'var(--ink2)' }}>{v}</span>} />}
    {keys.map(([k, label], i) => <Line key={k} dataKey={k} name={label} stroke={SERIES[i]} strokeWidth={2} dot={false} isAnimationActive={false} />)}
  </LineChart></ResponsiveContainer></div>
}

function Overview({ go }: { go: (app: string) => void }) {
  const [d, e] = useApi<J[]>('/apps')
  return <><h2>Overview <small>last 24 hours</small></h2><State e={e} d={d}><div className="grid">{d?.map(a =>
    <button key={a.app_id} className="card link" onClick={() => go(a.app_id)}>
      <div style={{ display: 'flex', justifyContent: 'space-between' }}><b>{a.app_id}</b><Health h={a.health} /></div>
      <dl><dt>Requests</dt><dd>{a.requests.toLocaleString()}</dd><dt>Spend</dt><dd>{usd(a.cost_usd)}</dd><dt>p95 latency</dt><dd>{ms(a.p95_latency_ms)}</dd>
        <dt>Error rate</dt><dd>{pc(a.error_rate)}</dd><dt>Online quality</dt><dd>{n3(a.quality)}</dd><dt>Open alerts</dt><dd>{a.open_alerts}</dd></dl></button>)}</div></State></>
}

function AppDetail({ app, setApp }: { app: string; setApp: (a: string) => void }) {
  const [apps] = useApi<J[]>('/apps'), [h, setH] = useState(24), [model, setModel] = useState(''), [pv, setPv] = useState('')
  const [now] = useState(() => Date.now() / 1000)
  const id = app || apps?.[0]?.app_id
  const q = id ? `/apps/${id}/metrics?frm=${now - h * 3600}&bucket=${h <= 2 ? 60 : h <= 8 ? 300 : 900}` : null
  const [all] = useApi(q && q + '&group_by=model'), [vers] = useApi(q && q + '&group_by=prompt_version')
  const [d, e] = useApi(q && q + '&group_by=model' + (model ? `&model=${encodeURIComponent(model)}` : '') + (pv ? `&prompt_version=${encodeURIComponent(pv)}` : ''))
  const t = d?.total
  const charts: [string, J[], [string, string][], (x: number) => string][] = d ? [
    ['Requests', d.series, [['requests', 'requests']], x => x.toFixed(0)],
    ['Latency', d.series, [['p50_latency_ms', 'p50'], ['p95_latency_ms', 'p95'], ['p99_latency_ms', 'p99']], ms],
    ['Cost', d.series, [['cost_usd', 'cost']], usd], ['Tokens', d.series, [['tokens', 'tokens']], x => x.toFixed(0)],
    ['Error rate', d.series, [['error_rate', 'errors']], pc], ['Cache hit rate', d.series, [['cache_hit_rate', 'hits']], pc],
    ['Time to first token, p50', d.series, [['ttft_ms', 'ttft']], ms], ['Online quality', d.quality, [['quality', 'quality']], x => x.toFixed(2)]] : []
  return <><h2>App detail</h2><div className="row">
    <select aria-label="App" value={id ?? ''} onChange={x => { setApp(x.target.value); setModel(''); setPv('') }}>{apps?.map(a => <option key={a.app_id}>{a.app_id}</option>)}</select>
    <select aria-label="Window" value={h} onChange={x => setH(+x.target.value)}>{[1, 6, 24, 168].map(x => <option key={x} value={x}>last {x} h</option>)}</select>
    <select aria-label="Model" value={model} onChange={x => setModel(x.target.value)}><option value="">all models</option>{Object.keys(all?.groups ?? {}).filter(Boolean).map(m => <option key={m}>{m}</option>)}</select>
    <select aria-label="Prompt version" value={pv} onChange={x => setPv(x.target.value)}><option value="">all prompt versions</option>{Object.keys(vers?.groups ?? {}).filter(v => v !== 'None').map(m => <option key={m}>{m}</option>)}</select></div>
    <State e={e} d={d}>{t && <><div className="grid" style={{ marginBottom: 12 }}>
      <Tile t="Requests" v={t.requests.toLocaleString()} /><Tile t="Cost" v={usd(t.cost_usd)} s={`${usd(t.saved_usd)} saved by cache`} />
      <Tile t="Latency p50" v={ms(t.p50_latency_ms)} s={`p95 ${ms(t.p95_latency_ms)}, p99 ${ms(t.p99_latency_ms)}`} />
      <Tile t="Errors" v={pc(t.error_rate)} /><Tile t="Cache hit rate" v={pc(t.cache_hit_rate)} /><Tile t="TTFT p50" v={ms(t.ttft_ms)} /></div>
      <div className="charts">{charts.map(c => <Chart key={c[0]} title={c[0]} data={c[1]} keys={c[2]} fmt={c[3]} />)}</div>
      <div className="card" style={{ marginTop: 12 }}><h3>Model mix</h3><Table rows={Object.entries(d.groups).map(([m, g]) => ({ m, ...(g as J) }))}
        cols={[['Model', r => r.m || '(failed)'], ['Requests', r => r.requests], ['Cost', r => usd(r.cost_usd)], ['p95', r => ms(r.p95_latency_ms)], ['Errors', r => pc(r.error_rate)]]} /></div></>}</State></>
}

function Trace({ id, back }: { id: string; back: () => void }) {
  const [d, e] = useApi(`/traces/${id}`), [sel, setSel] = useState('')
  if (!d) return <State e={e} d={d}>{null}</State>
  const t0 = Math.min(...d.spans.map((s: J) => s.start)), t1 = Math.max(...d.spans.map((s: J) => s.end)), len = t1 - t0 || 1
  const s = d.spans.find((x: J) => x.span_id === sel) ?? d.spans.find((x: J) => x.kind === 'llm') ?? d.spans[0], a = s.attrs
  return <><div className="row"><button className="btn" onClick={back}>← Traces</button><h2 style={{ margin: 0 }}>{d.app_id}</h2><small>{id}</small></div>
    <div className="card"><h3>Waterfall · {ms(d.duration_ms)} · {d.status === 'error' ? <span className="err">■ error</span> : 'ok'}</h3>
      {d.spans.map((x: J) => <div key={x.span_id} className="wfrow" style={{ cursor: 'pointer', fontWeight: x === s ? 600 : 400 }} onClick={() => setSel(x.span_id)} title={`${x.name}: ${ms((x.end - x.start) * 1000)}`}>
        <span>{x.name}</span><div className="wf"><i style={{ left: `${(x.start - t0) / len * 100}%`, width: `${Math.max(.3, (x.end - x.start) / len * 100)}%`, background: x.status === 'error' ? 'var(--bad)' : 'var(--s1)' }} /></div><small>{ms((x.end - x.start) * 1000)}</small></div>)}</div>
    <div className="charts" style={{ marginTop: 12 }}>
      <div className="card"><h3>{s.name}</h3>{s.kind === 'llm' && <dl><dt>Model</dt><dd>{a['gen_ai.response.model']}</dd><dt>Why this model</dt><dd>{a['llmlens.route_reason']}</dd><dt>Cache</dt><dd>{a['llmlens.cache']}</dd>
        <dt>Tokens in / out</dt><dd>{a['gen_ai.usage.input_tokens']} / {a['gen_ai.usage.output_tokens']}</dd><dt>Cost</dt><dd>{usd(a['llmlens.cost_usd'])}</dd><dt>Prompt version</dt><dd>{a['llmlens.prompt_version'] ?? '–'}</dd></dl>}
        <details><summary>All attributes</summary><pre>{JSON.stringify(a, null, 1)}</pre></details></div>
      {a['llmlens.prompt'] && <div className="card"><h3>Prompt (as stored)</h3><pre>{a['llmlens.prompt']}</pre><h3>Response</h3><pre>{a['llmlens.response'] ?? a['error.type']}</pre></div>}
      <div className="card"><h3>Online scores</h3><Table rows={d.scores} cols={[['Evaluator', r => r.evaluator], ['Score', r => n3(r.score)], ['By', r => r.judged_by]]} /></div></div></>
}
function Traces({ open, setOpen }: { open: string; setOpen: (s: string) => void }) {
  const [app, setApp] = useState(''), [st, setSt] = useState(''), [q, setQ] = useState(''), [apps] = useApi<J[]>('/apps')
  const [d, e] = useApi<J[]>(`/traces?limit=100${app && '&app_id=' + app}${st && '&status=' + st}${q && '&q=' + encodeURIComponent(q)}`)
  if (open) return <Trace key={open} id={open} back={() => setOpen('')} />
  return <><h2>Traces</h2><div className="row">
    <select aria-label="App" value={app} onChange={x => setApp(x.target.value)}><option value="">all apps</option>{apps?.map(a => <option key={a.app_id}>{a.app_id}</option>)}</select>
    <select aria-label="Status" value={st} onChange={x => setSt(x.target.value)}><option value="">any status</option><option>ok</option><option>error</option></select>
    <input aria-label="Trace id prefix" placeholder="trace id prefix" value={q} onChange={x => setQ(x.target.value)} /></div>
    <State e={e} d={d}><Table rows={d ?? []} onRow={r => setOpen(r.trace_id)} cols={[['Time', r => tm(r.started_at)], ['App', r => r.app_id], ['Duration', r => ms(r.duration_ms)],
      ['Status', r => r.status === 'error' ? <span className="err">■ error</span> : 'ok'], ['Feedback', r => r.user_feedback ?? ''], ['Trace', r => r.trace_id.slice(0, 12)]]} /></State></>
}

function Prompts() {
  const [d, e, re] = useApi<J[]>('/prompts'), [name, setName] = useState(''), [a, setA] = useState(''), [b, setB] = useState(''), [msg, setMsg] = useState('')
  const p = d?.find(x => x.name === name) ?? d?.[0], vs: J[] = p?.versions ?? []
  const va = vs.some(v => v.version === a) ? a : vs[0]?.version, vb = vs.some(v => v.version === b) ? b : vs[vs.length - 1]?.version
  const [diff] = useApi(p && vs.length > 1 && va !== vb ? `/prompts/${p.name}/diff?a=${va}&b=${vb}` : null)
  const [live] = useApi(p ? `/prompts/${p.name}/live` : null), [runs] = useApi<J[]>(p ? `/evals/runs?app_id=${p.name}` : null)
  const promote = (v: string) => post(`/prompts/${p!.name}/promote`, { version: v }).then(() => { setMsg('Promoted ' + v); re() }).catch(x => setMsg(x.message))
  const pick = (v: string, f: (s: string) => void, l: string) => <select aria-label={l} value={v} onChange={x => f(x.target.value)}>{vs.map(x => <option key={x.version}>{x.version}</option>)}</select>
  return <><h2>Prompts</h2><State e={e} d={d}>{!p ? <p className="muted">No prompts registered. Run <code>llmlens prompts sync</code>.</p> : <>
    <div className="row"><select aria-label="Prompt" value={p.name} onChange={x => setName(x.target.value)}>{d!.map(x => <option key={x.name}>{x.name}</option>)}</select>{msg && <span role="status">{msg}</span>}</div>
    <div className="card"><Table rows={vs} cols={[['Version', r => r.version], ['Labels', r => r.labels.join(', ')], ['Gate', r => r.gate_passed ? '✓ passed' : 'not passed'], ['Change', r => r.changelog],
      ['Hash', r => r.content_hash.slice(0, 10)], ['', r => <button className="btn" onClick={() => promote(r.version)}>Promote to prod</button>]]} /></div>
    <div className="charts" style={{ marginTop: 12 }}>
      <div className="card"><div className="row"><b>Diff</b>{pick(va, setA, 'From')} → {pick(vb, setB, 'To')}</div><pre>{va === vb ? 'Pick two different versions.' : diff?.diff}</pre></div>
      <div className="card"><h3>Live metrics by version, 24 h</h3><Table rows={Object.entries(live ?? {}).map(([v, g]) => ({ v, ...(g as J) }))} cols={[['Version', r => r.v], ['Requests', r => r.requests], ['Cost/request', r => usd(r.cost_per_request)], ['p95', r => ms(r.p95_latency_ms)]]} /></div>
      <div className="card"><h3>Eval results by version</h3><Table rows={runs ?? []} cols={[['Version', r => r.config.prompt_version], ['Gate', r => r.gate.passed ? '✓ passed' : '✗ failed'], ['Scores', r => Object.entries(r.aggregates).map(([k, v]: any) => `${k} ${n3(v.mean)}`).join(', ')]]} /></div>
      <div className="card"><h3>Rollout</h3>{p.rollout ? <><p>{p.rollout.mode}: {p.rollout.base_version} → {p.rollout.candidate_version} at {p.rollout.percent}%</p><pre>{JSON.stringify(p.rollout.evidence, null, 1)}</pre></> : <p className="muted">No active rollout.</p>}</div></div></>}</State></>
}

function Evals() {
  const [d, e] = useApi<J[]>('/evals/runs'), [cal] = useApi('/evals/calibration'), [open, setOpen] = useState(0), r = d?.[open]
  const prim = (x: J) => x.gate.metrics?.find((m: J) => m.gating)
  return <><h2>Evals</h2><State e={e} d={d}><div className="card"><Table rows={(d ?? []).map((x, i) => ({ ...x, i }))} onRow={x => setOpen(x.i)} cols={[['Time', x => tm(x.created_at)], ['App', x => x.app_id], ['Prompt', x => x.config.prompt_version],
    ['Gate', x => x.gate.passed ? '✓ passed' : <span className="err">✗ failed</span>], ['Primary metric', x => prim(x) ? `${prim(x).metric} ${n3(prim(x).candidate)} [${n3(prim(x).candidate_ci[0])}, ${n3(prim(x).candidate_ci[1])}]` : '–'], ['Model', x => x.config.model]]} /></div>
    {r && <div className="card" style={{ marginTop: 12 }}><h3>{r.app_id} · {r.config.prompt_version}</h3><Table rows={r.gate.metrics} cols={[['Metric', m => m.metric], ['n', m => m.n], ['Baseline', m => n3(m.baseline)],
      ['Candidate (CI)', m => `${n3(m.candidate)} [${n3(m.candidate_ci[0])}, ${n3(m.candidate_ci[1])}]`], ['Diff (CI)', m => m.diff == null ? '–' : `${m.diff.toFixed(3)} [${m.diff_ci.map((x: number) => x.toFixed(3)).join(', ')}]`], ['Result', m => `${m.status}${m.reason ? ': ' + m.reason : ''}`]]} /></div>}
    <div className="card" style={{ marginTop: 12 }}><h3>Judge calibration</h3>{cal && Object.keys(cal).length ? <pre>{JSON.stringify(cal, null, 1)}</pre> : <p className="muted">No calibration report yet. Run <code>llmlens calibrate-judge</code>.</p>}</div></State></>
}

function Alerts({ trace }: { trace: (t: string) => void }) {
  const [st, setSt] = useState('open'), [d, e, re] = useApi<J[]>('/alerts' + (st && '?status=' + st))
  return <><h2>Alerts</h2><div className="row"><select aria-label="Status" value={st} onChange={x => setSt(x.target.value)}><option value="open">open</option><option value="acknowledged">acknowledged</option><option value="">all</option></select></div>
    <State e={e} d={d}>{d?.length === 0 && <p className="muted">No alerts.</p>}{d?.map(a => <div className="card" key={a.id} style={{ marginBottom: 10 }}>
      <div className="row" style={{ margin: 0 }}><span style={{ color: a.severity === 'critical' ? 'var(--bad)' : 'var(--warn)' }}>{a.severity === 'critical' ? '■' : '▲'}</span><b>{a.type}</b><span>{a.app_id}</span><small>{a.severity} · {tm(a.ts)} · seen {a.count}×</small>
        {a.status === 'open' && <button className="btn" onClick={() => post(`/alerts/${a.id}/ack`).then(re)}>Acknowledge</button>}</div>
      <p style={{ margin: '6px 0' }}>{a.evidence.metric}: {a.evidence.value?.toPrecision(4)} (baseline {a.evidence.baseline?.toPrecision(4)}). {a.evidence.detail}</p>
      <small>errors {JSON.stringify(a.evidence.errors)} · versions {JSON.stringify(a.evidence.prompt_versions)} · models {JSON.stringify(a.evidence.models)}</small>
      <div className="row" style={{ margin: '6px 0 0' }}>{a.evidence.example_traces?.map((t: string) => <button className="btn" key={t} onClick={() => trace(t)}>{t.slice(0, 8)}</button>)}</div></div>)}</State></>
}

function Failing({ trace }: { trace: (t: string) => void }) {
  const [d, e] = useApi('/failures/clusters')
  const cols: Cols = [['App', r => r.app_id], ['Model', r => r.model], ['Latency', r => ms(r.latency_ms)], ['Cost', r => usd(r.cost_usd)], ['Tokens', r => r.tokens]]
  return <><h2>Failing queries</h2><State e={e} d={d}>
    <div className="card"><Table rows={d?.clusters ?? []} cols={[['Cluster', r => r.label], ['Count', r => r.count], ['Cost', r => usd(r.cost_usd)], ['Reasons', r => Object.entries(r.reasons).map(([k, v]) => `${k} ×${v}`).join(', ')],
      ['Examples', r => r.examples.slice(0, 3).map((x: J) => <div key={x.trace_id}><button className="btn" onClick={() => trace(x.trace_id)}>{x.query || x.trace_id.slice(0, 8)}</button></div>)]]} /></div>
    <div className="charts" style={{ marginTop: 12 }}><div className="card"><h3>Slowest</h3><Table rows={d?.slow ?? []} cols={cols} onRow={r => trace(r.trace_id)} /></div><div className="card"><h3>Most expensive</h3><Table rows={d?.expensive ?? []} cols={cols} onRow={r => trace(r.trace_id)} /></div></div></State></>
}

function Bars({ t, o }: { t: string; o: J }) {
  const data = Object.entries(o).map(([k, v]) => ({ k: k === '-' ? '(none)' : k, v: v as number })).sort((x, y) => y.v - x.v)
  return <div className="card"><h3>{t}</h3><ResponsiveContainer width="100%" height={Math.max(90, 30 * data.length + 30)}><BarChart layout="vertical" data={data} margin={{ right: 64 }}>
    <XAxis type="number" hide /><YAxis dataKey="k" type="category" width={130} stroke="var(--axis)" tick={tick} /><Tooltip formatter={(v: any) => usd(Number(v))} contentStyle={tip} cursor={{ fill: 'var(--page)' }} />
    <Bar dataKey="v" name="cost" fill="var(--s1)" radius={[0, 4, 4, 0]} barSize={14} isAnimationActive={false}><LabelList dataKey="v" position="right" formatter={(v: any) => usd(Number(v))} fill="var(--ink2)" fontSize={11} /></Bar></BarChart></ResponsiveContainer></div>
}
function Cost() {
  const [d, e] = useApi('/cost/summary'), [f] = useApi('/cost/forecast')
  const total = Object.values(f ?? {}).reduce((s: number, x: any) => s + x.forecast, 0)
  return <><h2>Cost center <small>last 24 hours</small></h2><State e={e} d={d}>{d && <><div className="grid" style={{ marginBottom: 12 }}><Tile t="Spend" v={usd(d.total)} /><Tile t="Saved by cache" v={usd(d.saved_by_cache)} s="at the price of the original call" />
    <Tile t="Forecast, month end" v={usd(total)} s="month to date + recent daily rate" /><Tile t="Prices as of" v={d.pricing_as_of} s="configured, not provider facts" /></div>
    <div className="charts"><Bars t="By app" o={d.by_app} /><Bars t="By model" o={d.by_model} /><Bars t="By prompt" o={d.by_prompt} />
      <div className="card"><h3>Budgets and forecast</h3><Table rows={Object.entries(d.budgets).map(([k, v]) => ({ k, ...(v as J), ...(f?.[k] ?? {}) }))} cols={[['App', r => r.k], ['Daily cap', r => usd(r.daily_usd)], ['Monthly cap', r => usd(r.monthly_usd)], ['Month to date', r => usd(r.month_to_date)], ['Forecast', r => usd(r.forecast)]]} /></div></div></>}</State></>
}

function Compare() {
  const [d, e] = useApi('/compare/latest-benchmark'), [w, setW] = useState('all'), tb: J = d?.table ?? {}
  const pts: J[] = Object.entries(tb).map(([name, t]: any) => ({ name, ...t[w], err: [t[w].quality - t[w].lo, t[w].hi - t[w].quality] }))
  pts.forEach(p => { const same = pts.filter(q => q.cost_per_1k === p.cost_per_1k && q.quality === p.quality); p.label = same[0] === p ? same.map(q => q.name).join(' = ') : '' })
  const front = (p: J) => !pts.some(q => q.cost_per_1k <= p.cost_per_1k && q.quality >= p.quality && (q.cost_per_1k < p.cost_per_1k || q.quality > p.quality))
  return <><h2>Model and configuration comparison</h2><State e={e} d={d}>{!pts.length ? <p className="muted">No benchmark results. Run <code>llmlens bench run</code>.</p> : <>
    <div className="row"><select aria-label="Workload" value={w} onChange={x => setW(x.target.value)}><option value="all">all workloads</option><option value="W1">W1 DocsQA</option><option value="W2">W2 TicketTriage</option><option value="W3">W3 Summarizer</option></select>
      <small>{d.created} · strong {d.strong} · cheap {d.cheap} · τ={d.tau} θ={d.theta}</small></div>
    <div className="card"><h3>Quality vs cost (blue: Pareto frontier; bars: 95% CI)</h3><ResponsiveContainer width="100%" height={340}><ScatterChart margin={{ left: 10, right: 110, top: 16, bottom: 18 }}>
      <CartesianGrid stroke="var(--grid)" /><XAxis type="number" dataKey="cost_per_1k" domain={['auto', 'auto']} tickFormatter={x => `$${Number(x).toFixed(2)}`} stroke="var(--axis)" tick={tick} label={{ value: 'USD per 1000 requests (shadow prices)', position: 'insideBottom', offset: -10, ...tick }} />
      <YAxis type="number" dataKey="quality" domain={[0, 'auto']} tickFormatter={n3} stroke="var(--axis)" tick={tick} />
      <Tooltip content={({ payload }: any) => payload?.[0] ? <div style={{ ...tip, padding: 8, borderRadius: 6 }}><b>{payload[0].payload.name}</b><br />quality {n3(payload[0].payload.quality)}<br />cost {usd(payload[0].payload.cost_per_1k)}/1k<br />p50 {ms(payload[0].payload.p50)}</div> : null} />
      <Scatter data={pts} isAnimationActive={false}>{pts.map(p => <Cell key={p.name} fill={front(p) ? 'var(--s1)' : 'var(--ink2)'} />)}<ErrorBar dataKey="err" direction="y" width={4} stroke="var(--ink2)" isAnimationActive={false} /><LabelList dataKey="label" position="right" fill="var(--ink2)" fontSize={11} /></Scatter></ScatterChart></ResponsiveContainer></div>
    <div className="card" style={{ marginTop: 12 }}><Table rows={pts} cols={[['Config', r => r.name], ['Quality (95% CI)', r => `${n3(r.quality)} [${n3(r.lo)}, ${n3(r.hi)}]`], ['Cost/1k', r => usd(r.cost_per_1k)], ['Saving', r => pc(r.cost_saving)], ['p50', r => ms(r.p50)],
      ['p95', r => ms(r.p95)], ['Cache hits', r => pc(r.hit_rate)], ['False hits', r => pc(r.false_hit_rate)], ['Escalated', r => pc(r.escalation)]]} /></div></>}</State></>
}

const PAGES = ['Overview', 'App detail', 'Traces', 'Prompts', 'Evals', 'Alerts', 'Failing queries', 'Cost center', 'Comparison']
function Root() {
  const [p, setP] = useState(decodeURIComponent(location.hash.slice(1)) || 'Overview'), [app, setApp] = useState(''), [tr, setTr] = useState('')
  useEffect(() => { location.hash = p }, [p])
  const trace = (t: string) => { setTr(t); setP('Traces') }
  return <div className="shell"><nav><h1>LLMLens</h1>{PAGES.map(x => <button key={x} className={p === x ? 'on' : ''} onClick={() => { setP(x); setTr('') }}>{x}</button>)}</nav><main>
    {p === 'Overview' && <Overview go={a => { setApp(a); setP('App detail') }} />}
    {p === 'App detail' && <AppDetail app={app} setApp={setApp} />}
    {p === 'Traces' && <Traces open={tr} setOpen={setTr} />}
    {p === 'Prompts' && <Prompts />}{p === 'Evals' && <Evals />}
    {p === 'Alerts' && <Alerts trace={trace} />}{p === 'Failing queries' && <Failing trace={trace} />}
    {p === 'Cost center' && <Cost />}{p === 'Comparison' && <Compare />}</main></div>
}
createRoot(document.getElementById('root')!).render(<Root />)
