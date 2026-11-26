import { useState } from 'react'
import { Bar, BarChart, CartesianGrid, LabelList, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { BarChart3, Clock3, Gauge, HardDrive, Route } from 'lucide-react'
import { comparison, mib, percent, summary, taskIds, tasks } from './data'

const tabs = [
  { key: 'training', text: '微调前后', icon: BarChart3 },
  { key: 'routing', text: '路由对比', icon: Route },
  { key: 'external', text: '外部图片', icon: Gauge },
  { key: 'resources', text: '训练成本', icon: HardDrive },
] as const

const colors = ['#91a9be', '#087d71', '#4f79a8']
const tasksData = taskIds.map(task => {
  const pair = comparison(task)
  const row = summary.formal_training[task]
  return {
    name: tasks[task].name, metric: tasks[task].metric, base: pair.base * 100, lora: pair.lora * 100,
    delta: ((pair.lora - pair.base) * 100).toFixed(2), validation: row.validation.baseline.total, ...row.training,
  }
})
const routeData = (['keyword', 'semantic'] as const).map(method => {
  const row = summary.routing.methods[method]
  return { name: method === 'keyword' ? '关键词' : '语义匹配', ...row,
    correct_percent: row.accuracy_with_fallbacks_as_errors * 100, fallback_percent: row.fallback_rate * 100,
    accepted_percent: row.accepted_accuracy * 100,
  }
})
const ext = summary.external.statistics.all
const externalData = [
  { name: '基础模型', correct: ext.scores.base.correct },
  { name: '自动路由', correct: ext.scores.auto.correct },
  { name: '指定 LoRA', correct: ext.scores.task_adapter.correct },
]

type ChartRow = { name: string }
type Series = { key: string; name: string }

function Chart({ data, series, unit, limit }: { data: ChartRow[]; series: Series[]; unit: string; limit?: number }) {
  const [visibleKeys, setVisibleKeys] = useState(series.map(item => item.key))
  const displayed = series.filter(item => visibleKeys.includes(item.key))
  return <>
    <div className="chart-legend" aria-label="切换图表系列">
      {series.map((item, index) => <button key={item.key} type="button"
        aria-pressed={visibleKeys.includes(item.key)} onClick={() => setVisibleKeys(keys =>
          keys.includes(item.key) ? keys.length > 1 ? keys.filter(key => key !== item.key) : keys : [...keys, item.key]
        )}><span style={{ backgroundColor: colors[index] }} />{item.name}</button>)}
    </div>
    <div className="chart-area">
      <ResponsiveContainer width="100%" height="100%" minWidth={0}>
        <BarChart data={data} margin={{ top: 27, right: 12, bottom: 4, left: -6 }} barGap={6} maxBarSize={60}>
          <CartesianGrid vertical={false} stroke="#dce5ed" strokeDasharray="4 4" />
          <XAxis dataKey="name" tickLine={false} axisLine={{ stroke: '#cfdae5' }} tick={{ fill: '#3e5369', fontSize: 13 }} />
          <YAxis width={53} tickLine={false} axisLine={false} domain={[0, limit ?? 'auto']}
            tick={{ fill: '#50667b', fontSize: 12 }} tickFormatter={value => value + (unit === '%' ? '%' : '')} />
          <Tooltip formatter={(value) => [Number(value).toFixed(unit === '题' ? 0 : 2) + (unit === '%' ? '%' : ' ' + unit)]}
            cursor={{ fill: '#eef4f9' }} contentStyle={{ background: '#fff', border: '1px solid #dce5ed', borderRadius: 10 }} />
          {displayed.map(item => <Bar key={item.key} dataKey={item.key} name={item.name}
            fill={colors[series.indexOf(item)]} radius={[5, 5, 0, 0]} isAnimationActive={false}>
            <LabelList dataKey={item.key} position="top" fill="#344b62" fontSize={11}
              formatter={(value: unknown) => typeof value === 'number' ? value.toFixed(unit === '%' ? 1 : unit === '题' ? 0 : 2) + (unit === '%' ? '%' : '') : ''} />
          </Bar>)}
        </BarChart>
      </ResponsiveContainer>
    </div>
  </>
}

function Training() {
  return <>
    <Chart data={tasksData} series={[{ key: 'base', name: '基础模型' }, { key: 'lora', name: 'LoRA 微调后' }]} unit="%" limit={102} />
    <div className="table-wrap"><table>
      <thead><tr><th>任务指标</th><th>训练 / 验证</th><th>基础模型</th><th>LoRA</th><th>变化</th></tr></thead>
      <tbody>{tasksData.map(row => <tr key={row.name}><th>{row.name}<small>{row.metric}</small></th>
        <td>{row.samples} / {row.validation}</td><td>{row.base.toFixed(2)}%</td><td>{row.lora.toFixed(2)}%</td>
        <td className={Number(row.delta) < 0 ? 'negative' : 'positive'}>{Number(row.delta) < 0 ? '−' + row.delta.slice(1) : '+' + row.delta} pp</td></tr>)}</tbody>
    </table></div>
    <p className="experiment-footnote">三个指标定义不同。表格只比较同一任务的微调前后变化。</p>
  </>
}

function Routing() {
  const [metric, setMetric] = useState<'scores' | 'time'>('scores')
  return <>
    <div className="segmented chart-toggle" aria-label="路由图表指标">
      <button aria-pressed={metric === 'scores'} onClick={() => setMetric('scores')}>准确率与回退</button>
      <button aria-pressed={metric === 'time'} onClick={() => setMetric('time')}>预热后路由耗时</button>
    </div>
    {metric === 'scores' ? <Chart key="score" data={routeData} unit="%" limit={104} series={[
      { key: 'correct_percent', name: '整体准确率' }, { key: 'accepted_percent', name: '已路由准确率' }, { key: 'fallback_percent', name: '回退率' },
    ]} /> : <Chart key="time" data={routeData} unit="ms" series={[{ key: 'mean_ms', name: '平均路由耗时' }]} />}
    <div className="table-wrap"><table>
      <thead><tr><th>方法</th><th>整体准确率</th><th>已路由准确率</th><th>回退率</th><th>平均路由耗时</th><th>误选</th></tr></thead>
      <tbody>{routeData.map(row => <tr key={row.name}><th>{row.name}</th>
        <td>{percent(row.accuracy_with_fallbacks_as_errors)}</td><td>{percent(row.accepted_accuracy)}</td>
        <td>{percent(row.fallback_rate)}</td><td>{row.mean_ms.toFixed(2)} ms</td><td>{row.misroutes}</td></tr>)}</tbody>
    </table></div>
    <p className="experiment-footnote">独立测试 120 题，每类 40 题。整体准确率将回退计为未命中。</p>
  </>
}

function External() {
  return <>
    <Chart data={externalData} unit="题" limit={32} series={[{ key: 'correct', name: '回答正确题数' }]} />
    <div className="table-wrap"><table>
      <thead><tr><th>任务</th><th>基础模型</th><th>自动路由</th><th>指定 LoRA</th><th>路由正确 / 回退</th></tr></thead>
      <tbody>{taskIds.map(task => {
        const row = summary.external.statistics[task]
        return <tr key={task}><th>{tasks[task].name}</th><td>{row.scores.base.correct}/{row.images}</td>
          <td>{row.scores.auto.correct}/{row.images}</td><td>{row.scores.task_adapter.correct}/{row.images}</td>
          <td>{row.routing_correct} / {row.fallbacks}</td></tr>
      })}</tbody>
      <tfoot><tr><th>合计</th><td>{ext.scores.base.correct}/{ext.images}</td>
        <td>{ext.scores.auto.correct}/{ext.images}</td><td>{ext.scores.task_adapter.correct}/{ext.images}</td>
        <td>{ext.routing_correct} / {ext.fallbacks}</td></tr></tfoot>
    </table></div>
    <div className="metric-band">
      <span><strong>{ext.routing_correct} / {ext.images}</strong>路由正确</span>
      <span><strong>{ext.fallbacks} 次</strong>回退 · {ext.wrong_adapter} 次误选</span>
      <span><strong>{ext.scores.auto.mean_total_s.toFixed(2)} s</strong>自动模式平均后端总耗时</span>
    </div>
    <p className="experiment-footnote">仅覆盖 30 张外部图片。自动模式和基础模型在本组测试均答对 29 题。</p>
  </>
}

const resource = [
  { key: 'training_seconds', label: '训练耗时', unit: 's' },
  { key: 'training_device_peak_mib', label: 'NVIDIA 整卡峰值', unit: 'MiB' },
  { key: 'torch_peak_allocated_mib', label: 'PyTorch 已分配峰值', unit: 'MiB' },
  { key: 'torch_peak_reserved_mib', label: 'PyTorch 已保留峰值', unit: 'MiB' },
  { key: 'adapterMiB', label: 'Adapter 大小', unit: 'MiB' },
] as const

function Resources() {
  const [selected, setSelected] = useState(0)
  const metric = resource[selected]
  return <>
    <label className="resource-select">显示指标<select value={selected} onChange={e => setSelected(Number(e.target.value))}>
      {resource.map((item, index) => <option key={item.key} value={index}>{item.label}</option>)}
    </select></label>
    <Chart key={metric.key} data={tasksData.map(row => ({ ...row, adapterMiB: row.adapter_bytes / 2 ** 20 }))}
      unit={metric.unit} series={[{ key: metric.key, name: metric.label }]} />
    <div className="table-wrap"><table>
      <thead><tr><th>任务</th><th>训练耗时</th><th>整卡峰值</th><th>已分配 / 已保留峰值</th><th>Adapter</th></tr></thead>
      <tbody>{tasksData.map(row => <tr key={row.name}><th>{row.name}</th><td>{row.training_seconds.toFixed(2)} s</td>
        <td>{row.training_device_peak_mib} MiB</td><td>{row.torch_peak_allocated_mib.toFixed(0)} / {row.torch_peak_reserved_mib.toFixed(0)} MiB</td>
        <td>{mib(row.adapter_bytes)} MiB</td></tr>)}</tbody>
    </table></div>
    <p className="experiment-footnote"><Clock3 size={16} /> Phase 4 首次 Gradio 请求含模型初始化，后端总耗时 59.82 s；外部评测自动模式预热后平均 {ext.scores.auto.mean_total_s.toFixed(2)} s。</p>
  </>
}

export function Experiments() {
  const [tab, setTab] = useState<(typeof tabs)[number]['key']>('training')
  return <section id="experiments" className="section experiment-section">
    <div className="container">
      <div className="section-heading"><p className="section-kicker">EXPERIMENTS</p><h2>用实测结果说话</h2>
        <p>在同一台 RTX 3050 Laptop 4GB 上完成训练与评测。选择实验查看各自口径。</p></div>
      <div className="experiment-card">
        <div className="experiment-tabs" aria-label="实验类型">
          {tabs.map(({ key, text, icon: Icon }) => <button key={key} type="button" aria-pressed={tab === key} onClick={() => setTab(key)}>
            <Icon size={18} />{text}
          </button>)}
        </div>
        <div className="experiment-content">
          {tab === 'training' ? <Training /> : tab === 'routing' ? <Routing /> : tab === 'external' ? <External /> : <Resources />}
        </div>
      </div>
    </div>
  </section>
}
