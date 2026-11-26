import { useEffect, useState } from 'react'
import { Activity, Check, ChevronDown, CircleAlert, Clock3, ImageIcon, Play, Route, X } from 'lucide-react'
import { adapter, asset, examples, taskName, tasks } from './data'
import type { Example, ModelMode, Path, Task } from './data'
import { PathIcon } from './Flow'
import { LiveInference } from './LiveInference'

const labels: Record<ModelMode, string> = { auto: '自动路由', base: '基础模型', task_adapter: '指定 LoRA' }
const filters = ['scienceqa', 'chartqa', 'textvqa', 'fallback'] as const
type Filter = (typeof filters)[number]

function Reference({ example }: { example: Example }) {
  return <>{example.answers.map(answer => {
    const option = example.options?.[answer.charCodeAt(0) - 65]
    return option ? answer + '. ' + option : answer
  }).join(' / ')}</>
}

function Replay({ example }: { example: Example }) {
  const [mode, setMode] = useState<ModelMode>('auto')
  const [phase, setPhase] = useState<number | null>(null)
  const routePath = (example.route.task ?? 'base') as Path
  const steps = ['读取图文', '分析意图', example.fallback ? '回退基础模型' : '选择任务专家',
    example.fallback ? '禁用 Adapter' : '激活 Adapter', '共享基座推理', '展示历史回答']
  const running = phase !== null && phase < steps.length - 1
  useEffect(() => {
    if (!running) return
    const timer = window.setTimeout(() => setPhase(current => current === null ? null : current + 1), 390)
    return () => window.clearTimeout(timer)
  }, [phase, running])
  const prediction = example.predictions[mode]
  return <div className="replay-grid">
    <div className="case-input">
      <div className="column-title"><ImageIcon size={18} /> 图文输入 <span>{tasks[example.task].name}</span></div>
      <figure className="case-image">
        <img src={asset(example.image)} alt={example.title} />
      </figure>
      <div className="image-credit">
        <a href={example.source.url} target="_blank" rel="noreferrer">{example.source.name}</a>
        <span>{example.source.credit || example.source.title}</span>
        <a href={example.source.license_url} target="_blank" rel="noreferrer">{example.source.license}</a>
      </div>
      <p className="image-transform">{example.source.transform}</p>
      <h3 className="small-title">原始问题</h3>
      <p className="case-question">{example.question}</p>
      <div className="reference"><strong>标准答案</strong><span><Reference example={example} /></span></div>
    </div>
    <div className="case-output">
      <div className="column-title"><Activity size={18} /> 路由与模型回答</div>
      <div className="replay-controls">
        <button type="button" className="button button-dark" onClick={() => { setMode('auto'); setPhase(0) }} disabled={running}>
          <Play size={17} fill="currentColor" />{running ? '回放中' : '运行案例回放'}
        </button>
        <span>动画播放与记录耗时独立</span>
      </div>
      <ol className="replay-steps" aria-label="案例回放进度">
        {steps.map((label, index) => <li key={label} className={phase === index ? 'current' : phase !== null && phase > index ? 'complete' : ''} aria-current={phase === index ? 'step' : undefined}>
          <span>{phase !== null && phase > index ? <Check size={12} /> : index + 1}</span>{label}
        </li>)}
      </ol>
      <div className="record-route" data-path={routePath} data-active={running && phase !== null && phase >= 2}>
        <div><PathIcon path={routePath} /><strong>{example.fallback ? '回退至基础模型' : adapter(example.route.task)}</strong></div>
        <p>实际识别 {taskName(example.route.task)} · {example.route.reason}</p>
      </div>
      <div className="segmented answer-tabs" aria-label="比较历史模型模式">
        {(Object.keys(labels) as ModelMode[]).map(item => <button type="button" key={item}
          aria-pressed={mode === item} disabled={running} onClick={() => setMode(item)}>{labels[item]}</button>)}
      </div>
      <div className="answer-box" aria-live="polite">
        {running ? <p className="quiet">正在按步骤播放此案例的记录。</p> : <>
          <div className="answer-header"><span>{adapter(prediction.adapter)}</span>
            <span className={prediction.correct ? 'outcome correct' : 'outcome incorrect'}>
              {prediction.correct ? <Check size={15} /> : <X size={15} />}
              {prediction.correct ? '按原评分正确' : '按原评分错误'}
            </span>
          </div>
          <p className="answer-text">{prediction.answer || '该次回答为空'}</p>
        </>}
      </div>
      <div className="case-metrics">
        <span><Route size={16} />自动路由 <strong>{(example.route.seconds * 1000).toFixed(2)} ms</strong></span>
        <span><Clock3 size={16} />所选模式推理 <strong>{prediction.seconds.toFixed(2)} s</strong></span>
      </div>
    </div>
  </div>
}

export function Playground({ filter, setFilter, active, setActive }: {
  filter: Filter; setFilter: (value: Filter) => void; active: Example; setActive: (value: Example) => void
}) {
  const [view, setView] = useState<'history' | 'live'>('history')
  const inFilter = (item: Example, value: Filter) => value === 'fallback' ? item.fallback : item.task === value && !item.fallback_example
  const visible = examples.filter(item => inFilter(item, filter))
  const choose = (value: Filter) => {
    const next = examples.find(item => inFilter(item, value))
    if (next) { setFilter(value); setActive(next) }
  }
  return <section className="section playground-section" id="playground">
    <div className="container">
      <div className="section-heading heading-with-action">
        <div><p className="section-kicker">PLAYGROUND</p><h2>亲手试一次图文问答</h2>
          <p>对照同一张图的三个历史回答，看看路由怎样选择模型。</p></div>
        <div className="segmented view-tabs" aria-label="体验模式">
          <button type="button" aria-pressed={view === 'history'} onClick={() => setView('history')}>历史实测案例</button>
          <button type="button" aria-pressed={view === 'live'} onClick={() => setView('live')}>本地实时推理</button>
        </div>
      </div>
      {view === 'history' ? <div className="playground-card">
        <div className="playground-toolbar">
          <div className="case-filters" aria-label="历史案例任务">
            {filters.map(item => <button type="button" key={item} aria-pressed={filter === item}
              onClick={() => choose(item)}>{item === 'fallback' ? '低置信度回退' : tasks[item].name}</button>)}
          </div>
          <label className="select-wrap"><span className="sr-only">选择历史案例</span>
            <select value={active.id} onChange={e => {
              const next = visible.find(item => item.id === e.target.value)
              if (next) setActive(next)
            }}>{visible.map(item => <option key={item.id} value={item.id}>{item.title}</option>)}</select><ChevronDown size={16} />
          </label>
        </div>
        <div className="history-banner"><CircleAlert size={17} /> 历史实测案例回放，非实时模型推理。</div>
        <Replay key={active.id} example={active} />
      </div> : <LiveInference />}
    </div>
  </section>
}

export function defaultCase(task: Task) {
  return examples.find(item => item.task === task && !item.fallback_example) ?? examples[0]
}
