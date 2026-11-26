import { useEffect, useState } from 'react'
import { BookOpen, Check, CircuitBoard, Cpu, ExternalLink, Github, Layers3, Menu, Plus, RotateCcw, X } from 'lucide-react'
import { Architecture, HeroFlow, PathIcon } from './Flow'
import type { FlowNode } from './Flow'
import { Experiments } from './Experiments'
import { defaultCase, Playground } from './Playground'
import { adapter, asset, comparison, doc, examples, mib, percent, repository, summary, taskIds, tasks } from './data'
import type { Path, Task } from './data'


const nav = [
  ['overview', '项目概览'], ['playground', '在线体验'], ['architecture', '系统架构'],
  ['highlights', '技术亮点'], ['experiments', '实验结果'], ['adaptation', '增量适配'], ['references', '参考资料'],
] as const

const formal = summary.formal_training.scienceqa.training
const sem = summary.routing.methods.semantic
const keyword = summary.routing.methods.keyword
const routeSettings = summary.routing.settings

function Header() {
  const [menu, setMenu] = useState(false)
  const [current, setCurrent] = useState<string>(window.location.hash.slice(1) || 'overview')
  useEffect(() => {
    const onHash = () => setCurrent(window.location.hash.slice(1) || 'overview')
    window.addEventListener('hashchange', onHash)
    return () => window.removeEventListener('hashchange', onHash)
  }, [])
  return <header className="site-header">
    <div className="container header-inner">
      <a className="brand" href="#overview" onClick={() => setMenu(false)}><span><CircuitBoard size={22} /></span>FlexiVL</a>
      <button type="button" className="mobile-menu" aria-controls="page-nav" aria-expanded={menu} onClick={() => setMenu(!menu)}
        aria-label={menu ? '关闭导航' : '打开导航'}>{menu ? <X size={26} /> : <Menu size={26} />}</button>
      <nav id="page-nav" className={menu ? 'main-nav open' : 'main-nav'} aria-label="网站导航">
        {nav.map(([id, label]) => <a key={id} href={'#' + id} aria-current={current === id ? 'location' : undefined}
          onClick={() => setMenu(false)}>{label}</a>)}
        <a className="nav-github" href={repository} target="_blank" rel="noreferrer"><Github size={17} /> GitHub</a>
      </nav>
    </div>
  </header>
}

function Hero({ path, onPath }: { path: Path; onPath: (value: Path) => void }) {
  return <section id="overview" className="hero">
    <div className="container">
      <div className="hero-layout">
        <div className="hero-copy">
          <p className="hero-kicker"><Cpu size={17} /> 面向低资源设备的多模态系统</p>
          <h1>让多模态 AI<br />在本地学会<span>新任务</span></h1>
          <p className="hero-description">FlexiVL 在 4GB 显存上微调三个 LoRA Adapter，用 CPU 语义路由为每个图文问题挑选合适的模型模式。</p>
          <div className="hero-actions">
            <a className="button button-primary" href="#playground">开始体验</a>
            <a className="button button-outline" href={repository} target="_blank" rel="noreferrer"><Github size={19} /> 查看 GitHub</a>
          </div>
        </div>
        <HeroFlow path={path} onPath={onPath} />
      </div>
      <dl className="hero-stats">
        <div><dt>已验证的 GPU 专用显存</dt><dd>4 <small>GB</small></dd></div>
        <div><dt>独立 LoRA 任务专家</dt><dd>3</dd></div>
        <div><dt>单任务 Adapter 权重</dt><dd>{mib(formal.adapter_bytes)} <small>MiB</small></dd></div>
        <div><dt>语义路由整体准确率</dt><dd>{percent(sem.accuracy_with_fallbacks_as_errors)}</dd></div>
      </dl>
    </div>
  </section>
}

function TaskGallery({ tryTask }: { tryTask: (task: Task) => void }) {
  return <section id="tasks" className="section task-section">
    <div className="container">
      <div className="section-heading"><p className="section-kicker">THREE TASKS</p><h2>同一基座，三种图文任务</h2></div>
      <div className="task-gallery">
        {taskIds.map(task => {
          const pair = comparison(task)
          const delta = Math.abs((pair.lora - pair.base) * 100)
          return <article className="task-card" key={task} data-path={task}>
            <a className="task-thumb" href="#playground" onClick={() => tryTask(task)}>
              <img src={asset(tasks[task].image)} alt={defaultCase(task).title} loading="lazy" />
            </a>
            <div className="task-card-body">
              <h3><PathIcon path={task} /> {tasks[task].name}</h3><p>{tasks[task].description}</p>
              <div className="task-score"><span>{tasks[task].metric}</span>
                <strong>{percent(pair.base)} <span aria-label="变为">→</span> {percent(pair.lora)}</strong>
                <small className={pair.lora < pair.base ? 'negative' : 'positive'}>{pair.lora < pair.base ? '−' : '+'}{delta.toFixed(2)} pp</small>
              </div>
              <a className="task-link" href="#playground" onClick={() => tryTask(task)}>查看历史案例</a>
            </div>
          </article>
        })}
      </div>
    </div>
  </section>
}

function Highlights() {
  const lessonCases = examples.filter(example => ['s01', 'c07', 't01', 's04'].includes(example.id))
  const [selected, setSelected] = useState(lessonCases[0].id)
  const example = lessonCases.find(item => item.id === selected) ?? lessonCases[0]
  const route = example.route
  const rows = [
    ...taskIds.map(key => ({ key, label: tasks[key].name })),
    { key: 'other', label: '通用类' } as const,
  ]
  return <section className="section highlights-section" id="highlights">
    <div className="container">
      <div className="section-heading"><p className="section-kicker">HIGHLIGHTS</p><h2>把计算留给真正需要的地方</h2></div>
      <div className="highlight-layout">
        <article className="highlight-card">
          <div className="highlight-icon"><Layers3 size={24} /></div>
          <h3>4GB 显存上的 QLoRA</h3>
          <p>NF4 双重量化装载基座，冻结视觉编码器和语言基座。训练只更新语言层 LoRA，三个任务各存一份权重。</p>
          <div className="weight-stack"><div><Layers3 size={18} />共享冻结基座 <strong>Qwen3-VL-2B</strong></div>
            <div><Plus size={18} />单任务增量 <strong>{mib(formal.adapter_bytes)} MiB</strong></div></div>
          <dl className="train-settings">
            {[['Rank', formal.rank], ['Alpha', formal.alpha], ['Batch size', formal.batch_size], ['梯度累积', 4],
              ['每任务样本', formal.samples], ['每任务更新', formal.optimizer_steps]].map(([label, value]) =>
              <div key={label}><dt>{label}</dt><dd>{value}</dd></div>)}
          </dl>
        </article>
        <article className="highlight-card semantic-card">
          <div className="highlight-icon"><CircuitBoard size={24} /></div>
          <h3>CPU 语义路由与置信度回退</h3>
          <p>MiniLM INT8 ONNX 将问题编码为向量，比较各任务示例的余弦相似度，再结合图表外观和选项结构排序。</p>
          <label className="lesson-select">查看真实路由记录<select value={selected} onChange={e => setSelected(e.target.value)}>
            {lessonCases.map(item => <option key={item.id} value={item.id}>{item.title}</option>)}</select></label>
          <div className="route-bars" aria-label="记录中的排序得分">
            {rows.map(({ key, label }) => <div key={key}><span>{label}</span><div className="route-bar-track">
              <div style={{ width: Math.max(0, Math.min(100, route.scores[key] * 100)) + '%' }} />
            </div><strong>{route.scores[key].toFixed(3)}</strong></div>)}
          </div>
          <p className="lesson-result"><strong>{example.fallback ? '回退基础模型' : adapter(route.task)}</strong>
            <span>排序差 {route.margin.toFixed(3)} · 门槛 {routeSettings.min_margin.toFixed(2)}</span></p>
          <small className="quiet">条形显示含结构线索的排序分。原始余弦门槛 {routeSettings.min_similarity}，分数未转换成概率。</small>
        </article>
      </div>
      <div className="highlight-footer">
        <strong>整体路由准确率 +{((sem.accuracy_with_fallbacks_as_errors - keyword.accuracy_with_fallbacks_as_errors) * 100).toFixed(2)} 个百分点</strong>
        <span>语义路由仍出现 {sem.misroutes} 次误选，已路由准确率 {percent(sem.accepted_accuracy)}。</span>
      </div>
    </div>
  </section>
}

function Adaptation() {
  const [count, setCount] = useState(0)
  const stage = count ? summary.incremental.stages[count - 1] : undefined
  const comparisons = summary.incremental.old_task_comparison.filter(item => item.to_stage === count)
  const weight = taskIds.slice(0, count).reduce((total, task) => total + summary.formal_training[task].training.adapter_bytes, 0)
  return <section className="section adaptation-section" id="adaptation">
    <div className="container">
      <div className="section-heading"><p className="section-kicker">ADAPTATION</p><h2>逐个注册新任务</h2>
        <p>回看真实的增量注册实验。在浏览器里按顺序加入三个已训练 Adapter。</p></div>
      <div className="adapt-grid">
        <div className="adapt-board">
          <div className="adapt-base"><Layers3 size={24} /><div><strong>Qwen3-VL-2B-Instruct</strong><span>共享冻结基座始终保持不变</span></div></div>
          <div className="adapt-list">{taskIds.map((task, index) => <div key={task} data-active={index < count} data-path={task}>
            <PathIcon path={task} /><span>{tasks[task].name}</span>{index < count ? <Check size={17} /> : <small>待注册</small>}
          </div>)}</div>
          <div className="adapt-actions">
            <button type="button" className="button button-primary" disabled={count === 3}
              onClick={() => setCount(count + 1)}><Plus size={18} />{count < 3 ? '注册 ' + tasks[taskIds[count]].name : '全部已注册'}</button>
            <button type="button" className="button button-light" disabled={!count} onClick={() => setCount(0)}><RotateCcw size={17} />重置</button>
          </div>
        </div>
        <div className="adapt-record" aria-live="polite">
          <dl><div><dt>已注册 Adapter</dt><dd>{count}/3</dd></div>
            <div><dt>累计权重</dt><dd>{mib(weight)} <small>MiB</small></dd></div></dl>
          <h3>{stage ? '阶段 ' + count + ' 的实测记录' : '从共享基座开始'}</h3>
          {stage ? <>
            <p>整卡峰值 {stage.device_peak_mib} MiB，新增 Adapter 加载 {stage.new_adapter_gpu_load_seconds.toFixed(2)} 秒。</p>
            <p>{summary.incremental.unchanged_weights ? 'Adapter 注册前后 SHA-256 一致。' : 'Adapter 注册前后 SHA-256 存在变化。'}</p>
            {comparisons.length ? <ul>{comparisons.map(item => <li key={item.task}>
              {tasks[item.task as Task].name} 固定旧题原始回答 {item.identical_outputs}/{item.n} 一致
            </li>)}</ul> : <p>第一阶段建立旧题对照记录。</p>}
          </> : <p>点击注册后查看对应阶段的显存、权重校验和旧题对比。</p>}
          <p className="quiet">交互展示已有注册实验，旧题一致性结论限于固定样本。</p>
        </div>
      </div>
    </div>
  </section>
}

const papers = [
  ['LoRA', 'ICLR 2022', '冻结预训练模型，通过低秩权重更新适配具体任务。', 'https://arxiv.org/abs/2106.09685'],
  ['QLoRA', 'NeurIPS 2023', '将冻结基座以 4-bit 加载，以较低显存训练 LoRA。', 'https://arxiv.org/abs/2305.14314'],
  ['Progressive LoRA', 'Findings of ACL 2025', 'FlexiVL 借鉴逐任务扩充 LoRA 的思想，采用独立 Adapter 和应用层路由。', 'https://aclanthology.org/2025.findings-acl.143/'],
]

function About() {
  const references = [
    ['中文技术报告', doc('project_report.md')], ['复现手册', doc('reproduction.md')],
    ['Qwen 模型卡', 'https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct'],
    ['ScienceQA 数据', 'https://huggingface.co/datasets/lmms-lab/ScienceQA-IMG'],
    ['ChartQA 数据', 'https://huggingface.co/datasets/HuggingFaceM4/ChartQA'],
    ['TextVQA 数据', 'https://huggingface.co/datasets/lmms-lab-encoder/textvqa'],
    ['第三方素材与许可', doc('third_party.md')],
  ]
  return <>
    <section className="section actual-section" id="gradio">
      <div className="container actual-grid">
        <div className="section-heading"><p className="section-kicker">LOCAL SYSTEM</p><h2>真实运行的 Gradio 界面</h2>
          <p>上传图片后可自动识别或手动指定任务。结果面板记录实际 Adapter、回答、路由、推理和显存。</p>
          <small className="quiet">截图来自一次真实冷启动请求，显示当次后端总耗时 60.44 秒。</small>
          <a className="section-link" href={doc('reproduction.md')} target="_blank" rel="noreferrer"><BookOpen size={17} /> 查看本机启动说明</a>
        </div>
        <figure className="actual-image"><img src={asset('images/flexivl-gradio.png')} alt="FlexiVL Gradio 实测截图，植物细胞题激活 ScienceQA LoRA 后回答 B" loading="lazy" /></figure>
      </div>
    </section>
    <section className="section references-section" id="references">
      <div className="container">
        <div className="section-heading"><p className="section-kicker">REFERENCES</p><h2>论文与项目资料</h2>
          <p>逐任务扩充 LoRA 是参考设计思想。当前系统在请求级切换 Adapter，ProgLoRA 的任务回忆与分配算法未在项目中复现。</p></div>
        <div className="paper-list">{papers.map(([name, venue, description, url]) => <a key={name} href={url} target="_blank" rel="noreferrer">
          <BookOpen size={22} /><div><strong>{name}</strong><small>{venue}</small><p>{description}</p></div><ExternalLink size={16} />
        </a>)}</div>
        <div className="resource-links">{references.map(([label, link]) => <a key={label} href={link} target="_blank" rel="noreferrer">{label}</a>)}</div>
        <div className="limitations">
          <h3>结果的适用范围</h3>
          <p>本机 4GB 可以训练和运行这三个 Adapter。TextVQA 验证分略降，外部 30 题上自动模式与基础模型同为 29/30，尚不足以说明普遍收益。细小文字受视觉 Token 预算影响，语义路由仍有误选，首次加载较慢。</p>
        </div>
      </div>
    </section>
    <footer><div className="container footer-inner"><a className="brand" href="#overview"><span><CircuitBoard size={19} /></span>FlexiVL</a>
      <p>轻量化多模态增量任务适配与智能路由系统</p><a href={repository} target="_blank" rel="noreferrer"><Github size={19} /> GitHub</a></div></footer>
  </>
}

export default function App() {
  const [filter, setFilter] = useState<Task | 'fallback'>('scienceqa')
  const [active, setActive] = useState(() => defaultCase('scienceqa'))
  const [path, setPath] = useState<Path>('scienceqa')
  const [node, setNode] = useState<FlowNode>('route')
  const [playgroundVersion, setPlaygroundVersion] = useState(0)
  useEffect(() => {
    const fragment = window.location.hash
    if (!fragment) return
    const frame = window.requestAnimationFrame(() => {
      if (window.location.hash === fragment) {
        document.getElementById(fragment.slice(1))?.scrollIntoView({ behavior: 'instant' })
      }
    })
    return () => window.cancelAnimationFrame(frame)
  }, [])
  function tryTask(task: Task) {
    setFilter(task)
    setActive(defaultCase(task))
    setPlaygroundVersion(v => v + 1)
  }
  return <>
    <a className="skip-link" href="#playground">跳到在线体验</a>
    <Header />
    <main>
      <Hero path={path} onPath={setPath} />
      <Playground key={playgroundVersion} filter={filter} setFilter={setFilter} active={active} setActive={setActive} />
      <section className="section architecture-section" id="architecture">
        <div className="container"><div className="section-heading"><p className="section-kicker">ARCHITECTURE</p>
          <h2>一个请求如何到达模型</h2><p>选择一条路径或点击模块，查看 CPU 与 GPU 的分工。</p></div>
          <Architecture path={path} onPath={setPath} node={node} onNode={setNode} />
        </div>
      </section>
      <TaskGallery tryTask={tryTask} />
      <Highlights />
      <Experiments />
      <Adaptation />
      <About />
    </main>
  </>
}
