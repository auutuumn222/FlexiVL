import { BrainCircuit, CircuitBoard, FlaskConical, ImageIcon, Layers3, MessageSquareText, ScanText, ChartNoAxesCombined } from 'lucide-react'
import { adapter, tasks } from './data'
import type { Path } from './data'

export const paths = ['scienceqa', 'chartqa', 'textvqa', 'base'] as const
const pathIcons = { scienceqa: FlaskConical, chartqa: ChartNoAxesCombined, textvqa: ScanText, base: Layers3 }
const details = {
  input: { title: '输入与界面', description: 'Gradio 接收真实图片与问题。自动模式先识别任务，手动模式直接使用指定模型。' },
  route: { title: 'CPU 智能路由', description: '规则支路匹配关键词；语义支路用 MiniLM INT8 ONNX 在 CPU 上编码问题，比较中英文示例和弱图像线索。' },
  experts: { title: 'PEFT Adapter 注册', description: '各任务权重按需读取，推理时只激活选中的 LoRA。回退时禁用所有 Adapter，由同一份基础模型回答。' },
  model: { title: '共享 GPU 基座', description: 'GPU 只维护一份 NF4 Qwen3-VL-2B-Instruct。三个任务各保存约 33.3 MiB 的语言层增量权重。' },
  output: { title: '模型回答与性能指标', description: '返回模型生成的答案、实际 Adapter、路由和推理耗时，以及 PyTorch 峰值显存。' },
}
export type FlowNode = keyof typeof details

export function PathIcon({ path, size = 19 }: { path: Path; size?: number }) {
  const Icon = pathIcons[path]
  return <Icon size={size} aria-hidden="true" />
}

export function PathPills({ path, onPath }: { path: Path; onPath: (value: Path) => void }) {
  return <div className="path-pills" aria-label="选择推理路径">
    {paths.map((item) => <button key={item} type="button" className="path-pill" aria-pressed={path === item}
      data-path={item} onClick={() => onPath(item)}>
      <PathIcon path={item} size={16} />{item === 'base' ? '基础模型回退' : tasks[item].name}
    </button>)}
  </div>
}

export function HeroFlow({ path, onPath }: { path: Path; onPath: (value: Path) => void }) {
  return <div className="hero-flow">
    <div className="flow-top"><span><CircuitBoard size={17} /> 请求级模型调度</span><span>CPU / GPU</span></div>
    <div className="hero-input">
      <div><ImageIcon size={21} /><span>图片与问题</span></div>
      <span className="flow-link" aria-hidden="true" />
      <div><BrainCircuit size={21} /><span>智能路由</span></div>
    </div>
    <div className="hero-branches">
      {paths.map(item => <button key={item} type="button" data-path={item} aria-pressed={item === path} onClick={() => onPath(item)}>
        <PathIcon path={item} size={17} /><span>{item === 'base' ? '基础模型' : tasks[item].name}</span>
      </button>)}
    </div>
    <div className="hero-base">
      <Layers3 size={21} /><div><strong>Qwen3-VL-2B-Instruct</strong><small>共享冻结基座 · NF4 4-bit</small></div>
      <span className="hero-gpu">GPU</span>
    </div>
    <span className="hero-flow-note"><span aria-hidden="true" /> 当前路径使用 {adapter(path === 'base' ? null : path)}</span>
  </div>
}

export function Architecture({ path, onPath, node, onNode }: { path: Path; onPath: (value: Path) => void; node: FlowNode; onNode: (value: FlowNode) => void }) {
  const nodes = [
    { id: 'input', Icon: ImageIcon, title: 'Gradio 界面', small: '图片与问题' },
    { id: 'route', Icon: BrainCircuit, title: 'CPU 智能路由', small: '规则 / 语义' },
    { id: 'experts', Icon: CircuitBoard, title: 'Adapter 选择', small: adapter(path === 'base' ? null : path) },
    { id: 'model', Icon: Layers3, title: '共享 GPU 基座', small: 'Qwen3-VL · NF4' },
    { id: 'output', Icon: MessageSquareText, title: '模型回答', small: '答案与性能指标' },
  ] as const
  return <div className="architecture-board">
    <PathPills path={path} onPath={(value) => { onPath(value); onNode('experts') }} />
    <div className="architecture-track">
      {nodes.map(({ id, Icon, title, small }) => <button key={id} type="button" className="architecture-node"
        data-path={path} aria-pressed={node === id} onClick={() => onNode(id)}>
        <Icon size={23} /><strong>{title}</strong><span>{small}</span>
      </button>)}
    </div>
    <div className="node-detail" aria-live="polite"><strong>{details[node].title}</strong><p>{details[node].description}</p></div>
    <p className="quiet">自动模式经过 CPU 路由；手动模式由界面直接指定 Adapter 或基础模型。</p>
  </div>
}
