import cases from './data/cases.json'
import summary from '../../docs/experiment_summary.json'

export const taskIds = ['scienceqa', 'chartqa', 'textvqa'] as const
export type Task = (typeof taskIds)[number]
export type Path = Task | 'base'
export type ModelMode = 'base' | 'auto' | 'task_adapter'

export const tasks = {
  scienceqa: { name: 'ScienceQA', label: '科学问答', metric: '选项准确率', description: '从科学示意图、插图中找出支持选项的线索。', image: 'images/cases/s01.png' },
  chartqa: { name: 'ChartQA', label: '图表理解', metric: 'Relaxed Accuracy', description: '读取坐标、对比趋势，从图表中找到数值答案。', image: 'images/cases/c01.png' },
  textvqa: { name: 'TextVQA', label: '图片文字问答', metric: 'VQA 共识分', description: '读取招牌、商品包装和公共标识里的文字。', image: 'images/cases/t01.jpg' },
} as const

export type Prediction = {
  answer: string
  correct: boolean
  adapter: string | null
  seconds: number
  peak_allocated_mib: number
  peak_reserved_mib: number
}

export type Example = {
  id: string
  title: string
  task: Task
  fallback_example: boolean
  image: string
  question: string
  answers: string[]
  options: string[] | null
  source: { name: string; title: string; url: string; credit: string; license: string; license_url: string; transform: string }
  route: {
    task: string | null
    reason: string
    seconds: number
    scores: Record<Task | 'other', number>
    similarities: Record<Task | 'other', number>
    margin: number
  }
  fallback: boolean
  predictions: Record<ModelMode, Prediction>
}

export const examples = cases as Example[]
export { summary }
export const repository = 'https://github.com/auutuumn222/FlexiVL'
export const doc = (file: string) => repository + '/blob/main/docs/' + file
export const asset = (path: string) => import.meta.env.BASE_URL + path
export const percent = (number: number) => (number * 100).toFixed(2) + '%'
export const mib = (bytes: number) => (bytes / 2 ** 20).toFixed(1)
export const adapter = (task: string | null) =>
  task && task in tasks ? tasks[task as Task].name + ' LoRA' : '基础模型'
export const taskName = (task: string | null) =>
  task && task in tasks ? tasks[task as Task].name : '通用 / 未分配任务'

export function comparison(task: Task) {
  const { baseline, lora } = summary.formal_training[task].validation
  return {
    base: 'accuracy' in baseline ? baseline.accuracy : baseline.score,
    lora: 'accuracy' in lora ? lora.accuracy : lora.score,
  }
}
