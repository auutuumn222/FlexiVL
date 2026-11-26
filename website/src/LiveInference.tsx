import { useRef, useState } from 'react'
import { Cable, CheckCircle2, CircleAlert, ExternalLink, LoaderCircle, Upload } from 'lucide-react'
import type { Client as GradioClient } from '@gradio/client'

const defaultServer = 'http://127.0.0.1:7860'
const presets = ['基础模型', 'ScienceQA LoRA', 'ChartQA LoRA', 'TextVQA LoRA']
const configuredServer = import.meta.env.VITE_GRADIO_URL?.trim()
const localDevelopment = import.meta.env.DEV

function connectionUrl(value: string) {
  const url = new URL(value.trim())
  if (!['https:', 'http:'].includes(url.protocol) || url.username || url.password || url.search || url.hash) {
    throw new Error('请输入不含令牌、账户或查询参数的 Gradio HTTP(S) 服务地址。')
  }
  if (localDevelopment && url.href === defaultServer + '/') return window.location.origin + '/__gradio'
  if (window.location.protocol === 'https:' && url.protocol !== 'https:') {
    throw new Error('当前页面通过 HTTPS 打开，请在本地开发网站连接 HTTP Gradio，或填写可访问的 HTTPS 服务。')
  }
  return url.href.replace(/\/$/, '')
}

export function LiveInference() {
  const [address, setAddress] = useState(configuredServer || (localDevelopment ? defaultServer : ''))
  const [state, setState] = useState<'idle' | 'connecting' | 'ready' | 'failed'>('idle')
  const [message, setMessage] = useState('')
  const [formError, setFormError] = useState('')
  const [choices, setChoices] = useState<string[]>(presets.slice(0, 1))
  const [image, setImage] = useState<File | null>(null)
  const [question, setQuestion] = useState('')
  const [selection, setSelection] = useState('自动识别')
  const [mode, setMode] = useState(presets[0])
  const [routing, setRouting] = useState('语义匹配')
  const [busy, setBusy] = useState(false)
  const [result, setResult] = useState<{ answer: string; metrics: string } | null>(null)
  const client = useRef<GradioClient | null>(null)

  async function connect() {
    setState('connecting')
    setMessage('')
    setResult(null)
    setFormError('')
    const attempt = new AbortController()
    const timeout = setTimeout(() => attempt.abort(), 6500)
    try {
      const endpoint = connectionUrl(address)
      const response = await fetch(endpoint + '/config', { signal: attempt.signal })
      if (!response.ok) throw new Error('无法读取服务配置，请确认 Gradio 已启动。')
      const config = await response.json() as { dependencies?: { api_name?: string }[];
        components?: { props: { label?: string; choices?: [string, string][] } }[] }
      if (!config.dependencies?.some(item => item.api_name === 'answer')) {
        throw new Error('服务未提供 FlexiVL 的 /answer 接口，请核对连接地址。')
      }
      const { Client } = await import('@gradio/client')
      const connected = await Client.connect(endpoint, { status_callback: () => undefined })
      const modes = config.components?.find(item => item.props.label === '模型模式')?.props.choices?.map(item => item[1])
      setChoices(modes?.length ? presets.filter(item => modes.includes(item)) : presets.slice(0, 1))
      setMode(presets[0])
      client.current = connected
      setState('ready')
      setMessage('已连接 FlexiVL Gradio 服务。')
    } catch (error) {
      client.current = null
      setState('failed')
      setMessage(error instanceof Error && error.name !== 'AbortError'
        ? error.message : '无法连接，请检查服务地址和浏览器网络权限。')
    } finally {
      clearTimeout(timeout)
    }
  }

  async function submit(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (!client.current || !image || !question.trim() || busy) return
    setBusy(true)
    setResult(null)
    setFormError('')
    try {
      const { handle_file } = await import('@gradio/client')
      const response = await client.current.predict('/answer', [
        handle_file(image), question.trim(), selection, mode, routing,
      ])
      const outputs = response.data as unknown[]
      if (typeof outputs?.[0] !== 'string' || typeof outputs?.[1] !== 'string') throw new Error('服务返回的数据与 FlexiVL 接口不一致。')
      setResult({ answer: outputs[0], metrics: outputs[1] })
    } catch (error) {
      setFormError(error instanceof Error ? error.message : typeof error === 'string' ? error : 'Gradio 推理请求失败。')
    } finally {
      setBusy(false)
    }
  }

  return <div className="playground-card live-card">
    <div className="live-connect">
      <h3><Cable size={22} /> 连接 Gradio 实时推理</h3>
      <div className="connection-row">
        <label>Gradio 服务地址<input type="url" placeholder={localDevelopment ? defaultServer : 'https://你的 Gradio 服务地址'}
          value={address} disabled={state === 'connecting' || busy} onChange={e => {
            setAddress(e.target.value); client.current = null; setState('idle'); setMessage(''); setResult(null)
          }} /></label>
        <button type="button" className="button button-dark" disabled={!address.trim() || state === 'connecting' || busy} onClick={connect}>
          {state === 'connecting' ? <LoaderCircle className="spin" size={18} /> : <Cable size={18} />}
          {state === 'connecting' ? '连接中' : '测试连接'}
        </button>
      </div>
      <p role="status" className={state === 'ready' ? 'connection-status ready' : 'connection-status'}>
        {state === 'ready' ? <CheckCircle2 size={17} /> : <CircleAlert size={17} />}
        {message || '实时服务未连接，请连接正在运行的 FlexiVL Gradio。'}
      </p>
      <p className="quiet">网站仅在提交时把图片和问题发送到已连接的服务。首次加载模型可能需要约一分钟。</p>
      <details className="local-help">
        <summary>如何启动本地推理</summary>
        <p>在 FlexiVL 项目根目录准备模型和 Python 依赖后运行以下命令，再使用本地网站连接。</p>
        <code>.\.venv\Scripts\python.exe app.py</code>
        <a href={defaultServer} target="_blank" rel="noreferrer">打开本机 Gradio <ExternalLink size={14} /></a>
      </details>
    </div>
    {state === 'ready' && <div className="live-body">
      <form className="live-form" onSubmit={submit}>
        <label className="upload-field"><Upload size={21} /><strong>{image?.name ?? '上传图片'}</strong>
          <input type="file" accept="image/*" required onChange={e => setImage(e.target.files?.[0] ?? null)} />
        </label>
        <label>你的问题<textarea required rows={3} value={question} onChange={e => setQuestion(e.target.value)} /></label>
        <div className="form-options">
          <label>任务选择<select value={selection} onChange={e => setSelection(e.target.value)}><option>自动识别</option><option>手动选择</option></select></label>
          {selection === '自动识别' ? <label>路由方式<select value={routing} onChange={e => setRouting(e.target.value)}>
            <option>语义匹配</option><option>关键词</option></select></label>
            : <label>模型模式<select value={mode} onChange={e => setMode(e.target.value)}>
              {choices.map(item => <option key={item}>{item}</option>)}</select></label>}
        </div>
        <button type="submit" className="button button-primary" disabled={!image || !question.trim() || busy}>
          {busy && <LoaderCircle className="spin" size={18} />}{busy ? '等待 Gradio 响应' : '开始实时推理'}
        </button>
      </form>
      <div className="live-result" aria-live="polite">
        <h3>实时模型回答</h3>
        {formError ? <p className="form-error" role="alert">{formError}</p>
          : result ? <><p className="answer-text">{result.answer || '本次回答为空'}</p><pre className="live-metrics">{result.metrics}</pre></>
          : <p className="quiet">{busy ? '已向 Gradio 提交请求，正在等候返回结果。' : '上传图片并提交问题后，在这里查看真实回答。'}</p>}
      </div>
    </div>}
  </div>
}
