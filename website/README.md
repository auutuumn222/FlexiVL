# FlexiVL 项目官网

这是 FlexiVL 的中文项目展示与互动网站。React、Vite 和 TypeScript 负责页面，Recharts 绘制实测图表，Lucide 提供图标。历史案例、架构路径、路由观察和增量注册演示都在浏览器运行。

## 本地开发

需要 Node.js 22.12 或以上，部署流程使用 Node.js 24。从项目根目录执行。

```powershell
Set-Location website
npm ci
npm run dev
```

默认访问 [http://127.0.0.1:5173/](http://127.0.0.1:5173/)。Windows PowerShell 阻止执行 npm.ps1 时，使用 `npm.cmd`。

## 历史案例与实时推理

- **历史实测案例**读取已打包的 Phase 4 图像和真实记录。动画以固定节奏播放，显示的路由与推理耗时来自原始记录。图表从仓库的 `docs/experiment_summary.json` 读取。
- **本地实时推理**需要已启动的 FlexiVL Gradio 服务和已准备好的权重。在项目根目录运行 `.\.venv\Scripts\python.exe app.py`，然后在网站切换到“本地实时推理”并点击“测试连接”。本地开发服务器默认代理 `http://127.0.0.1:7860` 的 `/answer` 接口。地址可在页面中修改；默认代理目标可在 `website/.env.local` 用 `FLEXIVL_GRADIO_PROXY` 指定。
- 公网页面可在访客主动配置、浏览器允许 HTTPS 与跨域访问时连接相应 Gradio 服务。GitHub Pages 无法提供 Python 推理。同一页面保留未连接提示、本机启动命令和历史模式。`VITE_GRADIO_URL` 如被设置会成为浏览器可见的预填地址，里面只能放公开的服务地址。默认构建留空。

需要重新导出这 10 个案例时，从项目根目录使用安装了 Pillow 的现有 Python，运行 `.\.venv\Scripts\python.exe website/scripts/export_cases.py`。脚本核验图片哈希、问题和答案，复制网站所用图片并保留许可。三张较大的照片在网页中保留构图并按比例压缩。[第三方素材来源](../docs/third_party.md)

## 构建与子路径预览

```powershell
Set-Location website
npm ci
npm run build
npm run preview
```

预览地址为 [http://127.0.0.1:4173/FlexiVL/](http://127.0.0.1:4173/FlexiVL/)。生产构建的基路径是 `/FlexiVL/`，输出在 `website/dist/`。导航使用单页锚点。案例图片通过 Vite 的 `BASE_URL` 拼接，JS、CSS 和页面图标由 Vite 处理子路径。

## 部署到 GitHub Pages

1. 在 [仓库 Pages 设置](https://github.com/auutuumn222/FlexiVL/settings/pages) 中将 **Build and deployment → Source** 设为 **GitHub Actions**。
2. 将 `website/` 的源码、案例素材、依赖锁文件，以及根目录的 `.gitignore` 和 `.github/workflows/deploy-pages.yml` 提交到 `main`。构建读取已有 `docs/experiment_summary.json`。发布产物由 Actions 生成。
3. `main` 更新站点文件、实验摘要或工作流时会触发构建。也可以在 Actions 中打开 **Deploy FlexiVL to GitHub Pages**，点击 **Run workflow**。
4. 工作流用 Node.js 24 和 `npm ci` 安装依赖，执行 `npm run build`，上传 `website/dist/`，由官方 Pages Actions 发布。成功后访问 [FlexiVL 官网](https://auutuumn222.github.io/FlexiVL/)。

[GitHub Actions 官方部署说明](https://docs.github.com/en/pages/getting-started-with-github-pages/using-custom-workflows-with-github-pages) · [Vite 的 GitHub Pages 说明](https://vite.dev/guide/static-deploy.html#github-pages)
