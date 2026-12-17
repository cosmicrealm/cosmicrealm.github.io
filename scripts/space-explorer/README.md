# 太空探索的独立构建

这里保存太空探索的源码、资源和构建工具，发布目录是 `projects/space-explorer/`。构建不读取本机 Codex、Claude Code 或 skill 安装目录。

需要 Node.js 20 或更新版本。在此目录执行：

```sh
npm ci
npm run build
npm run check
```

首次 `npm ci` 需要访问 npm registry。依赖版本与完整性由 `package-lock.json` 固定；安装完成后，构建不需要联网。不要提交 `node_modules/`。

## 修改与发布

- `src/` 保存界面、科普内容和模拟代码；`src/main.js` 是入口，`src/style.css` 是页面样式。
- `media/` 保存同源图片、短视频、GLB 与韦伯压缩几何数据。`webb-mesh.bin` 的内容是 gzip 压缩数据，使用 `.bin` 避免静态服务器对 `.gz` 自动解压；运行时仍由 `DecompressionStream` 解码。
- `vendor/teardown/` 只保留原 skill 所需的工具函数、基础样式和 MIT 许可。
- `build.mjs` 生成小型中文 HTML 入口，以及带内容哈希的 JavaScript、CSS、字体和媒体文件。资源由最终 JS 模块的 `import.meta.url` 定位，可部署在嵌套目录。
- `projects/space-explorer/assets/share.jpg` 由站点维护者提供，构建会保留。不要手改生成的 `index.html` 或带哈希的资产；重建会替换它们。
- `build-manifest.json` 记录生成文件、长度和 SHA-256。重建只清理旧清单内不再使用的文件，不删除手工维护的分享图。
- `THIRD_PARTY_NOTICES.txt` 合并开源代码、字体与星表许可；模型、纹理与科学影像的逐项署名也保留在应用中。

构建后的文件应与源码一起提交，Jekyll 会将项目目录作为静态资源发布。预览遵循仓库根目录 `AGENTS.md` 的 Docker Compose 流程。

## 网络与降级

常规场景、历史任务回放与天文知识不依赖外部 API；行星、月球及当地星空按设备时间在浏览器中计算。图片、模型和媒体均从本站加载。

“IP 定位”由用户点击后请求 IP.SB。无法定位时可以手工输入经纬度。“同步到现在”先本地更新行星和月球，再尝试访问 CelesTrak 的哈勃轨道元素及 IMCCE 的韦伯星历；服务超时、CORS 限制或离线时保留已有缓存或使用标明的教学轨道。公网 IP 表示网络出口的粗略位置，不是精确 GPS。

哈勃数据至少间隔两小时请求，轨道历元有效期三天；韦伯数据在本地缓存六小时，失败时可使用覆盖目标时刻且不超过七天的缓存。当地天空快照由浏览器生成和下载，不会上传图片。

## 验证范围

`npm run check` 验证生成资产的哈希、模型完整性、嵌套路径解析与许可文件。它不代替浏览器视觉与交互验收；更新后仍须检查桌面/手机布局、场景切换、拆解、全屏、播放、观察视角和天空快照。

在仓库根目录进行浏览器验收：

```sh
npm ci
npx playwright install chromium
docker compose up -d jekyll-site
npm run test:space-explorer
```

测试会检查公开入口、科普卡片、两台望远镜拆解与深场图、太阳实拍视频、桌面与手机全屏，以及联网失败后的手工定位、天空快照和同步回退。测试不会向 IP 定位服务发送访问者位置查询。可用 `CHROME_PATH` 指定已有浏览器；`SITE_URL` 可指向待验收站点，`SMOKE=1` 只运行公网关键路径。截图保存在仓库忽略的 `tmp/space-explorer-qa/`。

## 三维画面

- 银河使用 [ESO / S. Brunier 全景图](https://www.eso.org/public/images/eso0932a/)（[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)，缩放、转码和调色）。星点和银河随镜头旋转，星芒、闪烁和行星光晕为教学效果。当地天空和真实影像保留各自的显示逻辑。
- 水星、金星云层、火星、土星、天王星和海王星底图来自 [Solar System Scope](https://www.solarsystemscope.com/textures/)（[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)，土星图已缩放，渲染时调整对比度与色彩）。木星沿用 [NASA / JPL / SSI 的卡西尼号拼图](https://science.nasa.gov/photojournal/cassinis-best-maps-of-jupiter-cylindrical-map/)，大红斑增色。天王星采用 [NASA 内环半径](https://nssdc.gsfc.nasa.gov/planetary/factsheet/uranringfact.html)，为方便辨认放宽了线条。
- 太阳表面、日冕和日珥由程序绘制，随模拟时间变化。光照和云影采用近似计算。轨道亮段表示运行方向，演示模式用光晕标出小天体。推进镜头可以用拖动或缩放中断，系统开启减少动态效果时直接到达目标。

## 首屏与按需加载

首屏只读取四张低分辨率地月预览图（合计约 70 KB）和银河背景。高清地球、月球表面与高程贴图在相关近景中升级；韦伯与哈勃模型仅在进入对应拆解场景时下载。预览请求最多等待 2.5 秒，连接卡住时先显示简化地球，图片到达后继续升级；迟到的预览不会覆盖已加载的高清地图。模型请求会复用，加载时可以继续切换场景；失败或超时后提供重试，拆解滑块的当前值会保留。观测图和行星卫星贴图也不占用首屏请求队列。打开行星近景时按需加载对应底图。行星、卫星系统与模拟观测共用纹理，图片到达前先显示程序纹理或带光照的基础色。

在 390 × 844 视口、100 ms 延迟、约 3 Mbps 下载限速、关闭缓存的本地浏览器对比中，首屏请求的媒体从约 10.16 MB 降到 0.30 MB，画布就绪从约 35 秒降到 8 秒。此为同机受控对比，不代表所有手机网络的实际耗时；本地服务器未压缩 JavaScript。

运行 `npm run test:space-explorer:loading`（仓库根目录）检查首屏下载边界、延迟请求期间切换、模型失败重试与高清地图按需加载。

## Cloudflare Pages 分发

除了 GitHub Pages，应用还发布到独立的 Cloudflare Pages 项目 `cosmicrealm-space-explorer`：

- 应用地址：<https://cosmicrealm-space-explorer.pages.dev/projects/space-explorer/>
- 原有地址：<https://cosmicrealm.github.io/projects/space-explorer/>
- 不使用 Pages Functions，不依赖有声书的 R2 bucket。资源总量约 18.5 MB，单文件均低于 Pages 的 25 MiB 限制。
- `prepare-cloudflare.mjs` 仅复制清单校验通过的公开应用文件及分享图到 `tmp/space-explorer-cloudflare/`，不会上传源码、密钥或其他项目。
- 带哈希的静态资产设置一年缓存；HTML 每次重新验证。保留 staging 中的旧哈希文件，避免缓存页面在更新期间找不到旧文件。不要把 staging 用来存放其他文件。
- 太阳视频在 Cloudflare 地址下重定向至原有 GitHub 资源：Pages 当前不支持视频 Range 请求，GitHub 实测返回 206，避免影响 iPhone/Safari 播放和拖动。
- Cloudflare 根路径跳转到应用；返回项目列表时跳转到原站。缺失资源返回 404，不用单页路由回退把模型请求变成 HTML。

在仓库根目录发布（Wrangler 4，需先完成 `wrangler login`）：

```sh
npm run build:space-explorer
npm --prefix scripts/space-explorer run check
node scripts/space-explorer/prepare-cloudflare.mjs
npx wrangler pages deploy tmp/space-explorer-cloudflare \
  --project-name cosmicrealm-space-explorer --branch main
```

两个托管地址需要同时更新：Cloudflare 上传验证通过后，再提交生成目录并推送 GitHub Pages。新环境可先 `wrangler pages project list` 确认当前登录账号已有该项目。回滚可在 Cloudflare Pages 的 Deployments 中恢复上一版，同时恢复 GitHub 发布提交。

官方说明：[Pages 限制](https://developers.cloudflare.com/pages/platform/limits/)、[Direct Upload](https://developers.cloudflare.com/pages/get-started/direct-upload/)、[缓存响应头](https://developers.cloudflare.com/pages/configuration/headers/)。

## 中英文天文术语

`src/astronomy-terms-data.js` 统一维护天体、任务、部件和天文学概念的英文名称及中文别名，并保留术语来源。`english-annotations.js` 在显示层添加英文：中文名称和内部路由保持不变；同一段落中的重复术语只加注一次；已有英文不再重复添加。画布标记用中英两行，中文和英文都可以搜索导航。

新增场景或专业名词时，先补充术语表。优先写完整名称，再加入实际使用的中文简称；不要把单字「日」「月」「星」作为通用匹配项。文字更新使用 `annotateText`，避免动画每一帧重复重建注释。浏览器验收命令为 `npm run test:space-explorer:english`，可通过 `SITE_URL` 指定预览地址。

## 天体对比和实验

- 总览和相关天体的科普卡下方有「天体对比」。直径使用场景的平均半径，圆面不含行星环。极小的圆面保留原比例，虚线圈只用于定位。
- 公转周期和光行时间只比较绕日天体。公转图的圆环记录第一圈，中心数字显示累计圈数。单程光行时间按轨道半长轴除以真空光速估算。两项都使用单独的演示时钟，支持播放、暂停和拖动，不改变主画布的模拟时刻或同步状态。
- 比较数据复用 `solar-system.js`、`solar-minor-bodies.js`、`dynamics.js` 和 `giant-moon-data.js`。可核对 JPL 的[行星参数](https://ssd.jpl.nasa.gov/planets/phys_par.html)、[轨道元素](https://ssd.jpl.nasa.gov/planets/approx_pos.html)、[卫星参数](https://ssd.jpl.nasa.gov/sats/phys_par/)和[天文常数](https://ssd.jpl.nasa.gov/astro_par.html)。
- 五类天文实验的「动手试试」复用场景的视角、回放和实验预设。新增演示时同步检查全屏面板、普通面板与主画布的状态。示意近景会暂时隐去无关天体，缩小视图后恢复。
- `marker-layout.js` 以实际文字边界排布双语或中文标签。渲染器可提供天体的投影半径 `radiusPx` 和观测窗矩形 `insetBounds` 来预留空间。
- 启动站点后在仓库根目录运行 `npm run test:space-explorer:learning`，检查比例和光行时间、独立计时、标注避让、全屏操作、实验预设与面板联动。可用 `SITE_URL` 指定预览站点。
