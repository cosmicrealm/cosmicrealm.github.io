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
