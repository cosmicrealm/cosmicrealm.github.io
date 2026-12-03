import fs from 'node:fs/promises';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {createHash} from 'node:crypto';
import {build, transform} from 'esbuild';

const root = path.dirname(fileURLToPath(import.meta.url));
const source = path.join(root, 'src');
const output = path.resolve(root, '../../projects/space-explorer');
const dependencies = path.join(root, 'node_modules');
const canonical = 'https://cosmicrealm.github.io/projects/space-explorer/';
const description = '在同一个三维画布中探索太阳系、行星与卫星、航天器和邻近恒星，切换真实与演示比例，动手理解轨道、日月食与宇宙速度。';
const hash = bytes => createHash('sha256').update(bytes).digest('hex').slice(0, 12);
const generated = new Map();
const emittedMedia = new Map();

// Build into memory first. A failed build leaves the previous published page intact.
function emit(relative, bytes) {
  const data = typeof bytes === 'string' ? Buffer.from(bytes) : Buffer.from(bytes);
  const existing = generated.get(relative);
  if (existing && !existing.equals(data)) throw new Error(`Conflicting asset: ${relative}`);
  generated.set(relative, data);
  return relative;
}

function mediaPath(file, bytes) {
  const parsed = path.parse(file);
  return `media/${parsed.name}-${hash(bytes)}${parsed.ext}`;
}

const mediaPlugin = {
  name: 'same-origin-media',
  setup(builder) {
    builder.onLoad({filter: /\.(?:webp|jpe?g|png|mp4|glb|bin)$/}, async args => {
      const bytes = await fs.readFile(args.path);
      const relative = mediaPath(args.path, bytes);
      emit(`assets/${relative}`, bytes);
      emittedMedia.set(path.relative(root, args.path), relative);
      // The module lives in assets/. Resolving from it also works under nested site paths.
      return {contents: `export default new URL(${JSON.stringify('./' + relative)}, import.meta.url).href;`, loader: 'js'};
    });
  },
};

const result = await build({
  absWorkingDir: root,
  entryPoints: {app: path.join(source, 'main.js')},
  outdir: path.join(output, 'assets'),
  entryNames: '[name]-[hash]',
  bundle: true,
  format: 'esm',
  target: 'es2022',
  minify: true,
  write: false,
  metafile: true,
  legalComments: 'linked',
  plugins: [mediaPlugin],
  logLevel: 'warning',
});

let scriptPath;
for (const file of result.outputFiles) {
  const relative = path.relative(output, file.path).split(path.sep).join('/');
  emit(relative, file.contents);
  if (relative.endsWith('.js')) scriptPath = relative;
}
if (!scriptPath) throw new Error('JavaScript bundle was not emitted.');

const fonts = [];
for (const weight of [400, 600, 700]) {
  const name = `jetbrains-mono-latin-${weight}-normal.woff2`;
  const bytes = await fs.readFile(path.join(dependencies, '@fontsource/jetbrains-mono/files', name));
  const relative = `fonts/${name.replace('.woff2', '')}-${hash(bytes)}.woff2`;
  emit(`assets/${relative}`, bytes);
  fonts.push(`@font-face{font-family:'JetBrains Mono';font-weight:${weight};font-style:normal;font-display:swap;src:url('./${relative}') format('woff2')}`);
}
const inter = await fs.readFile(path.join(dependencies, '@fontsource-variable/inter/files/inter-latin-wght-normal.woff2'));
const interPath = `fonts/inter-latin-wght-normal-${hash(inter)}.woff2`;
emit(`assets/${interPath}`, inter);
fonts.push(`@font-face{font-family:'Inter';font-weight:100 900;font-style:normal;font-display:swap;src:url('./${interPath}') format('woff2')}`);
const styles = await Promise.all([
  fs.readFile(path.join(root, 'vendor/teardown/style.css'), 'utf8'),
  fs.readFile(path.join(source, 'style.css'), 'utf8'),
]);
const css = (await transform([...fonts, ...styles].join('\n'), {loader: 'css', minify: true, target: 'es2022', legalComments: 'none'})).code;
const stylePath = emit(`assets/app-${hash(css)}.css`, css);

const hubbleSource = await fs.readFile(path.join(source, 'live-hubble-sgp4.js'), 'utf8');
const satelliteLicense = hubbleSource.match(/^\/\*!([\s\S]*?)\*\//)?.[1]?.trim();
if (!satelliteLicense) throw new Error('The satellite.js license header is missing.');
const {STAR_CATALOG_LICENSE} = await import('./src/local-sky-stars.js');
const notices = [
  '太空探索 · Third-party notices\n\nModels, maps, photographs and observation media retain the source and attribution links shown in the application. NASA/ESA/ESO imagery does not imply endorsement. Adaptations and scale simplifications are described beside the relevant scenes.',
  'Teardown helper and base styles\nhttps://github.com/elvarofficial/teardown\n\n' + await fs.readFile(path.join(root, 'vendor/teardown/LICENSE'), 'utf8'),
  'Three.js\nhttps://github.com/mrdoob/three.js\n\n' + await fs.readFile(path.join(dependencies, 'three/LICENSE'), 'utf8'),
  satelliteLicense,
  'Inter font\n\n' + await fs.readFile(path.join(dependencies, '@fontsource-variable/inter/LICENSE'), 'utf8'),
  'JetBrains Mono font\n\n' + await fs.readFile(path.join(dependencies, '@fontsource/jetbrains-mono/LICENSE'), 'utf8'),
  'D3-Celestial star catalog extract\nhttps://github.com/ofrohn/d3-celestial\n\n' + STAR_CATALOG_LICENSE,
  'ESO Milky Way background (resized)\nhttps://www.eso.org/public/images/eso0932a/\nCredit: ESO/S. Brunier\nCC BY 4.0: https://creativecommons.org/licenses/by/4.0/',
  'ESA/Webb and ESA/Hubble deep-field previews (resized and compressed)\nImage-specific NASA/ESA/CSA/STScI credits are provided in the observation gallery.\nhttps://esawebb.org/copyright/\nhttps://esahubble.org/copyright/\nCC BY 4.0: https://creativecommons.org/licenses/by/4.0/',
  'Solar System Scope Saturn texture (resized)\nhttps://www.solarsystemscope.com/textures/\nCC BY 4.0: https://creativecommons.org/licenses/by/4.0/',
].join('\n\n' + '='.repeat(72) + '\n\n') + '\n';
emit('THIRD_PARTY_NOTICES.txt', notices);

emit('index.html', `<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
  <meta name="theme-color" content="#07101b">
  <title>太空探索</title>
  <meta name="description" content="${description}">
  <link rel="canonical" href="${canonical}">
  <meta property="og:type" content="website">
  <meta property="og:locale" content="zh_CN">
  <meta property="og:title" content="太空探索">
  <meta property="og:description" content="${description}">
  <meta property="og:url" content="${canonical}">
  <meta property="og:image" content="${canonical}assets/share.jpg">
  <meta property="og:image:alt" content="太空探索：太阳系与轨道的交互式三维模拟">
  <meta name="twitter:card" content="summary_large_image">
  <link rel="license" href="./THIRD_PARTY_NOTICES.txt">
  <link rel="stylesheet" href="./${stylePath}">
</head>
<body>
  <div id="app"><p style="padding:2rem;color:#d9e9f5">正在载入太空探索……</p></div>
  <noscript><p>太空探索需要启用 JavaScript，才能显示交互式三维场景。</p></noscript>
  <script type="module" src="./${scriptPath}"></script>
</body>
</html>
`);

// Preserve hand-authored assets such as share.jpg; only remove files from our own prior manifest.
const manifestPath = path.join(output, 'build-manifest.json');
let previous = [];
try {
  previous = JSON.parse(await fs.readFile(manifestPath, 'utf8')).files.map(file => file.path);
} catch (error) {
  if (error.code !== 'ENOENT') throw error;
}
await fs.mkdir(output, {recursive: true});
for (const [relative, bytes] of generated) {
  const destination = path.join(output, relative);
  await fs.mkdir(path.dirname(destination), {recursive: true});
  await fs.writeFile(destination, bytes);
}
for (const relative of previous) {
  if (generated.has(relative)) continue;
  if (relative.startsWith('assets/') && !relative.includes('..') && relative !== 'assets/share.jpg') {
    await fs.rm(path.join(output, relative), {force: true});
  }
}
const files = [...generated].map(([relative, bytes]) => ({path: relative, bytes: bytes.length, sha256: createHash('sha256').update(bytes).digest('hex')})).sort((a, b) => a.path.localeCompare(b.path));
const manifest = {version: 1, entry: scriptPath, stylesheet: stylePath, files};
await fs.writeFile(manifestPath, JSON.stringify(manifest, null, 2) + '\n');
const total = files.reduce((sum, file) => sum + file.bytes, 0);
console.log(`Built ${path.relative(root, output)}/index.html`);
console.log(`${files.length} generated files; ${(total / 1e6).toFixed(2)} MB total; JS ${(generated.get(scriptPath).length / 1e6).toFixed(2)} MB; ${emittedMedia.size} external media assets.`);
