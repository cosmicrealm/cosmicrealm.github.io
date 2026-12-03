import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {createHash} from 'node:crypto';
import {gunzipSync} from 'node:zlib';

const root = path.dirname(fileURLToPath(import.meta.url));
const output = path.resolve(root, '../../projects/space-explorer');
const manifest = JSON.parse(await fs.readFile(path.join(output, 'build-manifest.json'), 'utf8'));
const assetPaths = new Set(manifest.files.map(file => file.path));
const origin = new URL('https://example.test/nested/projects/space-explorer/');
for (const file of manifest.files) {
  const bytes = await fs.readFile(path.join(output, file.path));
  assert.equal(bytes.length, file.bytes, `${file.path}: size mismatch`);
  assert.equal(createHash('sha256').update(bytes).digest('hex'), file.sha256, `${file.path}: hash mismatch`);
}
const html = await fs.readFile(path.join(output, 'index.html'), 'utf8');
assert.match(html, /<html lang="zh-CN">/);
assert.match(html, /<title>太空探索<\/title>/);
assert.match(html, /https:\/\/cosmicrealm\.github\.io\/projects\/space-explorer\//);
assert.ok(html.length < 8000, 'HTML should remain a small loading shell');
const js = await fs.readFile(path.join(output, manifest.entry), 'utf8');
assert.doesNotMatch(js, /data:(?:image|video)\/[^;]+;base64,/);
assert.doesNotMatch(js, /\/Users\/|localhost|teardown-kit\//);
const jsURL = new URL(manifest.entry, origin);
for (const match of js.matchAll(/new URL\("(\.\/media\/[^\"]+)",import\.meta\.url\)/g)) {
  const url = new URL(match[1], jsURL);
  const relative = url.pathname.slice(origin.pathname.length);
  assert.ok(assetPaths.has(relative), `Missing media asset: ${relative}`);
}
const mediaReferences = [...js.matchAll(/\.\/media\/[^\"]+/g)];
assert.ok(mediaReferences.length >= 30, 'Expected separately loaded images, video and model assets');
const css = await fs.readFile(path.join(output, manifest.stylesheet), 'utf8');
for (const match of css.matchAll(/url\(["']?(\.\/fonts\/[^)"']+)["']?\)/g)) {
  const relative = new URL(match[1], new URL(manifest.stylesheet, origin)).pathname.slice(origin.pathname.length);
  assert.ok(assetPaths.has(relative), `Missing font: ${relative}`);
}
const webbPath = [...assetPaths].find(file => /webb-mesh-.*\.bin$/.test(file));
assert.ok(webbPath, 'Missing Webb binary');
const meshBytes = gunzipSync(await fs.readFile(path.join(output, webbPath)));
assert.equal(meshBytes.byteLength, 10497964, 'Unexpected Webb geometry payload');
const hubblePath = [...assetPaths].find(file => /hubble-.*\.glb$/.test(file));
const hubble = await fs.readFile(path.join(output, hubblePath));
assert.equal(hubble.subarray(0, 4).toString(), 'glTF');
assert.equal(hubble.readUInt32LE(8), hubble.byteLength);
const notices = await fs.readFile(path.join(output, 'THIRD_PARTY_NOTICES.txt'), 'utf8');
for (const text of ['elvarofficial', 'Three.js', 'Shashwat Kandadai', 'SIL OPEN FONT LICENSE', 'Olaf Frohn']) assert.ok(notices.includes(text), `Missing notice: ${text}`);
assert.ok(manifest.files.some(file => file.path.endsWith('.LEGAL.txt')), 'Missing linked JavaScript licenses');
console.log(`Verified ${manifest.files.length} generated files, nested-path asset URLs, model payloads and third-party notices.`);
