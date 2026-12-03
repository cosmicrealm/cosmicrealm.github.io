import fs from 'node:fs/promises';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {createHash} from 'node:crypto';

const root = path.dirname(fileURLToPath(import.meta.url));
const repo = path.resolve(root, '../..');
const source = path.join(repo, 'projects/space-explorer');
const output = path.join(repo, 'tmp/space-explorer-cloudflare');
const target = path.join(output, 'projects/space-explorer');
const manifest = JSON.parse(await fs.readFile(path.join(source, 'build-manifest.json'), 'utf8'));
// Only publish verified app files, never the surrounding checkout or personal files.
for (const file of manifest.files) {
  if (file.path.includes('..') || path.isAbsolute(file.path)) throw new Error('Invalid manifest path');
  const bytes = await fs.readFile(path.join(source, file.path));
  if (bytes.length !== file.bytes || createHash('sha256').update(bytes).digest('hex') !== file.sha256) {
    throw new Error(`Rebuild before publishing: ${file.path}`);
  }
  if (bytes.length > 25 * 1024 * 1024) throw new Error(`Pages asset exceeds 25 MiB: ${file.path}`);
}
// Retain prior hashed assets in this staging directory for visitors with cached HTML.
// Pages deployment snapshots also retain their own immutable copies.
await fs.mkdir(target, {recursive: true});
for (const relative of [...manifest.files.map(file => file.path), 'build-manifest.json', 'assets/share.jpg']) {
  const destination = path.join(target, relative);
  await fs.mkdir(path.dirname(destination), {recursive: true});
  await fs.copyFile(path.join(source, relative), destination);
}
await fs.writeFile(path.join(output, '_headers'), `/projects/space-explorer/assets/app-*
  Cache-Control: public, max-age=31536000, immutable

/projects/space-explorer/assets/fonts/*
  Cache-Control: public, max-age=31536000, immutable

/projects/space-explorer/assets/media/*
  Cache-Control: public, max-age=31536000, immutable

/projects/space-explorer/assets/*
  Access-Control-Allow-Origin: *
  Timing-Allow-Origin: *
  X-Content-Type-Options: nosniff

/projects/space-explorer/assets/share.jpg
  Cache-Control: public, max-age=3600

/projects/space-explorer/
  Cache-Control: public, max-age=0, must-revalidate
`);
// Pages does not support byte ranges. Keep solar videos on the existing GitHub
// host, which returns 206, so iPhone/Safari playback and seeking remain usable.
const videoRedirects = manifest.files.filter(file => file.path.endsWith('.mp4')).map(file =>
  `/projects/space-explorer/${file.path} https://cosmicrealm.github.io/projects/space-explorer/${file.path} 302`
).join('\n');
await fs.writeFile(path.join(output, '_redirects'), `${videoRedirects}\n/ /projects/space-explorer/ 302
/projects https://cosmicrealm.github.io/projects/ 302
/projects/ https://cosmicrealm.github.io/projects/ 302
`);
// A real 404 disables the Pages SPA fallback, so missing models never return HTML.
await fs.writeFile(path.join(output, '404.html'), '<!doctype html><html lang="en"><meta charset="utf-8"><title>Not found</title><p>Not found. <a href="/projects/space-explorer/">Open Space Explorer</a></p></html>');
console.log(`Prepared ${output}`);
