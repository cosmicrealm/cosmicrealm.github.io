'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');
const {chromium} = require('playwright');
const base = process.env.SITE_URL || 'http://127.0.0.1:4000';

async function verifyMapBootstrap() {
  // Run the real map module with controlled image transport and time. Keep real
  // Three.js Texture/Vector2 objects so image replacement and uniform references
  // are checked without exposing simulator internals to the browser test.
  const {transform} = require('../scripts/space-explorer/node_modules/esbuild');
  const three = await import('../scripts/space-explorer/node_modules/three/build/three.module.js');
  const source = await fs.readFile(path.join(__dirname, '../scripts/space-explorer/src/planet.js'), 'utf8');
  const {code} = await transform(source, {format:'cjs', platform:'node'});
  function harness() {
    const pending = new Map(), timers = new Map();
    const module = {exports:{}};
    const sources = {earthDay:'day', earthCloud:'cloud', earthNight:'night', moonSurface:'moon', mapPreviews:['day-preview','cloud-preview','night-preview','moon-preview']};
    const dependencies = {
      three:{...three, ImageLoader:class {loadAsync(url) {return new Promise(resolve => pending.set(url, resolve));}}},
      './textures.js':sources,
      './moon-relief.js':{moonElevation:'relief'},
    };
    const document = {createElement:() => ({getContext:() => ({fillRect(){}})})};
    new Function('require', 'module', 'exports', 'document', 'setTimeout', 'clearTimeout', code)(
      id => {assert(id in dependencies, `Unexpected import: ${id}`);return dependencies[id];},
      module, module.exports, document,
      (callback, delay) => {const token = {};timers.set(token, {callback, delay});return token;},
      token => timers.delete(token),
    );
    return {api:module.exports, pending, timers};
  }
  const flush = () => new Promise(resolve => setImmediate(resolve));
  const slow = harness();
  const loading = slow.api.loadMaps();
  const deadline = [...slow.timers.values()][0];
  assert.equal(deadline.delay, 2500);
  slow.pending.get('cloud-preview')({width:256, height:128});
  slow.pending.get('night-preview')({width:256, height:128});
  deadline.callback();
  const maps = await loading;
  assert.equal(slow.timers.size, 0);
  assert.equal(maps[0].image.width, 1, 'stalled previews must permit placeholder startup');
  const moonPreview = {width:256, height:128};
  const moonTexel = maps[3].userData.texelSize;
  slow.pending.get('moon-preview')(moonPreview);
  await flush();
  assert.equal(maps[3].image, moonPreview, 'preview must still arrive after startup');
  assert.equal(maps[3].userData.texelSize, moonTexel);
  assert.equal(moonTexel.x, 1 / 256);
  const detail = slow.api.ensureMapDetail(maps, 'earth');
  const highResolution = {width:4096, height:2048};
  for (const id of ['day','cloud','night']) slow.pending.get(id)(highResolution);
  await detail;
  slow.pending.get('day-preview')({width:256, height:128});
  await flush();
  assert.equal(maps[0].image, highResolution, 'a late preview must not replace detailed imagery');
  assert.equal(maps[0].userData.texelSize.x, 1 / 4096);
  const fast = harness();
  const normal = fast.api.loadMaps();
  for (const resolve of fast.pending.values()) resolve({width:256,height:128});
  await normal;
  assert.equal(fast.timers.size, 0, 'normal completion must clear its startup deadline');
  console.log('PASS bounded preview startup, background upgrade, high-resolution preservation and timer cleanup');
}

(async () => {
  await verifyMapBootstrap();
  const browser = await chromium.launch({
    ...(process.env.CHROME_PATH ? {executablePath:process.env.CHROME_PATH} : {channel:'chromium'}),
    args:['--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader'],
  });
  let release = () => {}, releasePreview = () => {};
  try {
    const previewPage = await browser.newPage({viewport:{width:390,height:844}});
    const previewErrors = [];
    previewPage.on('pageerror', error => previewErrors.push(error.message));
    const previewGate = new Promise(resolve => {releasePreview=resolve;});
    let previewHeld = false;
    await previewPage.route('**/textures-preview-01-*.jpg', async route => {previewHeld=true;await previewGate;await route.continue();});
    await previewPage.goto(base+'/projects/space-explorer/', {waitUntil:'domcontentloaded',timeout:120000});
    await previewPage.waitForSelector('.stage[data-ready="true"]', {timeout:30000});
    assert(previewHeld, 'the startup deadline must be exercised with a held preview request');
    await previewPage.locator('select[data-nav-group="spacecraft"]').selectOption('webb');
    await previewPage.locator('#explode').fill('45');
    assert.equal(await previewPage.locator('#explode').inputValue(), '45', 'controls must work while a preview is stalled');
    const previewResponse = previewPage.waitForResponse(response => /textures-preview-01-.*\.jpg$/.test(response.url()));
    releasePreview();
    await (await previewResponse).finished();
    assert.deepEqual(previewErrors, []);
    await previewPage.close();
    console.log('PASS stalled preview does not block mobile startup or scene controls');
    const page = await browser.newPage({viewport:{width:1440,height:1000}});
    page.setDefaultTimeout(30000);
    const errors=[], requests=[];
    page.on('pageerror', e => errors.push(e.message));
    page.on('request', r => requests.push(r.url()));
    let webbRequests=0, hubbleRequests=0;
    const gate = new Promise(resolve => {release=resolve;});
    await page.route('**/webb-mesh-*.bin', async route => {webbRequests++;await gate;await route.continue();});
    await page.route('**/hubble-*.glb', async route => {
      hubbleRequests++;
      if(hubbleRequests===1) await route.abort('failed');
      else await route.continue();
    });
    await page.goto(base+'/projects/space-explorer/', {waitUntil:'domcontentloaded',timeout:120000});
    await page.waitForSelector('.stage[data-ready="true"]');
    assert.equal(webbRequests,0);assert.equal(hubbleRequests,0);
    assert.equal(requests.some(u=>/\/(?:textures-0[1-4]|moon-relief|giant-moon-maps|planet|observation-images)-/.test(u)),false,'only preview maps at startup');
    console.log('PASS overview opens without telescope models, detailed maps or observation textures');
    const planets = page.locator('select[data-nav-group="planets"]');
    const mars = page.waitForResponse(r => /\/planet-mars-.*\.jpg$/.test(r.url()));
    await planets.selectOption('body-mars');
    assert((await mars).ok());
    await page.waitForSelector('[data-solar-marker="mars"][data-resolved]:visible');
    assert.equal(requests.filter(u => /\/(planet|giant-moon-maps)-/.test(u)).length, 1,
      'visiting Mars should only load its own texture');
    const jupiter = page.waitForResponse(r => /giant-moon-maps-01-.*\.webp$/.test(r.url()));
    await planets.selectOption('body-jupiter');
    assert((await jupiter).ok());
    await page.locator('select[data-nav-group="moons"]').selectOption('moons-jupiter');
    await page.waitForSelector('[data-giant-marker="jupiter"]:visible');
    assert.equal(requests.filter(u => /giant-moon-maps-01-/.test(u)).length, 1,
      'Jupiter and its moon system must share the Cassini map');
    assert(!requests.some(u => /giant-moon-maps-0[278]-/.test(u)), 'Jupiter must not preload the Saturn family');
    console.log('PASS selective planet detail and shared maps across scenes');
    await page.locator('select[data-nav-group="spacecraft"]').selectOption('webb');
    await page.waitForSelector('.stage[data-model-id="webb"][data-model-state="loading"]');
    await page.locator('#explode').fill('70');
    await page.locator('[data-object-view="webb-deep-space"]').click();
    assert.equal(await page.locator('#model-loading').isVisible(),false);
    const complete=page.waitForResponse(r=>/webb-mesh-.*\.bin$/.test(r.url()));
    release();await (await complete).finished();
    assert.equal(await page.locator('.stage').getAttribute('data-focus'),'webb-deep-space');
    assert.equal(await page.locator('#model-loading').isVisible(),false);
    await page.locator('[data-object-view="webb"]').click();
    await page.waitForSelector('.stage[data-model-id="webb"][data-model-state="ready"]');
    assert.equal(await page.locator('#explode').inputValue(),'70');
    assert.equal(webbRequests,1);
    console.log('PASS delayed model preserves controls, stays hidden after leaving, and reuses its download');
    await page.locator('select[data-nav-group="spacecraft"]').selectOption('hubble');
    await page.waitForSelector('.stage[data-model-id="hubble"][data-model-state="error"]');
    assert(await page.locator('#model-retry').isVisible());
    await page.locator('#hubble-explode').fill('60');
    await page.locator('#model-retry').click();
    await page.waitForSelector('.stage[data-model-id="hubble"][data-model-state="ready"]');
    assert.equal(hubbleRequests,2);
    assert.equal(await page.locator('#hubble-explode').inputValue(),'60');
    assert.equal(await page.locator('#model-loading').isVisible(),false);
    await page.locator('select[data-nav-group="earth"]').selectOption('moon');
    await page.waitForResponse(r=>/moon-relief-.*\.webp$/.test(r.url()));
    assert(requests.some(u=>/\/textures-04-/.test(u)));
    assert.deepEqual(errors,[]);
    console.log('PASS failed model retry, late lunar detail loading and no runtime errors');
  } finally {releasePreview();release();await browser.close();}
})().catch(error=>{console.error(error);process.exitCode=1;});
