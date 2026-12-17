'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {chromium} = require('playwright');
const base = (process.env.SITE_URL || 'http://127.0.0.1:4000').replace(/\/$/, '');
const appUrl = base + '/projects/space-explorer/';
const artifacts = process.env.QA_ARTIFACT_DIR || path.join(process.cwd(), 'tmp/space-explorer-qa');
const smoke = process.env.SMOKE === '1';

(async () => {
  fs.mkdirSync(artifacts, {recursive: true});
  const browser = await chromium.launch({
    ...(process.env.CHROME_PATH ? {executablePath: process.env.CHROME_PATH} : {channel: 'chromium'}),
    args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'],
  });
  try {
    const page = await browser.newPage({viewport: {width: 1440, height: 1000}, reducedMotion: 'reduce'});
    page.setDefaultTimeout(20000);
    const runtimeErrors = [], badAssets = [], requested = new Set();
    page.on('pageerror', e => runtimeErrors.push(e.message));
    page.on('console', m => { if (m.type() === 'error' && /shader|WebGL/i.test(m.text())) runtimeErrors.push(m.text()); });
    page.on('request', req => requested.add(req.url()));
    page.on('response', res => { if (res.url().startsWith(appUrl) && res.status() >= 400) badAssets.push(`${res.status()} ${res.url()}`); });
    const response = await page.goto(appUrl, {waitUntil:'domcontentloaded', timeout:120000});
    assert.equal(response.status(), 200);
    await page.waitForSelector('.stage[data-ready="true"]', {timeout: 120000});
    assert.equal(await page.locator('html').getAttribute('lang'), 'zh-CN');
    assert.match(await page.title(), /太空探索/);
    assert.equal(await page.locator('link[rel="canonical"]').getAttribute('href'), 'https://cosmicrealm.github.io/projects/space-explorer/');
    assert.equal(await page.locator('.site-return').getAttribute('href'), '/projects/');
    assert.equal([...requested].some(url => /^https?:/.test(url) && new URL(url).origin !== new URL(base).origin), false, 'initial load must not need external services');
    assert.equal([...requested].some(url => /\/(webb-mesh-.*\.bin|hubble-.*\.glb)$/.test(url)), false, 'overview must not download detailed telescope models');
    const immersive = page.locator('#immersive');
    assert(await immersive.isHidden(), 'immersion is only available in fullscreen');
    const enterImmersion = async () => {
      await immersive.click();
      await page.waitForSelector('.stage.is-immersive');
      for (const selector of ['#global-toolbar', '.stage-top', '.stage-bottom', '#fullscreen-panel',
        '.canvas-fact', '.escape-transport', '.position-marker', '.deep-space-switcher', '.deep-space-caption']) {
        assert.equal(await page.locator(selector + ':visible').count(), 0, selector + ' should be hidden');
      }
      assert(await page.locator('#fullscreen').getAttribute('aria-pressed') === 'true');
    };
    console.log('PASS public-path startup, metadata, assets and no mandatory external calls');

    const card = page.locator('#context-knowledge');
    const select = async (group, id) => {
      await page.locator(`select[data-nav-group="${group}"]`).selectOption(id);
      await page.waitForFunction(id => document.querySelector('#context-knowledge').dataset.object === id, id);
    };
    const choices = await page.locator('select[data-nav-group] option[value]:not([value=""])').evaluateAll(nodes => nodes.map(n => ({group:n.closest('select').dataset.navGroup, id:n.value})));
    assert.equal(choices.length, 45);
    const sample = new Set(['body-sun', 'body-mars', 'body-jupiter', 'body-saturn', 'body-uranus', 'moons-europa', 'earth-globe', 'kuiper-all', 'lagrange', 'hubble', 'webb', 'nearby-alpha']);
    for (const {group, id} of choices.filter(item => !smoke || sample.has(item.id))) {
      await select(group, id);
      assert(await card.isVisible(), id);
      assert((await card.locator('[data-context-intro]').textContent()).length > 30, id);
      assert.match(await card.locator('[data-context-source]').getAttribute('href'), /^https:\/\//);
    }
    console.log('PASS category navigation and matching astronomy introductions');

    for (const owner of ['hubble', 'webb']) {
      await select('spacecraft', owner);
      await page.waitForSelector(`.stage[data-model-id="${owner}"][data-model-state="ready"]`, {timeout:120000});
      const slider = page.locator(owner === 'hubble' ? '#hubble-explode' : '#explode');
      await slider.fill('65');
      assert.equal(await slider.inputValue(), '65');
      await slider.fill('0');
      await page.locator(`[data-object-view="${owner}-deep-space"]`).click();
      assert.match(await card.locator('[data-context-look]').textContent(), /历史影像/);
      await page.waitForFunction(() => {
        const n = document.querySelector('#deep-space-image');
        return n.getBoundingClientRect().width > 100 && n.complete && n.naturalWidth > 100;
      });
    }
    console.log('PASS Hubble/Webb model controls and same-origin deep-field photographs');
    await page.locator('#fullscreen').click();
    await enterImmersion();
    assert(await page.locator('#deep-space-image').isVisible());
    await page.keyboard.press('Space');
    assert(await page.locator('.deep-space-switcher').isVisible());
    await page.locator('#fullscreen').click();

    if (!smoke) {
      await select('experiments', 'solar-weather');
      await page.locator('[data-solar-mode="observation"]').click();
      const records = await page.locator('#solar-record option').evaluateAll(nodes => nodes.map(n => n.value));
      for (const id of records) {
        await page.locator('#solar-record').selectOption(id);
        await page.waitForFunction(() => {
          const video = document.querySelector('#solar-video');
          return video.readyState >= 2 && video.videoWidth > 0 && video.currentSrc === video.src;
        });
      }
      console.log('PASS all separately hosted NASA solar videos decode');
    }

    await select('neighbors', 'nearby-alpha');
    await page.locator('[data-object-view="nearby-proxima-b"]').click();
    assert.equal(await card.getAttribute('data-knowledge'), 'nearby-proxima-b');
    await select('experiments', 'escape-speed');
    await page.locator('[data-object-view="solar-escape"]').click();
    assert.equal(await card.getAttribute('data-knowledge'), 'solar-escape');
    await select('experiments', 'lagrange');
    await card.scrollIntoViewIfNeeded();
    await page.screenshot({path:path.join(artifacts, 'desktop-lagrange.png')});

    await select('spacecraft', 'webb');
    await page.waitForSelector('.stage[data-model-id="webb"][data-model-state="ready"]', {timeout:120000});
    await page.locator('#fullscreen').click();
    await page.locator('#fullscreen-controls').click();
    assert(await card.isVisible());
    assert(await card.evaluate(n => !!n.closest('#fullscreen-panel')));
    await page.locator('#explode').fill('50');
    await card.scrollIntoViewIfNeeded();
    await page.screenshot({path:path.join(artifacts, 'fullscreen-webb.png')});
    await enterImmersion();
    await page.mouse.click(720, 500);
    assert(await card.isVisible(), 'one click should restore the previously open drawer');
    assert.equal(await page.locator('#explode').inputValue(), '50');
    await page.locator('#close-fullscreen-panel').click();
    await select('planets', 'body-mars');
    const marker = page.locator('[data-solar-marker="mars"][data-resolved]');
    await marker.waitFor({state:'visible'});
    assert(await marker.evaluate(el => {
      const stage = el.closest('.stage').getBoundingClientRect();
      const y = parseFloat(el.style.getPropertyValue('--marker-y'));
      const radius = parseFloat(el.style.getPropertyValue('--leader-inset'));
      return radius > 100 && stage.top + y - radius > document.querySelector('#global-toolbar').getBoundingClientRect().bottom
        && y + radius < stage.height - 60 && getComputedStyle(el, '::before').display === 'none';
    }), 'the planet should clear fullscreen controls and have no marker at its center');
    await page.locator('#markers').selectOption('zh');
    const pausedTime = await page.locator('#time').inputValue();
    await enterImmersion();
    // Sample the planet itself, away from any twinkling background stars.
    const sampleSurface = () => page.screenshot({clip:{x:660, y:440, width:120, height:120}});
    const first = await sampleSurface();
    await page.waitForTimeout(1200);
    assert(!(await sampleSurface()).equals(first), 'the camera must orbit while the simulation is paused');
    assert.equal(await page.locator('#time').inputValue(), pausedTime);
    await page.screenshot({path:path.join(artifacts, 'immersive-mars.png')});
    await page.mouse.move(720, 500);
    await page.mouse.down();
    await page.mouse.move(822, 525, {steps:6});
    await page.mouse.up();
    assert(await immersive.isHidden(), 'dragging must not end immersion');
    await page.mouse.click(720, 500);
    assert(await marker.isVisible());
    assert.equal(await page.locator('#markers').inputValue(), 'zh');
    assert.equal(await card.getAttribute('data-object'), 'body-mars');
    await page.locator('#markers').selectOption('bilingual');
    await enterImmersion();
    await page.evaluate(() => document.exitFullscreen());
    await page.waitForSelector('.stage:not(.is-immersive) .stage-top');
    assert(await immersive.isHidden());
    console.log('PASS fullscreen immersion, paused orbit, drag/tap, deep fields and native exit cleanup');

    await page.setViewportSize({width:360, height:844});
    await select('moons', 'moons-europa');
    await card.scrollIntoViewIfNeeded();
    assert(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth));
    await page.screenshot({path:path.join(artifacts, 'mobile-europa.png')});
    await page.evaluate(() => document.querySelector('.stage').requestFullscreen = undefined);
    await page.locator('#fullscreen').click();
    await page.locator('#fullscreen-controls').click();
    assert(await card.isVisible());
    await page.locator('#close-fullscreen-panel').click();
    const credit = page.locator('.backdrop-credit');
    assert(await credit.evaluate(n => n.scrollWidth <= n.clientWidth + 1), 'full mobile image attribution is readable');
    await page.screenshot({path:path.join(artifacts, 'mobile-fullscreen.png')});
    await enterImmersion();
    await page.mouse.click(180, 422);
    assert(await immersive.isVisible(), 'tap restores the mobile toolbar without leaving fullscreen');
    assert.equal(await card.getAttribute('data-object'), 'moons-europa');
    await enterImmersion();
    await page.keyboard.press('Escape');
    assert(await immersive.isVisible(), 'Escape should leave immersion first in fallback fullscreen');
    await page.locator('#fullscreen').click();
    console.log('PASS mobile layout, fallback fullscreen and image attribution');

    // Exercise optional network failure without sending the visitor IP to a third party.
    if (!smoke) {
      await page.route('https://api.ip.sb/geoip', route => route.abort('failed'));
      await page.locator('[data-nav-direct="local-sky"]').click();
      assert.equal(await card.isVisible(), false);
      await page.locator('#sky-locate').click();
      await page.waitForFunction(() => /手动|未能|不可用/.test(document.querySelector('#sky-location-status').textContent));
      await page.locator('#sky-latitude').fill('31.2');
      await page.locator('#sky-longitude').fill('121.5');
      await page.locator('#sky-coordinates button[type="submit"]').click();
      await page.locator('#sky-photo').click();
      await page.waitForFunction(() => document.querySelector('#sky-image').naturalWidth > 0);
      await page.locator('#sky-photo-close').click();
      await page.route('https://celestrak.org/**', route => route.abort('failed'));
      await page.route('https://ssp.imcce.fr/**', route => route.abort('failed'));
      await page.locator('[data-nav-direct="system"]').click();
      await page.locator('#sync-now').click();
      await page.waitForFunction(() => !document.querySelector('#sync-now').disabled, null, {timeout:20000});
      assert(await page.locator('#sync-info').isVisible());
      await page.locator('#sync-revert').click();
      console.log('PASS optional API failure, manual sky coordinates, photo and synchronization fallback');
    }

    await page.setViewportSize({width:1440, height:1000});
    await page.locator('[data-nav-direct="system"]').click();
    await page.locator('#focus-scale [data-scale="real"]').click();
    await page.locator('#focus-scale [data-scale="illustrated"]').click();
    await page.locator('#speed').selectOption('86400');
    await page.locator('#nav-search-toggle').click();
    await page.locator('#control-scene-search').fill('哈勃');
    await page.locator('[data-nav-object="hubble"]').click();
    assert.equal(await card.getAttribute('data-object'), 'hubble');
    assert.deepEqual(badAssets, []);
    assert.deepEqual(runtimeErrors, []);

    const index = await page.request.get(base + '/projects/');
    assert.equal(index.status(), 200);
    assert.match(await index.text(), /\/projects\/space-explorer\//);
    const preview = await page.request.get(appUrl + 'assets/share.jpg');
    assert.equal(preview.status(), 200);
    console.log('PASS scale/time/search controls, project listing, share image, no asset/runtime errors');
  } finally {
    await browser.close();
  }
})().catch(error => {console.error(error); process.exitCode = 1;});
