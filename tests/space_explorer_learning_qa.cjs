'use strict';
const assert = require('node:assert/strict');
const {chromium} = require('playwright');
const base = (process.env.SITE_URL || 'http://127.0.0.1:4000').replace(/\/$/, '');

(async () => {
  const browser = await chromium.launch({
    ...(process.env.CHROME_PATH ? {executablePath:process.env.CHROME_PATH} : {channel:'chromium'}),
    args:['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'],
  });
  try {
    const page = await browser.newPage({viewport:{width:1440, height:900}, reducedMotion:'reduce'});
    page.setDefaultTimeout(30000);
    const errors = [];
    page.on('pageerror', error => errors.push(error.message));
    const element = selector => page.locator(selector);
    const click = selector => element(selector).click();
    const value = selector => element(selector).inputValue();
    const settle = () => page.evaluate(() => new Promise(resolve =>
      requestAnimationFrame(() => requestAnimationFrame(() => requestAnimationFrame(resolve)))));
    const choose = async (group, id) => {
      await element(`select[data-nav-group="${group}"]`).selectOption(id);
      await page.waitForFunction(id => document.querySelector('#context-knowledge').dataset.object === id, id);
      await settle();
    };
    const metric = id => click(`button[data-metric="${id}"]`);
    const demo = async id => {
      await click(`button[data-demo="${id}"]`);
      await settle();
    };
    const checkLayout = async (context, minimum) => {
      await settle();
      const layout = await page.evaluate(() => {
        const stage = document.querySelector('.stage').getBoundingClientRect();
        const labels = [...document.querySelectorAll('.position-marker:not([hidden])')]
          .filter(el => el.getClientRects().length).map(el => ({box:el.getBoundingClientRect(), text:el.textContent}));
        const issues = [];
        for (const [i, {box:a, text}] of labels.entries()) {
          if (a.left < stage.left || a.top < stage.top || a.right > stage.right || a.bottom > stage.bottom) issues.push(text + ' outside');
          for (const {box:b, text:other} of labels.slice(i + 1)) {
            if (a.right > b.left && a.left < b.right && a.bottom > b.top && a.top < b.bottom) issues.push(text + ' overlaps ' + other);
          }
        }
        if (document.documentElement.scrollWidth > innerWidth) issues.push('page overflow');
        return {issues, count:labels.length};
      });
      assert.deepEqual(layout.issues, [], context + ' labels');
      assert(layout.count >= minimum, context + ' visible labels ' + layout.count);
    };

    await page.goto(base + '/projects/space-explorer/', {waitUntil:'domcontentloaded',timeout:120000});
    await page.waitForSelector('.stage[data-ready="true"]', {timeout:120000});
    console.log('Testing', await element('script[type=module]').getAttribute('src'));
    await checkLayout('desktop', 14);
    assert.equal(await element('#compare-a option').count(), 18);
    const ratio = await element('[data-disk]').evaluateAll(nodes => nodes[0].getBoundingClientRect().width / nodes[1].getBoundingClientRect().width);
    assert(Math.abs(ratio - 69911 / 6371.0088) < .04);
    assert.match(await element('#compare-result').innerText(), /10\.97/);
    const main = await value('#time');
    await metric('period');
    assert.equal(await element('#compare-a option').count(), 10);
    await element('#compare-progress').fill('10000');
    assert.equal(await element('.orbit-count').last().textContent(), '11.86 圈');
    await metric('light');
    assert.match(await element('#compare-chart').innerText(), /8 分 19 秒/);
    await element('#compare-progress').fill('3000');
    const progress = await element('.light-track i').evaluateAll(nodes => nodes.map(n => parseFloat(n.style.width)));
    assert(Math.abs(progress[0] - 30) < .01 && progress[1] === 100);
    await click('#compare-run');
    await page.waitForFunction(() => document.querySelector('#compare-progress').valueAsNumber > 3000);
    await click('#compare-run');
    assert.equal(await value('#time'), main, 'comparison clock must not move the main simulation');
    await metric('size');
    await element('#compare-a').selectOption('sun');
    await element('#compare-b').selectOption('moon');
    assert(await element('.compare-disk.tiny').isVisible());
    await metric('period');
    assert.notEqual(await value('#compare-a'), await value('#compare-b'));
    await metric('size');
    assert.equal(await value('#compare-a'), 'sun');
    assert.equal(await value('#compare-b'), 'moon');
    console.log('PASS disk ratio, orbital counts, one-way light travel, independent clock and meaningful choices');

    for (const width of [320,390,360]) {
      await page.setViewportSize({width,height:800});
      await checkLayout('overview ' + width, 14);
      assert(await page.evaluate(() => document.querySelector('#global-toolbar').getBoundingClientRect().bottom <=
        document.querySelector('.brand').getBoundingClientRect().top), 'toolbar clears branding');
      await click('#nav-more');
      assert(await element('.navigation-strip').evaluate(strip => strip.scrollLeft > 0));
      for (let i = 0; i < 10 && await element('#nav-more').getAttribute('data-end') !== 'true'; i++) {
        await click('#nav-more');
        await settle();
      }
      assert.equal(await element('#nav-more').getAttribute('data-end'), 'true');
      await click('#nav-more');
      assert.equal(await element('.navigation-strip').evaluate(strip => strip.scrollLeft), 0);
      await element('#markers').selectOption('zh');
      await checkLayout('compact ' + width, 14);
      assert.equal(await element('.marker-english:visible').count(), 0);
      await element('#markers').selectOption('off');
      await settle();
      assert.equal(await element('.position-marker:visible').count(), 0);
      await element('#markers').selectOption('bilingual');
      await click('[data-scale="real"]');
      await checkLayout('real ' + width, 8);
      await click('[data-scale="illustrated"]');
    }
    await element('#time').fill('200');
    await checkLayout('different epoch', 14);
    await click('#restart');
    await click('#fullscreen');
    await checkLayout('fullscreen', 14);
    await click('#fullscreen-controls');
    await metric('light');
    assert(await element('#fullscreen-panel #compare-chart').isVisible());
    await click('#close-fullscreen-panel');
    await click('#fullscreen');
    console.log('PASS bilingual, compact and hidden labels, both scales, scrubbing and fullscreen comparison');

    await choose('planets','body-jupiter');
    assert(await element('[data-solar-marker="overview-jovian"]').isVisible());
    assert(await element('[data-solar-marker="earth"]').isHidden());
    await choose('neighbors', 'nearby-alpha');
    await checkLayout('triple system', 5);
    await choose('experiments', 'eclipse-lab');
    await demo('solar-total');
    assert.match(await element('#eclipse-outcome').textContent(), /日全食/);
    await demo('solar-annular');
    assert.match(await element('#eclipse-outcome').textContent(), /日环食/);
    assert.equal(await value('#eclipse-node'), '0');
    await checkLayout('eclipse', 5);
    await choose('experiments','ecliptic');
    await demo('edge');
    assert.equal(await value('#ecliptic-camera'), 'edge');
    await choose('experiments','lagrange');
    await demo('l2');
    assert.equal(await value('#lagrange-point'), 'l2');
    await choose('experiments','solar-weather');
    await demo('flare');
    assert.equal(await value('#solar-event'), 'flare');
    await choose('experiments','escape-speed');
    await demo('escape');
    assert.equal(await element('[data-speed-preset="escape"]').getAttribute('aria-pressed'), 'true');
    await click('[data-object-view="solar-escape"]');
    await demo('lap');
    assert(Number(await value('#escape-progress')) > 0);
    assert.deepEqual(errors, []);
    console.log('PASS planet close-up, triple system, all five lab actions, synced controls and no runtime errors');
  } finally {
    await browser.close();
  }
})().catch(error => {console.error(error); process.exitCode = 1;});
