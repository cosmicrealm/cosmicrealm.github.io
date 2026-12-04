'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {pathToFileURL} = require('node:url');
const {chromium} = require('playwright');
const base = (process.env.SITE_URL || 'http://127.0.0.1:4000').replace(/\/$/, '');
const artifacts = process.env.QA_ARTIFACT_DIR || path.join(process.cwd(), 'tmp/space-explorer-english-qa');

(async () => {
  const {bilingualLabel, englishNames} = await import(pathToFileURL(path.join(__dirname, '../scripts/space-explorer/src/english-annotations.js')));
  assert.equal(bilingualLabel('太阳系'), '太阳系 (Solar System)', 'longer terms must take precedence over their components');
  assert.equal(englishNames('木卫二 · 欧罗巴'), 'Europa', 'aliases must produce a single English name');
  assert.equal((bilingualLabel('地球与地球').match(/Earth/g) || []).length, 1);
  assert.equal(bilingualLabel('勇气号 Spirit'), '勇气号 Spirit');
  assert.equal(bilingualLabel('哈勃太空望远镜 (Hubble Space Telescope (HST))'), '哈勃太空望远镜 (Hubble Space Telescope (HST))');
  assert.equal(bilingualLabel(bilingualLabel('拉格朗日点与地球')), bilingualLabel('拉格朗日点与地球'), 'formatting must be idempotent');
  console.log('PASS longest terms, aliases, existing English and nonduplicating annotation');
  fs.mkdirSync(artifacts, {recursive:true});
  const browser = await chromium.launch({
    ...(process.env.CHROME_PATH ? {executablePath:process.env.CHROME_PATH} : {channel:'chromium'}),
    args:['--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader'],
  });
  try {
    const page = await browser.newPage({viewport:{width:1440,height:1000},reducedMotion:'reduce'});
    page.setDefaultTimeout(30000);
    const errors = [], assets = [];
    page.on('pageerror', e => errors.push(e.message));
    page.on('console', m => {if(m.type()==='error' && /shader|WebGL/i.test(m.text())) errors.push(m.text());});
    page.on('response', r => {if(r.url().startsWith(base+'/projects/space-explorer/') && r.status()>=400) assets.push(`${r.status()} ${r.url()}`);});
    await page.goto(base+'/projects/space-explorer/', {waitUntil:'domcontentloaded',timeout:120000});
    await page.waitForSelector('.stage[data-ready="true"]', {timeout:120000});
    console.log('Loaded bundle:', await page.locator('script[type="module"]').getAttribute('src'));
    const card = page.locator('#context-knowledge');
    const nextFrame = () => page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
    const select = async (group,id) => {
      await page.locator(`select[data-nav-group="${group}"]`).selectOption(id);
      await page.waitForFunction(id => document.querySelector('#context-knowledge').dataset.object === id,id);
      await nextFrame();
    };
    const choices = await page.locator('select[data-nav-group] option[value]:not([value=""])').evaluateAll(nodes => nodes.map(n => ({group:n.closest('select').dataset.navGroup,id:n.value,label:n.textContent})));
    assert.equal(choices.length,45);
    for(const choice of choices) assert.match(choice.label,/[A-Za-z]{2,}/,choice.id+' should show an English name in its native option');
    const navGeometry = () => page.locator('.navigation-category,.navigation-direct').evaluateAll(nodes => nodes.map(n => [n.offsetLeft,n.offsetWidth]));
    const before = await navGeometry();
    for(const {group,id} of choices) {
      await select(group,id);
      assert(await card.isVisible(),id);
      assert.match(await card.locator('h2').textContent(),/[A-Za-z]{2,}/,id+' knowledge title should show English');
      assert(await card.locator('.english-name').count()>0,id+' should show English annotations in the knowledge card');
    }
    assert.deepEqual(await navGeometry(),before,'category positions and widths must not depend on selected objects');
    console.log('PASS all 45 catalogue options, contextual English names and stable category geometry');

    for(const [query,id] of [['Mercury','body-mercury'],['Europa','moons-europa'],['Lagrange','lagrange'],['James Webb Space Telescope','webb'],['Kuiper','kuiper-all'],['Cassini','expedition-cassini'],['月球','moon']]) {
      await page.locator('#nav-search-toggle').click();
      await page.locator('#control-scene-search').fill(query);
      const result = page.locator(`[data-nav-object="${id}"]`);
      assert(await result.isVisible(),query);
      assert(await result.locator('[lang="en"]').count()>0,query+' result English');
      await result.click();
      assert.equal(await card.getAttribute('data-object'),id);
    }
    console.log('PASS English full-name searches and original Chinese search');

    const checkMarkers = async () => {
      const outside = await page.locator('.position-marker:not([hidden])').evaluateAll(nodes => {
        const stage = document.querySelector('.stage').getBoundingClientRect();
        return nodes.filter(n => n.getClientRects().length).map(n => ({text:n.textContent,...Object.fromEntries(['left','right','top','bottom'].map(k=>[k,n.getBoundingClientRect()[k]]))}))
          .filter(n => n.left < stage.left-2 || n.right > stage.right+2 || n.top < stage.top-2 || n.bottom > stage.bottom+2);
      });
      assert.deepEqual(outside,[],'bilingual canvas labels must remain inside the stage');
    };
    await select('planets','body-jupiter');
    await card.scrollIntoViewIfNeeded();
    await page.screenshot({path:path.join(artifacts,'desktop-jupiter.png')});
    await checkMarkers();
    await select('experiments','lagrange');
    await card.scrollIntoViewIfNeeded();
    await page.screenshot({path:path.join(artifacts,'desktop-lagrange.png')});
    await checkMarkers();
    await select('neighbors','nearby-alpha');
    await card.scrollIntoViewIfNeeded();
    await page.screenshot({path:path.join(artifacts,'desktop-alpha.png')});
    await checkMarkers();
    await select('spacecraft','webb');
    await page.waitForSelector('.stage[data-model-id="webb"][data-model-state="ready"]', {timeout:120000});
    await page.locator('#fullscreen').click();
    await page.locator('#fullscreen-controls').click();
    assert.match(await card.locator('h2').textContent(),/James Webb Space Telescope/);
    await page.locator('#explode').fill('45');
    await card.scrollIntoViewIfNeeded();
    await page.screenshot({path:path.join(artifacts,'desktop-fullscreen-webb.png')});
    await page.locator('#close-fullscreen-panel').click();
    await page.locator('#fullscreen').click();

    for(const width of [360,390]) {
      await page.setViewportSize({width,height:844});
      await select('moons','moons-europa');
      await card.scrollIntoViewIfNeeded();
      assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth),'mobile page must not overflow');
      await page.screenshot({path:path.join(artifacts,`mobile-${width}-europa.png`)});
      await page.evaluate(() => document.querySelector('.stage').requestFullscreen = undefined);
      await page.locator('#fullscreen').click();
      await page.locator('#fullscreen-controls').click();
      assert(await card.isVisible());
      assert.match(await card.locator('h2').textContent(),/Europa/);
      assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth),'mobile fullscreen must not overflow');
      await card.scrollIntoViewIfNeeded();
      await page.screenshot({path:path.join(artifacts,`mobile-${width}-fullscreen-panel.png`)});
      await page.locator('#close-fullscreen-panel').click();
      await nextFrame();
      await checkMarkers();
      await page.screenshot({path:path.join(artifacts,`mobile-${width}-fullscreen.png`)});
      await page.locator('#fullscreen').click();
    }
    console.log('PASS desktop/mobile layouts, marker bounds and fullscreen bilingual controls');

    await page.setViewportSize({width:1440,height:1000});
    await select('planets','body-jupiter');
    await nextFrame();
    const stability = await page.evaluate(async () => {
      const target = document.querySelector('#context-knowledge');
      let count = 0, markerChanges = 0;
      const markerObserver = new MutationObserver(records => {
        markerChanges += records.filter(record => {
          const element = record.target.nodeType === 1 ? record.target : record.target.parentElement;
          return element?.closest('.position-marker');
        }).length;
      });
      markerObserver.observe(document.querySelector('.stage'),{subtree:true,childList:true,characterData:true});
      const observer = new MutationObserver(records => {count += records.length;});
      observer.observe(target,{subtree:true,childList:true,characterData:true});
      const before = target.textContent;
      await new Promise(resolve=>setTimeout(resolve,800));
      observer.disconnect();
      markerObserver.disconnect();
      return {count,markerChanges,unchanged:before===target.textContent,nested:target.querySelectorAll('.astronomy-term .astronomy-term').length};
    });
    assert.equal(stability.unchanged,true);
    assert.equal(stability.nested,0);
    assert.equal(stability.count,0,'an idle knowledge panel must not endlessly re-annotate');
    assert.equal(stability.markerChanges,0,'unchanged frame labels must not repeatedly rebuild their English names');
    assert.deepEqual(errors,[]);
    assert.deepEqual(assets,[]);
    console.log('PASS annotation settles without loops, no shader/runtime or asset errors');
  } finally {await browser.close();}
})().catch(error => {console.error(error);process.exitCode=1;});
