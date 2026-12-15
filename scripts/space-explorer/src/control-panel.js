import {bilingualLabel, englishNames} from './english-annotations.js';

// Navigation stays inside the toolbar when that same toolbar enters fullscreen.
const installedPanels = new WeakMap();
const categoryEnglish = {
  planets: 'Planets & Small Bodies', moons: 'Planetary Moons', earth: 'Earth & Moon',
  structure: 'Solar System Structure', experiments: 'Astronomy Experiments',
  spacecraft: 'Spacecraft', neighbors: 'Nearby Stars & Exoplanets',
};
const directEnglish = {'local-sky':'My Local Sky', system:'Solar System'};
const categoryWidths = {planets:145, moons:128, earth:112, structure:147, experiments:149, spacecraft:105, neighbors:167};
const aliases = {
  'local-sky': '我的天空 我这里的天空 本地天空 IP 经纬度 定位 拍照 地面观测',
  system: '太阳系总览 太阳系全景',
  'eclipse-lab': '日食 月食 日全食 日环食 日偏食 月全食 月偏食 半影月食 食相',
  'solar-weather': '太阳风 耀斑 黑子 日冕 太阳活动',
  'escape-speed': '第一宇宙速度 第二宇宙速度 第三宇宙速度 逃逸 逃离太阳系 圆轨道',
  ecliptic: '黄道面 轨道倾角',
  lagrange: '拉格朗日点 L1 L2 L3 L4 L5 引力 平衡',
  'nearby-alpha': '半人马座 阿尔法 南门二 比邻星 比零星 三体 三星 双星 系外行星',
  'nearby-oort': '奥尔特云 奥尔特星云 太阳系边界',
  'moons-io': '木星 木卫一 火山',
  'moons-europa': '木星 木卫二 欧罗巴 冰下海洋',
  'moons-ganymede': '木星 木卫三 伽倪墨得',
  'moons-callisto': '木星 木卫四 卡利斯托',
  'moons-titan': '土星 土卫六 泰坦 惠更斯',
  'moons-enceladus': '土星 土卫二 恩克拉多斯 冰羽流',
  'mission-voyager-1': '旅行者 旅行者一号 探测器 深空任务 日球层',
  'mission-new-horizons': '新视野号 探测器 冥王星 柯伊伯带 阿罗科斯',
  'mission-explorer-1': '探索者一号 探测器 范艾伦 辐射带',
  'expedition-cassini': '卡西尼 惠更斯 土星 泰坦 探测器 任务',
  'expedition-spirit': '勇气号 火星车 探测器 任务',
  'expedition-opportunity': '机遇号 火星车 探测器 任务',
  'expedition-galileo': '伽利略 木星 探测器 任务',
  'expedition-juno': '朱诺 木星 探测器 任务',
  'kuiper-all': '柯伊伯带 克伊伯带 冰天体 太阳系外缘',
  'kuiper-arrokoth': '阿罗科斯 柯伊伯带 接触双体 新视野',
  'kuiper-pluto': '冥王星 卡戎 卡龙 柯伊伯带 新视野',
};
const normalize = text => String(text ?? '').normalize('NFKC').toLowerCase()
  .replace(/韦伯/g, '韦布').replace(/比零星/g, '比邻星').replace(/克伊伯/g, '柯伊伯').replace(/[\s·—‐‑-]/g, '');
const escapeHTML = text => String(text ?? '').replace(/[&<>"']/g, char => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[char]));
function entriesFor(groups = [], direct = []) {
  const seen = new Set();
  return [
    ...direct.map(item => ({...item, group: '快速进入', groupId: ''})),
    ...groups.flatMap(group => group.items.map(item => ({...item, group: group.title, groupId: group.id}))),
  ].filter(item => {
    if (!item.id || seen.has(item.id)) return false;
    seen.add(item.id);
    return true;
  });
}

// Only the public catalogue is searched; renderer aliases never become extra entries.
export function findControlScenes(groups, query, direct = []) {
  const terms = String(query ?? '').replace(/(哈勃|韦伯|韦布|hubble|webb)(深场|观测|拆解)/gi, '$1 $2').trim().split(/\s+/).map(normalize).filter(Boolean);
  if (!terms.length) return [];
  return entriesFor(groups, direct).map(item => {
    const title = normalize([item.title, englishNames(item.title)].join(' '));
    const sourceText = [item.title, item.id, aliases[item.id] ?? '', item.searchTerms ?? '', item.section ?? ''].join(' ');
    const objectText = normalize(sourceText + ' ' + englishNames(sourceText));
    const text = objectText + normalize([item.group, categoryEnglish[item.groupId] ?? '', englishNames(item.group)].join(' '));
    if (!terms.every(term => text.includes(term))) return null;
    const score = terms.reduce((sum, term) => sum + (title === term ? 20 : title.startsWith(term) ? 12 : title.includes(term) ? 8 : objectText.includes(term) ? 4 : 1), 0);
    return {...item, score};
  }).filter(Boolean).sort((a, b) => b.score - a.score);
}

function categoryOptions(group) {
  const sections = new Map();
  for (const item of group.items) {
    const section = item.section || '';
    if (!sections.has(section)) sections.set(section, []);
    sections.get(section).push(item);
  }
  return [...sections].map(([section, items]) => {
    const options = items.map(item => `<option value="${escapeHTML(item.id)}" data-title="${escapeHTML(bilingualLabel(item.title))}">${escapeHTML(bilingualLabel(item.title))}</option>`).join('');
    return section ? `<optgroup label="${escapeHTML(bilingualLabel(section))}">${options}</optgroup>` : options;
  }).join('');
}

function navigationCaption(chinese, english) {
  return `<span class="navigation-caption"><span>${escapeHTML(chinese)}</span><small lang="en">${escapeHTML(english)}</small></span>`;
}

export function navigationMarkup(groups = [], direct = []) {
  return `<nav id="primary-navigation" aria-label="探索太空">
    <div class="navigation-strip">
      ${direct.map(item => `<button type="button" class="navigation-direct" data-nav-direct="${escapeHTML(item.id)}" title="${escapeHTML(item.title + ' · ' + (directEnglish[item.id] ?? englishNames(item.title)))}">${navigationCaption(item.title, directEnglish[item.id] ?? englishNames(item.title))}</button>`).join('')}
      <span class="navigation-divider" aria-hidden="true"></span>
      ${groups.map(group => {
        const english = categoryEnglish[group.id] ?? englishNames(group.title);
        const accessibleTitle = `${group.title} · ${english}`;
        return `<label class="navigation-category" style="--category-width:${categoryWidths[group.id] ?? 140}px"><span aria-hidden="true">${navigationCaption(group.shortTitle || group.title, english)}</span><span class="navigation-chevron" aria-hidden="true">⌄</span><select data-nav-group="${escapeHTML(group.id)}" aria-label="${escapeHTML(accessibleTitle)}" title="${escapeHTML(accessibleTitle)}"><option value="" disabled>${escapeHTML(accessibleTitle)}</option>${categoryOptions(group)}</select></label>`;
      }).join('')}
    </div>
    <button type="button" id="nav-more" aria-label="显示后面的分类" hidden><svg aria-hidden="true" width="16" height="16" viewBox="0 0 16 16" fill="none"><path d="m5.5 3 5 5-5 5" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/></svg></button>
    <button type="button" id="nav-search-toggle" aria-label="搜索天体、实验和航天器" title="搜索天体、实验和航天器" aria-controls="navigation-menu" aria-haspopup="dialog" aria-expanded="false"><svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" aria-hidden="true"><circle cx="10.8" cy="10.8" r="6.8"/><path d="m16 16 5 5"/></svg><span>搜索</span></button>
  </nav>
  <section id="navigation-menu" role="dialog" aria-modal="false" aria-labelledby="navigation-menu-title" hidden>
    <header class="navigation-menu-header"><div><span class="navigation-menu-eyebrow">太空探索</span><h2 id="navigation-menu-title">搜索对象</h2></div><button type="button" id="navigation-menu-close" aria-label="关闭导航菜单">×</button></header>
    <div class="navigation-search-field"><svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" aria-hidden="true"><circle cx="10.8" cy="10.8" r="6.8"/><path d="m16 16 5 5"/></svg><label class="navigation-sr-only" for="control-scene-search">搜索全部天体、实验和航天器</label><input type="search" id="control-scene-search" placeholder="中文或英文名称，如 Europa…" autocomplete="off" spellcheck="false" aria-controls="control-search-results"><button type="button" id="navigation-search-clear" aria-label="清空搜索" hidden>×</button></div>
    <p id="navigation-menu-status" role="status" aria-live="polite"></p>
    <div id="control-search-results" aria-label="探索对象"></div>
    <footer class="navigation-menu-footer"><span>每个对象，一个入口</span><span><kbd>↑</kbd><kbd>↓</kbd> 选择 <kbd>Esc</kbd> 收起</span></footer>
  </section>`;
}

export const controlPanelStyles = `
#primary-navigation, #primary-navigation *, #navigation-menu, #navigation-menu * { box-sizing:border-box; }
#primary-navigation { display:flex; align-items:center; gap:9px; width:100%; min-width:0; grid-column:1/-1; }
.navigation-strip { display:flex; align-items:center; gap:4px; min-width:0; flex:1; overflow-x:auto; overscroll-behavior-x:contain; scrollbar-width:none; }
.navigation-strip::-webkit-scrollbar { display:none; }
#primary-navigation button, #primary-navigation .navigation-category { flex:none; display:inline-flex; align-items:center; justify-content:center; gap:6px; min-height:37px; padding:8px 11px; border:1px solid transparent; border-radius:7px; background:transparent; color:#adc0d0; font:inherit; font-size:12px; font-weight:550; line-height:1.35; white-space:nowrap; cursor:pointer; transition:background .15s,color .15s,border-color .15s; }
#primary-navigation .navigation-direct { color:#c5dbe7; min-width:104px; }
.navigation-caption { display:grid; gap:2px; text-align:left; min-width:0; }
.navigation-caption small { color:#7fa4b4; font-size:9px; font-weight:400; line-height:1.3; letter-spacing:0; }
#primary-navigation [aria-current] .navigation-caption small { color:#91c5c6; }
#primary-navigation button:hover, #primary-navigation .navigation-category:hover { color:#f0ffff; background:#203744; }
#primary-navigation [aria-current] { background:#1b3d46; border-color:#3a6870; color:#bbf5eb; }
#primary-navigation button[aria-expanded='true'] { background:#23444f; border-color:#56858c; color:#e2ffff; }
#primary-navigation button:focus-visible, #primary-navigation .navigation-category:focus-within, #navigation-menu button:focus-visible { outline:2px solid #9bedde; outline-offset:-2px; }
.navigation-divider { flex:none; width:1px; height:18px; background:#35505e; margin:0 5px; }
#primary-navigation .navigation-category { position:relative; width:var(--category-width); min-width:var(--category-width); max-width:var(--category-width); justify-content:space-between; }
#primary-navigation .navigation-category select { position:absolute; inset:0; width:100%; height:100%; min-height:0; margin:0; opacity:0; cursor:pointer; }
#primary-navigation .navigation-category option, #primary-navigation .navigation-category optgroup { color:#dceaf2; background:#112331; }
.navigation-chevron { color:#809cac; font-size:14px; }
#primary-navigation #nav-more { width:30px; padding:0; color:#a0d1dd; background:#152a38; }
#nav-more[data-end="true"] svg { transform:rotate(180deg); }
#primary-navigation #nav-search-toggle { gap:6px; padding-inline:10px; color:#b4ceda; border-color:#2d4857; background:#142733; }
#navigation-menu { position:absolute; z-index:30; top:calc(100% + 9px); right:0; width:min(570px,calc(100vw - 28px)); max-height:min(620px,calc(100dvh - 180px)); display:flex; flex-direction:column; padding:18px; overflow:hidden; border:1px solid #426572; border-radius:13px; background:linear-gradient(140deg,#152b38,#0c1a26 70%); box-shadow:0 22px 65px #0009,0 0 0 1px #6c9eac0d inset; color:#d5e7ee; text-align:left; }
#navigation-menu[hidden] { display:none; }
.navigation-menu-header { display:flex; justify-content:space-between; align-items:flex-start; gap:12px; margin-bottom:14px; }
.navigation-menu-eyebrow { display:block; margin-bottom:4px; color:#7ea9b5; font-size:10px; letter-spacing:.12em; }
#navigation-menu-title { margin:0; font-size:18px; font-weight:620; line-height:1.4; color:#e9f6f8; }
#navigation-menu-close { display:grid; place-items:center; width:29px; height:29px; padding:0; border:1px solid #34515e; border-radius:6px; background:#192f3b; color:#a6c0ca; font-size:21px; cursor:pointer; }
#navigation-menu-close:hover { background:#2b4854; color:white; }
.navigation-search-field { display:flex; flex-shrink:0; align-items:center; gap:9px; min-width:0; border:1px solid #3a5969; border-radius:8px; background:#081923; padding:0 11px; color:#76a4b6; }
.navigation-search-field:focus-within { border-color:#72c7c5; box-shadow:0 0 0 2px #72c7c517; }
#control-scene-search { width:100%; min-width:0; height:39px; padding:8px 0; border:0; outline:none; background:transparent; color:#e4f4fa; font:inherit; font-size:12px; cursor:text; }
#control-scene-search::placeholder { color:#7792a5; }
#control-scene-search::-webkit-search-cancel-button { display:none; }
#navigation-search-clear { border:0; background:transparent; color:#9cb6c6; padding:2px 4px; font-size:19px; cursor:pointer; }
#navigation-search-clear[hidden] { display:none; }
#navigation-menu-status { flex-shrink:0; margin:10px 0; min-height:16px; color:#819fae; font-size:11px; line-height:1.6; }
#control-search-results { min-height:0; overflow-y:auto; overscroll-behavior:contain; scrollbar-width:thin; scrollbar-color:#3e6273 transparent; padding:1px 3px 2px 1px; }
.navigation-object-section + .navigation-object-section { margin-top:15px; }
.navigation-object-section > h3 { margin:0 0 7px; color:#82a8b7; font-size:10px; font-weight:550; letter-spacing:.04em; }
.navigation-object-grid { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:6px; }
#navigation-menu .navigation-object { display:flex; align-items:center; justify-content:space-between; gap:8px; width:100%; min-width:0; min-height:43px; padding:9px 11px; border:1px solid #294451; border-radius:7px; background:#112633; color:#cfdee7; text-align:left; cursor:pointer; transition:background .15s,border-color .15s; }
.navigation-object > span:first-child { display:grid; gap:3px; min-width:0; }
.navigation-object strong { color:inherit; font-size:12px; font-weight:550; line-height:1.45; overflow-wrap:anywhere; }
.navigation-object .navigation-object-english { color:#b1c9d6; font-size:11px; line-height:1.45; overflow-wrap:anywhere; }
.navigation-object small { color:#7c9cac; font-size:10px; line-height:1.4; }
.navigation-object .navigation-object-arrow { color:#597f8e; font-size:14px; flex:none; }
#navigation-menu .navigation-object:hover { background:#1b3945; border-color:#507a85; }
#navigation-menu .navigation-object[aria-current='true'] { border-color:#54938f; background:#1b403f; color:#c3f5df; }
.navigation-object[aria-current='true'] .navigation-object-arrow { color:#9fd9c5; }
.navigation-search-empty { padding:19px 8px 25px; color:#839fad; font-size:12px; line-height:1.9; text-align:center; }
.navigation-menu-footer { display:flex; flex-shrink:0; justify-content:space-between; gap:10px; margin-top:14px; padding-top:11px; border-top:1px solid #243e4d; color:#6e909f; font-size:10px; line-height:1.7; }
.navigation-menu-footer kbd { display:inline-block; min-width:15px; margin-right:3px; padding:0 3px; border:1px solid #34515d; border-radius:3px; color:#a1bcc7; font:inherit; text-align:center; }
.navigation-sr-only { position:absolute; width:1px; height:1px; padding:0; margin:-1px; overflow:hidden; clip:rect(0,0,0,0); white-space:nowrap; border:0; }
.inspector.control-panel { border-color:#385267; background:linear-gradient(150deg,#182838,#0d1723 64%); scrollbar-width:thin; scrollbar-color:#435e73 #0c1825; }
.control-panel *, .control-panel *::before, .control-panel *::after { box-sizing:border-box; }
.control-panel > [data-panel] > .panel-head { padding-bottom:9px; border-bottom:1px solid #2a4357; margin-bottom:12px; }
.control-panel .panel-head h2 { line-height:1.35; }
.control-panel .readouts { gap:6px; }
.control-panel .readouts > div { border-color:#29475c; background:#091926; }
.control-panel .readouts dt { color:#93b4c7; }
.control-panel .single-control { display:grid; grid-template-columns:minmax(64px,.36fr) minmax(0,1fr); align-items:center; gap:9px; }
.control-panel select { max-width:100%; }
.control-panel .note { line-height:1.7; }
.control-panel .source-link { overflow-wrap:anywhere; }
.control-panel .subviews button { white-space:normal; line-height:1.4; }
.control-panel .switch-row { grid-template-columns:auto minmax(0,1fr); row-gap:8px; }
.control-panel .field { padding:8px 10px; border:1px solid #2a4257; border-radius:8px; background:#102233; margin-top:9px; }
.control-panel input[type='range'] { height:26px; }
.fullscreen-panel:has(.control-panel) { width:min(430px,calc(100% - 42px)); border-color:#53738a; box-shadow:0 18px 65px #000a; }
.fullscreen-panel .control-panel { border:0; background:transparent; padding:3px; }
.fullscreen-panel .control-panel .single-control { margin-top:10px; }
@media (max-width:720px) {
 #primary-navigation { gap:6px; }
 #primary-navigation button, #primary-navigation .navigation-category { min-height:39px; padding:8px 10px; }
 #primary-navigation #nav-search-toggle { width:38px; padding-inline:7px; }
 #nav-search-toggle > span { display:none; }
 .navigation-strip { gap:2px; }
 .navigation-divider { margin-inline:3px; }
 #navigation-menu { width:100%; max-height:calc(100dvh - 175px); padding:14px; border-radius:10px; }
 #navigation-menu-title { font-size:16px; }
 .navigation-object-grid { gap:5px; }
 #navigation-menu .navigation-object { padding:9px; min-height:44px; }
 .navigation-menu-footer > span:last-child { display:none; }
 .control-panel { padding:13px; }
 .control-panel select { min-height:38px; }
 .control-panel .single-control { grid-template-columns:minmax(62px,.30fr) minmax(0,1fr); }
 .fullscreen-panel:has(.control-panel) { right:9px; width:calc(100% - 18px); }
}
@media (max-width:355px) {
  #primary-navigation .navigation-direct { min-width:88px; padding-inline:5px; font-size:11px; }
  #primary-navigation { gap:4px; }
}
@media (max-height:480px) {
 #navigation-menu { max-height:calc(100dvh - 135px); padding:11px; }
 .navigation-menu-header { margin-bottom:8px; }
 .navigation-menu-eyebrow, .navigation-menu-footer { display:none; }
 #navigation-menu-status { margin:6px 0; }
}
@media (prefers-reduced-motion:reduce) { #primary-navigation *, #navigation-menu *, .control-panel * { scroll-behavior:auto; transition:none !important; } }
`;

export function installControlPanel(root, {groups = [], direct = [], onNavigate = () => {}} = {}) {
  const nav = root.querySelector('#primary-navigation');
  const menu = root.querySelector('#navigation-menu');
  if (!nav || !menu) return {refresh() {}, close() {}, openGroup() {}, isOpen() {return false;}};
  if (installedPanels.has(nav)) return installedPanels.get(nav);
  const doc = nav.ownerDocument;
  const strip = nav.querySelector('.navigation-strip');
  const more = nav.querySelector('#nav-more');
  const input = menu.querySelector('#control-scene-search');
  const results = menu.querySelector('#control-search-results');
  const title = menu.querySelector('#navigation-menu-title');
  const status = menu.querySelector('#navigation-menu-status');
  const clear = menu.querySelector('#navigation-search-clear');
  const searchToggle = nav.querySelector('#nav-search-toggle');
  const groupSelects = [...nav.querySelectorAll('select[data-nav-group]')];
  const directButtons = [...nav.querySelectorAll('[data-nav-direct]')];
  const entries = entriesFor(groups, direct);
  const byId = new Map(entries.map(item => [item.id, item]));
  let openId = '', currentId = '', returnFocus = null;

  function focusWithoutScroll(node) { node?.focus({preventScroll:true}); }
  function revealInStrip(node) {
    if (!node || !strip.contains(node)) return;
    const itemRect = node.getBoundingClientRect(), stripRect = strip.getBoundingClientRect();
    if (itemRect.left < stripRect.left) strip.scrollLeft -= stripRect.left - itemRect.left + 6;
    else if (itemRect.right > stripRect.right) strip.scrollLeft += itemRect.right - stripRect.right + 6;
  }
  function updateOverflow() {
    const gap = parseFloat(getComputedStyle(nav).columnGap) || 0;
    const available = nav.clientWidth - searchToggle.offsetWidth - gap;
    // Reserve a slot only when the strip would overflow even without the arrow.
    more.hidden = strip.scrollWidth <= available + 1;
    const end = strip.scrollLeft + strip.clientWidth >= strip.scrollWidth - 1;
    more.dataset.end = String(end);
    more.setAttribute('aria-label', end ? '回到首个分类' : '显示后面的分类');
  }
  new ResizeObserver(updateOverflow).observe(nav);
  strip.addEventListener('scroll', updateOverflow, {passive:true});
  function advanceStrip() {
    const bounds = strip.getBoundingClientRect();
    const next = [...strip.querySelectorAll('.navigation-category, .navigation-direct')]
      .find(node => node.getBoundingClientRect().right > bounds.right + 1);
    if (!next) strip.scrollLeft = 0;
    else strip.scrollLeft += next.getBoundingClientRect().left - bounds.left;
  }
  function updateActive() {
    const groupId = byId.get(currentId)?.groupId;
    for (const control of [...groupSelects, ...directButtons]) {
      const active = control.dataset.navGroup ? control.dataset.navGroup === groupId : control.dataset.navDirect === currentId;
      const indicator = control.tagName === 'SELECT' ? control.parentElement : control;
      indicator.classList.toggle('is-active', active);
      if (active) indicator.setAttribute('aria-current', 'true'); else indicator.removeAttribute('aria-current');
      if (control.tagName === 'SELECT') control.value = active ? currentId : '';
    }
    for (const button of results.querySelectorAll('[data-nav-object]')) {
      if (button.dataset.navObject === currentId) button.setAttribute('aria-current', 'true'); else button.removeAttribute('aria-current');
    }
  }
  function objectMarkup(item, showGroup) {
    const english = directEnglish[item.id] ?? (bilingualLabel(item.title) === item.title ? '' : englishNames(item.title));
    const needsEnglish = english && !normalize(item.title).includes(normalize(english));
    return `<button type="button" class="navigation-object" data-nav-object="${escapeHTML(item.id)}" title="${escapeHTML(bilingualLabel(item.title))}"><span><strong>${escapeHTML(item.title)}</strong>${needsEnglish ? `<span class="navigation-object-english" lang="en">${escapeHTML(english)}</span>` : ''}${showGroup ? `<small>${escapeHTML(item.group)}</small>` : ''}</span><span class="navigation-object-arrow" aria-hidden="true">${item.id === currentId ? '✓' : '↗'}</span></button>`;
  }
  function render() {
    const query = input.value.trim();
    clear.hidden = !query;
    title.textContent = query ? '搜索结果' : '搜索对象';
    if (query) {
      const matches = findControlScenes(groups, query, direct);
      status.textContent = matches.length ? `${matches.length} 个匹配对象 · 搜索全部分类` : '没有找到匹配对象';
      results.innerHTML = matches.length ? `<div class="navigation-object-grid">${matches.map(item => objectMarkup(item, true)).join('')}</div>` : '<div class="navigation-search-empty">试试「木卫二 / Europa」「日食 / Solar Eclipse」或「Webb」。</div>';
    } else {
      status.textContent = '支持中文和英文名称，直接进入对应对象';
      results.innerHTML = '<div class="navigation-search-empty">天体、卫星、航天器与天文实验<br>例如：Europa、Lagrange、James Webb</div>';
    }
    results.scrollTop = 0;
    updateActive();
  }
  function close(options = {}) {
    if (menu.hidden) return;
    menu.hidden = true;
    openId = '';
    searchToggle.setAttribute('aria-expanded', 'false');
    if (options.restoreFocus) focusWithoutScroll(returnFocus);
  }
  function openGroup(id) {
    if (id !== 'search') return;
    returnFocus = searchToggle;
    openId = id;
    input.value = '';
    menu.hidden = false;
    searchToggle.setAttribute('aria-expanded', 'true');
    render();
    nav.dispatchEvent(new doc.defaultView.CustomEvent('navigation-open', {bubbles:true, detail:{groupId:id}}));
    focusWithoutScroll(input);
  }
  function go(id) {
    if (!byId.has(id)) return;
    close({restoreFocus:true});
    onNavigate(id);
  }
  nav.addEventListener('click', event => {
    const button = event.target.closest('button');
    if (!button || !nav.contains(button)) return;
    if (button === more) { close(); advanceStrip(); return; }
    if (button.dataset.navDirect) { returnFocus = button; go(button.dataset.navDirect); return; }
    const id = button === searchToggle ? 'search' : '';
    if (!id) return;
    if (!menu.hidden && id === openId) close(); else openGroup(id);
  });
  for (const select of groupSelects) {
    const prepare = () => {
      close();
      returnFocus = select;
      nav.dispatchEvent(new doc.defaultView.CustomEvent('navigation-open', {bubbles:true, detail:{groupId:select.dataset.navGroup}}));
    };
    select.addEventListener('pointerdown', prepare);
    select.addEventListener('focus', prepare);
    select.addEventListener('change', () => {
      const id = select.value;
      go(id);
      updateActive();
    });
  }
  nav.addEventListener('keydown', event => {
    // Native selects own their arrow/Enter/Space behavior.
    if (event.isComposing || event.target.tagName === 'SELECT') return;
    const button = event.target.closest('button');
    if (['ArrowLeft','ArrowRight','Home','End'].includes(event.key)) {
      const controls = [...nav.querySelectorAll('button:not([hidden]), select')];
      const index = controls.indexOf(button);
      if (index < 0) return;
      const next = event.key === 'Home' ? 0 : event.key === 'End' ? controls.length - 1 : (index + (event.key === 'ArrowRight' ? 1 : -1) + controls.length) % controls.length;
      event.preventDefault(); focusWithoutScroll(controls[next]); revealInStrip(controls[next]);
    }
  });
  menu.querySelector('#navigation-menu-close').addEventListener('click', () => close({restoreFocus:true}));
  clear.addEventListener('click', () => { input.value = ''; render(); focusWithoutScroll(input); });
  input.addEventListener('input', render);
  input.addEventListener('keydown', event => {
    if (event.isComposing) return;
    const first = results.querySelector('[data-nav-object]');
    if (event.key === 'ArrowDown' && first) { event.preventDefault(); focusWithoutScroll(first); }
    else if (event.key === 'Enter' && first) { event.preventDefault(); go(first.dataset.navObject); }
  });
  results.addEventListener('click', event => {
    const button = event.target.closest('[data-nav-object]');
    if (button && results.contains(button)) go(button.dataset.navObject);
  });
  results.addEventListener('keydown', event => {
    if (event.isComposing || !['ArrowDown','ArrowUp','Home','End'].includes(event.key)) return;
    const buttons = [...results.querySelectorAll('[data-nav-object]')];
    const index = buttons.indexOf(doc.activeElement);
    if (index < 0) return;
    event.preventDefault();
    if (event.key === 'ArrowUp' && index === 0) { focusWithoutScroll(input); return; }
    const next = event.key === 'Home' ? 0 : event.key === 'End' ? buttons.length - 1 : Math.max(0, Math.min(buttons.length - 1, index + (event.key === 'ArrowDown' ? 1 : -1)));
    focusWithoutScroll(buttons[next]);
    // Scroll the menu's results only, never the document or the 3D stage.
    const itemRect = buttons[next].getBoundingClientRect(), containerRect = results.getBoundingClientRect();
    if (itemRect.top < containerRect.top) results.scrollTop -= containerRect.top - itemRect.top;
    else if (itemRect.bottom > containerRect.bottom) results.scrollTop += itemRect.bottom - containerRect.bottom;
  });
  doc.addEventListener('keydown', event => {
    if (!menu.hidden && event.key === 'Escape') { event.preventDefault(); event.stopPropagation(); close({restoreFocus:true}); }
  }, true);
  doc.addEventListener('pointerdown', event => {
    if (!menu.hidden && !menu.contains(event.target) && !nav.contains(event.target)) close();
  });
  doc.addEventListener('focusin', event => {
    if (!menu.hidden && !menu.contains(event.target) && !nav.contains(event.target)) close();
  });
  const api = {
    refresh(state, canonicalId) {
      const next = canonicalId || state?.focus || '';
      if (currentId && next && next !== currentId) close();
      currentId = next;
      updateActive();
    },
    close,
    openGroup,
    isOpen() { return !menu.hidden; },
  };
  installedPanels.set(nav, api);
  return api;
}
