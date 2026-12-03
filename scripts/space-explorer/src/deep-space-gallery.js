import {DEEP_SPACE_IMAGES} from './deep-space-data.js';

const escapeAttribute = text => String(text).replace(/[&<>"']/g, character => ({
  '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
})[character]);

export const viewerMarkup = `
  <section class="deep-space-viewer" id="deep-space-viewer" aria-label="深空观测影像" hidden>
    <div class="deep-space-surface" id="deep-space-surface" tabindex="0" role="region"
      aria-label="可放大的深空影像，方向键平移，加减键缩放，Home 键复位" aria-describedby="deep-space-help">
      <img id="deep-space-image" alt="" draggable="false" decoding="async">
      <p class="deep-space-loading" id="deep-space-loading" role="status">正在读取观测影像…</p>
    </div>
    <div class="deep-space-switcher" aria-label="切换深空照片">
      <button class="action glass" id="deep-space-previous" type="button" aria-label="上一张深空照片" title="上一张">←</button>
      <span id="deep-space-count" aria-live="polite"></span>
      <button class="action glass" id="deep-space-next" type="button" aria-label="下一张深空照片" title="下一张">→</button>
    </div>
    <div class="deep-space-caption">
      <strong id="deep-space-caption-title"></strong>
      <span><span id="deep-space-caption-telescope"></span><span class="deep-space-zoom" id="deep-space-zoom">1.0×</span></span>
    </div>
  </section>`;

export const panelMarkup = `
  <section data-panel="deep-space" class="deep-space-panel" hidden>
    <div class="panel-head"><h2 id="deep-space-heading">望远镜观测影像</h2></div>
    <div class="deep-space-choices" aria-label="选择深空影像">
      ${DEEP_SPACE_IMAGES.map(item => `<button class="deep-space-choice" type="button"
        data-deep-space="${escapeAttribute(item.id)}" aria-pressed="false">
        <img data-deep-space-thumbnail="${escapeAttribute(item.id)}" alt="" loading="lazy" decoding="async">
        <span><small>${escapeAttribute(item.telescope)}</small>${escapeAttribute(item.title)}</span>
      </button>`).join('')}
    </div>
    <div class="deep-space-details" aria-live="polite">
      <h3 id="deep-space-title"></h3>
      <p id="deep-space-description"></p>
      <p class="deep-space-look" id="deep-space-look"></p>
      <dl class="deep-space-metadata">
        <div><dt>观测仪器</dt><dd id="deep-space-instrument"></dd></div>
        <div><dt>发布日期</dt><dd id="deep-space-released"></dd></div>
      </dl>
      <p class="note" id="deep-space-colors"></p>
      <p class="note" id="deep-space-help">滚轮或双指缩放，放大后拖动查看细节。方向键可平移，Home 键恢复全图。内置图像已缩小，完整分辨率可通过官方高清图查看。</p>
      <p class="deep-space-credit" id="deep-space-credit"></p>
      <div class="deep-space-sources">
        <a class="source-link" id="deep-space-source" target="_blank" rel="noopener noreferrer">官方图像与解读 ↗</a>
        <a class="source-link" id="deep-space-original" target="_blank" rel="noopener noreferrer">官方高清图 ↗</a>
        <a class="source-link" id="deep-space-license" target="_blank" rel="noopener noreferrer" hidden>图像许可 ↗</a>
      </div>
    </div>
  </section>`;

export const galleryStyles = `
.deep-space-viewer { position: absolute; z-index: 1; inset: 0; overflow: hidden; background: #03070c; }
.deep-space-surface { position: absolute; inset: 66px 12px 75px; overflow: hidden; cursor: zoom-in; touch-action: none; outline-offset: -3px; }
.deep-space-surface[data-zoomed='true'] { cursor: grab; }
.deep-space-surface[data-dragging='true'] { cursor: grabbing; }
.deep-space-surface img { position: absolute; left: 50%; top: 50%; max-width: none; max-height: none; object-fit: contain; user-select: none; pointer-events: none; transform-origin: center; }
.deep-space-loading { position: absolute; inset: 0; display: grid; place-items: center; color: #bdd1df; font-size: 12px; text-align: center; }
.deep-space-switcher { position: absolute; top: 74px; right: 21px; display: flex; align-items: center; gap: 5px; }
.deep-space-switcher .action { min-width: 34px; min-height: 30px; padding: 3px 8px; }
.deep-space-switcher span { color: #d8e3ed; background: #071421d9; padding: 5px 7px; border-radius: 5px; font: 11px var(--mono); }
.deep-space-caption { position: absolute; left: 21px; bottom: 77px; max-width: calc(100% - 42px); display: grid; gap: 4px; pointer-events: none; padding: 8px 11px; border-left: 2px solid #d6c69c; border-radius: 4px; background: #071421df; color: #f3f1e8; }
.deep-space-caption strong { font-size: 13px; font-weight: 650; }
.deep-space-caption > span { display: flex; flex-wrap: wrap; gap: 12px; color: #b8cddd; font-size: 10px; }
.deep-space-zoom { font-family: var(--mono); color: #d4e9f4; }
.deep-space-choices { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 7px; }
.deep-space-choice { padding: 0; overflow: hidden; min-width: 0; border: 1px solid #34495e; background: #0b1522; border-radius: 8px; text-align: left; }
.deep-space-choice[aria-pressed='true'] { border-color: #c9b482; box-shadow: 0 0 0 1px #c9b482 inset; background: #24303b; }
.deep-space-choice img { display: block; width: 100%; height: 70px; object-fit: cover; background: #03070c; }
.deep-space-choice > span { display: grid; gap: 3px; padding: 7px 8px 9px; color: #e2e9ef; font-size: 11px; line-height: 1.4; }
.deep-space-choice small { color: #9db6c7; font-size: 10px; }
.deep-space-choice:hover { border-color: #8da6b7; }
.deep-space-details { margin-top: 14px; }
.deep-space-details h3 { font-size: 15px; line-height: 1.45; color: #f2e1bb; }
.deep-space-details > p { margin-top: 9px; line-height: 1.65; font-size: 12px; color: #c1d2e0; }
.deep-space-details .deep-space-look { border-left: 2px solid #73c5d4; padding: 7px 9px; background: #122635; border-radius: 0 5px 5px 0; }
.deep-space-metadata { margin: 11px 0; display: grid; gap: 6px; }
.deep-space-metadata div { display: grid; grid-template-columns: 58px minmax(0,1fr); gap: 7px; font-size: 11px; line-height: 1.5; }
.deep-space-metadata dt { color: #8da9bd; }
.deep-space-metadata dd { margin: 0; color: #cfdae5; overflow-wrap: anywhere; }
.deep-space-details .deep-space-credit { color: #96aebb; font-size: 10px; overflow-wrap: anywhere; }
.deep-space-sources { display: flex; flex-wrap: wrap; column-gap: 13px; row-gap: 4px; }
.deep-space-sources .source-link { margin-top: 8px; }
@media (max-width: 720px) {
  .deep-space-surface { inset: 58px 8px 69px; }
  .deep-space-switcher { top: 65px; right: 12px; }
  .deep-space-caption { left: 12px; bottom: 70px; padding: 6px 8px; max-width: calc(100% - 24px); }
  .deep-space-caption strong { font-size: 11px; }
  .deep-space-caption > span { font-size: 9px; }
}
`;

export function createDeepSpaceGallery(root, {onSelect} = {}) {
  const byId = id => root.querySelector('#' + id);
  const viewer = byId('deep-space-viewer');
  const surface = byId('deep-space-surface');
  const image = byId('deep-space-image');
  const loading = byId('deep-space-loading');
  const choices = [...root.querySelectorAll('[data-deep-space]')];
  const thumbnails = [...root.querySelectorAll('[data-deep-space-thumbnail]')];
  const touches = new Map();
  let active = false;
  let selected;
  let available = DEEP_SPACE_IMAGES;
  let magnification = 1;
  let panX = 0;
  let panY = 0;
  let fitWidth = 1;
  let fitHeight = 1;
  let loadedId;

  function write(id, text) {
    byId(id).textContent = Array.isArray(text) ? text.join(' ') : text ?? '';
  }

  function draw() {
    const {width, height} = surface.getBoundingClientRect();
    if (width < 1 || height < 1 || !image.naturalWidth) return;
    const fit = Math.min(width / image.naturalWidth, height / image.naturalHeight);
    fitWidth = image.naturalWidth * fit;
    fitHeight = image.naturalHeight * fit;
    const limitX = Math.max(0, (fitWidth * magnification - width) / 2);
    const limitY = Math.max(0, (fitHeight * magnification - height) / 2);
    panX = Math.max(-limitX, Math.min(limitX, panX));
    panY = Math.max(-limitY, Math.min(limitY, panY));
    image.style.width = fitWidth + 'px';
    image.style.height = fitHeight + 'px';
    image.style.transform = `translate(-50%, -50%) translate(${panX}px, ${panY}px) scale(${magnification})`;
    surface.dataset.zoomed = String(magnification > 1);
    write('deep-space-zoom', magnification.toFixed(1) + '×');
  }

  function reset() {
    magnification = 1;
    panX = panY = 0;
    draw();
  }

  function loadSelected() {
    if (!active || loadedId === selected.id) return;
    loadedId = selected.id;
    loading.hidden = false;
    loading.textContent = '正在读取观测影像…';
    image.hidden = true;
    image.alt = selected.alt;
    image.src = selected.image;
  }

  function updateCount() {
    const index = available.indexOf(selected);
    write('deep-space-count', (index < 0 ? '—' : index + 1) + ' / ' + available.length);
  }

  function setTelescope(telescope) {
    write('deep-space-heading', telescope ? telescope + ' · 深场影像' : '望远镜观测影像');
    available = telescope == null ? DEEP_SPACE_IMAGES : DEEP_SPACE_IMAGES.filter(item => item.telescope === telescope);
    for (const button of choices) button.hidden = !available.some(item => item.id === button.dataset.deepSpace);
    updateCount();
  }

  function select(id, notify = true) {
    const next = DEEP_SPACE_IMAGES.find(item => item.id === id);
    if (!next) return;
    const changed = selected?.id !== next.id;
    selected = next;
    updateCount();
    for (const button of choices) button.setAttribute('aria-pressed', String(button.dataset.deepSpace === id));
    write('deep-space-title', next.title);
    write('deep-space-caption-title', next.title);
    write('deep-space-caption-telescope', next.telescope + ' · 观测档案 · ' + next.released + ' 发布');
    write('deep-space-description', next.description);
    write('deep-space-look', next.lookFor);
    write('deep-space-instrument', next.instrument);
    write('deep-space-released', next.released);
    write('deep-space-colors', next.colorNote);
    write('deep-space-credit', next.credit);
    byId('deep-space-source').href = next.source;
    byId('deep-space-original').href = next.original || next.source;
    byId('deep-space-license').hidden = !next.license;
    if (next.license) byId('deep-space-license').href = next.license;
    if (changed) reset();
    loadSelected();
    if (changed && notify) onSelect?.(id);
  }

  function zoom(factor, clientX, clientY) {
    if (!active || !Number.isFinite(factor) || factor <= 0) return;
    const rect = surface.getBoundingClientRect();
    const x = Number.isFinite(clientX) ? clientX - rect.left - rect.width / 2 : 0;
    const y = Number.isFinite(clientY) ? clientY - rect.top - rect.height / 2 : 0;
    const next = Math.max(1, Math.min(8, magnification * factor));
    const ratio = next / magnification;
    panX = x + (panX - x) * ratio;
    panY = y + (panY - y) * ratio;
    magnification = next;
    draw();
  }

  image.addEventListener('load', () => {
    loading.hidden = true;
    image.hidden = false;
    draw();
  });
  image.addEventListener('error', () => {
    loading.hidden = false;
    loading.textContent = '影像暂时无法读取，请切换另一张图片。';
  });
  choices.forEach(button => button.addEventListener('click', () => select(button.dataset.deepSpace)));
  function stepImage(step) {
    if (available.length === 0) return;
    const current = available.indexOf(selected);
    const index = current < 0 ? (step > 0 ? 0 : available.length - 1) : (current + step + available.length) % available.length;
    select(available[index].id);
  }
  byId('deep-space-previous').addEventListener('click', () => stepImage(-1));
  byId('deep-space-next').addEventListener('click', () => stepImage(1));
  surface.addEventListener('wheel', event => {
    if (!active) return;
    event.preventDefault();
    zoom(Math.exp(-Math.sign(event.deltaY) * .16), event.clientX, event.clientY);
  }, {passive: false});
  surface.addEventListener('dblclick', event => {
    if (!active) return;
    if (magnification > 1) reset();
    else zoom(2.5, event.clientX, event.clientY);
  });
  surface.addEventListener('pointerdown', event => {
    if (!active || (event.pointerType === 'mouse' && event.button !== 0)) return;
    touches.set(event.pointerId, {x: event.clientX, y: event.clientY});
    surface.setPointerCapture(event.pointerId);
    surface.dataset.dragging = 'true';
    surface.focus({preventScroll: true});
    event.preventDefault();
  });
  surface.addEventListener('pointermove', event => {
    if (!active || !touches.has(event.pointerId)) return;
    const previous = touches.get(event.pointerId);
    const other = [...touches.entries()].find(([id]) => id !== event.pointerId)?.[1];
    if (other) {
      const priorDistance = Math.hypot(previous.x - other.x, previous.y - other.y);
      const nextDistance = Math.hypot(event.clientX - other.x, event.clientY - other.y);
      if (priorDistance > 5 && nextDistance > 5) {
        zoom(nextDistance / priorDistance, (previous.x + other.x) / 2, (previous.y + other.y) / 2);
      }
      panX += (event.clientX - previous.x) / 2;
      panY += (event.clientY - previous.y) / 2;
    } else {
      panX += event.clientX - previous.x;
      panY += event.clientY - previous.y;
    }
    touches.set(event.pointerId, {x: event.clientX, y: event.clientY});
    draw();
    event.preventDefault();
  });
  for (const name of ['pointerup', 'pointercancel', 'lostpointercapture']) {
    surface.addEventListener(name, event => {
      touches.delete(event.pointerId);
      surface.dataset.dragging = String(touches.size > 0);
    });
  }
  surface.addEventListener('keydown', event => {
    if (!active) return;
    const movement = {ArrowLeft: [40, 0], ArrowRight: [-40, 0], ArrowUp: [0, 40], ArrowDown: [0, -40]}[event.key];
    if (movement) {
      panX += movement[0];
      panY += movement[1];
      draw();
    } else if (event.key === 'PageDown') stepImage(1);
    else if (event.key === 'PageUp') stepImage(-1);
    else if (event.key === '+' || event.key === '=') zoom(1.35);
    else if (event.key === '-') zoom(1 / 1.35);
    else if (event.key === 'Home' || event.key === '0') reset();
    else return;
    event.preventDefault();
    event.stopPropagation();
  });
  new ResizeObserver(draw).observe(surface);
  select(DEEP_SPACE_IMAGES[0].id, false);

  return {
    setActive(next) {
      active = Boolean(next);
      viewer.hidden = !active;
      if (!active) {
        touches.clear();
        surface.dataset.dragging = 'false';
        return;
      }
      for (const thumbnail of thumbnails) {
        if (thumbnail.hasAttribute('src')) continue;
        const item = DEEP_SPACE_IMAGES.find(entry => entry.id === thumbnail.dataset.deepSpaceThumbnail);
        thumbnail.src = item.image;
      }
      loadSelected();
      draw();
    },
    reset,
    zoom,
    select,
    setTelescope,
  };
}
