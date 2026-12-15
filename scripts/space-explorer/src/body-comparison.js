import {MOON_RADIUS, SUN_DISTANCE} from './dynamics.js';
import {SOLAR_OBJECTS} from './solar-system.js';
import {GIANT_MOON_TARGETS} from './giant-moon-data.js';
import {bilingualLabel} from './english-annotations.js';
import {mapPreviews} from './textures.js';

// Same radii, periods and orbital distances as the 3D simulation. Only
// heliocentric orbits have meaningful values for the two time comparisons.
const lightSpeedKmS = 299792.458;
const objects = [
  ...SOLAR_OBJECTS.filter(body => !body.kind || body.kind === 'dawn-body'),
  {id:'moon', name:'月球', radiusKm:MOON_RADIUS, color:'#cbd2df'},
  ...GIANT_MOON_TARGETS.filter(body => body.parent).map(body => ({...body, name:body.name.split(' · ')[0]})),
];
const byId = new Map(objects.map(body => [body.id, body]));
const heliocentric = objects.filter(body => body.meanAu > 0);
const defaults = {
  system:['jupiter', 'earth'], 'sun-earth':['sun', 'earth'], 'earth-globe':['earth', 'mars'],
  'earth-moon':['earth', 'moon'], moon:['moon', 'earth'],
  'moons-jupiter':['ganymede', 'moon'], 'moons-saturn':['titan', 'moon'],
};
function initialPair(owner) {
  if (defaults[owner]) return defaults[owner];
  const id = owner.replace(/^(body|moons)-/, '');
  const body = byId.get(id);
  if (body) return [id, body.parent ? 'moon' : 'earth'];
}

const format = (number, digits = 2) => number.toLocaleString('zh-CN', {maximumFractionDigits:digits});
function duration(seconds) {
  const total = Math.round(seconds);
  const hours = Math.floor(total / 3600), minutes = Math.floor(total / 60) % 60;
  return [hours && hours + ' 小时', minutes && minutes + ' 分', total % 60 + ' 秒'].filter(Boolean).join(' ');
}
const metrics = {
  size: {
    name:'直径', en:'Diameter', value:body => body.radiusKm * 2,
    label:n => format(n, 0) + ' km',
    note:'圆面按平均直径同比例绘制，不含行星环。',
    result:(a,b,ratio) => `${a}的直径约是${b}的 <strong>${ratio} 倍</strong>。`,
  },
  period: {
    name:'公转周期', en:'Orbital period', value:body => body.periodDays,
    label:n => format(n) + ' 天',
    note:'圆环记录绕太阳的第一圈，走完即停。中心数字继续累计圈数。',
    result:(a,b,ratio) => `${a}绕太阳一圈时，${b}能绕约 <strong>${ratio} 圈</strong>。`,
  },
  light: {
    name:'光行时间', en:'Light travel time', value:body => body.meanAu * SUN_DISTANCE / lightSpeedKmS,
    label:duration,
    note:'从太阳同时发光，按轨道半长轴估算单程用时。实际距离随轨道位置变化。',
    result:(a,b,ratio,delta) => `阳光先到${b}，约 <strong>${duration(delta)}</strong> 后到${a}。`,
  },
};

export const comparisonMarkup = `
  <details class="body-comparison" id="body-comparison" data-english-skip hidden>
    <summary>天体对比 <span lang="en">Compare</span></summary>
    <div class="compare-metrics" role="group" aria-label="比较项目">
      ${Object.entries(metrics).map(([key, item]) => `<button type="button" data-metric="${key}">${item.name}<span lang="en">${item.en}</span></button>`).join('')}
    </div>
    <div class="compare-pair">
      <select id="compare-a" aria-label="第一个天体"></select>
      <select id="compare-b" aria-label="第二个天体"></select>
    </div>
    <figure class="compare-figure">
      <div id="compare-chart" aria-hidden="true"></div>
      <figcaption id="compare-result" aria-live="polite" aria-atomic="true"></figcaption>
    </figure>
    <div id="compare-time" hidden>
      <button class="action subtle" type="button" id="compare-run">播放对比</button>
      <input id="compare-progress" aria-label="对比进度" type="range" min="0" max="10000" value="0">
      <output id="compare-elapsed" for="compare-progress" aria-live="off"></output>
    </div>
    <p class="compare-note"><span id="compare-note"></span>
      <a id="compare-source" target="_blank" rel="noopener noreferrer">数据来源 ↗</a>
    </p>
  </details>`;

function disk(body, ratio) {
  const texture = body.id === 'earth' ? mapPreviews[0] : body.id === 'moon' ? mapPreviews[3] : null;
  // A reference reticle keeps subpixel disks discoverable without inflating them.
  return `<div class="compare-disk${ratio < .07 ? ' tiny' : ''}">
    <i data-disk="${body.id}" style="--surface:${body.color};--diameter:${ratio * 100}%;${texture ? `background-image:url('${texture}')` : ''}"></i>
  </div>`;
}

function chart(metric, pair, values) {
  const max = Math.max(...values);
  return pair.map((body, i) => {
    const fraction = values[i] / max;
    let drawing;
    if (metric === 'size') drawing = disk(body, fraction);
    if (metric === 'period') drawing = `<svg class="compare-clock" viewBox="0 0 100 100" fill="none">
      <circle cx="50" cy="50" r="39" stroke="#334858" stroke-width="4"/>
      <circle class="orbit-progress" cx="50" cy="50" r="39" pathLength="1" stroke="currentColor"
        stroke-width="4" stroke-linecap="round" transform="rotate(-90 50 50)" stroke-dasharray="1"/>
      <text class="orbit-count" x="50" y="54" fill="currentColor" text-anchor="middle"></text>
      <circle class="orbit-point" cx="50" cy="11" r="5" fill="currentColor"/>
    </svg>`;
    if (metric === 'light') drawing = `<div class="light-track" style="--distance:${fraction * 100}%"><i></i></div>`;
    return `<div class="compare-object"><b>${body.name}</b>${drawing}<span>${metrics[metric].label(values[i])}</span></div>`;
  }).join('');
}

// This short, opt-in demonstration has its own clock. Scrubbing it must never
// change the ephemeris, selected 3D scene, global play state or time multiplier.
export function installComparison(panel) {
  const find = selector => panel.querySelector(selector);
  const selectors = [find('#compare-a'), find('#compare-b')];
  const buttons = [...panel.querySelectorAll('[data-metric]')];
  const plot = find('#compare-chart'), play = find('#compare-run');
  const scrub = find('#compare-progress'), elapsed = find('#compare-elapsed');
  let current, metric, ids, sizePair, values, frame, progress, objectsInPlot;
  function seek(t) {
    progress = t;
    const time = t * Math.max(...values);
    scrub.value = Math.round(t * Number(scrub.max));
    const stamp = metrics[metric].label(time);
    elapsed.textContent = stamp;
    scrub.setAttribute('aria-valuetext', stamp);
    objectsInPlot.forEach(({ring, point, count, pulse}, i) => {
      const part = Math.min(1, time / values[i]);
      if (pulse) pulse.style.width = (100 * part) + '%';
      else {
        count.textContent = format(time / values[i]) + ' 圈';
        ring.setAttribute('stroke-dashoffset', 1 - part);
        point.setAttribute('transform', `rotate(${part * 360} 50 50)`);
      }
    });
  }

  function stop() {
    cancelAnimationFrame(frame);
    frame = null;
    play.textContent = progress === 1 ? '重播对比' : progress > 0 ? '继续对比' : '播放对比';
  }

  play.addEventListener('click', () => {
    if (frame != null) return stop();
    if (progress === 1) seek(0);
    const start = performance.now() - progress * 8000;
    play.textContent = '暂停对比';
    function tick(now) {
      seek(Math.min(1, Math.max(0, (now - start) / 8000)));
      if (progress === 1) stop();
      else frame = requestAnimationFrame(tick);
    }
    frame = requestAnimationFrame(tick);
  });
  scrub.addEventListener('input', () => {
    seek(scrub.valueAsNumber / Number(scrub.max));
    stop();
  });
  panel.addEventListener('toggle', () => { if (!panel.open) stop(); });

  function render() {
    const list = metric === 'size' ? objects : heliocentric;
    const m = metrics[metric];
    panel.dataset.metric = metric;
    for (const button of buttons) button.setAttribute('aria-pressed', String(button.dataset.metric === metric));
    selectors.forEach((select, i) => {
      select.replaceChildren(...list.map(body => {
        const option = new Option(bilingualLabel(body.name), body.id);
        option.disabled = body.id === ids[1 - i];
        return option;
      }));
      select.value = ids[i];
    });
    const pair = ids.map(id => byId.get(id));
    values = pair.map(m.value);
    const [a,b] = values[0] > values[1] ? [0,1] : [1,0];
    plot.innerHTML = chart(metric, pair, values);
    find('#compare-result').innerHTML = `<span class="navigation-sr-only">${pair.map((body,i) => body.name + ' ' + m.label(values[i])).join('，')}。</span>`
      + m.result(pair[a].name, pair[b].name, format(values[a]/values[b]), values[a]-values[b]);
    const unresolved = metric === 'size' && values[b]/values[a] < .07;
    const scope = sizePair ? '本项只比较绕日天体。' : '';
    find('#compare-note').textContent = scope + m.note + (unresolved ? '虚线圈仅标位置。' : '');
    const satellite = pair.some(body => body.parent || body.id === 'moon');
    find('#compare-source').href = pair.find(body => body.kind === 'dawn-body')?.source
      ?? (metric === 'light' ? 'https://ssd.jpl.nasa.gov/planets/approx_pos.html'
        : satellite ? 'https://ssd.jpl.nasa.gov/sats/phys_par/'
        : ids.includes('sun') ? 'https://science.nasa.gov/sun/facts/'
        : 'https://ssd.jpl.nasa.gov/planets/phys_par.html');
    find('#compare-time').hidden = metric === 'size';
    if (metric !== 'size') {
      objectsInPlot = [...plot.children].map(node => ({
        ring:node.querySelector('.orbit-progress'), point:node.querySelector('.orbit-point'),
        count:node.querySelector('.orbit-count'), pulse:node.querySelector('.light-track i'),
      }));
      seek(0);
    }
    stop();
  }

  selectors.forEach((select, i) => select.addEventListener('change', () => {
    ids[i] = select.value;
    render();
  }));
  for (const button of buttons) button.addEventListener('click', () => {
    if (metric === button.dataset.metric) return;
    if (metric === 'size' && ids.some(id => !byId.get(id).meanAu)) sizePair = ids;
    metric = button.dataset.metric;
    if (metric === 'size' && sizePair) {
      ids = sizePair;
      sizePair = null;
    } else if (metric !== 'size') {
      // The Sun and moons cannot be treated as planets on solar orbits.
      ids = ids.map(id => byId.get(id).meanAu > 0 ? id : null);
      for (let i = 0; i < 2; i++) ids[i] ??= ids.includes('earth') ? 'jupiter' : 'earth';
    }
    render();
  });
  return owner => {
    if (current === owner) return;
    current = owner;
    stop();
    const pair = initialPair(owner);
    panel.hidden = !pair;
    if (!pair) return;
    sizePair = null;
    ids = [...pair];
    metric = 'size';
    panel.open = owner === 'system' || owner.startsWith('body-');
    render();
  };
}
