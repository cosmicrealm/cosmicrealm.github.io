import {annotateText, bilingualLabel, installEnglishAnnotations} from './english-annotations.js';
import {L2_DISTANCE, HALO_PERIOD, MOON_PERIOD, HUBBLE_ALTITUDE, HUBBLE_INCLINATION, HUBBLE_PERIOD, HUBBLE_SPEED, MINUTES_PER_DAY, EARTH_RADIUS, distance} from './dynamics.js';
import {PARTS} from './webb.js';
import {HUBBLE_PARTS} from './hubble.js';
import {createClock, formatElapsed, TIME_RANGES, TIME_RATES} from './clock.js';
import {OBSERVERS, OBSERVATION_TARGETS, observationMetrics} from './observe.js';
import {SOLAR_OBJECTS, solarSystemSource} from './solar-system.js';
import {spaceBackdrop, spaceBackdropCredit, spaceBackdropLicense, spaceBackdropSource} from './space-backdrop.js';
import {liveEphemerisAt, toEarthSunFrame, EPHEMERIS_SOURCE, EPHEMERIS_MOON_SOURCE} from './live-ephemeris.js';
import {fetchHubbleElements, hubblePositionAt, hubbleOrbitAt, hubbleSpeedAt, HUBBLE_ELEMENTS_SOURCE} from './live-hubble.js';
import {fetchWebbEphemeris, webbPositionAt, WEBB_EPHEMERIS_SOURCE} from './live-webb.js';
import {geocentricPositions} from './orbit-positions.js';
import {createView} from './view.js';
import {viewerMarkup, panelMarkup, galleryStyles, createDeepSpaceGallery} from './deep-space-gallery.js';
import {DEEP_SPACE_IMAGES} from './deep-space-data.js';
import {controlPanelStyles, navigationMarkup, installControlPanel} from './control-panel.js';
import {comparisonMarkup, installComparison} from './body-comparison.js';
import {contextKnowledgeMarkup, contextKnowledgeStyles, updateContextKnowledge} from './context-knowledge.js';
import {LOCAL_SKY_MARKERS} from './local-sky.js';
import {SKY_SOURCES} from './local-sky-data.js';
import {STAR_CATALOG_LICENSE} from './local-sky-stars.js';
import {locatePublicIp, IP_LOCATION_SOURCE, IP_LOCATION_SOURCE_URL} from './ip-location.js';
import {DIRECT_LOCATIONS, LOCATION_GROUPS, OBJECT_VIEWS, locations, canonicalLocation, resolveLocation} from './navigation.js';
import {installStarField} from './scenery.js';
import {ASTRO_LESSONS, LAGRANGE_POINTS, EARTH_SPEED_PRESETS, EARTH_SURFACE_SPEEDS, earthLaunchMetrics, earthLaunchPreset} from './astro-lessons.js';
import {SOLAR_ESCAPE_INFO, solarEscapeAt} from './solar-escape-dynamics.js';
import {GIANT_MOON_TARGETS, GIANT_MOON_MARKERS, GIANT_MOON_SOURCES} from './giant-moons.js';
import {SOLAR_COMPANION_MARKERS} from './solar-companions.js';
import {SOLAR_WEATHER_MARKERS, SOLAR_WEATHER_SOURCES, SOLAR_WEATHER_EVENTS, solarWeatherFrame} from './solar-weather.js';
import {ECLIPSE_MARKERS, ECLIPSE_SOURCE, ECLIPSE_PRESETS, ECLIPSE_DISTANCE_RANGE, eclipseMetrics} from './eclipse-lab.js';
import {MISSION_TARGETS, MISSION_MARKERS, MISSION_SOURCES, missionAt, missionEvents} from './mission-replay.js';
import {KUIPER_TARGETS, KUIPER_MARKERS} from './kuiper-belt.js';
import {EXPEDITION_TARGETS, EXPEDITION_MARKERS, expeditionAt} from './planet-missions.js';
import {SOLAR_OBSERVATIONS} from './solar-observations.js';
import {ALPHA_ORBIT_WINDOWS, alphaCentauriAt, NEIGHBORHOOD_TARGETS, NEIGHBORHOOD_MARKERS, NEIGHBORHOOD_SOURCES} from './neighborhood.js';

const escapeLesson = {
  title: '从地球出发的两条轨迹',
  description: '两个探测器从地表同一点同时出发。先看它们逃离地球，再比较绕太阳的闭合轨道和向外继续延伸的开放轨道。',
  source: 'https://science.nasa.gov/learn/basics-of-space-flight/chapter14-1/',
};
const skyDirections = [
  ['北', 0, 16], ['东', 90, 16], ['南', 180, 16], ['西', 270, 16], ['天顶', 0, 89.9],
];
const defaultSkyPlace = {lat: 39.9042, lon: 116.4074, name: '北京', timezone: 'Asia/Shanghai', type: 'example'};
const overviewTargets = new Map(SOLAR_COMPANION_MARKERS.map(({id, focus}) => [id, focus]));
const orbitGuideMarkers = ['ecliptic-plane', 'ecliptic-pole', 'ecliptic-mercury'];
const escapeSnapshots = {
  launch: 0,
  departure: SOLAR_ESCAPE_INFO.phaseBoundaryProgress,
  lap: SOLAR_ESCAPE_INFO.secondOrbit.firstLapProgress,
  outer: SOLAR_ESCAPE_INFO.edgeProgress,
};

document.documentElement.lang = 'zh-CN';
document.title = '太空探索 · 三维天文实验室';
document.getElementById('app').innerHTML = `
<style>${galleryStyles}
${controlPanelStyles}
${contextKnowledgeStyles}</style>
<main class="shell">
  <header class="masthead">
    <div class="brand">
      <svg viewBox="0 0 44 38" aria-hidden="true" fill="none">
        <circle cx="22" cy="19" r="12" stroke="#7cdfdf" stroke-width="1.6"/>
        <ellipse cx="22" cy="19" rx="22" ry="6" transform="rotate(-31 22 19)" stroke="#eac182" stroke-width="1.4"/>
        <circle cx="40" cy="7" r="2.4" fill="#ffda98"/>
      </svg>
      <h1>太空探索</h1>
      <span lang="en">Space Explorer</span>
    </div>
    <a class="site-return" href="/projects/" aria-label="返回网站项目列表">← 全部项目</a>
  </header>
  <div class="global-toolbar-home" id="global-toolbar-home">
    <div class="masthead-actions global-toolbar" id="global-toolbar" aria-label="全局导航与时间控制">
      ${navigationMarkup(LOCATION_GROUPS, DIRECT_LOCATIONS)}
      <div class="global-simulation-controls" aria-label="比例与时间">
        <div class="subviews focus-scale" id="focus-scale" aria-label="空间比例">
          <button class="action subtle" type="button" data-scale="real" aria-pressed="false">真实比例</button>
          <button class="action subtle" type="button" data-scale="illustrated" aria-pressed="true">演示比例</button>
        </div>
      <label class="global-rate" id="global-rate"><span>时间倍率</span>
        <select id="speed" aria-label="模拟时间倍率">${TIME_RATES.map(({rate,label})=>`<option value="${rate}">${label}</option>`).join('')}</select>
        <select id="experiment-rate" aria-label="实验回放倍率" hidden>${[.25,.5,1,2,4].map(rate=>`<option value="${rate}" ${rate===1?'selected':''}>${rate}× 回放</option>`).join('')}</select>
        <select id="inactive-rate" aria-label="当前场景时间状态" disabled hidden><option>此场景不播放</option></select>
      </label>
      <label class="speed"><span>范围</span><select id="clock-range">
        ${TIME_RANGES.map(({id, label}) => `<option value="${id}">${label}</option>`).join('')}
      </select></label>
        <button class="action" id="play" type="button">暂停</button>
        <button type="button" class="action subtle" id="sync-now" aria-describedby="sync-announcement">同步到现在</button>
      </div>
    </div>
  </div>

  <div class="workspace">
    <section class="stage" tabindex="-1" data-scene="orbit" aria-label="太阳系三维画布">
      <canvas id="webgl" aria-label="可旋转与缩放的三维模型"></canvas>
      ${viewerMarkup}
      <div class="stage-status" id="stage-status" role="status">正在加载三维模型与地图…</div>
      <div class="model-loading" id="model-loading" role="status" hidden>
        <span id="model-loading-message"></span>
        <button class="action subtle" id="model-retry" type="button" hidden>重试加载</button>
      </div>
      <div class="stage-top">
        <div class="stage-location">
          <button type="button" class="action glass" id="focus-back" aria-label="返回上一级" hidden>←</button>
          <span class="stage-name" id="stage-name">太阳系总览</span>
        </div>
        <div class="stage-actions">
          <button type="button" class="action glass" id="reset-view">重置视角</button>
          <button type="button" class="action glass" id="immersive" title="隐藏控制和标注，环绕天体。轻点画面恢复" aria-label="进入沉浸模式，轻点画面恢复控制" hidden>
            <svg width="15" height="15" viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true">
              <circle cx="10" cy="10" r="4.5"/><ellipse cx="10" cy="10" rx="9.5" ry="3" transform="rotate(-32 10 10)"/>
            </svg>沉浸
          </button>
          <button type="button" class="action glass" id="fullscreen-controls" aria-controls="fullscreen-panel" aria-expanded="false" hidden>控制面板</button>
          <button type="button" class="action glass" id="fullscreen" aria-pressed="false">全屏</button>
        </div>
      </div>
      <details id="canvas-fact" class="canvas-fact" hidden>
        <summary><strong id="canvas-fact-title"></strong></summary>
        <span id="canvas-fact-text"></span>
      </details>
      <div class="scene-film" id="solar-film" hidden>
        <video id="solar-video" muted playsinline preload="auto" aria-label="太阳观测回放"></video>
        <p id="solar-video-error" role="status" hidden>回放暂时无法解码，可切回教学模拟。</p>
      </div>
      <section class="escape-transport discovery-transport" id="discovery-transport" aria-label="场景时间轴" hidden>
        <label for="discovery-progress"><strong id="discovery-phase"></strong><output id="discovery-time" aria-live="off"></output></label>
        <input id="discovery-progress" type="range" min="0" max="1000" step="1" value="0">
        <div class="discovery-jumps" id="discovery-jumps"></div>
      </section>
      <section class="escape-transport" id="escape-transport" aria-label="第二、第三宇宙速度实验时间轴" hidden>
        <label for="escape-progress"><strong id="escape-phase-label">离开地球</strong><output id="escape-elapsed" aria-live="off"></output></label>
        <input id="escape-progress" type="range" min="0" max="1000" step="1" value="0">
        <div class="escape-key"><span class="escape-bound">二速 · 绕日</span><span class="escape-unbound">三速 · 逃离太阳</span></div>
      </section>
      <section class="fullscreen-panel" id="fullscreen-panel" aria-labelledby="fullscreen-panel-title" hidden>
        <header class="fullscreen-panel-header">
          <h2 id="fullscreen-panel-title">全屏控制</h2>
          <button type="button" class="action subtle" id="close-fullscreen-panel">收起</button>
        </header>
        <div class="fullscreen-panel-body" id="fullscreen-panel-body"></div>
      </section>
      <div class="position-marker part-marker" id="part-marker" hidden></div>
      <button type="button" class="position-marker focus-marker" data-marker="sun" data-focus="body-sun" style="--marker-color:#ffda95" hidden>太阳</button>
      <button type="button" class="position-marker focus-marker" data-marker="earth" data-focus="earth-globe" style="--marker-color:#7ad4fc" hidden>地球</button>
      <button type="button" class="position-marker focus-marker" data-marker="moon" data-focus="moon" style="--marker-color:#bacbdc" hidden>月球</button>
      <button type="button" class="position-marker focus-marker" data-marker="l1" data-focus="lagrange-l1" style="--marker-color:#7ecbe3" hidden>L1</button>
      <button type="button" class="position-marker focus-marker" data-marker="l2" data-focus="lagrange-l2" style="--marker-color:#b0a3ca" hidden>L2</button>
      <button type="button" class="position-marker focus-marker" data-marker="hubble" data-focus="hubble" style="--marker-color:#8eafff" hidden>哈勃</button>
      <button type="button" class="position-marker focus-marker" data-marker="webb" data-focus="webb" style="--marker-color:#f5cd87" hidden>韦布</button>
      ${SOLAR_OBJECTS.map(({id, name}) =>
        `<button type="button" class="position-marker focus-marker solar-marker" data-solar-marker="${id}" data-focus="body-${id}" hidden>${name}</button>`).join('')}
      ${SOLAR_COMPANION_MARKERS.map(({id, name, color, focus}) =>
        `<button type="button" class="position-marker focus-marker solar-marker" data-solar-marker="${id}" data-focus="${focus}" style="--marker-color:${color}" hidden>${name}</button>`).join('')}
      ${orbitGuideMarkers.map(id => `<span class="position-marker solar-marker" data-solar-marker="${id}" hidden></span>`).join('')}
      ${GIANT_MOON_MARKERS.map(({id, name, color}) =>
        `<button type="button" class="position-marker focus-marker" data-giant-marker="${id}" data-focus="moons-${id}" style="--marker-color:${color}" hidden>${name}</button>`).join('')}
      ${SOLAR_WEATHER_MARKERS.map(({id, name, color}) =>
        `<span class="position-marker" data-weather-marker="${id}" style="--marker-color:${color}" hidden>${name}</span>`).join('')}
      ${NEIGHBORHOOD_MARKERS.map(({id, name, color, interactive = true}) => interactive
        ? `<button type="button" class="position-marker focus-marker" data-neighborhood-marker="${id}" style="--marker-color:${color}" hidden>${name}</button>`
        : `<span class="position-marker" data-neighborhood-marker="${id}" style="--marker-color:${color}" hidden>${name}</span>`).join('')}
      ${['sun', 'earth', 'l1', 'l2', 'l3', 'l4', 'l5', 'webb'].map(id =>
        `<button type="button" class="position-marker focus-marker" data-lesson-marker="${id}" hidden></button>`).join('')}
      ${['launch', 'object', 'second', 'third', 'neptune'].map(id =>
        `<span class="position-marker" data-lesson-marker="${id}" hidden></span>`).join('')}
      ${MISSION_MARKERS.map(({id, name, color}) =>
        `<span class="position-marker" data-mission-marker="${id}" style="--marker-color:${color}" hidden>${name}</span>`).join('')}
      ${KUIPER_MARKERS.map(({id,name,color,target}) => `<button type="button" class="position-marker focus-marker" data-kuiper-marker="${id}" ${target ? `data-focus="kuiper-${target}"` : 'disabled'} style="--marker-color:${color}" hidden>${name}</button>`).join('')}
      ${EXPEDITION_MARKERS.map(({id,name,color}) => `<span class="position-marker" data-expedition-marker="${id}" style="--marker-color:${color}" hidden>${name}</span>`).join('')}
      ${ECLIPSE_MARKERS.map(({id, name, color}) =>
        `<span class="position-marker" data-eclipse-marker="${id}" style="--marker-color:${color}" hidden>${name}</span>`).join('')}
      ${LOCAL_SKY_MARKERS.map(({id, name, color}) =>
        `<span class="position-marker sky-marker" data-sky-marker="${id}" style="--marker-color:${color}" hidden>${name}</span>`).join('')}
      <div class="stage-bottom">
        <div class="stage-guidance">
          <output class="sync-chip" id="sync-chip" hidden aria-live="off"></output>
          <span id="scale-hint" data-english-skip hidden></span>
          <span class="drag-help" id="drag-help">拖动旋转 · 滚动缩放 · 点击部件</span>
          <a class="backdrop-credit" href="${spaceBackdropSource}" target="_blank" rel="noopener noreferrer">银河 · ${spaceBackdropCredit}</a>
        </div>
        <span class="scale-bar" id="scale-bar" hidden></span>
        <div class="canvas-actions" aria-label="画布操作">
          <button type="button" class="action glass" id="sky-locate" aria-describedby="sky-ip-note" hidden>IP 定位</button>
          <button type="button" class="action glass" id="sky-photo" disabled hidden>拍照</button>
          <select id="markers" aria-label="画布标注" hidden>
            <option value="bilingual">双语标注</option>
            <option value="zh">中文标注</option>
            <option value="off">隐藏标注</option>
          </select>
          <button type="button" class="action glass" id="canvas-pan" aria-pressed="false">平移</button>
          <button type="button" class="action glass" id="canvas-zoom-out" aria-label="缩小">−</button>
          <button type="button" class="action glass" id="canvas-zoom-in" aria-label="放大">＋</button>
          <button type="button" class="action glass" id="canvas-assembly" hidden>拆解</button>
        </div>
      </div>
      <section class="sky-overlay" id="sky-overlay" aria-label="观测地点与朝向" hidden>
        <div class="sky-overlay-meta"><strong id="sky-place"></strong><time id="sky-time"></time></div>
        <span id="sky-view-angle"></span>
      </section>
      <div class="sky-directions" id="sky-directions" aria-label="转向" hidden>
        ${skyDirections.map(([label, azimuth, altitude]) =>
          `<button class="action glass" type="button" data-sky-azimuth="${azimuth}" data-sky-altitude="${altitude}" aria-label="朝${label}">${label}</button>`).join('')}
      </div>
      <dialog id="sky-photo-dialog" class="sky-photo-dialog" aria-labelledby="sky-photo-title">
        <div class="panel-head"><h2 id="sky-photo-title">天空快照</h2><button class="action subtle" id="sky-photo-close" type="button">关闭</button></div>
        <img id="sky-image" alt="按地点和时刻模拟的天空快照">
        <div class="sky-photo-footer"><span id="sky-photo-caption"></span><a class="action" id="sky-download" download="天空快照.png">保存 PNG</a></div>
      </dialog>
      <div class="sync-announcement" id="sync-announcement" role="status" aria-live="polite" hidden></div>
    </section>

    <aside class="inspector control-panel" aria-label="当前对象的控制与知识">
      <section id="object-views" aria-label="当前对象的视图" hidden></section>
      ${contextKnowledgeMarkup}
      ${comparisonMarkup}
      <section class="sync-info" id="sync-info" aria-label="当前时间与数据来源" hidden>
        <div class="panel-head"><h2>当前时刻</h2><button type="button" class="action subtle" id="sync-revert">恢复教学状态</button></div>
        <time id="sync-time"></time>
        <p class="note" id="sync-scope"></p>
        <p class="note" id="sync-hubble-status"></p>
        <p class="note" id="sync-webb-status"></p>
        <p class="note">彗星和各行星的卫星继续使用教学轨道。历史任务和实拍使用各自的记录时间。</p>
        <a class="source-link scene-source" href="${EPHEMERIS_SOURCE}" target="_blank" rel="noopener noreferrer">JPL 行星近似星历</a>
        <a class="source-link scene-source" href="${EPHEMERIS_MOON_SOURCE}" target="_blank" rel="noopener noreferrer">月球计算来源</a>
        <a class="source-link scene-source" href="${HUBBLE_ELEMENTS_SOURCE}" target="_blank" rel="noopener noreferrer">CelesTrak 哈勃轨道根数</a>
        <a class="source-link scene-source" href="${WEBB_EPHEMERIS_SOURCE}" target="_blank" rel="noopener noreferrer">Miriade 韦布公开星历</a>
      </section>
      <section data-panel="parts" hidden>
        <div class="panel-head">
          <h2>结构与光照</h2>
          <span class="state" id="assembly">已组装</span>
        </div>
        <dl class="readouts">
          <div><dt>主镜直径</dt><dd>6.5<small>m</small></dd></div>
          <div><dt>遮阳罩长度</dt><dd>21.2<small>m</small></dd></div>
        </dl>
        <div class="switch-row">
          <label for="body-view">视角</label>
          <select id="body-view"><option value="front">冷端正面</option><option value="back">背板侧</option><option value="hot">热端底部</option></select>
          <label for="light">光照</label>
          <select id="light"><option value="studio">演示布光</option><option value="sun">太阳直射</option></select>
        </div>
        <div class="field">
          <label for="explode">拆解程度 <output id="explode-value" for="explode">0%</output></label>
          <input id="explode" type="range" min="0" max="100" step="1" value="0">
        </div>
        <div class="toolbar">
          <button class="action" id="expand" type="button">全部展开</button>
          <button class="action subtle" id="assemble" type="button">重新组装</button>
          <button class="action subtle" id="isolate" type="button" aria-pressed="false" disabled>仅看选中</button>
        </div>
        <div class="parts-list" aria-label="可拆解部件">
          ${Object.entries(PARTS).map(([id, part]) =>
            `<button type="button" data-part="${id}" aria-pressed="false"><i style="--part-color:${part.color}"></i>${part.title}</button>`).join('')}
        </div>
        <div class="detail">
          <div class="panel-head detail-head">
            <h3 id="part-title">选择一个部件</h3>
            <select id="layer" aria-label="选择遮阳罩层" hidden>
              <option value="all">全部五层</option>
              ${[1,2,3,4,5].map(i => `<option value="${i}">第 ${i} 层</option>`).join('')}
            </select>
          </div>
          <p class="note" id="part-description">拖动模型观察反光，或从列表选中部件。展开后可看到遮阳罩层间和热端舱内结构。</p>
        </div>
      </section>

      <section data-panel="hubble" hidden>
        <div class="panel-head"><h2>哈勃结构与光照</h2><span class="state" id="hubble-assembly">已组装</span></div>
        <dl class="readouts">
          <div><dt>镜筒长度</dt><dd>13.2<small>m</small></dd></div>
          <div><dt>主镜直径</dt><dd>2.4<small>m</small></dd></div>

        </dl>
        <div class="switch-row">
          <label for="hubble-view">视角</label>
          <select id="hubble-view"><option value="overall">外观全景</option><option value="tube">镜筒前端</option></select>
          <label for="hubble-light">光照</label>
          <select id="hubble-light"><option value="studio">演示布光</option><option value="sun">太阳直射</option></select>
        </div>
        <div class="field">
          <label for="hubble-explode">拆解程度 <output id="hubble-explode-value" for="hubble-explode">0%</output></label>
          <input id="hubble-explode" type="range" min="0" max="100" step="1" value="0">
        </div>
        <div class="toolbar">
          <button class="action" id="hubble-expand" type="button">全部展开</button>
          <button class="action subtle" id="hubble-assemble" type="button">重新组装</button>
          <button class="action subtle" id="hubble-isolate" type="button" aria-pressed="false" disabled>仅看选中</button>
        </div>
        <div class="parts-list" aria-label="哈勃部件">
          ${Object.entries(HUBBLE_PARTS).map(([id, part]) =>
            `<button type="button" data-hubble-part="${id}" aria-pressed="false"><i style="--part-color:${part.color}"></i>${part.title}</button>`).join('')}
        </div>
        <div class="detail">
          <div class="panel-head detail-head"><h3 id="hubble-part-title">选择一个部件</h3></div>
          <p class="note" id="hubble-part-description">拉开镜筒可以看到主镜、次镜和科学仪器。外观使用 NASA 模型，舱内是按公开结构图重建的教学示意。</p>
        </div>
      </section>

      <section data-panel="orbit">
        <div class="panel-head"><h2 id="orbit-title">太阳系总览</h2><span class="state" id="scale-status">演示比例</span></div>
        <dl class="readouts orbit-readouts" id="deep-readouts">
          <div><dt>地球到 L2</dt><dd>150<small>万 km</small></dd></div>
          <div><dt>韦布到地球</dt><dd><span id="webb-distance"></span><small>万 km</small></dd></div>
          <div><dt>月球到地球</dt><dd><span id="moon-distance"></span><small>万 km</small></dd></div>
          <div><dt>韦布到 L2</dt><dd><span id="halo-distance"></span><small>万 km</small></dd></div>
        </dl>
        <dl class="readouts orbit-readouts" id="low-readouts" hidden>
          <div><dt>哈勃离地高度</dt><dd><span id="hubble-altitude">${HUBBLE_ALTITUDE}</span><small>km</small></dd></div>
          <div><dt>绕行速度</dt><dd><span id="hubble-speed">${HUBBLE_SPEED.toFixed(2)}</span><small>km/s</small></dd></div>
          <div><dt>轨道倾角</dt><dd><span id="hubble-inclination">${HUBBLE_INCLINATION}</span><small>°</small></dd></div>
          <div><dt>绕地一圈</dt><dd><span id="hubble-period">${(HUBBLE_PERIOD * MINUTES_PER_DAY).toFixed(1)}</span><small>min</small></dd></div>
        </dl>
        <dl class="readouts" id="solar-readouts" hidden>
          <div><dt>日地平均距离</dt><dd>1.496<small>亿 km</small></dd></div>
          <div><dt>阳光到地球</dt><dd class="compact-value">8 分 19 秒</dd></div>
          <div><dt>太阳直径</dt><dd>139.1<small>万 km</small></dd></div>
          <div><dt>地球直径</dt><dd>12,742<small>km</small></dd></div>
          <div><dt>月球直径</dt><dd>3,475<small>km</small></dd></div>
        </dl>
        <p class="note object-note" id="solar-planet-info" hidden></p>
        <a class="source-link" id="solar-object-source" target="_blank" rel="noopener noreferrer" hidden>资料来源</a>
        <p class="note object-note" id="neighborhood-info" hidden></p>
        <div class="legend" id="orbit-legend">
          <span id="key-webb"><i style="--key:#ecc17a"></i>韦布 · 约 168 天</span>
          <span id="key-moon"><i style="--key:#72cbd6"></i>月球 · 约 27.3 天</span>
          <span><i style="--key:#8eafff"></i>哈勃 · 约 95 分钟</span>
        </div>
        <div id="ecliptic-controls" hidden>
          <label class="single-control" for="ecliptic-camera"><span>查看轨道面</span><select id="ecliptic-camera">
            <option value="oblique">斜视全景</option><option value="edge">内行星侧视</option><option value="pole">黄道北极俯视</option>
          </select></label>
          <p class="note">黄道面是地球绕太阳公转的轨道平面。沿这个平面侧看，可以看到水星轨道倾斜约 7°，月球的轨道也和黄道面相交。地球赤道面与黄道面约成 23.4°，这个倾角和四季有关。</p>
          <a class="source-link" href="https://ssd.jpl.nasa.gov/planets/approx_pos.html" target="_blank" rel="noopener noreferrer">JPL 行星轨道参数</a>
        </div>
        <div id="giant-moon-controls" hidden>
          <dl class="readouts" id="giant-moon-readouts" hidden>
            <div><dt>公转周期</dt><dd><span id="giant-moon-period"></span><small>天</small></dd></div>
            <div><dt>轨道半长轴</dt><dd><span id="giant-moon-distance"></span><small>km</small></dd></div>
          </dl>
          <p class="note" id="giant-moon-description"></p>
          <a id="giant-moon-source" class="source-link" target="_blank" rel="noopener noreferrer">参考资料</a>
        </div>
        <div id="solar-weather-controls" hidden>
          <div class="subviews" aria-label="太阳内容来源">
            <button class="action subtle" type="button" data-solar-mode="simulation" aria-pressed="true">教学模拟</button>
            <button class="action subtle" type="button" data-solar-mode="observation" aria-pressed="false">NASA 实拍</button>
          </div>
          <div id="solar-sim-options">
          <label class="single-control" for="solar-event"><span>观察过程</span><select id="solar-event">
            <option value="all">太阳活动总览</option><option value="spots">跟踪黑子</option><option value="flare">观看耀斑</option><option value="wind">跟随太阳风</option>
          </select></label>
          <div class="sun-weather-options" aria-label="太阳活动图层">
            <label class="toggle"><input id="sun-weather-spots" type="checkbox" checked>太阳黑子</label>
            <label class="toggle"><input id="sun-weather-flares" type="checkbox" checked>耀斑</label>
            <label class="toggle"><input id="sun-weather-wind" type="checkbox" checked>太阳风</label>
          </div>
          <p class="note experiment-reading" id="solar-measure" hidden></p>
          <p class="note">黑子是光球上较暗、较冷的区域。耀斑是磁场能量突然释放带来的强烈辐射，常见于活动区。太阳风是日冕向外流出的带电粒子。颜色、粒子与活动节奏经过示意处理。</p>
          ${SOLAR_WEATHER_SOURCES.map(({title, href}) => `<a class="source-link scene-source" href="${href}" target="_blank" rel="noopener noreferrer">${title}</a>`).join('')}
          </div>
          <div id="solar-observation-options" hidden>
            <label class="single-control" for="solar-record"><span>实拍片段</span><select id="solar-record">
              ${SOLAR_OBSERVATIONS.map(({id, name}) => `<option value="${id}">${name}</option>`).join('')}
            </select></label>
            <p class="note" id="solar-record-details"></p>
            <a class="source-link" id="solar-record-source" target="_blank" rel="noopener noreferrer">查看 NASA 原始资料</a>
          </div>
        </div>
        <div class="alpha-controls" id="alpha-controls" hidden>
          <dl class="readouts">
            <div><dt>A、B 之间</dt><dd><span id="alpha-binary-separation"></span><small>AU</small></dd></div>
            <div><dt>比邻星 C 到 A、B 质心</dt><dd><span id="alpha-proxima-separation"></span><small>AU</small></dd></div>
          </dl>
          <p class="note">A、B 约 80 年转一圈，外轨约 55 万年。两种回放共用模拟时钟。外轨一圈期间双星约转 6,900 圈，画面按帧显示位置。点「播放双星一圈」可看清内轨运动。</p>
        </div>
        <p class="note" id="scale-note"></p>
        <p class="note" id="orbit-note"></p>

      </section>

      ${panelMarkup}

      <section data-panel="sky" hidden>
        <div class="panel-head"><h2>观测地点</h2><span class="state" id="sky-location-type"></span></div>
        <p class="note" id="sky-location-status" role="status"></p>
        <form class="earth-coordinates" id="sky-coordinates">
          <label>纬度<input id="sky-latitude" type="number" step="any" min="-90" max="90" required></label>
          <label>经度<input id="sky-longitude" type="number" step="any" min="-180" max="180" required></label>
          <button class="action subtle" type="submit">设为观测点</button>
        </form>
        <p class="note" id="sky-ip-note">点「IP 定位」时，浏览器会向 ${IP_LOCATION_SOURCE} 查询公网出口位置。VPN、代理和移动网络可能让定位城市与实际地点不同。经纬度可以离线手填。</p>
        <p class="note" id="sky-conditions"></p>
        <p class="note">天空按近似星历绘制。实际能见度受云层、光污染、地形和建筑影响。</p>
        <a class="source-link scene-source" href="${EPHEMERIS_SOURCE}" target="_blank" rel="noopener noreferrer">JPL 行星近似星历</a>
        <a class="source-link scene-source" href="${SKY_SOURCES.stars}" target="_blank" rel="noopener noreferrer">恒星星表</a>
        <a class="source-link scene-source" href="${IP_LOCATION_SOURCE_URL}" target="_blank" rel="noopener noreferrer">公网 IP 定位来源</a>
        <details class="sky-catalog-license"><summary>星表许可</summary><pre id="sky-catalog-license"></pre></details>
      </section>

      <section data-panel="earth" hidden>
        <div class="panel-head"><h2 id="atlas-heading">地球影像</h2><span class="state" id="atlas-source">4096 × 2048</span></div>
        <div id="earth-controls">
        <dl class="readouts">
          <div><dt>地球平均直径</dt><dd>12,742<small>km</small></dd></div>
          <div><dt>月球直径</dt><dd>3,475<small>km</small></dd></div>
        </dl>
        <div class="field light-field">
          <label for="longitude">太阳直射经度 <output id="longitude-output" for="longitude">73° E</output></label>
          <input id="longitude" type="range" min="-180" max="180" value="73">
        </div>
        <label class="toggle"><input id="clouds" type="checkbox" checked>显示云层</label>
        <label class="toggle"><input id="grid" type="checkbox">显示经纬网</label>
        <p class="note">地表使用 NASA Blue Marble 地形底图。拖动太阳经度，比较海洋反光、昼夜交界和夜间城市灯光。</p>
        </div>
        <div id="moon-controls" hidden>
          <div class="subviews" aria-label="月面预设角度">
            <button class="action subtle" type="button" data-moon-view="near" aria-pressed="true">正面</button>
            <button class="action subtle" type="button" data-moon-view="far" aria-pressed="false">背面</button>
            <button class="action subtle" type="button" data-moon-view="south" aria-pressed="false">南极</button>
          </div>
          <dl class="readouts">
            <div><dt>月球直径</dt><dd>3,475<small>km</small></dd></div>
            <div><dt>月面高程图</dt><dd class="compact-value">2,048 × 1,024</dd></div>
          </dl>
          <div class="field light-field">
            <label for="moon-sun">太阳照射经度 <output id="moon-sun-output" for="moon-sun">63° W</output></label>
            <input id="moon-sun" type="range" min="-180" max="180" value="-63">
          </div>
          <label class="toggle"><input id="moon-relief" type="checkbox" checked>显示真实地形起伏</label>
          <p class="note" id="moon-note"></p>
          <p class="note">拖动太阳方向，观察低角度光线照出的坑壁和山脊。</p>
        </div>
      </section>

      <section data-panel="observe" hidden>
        <div class="panel-head"><h2 id="observation-origin">观测天体</h2><span class="state" id="observation-status">位置视角</span></div>
        <div class="observation-selects">
          <label for="target">目标<select id="target"></select></label>
        </div>
        <label class="single-control" for="observation-fov"><span>视场</span><select id="observation-fov">
          <option value="fit">适配目标</option><option value="50">50°</option><option value="10">10°</option><option value="2">2°</option><option value=".25">15 角分</option><option value=".05">3 角分</option><option value=".01">36 角秒</option><option value=".001">3.6 角秒</option>
        </select></label>
        <dl class="readouts observation-readouts">
          <div><dt>距目标</dt><dd id="observation-distance"></dd></div>
          <div><dt id="observation-angle-label">视直径</dt><dd id="observation-angle"></dd></div>
          <div><dt>当前视场</dt><dd id="observation-field"></dd></div>
        </dl>
        <p class="note" id="observation-description"></p>
        <p class="note observation-caution" id="observation-caution" hidden></p>
        <a class="source-link" id="observation-source" target="_blank" rel="noopener noreferrer" hidden></a>
        <a class="source-link" id="observation-pointing-source" target="_blank" rel="noopener noreferrer" hidden>STScI · 望远镜指向限制</a>
      </section>
      <section data-panel="lesson" hidden>
        <div class="panel-head"><h2 id="lesson-title"></h2><span class="state">天文基础</span></div>
        <p class="note lesson-intro" id="lesson-description"></p>
        <div id="lagrange-controls">
          <label class="single-control" for="lagrange-point"><span>定位拉格朗日点</span><select id="lagrange-point">
            <option value="all">全部五点</option>
            ${LAGRANGE_POINTS.map(({id, name}) => `<option value="${id}">${name}</option>`).join('')}
          </select></label>
          <p class="note" id="lagrange-note"></p>
          <p class="note" id="lagrange-stability" hidden></p>
        </div>
        <div id="launch-controls" hidden>
          <dl class="readouts">
            <div><dt>这里的圆轨道速度</dt><dd><span id="launch-circular"></span><small>km/s</small></dd></div>
            <div><dt>这里的逃逸速度</dt><dd><span id="launch-escape"></span><small>km/s</small></dd></div>
          </dl>
          <div class="field">
            <label for="launch-altitude">出发高度 <output id="launch-altitude-value" for="launch-altitude"></output></label>
            <input id="launch-altitude" type="range" min="100" max="2500" step="50" value="400">
          </div>
          <div class="field">
            <label for="launch-speed">沿切线的初速度 <output id="launch-speed-value" for="launch-speed"></output></label>
            <input id="launch-speed" type="range" min="0.1" max="16" step="0.01" value="7.67">
          </div>
          <div class="subviews" aria-label="轨迹预设">
            ${EARTH_SPEED_PRESETS.map(({id, name}) => `<button type="button" class="action subtle" data-speed-preset="${id}" aria-pressed="false">${name}</button>`).join('')}
          </div>
          <div class="field">
            <label for="launch-progress">轨迹进度 <output id="launch-progress-value" for="launch-progress">0%</output></label>
            <input id="launch-progress" type="range" min="0" max="1000" step="1" value="0">
          </div>
          <p class="note"><strong id="launch-kind"></strong> <span id="launch-note"></span></p>
          <p class="note">圆轨道需要让引力刚好提供转弯所需的向心加速度，所以速度为 √(GM/r)。逃逸速度是它的 √2 倍。r 从地球中心量起。</p>
          <p class="note">理想地表参考值：第一宇宙速度约 ${EARTH_SURFACE_SPEEDS.circular.toFixed(1)} km/s，第二约 ${EARTH_SURFACE_SPEEDS.escape.toFixed(1)} km/s。从地球出发逃离太阳系的第三宇宙速度约 ${EARTH_SURFACE_SPEEDS.solar.toFixed(1)} km/s，取顺着地球公转方向加速的理想情形。</p>
          <p class="note">轨迹实验采用球形地球，只计算地球引力，忽略空气阻力和自转。</p>
        </div>
        <div id="escape-comparison-controls" hidden>
          <div class="readouts escape-readouts">
            <div class="escape-bound"><strong>第二宇宙速度</strong><p>${SOLAR_ESCAPE_INFO.secondSpeedKmS.toFixed(2)} <small>km/s</small></p><span id="escape-second-status"></span></div>
            <div class="escape-unbound"><strong>第三宇宙速度 · 模拟</strong><p>${SOLAR_ESCAPE_INFO.thirdSpeedKmS.toFixed(2)} <small>km/s</small></p><span id="escape-third-status"></span></div>
          </div>
          <label class="single-control" for="escape-camera"><span>跟踪范围</span><select id="escape-camera">
            <option value="auto">随飞行自动拉远</option><option value="earth">地球出发近景</option>
            <option value="solar">绕太阳全景</option><option value="outer">外太阳系</option>
          </select></label>
          <div class="subviews escape-checkpoints" aria-label="实验关键时刻">
            <button type="button" class="action subtle" data-escape-jump="launch">起点</button>
            <button type="button" class="action subtle" data-escape-jump="departure">离开地球</button>
            <button type="button" class="action subtle" data-escape-jump="lap">绕日一圈</button>
            <button type="button" class="action subtle" data-escape-jump="outer">越过海王星</button>
          </div>
          <p class="note">初速度都以地球为参照。地球本身以约 ${SOLAR_ESCAPE_INFO.earthOrbitalSpeedKmS.toFixed(1)} km/s 绕日。沿公转方向再获得约 ${SOLAR_ESCAPE_INFO.excessSpeedKmS.toFixed(1)} km/s 的剩余速度，才达到太阳的逃逸门槛。</p>
          <p class="note">理想地表三速约 ${SOLAR_ESCAPE_INFO.thirdReferenceSpeedKmS.toFixed(1)} km/s。实验略作调整，使地球影响范围内外的位置和速度连续。时间轴先慢后快，显示实际模拟时间。</p>
        </div>
        <div id="eclipse-controls" hidden>
          <label class="single-control" for="eclipse-preset"><span>比较食相</span><select id="eclipse-preset"><option value="custom">自由实验</option>${ECLIPSE_PRESETS.map(({id,name}) => `<option value="${id}">${name}</option>`).join('')}</select></label>
          <div class="field"><label for="eclipse-distance">地月中心距离 <output id="eclipse-distance-value"></output></label><input id="eclipse-distance" type="range" min="${ECLIPSE_DISTANCE_RANGE.min}" max="${ECLIPSE_DISTANCE_RANGE.max}" step="100" value="384400"></div>
          <div class="field"><label for="eclipse-node">交点偏离日地连线 <output id="eclipse-node-value"></output></label><input id="eclipse-node" type="range" min="0" max="90" step="0.1" value="57"></div>
          <div class="subviews" aria-label="月球轨道模型">
            <button type="button" class="action subtle" data-eclipse-tilt="true" aria-pressed="true">实际倾角 5.1°</button>
            <button type="button" class="action subtle" data-eclipse-tilt="false" aria-pressed="false">试试倾角 0°</button>
          </div>
          <label class="single-control" for="eclipse-alignment"><span>轨道交点</span><select id="eclipse-alignment">
            <option value="offset">偏离日地连线</option><option value="aligned">对准日地连线</option>
          </select></label>
          <label class="single-control" for="eclipse-camera"><span>观察视角</span><select id="eclipse-camera">
            <option value="oblique">斜视</option><option value="edge">沿黄道面侧看</option><option value="top">俯视</option>
          </select></label>
          <dl class="readouts eclipse-readouts">
            <div><dt>月相</dt><dd class="compact-value" id="eclipse-phase"></dd></div>
            <div><dt>遮挡结果</dt><dd class="compact-value" id="eclipse-outcome"></dd></div>
          </dl>
          <p class="experiment-reading" id="eclipse-observer-reading"></p>
          <p class="note">太阳方向的观测窗取地球朝日面正午点：同样对齐，月球较近时能遮满太阳，较远时留下亮环。日偏食只描述这个观测点；地球其他地区可能看到不同食相。</p>
          <p class="note">日食需要新月，月食需要满月，且都要靠近轨道交点。演示比例放大天体与上下起伏，判定仍用真实尺寸和所选地月距离。实验固定太阳方向，不用于预报具体日期的日月食。</p>
        </div>
        <a id="lesson-source" class="source-link" target="_blank" rel="noopener noreferrer">参考资料</a>
      </section>
      <section data-panel="mission" hidden>
        <div class="panel-head"><h2 id="mission-title"></h2><span class="state">任务回放</span></div>
        <p class="note" id="mission-description"></p>
        <dl class="readouts mission-readouts">
          <div><dt>任务日期</dt><dd class="compact-value" id="mission-date"></dd></div>
          <div><dt id="mission-distance-field">参考距离</dt><dd class="compact-value" id="mission-distance"></dd></div>
          <div id="mission-signal-field"><dt>信号到地球 · 单程</dt><dd class="compact-value" id="mission-signal"></dd></div>
        </dl>
        <label class="single-control" id="mission-view-label" for="mission-view"><span>查看方式</span><select id="mission-view">
          <option value="follow">跟随探测器</option><option value="scale">比较外缘尺度</option>
        </select></label>
        <div class="mission-events" id="mission-events" aria-label="任务时间节点"></div>
        <p class="note" id="mission-evidence"></p>
        <figure id="mission-photo" class="mission-photo" hidden>
          <a id="mission-photo-source" target="_blank" rel="noopener noreferrer"><img id="mission-image" alt="" decoding="async"></a>
          <figcaption id="mission-photo-caption"></figcaption>
        </figure>
        <a class="source-link" id="mission-source" target="_blank" rel="noopener noreferrer">任务原始资料</a>
      </section>
      <section data-panel="kuiper" hidden>
        <div class="panel-head"><h2 id="kuiper-title">柯伊伯带</h2><span class="state">冰世界</span></div>
        <p class="note" id="kuiper-description"></p>
        <dl class="readouts"><div><dt>主带范围</dt><dd>30–50 <small>AU</small></dd></div><div><dt>1 AU</dt><dd>约 1.50 <small>亿 km</small></dd></div></dl>
        <p class="note">海王星之外的冰质小天体带，主带大致呈厚圆盘。奥尔特云则是假说中远得多、近似球壳的储库。粒子仅示意分布，天体表面为程序化示意。</p>
        <p class="note">真实比例共用距离与直径比例，小目标用定位标记显示。演示比例放大天体。外轨可选「100 年 · 1 年/秒」；冥王星用「30 天 · 1 天/秒」看卡戎，其他近景用「1 天 · 1 小时/秒」看自转。</p>
        <a class="source-link" id="kuiper-source" target="_blank" rel="noopener noreferrer">NASA · 天体资料</a>
      </section>
      <section data-panel="expedition" hidden>
        <div class="panel-head"><h2 id="expedition-title"></h2><span class="state">任务阶段示意</span></div>
        <p class="note" id="expedition-description"></p>
        <dl class="readouts"><div><dt>历史节点日期</dt><dd class="compact-value" id="expedition-date"></dd></div><div><dt>当前阶段</dt><dd class="compact-value" id="expedition-phase"></dd></div></dl>
        <div class="mission-events" id="expedition-events" aria-label="探测任务历史节点"></div>
        <p class="note" id="expedition-evidence"></p>
        <p class="note">沿时间轴探索关键任务阶段。模型、路径与阶段间的时间经过教学压缩；日期对应已公布的历史节点。</p>
        <a class="source-link" id="expedition-source" target="_blank" rel="noopener noreferrer">任务原始资料</a>
      </section>
    </aside>
  </div>

  <section class="clock-panel" aria-label="模拟时钟" hidden>
    <div class="clock-track">
      <label for="time"><strong>模拟时钟</strong><output id="time-output" for="time" aria-live="off"></output></label>
      <input id="time" type="range" min="0" max="1000" value="0">
    </div>
    <div class="toolbar clock-controls">
      <button class="action subtle" id="restart" type="button">回到起点</button>
    </div>
  </section>

  <footer class="footer">
    <a href="./THIRD_PARTY_NOTICES.txt" target="_blank" rel="noopener noreferrer">开源许可与素材署名</a>
    <span>按公布参数模拟轨道与尺度。拆解间距用于观察。</span>
    <details class="references">
      <summary>数据来源与模型资料</summary>
      <div>
    <a href="https://science.nasa.gov/3d-resources/james-webb-space-telescope-a/" target="_blank" rel="noopener noreferrer">韦布模型 · NASA / Christopher R. Meaney</a>
    <a href="https://science.nasa.gov/3d-resources/hubble-space-telescope-a/" target="_blank" rel="noopener noreferrer">哈勃模型 · NASA / DigitalSpace</a>
    <a href="https://science.nasa.gov/mission/hubble/observatory/design/" target="_blank" rel="noopener noreferrer">哈勃构造 · NASA</a>
    <a href="https://science.nasa.gov/asset/webb/webbs-orbit-at-sun-earth-lagrange-point-2-l2/" target="_blank" rel="noopener noreferrer">L2 轨道 · NASA</a>
    <a href="https://science.nasa.gov/moon/facts/" target="_blank" rel="noopener noreferrer">月球参数 · NASA</a>
    <a href="https://science.nasa.gov/earth/earth-observatory/blue-marble-next-generation/base-topography/" target="_blank" rel="noopener noreferrer">地球 · NASA Earth Observatory</a>
    <a href="https://svs.gsfc.nasa.gov/30003" target="_blank" rel="noopener noreferrer">夜间灯光 · NASA SVS</a>
    <a href="https://svs.gsfc.nasa.gov/4720/" target="_blank" rel="noopener noreferrer">月面和测高 · NASA LRO</a>
    <a href="${spaceBackdropSource}" target="_blank" rel="noopener noreferrer">银河背景 · ${spaceBackdropCredit}</a>
    <a href="${spaceBackdropLicense}" target="_blank" rel="noopener noreferrer">背景许可 · CC BY 4.0（缩放、调色和全景投影）</a>
    <a href="${solarSystemSource}" target="_blank" rel="noopener noreferrer">行星参数</a>
    <a href="https://ssd.jpl.nasa.gov/planets/phys_par.html" target="_blank" rel="noopener noreferrer">平均半径与公转周期 · JPL</a>
    <a href="https://ssd.jpl.nasa.gov/planets/approx_pos.html" target="_blank" rel="noopener noreferrer">轨道半长轴 · JPL</a>
    <a href="https://ssd.jpl.nasa.gov/astro_par.html" target="_blank" rel="noopener noreferrer">光速与天文单位 · JPL</a>
    ${[...NEIGHBORHOOD_SOURCES, ...GIANT_MOON_SOURCES, ...MISSION_SOURCES].map(({title, href}) => `<a href="${href}" target="_blank" rel="noopener noreferrer">${title}</a>`).join('')}

    <a href="https://science.nasa.gov/blogs/the-sun-spot/2023/09/26/layers-of-the-sun/" target="_blank" rel="noopener noreferrer">太阳结构 · NASA</a>
      </div>
    </details>
  </footer>
</main>`;

const byId = (id) => document.getElementById(id);
const all = (selector) => [...document.querySelectorAll(selector)];
const stage = document.querySelector('.stage');
// Preserve an explicit open/close choice until the canvas changes size class.
let compactCanvas;
new ResizeObserver(([entry]) => {
  const compact = entry.contentRect.width < 690;
  if (compact === compactCanvas) return;
  compactCanvas = compact;
  stage.classList.toggle('compact-canvas', compact);
  byId('canvas-fact').open = !compact;
}).observe(stage);
const deepSpaceGallery = createDeepSpaceGallery(document, {
  onSelect(id) {
    if (state.mode !== 'observe' || !isDeepFieldObservation()) return;
    state.target = id;
    byId('target').value = id;
    refreshStage();
  },
});
byId('sky-catalog-license').textContent = STAR_CATALOG_LICENSE;
installEnglishAnnotations(byId('app'));
const updateComparison = installComparison(byId('body-comparison'));
const panels = all('[data-panel]');
const partButtons = all('[data-part]');
const hubbleButtons = all('[data-hubble-part]');
const scaleButtons = all('[data-scale]');
const moonButtons = all('[data-moon-view]');
const presetButtons = all('[data-speed-preset]');
const markerSet = (name, selector) => Object.fromEntries(all(selector).map(element => [element.dataset[name], element]));
const markerSets = {
  markers: markerSet('marker', '[data-marker]'),
  solarMarkers: markerSet('solarMarker', '[data-solar-marker]'),
  neighborhoodMarkers: markerSet('neighborhoodMarker', '[data-neighborhood-marker]'),
  giantMarkers: markerSet('giantMarker', '[data-giant-marker]'),
  weatherMarkers: markerSet('weatherMarker', '[data-weather-marker]'),
  skyMarkers: markerSet('skyMarker', '[data-sky-marker]'),
  missionMarkers: markerSet('missionMarker', '[data-mission-marker]'),
  kuiperMarkers: markerSet('kuiperMarker', '[data-kuiper-marker]'),
  expeditionMarkers: markerSet('expeditionMarker', '[data-expedition-marker]'),
  eclipseMarkers: markerSet('eclipseMarker', '[data-eclipse-marker]'),
  lessonMarkers: markerSet('lessonMarker', '[data-lesson-marker]'),
};
const clockPanel = document.querySelector('.clock-panel');
const globalToolbar = byId('global-toolbar');
const globalToolbarHome = byId('global-toolbar-home');
const controlsInFullscreen = [
  clockPanel, document.querySelector('.inspector'),
].map((control) => {
  const origin = document.createComment('Fullscreen control position');
  control.before(origin);
  return {control, origin};
});
const write = (id, value) => {
  const element = byId(id);
  annotateText(element, value);
};

const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;
let clock = createClock({range: 'year', playing: !reduced});
const primaryClock = clock;
const kuiperClock = createClock({range: 'century', playing: !reduced});
const state = {
  experimentRate: 1, immersive: false,
  focus: 'system', mode: 'orbit', crop: 'solar', earthView: 'globe', days: 0, reduced,
  syncEpochMs: null, ephemeris: null, syncEarthLighting: false,
  skyLat: defaultSkyPlace.lat, skyLon: defaultSkyPlace.lon, skyEpochMs: Date.now(),
  liveHubblePosition: null, liveHubbleOrbit: null, liveWebbPosition: null, liveWebbTrack: null,
  scaleMode: 'illustrated', solarScale: 'illustrated', solarPlanet: 'all', neighborhoodTarget: 'all',
  showEcliptic: false, solarPlaneView: 'oblique', giantMoonTarget: 'jupiter',
  sunWeatherSpots: true, sunWeatherFlares: true, sunWeatherWind: true,
  escapeProgress: 0, escapeCamera: 'auto',
  missionTarget: 'voyager-1', missionView: 'follow', missionProgress: 0,
  kuiperTarget: 'all', expeditionTarget: 'cassini', expeditionProgress: 0,
  eclipseProgress: 0, eclipseTilt: true, eclipseAlignment: 'offset', eclipseCamera: 'oblique',
  eclipseDistanceKm: 384400, eclipseNodeDeg: 57,
  alphaProgress: 0, alphaWindow: 'outer', alphaYears: 0, alphaEpoch: 0,
  solarMode: 'simulation', solarRecord: SOLAR_OBSERVATIONS[0].id, solarObservationProgress: 0,
  sunWeatherEvent: 'spots', sunWeatherProgress: 0,
  interaction: 'rotate', lesson: 'lagrange', lessonPoint: 'all', lessonAltitude: 400,
  lessonSpeed: earthLaunchPreset('circular'), lessonProgress: 0, lessonPlaying: false, lessonPreset: 'circular',
  bodyView: 'front', light: 'studio', explode: 0, part: '', isolate: false, layer: 'all',
  hubbleView: 'overall', hubbleLight: 'studio', hubbleExplode: 0, hubblePart: '', hubbleIsolate: false,
  solarLon: 73, clouds: true, grid: false, markers: true,
  moonView: 'near', moonSunLon: -63, moonRelief: true,
  observer: 'moon', target: 'earth', observationFov: 'fit',
};
let view;
const focusHistory = [];
const controlPanel = installControlPanel(document, {groups: LOCATION_GROUPS, direct: DIRECT_LOCATIONS, onNavigate(id) {
  navigateTo(id);
  revealCanvas();
}});
const video = byId('solar-video');
let solarPreviewSeen = false;
let currentMissionEvents = [];
const missionBookmarks = new Map();
const expeditionBookmarks = new Map();
const customClocks = new WeakSet();
let expanded = false;
let drawerOpen = false;
let restoreDrawer = false;
let immersivePress;
let hubbleRecord, webbRecord;
let lastHubbleRecord, lastWebbRecord, lastSatelliteEpoch, hubbleOrbitBucket;
let skyPlace = defaultSkyPlace;
let skyLookup;
let skyPhotoUrl;
let skyPhotoPending = false;
let skyMetrics;
let skyFormatter;
let syncPending = false;
let syncAbort = null;
let syncFlashTimer;
let syncFrameOutOfRange = false;
let teachingRateBeforeSync;
const syncDateFormatter = new Intl.DateTimeFormat('zh-CN', {
  timeZone: 'Asia/Shanghai', year: 'numeric', month: '2-digit', day: '2-digit',
  hour: '2-digit', minute: '2-digit', second: '2-digit', hourCycle: 'h23',
});
stage.style.setProperty('--space-image', `url("${spaceBackdrop}")`);
installStarField(stage);
const orbitNotes = {
  halo: '韦布随地球绕太阳，同时绕日地 L2 走一条三维晕轨道。',
  moon: '月球在约 27.3 天内绕地球一周，近地点和远地点的距离不同。',
  full: '哈勃和月球围绕地球运行。韦布在地球背向太阳的一侧，绕日地 L2 运行。',
  hubble: '哈勃沿着倾斜的近地轨道运行，有时会被地球挡在背面。',
  solar: '点选行星、小行星带或彗星。图中用轨道参数推算运动，模拟时钟从示意初始位置开始。',
};
const bodyViews = {front: '冷端正面', back: '背板侧', hot: '热端底部'};
const moonViews = {
  near: {title: '面向地球的一面', note: '深色月海曾被熔岩填充。月面南部能看到第谷环形山向外延伸的亮色辐射纹。'},
  far: {title: '月球背面', note: '转到背面可以看到密集的撞击坑。这里的深色月海比正面少。'},
  south: {title: '月球南极', note: '太阳通常沿着很低的角度照射南极。坑缘与高地挡住阳光，坑底可以长期处在阴影里。'},
};
const showsWebbOrbit = () => state.mode === 'lesson' && state.lesson === 'lagrange' && state.lessonPoint === 'l2';
const inSolarWeather = () => state.mode === 'orbit' && state.crop === 'solar-weather';
const inEarthAtlas = () => state.mode === 'earth' && ['map', 'globe'].includes(state.earthView);
const inSyncOrbit = () => state.mode === 'orbit' && ['solar', 'full', 'moon', 'halo', 'hubble'].includes(state.crop) && !state.showEcliptic;
const observatoryNames = {hubble: '哈勃', webb: '詹姆斯·韦布'};
const deepFieldsById = new Map(DEEP_SPACE_IMAGES.map(item => [item.id, item]));
const isDeepFieldObservation = () => state.mode === 'observe' && deepFieldsById.has(state.target);
const isArchivedObservation = () => isDeepFieldObservation() || state.mode === 'observe' && Boolean(OBSERVATION_TARGETS[state.target]?.imageFovDeg);
const displaysDeepSpace = () => state.mode === 'deep-space' || isDeepFieldObservation();
const displaysSync = () => inSyncOrbit() || inEarthAtlas() || state.mode === 'observe' && !isArchivedObservation();
const useClock = () => state.mode === 'kuiper' || state.mode === 'observe' && !isArchivedObservation() || showsWebbOrbit() || (state.syncEpochMs !== null && inEarthAtlas()) || state.mode === 'orbit'
  && !inSolarWeather() && (state.crop !== 'neighborhood' || ['binary', 'proxima-b'].includes(state.neighborhoodTarget));
const isSpeedExperiment = () => state.mode === 'lesson' && state.lesson === 'speed';
const isEscapeComparison = () => state.mode === 'lesson' && state.lesson === 'solar-escape';
const isEclipseLab = () => state.mode === 'lesson' && state.lesson === 'eclipse';
const inAlpha = () => state.mode === 'orbit' && state.crop === 'neighborhood' && state.neighborhoodTarget === 'alpha';
const isSolarFilm = () => inSolarWeather() && state.solarMode === 'observation';
const discoveries = {
  expedition: 'expeditionProgress', mission: 'missionProgress', eclipse: 'eclipseProgress', alpha: 'alphaProgress',
  solar: 'sunWeatherProgress', film: 'solarObservationProgress',
};
const discovery = () => state.mode === 'expedition' ? 'expedition' : state.mode === 'mission' ? 'mission'
  : isEclipseLab() ? 'eclipse' : inAlpha() ? 'alpha' : inSolarWeather() ? (isSolarFilm() ? 'film' : 'solar') : '';
const experimentProgress = () => discoveries[discovery()] ?? (
  isEscapeComparison() ? 'escapeProgress' : isSpeedExperiment() ? 'lessonProgress' : null);
const playbackLengths = {expeditionProgress: 36000, escapeProgress: 26000, lessonProgress: 9000, missionProgress: 30500, eclipseProgress: 15000, alphaProgress: 18000};
const solarEventInfo = () => SOLAR_WEATHER_EVENTS.find(item => item.id === state.sunWeatherEvent);
const solarRecordInfo = () => SOLAR_OBSERVATIONS.find(item => item.id === state.solarRecord);
const expeditionById = new Map(EXPEDITION_TARGETS.map(item => [item.id, item]));
const kuiperById = new Map(KUIPER_TARGETS.map(item => [item.id, item]));
const missionById = new Map(MISSION_TARGETS.map(item => [item.id, item]));
const eclipseJumps = [
  {id: 'new', name: '新月', progress: 0}, {id: 'first', name: '上弦', progress: .25},
  {id: 'full', name: '满月', progress: .5}, {id: 'last', name: '下弦', progress: .75},
];
const missionJumpIds = {
  'voyager-1': ['launch', 'jupiter', 'saturn', 'heliopause'],
  'new-horizons': ['launch', 'jupiter', 'pluto', 'arrokoth'],
  'explorer-1': ['launch', 'radiation', 'apogee', 'lap'],
};
const giantTargets = new Map(GIANT_MOON_TARGETS.map(target => [target.id, target]));
const solarWeatherInputs = { 'sun-weather-spots': 'sunWeatherSpots', 'sun-weather-flares': 'sunWeatherFlares', 'sun-weather-wind': 'sunWeatherWind' };
const toggle = (buttons, key, id) =>
  buttons.forEach((button) => button.setAttribute('aria-pressed', String(button.dataset[key] === id)));
const formatLongitude = (degrees) => Math.abs(degrees) + '°' + (degrees === 0 ? '' : degrees > 0 ? ' E' : ' W');

function observationTitle() {
  return OBSERVERS[state.observer].title + ' → ' + (deepFieldsById.get(state.target)?.title ?? OBSERVATION_TARGETS[state.target].title);
}

function showCanvasFact(title, explanation) {
  byId('canvas-fact').hidden = !title;
  write('canvas-fact-title', title);
  write('canvas-fact-text', explanation);
}

function refreshStage() {
  updateModelStatus(view?.modelStatus?.() ?? null);
  const flat = state.mode === 'earth' && state.earthView === 'map';
  const closeMoon = state.mode === 'earth' && state.earthView === 'moon';
  const sky = state.mode === 'sky';
  const deepSpace = displaysDeepSpace();
  const mission = state.mode === 'mission';
  const film = isSolarFilm();
  const orbit = state.mode === 'orbit';
  const solar = orbit && state.crop === 'solar';
  const neighborhood = orbit && state.crop === 'neighborhood';
  const giants = orbit && state.crop === 'giant-moons';
  const weather = orbit && state.crop === 'solar-weather';
  const plane = solar && state.showEcliptic;
  const comparison = isEscapeComparison();
  const low = orbit && state.crop === 'hubble';
  const localOrbit = orbit && !solar && !neighborhood && !giants && !weather;
  const displaySizes = orbit && (state.crop === 'full' || solar && state.solarPlanet === 'all' && !plane);
  const real = state.scaleMode === 'real';
  const scaleLabel = real ? '真实比例' : '演示比例';
  const interactiveModel = state.mode === 'parts' || state.mode === 'hubble';
  const hasCamera = (state.mode !== 'observe' || deepSpace) && !film;
  const route = locations.get(state.focus);
  stage.dataset.scene = state.mode;
  stage.dataset.imagery = deepSpace ? 'archive' : '';
  stage.dataset.focus = state.focus;
  stage.dataset.flat = String(flat);
  stage.dataset.solarView = film ? 'observation' : 'simulation';
  stage.dataset.discovery = discovery();
  stage.dataset.lunar = String(closeMoon);
  stage.dataset.interaction = state.interaction;
  const name = orbit ? route.title + (weather ? '' : ' · ' + scaleLabel)
    : state.mode === 'lesson' ? route.title + (experimentProgress() && !isEclipseLab() ? '' : ' · ' + scaleLabel)
    : state.mode === 'expedition' ? route.title + ' · 任务阶段示意'
    : mission || state.mode === 'kuiper' ? route.title + ' · ' + scaleLabel
    : sky || state.mode === 'deep-space' ? route.title
    : state.mode === 'observe' ? observationTitle()
    : state.mode === 'parts' ? '韦布 · ' + bodyViews[state.bodyView]
    : state.mode === 'hubble' ? '哈勃 · ' + (state.hubbleView === 'tube' ? '镜筒前端' : '外观全景')
    : closeMoon ? '月球 · ' + moonViews[state.moonView].title : flat ? '地球 · 等距圆柱投影' : '地球仪 · 昼夜光照';
  write('stage-name', name);
  byId('stage-name').title = bilingualLabel(name);
  byId('focus-back').hidden = focusHistory.length === 0;
  const drag = state.interaction === 'pan' ? '拖动平移 · ' : flat ? '' : '拖动旋转 · ';
  const markers = byId('markers');
  markers.hidden = !(orbit && !film || ['lesson', 'kuiper', 'mission', 'expedition'].includes(state.mode));
  stage.dataset.labels = markers.hidden ? 'bilingual' : markers.value;
  state.markers = stage.dataset.labels !== 'off';
  const scaleHint = byId('scale-hint');
  scaleHint.hidden = state.focus !== 'system';
  scaleHint.textContent = real ? '间距和直径同比例，圆点只标位置' : '间距已压缩，天体已放大';
  write('drag-help', deepSpace ? '滚动缩放 · 放大后拖动查看' : sky ? '拖动转向 · 滚动缩放' : drag + '滚动缩放' + (interactiveModel ? ' · 点击部件' : state.focus === 'system' && state.markers ? ' · 点名称进入近景' : ''));
  for (const id of ['drag-help', 'canvas-pan', 'canvas-zoom-out', 'canvas-zoom-in']) byId(id).hidden = !hasCamera;
  byId('canvas-pan').hidden = !hasCamera || sky || deepSpace;
  deepSpaceGallery.setTelescope(isDeepFieldObservation() ? observatoryNames[state.observer] : null);
  if (isDeepFieldObservation()) deepSpaceGallery.select(state.target, false);
  deepSpaceGallery.setActive(deepSpace);
  document.querySelector('[data-panel="deep-space"]').hidden = !deepSpace;
  document.querySelector('[data-panel="observe"]').hidden = state.mode !== 'observe' || deepSpace;
  if (state.mode === 'observe') updateObservation();
  byId('sky-overlay').hidden = byId('sky-directions').hidden = byId('sky-photo').hidden = byId('sky-locate').hidden = !sky;
  const canvas = byId('webgl');
  canvas.tabIndex = sky ? 0 : -1;
  canvas.setAttribute('aria-label', sky ? '观测模拟天空，可拖动或用方向键转向' : '可旋转与缩放的三维模型');
  if (sky) refreshSkyTime();
  byId('canvas-pan').setAttribute('aria-pressed', String(state.interaction === 'pan'));
  byId('canvas-pan').title = state.interaction === 'pan' ? '当前为平移，点击改为旋转' : '将拖动改为平移';
  byId('reset-view').hidden = film;
  write('reset-view', deepSpace ? '适应画布' : state.mode === 'observe' ? '重置视场' : '重置视角');
  const supportsScale = state.mode === 'kuiper' || mission || orbit && !weather || isEclipseLab() || state.mode === 'lesson' && !experimentProgress();
  scaleButtons.forEach(button => { button.disabled = !supportsScale; });
  byId('focus-scale').title = supportsScale ? '切换真实尺度与便于观察的演示尺度' : '当前视图使用独立视场，不适用空间比例切换';
  byId('escape-transport').hidden = !comparison;
  byId('discovery-transport').hidden = !discovery();
  byId('solar-film').hidden = !film;
  byId('alpha-controls').hidden = !inAlpha();
  if (!comparison) delete stage.dataset.escapePhase;
  byId('ecliptic-controls').hidden = !plane;
  byId('ecliptic-camera').value = state.solarPlaneView;
  byId('giant-moon-controls').hidden = !giants;
  byId('solar-weather-controls').hidden = !weather;
  byId('scale-note').hidden = weather;
  byId('deep-readouts').hidden = !localOrbit || low || displaySizes;
  byId('low-readouts').hidden = !low;
  byId('solar-readouts').hidden = !displaySizes || solar;
  byId('orbit-legend').hidden = !localOrbit;
  byId('key-webb').hidden = low || state.crop === 'moon';
  byId('key-moon').hidden = low;
  write('orbit-title', route.title);
  byId('scale-status').hidden = weather;
  write('scale-status', scaleLabel);
  write('scale-note', real
    ? '距离和天体直径共用同一比例。圆点是小目标的定位标记。'
    : '缩短了部分距离并放大天体和近地轨道，方便比较位置。数值仍显示参考距离与尺寸。');
  write('orbit-note', plane || neighborhood ? '' : state.syncEpochMs !== null && solar
    ? '八大行星和月球已从当前时刻计算；小行星带和彗星继续按教学轨道演示。'
    : orbitNotes[state.crop] ?? '');
  if (giants) {
    const target = giantTargets.get(state.giantMoonTarget);
    const {periodDays, axisKm: orbitKm} = target;
    byId('giant-moon-readouts').hidden = !periodDays || !orbitKm;
    write('giant-moon-period', Number(periodDays ?? 0).toLocaleString('zh-CN', {maximumFractionDigits: 2}));
    write('giant-moon-distance', Math.round(orbitKm ?? 0).toLocaleString('zh-CN'));
    write('giant-moon-description', target.description ?? '');
    byId('giant-moon-source').href = target.source;
  }
  const planet = solar ? SOLAR_OBJECTS.find(object => object.id === state.solarPlanet) : null;
  byId('solar-planet-info').hidden = !planet;
  write('solar-planet-info', planet?.description ?? '');
  const objectSource = byId('solar-object-source');
  objectSource.hidden = !planet?.source;
  if (planet?.source) objectSource.href = planet.source;
  const neighbor = neighborhood ? NEIGHBORHOOD_TARGETS.find(target => target.id === state.neighborhoodTarget) : null;
  byId('neighborhood-info').hidden = !neighbor;
  write('neighborhood-info', neighbor?.description ?? '');
  write('atlas-heading', closeMoon ? '月球地形与光照' : '地球影像');
  write('atlas-source', closeMoon ? 'LRO / LOLA' : '4096 × 2048');
  byId('earth-controls').hidden = closeMoon;
  byId('moon-controls').hidden = !closeMoon;
  write('moon-note', moonViews[state.moonView].note);
  clockPanel.hidden = !useClock();
  refreshGlobalTimeControls();
  refreshSyncStatus();
  byId('canvas-assembly').hidden = !interactiveModel;
  updateAssemblyAction();
  updateFullscreenPlayback();
  if (state.mode === 'lesson') refreshLesson();
  else if (state.mode === 'kuiper') {
    const target = kuiperById.get(state.kuiperTarget);
    write('kuiper-title', target.name);
    write('kuiper-description', target.description);
    byId('kuiper-source').href = target.source;
    showCanvasFact(target.name, state.kuiperTarget === 'all' ? '从海王星轨道到冰世界：点选冥王星或阿罗科斯，也可跟随新视野号探访。' : target.description);
  }
  else if (mission || state.mode === 'expedition' || inAlpha() || weather) refreshDiscovery();
  else if (plane) showCanvasFact('黄道面', '地球公转轨道所在的平面。切到内行星侧视，可以看见水星轨道相对黄道面倾斜约 7°。');
  else if (giants) showCanvasFact(giantTargets.get(state.giantMoonTarget).name, giantTargets.get(state.giantMoonTarget).parent
    ? '沿轨道追踪卫星，打开面板可查看周期和轨道半长轴。' : '点击行星周围的卫星，放大看轨道和表面。');
  else if (neighborhood && state.neighborhoodTarget === 'proxima-b') showCanvasFact('比邻星 b', '约 11.2 天绕红矮星比邻星一周。行星表面是示意渲染。');
  else if (neighborhood && state.neighborhoodTarget === 'oort') showCanvasFact('奥尔特云', '太阳系外围的假说冰质天体群。粒子示意估计范围。');
  else if (neighborhood && state.neighborhoodTarget === 'binary') showCanvasFact('南门二 A、B', '两颗恒星约每 80 年绕共同质心一周。图中的轨迹表示各自的运动。');
  else if (solar && state.solarPlanet.startsWith('comet-')) showCanvasFact(planet.name, '尘埃尾和离子尾随日照变化，总体指向背离太阳的一侧。');
  else if (solar && state.solarPlanet === 'asteroid-belt') showCanvasFact('主小行星带', '在火星与木星轨道之间，沿宽阔的带状区域绕太阳运行。');
  else if (state.mode === 'observe') updateObservation();
  else showCanvasFact('', '');
  const owner = canonicalLocation(state.focus, state);
  controlPanel.refresh(state, owner);
  refreshObjectViews(owner);
  updateContextKnowledge(document, owner, state);
  updateComparison(state.mode === 'observe' ? 'observe' : owner);
}

function updateModelStatus(record) {
  const panel = byId('model-loading');
  const visible = record && ['loading', 'error'].includes(record.status);
  panel.hidden = !visible;
  if (record?.status === 'error') setImmersive(false);
  byId('immersive').disabled = record?.status === 'error';
  if (record) {
    stage.dataset.modelState = record.status;
    stage.dataset.modelId = record.id;
    write('model-loading-message', record.message || '正在加载精细模型…');
  } else {
    delete stage.dataset.modelState;
    delete stage.dataset.modelId;
  }
  byId('model-retry').hidden = record?.status !== 'error';
}

function refreshObjectViews(owner) {
  const region = byId('object-views');
  const views = OBJECT_VIEWS[owner] ?? [];
  region.hidden = views.length < 2;
  if (region.dataset.owner !== owner) {
    region.dataset.owner = owner;
    region.replaceChildren();
    if (views.length > 1) {
      const title = document.createElement('h2');
      title.textContent = locations.get(owner).title;
      const tabs = document.createElement('div');
      tabs.className = 'object-view-tabs';
      for (const entry of views) {
        const button = document.createElement('button');
        button.type = 'button'; button.className = 'action subtle';
        button.dataset.objectView = entry.route; button.textContent = entry.title;
        button.addEventListener('click', () => navigateTo(entry.route));
        tabs.append(button);
      }
      region.append(title, tabs);
    }
  }
  let selected = state.focus;
  if (state.mode === 'observe' && ['hubble', 'webb'].includes(state.observer)) {
    selected = state.observer + (isDeepFieldObservation() ? '-deep-space' : '-observe');
  }
  region.querySelectorAll('[data-object-view]').forEach(button => button.setAttribute('aria-pressed', String(button.dataset.objectView === selected)));
}

function revealCanvas() {
  if (expanded) {
    if (drawerOpen) setFullscreenPanel(false);
    return;
  }
  if (stage.getBoundingClientRect().top < globalToolbar.getBoundingClientRect().bottom) {
    stage.scrollIntoView({block:'start', behavior:'instant'});
  }
}

function navigateTo(id, remember = true) {
  const route = resolveLocation(id, state);
  if (!route) return;
  id = route.id;
  controlPanel.close();
  if (stage.dataset.focus === id) return;
  setImmersive(false);
  if (remember && id !== state.focus) focusHistory.push(state.focus);
  if (state.mode === 'sky' && id !== 'local-sky') {
    skyLookup?.abort();
    if (byId('sky-photo-dialog').open) byId('sky-photo-dialog').close();
  }
  if (state.mode === 'expedition') expeditionBookmarks.set(state.expeditionTarget, state.expeditionProgress);
  const previousMission = state.mode === 'mission' ? state.missionTarget : null;
  if (previousMission) missionBookmarks.set(previousMission, {missionProgress: state.missionProgress, missionView: state.missionView});
  Object.assign(state, {showEcliptic: false}, route.view, {focus: id});
  clock = state.mode === 'kuiper' ? kuiperClock : primaryClock;
  if (state.mode === 'expedition') state.expeditionProgress = expeditionBookmarks.get(state.expeditionTarget) ?? 0;
  state.lessonPlaying = inSolarWeather() && !solarPreviewSeen && !state.reduced;
  if (inSolarWeather()) solarPreviewSeen = true;
  if (state.mode === 'mission' && previousMission !== state.missionTarget) {
    const bookmark = missionBookmarks.get(state.missionTarget) ?? {missionProgress: 0, missionView: 'follow'};
    Object.assign(state, bookmark);
  }
  if (!customClocks.has(clock) && useClock()) {
    const neighborhoodPlanet = state.crop === 'neighborhood' && state.neighborhoodTarget === 'proxima-b';
    const solarDetail = state.mode === 'orbit' && state.crop === 'solar';
    const planetDetail = solarDetail && ['mars', 'jupiter', 'saturn', 'uranus', 'neptune'].includes(state.solarPlanet);
    const saturnMoon = ['saturn', 'titan'].includes(state.giantMoonTarget);
    const giantDetail = state.mode === 'orbit' && state.crop === 'giant-moons';
    const slowOrbit = state.crop === 'moon' || giantDetail && saturnMoon || neighborhoodPlanet
      || solarDetail && state.solarPlanet === 'sun';
    setClockRange(state.mode === 'observe' && OBSERVATION_TARGETS[state.target]?.group ? 'month' : state.mode === 'kuiper' ? (state.kuiperTarget === 'all' ? 'century' : state.kuiperTarget === 'pluto' ? 'month' : 'day') : state.mode === 'orbit' && state.crop === 'hubble' ? 'hour' :
      planetDetail || giantDetail && !saturnMoon ? 'day' : state.mode === 'orbit' && slowOrbit ? 'month' : 'year');
  }
  for (const panel of panels) panel.hidden = state.mode !== panel.dataset.panel;
  if (state.mode === 'observe') {
    readTargetList();
  }
  if (state.mode === 'sky') {
    state.skyEpochMs = Date.now();
    refreshSkyPlace();
  }
  byId('clock-range').value = clock.range;
  byId('speed').value = String(clock.rate);
  refreshClock();
  setupDiscovery();
  refreshStage();
  // A new object should not inherit a scrolled-down panel from the last scene.
  document.querySelector('.inspector').scrollTop = 0;
  byId('fullscreen-panel').scrollTop = 0;
}

function focusHome() {
  focusHistory.length = 0;
  navigateTo('system', false);
  refreshStage();
}

const observerByLocation = {
  'earth-globe': 'earth', 'earth-map': 'earth', moon: 'moon',
  'hubble-orbit': 'hubble', hubble: 'hubble', l2: 'webb', webb: 'webb',
};
function navigateFromCanvas(id) {
  const origin = observerByLocation[state.focus];
  if (id === 'observe' && origin && state.observer !== origin) {
    state.observer = origin;
    readTargetList();
  }
  navigateTo(id);
}

const setSolarPlanet = id => navigateTo(overviewTargets.get(id) ?? (id === 'all' ? 'system' : 'body-' + id));
const setGiantMoonTarget = id => { if (id) navigateTo('moons-' + id); };
const setNeighborhoodTarget = id => { if (id) navigateTo('nearby-' + id); };
function setLagrangePoint(id) {
  if (id === 'all' || /^l[1-5]$/.test(id)) navigateTo(id === 'all' ? 'lagrange' : 'lagrange-' + id);
}

function refreshLaunchProgress(metrics) {
  const elapsed = metrics?.elapsedSeconds;
  byId('launch-progress').value = Math.round(state.lessonProgress * 1000);
  write('launch-progress-value', Number.isFinite(elapsed) ? '模拟 ' + formatElapsed(elapsed) : Math.round(state.lessonProgress * 100) + '%');
  updateFullscreenPlayback();
}

function refreshEscapeFrame(metrics = solarEscapeAt(state.escapeProgress)) {
  const inEarth = metrics.phase === 'earth';
  const outer = metrics.thirdDistanceAu >= 30;
  const elapsed = metrics.elapsedSeconds;
  const days = elapsed / 86400;
  const time = days < 2 ? formatElapsed(elapsed) : days < 365.25 ?
    Math.round(days) + ' 天' : (days / 365.25).toFixed(2) + ' 年';
  const phase = inEarth ? '从地球出发' : outer ? '越过海王星轨道' : '绕日与逃逸';
  stage.dataset.escapePhase = inEarth ? 'earth' : outer ? 'outer' : 'sun';
  byId('escape-progress').value = Math.round(state.escapeProgress * 1000);
  byId('escape-progress').setAttribute('aria-valuetext', time);
  write('escape-elapsed', '已过 ' + time);
  write('escape-phase-label', phase);
  write('escape-second-status', inEarth ? '距地心 ' + Math.round(metrics.second.earthDistanceKm).toLocaleString('zh-CN') + ' km'
    : '距太阳 ' + metrics.secondDistanceAu.toFixed(2) + ' AU');
  write('escape-third-status', inEarth ? '距地心 ' + Math.round(metrics.third.earthDistanceKm).toLocaleString('zh-CN') + ' km'
    : '距太阳 ' + metrics.thirdDistanceAu.toFixed(2) + ' AU');
  showCanvasFact(phase, inEarth ? '两枚探测器从同一地表位置沿地球公转方向出发，金色探测器先离开地球。'
    : outer ? '金色探测器沿开放轨道继续远离太阳，演示跟踪到 45 AU。蓝色探测器仍沿闭合轨道绕日。'
    : '蓝色探测器留在闭合的绕日轨道上。金色探测器达到太阳逃逸速度，沿开放轨道远去。');
  updateFullscreenPlayback();
}

function seekEscape(progress) {
  state.escapeProgress = progress;
  state.lessonPlaying = false;
  refreshEscapeFrame();
}

function refreshLesson() {
  const comparison = isEscapeComparison();
  const eclipse = isEclipseLab();
  const lesson = comparison ? escapeLesson : eclipse ? {
    title: '为什么每月没有日食？',
    description: '先停在新月。改变轨道倾角和交点的方向，判断太阳、月球与地球何时能排成一线。',
    source: ECLIPSE_SOURCE,
  } : ASTRO_LESSONS[state.lesson];
  const speed = isSpeedExperiment();
  write('lesson-title', lesson.title);
  write('lesson-description', lesson.description);
  byId('lesson-source').href = lesson.source;
  byId('lagrange-controls').hidden = speed || comparison || eclipse;
  byId('eclipse-controls').hidden = !eclipse;
  byId('launch-controls').hidden = !speed;
  byId('escape-comparison-controls').hidden = !comparison;
  if (eclipse) {
    refreshDiscovery();
  } else if (comparison) {
    byId('escape-camera').value = state.escapeCamera;
    refreshEscapeFrame();
  } else if (speed) {
    const metrics = earthLaunchMetrics(state.lessonSpeed, state.lessonAltitude);
    byId('launch-speed').value = metrics.speed;
    byId('launch-altitude').value = metrics.altitude;
    write('launch-speed-value', metrics.speed.toFixed(2) + ' km/s');
    write('launch-altitude-value', metrics.altitude.toFixed(0) + ' km');
    write('launch-circular', metrics.circularSpeed.toFixed(2));
    write('launch-escape', metrics.escapeSpeed.toFixed(2));
    write('launch-kind', metrics.kindLabel + '。');
    write('launch-note', metrics.description);
    toggle(presetButtons, 'speedPreset', state.lessonPreset);
    refreshLaunchProgress();
    showCanvasFact(metrics.kindLabel, '离地 ' + metrics.altitude.toFixed(0) + ' km · 切向初速 ' + metrics.speed.toFixed(2) + ' km/s');
  } else {
    const point = LAGRANGE_POINTS.find(item => item.id === state.lessonPoint);
    byId('lagrange-point').value = state.lessonPoint;
    write('lagrange-note', point?.description ?? 'L1、L2、L3 位于日地连线上。L4 和 L5 位于地球公转轨道的前后约 60°。');
    byId('lagrange-stability').hidden = !point;
    write('lagrange-stability', point?.stable ? '在简化的日地模型中，对小扰动稳定。' : '对扰动不稳定，航天器需定期修正轨道。');
    showCanvasFact(point ? '日地 ' + point.name : '五个拉格朗日点', point?.description ?? lesson.description);
  }
}

function syncSolarVideo(seek = false) {
  if (!isSolarFilm()) {
    if (!video.paused) video.pause();
    return;
  }
  const record = solarRecordInfo();
  if (video.dataset.record !== record.id) {
    byId('solar-video-error').hidden = true;
    video.dataset.record = record.id;
    video.setAttribute('poster', record.poster);
    video.src = record.media;
  }
  video.playbackRate = state.experimentRate;
  if (seek && Number.isFinite(video.duration) && video.duration > 0) {
    video.currentTime = state.solarObservationProgress * video.duration;
  }
  if (state.lessonPlaying && video.paused) {
    video.play().catch(error => {
      if (!isSolarFilm() || !state.lessonPlaying || error.name === 'AbortError') return;
      state.lessonPlaying = false;
      byId('solar-video-error').hidden = false;
      updateFullscreenPlayback();
    });
  } else if (!state.lessonPlaying && !video.paused) video.pause();
}

function updateAlphaTime() {
  state.alphaYears = state.alphaEpoch + state.alphaProgress * ALPHA_ORBIT_WINDOWS[state.alphaWindow].years;
}

function setupDiscovery() {
  const kind = discovery();
  const jumps = byId('discovery-jumps');
  const makeJump = ({id, name}, group = kind) => {
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'discovery-jump';
    button.dataset.discoveryJump = id;
    button.dataset.discoveryKind = group;
    button.textContent = name;
    return button;
  };
  if (kind === 'expedition') {
    const target = expeditionById.get(state.expeditionTarget);
    jumps.replaceChildren(...target.events.map(item => makeJump(item)));
    byId('expedition-events').replaceChildren(...target.events.map(item => makeJump(item)));
    write('expedition-title', target.name);
    write('expedition-description', target.description);
    byId('expedition-source').href = target.source;
  } else if (kind === 'mission') {
    const target = missionById.get(state.missionTarget);
    currentMissionEvents = missionEvents(state.missionTarget);
    const selectedEvents = currentMissionEvents.filter(event => missionJumpIds[state.missionTarget].includes(event.id));
    jumps.replaceChildren(...(selectedEvents.length > 1 ? selectedEvents : currentMissionEvents.slice(0, 4)).map(item => makeJump(item)));
    byId('mission-events').replaceChildren(...currentMissionEvents.map(item => makeJump(item)));
    byId('mission-view-label').hidden = state.missionTarget === 'explorer-1';
    byId('mission-view').value = state.missionView;
    write('mission-title', target.name);
    write('mission-description', target.description);
    byId('mission-source').href = target.source;
  } else {
    const items = kind === 'alpha' ? Object.values(ALPHA_ORBIT_WINDOWS) : kind === 'eclipse' ? eclipseJumps
      : kind === 'film' ? SOLAR_OBSERVATIONS : kind === 'solar' ? SOLAR_WEATHER_EVENTS : [];
    jumps.replaceChildren(...items.map(item => makeJump(item)));
  }
  const solar = inSolarWeather();
  if (solar) {
    toggle(all('[data-solar-mode]'), 'solarMode', state.solarMode);
    const record = solarRecordInfo();
    byId('solar-sim-options').hidden = isSolarFilm();
    byId('solar-observation-options').hidden = !isSolarFilm();
    byId('solar-record').value = record.id;
    byId('solar-event').value = state.sunWeatherEvent;
    write('solar-record-details', [record.date, record.wavelength, record.credit, record.description].filter(Boolean).join(' · '));
    byId('solar-record-source').href = record.href;
  }
  updateAlphaTime();
  syncSolarVideo(true);
}

function refreshDiscovery(metrics) {
  const kind = discovery();
  if (!kind) return;
  let title, note, time, marker;
  const progress = state[discoveries[kind]];
  switch (kind) {
    case 'expedition': {
      const current = metrics ?? expeditionAt(state.expeditionTarget, progress);
      title = current.event.name;
      note = current.event.description;
      time = current.date;
      marker = current.event.id;
      write('expedition-date', current.date);
      write('expedition-phase', title);
      write('expedition-evidence', note);
      byId('expedition-source').href = current.event.source ?? expeditionById.get(state.expeditionTarget).source;
      break;
    }
    case 'mission': {
      const current = metrics ?? missionAt(state.missionTarget, progress);
      const event = current.event ?? current.nearestEvent;
      title = event.name;
      note = event.description;
      time = current.date;
      marker = event.id;
      write('mission-date', current.date);
      const geocentric = state.missionTarget === 'explorer-1';
      write('mission-distance-field', geocentric ? '离地高度' : '距太阳');
      write('mission-distance', geocentric ? Math.round(current.altitudeKm ?? current.distanceKm).toLocaleString('zh-CN') + ' km'
        : current.distanceAu.toLocaleString('zh-CN', {maximumFractionDigits: 2}) + ' AU');
      byId('mission-signal-field').hidden = !Number.isFinite(current.signalHours) || geocentric;
      if (Number.isFinite(current.signalHours)) {
        const hours = current.signalHours;
        write('mission-signal', hours >= 1 ? hours.toFixed(1) + ' 小时' : formatElapsed(Math.round(hours * 3600)));
      }
      write('mission-evidence', note);
      const evidence = event.evidence;
      byId('mission-photo').hidden = !evidence?.image;
      if (evidence?.image) {
        const photo = byId('mission-image');
        if (photo.getAttribute('src') !== evidence.image) photo.src = evidence.image;
        photo.alt = evidence.caption;
        byId('mission-photo-source').href = evidence.source;
        write('mission-photo-caption', evidence.caption);
      }
      break;
    }
    case 'eclipse': {
      const reading = metrics ?? eclipseMetrics(state);
      title = reading.phaseLabel + ' · ' + reading.eventLabel;
      note = reading.nearNew ? '比较地月距离：月球视直径更大可出现全食，更小会留下亮环。右侧观测窗为示例地面视点。' : reading.nearFull ? '看地球阴影扫过月面：进入本影会显著变暗，只有半影时变化较轻。' : '月球轨道倾斜约 5.1°，多数新月和满月都从阴影上方或下方经过。';
      time = '第 ' + reading.days.toFixed(2) + ' 天';
      write('eclipse-phase', reading.phaseLabel);
      write('eclipse-outcome', reading.eventLabel);
      const solar = reading.solarObserver;
      write('eclipse-observer-reading', reading.nearNew ? '太阳视直径 ' + solar.sunAngularDiameterDeg.toFixed(3) + '° · 月球 ' + solar.moonAngularDiameterDeg.toFixed(3) + '° · 遮挡太阳 ' + (solar.coverage * 100).toFixed(1) + '%'
        : reading.nearFull ? '月面进入本影 ' + (reading.lunarCoreCover * 100).toFixed(1) + '% · 进入半影区域 ' + (reading.lunarPenCover * 100).toFixed(1) + '%' : '右侧观测窗显示从地球看见的月相。');
      write('eclipse-distance-value', Math.round(reading.distanceKm).toLocaleString('zh-CN') + ' km');
      write('eclipse-node-value', reading.nodeDeg.toFixed(1) + '°');
      break;
    }
    case 'alpha': {
      const {binarySeparationAu, proximaSeparationAu} = alphaCentauriAt(state.alphaYears);
      const inner = state.alphaWindow === 'inner';
      title = inner ? 'A、B 绕共同质心' : '比邻星 C 与 A、B 互绕';
      note = inner ? '内侧双星约 80 年转一圈。两颗星的质量和离质心的距离不同。'
        : '外轨约 55 万年，A、B 同时绕行约 6,900 圈。演示比例放大了双星和内轨，点「播放双星一圈」观察细节。';
      time = '第 ' + Math.round(state.alphaYears).toLocaleString('zh-CN') + ' 年';
      marker = state.alphaWindow;
      write('alpha-binary-separation', binarySeparationAu.toFixed(1));
      write('alpha-proxima-separation', Math.round(proximaSeparationAu).toLocaleString('zh-CN'));
      break;
    }
    case 'solar': {
      const item = solarEventInfo();
      const frame = metrics ?? solarWeatherFrame(item.id, progress);
      title = item.id === 'all' ? item.name : frame.phase;
      note = item.id === 'all' ? '观察太阳自转、活动区和持续向外的粒子流。' : item.description;
      time = '模拟 ' + formatElapsed(item.id === 'all' ? state.days * 86400 : frame.elapsedSeconds);
      marker = item.id;
      const brightness = Number.isFinite(frame.flareIntensity) ? Math.max(0, Math.min(1, frame.flareIntensity)) : 0;
      const reading = item.id === 'spots' ? '黑子已随自转移动 ' + frame.spotTravelDegrees.toFixed(1) + '°'
        : item.id === 'flare' ? '活动区相对亮度 ' + Math.round(brightness * 100) + '%'
        : item.id === 'wind' ? '追踪粒子已前进 ' + Math.round(frame.windDistanceKm).toLocaleString('zh-CN') + ' km' : '';
      byId('solar-measure').hidden = !reading;
      write('solar-measure', reading);
      break;
    }
    case 'film': {
      const record = solarRecordInfo();
      title = 'NASA 实拍 · ' + record.name;
      note = record.date + ' · ' + record.wavelength;
      time = Number.isFinite(video.duration) ? formatElapsed(video.currentTime) + ' / ' + formatElapsed(video.duration) : '准备回放';
      marker = record.id;
      break;
    }
  }
  byId('discovery-progress').value = Math.round(progress * 1000);
  byId('discovery-progress').setAttribute('aria-valuetext', time);
  write('discovery-phase', title);
  write('discovery-time', time);
  for (const button of all('[data-discovery-jump]')) {
    button.setAttribute('aria-current', button.dataset.discoveryKind === kind && button.dataset.discoveryJump === marker ? 'true' : 'false');
  }
  showCanvasFact(title, note);
  updateFullscreenPlayback();
}

function setSolarMode(mode, id, play = false) {
  state.solarMode = mode;
  if (mode === 'observation' && id) {
    state.solarRecord = id;
    state.solarObservationProgress = 0;
  } else if (mode === 'simulation' && id) {
    state.sunWeatherEvent = id;
    state.sunWeatherProgress = 0;
    const input = {spots: 'sun-weather-spots', flare: 'sun-weather-flares', wind: 'sun-weather-wind'}[id];
    if (input) {
      byId(input).checked = true;
      state[solarWeatherInputs[input]] = true;
    }
  }
  state.lessonPlaying = play;
  setupDiscovery();
  refreshStage();
}

function seekDiscovery(progress) {
  const kind = discovery();
  if (!kind) return;
  state.lessonPlaying = false;
  state[discoveries[kind]] = progress;
  if (kind === 'eclipse') resetEclipsePreset();
  updateAlphaTime();
  syncSolarVideo(true);
  refreshDiscovery();
}

function discoveryJump(kind, id) {
  if (kind !== discovery()) return;
  if (kind === 'solar' || kind === 'film') {
    setSolarMode(kind === 'film' ? 'observation' : 'simulation', id, true);
  } else if (kind === 'alpha') {
    state.alphaEpoch = state.alphaYears;
    state.alphaWindow = id;
    state.alphaProgress = 0;
    state.lessonPlaying = true;
    updateAlphaTime();
    refreshDiscovery();
  } else {
    const items = kind === 'expedition' ? expeditionById.get(state.expeditionTarget).events : kind === 'mission' ? currentMissionEvents : eclipseJumps;
    const jump = items.find(item => item.id === id);
    if (jump) seekDiscovery(jump.progress);
  }
}

function changeLaunch(speed, altitude, preset) {
  state.lessonSpeed = speed;
  state.lessonAltitude = altitude;
  state.lessonPreset = preset;
  state.lessonProgress = 0;
  state.lessonPlaying = false;
  refreshLesson();
}

function setClockRange(range) {
  const prior = TIME_RANGES.find((item) => item.id === clock.range);
  const suggested = prior.defaultRate === clock.rate;
  clock.setRange(range);
  if (suggested) clock.setRate(TIME_RANGES.find((item) => item.id === range).defaultRate);
  byId('clock-range').value = clock.range;
  byId('speed').value = String(clock.rate);
  refreshClock();
}

function setMoonView(viewpoint) {
  state.moonView = viewpoint;
  toggle(moonButtons, 'moonView', viewpoint);
  view?.reset(state);
  refreshStage();
}

function readTargetList() {
  write('observation-origin', OBSERVERS[state.observer].title + ' · 观测');
  const {targets} = OBSERVERS[state.observer];
  const images = DEEP_SPACE_IMAGES.filter(item => item.telescope === observatoryNames[state.observer]);
  const permitted = [...targets, ...images.map(item => item.id)];
  if (!permitted.includes(state.target)) {
    state.target = deepFieldsById.has(state.target) && images.length ? images[0].id : targets[0];
  }
  const grouped = new Map();
  for (const id of targets) {
    const item = OBSERVATION_TARGETS[id];
    const label = item.group ?? (item.imageFovDeg ? '星云观测影像' : '地月与太阳');
    if (!grouped.has(label)) { const group = document.createElement('optgroup'); group.label = label; grouped.set(label, group); }
    grouped.get(label).append(new Option(item.title, id));
  }
  const options = [...grouped.values()];
  byId('target').replaceChildren(...options);
  byId('target').value = state.target;
}

function updateObservation() {
  const archive = deepFieldsById.get(state.target);
  const archived = Boolean(archive);
  document.querySelector('label[for="observation-fov"]').hidden = archived;
  document.querySelector('.observation-readouts').hidden = archived;
  byId('observation-description').hidden = archived;
  if (archived) {
    showCanvasFact('', '');
    write('observation-status', '深场观测档案');
    byId('observation-caution').hidden = true;
    byId('observation-source').hidden = true;
    byId('observation-pointing-source').hidden = true;
    return;
  }
  const metrics = observationMetrics(state, stage.clientWidth / Math.max(1, stage.clientHeight));
  const specification = OBSERVATION_TARGETS[state.target];
  const obstruction = metrics.occultation;
  showCanvasFact(obstruction?.total ? '视线被' + OBSERVATION_TARGETS[obstruction.body].title + '遮挡' : '',
    obstruction?.total ? '目标仍在原处。播放或移动时间轴，让观察位置沿轨道离开遮挡区。' : '');
  write('observation-status', metrics.viewKind ?? (metrics.image ? '观测影像' : '位置视角'));
  write('observation-distance', metrics.distanceLabel ?? '—');
  write('observation-angle-label', metrics.image ? '原图视场' : metrics.diameterMeaning ?? '视直径');
  write('observation-angle', metrics.diameterLabel ?? '—');
  write('observation-field', metrics.fovLabel ?? '—');
  write('observation-description', specification.description ?? '');
  write('observation-caution', metrics.caution ?? '');
  byId('observation-caution').hidden = !metrics.caution;
  byId('observation-pointing-source').hidden = !metrics.pointingSource;
  if (metrics.pointingSource) byId('observation-pointing-source').href = metrics.pointingSource;
  const source = byId('observation-source');
  const url = metrics.source ?? specification.source;
  source.hidden = !url;
  if (url && source.getAttribute('href') !== url) source.setAttribute('href', url);
  write('observation-source', metrics.credit || '观测来源');
}

function refreshGlobalTimeControls() {
  const timed = useClock();
  const playback = Boolean(experimentProgress()) && !timed;
  byId('clock-range').disabled = !timed;
  byId('speed').hidden = !timed;
  byId('experiment-rate').hidden = !playback;
  byId('inactive-rate').hidden = timed || playback;
  byId('global-rate').title = timed ? '真实模拟时间与每秒播放时间的比例' : playback ? '调整教学实验或历史回放的播放速度' : state.mode === 'sky' ? '本地天空始终显示当前时间' : '当前场景没有播放时间轴';
  byId('inactive-rate').options[0].textContent = state.mode === 'sky' ? '当前时刻 · 实时' : '此场景不播放';
}

function refreshClock() {
  const timeline = byId('time');
  if (document.activeElement !== timeline || clock.playing) timeline.value = Math.round(clock.position * 1000);
  write('time-output', state.ephemeris && displaysSync()
    ? syncDateFormatter.format(state.ephemeris.epochMs) + ' 北京时间'
    : '已过 ' + formatElapsed(clock.elapsedSeconds));
  refreshSyncStatus();
  write('restart', state.syncEpochMs !== null && displaysSync() ? '回到同步时刻' : '回到起点');
  write('play', clock.playing ? 'Ⅱ 暂停' : '▶ 播放');
  updateFullscreenPlayback();
}

function announceSync(message) {
  clearTimeout(syncFlashTimer);
  const notification = byId('sync-announcement');
  notification.hidden = !message;
  write('sync-announcement', message);
  if (message) syncFlashTimer = setTimeout(() => { notification.hidden = true; }, 6600);
}

function refreshSyncStatus() {
  const synchronized = state.syncEpochMs !== null;
  const visible = synchronized && displaysSync();
  const time = state.ephemeris?.epochMs ?? state.syncEpochMs;
  const status = syncPending ? '同步中' : '同步到现在';
  byId('sync-now').disabled = syncPending || !displaysSync();
  byId('sync-now').setAttribute('aria-busy', String(syncPending));
  byId('sync-now').title = '按设备当前时刻定位行星和月球，并尝试联网更新哈勃与韦布位置';
  write('sync-now', status);
  byId('sync-info').hidden = !visible;
  byId('sync-chip').hidden = !visible;
  stage.dataset.sync = !synchronized ? 'teaching' : syncPending ? 'loading' : (state.liveHubblePosition || state.liveWebbPosition) ? 'tracked' : 'calculated';
  if (!synchronized) {
    delete stage.dataset.syncEpoch;
    return;
  }
  stage.dataset.syncEpoch = String(state.syncEpochMs);
  const date = syncDateFormatter.format(time);
  write('sync-chip', date + ' · 北京时间');
  byId('sync-time').dateTime = new Date(time).toISOString();
  write('sync-time', date + ' 北京时间');
  write('sync-scope', syncFrameOutOfRange ? '已停在近似星历的有效时间范围内。' : visible
    ? '八大行星、地月位置与地球昼夜按时刻计算。' : '这个场景使用自己的实验或回放时间轴。');
  const hubbleTime = state.liveHubblePosition ? syncDateFormatter.format(hubbleRecord.epochMs) : '';
  write('sync-hubble-status', syncPending ? '正在检查 CelesTrak 哈勃轨道根数。'
    : hubbleTime ? '哈勃 · ' + (hubbleRecord.cached ? '缓存测轨根数' : '测轨根数') + '推算。根数历元 ' + hubbleTime
    : hubbleRecord ? '哈勃 · 当前时刻超出短期推算范围，显示教学轨道。'
    : '哈勃 · 未取得可用的根数，显示教学轨道。');
  write('sync-webb-status', syncPending ? '正在检查 Miriade 韦布公开星历。'
    : state.liveWebbPosition ? '韦布 · ' + (webbRecord.cached ? '使用缓存公开星历。' : '使用公开星历。') +
      '参考时刻 ' + syncDateFormatter.format(webbRecord.epochMs)
    : webbRecord ? '韦布 · 当前时刻超出已读星历覆盖，显示教学轨道。'
    : '韦布 · 未取得可用的星历，显示教学轨道。');
}

function updateLiveEphemeris() {
  if (state.syncEpochMs === null || state.mode === 'kuiper') return;
  const time = state.syncEpochMs + Math.round(clock.elapsedSeconds * 1000);
  if (state.ephemeris?.epochMs !== time && !syncFrameOutOfRange) {
    try {
      state.ephemeris = liveEphemerisAt(time);
    } catch (error) {
      if (!(error instanceof RangeError)) throw error;
      clock.setPlaying(false);
      syncFrameOutOfRange = true;
    }
  }
  const epoch = state.ephemeris.epochMs;
  if (lastSatelliteEpoch === epoch && lastHubbleRecord === hubbleRecord && lastWebbRecord === webbRecord) return;
  const hubbleChanged = lastHubbleRecord !== hubbleRecord;
  const webbChanged = lastWebbRecord !== webbRecord || !state.liveWebbTrack;
  lastSatelliteEpoch = epoch;
  lastHubbleRecord = hubbleRecord;
  lastWebbRecord = webbRecord;
  state.liveHubblePosition = hubbleRecord ? hubblePositionAt(hubbleRecord.elements, epoch) : null;
  state.liveWebbPosition = webbRecord ? webbPositionAt(webbRecord, epoch) : null;
  if (webbChanged && webbRecord) {
    const path = [];
    for (const {timeMs, position} of webbRecord.samples) {
      try {
        path.push(toEarthSunFrame(position, liveEphemerisAt(timeMs).planets.earth));
      } catch (error) {
        if (!(error instanceof RangeError)) throw error;
      }
    }
    state.liveWebbTrack = path;
  }
  const bucket = Math.floor(epoch / 7200000);
  if (!state.liveHubblePosition) {
    state.liveHubbleOrbit = null;
    hubbleOrbitBucket = null;
  } else if (hubbleChanged || hubbleOrbitBucket !== bucket) {
    state.liveHubbleOrbit = hubbleOrbitAt(hubbleRecord.elements, epoch);
    hubbleOrbitBucket = bucket;
  }
}

function skyPlaceTitle() {
  const origin = {example: '示例地点', manual: '手动设定', ip: '公网 IP 估算'}[skyPlace.type];
  return skyPlace.name + ' · ' + origin;
}

function skyAngleText(metrics) {
  if (!Number.isFinite(metrics?.azimuthDeg) || !Number.isFinite(metrics.altitudeDeg)) return '';
  const azimuth = Math.round(metrics.azimuthDeg) % 360;
  const compass = ['北', '东北', '东', '东南', '南', '西南', '西', '西北'][Math.round(azimuth / 45) % 8];
  return `朝${compass} ${azimuth}° · 高度 ${Math.round(metrics.altitudeDeg)}°`;
}

function refreshSkyTime() {
  if (!skyFormatter) return;
  const time = byId('sky-time');
  time.dateTime = new Date(state.skyEpochMs).toISOString();
  write('sky-time', skyFormatter.format(state.skyEpochMs));
}

function refreshSkyPlace() {
  skyFormatter = new Intl.DateTimeFormat('zh-CN', {
    timeZone: skyPlace.timezone ?? 'UTC', timeZoneName: 'short',
    year: 'numeric', month: '2-digit', day: '2-digit',
    hour: '2-digit', minute: '2-digit', second: '2-digit', hourCycle: 'h23',
  });
  byId('sky-latitude').value = Number(state.skyLat.toFixed(5));
  byId('sky-longitude').value = Number(state.skyLon.toFixed(5));
  write('sky-place', skyPlaceTitle());
  write('sky-location-type', {example: '示例', manual: '手动', ip: IP_LOCATION_SOURCE}[skyPlace.type]);
  write('sky-location-status', skyPlace.ip ? '公网出口 IP ' + skyPlace.ip : skyPlace.type === 'example'
    ? '正在预览示例位置（北京）。点击画布里的「IP 定位」查看你这里的天空。' : '已按设定坐标更新天空。');
  refreshSkyTime();
}

function selectSkyPlace(place) {
  skyPlace = place;
  state.skyLat = place.lat;
  state.skyLon = place.lon;
  state.skyEpochMs = Date.now();
  refreshSkyPlace();
  view?.reset(state);
}

async function requestSkyLocation() {
  if (skyLookup) return;
  const controller = new AbortController();
  skyLookup = controller;
  const button = byId('sky-locate');
  button.disabled = true;
  button.setAttribute('aria-busy', 'true');
  write('sky-locate', '定位中');
  write('sky-location-status', '正在估算公网出口位置。');
  try {
    const result = await locatePublicIp({signal: controller.signal});
    const name = [...new Set([result.city, result.region, result.country].filter(Boolean))].slice(0, 2).join(' · ');
    selectSkyPlace({...result, name: name || '公网出口附近', type: 'ip'});
    announceSync('已按公网 IP 估算的地点更新天空。');
  } catch (error) {
    if (!controller.signal.aborted) {
      write('sky-location-status', error.message);
      announceSync(error.message);
    }
  } finally {
    skyLookup = undefined;
    button.disabled = false;
    button.removeAttribute('aria-busy');
    write('sky-locate', 'IP 定位');
  }
}

async function captureSky() {
  if (!view || skyPhotoPending || state.mode !== 'sky') return;
  skyPhotoPending = true;
  const button = byId('sky-photo');
  button.disabled = true;
  try {
    state.skyEpochMs = Date.now();
    refreshSkyTime();
    const result = view.render(state, 0);
    const canvas = byId('webgl');
    const shot = document.createElement('canvas');
    shot.width = canvas.width;
    shot.height = canvas.height;
    const context = shot.getContext('2d', {alpha: false});
    context.fillStyle = '#08101f';
    context.fillRect(0, 0, shot.width, shot.height);
    context.drawImage(canvas, 0, 0);
    const title = '模拟天空 · ' + skyPlaceTitle();
    const date = byId('sky-time').textContent;
    const epochMs = state.skyEpochMs;
    const angle = skyAngleText(result?.metrics ?? skyMetrics);
    const caption = [date, angle].filter(Boolean).join(' · ');
    const unit = Math.max(1, shot.width / 1000);
    const inset = 16 * unit;
    const textWidth = shot.width - 4 * inset;
    context.font = `600 ${18 * unit}px "PingFang SC", "Microsoft YaHei", sans-serif`;
    const titleWidth = context.measureText(title).width;
    context.font = `${12 * unit}px "PingFang SC", "Microsoft YaHei", sans-serif`;
    const boxWidth = Math.min(shot.width - 2 * inset, Math.max(titleWidth, context.measureText(caption).width) + 2 * inset);
    const boxY = shot.height - 72 * unit;
    context.fillStyle = '#081523da';
    context.fillRect(inset, boxY, boxWidth, 56 * unit);
    context.fillStyle = '#edf3fa';
    context.font = `600 ${18 * unit}px "PingFang SC", "Microsoft YaHei", sans-serif`;
    context.fillText(title, 2 * inset, boxY + 23 * unit, textWidth);
    context.fillStyle = '#b9ccde';
    context.font = `${12 * unit}px "PingFang SC", "Microsoft YaHei", sans-serif`;
    context.fillText(caption, 2 * inset, boxY + 43 * unit, textWidth);
    const png = await new Promise(resolve => shot.toBlob(resolve, 'image/png'));
    if (state.mode !== 'sky') return;
    if (!png) throw new Error('PNG encoding failed');
    if (skyPhotoUrl) URL.revokeObjectURL(skyPhotoUrl);
    skyPhotoUrl = URL.createObjectURL(png);
    byId('sky-image').src = skyPhotoUrl;
    byId('sky-download').href = skyPhotoUrl;
    byId('sky-download').download = '天空快照-' + new Date(epochMs).toISOString().slice(0, 19).replaceAll(':', '-') + 'Z.png';
    write('sky-photo-caption', caption);
    button.disabled = false;
    button.focus({preventScroll: true});
    byId('sky-photo-dialog').showModal();
  } catch (error) {
    announceSync('天空快照暂时无法生成。请重试。');
    console.error(error);
  } finally {
    skyPhotoPending = false;
    button.disabled = false;
  }
}

async function synchronizeNow() {
  const epochMs = Date.now();
  try {
    state.ephemeris = liveEphemerisAt(epochMs);
  } catch {
    announceSync('这个设备的日期超出星历范围，请确认系统时间。');
    return;
  }
  if (state.syncEpochMs === null) teachingRateBeforeSync = clock.rate;
  state.syncEpochMs = epochMs;
  state.syncEarthLighting = true;
  syncFrameOutOfRange = false;
  clock.reset();
  clock.setRate(1);
  byId('speed').value = '1';
  state.days = 0;
  lastSatelliteEpoch = null;
  updateLiveEphemeris();
  syncPending = true;
  if (!displaysSync()) navigateTo('system');
  refreshStage();
  refreshClock();
  announceSync('日地月与行星已对齐，正在检查哈勃与韦布的公开数据。');
  const controller = new AbortController();
  syncAbort = controller;
  const timeout = setTimeout(() => controller.abort(), 8000);
  try {
    const [hubble, webb] = await Promise.allSettled([
      fetchHubbleElements({signal: controller.signal}),
      fetchWebbEphemeris({signal: controller.signal}),
    ]);
    if (syncAbort !== controller) return;
    hubbleRecord = hubble.status === 'fulfilled' ? hubble.value : null;
    webbRecord = webb.status === 'fulfilled' ? webb.value : null;
  } finally {
    clearTimeout(timeout);
    if (syncAbort === controller) {
      syncAbort = null;
      syncPending = false;
      updateLiveEphemeris();
      refreshSyncStatus();
      const satellites = [state.liveHubblePosition && '哈勃', state.liveWebbPosition && '韦布'].filter(Boolean).join('、');
      announceSync(satellites ? '已对齐现在。' + satellites + '已用公开轨道数据定位。'
        : '已用本机计算对齐行星和月球。望远镜仍显示教学轨道。');
    }
  }
}

function restoreTeachingTime() {
  syncAbort?.abort();
  syncAbort = null;
  syncPending = false;
  syncFrameOutOfRange = false;
  lastSatelliteEpoch = null;
  hubbleOrbitBucket = null;
  Object.assign(state, {syncEpochMs: null, ephemeris: null, syncEarthLighting: false,
    liveHubblePosition: null, liveHubbleOrbit: null, liveWebbPosition: null, liveWebbTrack: null, days: 0});
  clock.reset();
  if (clock.rate === 1 && teachingRateBeforeSync) {
    clock.setRate(teachingRateBeforeSync);
    byId('speed').value = clock.rate;
  }
  byId('longitude').value = state.solarLon;
  write('longitude-output', formatLongitude(state.solarLon));
  announceSync('已恢复教学初始状态。');
  refreshStage();
  refreshClock();
}

function setExplosion(percent, hubble = false) {
  const prefix = hubble ? 'hubble-' : '';
  state[hubble ? 'hubbleExplode' : 'explode'] = percent / 100;
  byId(prefix + 'explode').value = percent;
  write(prefix + 'explode-value', percent + '%');
  write(prefix + 'assembly', percent === 0 ? '已组装' : percent === 100 ? '完全展开' : '部分展开');
  updateAssemblyAction();
}
function updateAssemblyAction() {
  write('canvas-assembly', (state.mode === 'hubble' ? state.hubbleExplode : state.explode) > 0 ? '复装' : '拆解');
}

function setIsolation(on, hubble = false) {
  state[hubble ? 'hubbleIsolate' : 'isolate'] = on;
  byId(hubble ? 'hubble-isolate' : 'isolate').setAttribute('aria-pressed', String(on));
  if (state[hubble ? 'hubblePart' : 'part']) view?.reset(state, state.bodyView);
}

function selectPart(id, selectedMode = 'parts') {
  if (selectedMode === 'hubble') {
    const part = HUBBLE_PARTS[id];
    if (!part) return;
    state.hubblePart = id;
    toggle(hubbleButtons, 'hubblePart', id);
    byId('hubble-isolate').disabled = false;
    write('hubble-part-title', part.title);
    write('hubble-part-description', part.text);
    if (part.internal && state.hubbleExplode < .68) setExplosion(100, true);
    if (state.hubbleIsolate) view?.reset(state);
    return;
  }
  if (!PARTS[id]) return;
  state.part = id;
  if (id !== 'shield') {
    state.layer = 'all';
    byId('layer').value = 'all';
  }
  toggle(partButtons, 'part', id);
  byId('isolate').disabled = false;
  byId('layer').hidden = id !== 'shield';
  write('part-title', PARTS[id].title);
  write('part-description', PARTS[id].text);
  if (state.explode < .68 && ['instruments', 'bus', 'propulsion', 'shield', 'optics'].includes(id)) setExplosion(100);
  if (['bus', 'propulsion', 'electric', 'panels'].includes(id) && state.bodyView !== 'hot') setBodyView('hot');
  if (id === 'instruments' && state.bodyView !== 'back') setBodyView('back');
  if (['primary', 'secondary'].includes(id) && state.bodyView !== 'front') setBodyView('front');
  if (state.isolate) view?.reset(state, state.bodyView);
}

function setBodyView(preset) {
  state.bodyView = preset;
  byId('body-view').value = preset;
  view?.reset(state, preset);
  refreshStage();
}

function updateFullscreenPlayback() {
  const progress = experimentProgress();
  byId('play').disabled = !progress && !useClock();
  write('play', !progress && !useClock() ? '▶ 播放' : (progress ? state.lessonPlaying : clock.playing) ? 'Ⅱ 暂停'
    : progress && state[progress] >= 1 ? '↻ 重播' : '▶ 播放');
}

function setFullscreenPanel(open, moveFocus = false) {
  if (open) controlPanel.close();
  drawerOpen = expanded && open;
  byId('fullscreen-panel').hidden = !drawerOpen;
  const toggleButton = byId('fullscreen-controls');
  toggleButton.setAttribute('aria-expanded', String(drawerOpen));
  write('fullscreen-controls', drawerOpen ? '收起面板' : '控制面板');
  updateFullscreenPlayback();
  if (moveFocus) (drawerOpen ? byId('close-fullscreen-panel') : toggleButton).focus({preventScroll: true});
}

function setImmersive(active) {
  if (active === state.immersive || (active && !expanded)) return;
  state.immersive = active;
  immersivePress = null;
  stage.classList.toggle('is-immersive', active);
  if (active) {
    restoreDrawer = drawerOpen;
    controlPanel.close();
    setFullscreenPanel(false);
    stage.setAttribute('aria-label', '沉浸模式，轻点画面或按空格键恢复控制和标注');
    stage.focus({preventScroll: true});
  } else {
    stage.setAttribute('aria-label', '太阳系三维画布');
    if (expanded) setFullscreenPanel(restoreDrawer);
    byId(expanded ? 'immersive' : 'fullscreen').focus({preventScroll: true});
  }
  view?.resize();
}

function synchronizeFullscreen() {
  const next = document.fullscreenElement === stage || stage.classList.contains('is-expanded');
  if (next !== expanded) {
    controlPanel.close();
    expanded = next;
    if (!expanded) setImmersive(false);
    byId('immersive').hidden = !expanded;
    (expanded ? stage : globalToolbarHome).append(globalToolbar);
    const drawerBody = byId('fullscreen-panel-body');
    for (const {control, origin} of controlsInFullscreen) {
      if (expanded) drawerBody.append(control);
      else origin.after(control);
    }
    byId('fullscreen-controls').hidden = !expanded;
    setFullscreenPanel(false);
  }
  byId('fullscreen').setAttribute('aria-pressed', String(expanded));
  write('fullscreen', expanded ? '退出全屏' : '全屏');
  positionGlobalControls();
  updateFullscreenPlayback();
}

function positionGlobalControls() {
  const bottom = globalToolbar.offsetTop + globalToolbar.offsetHeight + 12;
  stage.style.setProperty('--toolbar-bottom', bottom + 'px');
}
new ResizeObserver(positionGlobalControls).observe(globalToolbar);

async function toggleFullscreen() {
  if (document.fullscreenElement === stage) {
    await document.exitFullscreen();
  } else if (stage.classList.contains('is-expanded')) {
    stage.classList.remove('is-expanded');
    document.documentElement.classList.remove('expanded-canvas');
  } else {
    try {
      if (!stage.requestFullscreen) throw new Error();
      await stage.requestFullscreen();
    } catch {
      stage.classList.add('is-expanded');
      document.documentElement.classList.add('expanded-canvas');
    }
  }
  synchronizeFullscreen();
}

document.addEventListener('navigation-open', () => { if (expanded && drawerOpen) setFullscreenPanel(false); });

document.addEventListener('click', (event) => {
  const jump = event.target.closest('[data-discovery-jump]');
  if (jump) discoveryJump(jump.dataset.discoveryKind, jump.dataset.discoveryJump);
  const focus = event.target.closest('button[data-focus]');
  if (focus?.dataset.focus) navigateFromCanvas(focus.dataset.focus);
  const lesson = event.target.closest('[data-lesson-marker]')?.dataset.lessonMarker;
  if (lesson === 'sun' || lesson === 'earth' || lesson === 'webb') {
    navigateTo({sun: 'body-sun', earth: 'earth-globe', webb: 'webb'}[lesson]);
  } else if (lesson) setLagrangePoint(lesson);
  const neighbor = event.target.closest('[data-neighborhood-marker]')?.dataset.neighborhoodMarker;
  if (neighbor === 'neighbor-sun') navigateTo('body-sun');
  else if (neighbor) setNeighborhoodTarget({
    'neighbor-oort': 'oort', 'neighbor-alpha': state.neighborhoodTarget === 'alpha' ? 'binary' : 'alpha',
    'neighbor-proxima': state.neighborhoodTarget === 'all' ? 'alpha' : 'proxima-b',
    'neighbor-ab-barycenter': 'binary',
    'neighbor-a': state.neighborhoodTarget === 'all' ? 'alpha' : 'binary',
    'neighbor-b': state.neighborhoodTarget === 'all' ? 'alpha' : 'binary',
    'neighbor-planet-b': 'proxima-b',
  }[neighbor]);
});
byId('focus-back').addEventListener('click', () => {
  const previous = focusHistory.pop();
  if (previous) navigateTo(previous, false);
});
scaleButtons.forEach((button) => button.addEventListener('click', () => {
  state.scaleMode = button.dataset.scale;
  state.solarScale = state.scaleMode === 'real' ? 'true' : 'illustrated';
  toggle(scaleButtons, 'scale', state.scaleMode);
  refreshStage();
}));
moonButtons.forEach((button) => button.addEventListener('click', () => setMoonView(button.dataset.moonView)));
partButtons.forEach((button) => button.addEventListener('click', () => selectPart(button.dataset.part)));
hubbleButtons.forEach((button) => button.addEventListener('click', () => selectPart(button.dataset.hubblePart, 'hubble')));
byId('canvas-pan').addEventListener('click', () => {
  state.interaction = state.interaction === 'pan' ? 'rotate' : 'pan';
  view?.setInteraction(state.interaction);
  refreshStage();
});
for (const [id, factor] of [['canvas-zoom-out', 1 / 1.35], ['canvas-zoom-in', 1.35]]) {
  byId(id).addEventListener('click', () => {
    if (displaysDeepSpace()) deepSpaceGallery.zoom(factor);
    else view?.zoom(factor);
  });
}
byId('canvas-assembly').addEventListener('click', () => {
  const hubble = state.mode === 'hubble';
  setIsolation(false, hubble);
  if (!hubble) {
    state.layer = 'all';
    byId('layer').value = 'all';
  }
  setExplosion((hubble ? state.hubbleExplode : state.explode) > 0 ? 0 : 100, hubble);
});
byId('sky-locate').addEventListener('click', requestSkyLocation);
byId('sky-photo').addEventListener('click', captureSky);
byId('sky-photo-close').addEventListener('click', () => byId('sky-photo-dialog').close());
byId('sky-photo-dialog').addEventListener('close', () => {
  if (skyPhotoUrl) URL.revokeObjectURL(skyPhotoUrl);
  skyPhotoUrl = undefined;
  byId('sky-image').removeAttribute('src');
  byId('sky-download').removeAttribute('href');
  if (state.mode === 'sky') byId('sky-photo').focus();
});
byId('sky-coordinates').addEventListener('submit', event => {
  event.preventDefault();
  const lat = byId('sky-latitude').valueAsNumber;
  const lon = byId('sky-longitude').valueAsNumber;
  if (!Number.isFinite(lat) || Math.abs(lat) > 90 || !Number.isFinite(lon) || Math.abs(lon) > 180) return;
  skyLookup?.abort();
  selectSkyPlace({lat, lon, name: lat.toFixed(3) + '°, ' + lon.toFixed(3) + '°', type: 'manual'});
});
all('[data-sky-azimuth]').forEach(button => button.addEventListener('click', () => {
  view?.setSkyDirection(Number(button.dataset.skyAzimuth), Number(button.dataset.skyAltitude));
}));
byId('mission-view').addEventListener('change', event => {
  state.missionView = event.target.value;
  view?.reset(state);
});
byId('discovery-progress').addEventListener('input', event => seekDiscovery(Number(event.target.value) / 1000));
function resetEclipsePreset() { byId('eclipse-preset').value = 'custom'; }
function applyEclipsePreset(id) {
  const preset = ECLIPSE_PRESETS.find(item => item.id === id);
  if (!preset) return;
  byId('eclipse-preset').value = id;
  Object.assign(state, preset.state, {lessonPlaying: false});
  byId('eclipse-distance').value = state.eclipseDistanceKm;
  byId('eclipse-node').value = state.eclipseNodeDeg;
  byId('eclipse-alignment').value = state.eclipseAlignment;
  toggle(all('[data-eclipse-tilt]'), 'eclipseTilt', String(state.eclipseTilt));
  refreshDiscovery();
}
byId('eclipse-preset').addEventListener('change', event => applyEclipsePreset(event.target.value));
byId('eclipse-distance').addEventListener('input', event => {
  state.eclipseDistanceKm = Number(event.target.value); resetEclipsePreset(); refreshDiscovery();
});
byId('eclipse-node').addEventListener('input', event => {
  state.eclipseNodeDeg = Number(event.target.value);
  state.eclipseAlignment = state.eclipseNodeDeg === 0 ? 'aligned' : 'offset';
  byId('eclipse-alignment').value = state.eclipseAlignment;
  resetEclipsePreset(); refreshDiscovery();
});
all('[data-eclipse-tilt]').forEach(button => button.addEventListener('click', () => {
  resetEclipsePreset();
  state.eclipseTilt = button.dataset.eclipseTilt === 'true';
  toggle(all('[data-eclipse-tilt]'), 'eclipseTilt', button.dataset.eclipseTilt);
  refreshDiscovery();
}));
for (const [control, property] of [['eclipse-alignment','eclipseAlignment'], ['eclipse-camera','eclipseCamera']]) {
  byId(control).addEventListener('change', event => {
    state[property] = event.target.value;
    if (property === 'eclipseAlignment') {
      state.eclipseNodeDeg = state.eclipseAlignment === 'aligned' ? 0 : 57;
      byId('eclipse-node').value = state.eclipseNodeDeg;
      resetEclipsePreset();
    }
    if (property === 'eclipseCamera') view?.reset(state);
    refreshDiscovery();
  });
}
all('[data-solar-mode]').forEach(button => button.addEventListener('click', () => setSolarMode(button.dataset.solarMode)));
byId('solar-event').addEventListener('change', event => setSolarMode('simulation', event.target.value, true));
byId('solar-record').addEventListener('change', event => setSolarMode('observation', event.target.value, true));
video.addEventListener('loadedmetadata', () => {
  if (isSolarFilm()) syncSolarVideo(true);
});
video.addEventListener('ended', () => {
  if (!isSolarFilm()) return;
  state.solarObservationProgress = 1;
  state.lessonPlaying = false;
  refreshDiscovery();
});
video.addEventListener('error', () => {
  if (!isSolarFilm()) return;
  state.lessonPlaying = false;
  byId('solar-video-error').hidden = false;
  updateFullscreenPlayback();
});
function setEclipticCamera(id) {
  state.solarPlaneView = id;
  byId('ecliptic-camera').value = id;
  view?.reset(state);
}
byId('ecliptic-camera').addEventListener('change', event => setEclipticCamera(event.target.value));
for (const [id, property] of Object.entries(solarWeatherInputs)) {
  byId(id).addEventListener('change', event => { state[property] = event.target.checked; });
}
byId('escape-camera').addEventListener('change', event => {
  state.escapeCamera = event.target.value;
  view?.reset(state);
});
byId('escape-progress').addEventListener('input', event => seekEscape(Number(event.target.value) / 1000));
function jumpToEscape(id) {
  state.escapeCamera = 'auto';
  byId('escape-camera').value = 'auto';
  seekEscape(escapeSnapshots[id]);
}
all('[data-escape-jump]').forEach(button => button.addEventListener('click', () => jumpToEscape(button.dataset.escapeJump)));
byId('context-knowledge').addEventListener('click', event => {
  const preset = event.target.closest('button[data-demo]')?.dataset.demo;
  if (!preset) return;
  if (isEclipseLab()) {
    applyEclipsePreset(preset);
    view?.reset(state);
  } else if (isSpeedExperiment()) {
    changeLaunch(earthLaunchPreset(preset, state.lessonAltitude), state.lessonAltitude, preset);
    state.lessonPlaying = true;
    updateFullscreenPlayback();
  } else if (isEscapeComparison()) jumpToEscape(preset);
  else if (inSolarWeather()) setSolarMode('simulation', preset, true);
  else if (state.showEcliptic) setEclipticCamera(preset);
  else if (state.lesson === 'lagrange') setLagrangePoint(preset);
  revealCanvas();
});
byId('lagrange-point').addEventListener('change', event => setLagrangePoint(event.target.value));
byId('launch-altitude').addEventListener('input', event => {
  const altitude = Number(event.target.value);
  const speed = state.lessonPreset ? earthLaunchPreset(state.lessonPreset, altitude) : state.lessonSpeed;
  changeLaunch(speed, altitude, state.lessonPreset);
});
byId('launch-speed').addEventListener('input', event => changeLaunch(Number(event.target.value), state.lessonAltitude, ''));
presetButtons.forEach(button => button.addEventListener('click', () => {
  const {speedPreset} = button.dataset;
  changeLaunch(earthLaunchPreset(speedPreset, state.lessonAltitude), state.lessonAltitude, speedPreset);
}));
byId('launch-progress').addEventListener('input', event => {
  state.lessonPlaying = false;
  state.lessonProgress = Number(event.target.value) / 1000;
  refreshLaunchProgress();
});
byId('reset-view').addEventListener('click', () => {
  if (displaysDeepSpace()) {
    deepSpaceGallery.reset();
  } else if (state.mode === 'observe') {
    state.observationFov = 'fit';
    byId('observation-fov').value = 'fit';
  } else view?.reset(state, state.bodyView);
});
byId('fullscreen').addEventListener('click', toggleFullscreen);
byId('immersive').addEventListener('click', () => setImmersive(true));
// OrbitControls still receives drags and pinches. Only a single, stationary
// press restores the UI. Consume its click before any scene actions can fire.
stage.addEventListener('pointerdown', event => {
  if (!state.immersive) return;
  immersivePress = event.isPrimary && event.button === 0 ? event : null;
}, true);
function trackImmersivePress(event) {
  if (!immersivePress) return;
  if (event.pointerId !== immersivePress.pointerId ||
    Math.hypot(event.clientX - immersivePress.clientX, event.clientY - immersivePress.clientY) > 6) immersivePress = null;
}
stage.addEventListener('pointermove', trackImmersivePress, true);
stage.addEventListener('pointerup', trackImmersivePress, true);
stage.addEventListener('pointercancel', () => { immersivePress = null; }, true);
stage.addEventListener('click', event => {
  if (!state.immersive) return;
  event.stopImmediatePropagation();
  event.preventDefault();
  if (immersivePress || !event.detail) setImmersive(false);
}, true);
byId('fullscreen-controls').addEventListener('click', () => setFullscreenPanel(!drawerOpen, true));
byId('close-fullscreen-panel').addEventListener('click', () => setFullscreenPanel(false, true));
document.addEventListener('fullscreenchange', synchronizeFullscreen);
window.addEventListener('keydown', (event) => {
  if (state.immersive && ['Escape', 'Enter', ' ', 'Tab'].includes(event.key)) {
    event.preventDefault();
    setImmersive(false);
  } else if (event.key === 'Escape' && stage.classList.contains('is-expanded')) void toggleFullscreen();
});

byId('body-view').addEventListener('change', (event) => setBodyView(event.target.value));
byId('light').addEventListener('change', (event) => { state.light = event.target.value; });
byId('hubble-light').addEventListener('change', (event) => { state.hubbleLight = event.target.value; });
byId('hubble-view').addEventListener('change', (event) => {
  state.hubbleView = event.target.value;
  view?.reset(state);
  refreshStage();
});
for (const isHubble of [false, true]) {
  const prefix = isHubble ? 'hubble-' : '';
  const isolated = isHubble ? 'hubbleIsolate' : 'isolate';
  byId(prefix + 'explode').addEventListener('input', (event) => setExplosion(Number(event.target.value), isHubble));
  byId(prefix + 'expand').addEventListener('click', () => {
    setIsolation(false, isHubble);
    setExplosion(100, isHubble);
  });
  byId(prefix + 'assemble').addEventListener('click', () => {
    setIsolation(false, isHubble);
    if (!isHubble) {
      state.layer = 'all';
      byId('layer').value = 'all';
    }
    setExplosion(0, isHubble);
  });
  byId(prefix + 'isolate').addEventListener('click', () => setIsolation(!state[isolated], isHubble));
}
byId('layer').addEventListener('change', (event) => {
  state.layer = event.target.value;
  if (state.isolate) view?.reset(state, state.bodyView);
});
byId('markers').addEventListener('change', refreshStage);
for (const input of ['clouds', 'grid']) {
  byId(input).addEventListener('change', (event) => { state[input] = event.target.checked; });
}
byId('longitude').addEventListener('input', (event) => {
  state.syncEarthLighting = false;
  state.solarLon = Number(event.target.value);
  write('longitude-output', formatLongitude(state.solarLon));
});
byId('moon-sun').addEventListener('input', (event) => {
  state.moonSunLon = Number(event.target.value);
  write('moon-sun-output', formatLongitude(state.moonSunLon));
});
byId('moon-relief').addEventListener('change', (event) => { state.moonRelief = event.target.checked; });
readTargetList();
byId('target').addEventListener('change', (event) => {
  state.target = event.target.value;
  if (OBSERVATION_TARGETS[state.target]?.group && !customClocks.has(clock)) setClockRange('month');
  refreshStage();
});
byId('observation-fov').addEventListener('change', (event) => {
  const {value} = event.target;
  state.observationFov = value === 'fit' ? value : Number(value);
});

for (const id of ['play']) {
  byId(id).addEventListener('click', () => {
    const progress = experimentProgress();
    if (progress) {
      const restart = state[progress] >= 1;
      if (restart) state[progress] = 0;
      state.lessonPlaying = !state.lessonPlaying;
      syncSolarVideo(restart);
      updateAlphaTime();
      if (discovery()) refreshDiscovery();
      else if (isEscapeComparison()) refreshEscapeFrame();
      else refreshLaunchProgress();
    } else {
      clock.setPlaying(!clock.playing);
      refreshClock();
    }
  });
}
byId('sync-now').addEventListener('click', synchronizeNow);
byId('sync-revert').addEventListener('click', restoreTeachingTime);
byId('restart').addEventListener('click', () => {
  clock.reset();
  syncFrameOutOfRange = false;
  updateLiveEphemeris();
  refreshClock();
});
byId('clock-range').addEventListener('change', (event) => {
  customClocks.add(clock);
  setClockRange(event.target.value);
});
byId('experiment-rate').addEventListener('change', event => {
  state.experimentRate = Number(event.target.value);
  video.playbackRate = state.experimentRate;
});
byId('speed').addEventListener('change', (event) => {
  customClocks.add(clock);
  clock.setRate(Number(event.target.value));
  refreshClock();
});
byId('time').addEventListener('input', (event) => {
  clock.seek(Number(event.target.value) / 1000);
  syncFrameOutOfRange = false;
  updateLiveEphemeris();
  refreshClock();
});

function updateOrbitMetrics() {
  const {moon, webb} = geocentricPositions(state, true);
  write('webb-distance', (distance(webb) / 10000).toFixed(1));
  write('moon-distance', (distance(moon) / 10000).toFixed(1));
  write('halo-distance', (distance([webb[0] - L2_DISTANCE, webb[1], webb[2]]) / 10000).toFixed(1));
  const position = state.liveHubblePosition;
  const record = position ? hubbleRecord : null;
  const speed = record ? hubbleSpeedAt(record.elements, state.ephemeris.epochMs) ?? HUBBLE_SPEED : HUBBLE_SPEED;
  write('hubble-altitude', position ? Math.round(distance(position) - EARTH_RADIUS) : HUBBLE_ALTITUDE);
  write('hubble-speed', speed.toFixed(2));
  write('hubble-inclination', record?.inclinationDeg?.toFixed(1) ?? HUBBLE_INCLINATION);
  write('hubble-period', (record?.periodMinutes ?? HUBBLE_PERIOD * MINUTES_PER_DAY).toFixed(1));
}

byId('clock-range').value = clock.range;
byId('model-retry').addEventListener('click', () => view?.retryModel?.());
byId('speed').value = String(clock.rate);
refreshClock();
navigateTo(resolveLocation(location.hash.slice(1), state)?.id ?? 'system', false);

try {
  view = await createView(byId('webgl'), stage, byId('part-marker'), markerSets, byId('scale-bar'), {
    onPartSelected: selectPart, onPlanetSelected: setSolarPlanet, onNeighborhoodSelected: setNeighborhoodTarget,
    onLessonSelected: setLagrangePoint, onGiantSelected: setGiantMoonTarget,
    onModelStatus: updateModelStatus,
  });
  view.setInteraction(state.interaction);
  byId('stage-status').hidden = true;
  stage.dataset.ready = 'true';
  byId('sky-photo').disabled = false;
  const resize = new ResizeObserver(() => view.resize());
  resize.observe(stage);
  let time = performance.now();
  let hudAt = -1000;
  let skyHudAt = -1000;
  function frame(now) {
    const elapsed = now - time;
    if (elapsed < 1000 / 41) {
      requestAnimationFrame(frame);
      return;
    }
    time = now;
    if (useClock()) clock.advance(elapsed / 1000);
    updateLiveEphemeris();
    const progress = experimentProgress();
    if (isSolarFilm()) {
      if (video.duration > 0 && state.lessonPlaying) state.solarObservationProgress = video.currentTime / video.duration;
    } else if (progress && state.lessonPlaying) {
      const playbackDuration = playbackLengths[progress] ?? (solarEventInfo().playSeconds || 21) * 1000;
      if (isEclipseLab()) resetEclipsePreset();
      state[progress] = Math.min(1, state[progress] + Math.min(elapsed, 250) * state.experimentRate / playbackDuration);
      if (state[progress] >= 1) state.lessonPlaying = false;
    }
    state.days = inSolarWeather() ? state.sunWeatherProgress * (solarEventInfo().durationDays || 27) : clock.days;
    if (inAlpha()) updateAlphaTime();
    if (state.mode === 'sky' && Math.abs(Date.now() - state.skyEpochMs) >= 1000) {
      state.skyEpochMs = Date.now();
      refreshSkyTime();
    }
    const result = displaysDeepSpace() ? null : view.render(state, Math.min(elapsed / 1000, .10));
    if (state.mode === 'sky' && now - skyHudAt >= 100) {
      skyMetrics = result?.metrics;
      write('sky-view-angle', skyAngleText(skyMetrics));
      const {twilight, sunAltitudeDeg} = skyMetrics ?? {};
      write('sky-conditions', Number.isFinite(sunAltitudeDeg) && twilight
        ? twilight + ' · 太阳高度 ' + sunAltitudeDeg.toFixed(1) + '°' : '');
      skyHudAt = now;
    }
    if (isSpeedExperiment()) refreshLaunchProgress(result?.metrics);
    if (discovery() && now - hudAt >= 100) {
      refreshDiscovery(result?.metrics);
      hudAt = now;
    }
    if (isEscapeComparison() && now - hudAt >= 85) {
      refreshEscapeFrame(result?.metrics);
      hudAt = now;
    }
    if (useClock() && now - hudAt >= 85) {
      refreshClock();
      if (state.mode === 'orbit' && ['halo', 'hubble', 'moon', 'full'].includes(state.crop)) updateOrbitMetrics();
      if (inEarthAtlas() && state.syncEarthLighting && state.ephemeris) {
        byId('longitude').value = Math.round(state.ephemeris.subsolarLongitudeDeg);
        write('longitude-output', formatLongitude(Math.round(state.ephemeris.subsolarLongitudeDeg)) + ' · 当前');
      }
      else if (state.mode === 'observe') updateObservation();
      hudAt = now;
    }
    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
} catch (error) {
  write('stage-status', '无法初始化三维场景。请在支持 WebGL 2 的浏览器中打开。');
  console.error(error);
}
