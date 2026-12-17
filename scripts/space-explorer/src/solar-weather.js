import {frameHeight, frameChanged, updateOrbit} from './camera-frame.js';
import {addCelestialSky} from './celestial-sky.js';
import * as T from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
import {rng} from '../vendor/teardown/util.js';
import {SUN_RADIUS, TAU, wrap} from './dynamics.js';
import {makeSun} from './sun-visualization.js';

export const SOLAR_WEATHER_MARKERS = [
  {id: 'weather-spots', name: '太阳黑子', color: '#fbc88b', offset: [-74, -26]},
  {id: 'weather-flare', name: '耀斑活跃区', color: '#ff9575', offset: [12, -25]},
  {id: 'weather-wind', name: '太阳风 · 向外流动', color: '#8acfff', offset: [11, 9]},
];

export const SOLAR_WEATHER_SOURCES = [
  {title: '太阳黑子 · NASA', href: 'https://science.nasa.gov/sun/sunspots/'},
  {title: '太阳耀斑 · NASA', href: 'https://science.nasa.gov/sun/solar-storms-and-flares/'},
  {title: '太阳风 · NASA', href: 'https://science.nasa.gov/sun/what-is-the-solar-wind/'},
];

const SECONDS_PER_DAY = 86_400;
const windSpeed = 400;
const windStart = 1.17;
const windEnd = 4.0;
const windDurationDays = (windEnd - windStart) * SUN_RADIUS / windSpeed / SECONDS_PER_DAY;

export const SOLAR_WEATHER_EVENTS = [
  {id: 'all', name: '太阳活动总览', durationDays: 0, playSeconds: 0,
    description: '用共享时钟查看太阳自转、局部活跃区与连续流出的太阳风。'},
  {id: 'spots', name: '追踪同一个黑子', durationDays: 12, playSeconds: 16,
    description: '沿日面追踪同一组黑子。标记每隔两天留下一个位置。'},
  {id: 'flare', name: '回放一次耀斑', durationDays: 3 / 24, playSeconds: 15,
    description: '观察同一活动区在几小时内增亮、达到峰值，再缓慢减弱。'},
  {id: 'wind', name: '跟随太阳风', durationDays: windDurationDays, playSeconds: 15,
    description: '追踪一团持续向外流动的带电粒子。标记采用 400 km/s 的恒速作示范。'},
];

function flarePulse(progress) {
  const rise = T.MathUtils.smoothstep(progress, .16, .33);
  return rise * Math.exp(-Math.max(0, progress - .33) * 6.1);
}

export function solarWeatherFrame(eventId, progress = 0) {
  const event = SOLAR_WEATHER_EVENTS.find(({id}) => id === eventId) ?? SOLAR_WEATHER_EVENTS[0];
  const p = Number.isFinite(progress) ? T.MathUtils.clamp(progress, 0, 1) : 0;
  const elapsedSeconds = event.durationDays * SECONDS_PER_DAY * p;
  const phase = event.id === 'spots' ? (p < .25 ? '从日面边缘出现' : p < .73 ? '穿过可见日面' : '向另一侧边缘移动')
    : event.id === 'flare' ? (p < .16 ? '活动区' : p < .33 ? '快速增亮' : p < .65 ? '峰值后衰减' : '降至余辉')
    : event.id === 'wind' ? (p < .06 ? '从日冕流出' : p < .88 ? '持续向外传播' : '离开近太阳视野')
    : '太阳活动总览';
  return {
    event: event.id, phase, progress: p, elapsedSeconds, durationSeconds: event.durationDays * SECONDS_PER_DAY,
    spotTravelDegrees: event.id === 'spots' ? 360 * event.durationDays * p / 25.38 : null,
    flareIntensity: event.id === 'flare' ? flarePulse(p) : 0,
    windDistanceKm: event.id === 'wind' ? elapsedSeconds * windSpeed : null,
    windSpeedKmS: event.id === 'wind' ? windSpeed : null,
  };
}

const up = new T.Vector3(0, 1, 0);
const center = new T.Vector3();
const defaultDirection = new T.Vector3(.07, .13, 1).normalize();
const windDirection = new T.Vector3(-.244, .907, .33).normalize();
const spotStartDays = -3.32;
const primarySpots = [[-.48, .20, .85], [.68, -.27, .76], [.20, .29, -.90]].map(point =>
  new T.Vector3(...point).normalize().multiplyScalar(1.012));

// These independent teaching events repeat on a compressed schedule. Their
// local arch geometry and intensity are illustrative, not an observed eruption.
const activeRegions = [
  {direction: [ .83, .29, .42], height: .37, width: .26, period: .62, offset: .024},
  {direction: [-.73,-.30, .61], height: .25, width: .21, period: .48, offset: .331},
  {direction: [-.16, .18,-.97], height: .29, width: .22, period: .77, offset: .402},
];

function makeHaloTexture() {
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = 128;
  const ctx = canvas.getContext('2d');
  const glow = ctx.createRadialGradient(64, 64, 0, 64, 64, 64);
  glow.addColorStop(0, 'rgba(255, 255, 245, .95)');
  glow.addColorStop(.12, 'rgba(255, 197, 124, .75)');
  glow.addColorStop(.45, 'rgba(255, 102, 64, .28)');
  glow.addColorStop(1, 'rgba(255, 90, 58, 0)');
  ctx.fillStyle = glow;
  ctx.fillRect(0, 0, 128, 128);
  const texture = new T.CanvasTexture(canvas);
  texture.colorSpace = T.SRGBColorSpace;
  return texture;
}

function flareArch(anchor, across, side, region, variation) {
  const lean = (variation - 2) * .063;
  const spread = region.width * (.75 + .16 * variation);
  const apex = region.height * (.69 + .15 * variation);
  const points = Array.from({length: 37}, (_, index) => {
    const fraction = index / 36;
    const arc = Math.sin(fraction * Math.PI);
    return anchor.clone()
      .addScaledVector(across, spread * (fraction - .5) * 2)
      .addScaledVector(side, lean + Math.sin(fraction * TAU) * .048 * arc)
      .normalize().multiplyScalar(1.008 + apex * arc ** .91);
  });
  const curve = new T.CatmullRomCurve3(points);
  const core = new T.Mesh(new T.TubeGeometry(curve, 46, .0046, 6, false), new T.MeshBasicMaterial({
    color: variation % 2 ? '#ffb87f' : '#ffe0b1',
    transparent: true, depthWrite: false, blending: T.AdditiveBlending, toneMapped: false,
  }));
  const rim = new T.Mesh(new T.TubeGeometry(curve, 46, .014, 6, false), new T.MeshBasicMaterial({
    color: '#fa623d', transparent: true, depthWrite: false, blending: T.AdditiveBlending, toneMapped: false,
  }));
  return {core, rim, curve, peak: points[18]};
}

function createFlare(region, haloTexture) {
  const normal = new T.Vector3(...region.direction).normalize();
  const across = new T.Vector3().crossVectors(up, normal).normalize()
    .applyAxisAngle(normal, Math.PI * .36);
  const side = new T.Vector3().crossVectors(normal, across).normalize();
  const group = new T.Group();
  const arches = Array.from({length: 5}, (_, index) => flareArch(normal, across, side, region, index));
  for (const {core, rim} of arches) group.add(rim, core);
  const burst = new T.Sprite(new T.SpriteMaterial({
    map: haloTexture, transparent: true, depthWrite: false, blending: T.AdditiveBlending, toneMapped: false,
  }));
  burst.position.copy(normal).multiplyScalar(1.036);
  burst.scale.setScalar(.45);
  burst.renderOrder = 2;
  group.add(burst);
  const peak = arches[3].peak;
  const knots = arches.map(({curve}) => {
    const knot = new T.Sprite(new T.SpriteMaterial({
      map: haloTexture, color: '#ffd2ae', transparent: true, depthWrite: false,
      blending: T.AdditiveBlending, toneMapped: false,
    }));
    knot.scale.setScalar(.12);
    knot.renderOrder = 3;
    group.add(knot);
    return {curve, knot};
  });
  let strength = 0;
  return {
    group,
    normal,
    peak,
    get strength() { return strength; },
    update(days, forcedStrength) {
      const age = wrap(days + region.offset, region.period);
      const rise = T.MathUtils.smoothstep(age, .004, .022);
      strength = forcedStrength ?? (rise * Math.exp(-Math.max(0, age - .022) / .040));
      burst.scale.setScalar(.22 + strength * .72);
      burst.material.opacity = .035 + strength * .955;
      arches.forEach(({core, rim}, index) => {
        const weight = .55 + .39 * (.5 + .5 * Math.sin(index * 7.6 - age * 31));
        core.material.opacity = .13 + strength * (.45 + weight * .22);
        rim.material.opacity = .045 + strength * weight * .34;
      });
      for (const [index, {curve, knot}] of knots.entries()) {
        const fraction = wrap(age * 6.4 + index * .28, 1);
        curve.getPoint(fraction, knot.position);
        knot.material.opacity = strength * Math.sin(fraction * Math.PI) ** 2;
        knot.visible = strength > .05;
      }
    },
  };
}

function windGeometry(count, segments) {
  const random = rng(4318);
  const start = [];
  const tail = [];
  const stationary = [];
  for (let i = 0; i < count; i++) {
    const theta = random() * TAU;
    const y = 2 * random() - 1;
    const phase = random();
    const speedFactor = .61 + .72 * random();
    for (const index of segments ? [0, 1] : [0]) {
      stationary.push(0, 0, 0);
      start.push(theta, y, phase, speedFactor);
      tail.push(index);
    }
  }
  const geometry = new T.BufferGeometry();
  geometry.setAttribute('position', new T.Float32BufferAttribute(stationary, 3));
  geometry.setAttribute('windSeed', new T.Float32BufferAttribute(start, 4));
  geometry.setAttribute('tail', new T.Float32BufferAttribute(tail, 1));
  return geometry;
}

function createWind(count, segments) {
  const material = new T.ShaderMaterial({
    uniforms: {days: {value: 0}, speed: {value: 8.2}, pixelRatio: {value: 1}},
    vertexShader: `
      uniform float days;
      uniform float pixelRatio;
      uniform float speed;
      attribute vec4 windSeed;
      attribute float tail;
      varying float alpha;
      void main() {
        // Parcels flow away from the Sun. Their visible travel extends only a
        // few solar radii. Dissolve them before resetting the illustrative stream.
        float progress = fract(windSeed.z + days * speed * windSeed.w);
        float radial = 1.13 + progress * 2.78 - tail * (.016 + windSeed.z * .05);
        float equatorial = sqrt(1. - windSeed.y * windSeed.y);
        vec3 direction = vec3(cos(windSeed.x) * equatorial, windSeed.y, sin(windSeed.x) * equatorial);
        gl_Position = projectionMatrix * modelViewMatrix * vec4(radial * direction, 1.);
        float density = .58 + .42 * sin(windSeed.x * 4. + windSeed.y * 2. + days * .248);
        alpha = smoothstep(0., .11, progress) * (1. - smoothstep(.65, 1., progress))
          * (.20 + .43 * density) * (1. - tail * .92);
        gl_PointSize = pixelRatio * (1.55 + windSeed.z * 2.);
      }`,
    fragmentShader: `
      varying float alpha;
      void main() {
        float profile = ${segments ? '1.' : '1. - smoothstep(.12, .50, length(gl_PointCoord - .5))'};
        gl_FragColor = vec4(.24, .69, .99, alpha * profile);
        #include <colorspace_fragment>
      }`,
    transparent: true, depthWrite: false, blending: T.AdditiveBlending, toneMapped: false,
  });
  const item = segments ? new T.LineSegments(windGeometry(count, true), material) : new T.Points(windGeometry(count, false), material);
  item.frustumCulled = false;
  return item;
}

function surveyRing(color) {
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = 128;
  const ctx = canvas.getContext('2d');
  ctx.strokeStyle = color;
  ctx.lineWidth = 2.8;
  ctx.shadowColor = color;
  ctx.shadowBlur = 7;
  for (let segment = 0; segment < 4; segment++) {
    const angle = Math.PI / 4 + segment * Math.PI / 2;
    ctx.beginPath();
    ctx.arc(64, 64, 37, angle + .18, angle + Math.PI / 2 - .18);
    ctx.stroke();
  }
  const texture = new T.CanvasTexture(canvas);
  texture.colorSpace = T.SRGBColorSpace;
  return texture;
}

function makeSolarPoint() {
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = 32;
  const ctx = canvas.getContext('2d');
  const glow = ctx.createRadialGradient(16, 16, 0, 16, 16, 16);
  glow.addColorStop(0, 'rgba(248,255,255,1)');
  glow.addColorStop(.2, 'rgba(176,243,255,1)');
  glow.addColorStop(.5, 'rgba(95,197,255,.47)');
  glow.addColorStop(1, 'rgba(92,198,255,0)');
  ctx.fillStyle = glow;
  ctx.fillRect(0, 0, 32, 32);
  return new T.CanvasTexture(canvas);
}

function trackingDot(texture, scale) {
  const sprite = new T.Sprite(new T.SpriteMaterial({
    map: texture, transparent: true, depthWrite: false, toneMapped: false,
  }));
  sprite.scale.setScalar(scale);
  sprite.renderOrder = 3;
  return sprite;
}

function makeTrace(route, segments, color) {
  const points = Array.from({length: segments + 1}, (_, i) => route(i / segments));
  const geometry = new T.BufferGeometry().setFromPoints(points);
  const line = new T.Line(geometry, new T.LineBasicMaterial({
    color, transparent: true, opacity: .59, toneMapped: false, depthWrite: false,
  }));
  return {line, show(progress) { geometry.setDrawRange(0, Math.floor(progress * segments) + 1); }};
}

const spotPositionAt = (fraction) => {
  const elapsedDays = SOLAR_WEATHER_EVENTS[1].durationDays * fraction;
  return primarySpots[0].clone().applyAxisAngle(up, (spotStartDays + elapsedDays) / 25.38 * TAU);
};

export function createSolarWeather(renderer, canvas) {
  const scene = new T.Scene();
  addCelestialSky(scene);
  const sun = makeSun(1);
  const windPoints = createWind(750, false);
  const windStreaks = createWind(390, true);
  const spotTrace = makeTrace(spotPositionAt, 96, '#91eaff');
  const spotRing = trackingDot(surveyRing('#b7f3ff'), .28);
  const tickTexture = makeSolarPoint();
  const spotTicks = Array.from({length: 7}, (_, i) => {
    const tick = trackingDot(tickTexture, .058);
    tick.position.copy(spotPositionAt(i / 6));
    return tick;
  });
  const windRing = trackingDot(surveyRing('#8ce6ff'), .29);
  const windKnot = trackingDot(tickTexture, .17);
  const windTrace = makeTrace(
    fraction => windDirection.clone().multiplyScalar(T.MathUtils.lerp(windStart, windEnd, fraction)),
    110, '#77dcff',
  );
  const activity = new T.Group();
  const haloTexture = makeHaloTexture();
  const flares = activeRegions.map((region) => createFlare(region, haloTexture));
  for (const {group} of flares) activity.add(group);
  scene.add(sun.group, windPoints, windStreaks, activity, spotTrace.line, spotRing, ...spotTicks, windTrace.line, windRing, windKnot);

  const camera = new T.OrthographicCamera(-1, 1, 1, -1, .05, 100);
  const controls = new OrbitControls(camera, canvas);
  controls.enableDamping = true;
  controls.dampingFactor = .15;
  controls.enablePan = false;
  controls.enabled = false;
  controls.minZoom = .52;
  controls.maxZoom = 5;

  const vector = new T.Vector3();
  const projected = new T.Vector3();
  const sight = new T.Vector3();
  const windLabel = new T.Vector3(-1.72, -.82, .32);
  let lastSize = [0, 0];
  let currentEvent = '';

  function resize(width, height) {
    const windFocus = currentEvent === 'wind';
    const spotFocus = currentEvent === 'spots';
    const heightSpan = windFocus ? 6.4 : spotFocus ? 3.13 : 3.9;
    const minimumWidth = windFocus ? 3.75 : spotFocus ? 2.72 : 3.76;
    const safeHeight = frameHeight(camera, canvas, width, height);
    const span = Math.max(minimumWidth, heightSpan * width / safeHeight);
    camera.left = -span / 2;
    camera.right = span / 2;
    camera.top = span * height / width / 2;
    camera.bottom = -camera.top;
    camera.updateProjectionMatrix();
    lastSize = [width, height];
  }

  function reset(state, width, height) {
    controls.enableDamping = false;
    controls.update();
    controls.enableDamping = true;
    currentEvent = solarWeatherFrame(state.sunWeatherEvent).event;
    controls.target.copy(center);
    if (currentEvent === 'wind') controls.target.set(-.3, 1.22, .15);
    else if (currentEvent === 'flare') controls.target.set(.22, .06, 0);
    camera.position.copy(defaultDirection).multiplyScalar(9).add(controls.target);
    camera.zoom = 1;
    controls.update();
    resize(width, height);
  }

  function labels(width, height, bits, activityFrame) {
    camera.getWorldDirection(sight).negate();
    const rotation = sun.surface.rotation.y;
    let strongestFlare;
    let flareScore = 0;
    if (bits.flares) {
      for (const flare of flares) {
        if (!flare.group.visible) continue;
        const facing = vector.copy(flare.normal).applyAxisAngle(up, rotation).dot(sight);
        const score = facing > -.14 ? (.28 + flare.strength) * (1.35 - Math.abs(facing - .45)) : 0;
        if (score > flareScore) {
          strongestFlare = flare;
          flareScore = score;
        }
      }
    }
    const trackingSpot = activityFrame.event === 'spots';
    const trackingWind = activityFrame.event === 'wind';
    const spot = bits.spots && (trackingSpot
      ? vector.copy(primarySpots[0]).applyAxisAngle(up, rotation).dot(sight) > .13 && primarySpots[0]
      : primarySpots.find((point) => vector.copy(point).applyAxisAngle(up, rotation).dot(sight) > .42));
    const points = [spot, strongestFlare?.peak, bits.wind && (trackingWind ? windRing.position : windLabel)];
    return SOLAR_WEATHER_MARKERS.map((marker, index) => {
      if (!points[index]) return {...marker, visible: false};
      projected.copy(points[index]);
      if (index < 2) projected.applyAxisAngle(up, rotation);
      projected.project(camera);
      const name = index === 0 && trackingSpot ? '同一组黑子' : index === 2 && trackingWind ? '追踪中的粒子群' : marker.name;
      const offset = index === 0 && trackingSpot ? [10, -33] : marker.offset;
      return {
        ...marker, name, offset, x: width * (1 + projected.x) / 2, y: height * (1 - projected.y) / 2,
        visible: Number.isFinite(projected.x) && Math.abs(projected.x) < .93 && Math.abs(projected.y) < .89,
      };
    });
  }

  function currentScale(width) {
    const span = (camera.right - camera.left) / camera.zoom;
    const length = [2, 1, .5, .2].find((radius) => radius / span < .23) ?? .1;
    return {width: length / span * width, label: Math.round(length * SUN_RADIUS).toLocaleString('zh-CN') + ' km'};
  }

  return {
    setEnabled(enabled) { controls.enabled = enabled; },
    setInteraction(mode) {
      const pan = mode === 'pan';
      controls.enablePan = pan;
      controls.mouseButtons.LEFT = pan ? T.MOUSE.PAN : T.MOUSE.ROTATE;
      controls.touches.ONE = pan ? T.TOUCH.PAN : T.TOUCH.ROTATE;
    },
    zoom(factor) {
      if (!Number.isFinite(factor) || factor <= 0) return;
      camera.zoom = T.MathUtils.clamp(camera.zoom * factor, controls.minZoom, controls.maxZoom);
      camera.updateProjectionMatrix();
    },
    reset,
    render(state, width, height) {
      const frame = solarWeatherFrame(state.sunWeatherEvent, state.sunWeatherProgress);
      if (!lastSize[0] || currentEvent !== frame.event) reset(state, width, height);
      else if (lastSize[0] !== width || lastSize[1] !== height || frameChanged(camera, canvas)) resize(width, height);
      const focused = frame.event !== 'all';
      const spotFocus = frame.event === 'spots';
      const flareFocus = frame.event === 'flare';
      const windFocus = frame.event === 'wind';
      const localDays = frame.elapsedSeconds / SECONDS_PER_DAY;
      const days = !focused ? state.days ?? 0 : spotFocus ? spotStartDays + localDays : localDays;
      const bits = {
        spots: state.sunWeatherSpots !== false && (!focused || spotFocus || flareFocus),
        flares: state.sunWeatherFlares !== false && (!focused || flareFocus),
        wind: state.sunWeatherWind !== false && (!focused || windFocus),
      };
      sun.update(days);
      sun.setSpotsVisible(bits.spots);
      activity.visible = bits.flares;
      activity.rotation.y = sun.surface.rotation.y;
      if (bits.flares) for (const [index, flare] of flares.entries()) {
        flare.group.visible = !flareFocus || index === 0;
        if (flare.group.visible) flare.update(days, flareFocus ? frame.flareIntensity : undefined);
      }
      spotRing.visible = spotTrace.line.visible = spotFocus && bits.spots;
      if (spotRing.visible) {
        spotRing.position.copy(primarySpots[0]).applyAxisAngle(up, sun.surface.rotation.y);
        spotTrace.show(frame.progress);
      }
      for (const [index, tick] of spotTicks.entries()) tick.visible = spotRing.visible && frame.progress >= index / 6;
      windRing.visible = windKnot.visible = windTrace.line.visible = windFocus && bits.wind;
      if (windRing.visible) {
        windRing.position.copy(windDirection).multiplyScalar(T.MathUtils.lerp(windStart, windEnd, frame.progress));
        windKnot.position.copy(windRing.position);
        windTrace.show(frame.progress);
      }
      for (const item of [windPoints, windStreaks]) {
        item.visible = bits.wind;
        if (!bits.wind) continue;
        item.material.uniforms.days.value = days;
        item.material.uniforms.speed.value = windFocus ? .84 / windDurationDays : 8.2;
        item.material.uniforms.pixelRatio.value = renderer.getPixelRatio();
      }
      updateOrbit(controls, state);
      renderer.render(scene, camera);
      return {markers: labels(width, height, bits, frame), scale: currentScale(width), metrics: {
        ...frame, ...bits,
        flareIntensity: bits.flares ? Math.max(...flares.filter((flare) => flare.group.visible).map((flare) => flare.strength)) : 0,
      }};
    },
  };
}
