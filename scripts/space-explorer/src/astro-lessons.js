import {updateOrbit} from './camera-frame.js';
import * as T from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
import {EARTH_RADIUS, HALO_PERIOD, L2_DISTANCE, SUN_DISTANCE, SUN_RADIUS, TAU, webbAt, wrap} from './dynamics.js';
import {atmosphere, makeEarth} from './planet.js';
import {makeSun} from './sun-visualization.js';

const EARTH_MU = 398600.4418;
const SUN_MU = 132712440018;
const SUN_EARTH_MASS_FRACTION = EARTH_MU / (SUN_MU + EARTH_MU);
const SECONDS_PER_DAY = 86400;
const LAGRANGE_SOURCE = 'https://science.nasa.gov/solar-system/resources/faq/what-are-lagrange-points/';
const SPEED_SOURCE = 'https://pwg.gsfc.nasa.gov/stargaze/Skepl3rd.htm';

export const ASTRO_LESSONS = {
  lagrange: {
    title: '拉格朗日点',
    description: '在跟着地球绕太阳转的参考系里，引力与离心效应在五处平衡。小天体在这些位置会和日地连线保持相对静止。',
    source: LAGRANGE_SOURCE,
  },
  speed: {
    title: '地球宇宙速度',
    description: '从同一高度沿切线发射，改变速度就能看见轨迹怎样从落回地球，变成绕地运行或逃出地球引力。轨迹采用地球两体模型，忽略空气阻力和地球自转。',
    source: SPEED_SOURCE,
  },
};

function lagrangeRoot(left, right) {
  const mu = SUN_EARTH_MASS_FRACTION;
  const acceleration = (x) => {
    const fromSun = x + mu;
    const fromEarth = x - 1 + mu;
    return x - (1 - mu) * fromSun / Math.abs(fromSun) ** 3 - mu * fromEarth / Math.abs(fromEarth) ** 3;
  };
  for (let i = 0; i < 64; i++) {
    const middle = (left + right) / 2;
    if (acceleration(middle) < 0) left = middle;
    else right = middle;
  }
  // Convert the barycentric root to a heliocentric distance in AU.
  return (left + right) / 2 + mu;
}

const mu = SUN_EARTH_MASS_FRACTION;
const separation = 1e-8;
const triangularHeight = Math.sqrt(.75);
const points = [
  {
    id: 'l1', name: 'L1', color: '#ffd396', stable: false,
    coordinates: [lagrangeRoot(-mu + separation, 1 - mu - separation), 0, 0],
    description: '在太阳与地球之间，距地球约 150 万公里。探测器可以从这里连续观察太阳和来袭的太阳风。小偏差会逐渐放大，航天器需要定期修正。',
  },
  {
    id: 'l2', name: 'L2', color: '#d9bbff', stable: false,
    coordinates: [lagrangeRoot(1 - mu + separation, 2 - mu), 0, 0],
    description: '在地球背向太阳的一侧，距地球约 150 万公里。韦布望远镜在它附近绕行，让太阳和地球大致留在遮阳板的同一侧。',
  },
  {
    id: 'l3', name: 'L3', color: '#c5defb', stable: false,
    coordinates: [lagrangeRoot(-2 - mu, -mu - separation), 0, 0],
    description: '在太阳的另一侧，与地球大致相对。它和 L1、L2 一样，对位置的扰动不稳定。',
  },
  {
    id: 'l4', name: 'L4', color: '#78e6ce', stable: true,
    coordinates: [.5, 0, -triangularHeight],
    description: '沿地球公转方向领先 60°，与太阳和地球组成等边三角形。对日地系统中的小扰动可保持附近绕行。',
  },
  {
    id: 'l5', name: 'L5', color: '#78e6ce', stable: true,
    coordinates: [.5, 0, triangularHeight],
    description: '沿地球公转方向落后 60°，与太阳和地球组成另一个等边三角形。对日地系统中的小扰动可保持附近绕行。',
  },
];

export const LAGRANGE_POINTS = points.map((point) => {
  const [x, y, z] = point.coordinates;
  return {...point, distanceKm: Math.hypot(x - 1, y, z) * SUN_DISTANCE};
});

const earthSurfaceCircular = Math.sqrt(EARTH_MU / EARTH_RADIUS);
const earthSurfaceEscape = Math.sqrt(2) * earthSurfaceCircular;
const earthOrbitalSpeed = Math.sqrt(SUN_MU / SUN_DISTANCE);
const solarEscapeFromEarthOrbit = (Math.sqrt(2) - 1) * earthOrbitalSpeed;

export const EARTH_SURFACE_SPEEDS = {
  circular: earthSurfaceCircular,
  escape: earthSurfaceEscape,
  solar: Math.hypot(earthSurfaceEscape, solarEscapeFromEarthOrbit),
};

export const EARTH_SPEED_PRESETS = [
  {id: 'fall', name: '落回地球'},
  {id: 'circular', name: '圆轨道'},
  {id: 'elliptic', name: '椭圆轨道'},
  {id: 'escape', name: '刚好逃逸'},
  {id: 'hyperbolic', name: '更快逃逸'},
];

export function earthLaunchPreset(id, altitude = 400) {
  const circular = Math.sqrt(EARTH_MU / (EARTH_RADIUS + altitude));
  return circular * ({
    fall: .80, circular: 1, elliptic: 1.11, escape: Math.sqrt(2), hyperbolic: 1.58,
  }[id] ?? 1);
}

const speedKinds = {
  fall: {
    label: '落回地球',
    description: '这条轨迹会与地面相交，模拟在碰到地面时停止。',
    color: '#ffac88',
  },
  circular: {
    label: '近圆轨道',
    description: '切向速度接近这一高度的圆轨道速度。物体持续朝地球下落，同时沿近圆轨道绕行。',
    color: '#8af2da',
  },
  elliptic: {
    label: '椭圆轨道',
    description: '物体一边不断改变方向和速度，一边沿闭合的椭圆绕行。靠近地球时运动更快。',
    color: '#91d9ff',
  },
  escape: {
    label: '临界逃逸',
    description: '速度接近逃逸门槛，理想轨迹近似抛物线。恰好达到门槛时，物体会越来越慢地远离地球。',
    color: '#d7b4ff',
  },
  hyperbolic: {
    label: '双曲线逃逸',
    description: '速度超过这一高度的逃逸速度。物体远离后仍有剩余速度。',
    color: '#d7b4ff',
  },
};

export function earthLaunchMetrics(speed = earthLaunchPreset('circular'), altitude = 400) {
  speed = Number.isFinite(speed) ? Math.max(0, speed) : earthLaunchPreset('circular', altitude);
  altitude = Number.isFinite(altitude) ? Math.max(0, altitude) : 400;
  const radius = EARTH_RADIUS + altitude;
  const circularSpeed = Math.sqrt(EARTH_MU / radius);
  const escapeSpeed = Math.SQRT2 * circularSpeed;
  const k = (speed / circularSpeed) ** 2;
  const p = k * radius;
  const eccentricity = Math.abs(k - 1);
  const periapsisKm = p / (1 + eccentricity);
  const stable = k < 2 && periapsisKm >= EARTH_RADIUS - 1e-5;
  const apoapsisKm = stable ? p / (1 - eccentricity) : null;
  const periodSeconds = stable ? TAU * Math.sqrt(((apoapsisKm + periapsisKm) / 2) ** 3 / EARTH_MU) : null;
  const kind = periapsisKm < EARTH_RADIUS - 1e-5 ? 'fall'
    : Math.abs(speed - circularSpeed) < .005 ? 'circular'
    : Math.abs(speed - escapeSpeed) < .005 ? 'escape'
    : speed < escapeSpeed ? 'elliptic' : 'hyperbolic';
  const {label, description, color} = speedKinds[kind];
  return {
    speed, altitude, circularSpeed, escapeSpeed, kind, kindLabel: label, description, color,
    radiusKm: radius, periapsisKm, apoapsisKm, periodSeconds, eccentricity,
  };
}

function buildTrajectory(metrics) {
  const {speed, radiusKm, circularSpeed, periapsisKm} = metrics;
  const k = (speed / circularSpeed) ** 2;
  const vectors = [];
  const times = [];
  const slices = 480;
  let endTime = 0;
  let truncated = false;
  if (speed < 1e-5) {
    const limit = Math.acos(Math.sqrt(EARTH_RADIUS / radiusKm));
    for (let step = 0; step <= slices; step++) {
      const eta = limit * step / slices;
      const distance = radiusKm * Math.cos(eta) ** 2;
      const time = Math.sqrt(radiusKm ** 3 / (2 * EARTH_MU)) * (eta + .5 * Math.sin(2 * eta));
      vectors.push(new T.Vector3(distance / EARTH_RADIUS, 0, 0));
      times.push(time);
    }
    endTime = times.at(-1);
  } else {
    // Launch direction is tangential. Kepler's polar equation has its turning
    // point at the launch radius, with the sign of k - 1 choosing which one.
    const p = k * radiusKm;
    const angularMomentum = radiusKm * speed;
    const maxRadius = Math.max(4.7 * EARTH_RADIUS, radiusKm * 1.24);
    let angleEnd = TAU;
    if (k < 1 && periapsisKm < EARTH_RADIUS - 1e-5) {
      const threshold = (p / EARTH_RADIUS - 1) / (k - 1);
      angleEnd = Math.acos(T.MathUtils.clamp(threshold, -1, 1));
    } else if (k >= 2 || (k > 1 && p / (2 - k) > maxRadius)) {
      const threshold = (p / maxRadius - 1) / (k - 1);
      angleEnd = Math.acos(T.MathUtils.clamp(threshold, -1, 1));
      truncated = true;
    }

    function radiusAt(angle) {
      return p / (1 + (k - 1) * Math.cos(angle));
    }

    let previousAngle = 0;
    let previousRadius = radiusKm;
    for (let step = 0; step <= slices; step++) {
      const angle = angleEnd * step / slices;
      const radius = radiusAt(angle);
      const middleRadius = radiusAt(.5 * (angle + previousAngle));
      endTime += (angle - previousAngle) * (previousRadius ** 2 + 4 * middleRadius ** 2 + radius ** 2) / (6 * angularMomentum);
      vectors.push(new T.Vector3(radius / EARTH_RADIUS * Math.cos(angle), 0, -radius / EARTH_RADIUS * Math.sin(angle)));
      times.push(endTime);
      previousAngle = angle;
      previousRadius = radius;
    }
  }
  return {vectors, times, endTime, truncated};
}

function path(points, color, opacity, closed = false) {
  const geometry = new T.BufferGeometry().setFromPoints(points);
  const material = new T.LineBasicMaterial({color, transparent: true, opacity, depthWrite: false});
  return closed ? new T.LineLoop(geometry, material) : new T.Line(geometry, material);
}

function ring(radius, color, opacity) {
  const samples = Array.from({length: 240}, (_, i) => {
    const angle = i / 240 * TAU;
    return new T.Vector3(radius * Math.cos(angle), 0, radius * Math.sin(angle));
  });
  return path(samples, color, opacity, true);
}

function updateLine(line, points) {
  line.geometry.dispose();
  line.geometry = new T.BufferGeometry().setFromPoints(points);
}

function makeGlyph() {
  const image = document.createElement('canvas');
  image.width = image.height = 64;
  const context = image.getContext('2d');
  const outer = context.createRadialGradient(32, 32, 5, 32, 32, 32);
  outer.addColorStop(0, '#ffffffc8');
  outer.addColorStop(.37, '#ffffff68');
  outer.addColorStop(1, '#ffffff00');
  context.fillStyle = outer;
  context.fillRect(0, 0, 64, 64);
  context.strokeStyle = '#fff';
  context.lineWidth = 2.4;
  context.beginPath();
  context.arc(32, 32, 12, 0, TAU);
  context.stroke();
  context.fillStyle = '#fff';
  context.beginPath();
  context.arc(32, 32, 3, 0, TAU);
  context.fill();
  return new T.CanvasTexture(image);
}

function marker(scene, texture, {id, name, color}) {
  const sprite = new T.Sprite(new T.SpriteMaterial({
    map: texture, color, transparent: true, depthWrite: false, toneMapped: false,
  }));
  scene.add(sprite);
  return {id, name, color, sprite};
}

function earthGlobe(maps, color = '#4088bb') {
  if (maps) {
    const globe = makeEarth(maps, 1, 80);
    const glow = atmosphere(1);
    globe.group.add(glow);
    globe.surface.material.uniforms.lightDir.value.set(-.82, .45, .35).normalize();
    glow.material.uniforms.lightDir.value.copy(globe.surface.material.uniforms.lightDir.value);
    return globe.group;
  }
  return new T.Mesh(new T.SphereGeometry(1, 64, 40), new T.MeshBasicMaterial({color}));
}

function makeLagrangeScene(maps, glyph) {
  const scene = new T.Scene();
  const sun = makeSun(1);
  const earth = earthGlobe(maps);
  const l1l2Line = path([new T.Vector3(-1.18, 0, 0), new T.Vector3(1.23, 0, 0)], '#7090b3', .37);
  const earthOrbit = ring(1, '#9dc9ed', .31);
  const motionAngle = Math.PI / 9;
  const orbitMotion = new T.ArrowHelper(
    new T.Vector3(-Math.sin(motionAngle), 0, -Math.cos(motionAngle)),
    new T.Vector3(Math.cos(motionAngle), 0, -Math.sin(motionAngle)),
    .109, '#5982a5', .046, .027,
  );
  const triangles = path([
    new T.Vector3(.5, 0, triangularHeight), new T.Vector3(0, 0, 0),
    new T.Vector3(.5, 0, -triangularHeight), new T.Vector3(1, 0, 0),
    new T.Vector3(.5, 0, triangularHeight),
  ], '#65c6b7', .48);
  const triangleArcs = new T.Group();
  for (const direction of [-1, 1]) {
    const points = Array.from({length: 34}, (_, i) => {
      const angle = i / 33 * Math.PI / 3 * direction;
      return new T.Vector3(.26 * Math.cos(angle), 0, .26 * Math.sin(angle));
    });
    triangleArcs.add(path(points, '#7797bc', .20));
  }
  scene.add(sun.group, earth, l1l2Line, earthOrbit, orbitMotion, triangles, triangleArcs);
  earth.position.x = 1;
  const labels = [
    marker(scene, glyph, {id: 'sun', name: '太阳', color: '#ffcf78'}),
    marker(scene, glyph, {id: 'earth', name: '地球', color: '#8dd3ff'}),
    ...LAGRANGE_POINTS.map((point) => marker(scene, glyph, point)),
    marker(scene, glyph, {id: 'webb', name: '韦布', color: '#efd6ff'}),
  ];
  for (const label of labels) {
    if (label.id === 'sun' || label.id === 'earth') label.sprite.material.opacity = .30;
  }
  const webbTrace = path([], '#d5b8f7', .52);
  scene.add(webbTrace);
  const webbOffset = new T.Vector3();
  let previousLayout;

  function configure(state) {
    const trueScale = state.solarScale === 'true';
    const point = state.lessonPoint ?? 'all';
    const local = point === 'l1' || point === 'l2';
    const key = [trueScale, local].join(':');
    if (key !== previousLayout) {
      previousLayout = key;
      sun.group.scale.setScalar(trueScale ? SUN_RADIUS / SUN_DISTANCE : .109);
      earth.scale.setScalar(trueScale ? EARTH_RADIUS / SUN_DISTANCE : local ? .014 : .042);
      earthOrbit.visible = orbitMotion.visible = triangles.visible = triangleArcs.visible = !local;
      for (const item of LAGRANGE_POINTS) {
        const sign = item.id === 'l1' ? -1 : item.id === 'l2' ? 1 : 0;
        const projected = labels.find(({id}) => id === item.id).sprite;
        projected.position.set(...item.coordinates);
        if (!trueScale && sign) projected.position.x = 1 + sign * (local ? .054 : .173);
      }
      labels.find(({id}) => id === 'earth').sprite.position.x = 1;
      const l2x = labels.find(({id}) => id === 'l2').sprite.position.x;
      const expansion = trueScale ? 1 : 6;
      const track = Array.from({length: 121}, (_, index) => {
        const [x, y, z] = webbAt(index / 120 * HALO_PERIOD);
        return new T.Vector3(l2x + (x - L2_DISTANCE) / SUN_DISTANCE * expansion,
          y / SUN_DISTANCE * expansion, z / SUN_DISTANCE * expansion);
      });
      updateLine(webbTrace, track);
    }
    const l2x = labels.find(({id}) => id === 'l2').sprite.position.x;
    const [x, y, z] = webbAt(state.days ?? 0);
    const expansion = trueScale ? 1 : 6;
    webbOffset.set(l2x + (x - L2_DISTANCE) / SUN_DISTANCE * expansion,
      y / SUN_DISTANCE * expansion, z / SUN_DISTANCE * expansion);
    const webbMarker = labels.find(({id}) => id === 'webb').sprite;
    webbTrace.visible = webbMarker.visible = local && point === 'l2';
    webbMarker.position.copy(webbOffset);
    sun.update(state.days ?? 0);
    for (const label of labels) {
      if (label.id === 'l1' || label.id === 'l2' || !label.id.startsWith('l')) continue;
      label.sprite.visible = !local;
    }
    labels.find(label => label.id === 'sun').radius = sun.group.scale.x;
    labels.find(label => label.id === 'earth').radius = earth.scale.x;
    return {point: LAGRANGE_POINTS.find(({id}) => id === point) ?? null, local, trueScale};
  }

  return {scene, labels, configure};
}

function locateTrajectory(trajectory, elapsed, object) {
  const {times, vectors} = trajectory;
  let low = 0, high = times.length - 1;
  while (high - low > 1) {
    const middle = (low + high) >> 1;
    if (times[middle] <= elapsed) low = middle;
    else high = middle;
  }
  const interval = times[high] - times[low];
  object.copy(vectors[low]).lerp(vectors[high], interval ? (elapsed - times[low]) / interval : 0);
  return elapsed >= times.at(-1) ? times.length : low + 1;
}

function makeSpeedScene(maps, glyph) {
  const scene = new T.Scene();
  const earth = earthGlobe(maps);
  scene.add(earth);
  const reference = ring(1, '#a5cbee', .42);
  const journey = path([], '#bad2ff', .57);
  const traced = path([], '#99e4ff', 1);
  const arrow = new T.ArrowHelper(new T.Vector3(0, 0, -1), new T.Vector3(), .6, '#ffd18b', .15, .095);
  scene.add(reference, journey, traced, arrow);
  const labels = [
    marker(scene, glyph, {id: 'earth', name: '地球', color: '#8dd3ff'}),
    marker(scene, glyph, {id: 'launch', name: '切向发射', color: '#ffd18b'}),
    marker(scene, glyph, {id: 'object', name: '飞行物', color: '#a1f3dd'}),
  ];
  labels[0].sprite.material.opacity = .25;
  let previousSpeed, previousAltitude;
  let trajectory, metrics;
  const bounds = new T.Box3();
  const closedLoopTarget = new T.Vector3();
  const object = labels[2].sprite;

  function configure(state) {
    const altitude = state.lessonAltitude ?? 400;
    const speed = state.lessonSpeed ?? earthLaunchPreset('circular', altitude);
    if (speed !== previousSpeed || altitude !== previousAltitude) {
      previousSpeed = speed;
      previousAltitude = altitude;
      metrics = earthLaunchMetrics(speed, altitude);
      trajectory = buildTrajectory(metrics);
      updateLine(journey, trajectory.vectors);
      updateLine(traced, trajectory.vectors);
      journey.material.color.set(metrics.color);
      traced.material.color.set(metrics.color);
      object.material.color.set(metrics.color);
      arrow.setLength(.27 + .033 * metrics.speed, .14, .10);
      arrow.position.copy(trajectory.vectors[0]);
      reference.scale.setScalar(metrics.radiusKm / EARTH_RADIUS);
      labels[1].sprite.position.copy(trajectory.vectors[0]);
      bounds.setFromPoints(trajectory.vectors);
      bounds.expandByPoint(new T.Vector3(-1, -1, -1));
      bounds.expandByPoint(new T.Vector3(1, 1, 1));
    }
    const progress = Number.isFinite(state.lessonProgress) ? T.MathUtils.clamp(state.lessonProgress, 0, 1)
      : trajectory.endTime > 0 ? wrap((state.days ?? 0) * SECONDS_PER_DAY, trajectory.endTime) / trajectory.endTime : 0;
    const elapsed = progress * trajectory.endTime;
    const shownPoints = locateTrajectory(trajectory, elapsed, object.position);
    traced.geometry.setDrawRange(0, shownPoints);
    return {...metrics, elapsedSeconds: elapsed, demoDurationSeconds: trajectory.endTime, truncated: trajectory.truncated};
  }

  return {
    scene, labels, configure,
    frame() {
      const size = bounds.getSize(new T.Vector3());
      bounds.getCenter(closedLoopTarget);
      return {center: closedLoopTarget, width: Math.max(2.98, size.x * 1.30),
        height: Math.max(3.04, size.z * 1.06)};
    },
  };
}

const lagrangeOverviewDirection = new T.Vector3(.05, 1.11, .77).normalize();
const lagrangeNearDirection = new T.Vector3(.015, .94, .67).normalize();
const speedDirection = new T.Vector3(.15, 1.46, .79).normalize();

function distanceRuler(kmPerPixel, viewportWidth) {
  const idealDistance = kmPerPixel * Math.min(120, viewportWidth * .19);
  const magnitude = 10 ** Math.floor(Math.log10(idealDistance));
  const step = idealDistance >= 5 * magnitude ? 5 : idealDistance >= 2 * magnitude ? 2 : 1;
  const distance = step * magnitude;
  let label = `${distance.toLocaleString('zh-CN')} 公里`;
  if (distance >= 100000000) label = `${distance / 100000000} 亿公里`;
  else if (distance >= 100000) label = `${distance / 10000} 万公里`;
  return {label, width: distance / kmPerPixel};
}

export function createAstroLessons(renderer, canvas, maps, onPoint) {
  const map = makeGlyph();
  const lessons = {lagrange: makeLagrangeScene(maps, map), speed: makeSpeedScene(maps, map)};
  const camera = new T.OrthographicCamera(-1, 1, 1, -1, .000005, 100);
  const controls = new OrbitControls(camera, canvas);
  controls.enabled = false;
  controls.enableDamping = true;
  controls.dampingFactor = .14;
  controls.minZoom = .45;
  controls.maxZoom = 18;
  controls.enablePan = true;
  const center = new T.Vector3();
  const previousCenter = new T.Vector3();
  const projected = new T.Vector3();
  let viewKey = '';
  let currentScene;
  let markers = [];
  let pressed;
  let previousWidth, previousHeight, frustumWidth, frustumHeight;

  function applyFrustum(width, height) {
    const ratio = Math.max(.01, width / Math.max(1, height));
    const viewWidth = Math.max(frustumWidth, frustumHeight * ratio);
    camera.left = -viewWidth / 2;
    camera.right = viewWidth / 2;
    camera.top = viewWidth / ratio / 2;
    camera.bottom = -camera.top;
    camera.updateProjectionMatrix();
    previousWidth = width;
    previousHeight = height;
  }

  function updateFraming(kind, info, width, height, resetView) {
    let direction;
    if (kind === 'speed') {
      const framing = currentScene.frame();
      center.copy(framing.center);
      frustumWidth = framing.width;
      frustumHeight = framing.height;
      direction = speedDirection;
    } else if (info.local) {
      center.set(1, 0, 0);
      frustumWidth = info.trueScale ? .028 : .151;
      frustumHeight = info.trueScale ? .010 : .062;
      direction = lagrangeNearDirection;
    } else {
      center.set(.07, 0, 0);
      frustumWidth = 2.76;
      frustumHeight = 1.61;
      direction = lagrangeOverviewDirection;
    }
    if (resetView) {
      camera.position.copy(center).addScaledVector(direction, kind === 'speed' ? 13 : 5);
      controls.target.copy(center);
      camera.zoom = 1;
    } else {
      const offset = center.clone().sub(previousCenter);
      camera.position.add(offset);
      controls.target.add(offset);
    }
    previousCenter.copy(center);
    applyFrustum(width, height);
    controls.update();
  }

  function currentKey(state) {
    const lesson = state.lesson === 'speed' ? 'speed' : 'lagrange';
    return lesson === 'speed'
      ? ['speed', state.lessonAltitude ?? 400, state.lessonSpeed ?? '', ''].join(':')
      : ['lagrange', state.lessonPoint ?? 'all', state.solarScale].join(':');
  }

  function prepare(state, width, height, forced) {
    const kind = state.lesson === 'speed' ? 'speed' : 'lagrange';
    const scene = lessons[kind];
    const key = currentKey(state);
    const metrics = scene.configure(state);
    const sceneChanged = scene !== currentScene;
    if (key !== viewKey || sceneChanged || forced) {
      currentScene = scene;
      viewKey = key;
      const resetView = kind === 'lagrange' || sceneChanged || forced;
      updateFraming(kind, metrics, width, height, resetView);
    } else if (width !== previousWidth || height !== previousHeight) {
      applyFrustum(width, height);
    }
    return metrics;
  }

  canvas.addEventListener('pointerdown', (event) => {
    if (controls.enabled && currentScene === lessons.lagrange && event.isPrimary && event.button === 0) {
      pressed = [event.clientX, event.clientY];
    }
  });
  canvas.addEventListener('pointerup', (event) => {
    if (!pressed || !event.isPrimary) return;
    const [startX, startY] = pressed;
    pressed = undefined;
    if (!controls.enabled || currentScene !== lessons.lagrange || Math.hypot(event.clientX - startX, event.clientY - startY) > 6) return;
    const rect = canvas.getBoundingClientRect();
    let selection, closest = 15;
    for (const marker of markers) {
      if (!marker.visible || !/^l[1-5]$/.test(marker.id)) continue;
      const distance = Math.hypot(marker.x - event.clientX + rect.left, marker.y - event.clientY + rect.top);
      if (distance < closest) { closest = distance; selection = marker; }
    }
    if (selection) onPoint?.(selection.id);
  });
  canvas.addEventListener('pointercancel', (event) => {
    if (event.isPrimary) pressed = undefined;
  });

  return {
    setEnabled(enabled) {
      controls.enabled = enabled;
      if (!enabled) pressed = undefined;
    },
    setInteraction(mode) {
      const pan = mode === 'pan';
      controls.mouseButtons.LEFT = pan ? T.MOUSE.PAN : T.MOUSE.ROTATE;
      controls.touches.ONE = pan ? T.TOUCH.PAN : T.TOUCH.ROTATE;
    },
    zoom(factor) {
      if (!Number.isFinite(factor) || factor <= 0) return;
      camera.zoom = T.MathUtils.clamp(camera.zoom * factor, controls.minZoom, controls.maxZoom);
      camera.updateProjectionMatrix();
    },
    reset(state, width, height) { prepare(state, width, height, true); },
    render(state, width, height) {
      const metrics = prepare(state, width, height, false);
      updateOrbit(controls, state);
      const projectedUnit = (camera.right - camera.left) / Math.max(1, width * camera.zoom);
      for (const label of currentScene.labels) {
        const selected = state.lessonPoint === label.id;
        label.sprite.scale.setScalar((selected ? 33 : 25) * projectedUnit);
      }
      renderer.render(currentScene.scene, camera);
      markers = currentScene.labels.map(({id, name, color, sprite, radius}) => {
        projected.copy(sprite.position).project(camera);
        return {
          id, name, color, radiusPx:(radius ?? (id === 'earth' ? 1 : 0)) / projectedUnit,
          x: (projected.x + 1) * width / 2,
          y: (1 - projected.y) * height / 2,
          visible: sprite.visible && Math.abs(projected.x) < .96 && Math.abs(projected.y) < .93
            && projected.z >= -1 && projected.z <= 1,
        };
      });
      const kmPerUnit = currentScene === lessons.speed ? EARTH_RADIUS : metrics.trueScale ? SUN_DISTANCE : 0;
      const scale = kmPerUnit && width > 0 ? distanceRuler(projectedUnit * kmPerUnit, width) : undefined;
      return {markers, metrics, scale};
    },
  };
}
