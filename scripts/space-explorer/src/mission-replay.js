import {updateOrbit} from './camera-frame.js';
import * as T from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
import {Line2} from 'three/addons/lines/Line2.js';
import {LineGeometry} from 'three/addons/lines/LineGeometry.js';
import {LineMaterial} from 'three/addons/lines/LineMaterial.js';
import {rng} from '../vendor/teardown/util.js';
import {EARTH_RADIUS, SUN_DISTANCE, SUN_RADIUS, TAU} from './dynamics.js';
import {atmosphere, makeEarth} from './planet.js';
import {makeSun} from './sun-visualization.js';
import {MISSION_EPHEMERIS} from './mission-replay-data.js';
import {MISSION_MARKERS, missionAt, missionEvents, sample} from './mission-replay-model.js';

export {MISSION_TARGETS, MISSION_MARKERS, MISSION_SOURCES, missionEvents, missionAt} from './mission-replay-model.js';

const orbitRadii = {earth: 1, jupiter: 5.204, saturn: 9.537, uranus: 19.19, neptune: 30.07};
const colors = {voyager: '#74eaff', horizons: '#ffbf78', explorer: '#83f1ff', heliopause: '#72ead5'};
const offsets = {
  'mission-probe': [11, -27], 'mission-sun': [-14, 15], 'mission-earth': [8, 14],
  'mission-jupiter': [-45, 15], 'mission-saturn': [-53, 15], 'mission-neptune': [8, 14],
  'mission-pluto': [-55, 15], 'mission-arrokoth': [-52, 16], 'mission-kuiper': [-67, 13],
  'mission-heliopause': [-150, 16], 'mission-oort': [-66, 12],
  'mission-inner-belt': [9, 15], 'mission-outer-belt': [10, -29],
};
const displayKnots = [[0, 0], [1, 1.28], [5.2, 5.7], [9.54, 9.7], [30, 23], [50, 33],
  [94, 44], [122, 53], [176, 66], [2000, 82], [10_000, 101], [100_000, 137]];
const markerDefaults = new Map(MISSION_MARKERS.map(data => [data.id, data]));
const direction = {
  earth: new T.Vector3(.19, 1.18, 1.68).normalize(),
  'voyager-1': new T.Vector3(.23, 1.16, -.86).normalize(),
  'new-horizons': new T.Vector3(.24, 1.62, 1.15).normalize(),
};

function chartRadius(radius, real) {
  if (real) return radius;
  const index = displayKnots.findIndex(knot => knot[0] >= radius);
  if (index < 1) return index ? displayKnots.at(-1)[1] : 0;
  const [a, x] = displayKnots[index - 1], [b, y] = displayKnots[index];
  const mix = a >= 176 ? Math.log(radius / a) / Math.log(b / a) : (radius - a) / (b - a);
  return T.MathUtils.lerp(x, y, mix);
}

function projectPosition(array, real, output = new T.Vector3()) {
  output.fromArray(array);
  const radius = output.length();
  return radius ? output.multiplyScalar(chartRadius(radius, real) / radius) : output;
}

function path(positions, color, opacity, width = 1, depthTest = true) {
  const geometry = new LineGeometry();
  geometry.setPositions(positions.flatMap(point => point.toArray()));
  return new Line2(geometry, new LineMaterial({
    color, opacity, linewidth: width, transparent: true, depthWrite: false, depthTest, toneMapped: false,
  }));
}

function ring(radius, color, opacity, width = 1) {
  const coords = Array.from({length: 241}, (_, i) => {
    const a = TAU * i / 240;
    return new T.Vector3(radius * Math.cos(a), 0, radius * Math.sin(a));
  });
  return path(coords, color, opacity, width);
}

function band(inner, outer, color, opacity) {
  const mesh = new T.Mesh(new T.RingGeometry(inner, outer, 240), new T.MeshBasicMaterial({
    color, opacity, transparent: true, side: T.DoubleSide, depthWrite: false, toneMapped: false,
  }));
  mesh.rotation.x = -Math.PI / 2;
  return mesh;
}

function glowTexture() {
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = 64;
  const ctx = canvas.getContext('2d');
  const glow = ctx.createRadialGradient(32, 32, 0, 32, 32, 32);
  glow.addColorStop(0, '#fff');
  glow.addColorStop(.10, 'rgba(255,255,255,.94)');
  glow.addColorStop(.25, 'rgba(255,255,255,.35)');
  glow.addColorStop(.60, 'rgba(255,255,255,.064)');
  glow.addColorStop(1, 'rgba(255,255,255,0)');
  ctx.fillStyle = glow;
  ctx.fillRect(0, 0, 64, 64);
  return new T.CanvasTexture(canvas);
}

function referenceObjectColor(id) {
  return {jupiter: '#ceb095', saturn: '#cfbc92', pluto: '#d0a590', arrokoth: '#b76850'}[id];
}

function drawPlanetTexture(id) {
  const canvas = document.createElement('canvas');
  canvas.width = 512;
  canvas.height = 256;
  const ctx = canvas.getContext('2d');
  const image = ctx.createImageData(canvas.width, canvas.height);
  const random = rng({jupiter: 35, saturn: 43, pluto: 58, arrokoth: 89}[id] ?? 30);
  const base = new T.Color(referenceObjectColor(id) ?? '#bda887').getRGB(new T.Color(), T.SRGBColorSpace);
  for (let y = 0; y < canvas.height; y++) {
    for (let x = 0; x < canvas.width; x++) {
      const u = x / canvas.width, v = y / canvas.height;
      const jupiter = id === 'jupiter', giant = jupiter || id === 'saturn';
      const waves = giant
        ? .115 * Math.sin((jupiter ? 54 : 78) * v + .56 * Math.sin(TAU * u + v * 14))
          + .09 * Math.cos((jupiter ? 31 : 49) * v + .25 * Math.sin(TAU * u * 4 + v))
        : .075 * Math.cos(TAU * u * 3 - 21 * v) + .11 * Math.sin(TAU * u * 2 + 19 * v) * Math.sin(30 * v + 5 * u);
      const storm = jupiter ? Math.exp(-((u - .38) ** 2 * 550 + (v - .63) ** 2 * 3200)) : 0;
      const level = .95 + waves + (random() - .5) * .16;
      const i = 4 * (y * canvas.width + x);
      image.data[i] = (base.r * level + storm * .10) * 255;
      image.data[i + 1] = (base.g * level - storm * .19) * 255;
      image.data[i + 2] = (base.b * level - storm * .21) * 255;
      image.data[i + 3] = 255;
    }
  }
  ctx.putImageData(image, 0, 0);
  const material = new T.CanvasTexture(canvas);
  material.colorSpace = T.SRGBColorSpace;
  return material;
}

function makePlanet(id, scene) {
  const group = new T.Group();
  const material = new T.MeshStandardMaterial({map: drawPlanetTexture(id), roughness: .94});
  if (id === 'arrokoth') {
    for (const [radius, center] of [[.72, -.41], [.54, .49]]) {
      const lobe = new T.Mesh(new T.SphereGeometry(radius, 28, 20), material);
      lobe.scale.set(1, .76, .85);
      lobe.position.x = center;
      group.add(lobe);
    }
  } else {
    group.add(new T.Mesh(new T.SphereGeometry(1, 52, 32), material));
  }
  if (id === 'saturn') {
    const rings = new T.Group();
    const bands = [[1.28, 1.43, '#ad8e6e', .33], [1.45, 1.82, '#e8cf9f', .83], [1.86, 2.18, '#d4b88a', .74]];
    for (const [low, high, tint, opacity] of bands) {
      rings.add(band(low, high, tint, opacity));
      for (let i = 1; i <= 10; i += 1) {
        const radius = T.MathUtils.lerp(low, high, i / 11);
        rings.add(ring(radius, '#e9d6b0', .18 + (i % 3) * .055, .8));
      }
    }
    rings.rotation.z = .39;
    group.add(rings);
  }
  scene.add(group);
  return group;
}

function makeProbe(scene, variant) {
  const group = new T.Group();
  const gold = new T.MeshStandardMaterial({color: '#d7ad68', metalness: .44, roughness: .48});
  const silver = new T.MeshStandardMaterial({color: '#deebf2', metalness: .48, roughness: .35, side: T.DoubleSide});
  const dark = new T.MeshStandardMaterial({color: '#424654', metalness: .3, roughness: .63});
  const cylinder = (radius, length, material) => new T.Mesh(new T.CylinderGeometry(radius, radius, length, 12), material);
  if (variant === 'explorer-1') {
    const housing = cylinder(.11, 1.6, silver);
    const nose = new T.Mesh(new T.ConeGeometry(.11, .36, 16), silver);
    nose.position.y = .98;
    const brace = cylinder(.118, .32, dark);
    brace.position.y = -.47;
    group.add(housing, brace, nose);
    for (let arm = 0; arm < 4; arm += 1) {
      const whip = cylinder(.012, .8, gold);
      const angle = arm / 4 * TAU;
      whip.position.set(.28 * Math.cos(angle), .07, .28 * Math.sin(angle));
      whip.quaternion.setFromUnitVectors(T.Object3D.DEFAULT_UP,
        new T.Vector3(Math.cos(angle), -.67, Math.sin(angle)).normalize());
      group.add(whip);
    }
    scene.add(group);
    return group;
  }
  const busGeometry = variant === 'new-horizons'
    ? new T.CylinderGeometry(.38, .38, .22, 3) : new T.CylinderGeometry(.31, .36, .36, 8);
  const bus = new T.Mesh(busGeometry, gold);
  const dishCurve = Array.from({length: 14}, (_, i) => {
    const radius = i / 13 * .81;
    return new T.Vector2(radius, .23 + .34 * radius ** 2);
  });
  const dish = new T.Mesh(new T.LatheGeometry(dishCurve, 45), silver);
  const feed = new T.Mesh(new T.CylinderGeometry(.049, .049, .33, 8), silver);
  feed.position.y = .40;
  const boom = new T.Mesh(new T.CylinderGeometry(.035, .035, 1.39, 8), silver);
  boom.rotation.z = Math.PI / 2;
  boom.position.set(-.76, -.06, .05);
  const generators = new T.Mesh(new T.CylinderGeometry(.12, .12, .47, 10), dark);
  generators.rotation.z = Math.PI / 2;
  generators.position.set(-1.41, -.06, .05);
  const mast = new T.Mesh(new T.CylinderGeometry(.023, .021, 1.4, 8), gold);
  mast.rotation.z = -.96;
  mast.position.set(.62, -.41, 0);
  group.add(bus, dish, feed, boom, generators, mast);
  scene.add(group);
  return group;
}

function globe(scene, maps) {
  const earth = makeEarth(maps, 1, 90);
  const haze = atmosphere(1);
  earth.group.add(haze);
  scene.add(earth.group);
  return {
    ...earth,
    pointLight(light) {
      earth.surface.material.uniforms.lightDir.value.copy(light);
      haze.material.uniforms.lightDir.value.copy(light);
    },
  };
}

function marker(scene, pool, texture, id) {
  const {name, color} = markerDefaults.get(id);
  const sprite = new T.Sprite(new T.SpriteMaterial({
    map: texture, color, transparent: true, depthTest: false, depthWrite: false,
    blending: T.AdditiveBlending, toneMapped: false, opacity: id === 'mission-probe' ? .95 : .55,
  }));
  sprite.renderOrder = 4;
  pool[id] = {id, name, color, sprite, size: id === 'mission-probe' ? 36 : 22};
  scene.add(sprite);
  return pool[id];
}

function particles(radiusPicker, count, seed, color, flatness, opacity, map, real, size) {
  const random = rng(seed);
  const coordinates = new Float32Array(count * 3);
  for (let i = 0; i < count; i++) {
    const radius = chartRadius(radiusPicker(random), real);
    const azimuth = TAU * random();
    const y = flatness * (2 * random() - 1);
    const planar = Math.sqrt(1 - y * y);
    coordinates[i * 3] = radius * planar * Math.cos(azimuth);
    coordinates[i * 3 + 1] = radius * y;
    coordinates[i * 3 + 2] = radius * planar * Math.sin(azimuth);
  }
  const geometry = new T.BufferGeometry().setAttribute('position', new T.BufferAttribute(coordinates, 3));
  const material = new T.PointsMaterial({
    map, color, size, sizeAttenuation: false, transparent: true, opacity, toneMapped: false,
    depthWrite: false, blending: T.AdditiveBlending,
  });
  return new T.Points(geometry, material);
}

function explorerBelts(map, scene) {
  const random = rng(2280);
  const groups = [{radius: 1.55, thickness: .35, color: '#ffc16e'}, {radius: 3.1, thickness: .57, color: '#9b7cfa'}];
  for (const {radius, thickness, color} of groups) {
    const coordinates = [];
    for (let i = 0; i < 2400; i++) {
      const around = TAU * random(), cross = TAU * random();
      const spread = Math.sqrt(random()) * thickness;
      const ring = radius + spread * Math.cos(cross);
      coordinates.push(Math.cos(around) * ring, Math.sin(cross) * spread * .70, Math.sin(around) * ring);
    }
    const g = new T.Group();
    g.add(new T.Points(new T.BufferGeometry().setAttribute('position', new T.Float32BufferAttribute(coordinates, 3)),
      new T.PointsMaterial({map, size: 3, sizeAttenuation: false, color,
        transparent: true, opacity: .43, blending: T.AdditiveBlending, depthWrite: false, toneMapped: false})));
    g.add(ring(radius - thickness * .84, color, .16), ring(radius + thickness * .84, color, .20));
    g.rotation.z = .19;
    scene.add(g);
  }
}

function buildTrack(scene, positions, color) {
  const route = path(positions, color, .36, 1.2);
  const wake = path(positions, color, .19, 9);
  const trace = path(positions, color, .99, 2.45);
  wake.renderOrder = 1;
  trace.renderOrder = 2;
  scene.add(route, wake, trace);
  return {
    lines: [route, wake, trace],
    progress(value) {
      wake.geometry.instanceCount = trace.geometry.instanceCount = Math.floor(value * (positions.length - 1));
    },
  };
}

function shadows(scene) {
  scene.add(new T.HemisphereLight('#deeaff', '#5e5373', 2.0));
  const beacon = new T.DirectionalLight('#ffe6c1', 2.65);
  beacon.position.set(5, 8, -4);
  scene.add(beacon);
  const rim = new T.DirectionalLight('#5e8eff', .85);
  rim.position.set(-4, 0, 4);
  scene.add(rim);
}

function explorerScene(maps, texture) {
  const scene = new T.Scene();
  const pool = {};
  const earth = globe(scene, maps);
  earth.pointLight(new T.Vector3(.54, .2, .8).normalize());
  const probe = makeProbe(scene, 'explorer-1');
  explorerBelts(texture, scene);
  shadows(scene);
  const coordinates = Array.from({length: 481}, (_, i) =>
    new T.Vector3(...missionAt('explorer-1', i / 480).position).multiplyScalar(1 / EARTH_RADIUS));
  const track = buildTrack(scene, coordinates, colors.explorer);
  marker(scene, pool, texture, 'mission-probe').name = '探索者 1 号';
  marker(scene, pool, texture, 'mission-earth');
  marker(scene, pool, texture, 'mission-inner-belt').sprite.position.set(-1.51, 0, .08);
  marker(scene, pool, texture, 'mission-outer-belt').sprite.position.set(2.96, -.15, -.93);
  return {
    scene, pool, probe, track, local: true,
    update(metrics) {
      earth.group.rotation.y = 1.75 + metrics.elapsedDays * TAU;
      probe.position.fromArray(metrics.position).multiplyScalar(1 / EARTH_RADIUS);
      probe.rotation.set(.4, -metrics.progress * TAU, .45);
      track.progress(metrics.progress);
      pool['mission-probe'].sprite.position.copy(probe.position);
    },
  };
}

const realRadius = {earth: EARTH_RADIUS / SUN_DISTANCE, jupiter: 69_911 / SUN_DISTANCE, saturn: 58_232 / SUN_DISTANCE,
  neptune: 24_622 / SUN_DISTANCE, pluto: 1188.3 / SUN_DISTANCE, arrokoth: 17.5 / SUN_DISTANCE};
const displayRadius = {earth: .12, jupiter: .37, saturn: .37, pluto: .115, arrokoth: .095};
const ringColors = {earth: '#84a9cf', jupiter: '#ad947c', saturn: '#ada083', uranus: '#769ba9', neptune: '#829dc9'};

function distantScene(id, real, maps, texture) {
  const scene = new T.Scene();
  const pool = {};
  const newHorizons = id === 'new-horizons';
  const color = newHorizons ? colors.horizons : colors.voyager;
  const sun = makeSun(real ? SUN_RADIUS / SUN_DISTANCE : .23);
  const earth = globe(scene, maps);
  scene.add(sun.group);
  earth.group.scale.setScalar(real ? realRadius.earth : displayRadius.earth);
  shadows(scene);
  const planets = {earth: earth.group, jupiter: makePlanet('jupiter', scene), saturn: makePlanet('saturn', scene)};
  if (newHorizons) {
    planets.pluto = makePlanet('pluto', scene);
    planets.arrokoth = makePlanet('arrokoth', scene);
  }
  for (const [name, object] of Object.entries(planets)) object.scale.setScalar(real ? realRadius[name] : displayRadius[name]);
  const tracks = new T.Group();
  for (const [name, orbit] of Object.entries(orbitRadii)) {
    tracks.add(ring(chartRadius(orbit, real), ringColors[name], name === 'neptune' ? .57 : .37));
  }
  scene.add(tracks);
  const kuiper = new T.Group();
  kuiper.add(band(chartRadius(30, real), chartRadius(50, real), '#7358cc', .075));
  kuiper.add(particles(random => 31 + 19 * random() ** .73, 2400, 249, '#b8a5f3', .19, .37, texture, real, 3.7));
  scene.add(kuiper);
  const heliopause = new T.Group();
  const boundaryRadius = chartRadius(122, real);
  const diffuse = band(boundaryRadius * .967, boundaryRadius * 1.034, colors.heliopause, .068);
  const boundaryRing = ring(boundaryRadius, colors.heliopause, .79, 1.35);
  const shockRing = ring(chartRadius(94, real), '#5c9db1', .35, 1);
  heliopause.add(diffuse, boundaryRing, shockRing);
  scene.add(heliopause);
  const oort = new T.Group();
  oort.add(particles(random => 2000 * 50 ** (random() ** .66), 6400, 604, '#86b6f8', 1, .31, texture, real, 4.2));
  oort.add(ring(chartRadius(2000, real), '#91b4ef', .27, .7),
    ring(chartRadius(100_000, real), '#7799d8', .53, 1.15));
  scene.add(oort);
  const positions = Array.from({length: 1441}, (_, i) => projectPosition(missionAt(id, i / 1440).position, real));
  const trail = buildTrack(scene, positions, color);
  const probeMarker = marker(scene, pool, texture, 'mission-probe');
  probeMarker.name = newHorizons ? '新视野号' : '旅行者 1 号';
  probeMarker.color = color;
  probeMarker.sprite.material.color.set(color);
  for (const name of ['sun', ...Object.keys(planets), 'neptune', 'kuiper', 'heliopause', 'oort']) {
    marker(scene, pool, texture, 'mission-' + name);
  }
  const ids = {
    earth: newHorizons ? 'earth-new' : 'earth-voyager',
    jupiter: 'jupiter', saturn: 'saturn', pluto: 'pluto', arrokoth: 'arrokoth',
  };
  const navigationRay = new T.Vector3();
  const earthLight = new T.Vector3();
  const probe = makeProbe(scene, id);
  const ringMarker = (name, r, theta) => {
    pool['mission-' + name].sprite.position.set(chartRadius(r, real) * Math.cos(theta), 0, chartRadius(r, real) * Math.sin(theta));
  };
  ringMarker('neptune', 30.07, .32);
  ringMarker('kuiper', 40, -.67);
  const crossing = missionEvents('voyager-1').find(event => event.id === 'heliopause');
  projectPosition(missionAt('voyager-1', crossing.progress).position, real, pool['mission-heliopause'].sprite.position);
  ringMarker('oort', 55_000, newHorizons ? 1.27 : -.92);
  return {
    scene, pool, probe, track: trail, local: false,
    update(metrics, scale) {
      const closeFocus = !scale && metrics.distanceAu < 39;
      const edgeFocus = !scale && metrics.distanceAu > 34;
      const focusType = metrics.nearestEvent.focus;
      for (const [name, object] of Object.entries(planets)) {
        const array = sample(MISSION_EPHEMERIS[ids[name]], metrics.julianDay);
        projectPosition(array, real, object.position);
        object.rotation.y = name === 'earth' ? 1.9 + metrics.elapsedDays * TAU : metrics.elapsedDays * .04;
        pool['mission-' + name].sprite.position.copy(object.position);
        const show = closeFocus && (name === 'earth' || name === 'jupiter' || name === 'saturn')
          || name === 'pluto' && (focusType === 'pluto' || focusType === 'arrokoth')
          || name === 'arrokoth' && focusType === 'arrokoth';
        object.visible = pool['mission-' + name].sprite.visible = show;
      }
      earth.pointLight(earthLight.copy(earth.group.position).negate().normalize());
      sun.update(metrics.elapsedDays);
      sun.group.visible = !scale || !real;
      projectPosition(metrics.position, real, probe.position);
      probeMarker.sprite.position.copy(probe.position);
      navigationRay.copy(probe.position).sub(positions[Math.max(0, Math.floor(metrics.progress * 1440) - 2)]);
      if (navigationRay.lengthSq() > 1e-9) probe.quaternion.setFromUnitVectors(T.Object3D.DEFAULT_UP, navigationRay.normalize());
      trail.progress(metrics.progress);
      kuiper.visible = edgeFocus || scale;
      heliopause.visible = !newHorizons && metrics.distanceAu > 70 || scale;
      oort.visible = scale;
      pool['mission-neptune'].sprite.visible = !scale && metrics.distanceAu > 20 && metrics.distanceAu < 44;
      pool['mission-kuiper'].sprite.visible = kuiper.visible && (!scale || !real);
      pool['mission-heliopause'].sprite.visible = heliopause.visible && (!scale || !real);
      pool['mission-oort'].sprite.visible = scale;
    },
  };
}

function niceScale(worldWidth, pixels, local) {
  const size = local ? worldWidth * EARTH_RADIUS : worldWidth;
  const order = 10 ** Math.floor(Math.log10(size * .19));
  const times = size * .19 / order;
  const distance = (times < 2 ? 1 : times < 5 ? 2 : 5) * order;
  return {width: distance / size * pixels, label: distance.toLocaleString('zh-CN', {maximumFractionDigits: 3}) + (local ? ' km' : ' AU')};
}

export function createMissionReplay(renderer, canvas, maps, onTarget) {
  const camera = new T.OrthographicCamera(-5, 5, 5, -5, .000005, 1_000_000);
  const controls = new OrbitControls(camera, canvas);
  controls.enableDamping = true;
  controls.dampingFactor = .12;
  controls.minZoom = .37;
  controls.maxZoom = 32;
  controls.enabled = false;
  const texture = glowTexture();
  const cache = new Map();
  const center = new T.Vector3(), prior = new T.Vector3(), delta = new T.Vector3(), projected = new T.Vector3();
  let active;
  let currentKey;
  let resetPending = true;
  let lastMarkers = [];
  let pointer;

  function view(state, width, height, force = false) {
    const metrics = missionAt(state.missionTarget, state.missionProgress);
    const id = metrics.target.id;
    const real = state.scaleMode === 'real';
    const local = id === 'explorer-1';
    const scale = state.missionView === 'scale' && !local;
    const sceneKey = local ? id : id + (real ? ':real' : ':diagram');
    if (!cache.has(sceneKey)) {
      cache.set(sceneKey, local ? explorerScene(maps, texture) : distantScene(id, real, maps, texture));
    }
    active = cache.get(sceneKey);
    active.update(metrics, scale);
    const viewKey = sceneKey + (scale ? ':scale' : ':follow');
    const reset = force || resetPending || viewKey !== currentKey;
    currentKey = viewKey;
    resetPending = false;
    let contentWidth = 7.55, contentHeight = 5.7;
    center.set(0, 0, 0);
    if (scale) {
      const bound = chartRadius(100_000, real);
      contentWidth = bound * 2.37;
      contentHeight = bound * 2.09;
    } else if (!local) {
      const d = chartRadius(metrics.distanceAu, real);
      const inner = T.MathUtils.smoothstep(metrics.distanceAu, 8.0, 24);
      center.copy(active.probe.position).multiplyScalar(T.MathUtils.lerp(.41, .53, inner));
      contentWidth = Math.max(4.2, d * T.MathUtils.lerp(1.49, 1.47, inner) + .8);
      contentHeight = Math.max(3.5, d * T.MathUtils.lerp(1.05, 1.34, inner) + 1.1);
    }
    const worldWidth = Math.max(contentWidth, contentHeight * width / height);
    const worldHeight = worldWidth * height / width;
    camera.left = -worldWidth / 2;
    camera.right = worldWidth / 2;
    camera.top = worldHeight / 2;
    camera.bottom = -worldHeight / 2;
    const approach = Math.max(7, worldWidth * 1.4);
    if (reset) {
      controls.enableDamping = false;
      controls.update();
      controls.enableDamping = true;
      camera.position.copy(center).addScaledVector(direction[local ? 'earth' : id], approach);
      controls.target.copy(center);
      camera.zoom = 1;
    } else {
      delta.copy(center).sub(prior);
      camera.position.add(delta);
      controls.target.add(delta);
      delta.copy(camera.position).sub(controls.target).setLength(approach);
      camera.position.copy(controls.target).add(delta);
    }
    camera.near = Math.max(.00001, approach - Math.max(3, worldWidth * 1.21));
    camera.far = approach + Math.max(60, worldWidth * 3.7);
    prior.copy(center);
    camera.updateProjectionMatrix();
    updateOrbit(controls, state);
    const pixelUnit = worldWidth / (width * camera.zoom);
    active.probe.scale.setScalar(pixelUnit * (local ? 10 : 16));
    active.probe.visible = !scale;
    for (const entry of Object.values(active.pool)) entry.sprite.scale.setScalar(pixelUnit * entry.size);
    return {metrics: {...metrics, scaleFocus: scale ? 'scale' : metrics.scaleFocus}, worldWidth, real, local, scale};
  }

  canvas.addEventListener('pointerdown', event => {
    if (controls.enabled && event.button === 0 && event.isPrimary) pointer = [event.clientX, event.clientY];
  });
  canvas.addEventListener('pointerup', event => {
    const start = pointer;
    pointer = null;
    if (!controls.enabled || !start || Math.hypot(start[0] - event.clientX, start[1] - event.clientY) > 6) return;
    const bounds = canvas.getBoundingClientRect();
    const cursorX = event.clientX - bounds.left, cursorY = event.clientY - bounds.top;
    const nearest = lastMarkers.find(item => item.visible && Math.hypot(item.x - cursorX, item.y - cursorY) < 15);
    if (nearest) onTarget?.(nearest.id);
  });
  canvas.addEventListener('pointercancel', () => { pointer = null; });

  return {
    setEnabled(enabled) {
      controls.enabled = enabled;
      if (!enabled) resetPending = true;
    },
    setInteraction(mode) {
      const pan = mode === 'pan';
      controls.enablePan = pan;
      controls.mouseButtons.LEFT = pan ? T.MOUSE.PAN : T.MOUSE.ROTATE;
      controls.touches.ONE = pan ? T.TOUCH.PAN : T.TOUCH.ROTATE;
    },
    zoom(factor) {
      camera.zoom = T.MathUtils.clamp(camera.zoom * factor, controls.minZoom, controls.maxZoom);
      camera.updateProjectionMatrix();
    },
    reset(state, width, height) {
      view(state, width, height, true);
    },
    render(state, width, height) {
      const {metrics, worldWidth, real, local, scale} = view(state, width, height);
      renderer.render(active.scene, camera);
      lastMarkers = Object.values(active.pool).map(({sprite, id, name, color}) => {
        projected.copy(sprite.position).project(camera);
        return {id, name, color, offset: offsets[id],
          x: (1 + projected.x) * width / 2, y: (1 - projected.y) * height / 2,
          visible: sprite.visible && (id !== 'mission-sun' && id !== 'mission-probe' || !(scale && real))
            && Math.abs(projected.x) < .98 && Math.abs(projected.y) < .91 && projected.z > -1 && projected.z < 1,
        };
      });
      return {markers: lastMarkers, metrics, scale: real || local ? niceScale(worldWidth / camera.zoom, width, local) : null};
    },
  };
}
