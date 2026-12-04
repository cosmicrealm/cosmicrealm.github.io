import {annotateText} from './english-annotations.js';
import * as T from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
import {rng} from '../vendor/teardown/util.js';
import {TAU, DEG, EARTH_RADIUS, MOON_RADIUS, SUN_RADIUS, SUN_DISTANCE, L2_DISTANCE, KM_PER_UNIT, HALO_PERIOD, MOON_PERIOD, HUBBLE_PERIOD, EARTH_YEAR, illumination, hubbleAt, moonAt, webbAt} from './dynamics.js';
import {atmosphere, earthMaterial, loadMaps, ensureMapDetail, makeEarth, makeMoon} from './planet.js';
import {PARTS, loadWebb} from './webb.js';
import {HUBBLE_PARTS, loadHubble} from './hubble.js';
import {createObservation} from './observe.js';
import {createSolarSystem} from './solar-system.js';
import {createNeighborhood} from './neighborhood.js';
import {createAstroLessons, LAGRANGE_POINTS} from './astro-lessons.js';
import {createSolarEscapeScene} from './solar-escape-scene.js';
import {createGiantMoons} from './giant-moons.js';
import {createSolarWeather} from './solar-weather.js';
import {createLocalSky} from './local-sky.js';
import {createEclipseLab} from './eclipse-lab.js';
import {createMissionReplay} from './mission-replay.js';
import {createKuiperBelt} from './kuiper-belt.js';
import {createPlanetMissions} from './planet-missions.js';
import {liveEphemerisAt, toEarthSunFrame} from './live-ephemeris.js';
import {geocentricPositions} from './orbit-positions.js';
import {makeSun} from './sun-visualization.js';

const unit = (km) => km / KM_PER_UNIT;
const vec = (values) => new T.Vector3(...values);
const axisSun = new T.Vector3(-1, 0, 0);
const toWorld = (values) => vec(values).multiplyScalar(1 / KM_PER_UNIT);
const l1Distance = LAGRANGE_POINTS.find(({id}) => id === 'l1').distanceKm;

const lessonOffsets = {
  sun: [-18, -29], earth: [-60, -31],
  l1: [-39, 14], l2: [13, 16], l3: [-10, 15], l4: [9, -27], l5: [9, 10],
  launch: [-51, 12], object: [10, -29],
};

function addStars(scene) {
  const random = rng(1818);
  for (const [total, size, opacity] of [[1250, .92, .52], [130, 1.7, .74]]) {
    const vertices = [];
    const colors = [];
    for (let i = 0; i < total; i++) {
      const y = 2 * random() - 1;
      const angle = random() * TAU;
      const r = Math.sqrt(1 - y * y);
      vertices.push(465 * r * Math.cos(angle), 465 * y, 465 * r * Math.sin(angle));
      const shade = .38 + random() * .58;
      colors.push(shade * .74, shade * .87, shade);
    }
    const geometry = new T.BufferGeometry();
    geometry.setAttribute('position', new T.Float32BufferAttribute(vertices, 3));
    geometry.setAttribute('color', new T.Float32BufferAttribute(colors, 3));
    scene.add(new T.Points(geometry, new T.PointsMaterial({
      size, sizeAttenuation: false, vertexColors: true, transparent: true, opacity, depthWrite: false,
    })));
  }
}

function line(points, color, opacity) {
  return new T.Line(new T.BufferGeometry().setFromPoints(points),
    new T.LineBasicMaterial({color, transparent: true, opacity, depthWrite: false}));
}

function makeReflectionEnvironment(renderer) {
  const room = new T.Scene();
  room.background = new T.Color('#8c8290').multiplyScalar(1.38);
  const cards = [
    [[-3, 6, -7], 8, 5, '#fff0dd', 3.1],
    [[4, 1, -6], 2.6, 8, '#ecf4ff', 3.0],
    [[-6, -1, -2], 1.3, 5.4, '#9fbfff', 2.7],
    [[0, -6, 1], 7, 3.2, '#eec9da', 2.25],
    [[1, 7, 5], 7, 3.5, '#bfd9ff', 3.5],
    [[5, -1, 4], 3, 5, '#f6cfad', 2.0],
  ];
  for (const [position, w, h, color, strength] of cards) {
    const card = new T.Mesh(new T.PlaneGeometry(w, h), new T.MeshBasicMaterial({
      color: new T.Color(color).multiplyScalar(strength), toneMapped: false,
    }));
    card.position.set(...position);
    card.lookAt(0, 0, 0);
    room.add(card);
  }
  const pmrem = new T.PMREMGenerator(renderer);
  const environment = pmrem.fromScene(room, .03, .1, 30);
  pmrem.dispose();
  room.traverse((item) => {
    if (item.isMesh) {
      item.geometry.dispose();
      item.material.dispose();
    }
  });
  return environment;
}

function light(scene, color, power, position) {
  const item = new T.DirectionalLight(color, power);
  item.position.set(...position);
  scene.add(item);
  return item;
}

function bodyLight(renderer, scene, environment) {
  const sun = light(scene, '#fff3d9', 3.6, [9, -31, 5]);
  sun.castShadow = true;
  sun.shadow.mapSize.set(1024, 1024);
  const camera = sun.shadow.camera;
  camera.left = camera.bottom = -15;
  camera.right = camera.top = 15;
  camera.near = 6; camera.far = 70;
  sun.shadow.normalBias = .034;
  sun.shadow.bias = -.00018;
  const key = light(scene, '#ffedd5', 2.25, [-16, 21, -18]);
  const edge = light(scene, '#94baff', 1.65, [12, 12, 13]);
  const fill = light(scene, '#ffe8de', .66, [-6, -8, -14]);
  const hemispheric = new T.HemisphereLight('#dde7ff', '#554450', 1.08);
  scene.add(hemispheric);
  return function changeLighting(preset) {
    const realSun = preset === 'sun';
    sun.visible = realSun;
    renderer.shadowMap.enabled = realSun;
    key.visible = edge.visible = fill.visible = !realSun;
    scene.environment = realSun ? null : environment.texture;
    scene.environmentIntensity = .95;
    hemispheric.intensity = realSun ? .17 : 1.08;
  };
}

function sizeCamera(camera, framedWidth, w, h, minHeight = 0) {
  const span = Math.max(framedWidth, minHeight * w / h);
  camera.left = -span / 2; camera.right = span / 2;
  camera.top = span / w * h / 2; camera.bottom = -camera.top;
  camera.updateProjectionMatrix();
}

function finishInteraction(control) {
  control.enableDamping = false;
  control.update();
  control.enableDamping = true;
}

export async function createView(
  canvas, viewport, tag, markerGroups, scale,
  {onPartSelected, onPlanetSelected, onNeighborhoodSelected, onLessonSelected, onGiantSelected, onModelStatus},
) {
  const {markers, solarMarkers, neighborhoodMarkers, lessonMarkers, giantMarkers, weatherMarkers,
    missionMarkers, eclipseMarkers, skyMarkers, kuiperMarkers, expeditionMarkers} = markerGroups;
  const renderer = new T.WebGLRenderer({canvas, antialias: true, alpha: true});
  renderer.setPixelRatio(Math.min(devicePixelRatio, 1.5));
  renderer.outputColorSpace = T.SRGBColorSpace;
  renderer.toneMapping = T.ACESFilmicToneMapping;
  renderer.shadowMap.type = T.PCFShadowMap;
  const maps = await loadMaps();
  let webb, hubble, environment, lighting, hubbleLighting;
  const body = new T.Scene();
  const hubbleScene = new T.Scene();
  const fineModels = {
    webb: {id: 'webb', title: '韦伯', mode: 'parts', status: 'idle', load: loadWebb, scene: body},
    hubble: {id: 'hubble', title: '哈勃', mode: 'hubble', status: 'idle', load: loadHubble, scene: hubbleScene},
  };
  const observation = await createObservation(renderer, maps);
  const solarSystem = createSolarSystem(renderer, canvas, maps, onPlanetSelected);
  const neighborhood = createNeighborhood(renderer, canvas, onNeighborhoodSelected);
  const lessons = createAstroLessons(renderer, canvas, maps, onLessonSelected);
  const extraSceneFactories = {
    'solar-escape': () => ({view: createSolarEscapeScene(renderer, canvas, maps), markers: lessonMarkers}),
    'giant-moons': () => ({view: createGiantMoons(renderer, canvas, maps, onGiantSelected), markers: giantMarkers}),
    'solar-weather': () => ({view: createSolarWeather(renderer, canvas), markers: weatherMarkers}),
    sky: () => ({view: createLocalSky(renderer, canvas, maps), markers: skyMarkers}),
    eclipse: () => ({view: createEclipseLab(renderer, canvas, maps), markers: eclipseMarkers}),
    mission: () => ({view: createMissionReplay(renderer, canvas, maps), markers: missionMarkers}),
    kuiper: () => ({view: createKuiperBelt(renderer, canvas, maps), markers: kuiperMarkers}),
    expedition: () => ({view: createPlanetMissions(renderer, canvas, maps), markers: expeditionMarkers}),
  };
  const extraScenes = new Map();
  let extraSceneKey = '';
  let activeExtra;
  let interactionMode = 'rotate';
  const allMarkers = Object.values(markerGroups).flatMap(Object.values);

  const globeScene = new T.Scene();
  const ground = makeEarth(maps, 1, 112);
  const air = atmosphere(1);
  globeScene.add(ground.group, air);
  const sheet = new T.Mesh(new T.PlaneGeometry(4, 2), earthMaterial(maps, true));
  const chart = new T.Scene();
  chart.add(sheet);
  const moonScene = new T.Scene();
  const closeMoon = makeMoon(maps[3], 1, 160, maps[4]);
  moonScene.add(closeMoon);

  const space = new T.Scene();
  addStars(space);
  const earth = makeEarth(maps, unit(EARTH_RADIUS), 104);
  const lowOrbitAir = atmosphere(unit(EARTH_RADIUS));
  const moon = makeMoon(maps[3], unit(MOON_RADIUS), 26);
  const solarModel = makeSun(unit(SUN_RADIUS));
  const sun = solarModel.group;
  sun.position.x = -unit(SUN_DISTANCE);
  space.add(earth.group, lowOrbitAir, moon, sun);
  const halo = line(Array.from({length: 421}, (_, i) => toWorld(webbAt(i * HALO_PERIOD / 420))), '#ecc17a', .82);
  const lunar = line(Array.from({length: 281}, (_, i) => toWorld(moonAt(i * MOON_PERIOD / 280, false))), '#72cbd6', .68);
  const sunAxis = line([new T.Vector3(-unit(SUN_DISTANCE), 0, 0), new T.Vector3(unit(2200000), 0, 0)], '#435976', .65);
  const hubbleOrbit = line(Array.from({length: 241}, (_, i) => toWorld(hubbleAt(i * HUBBLE_PERIOD / 240, false))), '#8eafff', .92);
  space.add(halo, lunar, hubbleOrbit, sunAxis);

  const perspective = new T.PerspectiveCamera(37, 1, .075, 270);
  const orbitCamera = new T.OrthographicCamera(-1, 1, 1, -1, .01, 900);
  const mapCamera = new T.OrthographicCamera(-3, 3, 3, -3, .1, 10);
  mapCamera.position.z = 3;
  const bodyControls = new OrbitControls(perspective, canvas);
  const orbitControls = new OrbitControls(orbitCamera, canvas);
  const mapControls = new OrbitControls(mapCamera, canvas);
  const controls = [bodyControls, orbitControls, mapControls];
  for (const control of controls) {
    control.enableDamping = true;
    control.dampingFactor = .12;
    control.enablePan = false;
    control.enabled = false;
  }
  mapControls.enableRotate = false;
  mapControls.minZoom = .55;
  mapControls.maxZoom = 8;
  orbitControls.minZoom = .45;
  orbitControls.maxZoom = 14;
  const positions = {
    sun: sun.position, earth: new T.Vector3(), moon: moon.position,
    l1: new T.Vector3(-unit(l1Distance), 0, 0),
    l2: new T.Vector3(unit(L2_DISTANCE), 0, 0),
    webb: new T.Vector3(), hubble: new T.Vector3(),
  };

  const projected = new T.Vector3(), anchor = new T.Vector3();
  const direction = new T.Vector3();
  const ray = new T.Raycaster();
  const pointer = new T.Vector2();
  let pointerStart;
  let mode = '';
  let crop = '';
  let width = 0, height = 0;
  let lens = '';
  let sceneScale = '';
  let previousPreset;
  let previousHubblePreset;
  let amount = 0;
  let poseKey = '';
  let hubbleAmount = 0;
  let hubblePoseKey = '';
  let modeChange = true;
  let activeLabels = [];
  let latestState;
  let reportedModelStatus = '';

  function activeModel() {
    // main retains this mutable state object even when an image-only view skips render().
    // Inspect its current mode so a completed background request cannot affect that view.
    const activeMode = latestState?.mode ?? mode;
    return activeMode === 'parts' ? fineModels.webb : activeMode === 'hubble' ? fineModels.hubble : null;
  }

  function modelStatus() {
    const record = activeModel();
    if (!record) return null;
    return {
      id: record.id,
      status: record.status,
      message: record.status === 'loading' ? `正在加载${record.title}精细模型，首次打开可能需要一点时间。`
        : record.status === 'error' ? record.message : '',
    };
  }

  function reportModelStatus() {
    const value = modelStatus();
    const key = value ? [value.id, value.status, value.message].join(':') : '';
    if (key === reportedModelStatus) return;
    reportedModelStatus = key;
    onModelStatus?.(value);
  }

  function requestModel(record, retry = false) {
    if (record.pending) return record.pending;
    if (record.status === 'ready') return Promise.resolve(record.model);
    if (record.status === 'error' && !retry) return Promise.resolve(null);
    record.status = 'loading';
    record.message = '';
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 90_000);
    record.pending = Promise.resolve().then(() => record.load({signal: controller.signal})).then(model => {
      controller.signal.throwIfAborted();
      record.model = model;
      record.scene.add(model.root);
      if (record.id === 'webb') webb = model;
      else hubble = model;
      record.status = 'ready';
      // Apply the latest controls and camera on the next render of this model, never
      // from this asynchronous callback. Other scenes continue without interruption.
      record.needsReset = true;
      return model;
    }).catch(() => {
      record.status = 'error';
      record.message = controller.signal.aborted
        ? `${record.title}模型加载超时，请检查网络后重试。`
        : `${record.title}模型暂时无法加载，请检查网络后重试。`;
      return null;
    }).finally(() => {
      clearTimeout(timeout);
      record.pending = null;
      reportModelStatus();
    });
    reportModelStatus();
    return record.pending;
  }

  function renderModelPending(record) {
    if (record.status === 'idle') requestModel(record);
    tag.hidden = true;
    renderer.setClearColor(0x000000, 0);
    renderer.clear();
  }

  function size() {
    const w = Math.max(1, viewport.clientWidth);
    const h = Math.max(1, viewport.clientHeight);
    if (width === w && height === h && !modeChange) return;
    width = w; height = h;
    renderer.setSize(w, h, false);
    perspective.aspect = w / h;
    perspective.updateProjectionMatrix();
    sizeCamera(mapCamera, 4.45, w, h, 2.28);
    if (crop === 'full' && sceneScale === 'illustrated') sizeCamera(orbitCamera, 4.17, w, h, 1.32);
    else if (crop === 'full') sizeCamera(orbitCamera, 179, w, h, 6);
    else if (crop === 'hubble') sizeCamera(orbitCamera, .0179, w, h, .0179);
    else if (crop === 'moon') sizeCamera(orbitCamera, 1.05, w, h, 1.05);
    else sizeCamera(orbitCamera, 2.48, w, h, 1.23);
    modeChange = false;
  }

  function reset(state, view = 'front') {
    if (activeExtra) {
      activeExtra.view.reset(state, width, height);
      return;
    }
    if (mode === 'lesson') {
      lessons.reset(state, width, height);
      return;
    }
    if (mode === 'orbit' && crop === 'neighborhood') {
      neighborhood.reset(state, width, height);
      return;
    }
    if (mode === 'orbit' && crop === 'solar') {
      solarSystem.reset(state, width, height);
      return;
    }
    if (mode === 'orbit') {
      finishInteraction(orbitControls);
      orbitCamera.zoom = 1;
      const illustrated = sceneScale === 'illustrated';
      const framing = {
        full: illustrated ? [[.18, 0, .02], [-.95, 1.2, 4.1]] : [[-unit(SUN_DISTANCE) / 2, 0, 0], [0, 43, 188]],
        moon: [[0, 0, 0], [.34, 1.48, 1.12]],
        hubble: [[0, 0, 0], [-.022, .014, .023]],
        halo: [[.76, 0, .035], [1.05, .69, 2.33]],
      }[crop];
      orbitControls.target.set(...framing[0]);
      orbitCamera.position.copy(orbitControls.target).add(vec(framing[1]));
      orbitCamera.near = crop === 'hubble' ? .00025 : .01;
      orbitCamera.updateProjectionMatrix();
      orbitControls.update();
      return;
    }
    if (mode === 'observe') return;
    if (mode === 'earth' && lens === 'map') {
      finishInteraction(mapControls);
      mapControls.target.set(0, 0, 0);
      mapCamera.position.set(0, 0, 3);
      mapCamera.zoom = 1;
      mapCamera.updateProjectionMatrix();
      mapControls.update();
      return;
    }
    finishInteraction(bodyControls);
    const partMode = mode === 'parts';
    const narrow = Math.max(.53, Math.min(1, width / height));
    perspective.up.set(0, 1, 0);
    if (mode === 'hubble') {
      const viewpoint = state.hubbleView === 'tube' ? [.56, 1.55, 1.15] : [.97, .47, 1.33];
      perspective.fov = 38;
      let range = 26.2 * (1 + .34 * hubbleAmount) / narrow;
      bodyControls.target.set(0, 0, 0);
      if (hubble && state.hubbleIsolate && state.hubblePart) {
        const focus = hubble.focusBounds(state.hubblePart, state.hubbleExplode).getBoundingSphere(new T.Sphere());
        bodyControls.target.copy(focus.center);
        range = Math.max(2.6, focus.radius * 3.6 / narrow);
      }
      perspective.position.copy(vec(viewpoint).normalize().multiplyScalar(range).add(bodyControls.target));
      bodyControls.minDistance = 1.65;
      bodyControls.maxDistance = 95;
    } else if (!partMode && lens === 'moon') {
      const viewpoint = {
        near: [1.0, .105, -.055], far: [-1.0, .055, .07], south: [.055, -1.0, -.035],
      }[state.moonView];
      perspective.fov = 34;
      perspective.position.copy(vec(viewpoint).normalize().multiplyScalar(4.08 / Math.max(.81, narrow)));
      bodyControls.target.set(0, 0, 0);
      bodyControls.minDistance = 1.24; bodyControls.maxDistance = 9;
    } else if (!partMode) {
      perspective.fov = 38;
      perspective.position.set(-1.96, 1.12, -3.08).multiplyScalar(1 / Math.max(.86, narrow));
      bodyControls.target.set(0, 0, 0);
      bodyControls.minDistance = 1.28; bodyControls.maxDistance = 9;
    } else {
      const framing = view === 'back' ? [1.00, .66, 1.07]
        : view === 'hot' ? [.51, -1.08, -.68] : [-.78, .24, -1.02];
      perspective.fov = 36;
      const distance = view === 'hot' ? 45 : view === 'back' ? 41 : 34.25;
      bodyControls.target.set(0, .43 + state.explode * .62, .47);
      bodyControls.minDistance = 3;
      bodyControls.maxDistance = 106;
      let range = distance / narrow;
      if (webb && state.isolate && state.part) {
        const sphere = webb.focusBounds(state.part, state.layer, state.explode).getBoundingSphere(new T.Sphere());
        bodyControls.target.copy(sphere.center);
        range = Math.max(4.2, sphere.radius * 3.55 / narrow);
      }
      perspective.position.copy(vec(framing).normalize().multiplyScalar(range).add(bodyControls.target));
    }
    perspective.updateProjectionMatrix();
    bodyControls.update();
  }

  function setInteraction(next) {
    interactionMode = next === 'pan' ? 'pan' : 'rotate';
    const pan = interactionMode === 'pan';
    for (const control of controls) {
      control.enablePan = pan;
      control.mouseButtons.LEFT = pan ? T.MOUSE.PAN : T.MOUSE.ROTATE;
      control.touches.ONE = pan ? T.TOUCH.PAN : T.TOUCH.ROTATE;
    }
    solarSystem.setInteraction(interactionMode);
    neighborhood.setInteraction(interactionMode);
    lessons.setInteraction(interactionMode);
    activeExtra?.view.setInteraction(interactionMode);
  }

  function zoom(factor) {
    if (!Number.isFinite(factor) || factor <= 0) return;
    if (activeExtra) {
      activeExtra.view.zoom(factor);
      return;
    }
    if (mode === 'lesson') {
      lessons.zoom(factor);
      return;
    }
    if (mode === 'orbit' && crop === 'neighborhood') {
      neighborhood.zoom(factor);
      return;
    }
    if (mode === 'orbit' && crop === 'solar') {
      solarSystem.zoom(factor);
      return;
    }
    if (mode === 'observe') return;
    if (mode === 'orbit' || (mode === 'earth' && lens === 'map')) {
      const control = mode === 'orbit' ? orbitControls : mapControls;
      const camera = control.object;
      camera.zoom = T.MathUtils.clamp(camera.zoom * factor, control.minZoom, control.maxZoom);
      camera.updateProjectionMatrix();
      return;
    }
    direction.copy(perspective.position).sub(bodyControls.target);
    const distance = T.MathUtils.clamp(direction.length() / factor, bodyControls.minDistance, bodyControls.maxDistance);
    perspective.position.copy(bodyControls.target).addScaledVector(direction.normalize(), distance);
    bodyControls.update();
  }

  function change(state) {
    latestState = state;
    const route = state.mode === 'lesson' ? state.lesson : state.mode === 'orbit' ? state.crop
      : state.mode;
    const nextExtra = Object.hasOwn(extraSceneFactories, route) ? route : '';
    if (mode === state.mode && crop === state.crop && lens === state.earthView && sceneScale === state.scaleMode
      && extraSceneKey === nextExtra) {
      // Image-only views skip render(), so returning to this 3D scene may leave
      // the same mode key even though its model finished loading in the meantime.
      reportModelStatus();
      return;
    }
    if (extraSceneKey !== nextExtra) {
      activeExtra?.view.setEnabled(false);
      extraSceneKey = nextExtra;
      if (nextExtra && !extraScenes.has(nextExtra)) extraScenes.set(nextExtra, extraSceneFactories[nextExtra]());
      activeExtra = extraScenes.get(nextExtra);
      activeExtra?.view.setEnabled(true);
      activeExtra?.view.setInteraction(interactionMode);
    }
    const before = mode;
    mode = state.mode;
    previousPreset = previousHubblePreset = undefined;
    crop = state.crop;
    lens = state.earthView;
    sceneScale = state.scaleMode;
    modeChange = true;
    const solar = mode === 'orbit' && crop === 'solar';
    const nearby = mode === 'orbit' && crop === 'neighborhood';
    bodyControls.enabled = mode === 'parts' || mode === 'hubble' || (mode === 'earth' && lens !== 'map' && !activeExtra);
    orbitControls.enabled = mode === 'orbit' && !solar && !nearby && !activeExtra;
    mapControls.enabled = mode === 'earth' && lens === 'map';
    solarSystem.setEnabled(solar);
    neighborhood.setEnabled(nearby);
    lessons.setEnabled(mode === 'lesson' && !activeExtra);
    tag.hidden = true;
    for (const marker of allMarkers) marker.hidden = true;
    activeLabels = [];
    scale.hidden = true;
    size();
    if (mode !== 'parts' || before !== 'parts') reset(state, state.bodyView);
    if (mode === 'earth') ensureMapDetail(maps, lens === 'moon' ? 'moon' : 'earth');
    else if (mode === 'orbit' && ['moon', 'hubble', 'halo', 'full'].includes(crop)) {
      ensureMapDetail(maps, crop === 'moon' ? 'all' : 'earth');
    }
    const model = activeModel();
    if (model?.status === 'idle') requestModel(model);
    reportModelStatus();
  }

  function placeLabel(element, position, camera, offsetX, offsetY, message) {
    projected.copy(position).project(camera);
    const inside = Math.abs(projected.x) < .97 && Math.abs(projected.y) < .91 && projected.z <= 1 && projected.z >= -1;
    element.hidden = !inside;
    if (!inside) return;
    if (message) annotateText(element, message);
    positionMarker(element, (1 + projected.x) * width / 2, (1 - projected.y) * height / 2, offsetX, offsetY);
  }

  const labelSizes = new WeakMap();
  function positionMarker(element, x, y, offsetX, offsetY) {
    const key = `${width}:${height}:${element.textContent}`;
    let bounds = labelSizes.get(element);
    if (bounds?.key !== key) {
      bounds = {key, width: element.offsetWidth, height: element.offsetHeight};
      labelSizes.set(element, bounds);
    }
    const labelWidth = bounds.width;
    const safeX = T.MathUtils.clamp(offsetX, 4 - x, width - x - labelWidth - 4);
    const safeY = T.MathUtils.clamp(offsetY, 5 - y, height - y - bounds.height - 5);
    element.style.setProperty('--marker-x', x + 'px');
    element.style.setProperty('--marker-y', y + 'px');
    element.style.setProperty('--offset-x', safeX + 'px');
    element.style.setProperty('--offset-y', safeY + 'px');
  }

  function setScale(ruler) {
    scale.hidden = !ruler;
    if (!ruler) return;
    scale.style.width = ruler.width + 'px';
    if (scale.textContent !== ruler.label) scale.textContent = ruler.label;
  }

  function placeScale() {
    const range = (orbitCamera.right - orbitCamera.left) / orbitCamera.zoom * KM_PER_UNIT;
    const ideal = range * (width < 600 ? .23 : .19);
    const tick = 10 ** Math.floor(Math.log10(ideal));
    const length = tick * (ideal / tick >= 5 ? 5 : ideal / tick >= 2 ? 2 : 1);
    setScale({width: length / range * width, label: length.toLocaleString('zh-CN') + ' km'});
  }

  const positionDirection = new T.Vector3();
  const earthOrientation = new T.Matrix4();
  const greenwich = new T.Vector3(), north = new T.Vector3(), east = new T.Vector3();
  const lunarReference = lunar.geometry;
  const hubbleReference = hubbleOrbit.geometry;
  const webbReference = halo.geometry;
  let lunarEpoch, lunarGuide, hubbleGuide, hubbleSamples, webbGuide, webbSamples;

  function setOrbitGuides(state, rotating) {
    const {ephemeris, liveHubblePosition, liveHubbleOrbit, liveWebbPosition, liveWebbTrack, syncEpochMs} = state;
    if (!ephemeris) {
      lunar.geometry = lunarReference;
      hubbleOrbit.geometry = hubbleReference;
      halo.geometry = webbReference;
      return;
    }
    const periodMs = MOON_PERIOD * 86400000;
    const tick = syncEpochMs + Math.floor((ephemeris.epochMs - syncEpochMs) / periodMs) * periodMs;
    if (tick !== lunarEpoch) {
      const points = [];
      for (let i = 0; i <= 144; i++) {
        try {
          points.push(toWorld(liveEphemerisAt(tick + i * periodMs / 144).moon));
        } catch (error) {
          if (!(error instanceof RangeError)) throw error;
          break;
        }
      }
      lunarGuide?.dispose();
      lunarGuide = new T.BufferGeometry().setFromPoints(points);
      lunarEpoch = tick;
    }
    lunar.geometry = lunarGuide;
    if (liveHubbleOrbit !== hubbleSamples) {
      hubbleGuide?.dispose();
      hubbleGuide = liveHubbleOrbit?.length ? new T.BufferGeometry().setFromPoints(liveHubbleOrbit.map(toWorld)) : undefined;
      hubbleSamples = liveHubbleOrbit;
    }
    hubbleOrbit.geometry = liveHubblePosition && hubbleGuide ? hubbleGuide : hubbleReference;
    if (webbSamples !== liveWebbTrack) {
      webbGuide?.dispose();
      webbGuide = liveWebbTrack?.length ? new T.BufferGeometry().setFromPoints(liveWebbTrack.map(toWorld)) : undefined;
      webbSamples = liveWebbTrack;
    }
    halo.geometry = liveWebbPosition && webbGuide ? webbGuide : webbReference;
    const earth = ephemeris.planets.earth;
    const yaw = rotating ? Math.atan2(earth[2], earth[0]) : 0;
    lunar.rotation.y = yaw;
    if (liveHubblePosition) hubbleOrbit.rotation.y = yaw;
  }

  function renderOrbit(state) {
    const days = state.days;
    const illustrated = sceneScale === 'illustrated';
    const rotating = crop === 'halo' || crop === 'full';
    const wideIllustration = illustrated && crop !== 'hubble';
    const hubbleScale = wideIllustration ? 23 : illustrated ? 1.34 : 1;
    const live = state.ephemeris;
    const current = geocentricPositions(state, rotating);
    const startOfSunAxis = illustrated ? -1.35 : -unit(live ? Math.hypot(...current.sun) : SUN_DISTANCE);
    sun.position.x = startOfSunAxis;
    positions.l1.x = illustrated ? -.51 : -unit(l1Distance);
    const axis = sunAxis.geometry.attributes.position;
    if (Math.abs(axis.getX(0) - startOfSunAxis) > .0001) {
      axis.setX(0, startOfSunAxis);
      axis.needsUpdate = true;
      sunAxis.geometry.computeBoundingSphere();
    }
    sun.scale.setScalar(illustrated ? .415 : 1);
    earth.group.scale.setScalar(wideIllustration ? 16 : 1);
    moon.scale.setScalar(wideIllustration ? 18 : 1);
    hubbleOrbit.scale.setScalar(hubbleScale);
    moon.position.fromArray(current.moon).multiplyScalar(1 / KM_PER_UNIT);
    positionDirection.copy(moon.position).negate().normalize();
    moon.rotation.y = -Math.atan2(positionDirection.z, positionDirection.x);
    positions.webb.fromArray(current.webb).multiplyScalar(1 / KM_PER_UNIT);
    positions.hubble.fromArray(current.hubble).multiplyScalar(hubbleScale / KM_PER_UNIT);
    earth.group.rotation.set(0, TAU * days * (rotating ? 1 : 1.0027379), 0);
    if (live?.earthGreenwich && live?.earthNorth) {
      const axes = vector => rotating ? toEarthSunFrame(vector, live.planets.earth) : vector;
      greenwich.fromArray(axes(live.earthGreenwich));
      north.fromArray(axes(live.earthNorth));
      east.crossVectors(greenwich, north);
      earth.group.quaternion.setFromRotationMatrix(earthOrientation.makeBasis(greenwich, north, east));
    }
    lunar.rotation.y = rotating ? -days * TAU / EARTH_YEAR : 0;
    halo.visible = rotating;
    sun.visible = crop === 'full';
    if (sun.visible) solarModel.update(days);
    sunAxis.visible = rotating;
    moon.visible = lunar.visible = crop !== 'hubble';
    lowOrbitAir.visible = crop === 'hubble';
    hubbleOrbit.rotation.y = rotating ? -days * TAU / EARTH_YEAR : 0;
    setOrbitGuides(state, rotating);
    hubbleOrbit.visible = (crop !== 'full' || illustrated) && (!state.liveHubblePosition || Boolean(hubbleGuide));
    const sunDirection = live ? direction.fromArray(current.sun).normalize()
      : rotating ? axisSun : direction.set(...illumination(days));
    earth.surface.material.uniforms.lightDir.value.copy(sunDirection);
    moon.material.uniforms.lightDir.value.copy(sunDirection);
    lowOrbitAir.material.uniforms.lightDir.value.copy(sunDirection);
    orbitControls.update();
    renderer.render(space, orbitCamera);
    const visible = {
      full: ['sun', 'earth', 'moon', 'l1', 'l2', 'webb', 'hubble'],
      moon: ['earth', 'moon', 'hubble'],
      halo: ['earth', 'moon', 'l2', 'webb', 'hubble'],
      hubble: ['earth', 'hubble'],
    }[crop];
    const placement = crop === 'full' && !illustrated
      ? {sun: [-14, -27], earth: [-62, -34], moon: [-77, 32], l1: [-54, -64], l2: [-22, 46], webb: [10, -21], hubble: [-65, 9]}
      : {sun: [-14, -77], earth: [-15, -37], moon: [9, 12], l1: [8, -9], l2: [9, 9], webb: [10, -26], hubble: [9, crop === 'hubble' ? -27 : 13]};
    orbitCamera.getWorldDirection(positionDirection);
    const depth = positions.hubble.dot(positionDirection);
    const behindEarth = depth > 0 && positions.hubble.lengthSq() - depth ** 2 < unit(EARTH_RADIUS) ** 2;
    for (const [id, marker] of Object.entries(markers)) {
      const blocked = id === 'hubble' && crop === 'hubble' && behindEarth;
      const provenance = id === 'hubble' ? (live ? state.liveHubblePosition ? '哈勃 · 测轨' : '哈勃 · 示意' : '哈勃')
        : id === 'webb' ? (live ? state.liveWebbPosition ? '韦布 · 星历' : '韦布 · 示意' : '韦布') : undefined;
      if (state.markers && visible.includes(id) && !blocked) placeLabel(marker, positions[id], orbitCamera, ...placement[id], provenance);
      else marker.hidden = true;
    }
    if (illustrated) setScale(null);
    else placeScale();
  }

  function renderMarkers(result, elements, show, offsets = {}) {
    const labels = [];
    for (const marker of result.markers) {
      const label = elements[marker.id];
      if (!label) continue;
      label.hidden = !marker.visible || !show;
      if (label.hidden) continue;
      if (marker.name) annotateText(label, marker.name);
      if (marker.color) label.style.setProperty('--marker-color', marker.color);
      const offset = marker.offset ?? offsets[marker.id] ?? [9, -22];
      positionMarker(label, marker.x, marker.y, ...offset);
      labels.push(label);
    }
    for (const label of activeLabels) if (!labels.includes(label)) label.hidden = true;
    activeLabels = labels;
    setScale(result.scale ?? null);
    return result;
  }

  function renderEarth(state) {
    if (lens === 'moon') {
      const longitude = state.moonSunLon * DEG;
      const midLatitude = state.moonView === 'south' ? -.04 : .22;
      closeMoon.material.uniforms.lightDir.value.set(Math.cos(longitude), midLatitude, -Math.sin(longitude)).normalize();
      closeMoon.material.uniforms.reliefStrength.value = state.moonRelief ? 1 : 0;
      bodyControls.update();
      renderer.render(moonScene, perspective);
      return;
    }
    const {solarLon, clouds, grid} = state;
    const currentSun = state.syncEarthLighting ? state.ephemeris : null;
    const longitude = (currentSun?.subsolarLongitudeDeg ?? solarLon) * DEG;
    const latitude = (currentSun?.subsolarLatitudeDeg ?? 11.31) * DEG;
    direction.set(Math.cos(latitude) * Math.cos(longitude), Math.sin(latitude), -Math.cos(latitude) * Math.sin(longitude));
    const earth = lens === 'map' ? sheet : ground.surface;
    const uniforms = earth.material.uniforms;
    uniforms.lightDir.value.copy(direction);
    uniforms.clouds.value = Number(clouds);
    uniforms.latLines.value = Number(grid);
    air.material.uniforms.lightDir.value.copy(direction);
    if (lens === 'map') {
      mapControls.update();
      renderer.render(chart, mapCamera);
    }
    else {
      bodyControls.update();
      renderer.render(globeScene, perspective);
    }
  }

  function renderBody(state, dt) {
    if (!webb) return renderModelPending(fineModels.webb);
    if (!lighting) {
      environment ??= makeReflectionEnvironment(renderer);
      lighting = bodyLight(renderer, body, environment);
    }
    if (fineModels.webb.needsReset) {
      fineModels.webb.needsReset = false;
      poseKey = '';
      reset(state, state.bodyView);
    }
    const step = state.reduced ? 1 : 1 - Math.exp(-dt * 9);
    const before = amount;
    amount += (state.explode - amount) * step;
    if (Math.abs(amount - state.explode) < .001) amount = state.explode;
    if (width < height && !state.isolate && amount !== before) {
      const factor = (1 + .19 * amount) / (1 + .19 * before);
      perspective.position.sub(bodyControls.target).multiplyScalar(factor).add(bodyControls.target);
    }
    const key = [amount, state.part, state.isolate, state.layer].join(',');
    if (poseKey !== key) {
      webb.pose(amount, state.part, state.isolate, state.layer);
      poseKey = key;
    }
    if (state.light !== previousPreset || !renderer.shadowMap.enabled && state.light === 'sun') {
      lighting(state.light);
      previousPreset = state.light;
    }
    bodyControls.update();
    renderer.render(body, perspective);
    if (state.part && webb.anchor(state.part, state.layer, anchor)) placeLabel(tag, anchor, perspective, 13, -30, PARTS[state.part].title);
    else tag.hidden = true;
  }

  function renderHubble(state, dt) {
    if (!hubble) return renderModelPending(fineModels.hubble);
    if (!hubbleLighting) {
      environment ??= makeReflectionEnvironment(renderer);
      hubbleLighting = bodyLight(renderer, hubbleScene, environment);
    }
    if (fineModels.hubble.needsReset) {
      fineModels.hubble.needsReset = false;
      hubblePoseKey = '';
      reset(state);
    }
    const before = hubbleAmount;
    const step = state.reduced ? 1 : 1 - Math.exp(-dt * 9);
    hubbleAmount += (state.hubbleExplode - hubbleAmount) * step;
    if (Math.abs(hubbleAmount - state.hubbleExplode) < .001) hubbleAmount = state.hubbleExplode;
    if (!state.hubbleIsolate && before !== hubbleAmount) {
      const distanceFactor = (1 + .34 * hubbleAmount) / (1 + .34 * before);
      perspective.position.sub(bodyControls.target).multiplyScalar(distanceFactor).add(bodyControls.target);
    }
    const key = [hubbleAmount, state.hubblePart, state.hubbleIsolate].join(',');
    if (hubblePoseKey !== key) {
      hubble.pose(hubbleAmount, state.hubblePart, state.hubbleIsolate);
      hubblePoseKey = key;
    }
    if (state.hubbleLight !== previousHubblePreset || !renderer.shadowMap.enabled && state.hubbleLight === 'sun') {
      hubbleLighting(state.hubbleLight);
      previousHubblePreset = state.hubbleLight;
    }
    bodyControls.update();
    renderer.render(hubbleScene, perspective);
    if (state.hubblePart && hubble.anchor(state.hubblePart, anchor)) {
      placeLabel(tag, anchor, perspective, 13, -30, HUBBLE_PARTS[state.hubblePart].title);
    } else tag.hidden = true;
  }

  function visiblePart(object, root) {
    if (!object.isMesh) return '';
    let id = '';
    for (let node = object; node && node !== root; node = node.parent) {
      if (!node.visible) return '';
      if (!id) id = node.userData.part ?? '';
    }
    return id;
  }

  canvas.addEventListener('pointerdown', (event) => {
    const model = mode === 'hubble' ? hubble : mode === 'parts' ? webb : null;
    if (event.isPrimary && event.button === 0 && model) {
      pointerStart = [event.clientX, event.clientY];
    }
  });
  canvas.addEventListener('pointercancel', () => { pointerStart = undefined; });
  canvas.addEventListener('pointerup', (event) => {
    const start = pointerStart;
    pointerStart = undefined;
    if ((mode !== 'parts' && mode !== 'hubble') || !start || Math.hypot(event.clientX - start[0], event.clientY - start[1]) > 5) return;
    const rect = canvas.getBoundingClientRect();
    pointer.set(2 * (event.clientX - rect.left) / rect.width - 1, 1 - 2 * (event.clientY - rect.top) / rect.height);
    ray.setFromCamera(pointer, perspective);
    const root = mode === 'hubble' ? hubble?.root : webb?.root;
    if (!root) return;
    for (const {object} of ray.intersectObject(root, true)) {
      const id = visiblePart(object, root);
      if (id) {
        onPartSelected?.(id, mode);
        break;
      }
    }
  });

  return {
    resize: size,
    reset,
    setInteraction,
    zoom,
    modelStatus,
    retryModel() {
      const record = activeModel();
      return record ? requestModel(record, true) : Promise.resolve(null);
    },
    setSkyDirection(azimuth, altitude) {
      if (extraSceneKey === 'sky') activeExtra.view.setDirection(azimuth, altitude);
    },
    render(state, dt) {
      change(state);
      if (activeExtra) {
        if (extraSceneKey === 'solar-weather' && state.solarMode === 'observation') {
          for (const label of activeLabels) label.hidden = true;
          activeLabels = [];
          setScale(null);
          return;
        }
        const showLabels = ['lesson', 'earth', 'mission', 'sky'].includes(mode) || state.markers;
        return renderMarkers(activeExtra.view.render(state, width, height), activeExtra.markers, showLabels);
      }
      if (mode === 'lesson') return renderMarkers(lessons.render(state, width, height), lessonMarkers, true, lessonOffsets);
      if (mode === 'orbit' && crop === 'neighborhood') {
        return renderMarkers(neighborhood.render(state, width, height), neighborhoodMarkers, state.markers);
      }
      if (mode === 'orbit' && crop === 'solar') return renderMarkers(solarSystem.render(state, width, height), solarMarkers, state.markers);
      if (mode === 'orbit') renderOrbit(state);
      else if (mode === 'earth') renderEarth(state);
      else if (mode === 'observe') observation.render(state, width, height);
      else if (mode === 'hubble') renderHubble(state, dt);
      else if (mode === 'parts') renderBody(state, dt);
    },
  };
}
