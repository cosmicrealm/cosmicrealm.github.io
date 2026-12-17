import {frameHeight, frameChanged, updateOrbit} from './camera-frame.js';
import {loadPlanetDetail, planetMaterial, planetRings, shapePlanet} from './planet-lighting.js';
import {addCelestialSky} from './celestial-sky.js';
import * as T from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
import {TAU, wrap} from './dynamics.js';
import {GIANT_MOON_MARKERS, GIANT_MOON_SOURCES as DATA_SOURCES, GIANT_MOON_TARGETS, moonPositionKm} from './giant-moon-data.js';

export {GIANT_MOON_TARGETS, GIANT_MOON_MARKERS};

export const GIANT_MOON_SOURCES = [
  ...DATA_SOURCES,
  {title: '木星影像 · NASA / JPL / SSI（大红斑增色）', href: 'https://science.nasa.gov/photojournal/cassinis-best-maps-of-jupiter-cylindrical-map/'},
  {title: '木星卫星影像 · NASA / JPL / USGS', href: 'https://fdp.astrogeology.usgs.gov/fdp/jupiter/'},
  {title: '天王星内环 · NASA（宽度示意）', href: 'https://nssdc.gsfc.nasa.gov/planetary/factsheet/uranringfact.html'},
  {title: '土卫二影像 · NASA / JPL / SSI', href: 'https://science.nasa.gov/photojournal/map-of-enceladus/'},
  {title: '泰坦红外底图 · USGS / Cassini ISS · J. Perry 等', href: 'https://astrogeology.usgs.gov/search/map/titan_cassini_iss_near_global_mosaic_450m'},
  {title: '水星、金星云层、火星、土星、天王星和海王星纹理 · Solar System Scope（缩放、渲染调色）', href: 'https://www.solarsystemscope.com/textures/'},
  {title: '行星纹理许可 · CC BY 4.0', href: 'https://creativecommons.org/licenses/by/4.0/'},
];

const KM_PER_UNIT = 100000;
const sunlight = new T.Vector3(-.68, .47, 1.1).normalize();
const overviewDirection = new T.Vector3(.32, .66, 1.23).normalize();
const detailDirection = new T.Vector3(.17, .29, 1.35).normalize();
function titanAtmosphere(sphere) {
  const material = new T.ShaderMaterial({
    transparent: true, depthWrite: false, blending: T.AdditiveBlending,
    uniforms: {sunDirection: {value: sunlight}},
    vertexShader: `
      varying vec3 viewNormal;
      void main() {
        viewNormal = normalize(normalMatrix * normal);
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: `
      uniform vec3 sunDirection;
      varying vec3 viewNormal;
      void main() {
        float grazing = 1.0 - max(normalize(viewNormal).z, 0.0);
        float lit = smoothstep(-.38, .42, dot(normalize(viewNormal), normalize(mat3(viewMatrix) * sunDirection)));
        vec3 tint = mix(vec3(.38, .10, .016), vec3(.89, .46, .20), lit);
        gl_FragColor = vec4(tint, .44 * pow(grazing, 3.4) * (.35 + .65 * lit));
        #include <colorspace_fragment>
      }
    `,
  });
  const mesh = new T.Mesh(sphere, material);
  mesh.scale.setScalar(1.037);
  return mesh;
}

function makeOrbit(item) {
  const samples = Array.from({length: 256}, (_, i) =>
    new T.Vector3(...moonPositionKm(item, item.periodDays * i / 256)).multiplyScalar(1 / KM_PER_UNIT));
  const track = new T.LineLoop(
    new T.BufferGeometry().setFromPoints(samples),
    new T.LineBasicMaterial({color: item.color, opacity: .51, transparent: true, depthWrite: false, toneMapped: false}),
  );
  return track;
}

function ruler(camera, width) {
  const kmPerPixel = (camera.right - camera.left) * KM_PER_UNIT / (width * camera.zoom);
  const ideal = kmPerPixel * Math.min(126, width * .21);
  const order = 10 ** Math.floor(Math.log10(ideal));
  const length = order * (ideal >= 5 * order ? 5 : ideal >= 2 * order ? 2 : 1);
  const distance = length >= 1 ? length.toLocaleString('zh-CN') + ' km' : Math.round(length * 1000) + ' m';
  return {width: length / kmPerPixel, label: distance};
}

export function createGiantMoons(renderer, canvas, _maps, onTarget) {
  const scene = new T.Scene();
  addCelestialSky(scene);
  const camera = new T.OrthographicCamera(-1, 1, 1, -1, .0001, 190);
  const controls = new OrbitControls(camera, canvas);
  controls.enableDamping = true;
  controls.dampingFactor = .16;
  controls.enablePan = false;
  controls.enabled = false;
  controls.minZoom = .46;
  controls.maxZoom = 32;

  const sphere = new T.SphereGeometry(1, 84, 52);
  const bodies = new Map();
  for (const item of GIANT_MOON_TARGETS) {
    const root = new T.Group();
    const globe = new T.Mesh(sphere, planetMaterial(item.id, null, sunlight, item.color));
    shapePlanet(globe, item.id);
    root.add(globe);
    if (item.id === 'saturn') root.add(planetRings(item.id, sunlight));
    if (item.id === 'titan') root.add(titanAtmosphere(sphere));
    scene.add(root);
    const track = item.parent ? makeOrbit(item) : null;
    if (track) scene.add(track);
    bodies.set(item.id, {item, root, globe, track, radius: 0});
  }

  const targetMotion = new T.Vector3();
  const lastFocus = new T.Vector3();
  const projected = new T.Vector3();
  const viewDirection = new T.Vector3();
  let labels = [];
  let lastTarget, lastScale, lastWidth, lastHeight;
  let pointerStart;

  function subject(state) {
    return bodies.get(state.giantMoonTarget) ?? bodies.get('jupiter');
  }

  function updateBodies(state) {
    const current = subject(state);
    const family = current.item.parent ?? current.item.id;
    const real = state.scaleMode === 'real';
    const days = state.days ?? 0;
    for (const {item, root, globe, track} of bodies.values()) {
      root.visible = item.id === family || item.parent === family;
      if (!root.visible) {
        if (track) track.visible = false;
        continue;
      }
      if (lastTarget !== current.item.id) loadPlanetDetail(item.id, globe.material);
      const radius = real ? (item.equatorialRadiusKm ?? item.radiusKm) / KM_PER_UNIT : item.diagramRadius;
      root.scale.setScalar(radius);
      bodies.get(item.id).radius = radius;
      if (item.parent) {
        const axisFactor = real ? 1 : item.diagramAxis * KM_PER_UNIT / item.axisKm;
        root.position.set(...moonPositionKm(item, days)).multiplyScalar(axisFactor / KM_PER_UNIT);
        globe.rotation.y = Math.atan2(root.position.x, root.position.z) + Math.PI;
        track.scale.setScalar(axisFactor);
        track.visible = !state.immersive && !current.item.parent;
      } else {
        // At zero the visible hemisphere of the Cassini map includes the Great Red Spot.
        const phase = item.id === 'jupiter' ? -.67 : .43;
        globe.rotation.y = phase + TAU * wrap(days, item.spinDays) / item.spinDays;
      }
    }
  }

  function frameCamera(state, width, height) {
    const current = subject(state);
    const real = state.scaleMode === 'real';
    const aspect = width / height;
    const satellite = !!current.item.parent;
    const outer = current.item.id === 'jupiter' ? bodies.get('callisto').item : bodies.get('titan').item;
    const systemRadius = real ? outer.axisKm / KM_PER_UNIT : outer.diagramAxis;
    const contentWidth = satellite ? current.radius * 3.14 : systemRadius * 2.39;
    const contentHeight = satellite ? contentWidth : systemRadius * 1.72;
    const safeHeight = frameHeight(camera, canvas, width, height);
    const widthAtOne = Math.max(contentWidth, contentHeight * width / safeHeight);
    camera.left = -widthAtOne / 2;
    camera.right = widthAtOne / 2;
    camera.top = widthAtOne / aspect / 2;
    camera.bottom = -camera.top;
    camera.updateProjectionMatrix();
    lastWidth = width;
    lastHeight = height;
  }

  function reset(state, width, height) {
    controls.enableDamping = false;
    controls.update();
    controls.enableDamping = true;
    const current = subject(state);
    updateBodies(state);
    lastTarget = current.item.id;
    lastScale = state.scaleMode;
    lastFocus.copy(current.root.position);
    controls.target.copy(lastFocus);
    const direction = current.item.parent ? detailDirection : overviewDirection;
    camera.position.copy(controls.target).addScaledVector(direction, 60);
    camera.zoom = 1;
    frameCamera(state, width, height);
    controls.update();
  }

  function render(state, width, height) {
    const current = subject(state);
    const resize = lastWidth !== width || lastHeight !== height || frameChanged(camera, canvas);
    if (lastTarget !== current.item.id || lastScale !== state.scaleMode) reset(state, width, height);
    else {
      updateBodies(state);
      if (resize) frameCamera(state, width, height);
    }
    if (current.item.parent) {
      targetMotion.copy(current.root.position).sub(lastFocus);
      controls.target.add(targetMotion);
      camera.position.add(targetMotion);
      lastFocus.copy(current.root.position);
    }
    updateOrbit(controls, state);
    renderer.render(scene, camera);
    camera.getWorldDirection(viewDirection);

    const host = bodies.get(current.item.parent ?? current.item.id);
    const detail = !!current.item.parent;
    labels = Array.from(bodies.values(), ({item, root}) => {
      const hiddenByHost = item.parent && root.position.dot(viewDirection) > 0 &&
        root.position.lengthSq() - root.position.dot(viewDirection) ** 2 < host.radius ** 2;
      projected.copy(root.position).project(camera);
      return {
        id: item.id, name: item.label, color: item.color,
        radiusPx: root.scale.x * width * camera.zoom / (camera.right - camera.left),
        x: (1 + projected.x) * width / 2,
        y: (1 - projected.y) * height / 2,
        visible: root.visible && !hiddenByHost && (!detail || current.item.id === item.id)
          && Math.abs(projected.x) < .96 && Math.abs(projected.y) < .89 && projected.z >= -1 && projected.z <= 1,
        offset: item.parent ? projected.x >= 0 ? [-90, -23] : [9, -23] : [10, 14],
      };
    });
    const real = state.scaleMode === 'real';
    return {
      markers: labels,
      scale: real ? ruler(camera, width) : null,
      metrics: current.item.parent ? {
        distanceKm: Math.hypot(...moonPositionKm(current.item, state.days ?? 0)),
        periodDays: current.item.periodDays,
      } : null,
    };
  }

  canvas.addEventListener('pointerdown', event => {
    if (controls.enabled && event.isPrimary && event.button === 0) pointerStart = [event.clientX, event.clientY];
  });
  canvas.addEventListener('pointercancel', () => { pointerStart = null; });
  canvas.addEventListener('pointerup', event => {
    const start = pointerStart;
    pointerStart = null;
    if (!controls.enabled || !start || Math.hypot(event.clientX - start[0], event.clientY - start[1]) > 6) return;
    const rect = canvas.getBoundingClientRect();
    let candidate, minimum = 20;
    for (const marker of labels) {
      if (!marker.visible) continue;
      const distance = Math.hypot(marker.x + rect.left - event.clientX, marker.y + rect.top - event.clientY);
      if (distance >= minimum) continue;
      minimum = distance;
      candidate = marker.id;
    }
    if (candidate) onTarget?.(candidate);
  });

  return {
    setEnabled(enabled) { controls.enabled = enabled; },
    reset,
    render,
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
  };
}
