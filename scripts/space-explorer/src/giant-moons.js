import * as T from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
import {TAU, wrap} from './dynamics.js';
import {GIANT_MOON_MARKERS, GIANT_MOON_SOURCES as DATA_SOURCES, GIANT_MOON_TARGETS, moonPositionKm} from './giant-moon-data.js';
import {giantMoonMaps} from './giant-moon-maps.js';

export {GIANT_MOON_TARGETS, GIANT_MOON_MARKERS};

export const GIANT_MOON_SOURCES = [
  ...DATA_SOURCES,
  {title: '木星影像 · NASA / JPL / SSI（大红斑增色）', href: 'https://science.nasa.gov/photojournal/cassinis-best-maps-of-jupiter-cylindrical-map/'},
  {title: '木星卫星影像 · NASA / JPL / USGS', href: 'https://fdp.astrogeology.usgs.gov/fdp/jupiter/'},
  {title: '土卫二影像 · NASA / JPL / SSI', href: 'https://science.nasa.gov/photojournal/map-of-enceladus/'},
  {title: '泰坦红外底图 · USGS / Cassini ISS · J. Perry 等', href: 'https://astrogeology.usgs.gov/search/map/titan_cassini_iss_near_global_mosaic_450m'},
  {title: '土星纹理 · Solar System Scope（缩放）', href: 'https://www.solarsystemscope.com/textures/'},
  {title: '土星纹理许可 · CC BY 4.0', href: 'https://creativecommons.org/licenses/by/4.0/'},
];

const KM_PER_UNIT = 100000;
const sunlight = new T.Vector3(-.68, .47, 1.1).normalize();
const overviewDirection = new T.Vector3(.32, .66, 1.23).normalize();
const detailDirection = new T.Vector3(.17, .29, 1.35).normalize();
const tintByBody = {
  jupiter: '#ffffff', saturn: '#fff4e0', io: '#fff1bc', europa: '#f5ecdb',
  ganymede: '#f5e8db', callisto: '#d0b4a5', enceladus: '#e0f4ff', titan: '#f4a252',
};

function surfaceMaterial(id, loader) {
  const mapReady = {value: 0};
  const texture = loader.load(giantMoonMaps[id], () => { mapReady.value = 1; });
  texture.colorSpace = T.SRGBColorSpace;
  texture.anisotropy = 4;
  return new T.ShaderMaterial({
    uniforms: {
      bodyMap: {value: texture},
      mapReady,
      sunDirection: {value: sunlight},
      tint: {value: new T.Color(tintByBody[id])},
      titanHaze: {value: id === 'titan' ? 1 : 0},
      spotContrast: {value: id === 'jupiter' ? 1 : 0},
      imageGain: {value: id === 'callisto' ? 1.56 : 1.0},
    },
    vertexShader: `
      varying vec2 mappedUv;
      varying vec3 viewNormal;
      void main() {
        mappedUv = uv;
        viewNormal = normalize(normalMatrix * normal);
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: `
      uniform sampler2D bodyMap;
      uniform float mapReady;
      uniform vec3 sunDirection;
      uniform vec3 tint;
      uniform float titanHaze;
      uniform float spotContrast;
      uniform float imageGain;
      varying vec2 mappedUv;
      varying vec3 viewNormal;
      void main() {
        vec3 terrain = tint * .48;
        if (mapReady > .5) terrain = tint * (0.012 + texture2D(bodyMap, mappedUv).rgb * imageGain);
        float spot = 1.0 - smoothstep(.4, 1.1, length((mappedUv - vec2(.359, .388)) / vec2(.035, .036)));
        terrain *= mix(vec3(1.0), vec3(1.17, .77, .65), spot * spotContrast * .82);
        float sun = dot(normalize(viewNormal), normalize(mat3(viewMatrix) * sunDirection));
        float limb = 1.0 - max(normalize(viewNormal).z, 0.0);
        float lit = .081 + 1.22 * pow(max(sun, 0.0), .63);
        if (titanHaze > .5) {
          float wisps = .015 * sin(mappedUv.y * 41.0 + 3.0 * sin(mappedUv.x * 6.283)) +
                        .009 * sin(mappedUv.y * 89.0 + 1.5 * sin(mappedUv.x * 12.566));
          terrain = mix(terrain, tint * (.58 + wisps), .86);
          terrain += vec3(.32, .135, .042) * pow(limb, 3.0) * (.55 + .45 * max(sun, 0.0));
        }
        gl_FragColor = vec4(terrain * lit, 1.0);
        #include <tonemapping_fragment>
        #include <colorspace_fragment>
      }
    `,
  });
}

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

function saturnRings() {
  const geometry = new T.RingGeometry(1.25, 2.33, 192, 2);
  geometry.rotateX(Math.PI / 2);
  const material = new T.ShaderMaterial({
    side: T.DoubleSide, transparent: true, depthWrite: false,
    uniforms: {sunDirection: {value: sunlight}},
    vertexShader: `
      varying vec3 ringPosition;
      void main() {
        ringPosition = position;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: `
      uniform vec3 sunDirection;
      varying vec3 ringPosition;
      void main() {
        float r = length(ringPosition.xz);
        float division = smoothstep(.021, .039, abs(r - 2.012));
        float enckeGap = .63 + .37 * smoothstep(.001, .005, abs(r - 2.257));
        float innerVeil = mix(.27, .78, smoothstep(1.49, 1.55, r));
        float outerVeil = 1.0 - .42 * smoothstep(2.04, 2.07, r);
        float thinBands = 1.0 - smoothstep(.002, .012, fwidth(r));
        float lines = .73 + .11 * sin(193. * r) + .075 * thinBands * sin(540. * r + .45 * sin(117. * r));
        float wideBands = .59 + .25 * sin(r * 25.) + .12 * sin(r * 78.);
        float edge = smoothstep(1.245, 1.288, r) * (1.0 - smoothstep(2.302, 2.33, r));
        float behind = dot(ringPosition, sunDirection);
        float closest = length(ringPosition - behind * sunDirection);
        float shadow = (1. - step(0., behind)) * (1. - smoothstep(.91, 1.05, closest));
        vec3 dust = mix(vec3(.39, .30, .20), vec3(.92, .80, .61), wideBands);
        gl_FragColor = vec4(dust * (1.0 - .89 * shadow), innerVeil * outerVeil * lines * division * enckeGap * edge);
        #include <tonemapping_fragment>
        #include <colorspace_fragment>
      }
    `,
  });
  return new T.Mesh(geometry, material);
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
  const camera = new T.OrthographicCamera(-1, 1, 1, -1, .0001, 190);
  const controls = new OrbitControls(camera, canvas);
  controls.enableDamping = true;
  controls.dampingFactor = .16;
  controls.enablePan = false;
  controls.enabled = false;
  controls.minZoom = .46;
  controls.maxZoom = 32;

  const loader = new T.TextureLoader();
  const sphere = new T.SphereGeometry(1, 84, 52);
  const bodies = new Map();
  for (const item of GIANT_MOON_TARGETS) {
    const root = new T.Group();
    const globe = new T.Mesh(sphere, surfaceMaterial(item.id, loader));
    if (item.polarRadiusKm) globe.scale.y = item.polarRadiusKm / item.equatorialRadiusKm;
    root.add(globe);
    if (item.id === 'saturn') root.add(saturnRings());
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
      const radius = real ? (item.equatorialRadiusKm ?? item.radiusKm) / KM_PER_UNIT : item.diagramRadius;
      root.scale.setScalar(radius);
      bodies.get(item.id).radius = radius;
      if (item.parent) {
        const axisFactor = real ? 1 : item.diagramAxis * KM_PER_UNIT / item.axisKm;
        root.position.set(...moonPositionKm(item, days)).multiplyScalar(axisFactor / KM_PER_UNIT);
        globe.rotation.y = Math.atan2(root.position.x, root.position.z) + Math.PI;
        track.scale.setScalar(axisFactor);
        track.visible = !current.item.parent;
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
    const widthAtOne = Math.max(contentWidth, contentHeight * aspect);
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
    const resize = lastWidth !== width || lastHeight !== height;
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
    controls.update();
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
