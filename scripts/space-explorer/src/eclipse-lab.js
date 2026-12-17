import {updateOrbit} from './camera-frame.js';
import * as T from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
import {DEG, EARTH_RADIUS, MOON_DISTANCE, MOON_RADIUS, SUN_DISTANCE, SUN_RADIUS, TAU} from './dynamics.js';
import {atmosphere, makeEarth, makeMoon} from './planet.js';
import {makeSun} from './sun-visualization.js';

const ORBIT_RADIUS = 5.28;
const KM_TO_WORLD = ORBIT_RADIUS / MOON_DISTANCE;
const SUN_MARKER_X = -7.02;
const SYNODIC_MONTH = 29.530589;
const LUNAR_INCLINATION = 5.145;
const ORBIT_SEGMENTS = 320;
const Y_AXIS = new T.Vector3(0, 1, 0);
const TO_SUN = new T.Vector3(-1, 0, 0);

export const ECLIPSE_SOURCE = 'https://science.nasa.gov/eclipses/geometry/';
export const ECLIPSE_TYPES_SOURCE = 'https://science.nasa.gov/eclipses/types/';
// Representative distances; these are controlled geometry lessons, not dated predictions.
export const ECLIPSE_DISTANCE_RANGE = {min: 356500, max: 406700, mean: MOON_DISTANCE};
export const ECLIPSE_PRESETS = [
  {id: 'solar-total', name: '日全食', state: {eclipseProgress: 0, eclipseDistanceKm: 356500, eclipseNodeDeg: 0}},
  {id: 'solar-annular', name: '日环食', state: {eclipseProgress: 0, eclipseDistanceKm: 406700, eclipseNodeDeg: 0}},
  {id: 'solar-partial', name: '日偏食', state: {eclipseProgress: .001, eclipseDistanceKm: 384400, eclipseNodeDeg: 0}},
  {id: 'lunar-total', name: '月全食', state: {eclipseProgress: .5, eclipseDistanceKm: 384400, eclipseNodeDeg: 0}},
  {id: 'lunar-partial', name: '月偏食', state: {eclipseProgress: .5, eclipseDistanceKm: 384400, eclipseNodeDeg: 8}},
  {id: 'lunar-penumbral', name: '半影月食', state: {eclipseProgress: .5, eclipseDistanceKm: 384400, eclipseNodeDeg: 13}},
  {id: 'no-eclipse', name: '新月却无食', state: {eclipseProgress: 0, eclipseDistanceKm: 384400, eclipseNodeDeg: 57}},
].map(preset => ({...preset, state: {...preset.state, eclipseTilt: true, eclipseAlignment: preset.state.eclipseNodeDeg === 0 ? 'aligned' : 'offset'}}));
export const ECLIPSE_PHASES = [
  {progress: 0, name: '新月'},
  {progress: .25, name: '上弦月'},
  {progress: .50, name: '满月'},
  {progress: .75, name: '下弦月'},
];

export const ECLIPSE_MARKERS = [
  {id: 'eclipse-earth', name: '地球', color: '#b6ddff', offset: [-20, 13], size: 13},
  {id: 'eclipse-moon', name: '月球', color: '#f2eafa', offset: [10, -32], size: 17},
  {id: 'eclipse-sun', name: '太阳方向', color: '#ffd18c', offset: [-30, 19], size: 11},
  {id: 'eclipse-node', name: '升交点', color: '#ffe0a2', offset: [12, 7], size: 18},
  {id: 'eclipse-antinode', name: '降交点', color: '#ffe0a2', offset: [-49, 7], size: 18},
  {id: 'eclipse-plane', name: '黄道面', color: '#81c6ee', offset: [-25, 11], size: 10},
];

const phaseNames = ['新月（朔）', '蛾眉月', '上弦月', '盈凸月', '满月（望）', '亏凸月', '下弦月', '残月'];

function moonPosition(progress, inclination, node, radius) {
  // Keep the projected Sun–Earth–Moon angle equal to the phase input.
  const longitude = TAU * progress;
  const x = -Math.cos(longitude);
  const z = Math.sin(longitude);
  const y = (x * Math.sin(node) - z * Math.cos(node)) * Math.tan(inclination);
  return new T.Vector3(x, y, z).setLength(radius);
}

function coneRadius(sourceRadius, objectRadius, separation, behind, inner) {
  const slope = Math.tan(Math.asin((sourceRadius + (inner ? -objectRadius : objectRadius)) / separation));
  return objectRadius + behind * slope * (inner ? -1 : 1);
}

function circleOverlap(r, R, distance) {
  if (distance >= r + R || R <= 0) return 0;
  if (distance <= Math.abs(R - r)) return Math.min(1, (R / r) ** 2);
  const d2 = distance ** 2;
  const r2 = r ** 2, R2 = R ** 2;
  const a = Math.acos(T.MathUtils.clamp((d2 + r2 - R2) / (2 * distance * r), -1, 1));
  const b = Math.acos(T.MathUtils.clamp((d2 + R2 - r2) / (2 * distance * R), -1, 1));
  const triangle = Math.sqrt(Math.max(0, (-distance + r + R) * (distance + r - R) * (distance - r + R) * (distance + r + R))) * .5;
  return (r2 * a + R2 * b - triangle) / (Math.PI * r2);
}

export function eclipseMetrics(state = {}) {
  const progress = T.MathUtils.clamp(Number.isFinite(state.eclipseProgress) ? state.eclipseProgress : 0, 0, 1);
  const inclinationDeg = state.eclipseTilt === false ? 0 : LUNAR_INCLINATION;
  const distanceKm = T.MathUtils.clamp(Number.isFinite(state.eclipseDistanceKm) ? state.eclipseDistanceKm : MOON_DISTANCE,
    ECLIPSE_DISTANCE_RANGE.min, ECLIPSE_DISTANCE_RANGE.max);
  const nodeDeg = Number.isFinite(state.eclipseNodeDeg) ? T.MathUtils.clamp(state.eclipseNodeDeg, 0, 90)
    : state.eclipseAlignment === 'aligned' ? 0 : 57;
  const alignment = nodeDeg === 0 ? 'aligned' : 'offset';
  const node = nodeDeg * DEG;
  const p = moonPosition(progress, inclinationDeg * DEG, node, distanceKm);
  const sunToMoon = p.clone().add(new T.Vector3(SUN_DISTANCE, 0, 0));
  const sourceDistance = sunToMoon.length();
  const shadowDirection = sunToMoon.divideScalar(sourceDistance);
  const moonShadowDistance = -p.dot(shadowDirection);
  const earthShadowDistance = p.x;
  const moonAxisMiss = Math.sqrt(Math.max(0, p.lengthSq() - moonShadowDistance ** 2));
  const earthAxisMiss = Math.hypot(p.y, p.z);
  const axisMissKm = p.x <= 0 ? moonAxisMiss : earthAxisMiss;
  const moonPenumbra = coneRadius(SUN_RADIUS, MOON_RADIUS, sourceDistance, moonShadowDistance, false);
  const earthPenumbra = coneRadius(SUN_RADIUS, EARTH_RADIUS, SUN_DISTANCE, earthShadowDistance, false);
  const earthUmbra = coneRadius(SUN_RADIUS, EARTH_RADIUS, SUN_DISTANCE, earthShadowDistance, true);
  const nearNew = p.x < 0 && moonAxisMiss < distanceKm * Math.sin(9 * DEG);
  const nearFull = p.x > 0 && earthAxisMiss < distanceKm * Math.sin(9 * DEG);
  const lunarCoreCover = nearFull ? circleOverlap(MOON_RADIUS, earthUmbra, earthAxisMiss) : 0;
  const lunarPenCover = nearFull ? circleOverlap(MOON_RADIUS, earthPenumbra, earthAxisMiss) : 0;

  // A fixed point on the Sun-facing surface at local noon. A global solar eclipse
  // does not imply that this particular observer sees an eclipse.
  const observerToMoon = p.clone().add(new T.Vector3(EARTH_RADIUS, 0, 0));
  const sunAngle = Math.asin(SUN_RADIUS / (SUN_DISTANCE - EARTH_RADIUS));
  const moonAngle = Math.asin(MOON_RADIUS / observerToMoon.length());
  const separation = observerToMoon.angleTo(TO_SUN) / sunAngle;
  const transverse = Math.hypot(p.y, p.z);
  const moonRadius = moonAngle / sunAngle;
  const sunAboveHorizon = observerToMoon.x < 0;
  const coverage = sunAboveHorizon ? circleOverlap(1, moonRadius, separation) : 0;
  const solarKind = coverage <= 0 ? 'none' : separation + 1 <= moonRadius ? 'total'
    : separation + moonRadius <= 1 ? 'annular' : 'partial';
  const solarObserver = {
    label: '地球朝日面正午观测点', sunRadius: 1, moonRadius,
    offsetX: transverse > 0 ? p.z / transverse * separation : 0,
    offsetY: transverse > 0 ? p.y / transverse * separation : 0,
    coverage, kind: solarKind, sunAboveHorizon,
    sunAngularDiameterDeg: 2 * sunAngle / DEG, moonAngularDiameterDeg: 2 * moonAngle / DEG,
  };
  const lunarKind = lunarCoreCover >= .99999 ? 'total' : lunarCoreCover > 0 ? 'partial'
    : lunarPenCover > 0 ? 'penumbral' : 'none';
  const lunarObserver = {
    moonRadius: 1, umbraRadius: Math.max(0, earthUmbra) / MOON_RADIUS,
    penumbraRadius: Math.max(0, earthPenumbra) / MOON_RADIUS,
    offsetX: -p.z / MOON_RADIUS, offsetY: -p.y / MOON_RADIUS,
    coverage: lunarCoreCover, penumbraCoverage: lunarPenCover, kind: lunarKind,
  };
  let kind = 'none', eventLabel = '目前没有食';
  if (nearNew) {
    const hasSolar = moonShadowDistance > 0 && moonAxisMiss < EARTH_RADIUS + moonPenumbra;
    kind = hasSolar ? 'solar' : 'none';
    const labels = {total: '日全食', annular: '日环食', partial: '日偏食'};
    eventLabel = hasSolar ? solarKind !== 'none' ? `示例观测点 · ${labels[solarKind]}`
      : '地球部分地区有日食 · 此观测点不可见' : '月影越过地球 · 无日食';
  } else if (nearFull) {
    kind = lunarKind === 'none' ? 'none' : 'lunar';
    eventLabel = {total: '月球进入地球本影 · 月全食', partial: '月球掠过本影 · 月偏食',
      penumbral: '月球穿过半影 · 半影月食', none: '月球越过地影'}[lunarKind];
  }
  const phaseIndex = Math.round(progress * 8) % phaseNames.length;
  const illuminatedFraction = T.MathUtils.clamp(.5 * (1 + p.dot(shadowDirection) / distanceKm), 0, 1);
  return {
    progress, hasEclipse: kind !== 'none', kind, eventLabel, inclinationDeg, alignment,
    days: progress * SYNODIC_MONTH, phaseLabel: phaseNames[phaseIndex],
    latitudeDeg: Math.asin(p.y / distanceKm) / DEG,
    illuminatedFraction, axisMissKm, nearNew, nearFull, lunarCoreCover, lunarPenCover, node, nodeDeg,
    distanceKm, solarObserver, lunarObserver, solarKind, lunarKind,
    moonPenumbraKm: moonPenumbra, earthUmbraKm: earthUmbra, earthPenumbraKm: earthPenumbra,
    sourceDistanceKm: sourceDistance,
  };
}

const sunColor = '#ffd18c';
const moonPathColor = '#a8d2fc';
const eclipseColors = {above: '#60d7ee', below: '#a78be0'};
const cameraDirections = {
  oblique: new T.Vector3(-.18, .58, 1.04).normalize(),
  edge: new T.Vector3(0, 0, 1),
  top: new T.Vector3(0, 1, .0003).normalize(),
};

function makeGuidePlane() {
  const mesh = new T.Mesh(new T.PlaneGeometry(14, 12.5), new T.ShaderMaterial({
    uniforms: {planeOpacity: {value: .51}},
    vertexShader: `
      varying vec2 coordinate;
      void main() {
        coordinate = position.xy;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: `
      varying vec2 coordinate;
      uniform float planeOpacity;
      void main() {
        float radius = length(coordinate / vec2(6.9, 6.1));
        float fade = 1.0 - smoothstep(.28, 1.0, radius);
        vec2 period = coordinate / 1.05;
        vec2 ds = abs(fract(period + .5) - .5) / max(fwidth(period), vec2(.001));
        float grid = (1.0 - smoothstep(.0, 1.45, min(ds.x, ds.y))) * .20;
        float disk = 1.0 - smoothstep(.75, .996, radius);
        float ring = 1.0 - smoothstep(.0, .037, abs(radius - .87));
        gl_FragColor = vec4(.20, .55, .85, (grid * fade + .13 * disk + .10 * ring) * planeOpacity);
        #include <colorspace_fragment>
      }
    `,
    transparent: true, side: T.DoubleSide, depthWrite: false,
  }));
  mesh.rotation.x = -Math.PI / 2;
  mesh.renderOrder = -3;
  return mesh;
}

function makePath(color, opacity, dashed = false) {
  const geometry = new T.BufferGeometry().setAttribute('position',
    new T.Float32BufferAttribute(new Float32Array(3 * (ORBIT_SEGMENTS + 1)), 3));
  const material = dashed
    ? new T.LineDashedMaterial({color, transparent: true, opacity, dashSize: .095, gapSize: .085, depthWrite: false})
    : new T.LineBasicMaterial({color, transparent: true, opacity, depthWrite: false});
  const line = new T.Line(geometry, material);
  line.frustumCulled = false;
  return line;
}

function makeOrbit() {
  const track = makePath(moonPathColor, .96);
  track.geometry.setAttribute('color',
    new T.Float32BufferAttribute(new Float32Array(3 * (ORBIT_SEGMENTS + 1)), 3));
  track.material.color.set('#ffffff');
  track.material.vertexColors = true;
  track.renderOrder = 2;
  return track;
}

function setPath(path, point, count = ORBIT_SEGMENTS) {
  const buffer = path.geometry.attributes.position;
  for (let i = 0; i <= count; i++) {
    const p = point(i / count);
    buffer.setXYZ(i, p.x, p.y, p.z);
  }
  buffer.needsUpdate = true;
  path.geometry.setDrawRange(0, count + 1);
  if (path.material.isLineDashedMaterial) path.computeLineDistances();
}

function straight(a, b, color, opacity, dashed = false) {
  const geometry = new T.BufferGeometry().setFromPoints([a, b]);
  const material = dashed
    ? new T.LineDashedMaterial({color, transparent: true, opacity, dashSize: .072, gapSize: .067, depthWrite: false})
    : new T.LineBasicMaterial({color, transparent: true, opacity, depthWrite: false});
  const path = new T.Line(geometry, material);
  path.frustumCulled = false;
  if (dashed) path.computeLineDistances();
  return path;
}

function placeStraight(path, a, b) {
  const positions = path.geometry.attributes.position;
  positions.setXYZ(0, a.x, a.y, a.z);
  positions.setXYZ(1, b.x, b.y, b.z);
  positions.needsUpdate = true;
  if (path.material.isLineDashedMaterial) path.computeLineDistances();
}

function makeDotTexture() {
  const image = document.createElement('canvas');
  image.width = image.height = 96;
  const ctx = image.getContext('2d');
  const glow = ctx.createRadialGradient(48, 48, 0, 48, 48, 47);
  glow.addColorStop(0, 'rgba(255,255,255,0.95)');
  glow.addColorStop(.20, 'rgba(255,255,255,0.92)');
  glow.addColorStop(.27, 'rgba(255,255,255,0.29)');
  glow.addColorStop(.55, 'rgba(255,255,255,0.11)');
  glow.addColorStop(1, 'rgba(255,255,255,0)');
  ctx.fillStyle = glow;
  ctx.fillRect(0, 0, 96, 96);
  const map = new T.CanvasTexture(image);
  map.colorSpace = T.SRGBColorSpace;
  return map;
}

function makeBeams(scene, map) {
  const group = new T.Group();
  const rays = [];
  const traces = [];
  for (let index = 0; index < 9; index++) {
    const z = (index - 4) * .57;
    const len = 10.5 - Math.abs(index - 4) * .43;
    const x = SUN_MARKER_X + .37 + Math.abs(index - 4) * .40;
    const y = index % 2 ? -.045 : .045;
    const line = straight(new T.Vector3(x, y, z), new T.Vector3(x + len, y, z), sunColor, index === 4 ? .48 : .18);
    group.add(line);
    group.add(new T.ArrowHelper(new T.Vector3(1, 0, 0), new T.Vector3(x + .08, y, z), .40, '#cda877', .145, .075));
    for (let j = 0; j < 2; j++) {
      const pulse = new T.Sprite(new T.SpriteMaterial({map, color: sunColor, opacity: .55, depthWrite: false,
        transparent: true, blending: T.AdditiveBlending, toneMapped: false}));
      group.add(pulse);
      rays.push({pulse, x, len, y, z, phase: (index * 17 % 13) / 13 + j * .5});
    }
  }
  for (const x of [-4.65, -3.50, -2.31]) {
    const trace = straight(new T.Vector3(x, -.045, -2.22), new T.Vector3(x, .035, 2.22), '#bf8551', .14);
    group.add(trace);
    traces.push(trace);
  }
  scene.add(group);
  return {
    update(progress) {
      for (const {pulse, x, len, y, z, phase} of rays) {
        const t = (progress * 5 + phase) % 1;
        pulse.position.set(x + t * len, y, z);
        pulse.material.opacity = .68 * Math.sin(Math.PI * t);
        pulse.scale.set(.15, .045, 1);
      }
      traces.forEach((trace, i) => { trace.material.opacity = .12 + .07 * Math.cos(progress * TAU * 5 - i * .8); });
    },
  };
}

function shadowCone(tint) {
  const mesh = new T.Mesh(new T.CylinderGeometry(1, 1, 1, 48, 1, true), new T.ShaderMaterial({
    uniforms: {tint: {value: new T.Color(tint)}, nearRadius: {value: .2}, farRadius: {value: .7},
      reach: {value: 1}, opacity: {value: .20}},
    vertexShader: `
      uniform float nearRadius;
      uniform float farRadius;
      uniform float reach;
      varying float lengthFraction;
      varying vec3 normalView;
      void main() {
        lengthFraction = position.y + .5;
        float radius = mix(nearRadius, farRadius, lengthFraction);
        vec3 shaped = vec3(position.x * radius, position.y * reach, position.z * radius);
        normalView = normalize(normalMatrix * normal);
        gl_Position = projectionMatrix * modelViewMatrix * vec4(shaped, 1.0);
      }
    `,
    fragmentShader: `
      uniform vec3 tint;
      uniform float opacity;
      varying float lengthFraction;
      varying vec3 normalView;
      void main() {
        float rim = pow(1.0 - abs(normalView.z), 2.0);
        float envelope = smoothstep(0.0, .10, lengthFraction) * (1.0 - smoothstep(.83, 1.0, lengthFraction));
        gl_FragColor = vec4(tint, opacity * envelope * (.32 + .68 * rim));
        #include <colorspace_fragment>
      }
    `,
    transparent: true, depthWrite: false, side: T.FrontSide, blending: T.AdditiveBlending,
  }));
  mesh.rotation.z = -Math.PI / 2;
  mesh.frustumCulled = false;
  mesh.renderOrder = 1;
  return mesh;
}

function positionShadow(cone, location, radiusNear, radiusFar, length, opacity) {
  cone.position.copy(location);
  cone.position.x += length / 2;
  const uniforms = cone.material.uniforms;
  uniforms.nearRadius.value = radiusNear;
  uniforms.farRadius.value = radiusFar;
  uniforms.reach.value = length;
  uniforms.opacity.value = opacity;
}

function addLunarShade(material) {
  material.uniforms.umbra = {value: 0};
  material.uniforms.penumbra = {value: 0};
  material.uniforms.shadowSpatial = {value: 0};
  material.uniforms.shadowOffset = {value: new T.Vector2()};
  material.uniforms.umbraRadius = {value: 0};
  material.uniforms.penumbraRadius = {value: 0};
  material.fragmentShader = `uniform float umbra, penumbra, shadowSpatial, umbraRadius, penumbraRadius;
    uniform vec2 shadowOffset;\n` +
    material.fragmentShader.replace('  gl_FragColor = vec4(color, 1.0);', `
      float shadowDistance = length(normalize(radial).xy - shadowOffset);
      float core = mix(umbra, 1.0 - smoothstep(umbraRadius - .09, umbraRadius + .09, shadowDistance), shadowSpatial);
      float outer = mix(penumbra, 1.0 - smoothstep(penumbraRadius - .20, penumbraRadius + .20, shadowDistance), shadowSpatial);
      color *= 1.0 - outer * .30;
      vec3 redMoon = color * vec3(.72, .22, .10) + vec3(.045, .006, .001);
      color = mix(color, redMoon, core * .95);
      gl_FragColor = vec4(color, 1.0);
    `);
}

function addSolarShade(material) {
  material.uniforms.shadowCenter = {value: new T.Vector2()};
  material.uniforms.shadowWidth = {value: .06};
  material.uniforms.shadowActive = {value: 0};
  material.fragmentShader = 'uniform vec2 shadowCenter;\nuniform float shadowWidth;\nuniform float shadowActive;\n' +
    material.fragmentShader.replace('  gl_FragColor = vec4(light, 1.0);', `
      float projection = length(world.yz - shadowCenter) / shadowWidth;
      float shade = (1.0 - smoothstep(.08, 1.0, projection)) * shadowActive * max(-outward.x, 0.0);
      gl_FragColor = vec4(light * (1.0 - shade * .92), 1.0);
    `);
}

function makeMoonInset(renderer, texture) {
  const scene = new T.Scene();
  const camera = new T.OrthographicCamera(-1.5, 1.5, 1.5, -1.5, .01, 20);
  camera.position.set(0, 0, 4);
  const moon = makeMoon(texture, .84, 64);
  moon.rotation.y = -Math.PI / 2;
  moon.position.y = -.17;
  addLunarShade(moon.material);
  scene.add(moon);
  const solarDisk = new T.Mesh(new T.PlaneGeometry(2.4, 2.4), new T.ShaderMaterial({
    uniforms: {moonOffset: {value: new T.Vector2()}, moonRadius: {value: 1}, total: {value: 0}},
    vertexShader: `varying vec2 diskUv; void main() { diskUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`,
    fragmentShader: `
      varying vec2 diskUv;
      uniform vec2 moonOffset;
      uniform float moonRadius, total;
      void main() {
        vec2 point = (diskUv * 2.0 - 1.0) * (1.2 / .84);
        float radius = length(point);
        float sun = 1.0 - smoothstep(.992, 1.008, radius);
        float moon = 1.0 - smoothstep(moonRadius - .008, moonRadius + .008, length(point - moonOffset));
        float angle = atan(point.y, point.x);
        float rays = .68 + .20 * sin(angle * 11.0) + .12 * sin(angle * 23.0);
        float corona = exp(-max(0.0, radius - 1.0) * 9.0) * rays * (.06 + .36 * total) * (1.0 - sun);
        vec3 color = mix(vec3(1.0,.37,.045), vec3(1.0,.84,.37), sqrt(max(0.0,1.0-radius*radius)));
        color = color * sun * (1.0 - moon) + vec3(.52,.69,1.0) * corona * (1.0-moon);
        float alpha = max(max(sun, moon), corona);
        gl_FragColor = vec4(color, alpha);
        #include <colorspace_fragment>
      }`,
    transparent: true, depthWrite: false, toneMapped: false,
  }));
  solarDisk.position.y = -.17;
  scene.add(solarDisk);

  const labelCanvas = document.createElement('canvas');
  labelCanvas.width = 272;
  labelCanvas.height = 40;
  const ctx = labelCanvas.getContext('2d');
  ctx.font = '650 22px system-ui, sans-serif';
  ctx.textBaseline = 'middle';
  ctx.textAlign = 'center';
  ctx.fillStyle = '#c5def2';
  ctx.fillText('从地球看到的月相', 136, 20);
  const labelTexture = new T.CanvasTexture(labelCanvas);
  labelTexture.colorSpace = T.SRGBColorSpace;
  const label = new T.Sprite(new T.SpriteMaterial({
    map: labelTexture, transparent: true, depthTest: false, depthWrite: false, toneMapped: false,
  }));
  label.renderOrder = 5;
  scene.add(label);

  let lastLabel = '';
  const viewport = new T.Vector4(), scissor = new T.Vector4(), clear = new T.Color();
  const direction = new T.Vector3(), observer = new T.Vector3(), right = new T.Vector3(), up = new T.Vector3();
  return {
    render(width, height, metrics) {
      const mobile = width < 690;
      const compact = mobile && height < 620;
      const medium = !mobile && width < 1100;
      const insetWidth = compact ? Math.min(111, Math.floor(width * .32))
        : mobile ? Math.min(142, Math.floor(width * .36)) : medium ? 148 : 178;
      const insetHeight = compact ? 81 : mobile ? 103 : medium ? 110 : 144;
      const left = width - insetWidth - (mobile ? 11 : 21);
      const toolbar = renderer.domElement.parentElement.querySelector(':scope > #global-toolbar');
      const topClearance = toolbar ? toolbar.offsetTop + toolbar.offsetHeight + 12 : mobile ? 64 : 69;
      const bottom = height - insetHeight - topClearance;
      if (insetWidth < 90 || bottom < 82) return;
      const halfY = 1.38;
      const halfX = halfY * (insetWidth - 2) / (insetHeight - 2);
      camera.top = halfY;
      camera.bottom = -halfY;
      camera.left = -halfX;
      camera.right = halfX;
      camera.updateProjectionMatrix();

      const showSun = metrics.nearNew;
      solarDisk.visible = showSun;
      moon.visible = !showSun;
      const labelText = showSun ? '地面正午 · 太阳视圆面' : metrics.kind === 'lunar' ? '从地球看 · 月食推进' : '从地球看到的月相';
      if (labelText !== lastLabel) {
        ctx.clearRect(0, 0, labelCanvas.width, labelCanvas.height);
        ctx.fillText(labelText, 136, 20);
        labelTexture.needsUpdate = true;
        lastLabel = labelText;
      }
      solarDisk.material.uniforms.moonOffset.value.set(metrics.solarObserver.offsetX, metrics.solarObserver.offsetY);
      solarDisk.material.uniforms.moonRadius.value = metrics.solarObserver.moonRadius;
      solarDisk.material.uniforms.total.value = metrics.solarKind === 'total' ? 1 : 0;
      moon.material.uniforms.shadowSpatial.value = metrics.nearFull ? 1 : 0;
      moon.material.uniforms.shadowOffset.value.set(metrics.lunarObserver.offsetX, metrics.lunarObserver.offsetY);
      moon.material.uniforms.umbraRadius.value = metrics.lunarObserver.umbraRadius;
      moon.material.uniforms.penumbraRadius.value = metrics.lunarObserver.penumbraRadius;
      direction.copy(moonPosition(metrics.progress, metrics.inclinationDeg * DEG, metrics.node, 1));
      observer.copy(direction).negate();
      right.crossVectors(direction, Y_AXIS).normalize();
      up.crossVectors(right, direction).normalize();
      moon.material.uniforms.lightDir.value.set(right.dot(TO_SUN), up.dot(TO_SUN), observer.dot(TO_SUN)).normalize();
      moon.material.uniforms.umbra.value = metrics.lunarCoreCover;
      moon.material.uniforms.penumbra.value = metrics.lunarPenCover;
      const perPixel = 2 * halfY / (insetHeight - 2);
      label.position.set(0, halfY - 15 * perPixel, .1);
      label.scale.set((compact ? 93 : mobile || medium ? 119 : 151) * perPixel, (compact ? 14 : mobile || medium ? 17 : 21) * perPixel, 1);

      renderer.getViewport(viewport);
      renderer.getScissor(scissor);
      renderer.getClearColor(clear);
      const alpha = renderer.getClearAlpha();
      const scissorTest = renderer.getScissorTest();
      renderer.setScissorTest(true);
      renderer.setScissor(left, bottom, insetWidth, insetHeight);
      renderer.setClearColor('#425c77', 1);
      renderer.clear(true, false, false);
      renderer.setViewport(left + 1, bottom + 1, insetWidth - 2, insetHeight - 2);
      renderer.setScissor(left + 1, bottom + 1, insetWidth - 2, insetHeight - 2);
      renderer.setClearColor('#0c1725', 1);
      renderer.render(scene, camera);
      renderer.setViewport(viewport);
      renderer.setScissor(scissor);
      renderer.setScissorTest(scissorTest);
      renderer.setClearColor(clear, alpha);
      return {left, top:topClearance, right:left + insetWidth, bottom:topClearance + insetHeight};
    },
  };
}

function niceScale(perPixel, width) {
  const ideal = perPixel / KM_TO_WORLD * Math.min(120, width * .19);
  const order = 10 ** Math.floor(Math.log10(ideal));
  const distance = order * (ideal / order >= 5 ? 5 : ideal / order >= 2 ? 2 : 1);
  return {width: distance * KM_TO_WORLD / perPixel, label: distance.toLocaleString('zh-CN') + ' km'};
}

export function createEclipseLab(renderer, canvas, maps) {
  const scene = new T.Scene();
  const camera = new T.OrthographicCamera(-1, 1, 1, -1, .03, 110);
  const controls = new OrbitControls(camera, canvas);
  controls.enabled = false;
  controls.enableDamping = true;
  controls.dampingFactor = .12;
  controls.minZoom = .75;
  controls.maxZoom = 13;
  controls.enablePan = true;
  const dot = makeDotTexture();

  const earth = makeEarth(maps, 1, 92);
  const atmosphereMesh = atmosphere(1);
  addSolarShade(earth.surface.material);
  earth.surface.material.uniforms.lightDir.value.copy(TO_SUN);
  earth.surface.material.uniforms.clouds.value = .76;
  atmosphereMesh.material.uniforms.lightDir.value.copy(TO_SUN);
  earth.group.add(atmosphereMesh);
  const moon = makeMoon(maps[3], 1, 68);
  addLunarShade(moon.material);
  moon.material.uniforms.lightDir.value.copy(TO_SUN);
  const sun = makeSun(.45);
  sun.group.position.set(SUN_MARKER_X, 0, 0);
  scene.add(earth.group, moon, sun.group);

  const grid = makeGuidePlane();
  const eclipticTrace = makePath('#5784ae', .78, true);
  setPath(eclipticTrace, p => moonPosition(p, 0, 0, ORBIT_RADIUS));
  const orbit = makeOrbit();
  const orbitTail = makePath('#e8efff', .66);
  orbitTail.renderOrder = 3;
  const lineOfNodes = straight(new T.Vector3(), new T.Vector3(), '#e9c980', .73, true);
  const aboveBelow = straight(new T.Vector3(), new T.Vector3(), '#cfbaf8', .90, true);
  const earthAxis = straight(new T.Vector3(SUN_MARKER_X + .42, 0, 0), new T.Vector3(6.08, 0, 0), '#f0c68f', .82, true);
  const earthShadow = shadowCone('#547ca8');
  const moonShadow = shadowCone('#b694e4');
  const earthUmbraCone = shadowCone('#33568e');
  const moonUmbraCone = shadowCone('#707cba');
  const moonAntumbraCone = shadowCone('#e7b97f');
  scene.add(grid, eclipticTrace, orbit, orbitTail, lineOfNodes, aboveBelow, earthAxis,
    earthShadow, moonShadow, earthUmbraCone, moonUmbraCone, moonAntumbraCone);
  const beams = makeBeams(scene, dot);
  const inset = makeMoonInset(renderer, maps[3]);

  const marks = new Map(ECLIPSE_MARKERS.map(marker => {
    const sprite = new T.Sprite(new T.SpriteMaterial({
      map: dot, color: marker.color, transparent: true, toneMapped: false, depthWrite: false,
      opacity: .85, blending: T.AdditiveBlending,
    }));
    const item = {...marker, sprite, offset: marker.offset};
    scene.add(sprite);
    return [marker.id, item];
  }));
  const mark = id => marks.get('eclipse-' + id).sprite;
  mark('sun').position.copy(sun.group.position);
  mark('plane').position.set(0, 0, -4.22);

  const projected = new T.Vector3(), planarMoon = new T.Vector3(), origin = new T.Vector3();
  const nodeLocation = new T.Vector3(), antiNodeLocation = new T.Vector3();
  const above = new T.Color(eclipseColors.above);
  const below = new T.Color(eclipseColors.below);
  const nodeColor = new T.Color('#c7daee');
  const blended = new T.Color();
  let cachedGeometry = '', cachedCamera = '', previousWidth = 0, previousHeight = 0;
  let previousProgress = NaN;

  function updatePath(metrics, real) {
    const displayedTilt = metrics.inclinationDeg * (real ? 1 : 2.65) * DEG;
    const orbitRadius = metrics.distanceKm * KM_TO_WORLD;
    const geometryKey = [displayedTilt, metrics.node, orbitRadius].join('/');
    if (geometryKey !== cachedGeometry) {
      const colors = orbit.geometry.attributes.color;
      setPath(eclipticTrace, p => moonPosition(p, 0, 0, orbitRadius));
      setPath(orbit, p => {
        const point = moonPosition(p, displayedTilt, metrics.node, orbitRadius);
        const strength = T.MathUtils.smoothstep(Math.abs(point.y), .04, .34);
        blended.copy(nodeColor).lerp(point.y > 0 ? above : below, strength);
        colors.setXYZ(Math.round(p * ORBIT_SEGMENTS), blended.r, blended.g, blended.b);
        return point;
      });
      colors.needsUpdate = true;
      // For the motion direction used here, +node is where the Moon ascends.
      nodeLocation.set(Math.cos(metrics.node), 0, Math.sin(metrics.node)).multiplyScalar(orbitRadius);
      antiNodeLocation.copy(nodeLocation).negate();
      mark('node').position.copy(nodeLocation);
      mark('antinode').position.copy(antiNodeLocation);
      const hasNodes = displayedTilt > 0;
      mark('node').visible = mark('antinode').visible = lineOfNodes.visible = hasNodes;
      placeStraight(lineOfNodes, nodeLocation, antiNodeLocation);
      cachedGeometry = geometryKey;
      previousProgress = NaN;
    }
    if (previousProgress !== metrics.progress) {
      setPath(orbitTail, p => moonPosition(metrics.progress - .086 * (1 - p), displayedTilt, metrics.node, orbitRadius), 47);
      previousProgress = metrics.progress;
    }
    moon.position.copy(moonPosition(metrics.progress, displayedTilt, metrics.node, orbitRadius));
    const bearing = Math.atan2(moon.position.z, -moon.position.x);
    moon.rotation.y = bearing + Math.PI;
    mark('moon').position.copy(moon.position);
    planarMoon.set(moon.position.x, 0, moon.position.z);
    aboveBelow.visible = Math.abs(moon.position.y) >= .045;
    placeStraight(aboveBelow, planarMoon, moon.position);
  }

  function updateObjects(metrics, real, width, view) {
    const earthRadius = real ? EARTH_RADIUS * KM_TO_WORLD : .71;
    const moonRadius = real ? MOON_RADIUS * KM_TO_WORLD : .226;
    earth.group.scale.setScalar(earthRadius);
    moon.scale.setScalar(moonRadius);
    earth.group.rotation.y = .91 + metrics.days * TAU;
    sun.update(metrics.days);
    const earthShadowWidth = earthRadius;
    const moonShadowWidth = moonRadius;
    const earthVisualScale = earthRadius / EARTH_RADIUS;
    const moonVisualScale = moonRadius / MOON_RADIUS;
    const earthReach = 6.11;
    const moonReach = 5.94;
    const lunarShadowEnd = coneRadius(SUN_RADIUS, EARTH_RADIUS, SUN_DISTANCE, earthReach / KM_TO_WORLD, false) * earthVisualScale;
    const solarShadowEnd = coneRadius(SUN_RADIUS, MOON_RADIUS, metrics.sourceDistanceKm, moonReach / KM_TO_WORLD, false) * moonVisualScale;
    positionShadow(earthShadow, origin, earthShadowWidth, lunarShadowEnd, earthReach, metrics.nearFull ? .35 : .18);
    positionShadow(earthUmbraCone, origin, earthShadowWidth,
      Math.max(0, coneRadius(SUN_RADIUS, EARTH_RADIUS, SUN_DISTANCE, earthReach / KM_TO_WORLD, true)) * earthVisualScale,
      earthReach, metrics.nearFull ? .56 : .22);
    positionShadow(moonShadow, moon.position, moonShadowWidth, solarShadowEnd, moonReach, metrics.nearNew ? .39 : .18);
    const umbraSlope = Math.tan(Math.asin((SUN_RADIUS - MOON_RADIUS) / metrics.sourceDistanceKm));
    const tipDistance = MOON_RADIUS / umbraSlope * KM_TO_WORLD;
    const coreReach = Math.min(tipDistance, moonReach);
    positionShadow(moonUmbraCone, moon.position, moonShadowWidth,
      Math.max(0, MOON_RADIUS - coreReach / KM_TO_WORLD * umbraSlope) * moonVisualScale,
      coreReach, metrics.nearNew ? .65 : .25);
    const antumbraStart = moon.position.clone().add(new T.Vector3(tipDistance, 0, 0));
    const antumbraReach = Math.max(.001, moonReach - tipDistance);
    positionShadow(moonAntumbraCone, antumbraStart, 0,
      antumbraReach / KM_TO_WORLD * umbraSlope * moonVisualScale, antumbraReach, metrics.nearNew ? .59 : .2);
    moonShadow.visible = moonUmbraCone.visible = moonAntumbraCone.visible = moon.position.x < -2.65;
    moonAntumbraCone.visible &&= tipDistance < moonReach;
    moon.material.uniforms.umbra.value = metrics.lunarCoreCover;
    moon.material.uniforms.penumbra.value = metrics.lunarPenCover;
    earth.surface.material.uniforms.shadowActive.value = metrics.kind === 'solar' ? 1 : 0;
    earth.surface.material.uniforms.shadowCenter.value.set(moon.position.y, moon.position.z);
    earth.surface.material.uniforms.shadowWidth.value = Math.max(earthRadius * .26, moonShadowWidth);
    beams.update(metrics.progress);

    const perPixel = (camera.right - camera.left) / (Math.max(1, width) * camera.zoom);
    for (const {sprite, size} of marks.values()) sprite.scale.setScalar(size * perPixel);
    const thinEdge = view === 'edge';
    mark('plane').position.set(thinEdge ? 2.24 : .81, 0, thinEdge ? -2.6 : -4.25);
    mark('plane').visible = true;
    // Offset the object label above the guide when the Moon crosses an orbital node.
    const moonMark = marks.get('eclipse-moon');
    moonMark.offset = moon.position.x < -2.1 ? [-29, -34] : [11, -33];
    mark('moon').material.color.set(metrics.kind === 'lunar' ? '#ffc492' : '#f2eafa');
    nodesForView(thinEdge, metrics);
  }

  function nodesForView(edge, metrics) {
    const ascending = marks.get('eclipse-node');
    const descending = marks.get('eclipse-antinode');
    ascending.offset = edge ? [-36, -29] : ECLIPSE_MARKERS[3].offset;
    // Keep the Sun and node labels clear when the new Moon crosses a node.
    descending.offset = edge || metrics.alignment === 'aligned' ? [10, 8] : ECLIPSE_MARKERS[4].offset;
  }

  function frame(state, width, height, reset) {
    const view = Object.hasOwn(cameraDirections, state.eclipseCamera) ? state.eclipseCamera : 'oblique';
    const changed = view !== cachedCamera;
    if (!reset && !changed && width === previousWidth && height === previousHeight) return view;
    const aspect = Math.max(.1, width / Math.max(height, 1));
    const minimumHeight = view === 'edge' ? 4.6 : view === 'top' ? 12.8 : 10.7;
    const fittedWidth = Math.max(16.5, minimumHeight * aspect);
    const fittedHeight = fittedWidth / aspect;
    camera.left = -fittedWidth / 2;
    camera.right = fittedWidth / 2;
    camera.top = fittedHeight / 2;
    camera.bottom = -fittedHeight / 2;
    if (reset || changed) {
      controls.enableDamping = false;
      controls.update();
      controls.target.set(-.69, -.32, 0);
      camera.position.copy(controls.target).addScaledVector(cameraDirections[view], 26);
      camera.zoom = 1;
      controls.enableDamping = true;
    }
    previousWidth = width;
    previousHeight = height;
    cachedCamera = view;
    camera.updateProjectionMatrix();
    controls.update();
    return view;
  }

  return {
    setEnabled(enabled) {
      controls.enabled = enabled;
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
    reset(state, width, height) {
      frame(state, width, height, true);
    },
    render(state, width, height) {
      const metrics = eclipseMetrics(state);
      const real = state.scaleMode === 'real';
      const view = frame(state, width, height, false);
      updatePath(metrics, real);
      updateObjects(metrics, real, width, view);
      updateOrbit(controls, state);
      renderer.render(scene, camera);
      const insetBounds = state.immersive ? undefined : inset.render(width, height, metrics);
      const perPixel = (camera.right - camera.left) / (Math.max(1, width) * camera.zoom);
      const markers = Array.from(marks.values()).map(({sprite, ...item}) => {
        projected.copy(sprite.position).project(camera);
        return {...item, x: (projected.x + 1) * width / 2, y: (1 - projected.y) * height / 2,
          visible: sprite.visible && Math.abs(projected.x) < .98 && Math.abs(projected.y) < .94 && Math.abs(projected.z) <= 1,
        };
      });
      return {markers, insetBounds, metrics: {...metrics, camera: view}, scale: real ? niceScale(perPixel, width) : null};
    },
  };
}
