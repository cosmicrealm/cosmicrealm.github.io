import * as T from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
import {rng} from '../vendor/teardown/util.js';
import {EARTH_RADIUS, SUN_DISTANCE, TAU} from './dynamics.js';
import {ALPHA_ORBITS, alphaCentauriAt} from './alpha-orbits.js';

export {ALPHA_ORBIT_WINDOWS, alphaCentauriAt} from './alpha-orbits.js';

export const PROXIMA_PLANET = {
  periodDays: 11.2,
  orbitAu: .0485,
  radiusKm: 1.02 * EARTH_RADIUS,
  color: '#97d9e8',
};

export const NEIGHBORHOOD_TARGETS = [
  {id: 'all', name: '太阳系与恒星近邻', description: '比邻星距离太阳约 4.24 光年。与它同属一个三星系统的南门二 A、B 距太阳约 4.37 光年。演示比例放大 A、B 的间距，方便分辨。'},
  {id: 'oort', name: '奥尔特云', description: '奥尔特云是围绕太阳系的假说冰质天体群。内缘估计在 2,000–5,000 AU，外缘估计在 10,000–100,000 AU。淡色粒子示意可能的空间分布。'},
  {id: 'alpha', name: '半人马座 α 三星', description: '南门二 A、B 约 80 年绕共同质心一圈。A、B 的共同质心和比邻星 C 又绕三星质心运动，外轨周期估计约 55 万年。轨道朝向和起始相位用于教学演示。'},
  {id: 'binary', name: '南门二 A、B 双星', description: 'A、B 约 80 年绕共同质心一周。两星间距随轨道变化，相对轨道长半轴约 23 AU。较轻的 B 绕出的轨道稍大。'},
  {id: 'proxima-b', name: '比邻星 b · 行星轨道', description: `比邻星 b 是已确认的系外行星，每 ${PROXIMA_PLANET.periodDays} 天绕红矮星比邻星 C 一圈，轨道半径约 ${PROXIMA_PLANET.orbitAu} AU（725 万公里）。轨道方位、起始位置和行星地表均为示意，真实比例采用估算半径。`},
];

export const NEIGHBORHOOD_MARKERS = [
  {id: 'neighbor-sun', name: '太阳', color: '#ffd385', offset: [9, 10]},
  {id: 'neighbor-oort', name: '奥尔特云估计范围', color: '#aad8ff', offset: [8, -27]},
  {id: 'neighbor-proxima', name: '比邻星 C', color: '#ff9b7e', offset: [8, -28]},
  {id: 'neighbor-a', name: '南门二 A', color: '#ffedbb', offset: [8, -27]},
  {id: 'neighbor-b', name: '南门二 B', color: '#fac28e', offset: [8, 11]},
  {id: 'neighbor-planet-b', name: '比邻星 b · 行星', color: PROXIMA_PLANET.color, offset: [9, -23]},
  {id: 'neighbor-ab-barycenter', name: 'A、B 质心', color: '#96e4ff', offset: [8, 12]},
  {id: 'neighbor-system-barycenter', name: '三星质心', color: '#bdb5fa', offset: [10, -32], interactive: false},
];

export const NEIGHBORHOOD_SOURCES = [
  {title: '奥尔特云 · NASA', href: 'https://science.nasa.gov/solar-system/oort-cloud/facts/'},
  {title: '半人马座 α 三星 · NASA', href: 'https://science.nasa.gov/exoplanets/other-stars-other-worlds/our-nearest-celestial-neighbor-an-exotic-3-star-system/'},
  {title: '南门二双星轨道 · Akeson 等', href: 'https://doi.org/10.3847/1538-3881/abfaff'},
  {title: '比邻星轨道 · Kervella 等', href: 'https://doi.org/10.1051/0004-6361/201629930'},
  {title: '南门二 A、B 半径 · Kervella 等', href: 'https://doi.org/10.1051/0004-6361/201629505'},
  {title: '比邻星 b · NASA', href: 'https://science.nasa.gov/exoplanet-catalog/proxima-centauri-b/'},
  {title: '比邻星 b 发现 · ESO', href: 'https://www.eso.org/public/news/eso1629/'},
];

const auPerLightYear = 63_241.077;
const planetAxis = PROXIMA_PLANET.orbitAu / auPerLightYear;
const planetRadius = PROXIMA_PLANET.radiusKm / SUN_DISTANCE / auPerLightYear;
const stellarRadius = .004650467 / auPerLightYear;
const yearsPerDay = 1 / 365.25;
const oortOuter = 100_000 / auPerLightYear;
const alphaDistance = 4.37;
const proximaDistance = 4.24;
const proximaSeparation = 12_950 / auPerLightYear;
const origin = new T.Vector3();
const alphaReal = new T.Vector3(alphaDistance, 0, 0);
const alphaIllustrated = new T.Vector3(3.05, .18, .02);
const proximaEast = (proximaDistance ** 2 + alphaDistance ** 2 - proximaSeparation ** 2) / (2 * alphaDistance);
const proximaNorth = Math.sqrt(proximaDistance ** 2 - proximaEast ** 2);
const widePeri = new T.Vector3(alphaDistance - proximaEast, -proximaNorth * .95, proximaNorth * .31225).normalize();
const wideTangent = new T.Vector3().crossVectors(widePeri, new T.Vector3(.24, .49, .84)).normalize();
const binaryPeri = new T.Vector3(1, -.21, .12).normalize();
const binaryTangent = new T.Vector3().crossVectors(binaryPeri, new T.Vector3(.20, .87, -.30)).normalize();
const neighborhoodCamera = new T.Vector3(.10, .39, 1).normalize();
const binaryCamera = new T.Vector3(.12, -.35, 1).normalize();
const planetPeri = new T.Vector3(1, 0, 0);
const planetTangent = new T.Vector3(0, .75, -.66).normalize();
const planetCamera = new T.Vector3(.04, .14, 1).normalize();
const {binary, outer, aShare, bShare, abShare, proximaShare} = ALPHA_ORBITS;
const binaryAxis = binary.semiMajorAu / auPerLightYear;
const wideAxis = outer.semiMajorAu / auPerLightYear;
const outerCamera = new T.Vector3().crossVectors(widePeri, wideTangent).normalize();
if (outerCamera.dot(neighborhoodCamera) < 0) outerCamera.negate();
outerCamera.addScaledVector(wideTangent, .29).addScaledVector(widePeri, .15).normalize();
const outerReference = new T.Vector3();

function setOrbitPoint(out, anomaly, size, e, axis, tangent) {
  return out.copy(axis).multiplyScalar(size * (Math.cos(anomaly) - e))
    .addScaledVector(tangent, size * Math.sqrt(1 - e * e) * Math.sin(anomaly));
}

function orbitalTrace(size, e, axis, tangent, color, opacity, count = 180) {
  const points = Array.from({length: count}, (_, i) =>
    setOrbitPoint(new T.Vector3(), i / count * TAU, size, e, axis, tangent));
  return new T.LineLoop(new T.BufferGeometry().setFromPoints(points),
    new T.LineBasicMaterial({color, opacity, transparent: true, depthWrite: false}));
}

setOrbitPoint(outerReference, outer.start, wideAxis, outer.eccentricity, widePeri, wideTangent);

function createMovingOrbit(size, e, axis, tangent, color, opacity) {
  const group = new T.Group();
  const path = orbitalTrace(size, e, axis, tangent, color, opacity);
  group.add(path);

  const points = [];
  const ages = [];
  for (let i = 0; i <= 240; i++) {
    const anomaly = i / 240 * TAU;
    points.push(setOrbitPoint(new T.Vector3(), anomaly, size, e, axis, tangent));
    ages.push(anomaly - e * Math.sin(anomaly));
  }
  const geometry = new T.BufferGeometry().setFromPoints(points);
  geometry.setAttribute('orbitAge', new T.Float32BufferAttribute(ages, 1));
  const uniforms = {tint: {value: new T.Color(color)}, time: {value: 0}};
  const trail = new T.Line(geometry, new T.ShaderMaterial({
    uniforms,
    vertexShader: `
      attribute float orbitAge;
      varying float phase;
      void main() {
        phase = orbitAge;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.);
      }`,
    fragmentShader: `
      uniform vec3 tint;
      uniform float time;
      varying float phase;
      void main() {
        float behind = mod(time - phase + 6.2831853, 6.2831853);
        float opacity = .87 * (1. - smoothstep(.015, .95, behind));
        gl_FragColor = vec4(tint, opacity);
        #include <colorspace_fragment>
      }`,
    transparent: true, depthWrite: false, blending: T.AdditiveBlending,
  }));
  const glow = new T.Points(geometry, new T.ShaderMaterial({
    uniforms,
    vertexShader: `
      attribute float orbitAge;
      uniform float time;
      varying float gain;
      void main() {
        float behind = mod(time - orbitAge + 6.2831853, 6.2831853);
        gain = 1. - smoothstep(.04, .62, behind);
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.);
        gl_PointSize = 1. + 9. * gain;
      }`,
    fragmentShader: `
      uniform vec3 tint;
      varying float gain;
      void main() {
        float r = length(gl_PointCoord - .5);
        float halo = exp(-5.5 * r) * (1. - smoothstep(.32, .50, r));
        gl_FragColor = vec4(tint, .28 * gain * halo);
        #include <colorspace_fragment>
      }`,
    transparent: true, depthWrite: false, blending: T.AdditiveBlending,
  }));
  group.add(trail, glow);
  return {group, move(mean) { uniforms.time.value = mean; }};
}

function makeBarycenter(tint) {
  return new T.Points(new T.BufferGeometry().setFromPoints([origin]), new T.ShaderMaterial({
    uniforms: {tint: {value: new T.Color(tint)}, sizePx: {value: 14}},
    vertexShader: `
      uniform float sizePx;
      void main() {
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.);
        gl_PointSize = sizePx;
      }`,
    fragmentShader: `
      uniform vec3 tint;
      void main() {
        vec2 p = abs(gl_PointCoord - .5);
        float r = length(p);
        float ring = 1. - smoothstep(.023, .075, abs(r - .315));
        float crosshair = (1. - smoothstep(.025, .069, min(p.x, p.y))) * (1. - smoothstep(.38, .48, max(p.x, p.y)));
        gl_FragColor = vec4(tint, max(crosshair * .94, ring * .57));
        #include <colorspace_fragment>
      }`,
    transparent: true, depthWrite: false, depthTest: false,
  }));
}

function createCloudParticles() {
  const random = rng(16196);
  const vertices = [];
  const colors = [];
  const shades = [];
  const colorInner = new T.Color('#70c9f2');
  const colorOuter = new T.Color('#b8b8f1');
  const tint = new T.Color();
  const count = 5600;
  for (let i = 0; i < count; i++) {
    const latitude = 2 * random() - 1;
    const longitude = random() * TAU;
    const radial = Math.sqrt(1 - latitude * latitude);
    // Samples illustrate a diffuse shell. They are not an estimate of number density.
    const r = .020 + .98 * random() ** .41;
    vertices.push(r * radial * Math.cos(longitude), r * latitude, r * radial * Math.sin(longitude));
    tint.copy(colorInner).lerp(colorOuter, r ** 2).multiplyScalar(.56 + random() * .44);
    colors.push(tint.r, tint.g, tint.b);
    shades.push((.70 + random() ** 4 * 1.20) * (.60 + r * .25));
  }
  const geometry = new T.BufferGeometry();
  geometry.setAttribute('position', new T.Float32BufferAttribute(vertices, 3));
  geometry.setAttribute('tint', new T.Float32BufferAttribute(colors, 3));
  geometry.setAttribute('sizePx', new T.Float32BufferAttribute(shades, 1));
  return new T.Points(geometry, new T.ShaderMaterial({
    uniforms: {gain: {value: 1}},
    vertexShader: `
      attribute vec3 tint;
      attribute float sizePx;
      varying vec3 shade;
      uniform float gain;
      void main() {
        shade = tint;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.);
        gl_PointSize = sizePx * gain;
      }`,
    fragmentShader: `
      varying vec3 shade;
      void main() {
        float r = length(gl_PointCoord - .5);
        float opacity = (1. - smoothstep(.08, .50, r)) * .57;
        gl_FragColor = vec4(shade, opacity);
        #include <colorspace_fragment>
      }`,
    transparent: true, depthWrite: false, blending: T.AdditiveBlending,
  }));
}

function createOortCloud() {
  const group = new T.Group();
  const particles = createCloudParticles();
  group.add(particles);
  const estimates = new T.Group();
  // Dashed circles only mark the endpoints of the published edge estimates.
  for (const [size, opacity] of [[.02, .35], [.05, .36], [.10, .23], [1, .37]]) {
    const points = Array.from({length: 241}, (_, i) => {
      const angle = i * TAU / 240;
      return new T.Vector3(size * Math.cos(angle), size * Math.sin(angle), 0);
    });
    const line = new T.Line(new T.BufferGeometry().setFromPoints(points), new T.LineDashedMaterial({
      color: '#8fc4e7', transparent: true, opacity, dashSize: .010, gapSize: .020, depthWrite: false,
    }));
    line.computeLineDistances();
    estimates.add(line);
  }
  group.add(estimates);
  return {group, estimates, particles};
}

function createStar(tint, guideSize = 10) {
  const star = new T.Mesh(new T.SphereGeometry(1, 24, 16), new T.ShaderMaterial({
    uniforms: {tint: {value: new T.Color(tint)}},
    vertexShader: `
      varying vec3 n;
      void main() {
        n = normalize(normalMatrix * normal);
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.);
      }`,
    fragmentShader: `
      uniform vec3 tint;
      varying vec3 n;
      void main() {
        float mu = max(0., normalize(n).z);
        vec3 color = mix(tint, vec3(1., .96, .88), .32 * mu) * (.63 + .47 * mu);
        gl_FragColor = vec4(color, 1.);
        #include <colorspace_fragment>
      }`,
  }));
  const guide = new T.Points(
    new T.BufferGeometry().setFromPoints([origin]),
    new T.ShaderMaterial({
      uniforms: {tint: {value: new T.Color(tint)}, sizePx: {value: guideSize}},
      vertexShader: `
        uniform float sizePx;
        void main() {
          gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.);
          gl_PointSize = sizePx;
        }`,
      fragmentShader: `
        uniform vec3 tint;
        void main() {
          vec2 p = abs(gl_PointCoord - .5);
          float r = length(p);
          float core = exp(-22. * r);
          float glow = exp(-6.4 * r) * .54;
          float ray = exp(-26. * min(p.x, p.y)) * exp(-8.2 * r) * .48;
          float alpha = (core + glow + ray) * (1. - smoothstep(.30, .5, r));
          gl_FragColor = vec4(mix(tint, vec3(1., .98, .92), core * .72), alpha);
          #include <colorspace_fragment>
        }`,
      transparent: true, depthWrite: false, blending: T.AdditiveBlending,
    }),
  );
  const group = new T.Group();
  group.add(star, guide);
  return {group, star, guide};
}

function createPlanet() {
  return new T.Mesh(new T.SphereGeometry(1, 40, 28), new T.ShaderMaterial({
    uniforms: {towardStar: {value: new T.Vector3()}},
    vertexShader: `
      varying vec3 local;
      varying vec3 normalWorld;
      void main() {
        local = position;
        normalWorld = normalize(mat3(modelMatrix) * normal);
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.);
      }`,
    fragmentShader: `
      uniform vec3 towardStar;
      varying vec3 local;
      varying vec3 normalWorld;
      float hash(vec3 p) {
        return fract(sin(dot(p, vec3(91.7, 137.3, 27.1))) * 43058.545);
      }
      float noise(vec3 p) {
        vec3 i = floor(p), f = fract(p);
        f = f * f * (3. - 2. * f);
        return mix(
          mix(mix(hash(i), hash(i+vec3(1,0,0)), f.x), mix(hash(i+vec3(0,1,0)), hash(i+vec3(1,1,0)), f.x), f.y),
          mix(mix(hash(i+vec3(0,0,1)), hash(i+vec3(1,0,1)), f.x), mix(hash(i+vec3(0,1,1)), hash(i+vec3(1,1,1)), f.x), f.y),
          f.z);
      }
      void main() {
        vec3 p = normalize(local);
        float terrain = .64 * noise(p * 5.) + .25 * noise(p * 16.) + .11 * noise(p * 48.);
        vec3 ground = mix(vec3(.105, .099, .108), vec3(.48, .36, .28), smoothstep(.24, .72, terrain));
        float day = max(0., dot(normalize(normalWorld), towardStar));
        vec3 color = ground * (vec3(.15, .17, .23) + (day * .87) * vec3(1.20, .84, .68));
        gl_FragColor = vec4(color, 1.);
        #include <colorspace_fragment>
      }`,
  }));
}

function createScreenStars() {
  const random = rng(20913);
  const positions = [];
  const sizes = [];
  for (let i = 0; i < 520; i++) {
    positions.push(random() * 2 - 1, random() * 2 - 1, .99999);
    sizes.push(.62 + random() ** 5 * 1.36);
  }
  const geometry = new T.BufferGeometry();
  geometry.setAttribute('position', new T.Float32BufferAttribute(positions, 3));
  geometry.setAttribute('sizePx', new T.Float32BufferAttribute(sizes, 1));
  const points = new T.Points(geometry, new T.ShaderMaterial({
    vertexShader: `
      attribute float sizePx;
      varying float opacity;
      void main() {
        gl_Position = vec4(position, 1.);
        gl_PointSize = sizePx;
        opacity = .16 + sizePx * .12;
      }`,
    fragmentShader: `
      varying float opacity;
      void main() {
        float r = length(gl_PointCoord - .5);
        gl_FragColor = vec4(.76,.87,1.,opacity*(1.-smoothstep(.05,.5,r)));
      }`,
    transparent: true, depthWrite: false, depthTest: false, blending: T.AdditiveBlending,
  }));
  points.frustumCulled = false;
  points.renderOrder = -2;
  return points;
}

function makeDistanceAxis() {
  const line = new T.Line(
    new T.BufferGeometry().setFromPoints([origin, alphaReal]),
    new T.LineDashedMaterial({color: '#a4b9db', transparent: true, opacity: .31, dashSize: .032, gapSize: .034, depthWrite: false}),
  );
  line.computeLineDistances();
  return line;
}

function zoomSpan(target, illustrated, alphaWindow) {
  if (target === 'oort') return illustrated ? 3.3 : 3.42;
  if (target === 'alpha' && alphaWindow === 'outer') return illustrated ? .83 : .46;
  if (target === 'binary' || target === 'alpha') return 74 / auPerLightYear;
  if (target === 'proxima-b') return .163 / auPerLightYear;
  return illustrated ? 5.26 : 6.97;
}

function formatScale(units) {
  if (units >= .4) return units.toLocaleString('zh-CN', {maximumFractionDigits: 2}) + ' 光年';
  const au = units * auPerLightYear;
  return au.toLocaleString('zh-CN', {maximumFractionDigits: au < .03 ? 4 : au < 1 ? 2 : 0}) + ' AU';
}

export function createNeighborhood(renderer, canvas, onTarget) {
  const scene = new T.Scene();
  const camera = new T.OrthographicCamera(-1, 1, 1, -1, .00001, 35);
  const controls = new OrbitControls(camera, canvas);
  controls.enablePan = true;
  controls.enableDamping = true;
  controls.dampingFactor = .13;
  controls.minZoom = .38;
  controls.maxZoom = 36;
  controls.enabled = false;

  const cloud = createOortCloud();
  const sun = createStar('#ffc473', 18);
  const a = createStar('#fff1c0', 18);
  const b = createStar('#ffbe7a', 15);
  const proxima = createStar('#f37654', 17);
  const planet = createPlanet();
  const tracePlanet = orbitalTrace(planetAxis, 0, planetPeri, planetTangent, '#81bacf', .76);
  const axis = makeDistanceAxis();
  const traceProxima = createMovingOrbit(wideAxis * proximaShare, outer.eccentricity, widePeri, wideTangent, '#ff9b7e', .49);
  const traceAB = createMovingOrbit(wideAxis * abShare, outer.eccentricity, widePeri, wideTangent, '#96e4ff', .71);
  const traceA = createMovingOrbit(binaryAxis * aShare, binary.eccentricity, binaryPeri, binaryTangent, '#ffd492', .48);
  const traceB = createMovingOrbit(binaryAxis * bShare, binary.eccentricity, binaryPeri, binaryTangent, '#9be5fa', .53);
  const abCenter = makeBarycenter('#96e4ff');
  const systemCenter = makeBarycenter('#bdb5fa');
  scene.add(cloud.group, sun.group, a.group, b.group, proxima.group, planet, axis,
    traceProxima.group, traceAB.group, traceA.group, traceB.group, tracePlanet,
    abCenter, systemCenter, createScreenStars());

  const projection = new T.Vector3();
  const aProjection = new T.Vector3();
  const bProjection = new T.Vector3();
  const orbitPoint = new T.Vector3();
  const oortLabel = new T.Vector3();
  const alphaPosition = new T.Vector3();
  let marks = [];
  let press;
  let lastTarget;
  let lastWindow;
  let lastScale;
  let span = 1;
  let lastWidth = 0;
  let lastHeight = 0;

  function sceneState(state) {
    const target = NEIGHBORHOOD_TARGETS.some((entry) => entry.id === state.neighborhoodTarget) ? state.neighborhoodTarget : 'all';
    const alphaWindow = target === 'alpha' && state.alphaWindow === 'inner' ? 'inner' : 'outer';
    const years = target === 'alpha' && Number.isFinite(state.alphaYears) ? state.alphaYears : (state.days ?? 0) * yearsPerDay;
    return {target, illustrated: state.scaleMode === 'illustrated', alphaWindow, years};
  }

  function place(state, {target, illustrated, alphaWindow, years}) {
    alphaPosition.copy(illustrated && target === 'all' ? alphaIllustrated : alphaReal);
    cloud.group.visible = target === 'all' || target === 'oort';
    cloud.group.scale.setScalar(oortOuter * (illustrated ? .84 : 1));
    cloud.estimates.quaternion.copy(camera.quaternion);
    cloud.particles.material.uniforms.gain.value = Math.min(2, renderer.getPixelRatio()) * (target === 'oort' ? 1.05 : 1.24);
    oortLabel.set(-.38, .65, 0).multiplyScalar(cloud.group.scale.x).applyQuaternion(camera.quaternion);

    const planetClose = target === 'proxima-b';
    const wideView = target === 'alpha' && alphaWindow === 'outer';
    const localPair = target === 'binary' || target === 'alpha' && alphaWindow === 'inner';
    const showNeighborhood = target === 'all';
    const bodies = [sun, a, b, proxima];
    const starRadii = [1, 1.2234, .8632, .15];
    const demoRadii = localPair
      ? [0, 1.36 / auPerLightYear, .96 / auPerLightYear, 0]
      : planetClose
        ? [0, 0, 0, .0065 / auPerLightYear]
        : wideView
          ? [0, .016, .011, .010]
          : [.090, .048, .037, .032];

    for (let i = 0; i < bodies.length; i++) {
      const object = bodies[i];
      object.star.scale.setScalar(illustrated ? demoRadii[i] : stellarRadius * starRadii[i]);
      const guideVisible = state.markers !== false || illustrated;
      object.guide.visible = guideVisible && (!illustrated || wideView || localPair);
      object.guide.material.uniforms.sizePx.value = (illustrated ? 22 : 14) * Math.min(2, renderer.getPixelRatio());
    }
    abCenter.material.uniforms.sizePx.value = 15 * Math.min(2, renderer.getPixelRatio());
    systemCenter.material.uniforms.sizePx.value = 14 * Math.min(2, renderer.getPixelRatio());

    sun.group.visible = cloud.group.visible;
    a.group.visible = b.group.visible = localPair || showNeighborhood || wideView;
    proxima.group.visible = wideView || showNeighborhood || planetClose;
    planet.visible = tracePlanet.visible = planetClose;
    axis.visible = showNeighborhood;
    traceProxima.group.visible = traceAB.group.visible = wideView;
    traceA.group.visible = traceB.group.visible = localPair || wideView && illustrated;
    abCenter.visible = state.markers !== false && (wideView || localPair);
    systemCenter.visible = state.markers !== false && wideView;

    const motion = alphaCentauriAt(years);
    const wideScale = illustrated ? (showNeighborhood ? 1.95 : 1.74) : 1;
    // Anchor both absolute sky distances at the representative starting epoch.
    // Each part subsequently moves around the system's actual shared center.
    systemCenter.position.copy(alphaPosition).addScaledVector(outerReference, -abShare * wideScale);
    setOrbitPoint(orbitPoint, motion.outer.eccentric, wideAxis * wideScale, outer.eccentricity, widePeri, wideTangent);
    abCenter.position.copy(systemCenter.position).addScaledVector(orbitPoint, abShare);
    proxima.group.position.copy(systemCenter.position).addScaledVector(orbitPoint, proximaShare);
    if (localPair) abCenter.position.copy(origin);

    const displayBinaryAxis = illustrated && (showNeighborhood || wideView)
      ? (showNeighborhood ? .145 : .073) : binaryAxis;
    setOrbitPoint(orbitPoint, motion.inner.eccentric, displayBinaryAxis, binary.eccentricity, binaryPeri, binaryTangent);
    a.group.position.copy(abCenter.position).addScaledVector(orbitPoint, aShare);
    b.group.position.copy(abCenter.position).addScaledVector(orbitPoint, bShare);

    for (const orbit of [traceA, traceB]) {
      orbit.group.position.copy(abCenter.position);
      orbit.group.scale.setScalar(displayBinaryAxis / binaryAxis);
      orbit.move(motion.inner.mean);
    }
    for (const orbit of [traceAB, traceProxima]) {
      orbit.group.position.copy(systemCenter.position);
      orbit.group.scale.setScalar(wideScale);
      orbit.move(motion.outer.mean);
    }

    if (planetClose) {
      // Rebase the close-up at the host star to keep floating-point precision at sub-AU scales.
      proxima.group.position.set(0, 0, 0);
      const angle = 2.18 + TAU * ((state.days ?? 0) % PROXIMA_PLANET.periodDays) / PROXIMA_PLANET.periodDays;
      setOrbitPoint(planet.position, angle, planetAxis, 0, planetPeri, planetTangent);
      planet.scale.setScalar(illustrated ? .0034 / auPerLightYear : planetRadius);
      planet.material.uniforms.towardStar.value.copy(planet.position).negate().normalize();
      planet.rotation.y = Math.atan2(-planet.position.x, -planet.position.z);
    }
    const attribute = axis.geometry.getAttribute('position');
    if (showNeighborhood && Math.abs(attribute.getX(1) - alphaPosition.x) > 1e-5) {
      attribute.setXYZ(1, alphaPosition.x, alphaPosition.y, alphaPosition.z);
      attribute.needsUpdate = true;
      axis.computeLineDistances();
      axis.geometry.computeBoundingSphere();
    }
    return motion;
  }

  function resize(width, height) {
    if (width < 1 || height < 1) return;
    lastWidth = width;
    lastHeight = height;
    const aspect = width / height;
    const verticalFactor = lastTarget === 'all' ? .58 : lastTarget === 'alpha' && lastWindow === 'outer' ? .73 : .89;
    const x = Math.max(span, span * verticalFactor * aspect);
    camera.left = -x / 2;
    camera.right = x / 2;
    camera.top = x / aspect / 2;
    camera.bottom = -camera.top;
    camera.updateProjectionMatrix();
  }

  function reset(state, width = lastWidth, height = lastHeight) {
    const settings = sceneState(state);
    const {target, illustrated, alphaWindow} = settings;
    lastTarget = target;
    lastScale = illustrated;
    lastWindow = alphaWindow;
    span = zoomSpan(target, illustrated, alphaWindow);
    controls.enableDamping = false;
    controls.update();
    controls.enableDamping = true;
    place(state, settings);

    const localPair = target === 'binary' || target === 'alpha' && alphaWindow === 'inner';
    const outerView = target === 'alpha' && alphaWindow === 'outer';
    if (outerView) {
      controls.target.copy(systemCenter.position).addScaledVector(widePeri,
        -wideAxis * outer.eccentricity * (illustrated ? 1.74 : 1) * .77);
    } else if (target === 'all') {
      controls.target.set(illustrated ? 1.05 : 1.58, 0, 0);
    } else {
      controls.target.copy(origin);
    }

    const distance = span * 1.62;
    const direction = localPair ? binaryCamera : outerView ? outerCamera : target === 'proxima-b' ? planetCamera : neighborhoodCamera;
    camera.position.copy(controls.target).addScaledVector(direction, distance);
    camera.near = Math.max(1e-10, distance * .00003);
    camera.far = target === 'proxima-b' || localPair ? distance * 20 : Math.max(24, distance * 5);
    camera.zoom = 1;
    resize(width, height);
    controls.update();
  }

  function renderMarkers(state, target, width, height) {
    const bodies = [sun.group, cloud.group, proxima.group, a.group, b.group, planet, abCenter, systemCenter];
    aProjection.copy(a.group.position).project(camera);
    bProjection.copy(b.group.position).project(camera);
    marks = NEIGHBORHOOD_MARKERS.map((item, i) => {
      projection.copy(i === 1 ? oortLabel : bodies[i].position).project(camera);
      let offset = item.offset;
      if (item.id === 'neighbor-a' || item.id === 'neighbor-b') {
        const isA = item.id === 'neighbor-a';
        const widePair = target === 'all' || target === 'alpha' && lastWindow === 'outer';
        const isLeft = isA ? aProjection.x < bProjection.x : bProjection.x < aProjection.x;
        offset = [isLeft ? -71 : 7, widePair ? isLeft ? 10 : -25 : isA ? -34 : 11];
      } else if (item.id === 'neighbor-ab-barycenter') {
        offset = target === 'binary' || lastWindow === 'inner' ? [8, -24] : [11, 25];
      } else if (item.id === 'neighbor-system-barycenter') {
        offset = [-73, -34];
      }
      const visible = state.markers !== false && bodies[i].visible &&
        Math.abs(projection.x) < .98 && Math.abs(projection.y) < .89 && Math.abs(projection.z) <= 1;
      return {
        id: item.id, name: item.name, color: item.color, offset,
        x: (projection.x + 1) * width / 2, y: (1 - projection.y) * height / 2, visible,
      };
    });
    if (target === 'alpha' || target === 'binary') {
      const placed = [];
      for (const mark of marks.filter((entry) => entry.visible)) {
        const labelWidth = 17 + Array.from(mark.name).reduce((sum, c) => sum + (c.charCodeAt(0) > 255 ? 13 : 7), 0);
        const labelHeight = 24;
        const choices = [mark.offset, [11, -31], [-labelWidth - 11, -31], [11, 20],
          [-labelWidth - 11, 20], [11, 47], [-labelWidth - 11, -56]];
        for (const [dx, dy] of choices) {
          const x = T.MathUtils.clamp(mark.x + dx, 3, width - labelWidth - 3);
          const y = T.MathUtils.clamp(mark.y + dy, 3, height - labelHeight - 3);
          const clear = placed.every((box) =>
            x + labelWidth + 3 <= box.x || x >= box.x + box.width + 3 ||
            y + labelHeight + 3 <= box.y || y >= box.y + labelHeight + 3);
          if (!clear) continue;
          mark.offset = [x - mark.x, y - mark.y];
          placed.push({x, y, width: labelWidth});
          break;
        }
      }
    }
    return marks;
  }

  function currentScale(width, illustrated) {
    if (illustrated) return null;
    const spanLy = (camera.right - camera.left) / camera.zoom;
    const max = spanLy * .29;
    const lengths = [.0005, .001, .002, .005, .01, .02, .05, .1, .2, .5, 1, 2, 5, 10, 20, 50, 100, 500, 1000, 5000, 10000]
      .map((au) => au / auPerLightYear).concat(.5, 1, 2, 5);
    const length = lengths.findLast((x) => x < max) ?? lengths[0];
    return {label: formatScale(length), width: width * length / spanLy};
  }

  canvas.addEventListener('pointerdown', (event) => {
    if (controls.enabled && event.isPrimary && event.button === 0) press = [event.clientX, event.clientY];
  });
  canvas.addEventListener('pointercancel', () => { press = undefined; });
  canvas.addEventListener('pointerup', (event) => {
    if (!press) return;
    const moved = Math.hypot(press[0] - event.clientX, press[1] - event.clientY);
    press = undefined;
    if (!controls.enabled || moved > 6) return;
    const rect = canvas.getBoundingClientRect();
    let nearest;
    let distance = 28;
    for (const marker of marks) {
      if (!marker.visible) continue;
      const candidate = Math.hypot(marker.x - (event.clientX - rect.left), marker.y - (event.clientY - rect.top));
      if (candidate < distance) {
        nearest = marker;
        distance = candidate;
      }
    }
    if (!nearest) return;
    const desired = {
      'neighbor-sun': 'oort', 'neighbor-oort': 'oort',
      'neighbor-proxima': lastTarget === 'all' ? 'alpha' : 'proxima-b',
      'neighbor-a': lastTarget === 'all' ? 'alpha' : 'binary',
      'neighbor-b': lastTarget === 'all' ? 'alpha' : 'binary',
      'neighbor-planet-b': 'proxima-b', 'neighbor-ab-barycenter': lastWindow === 'outer' ? 'binary' : undefined,
    }[nearest.id];
    if (desired) onTarget?.(desired, nearest.id);
  });

  return {
    setEnabled(enabled) {
      controls.enabled = enabled;
      if (!enabled) press = undefined;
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
    reset,
    render(state, width, height) {
      const settings = sceneState(state);
      const {target, illustrated, alphaWindow} = settings;
      if (lastTarget !== target || lastScale !== illustrated || lastWindow !== alphaWindow) reset(state, width, height);
      else if (lastWidth !== width || lastHeight !== height) resize(width, height);
      controls.update();
      const motion = place(state, settings);
      renderer.render(scene, camera);
      return {
        markers: renderMarkers(state, target, width, height),
        scale: currentScale(width, illustrated),
        selected: NEIGHBORHOOD_TARGETS.find((entry) => entry.id === target),
        metrics: target === 'alpha' || target === 'binary' ? {...motion, alphaWindow} : null,
      };
    },
  };
}
