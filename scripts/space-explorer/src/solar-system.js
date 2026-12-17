import {frameHeight, frameChanged, updateOrbit} from './camera-frame.js';
import {equatorialRadius, loadPlanetDetail, planetMaterial, planetRings, shapePlanet} from './planet-lighting.js';
import {addCelestialSky} from './celestial-sky.js';
import * as T from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
import {EARTH_RADIUS, EARTH_YEAR, SUN_DISTANCE, SUN_RADIUS, TAU, wrap} from './dynamics.js';
import {atmosphere, makeEarth} from './planet.js';
import {makeSun} from './sun-visualization.js';
import {createMinorBodies, SOLAR_MINOR_OBJECTS} from './solar-minor-bodies.js';
import {createSolarCompanions} from './solar-companions.js';
import {livePlanetOrbit} from './live-ephemeris.js';
import {createEclipticGuide, ECLIPTIC_CAMERAS, orbitalPlaneRotation} from './ecliptic.js';

export const solarSystemSource = 'https://nssdc.gsfc.nasa.gov/planetary/factsheet/index.html';

// Mean radii, sidereal periods and representative orbital distances, in km and days.
const planets = [
  {id: 'sun', name: '太阳', meanAu: 0, radiusKm: SUN_RADIUS, periodDays: 0, color: '#ffbb62', description: '光球表面可见对流形成的颗粒和较暗的黑子。颗粒、黑子和外缘辉光为教学渲染。'},
  {id: 'mercury', name: '水星', meanAu: .3871, radiusKm: 2439.7, periodDays: 87.97, color: '#b7b3aa', description: '轨道最靠近太阳，表面遍布撞击坑。'},
  {id: 'venus', name: '金星', meanAu: .7233, radiusKm: 6051.8, periodDays: 224.7, color: '#e7c684', description: '浓厚的云层覆盖表面。'},
  {id: 'earth', name: '地球', meanAu: 1, radiusKm: EARTH_RADIUS, periodDays: EARTH_YEAR, color: '#81c3fc', description: '月球围绕地球运动，哈勃也在近地轨道运行。'},
  {id: 'mars', name: '火星', meanAu: 1.5237, radiusKm: 3389.5, periodDays: 686.98, color: '#e28561', description: '表面氧化铁使它呈红褐色。'},
  {id: 'jupiter', name: '木星', meanAu: 5.2034, radiusKm: 69911, periodDays: 4332.6, color: '#dcad8d', description: '最大的行星。南半球云带中的大红斑是一场长寿命风暴。'},
  {id: 'saturn', name: '土星', meanAu: 9.5371, radiusKm: 58232, periodDays: 10759, color: '#ebcd92', description: '明亮的环由大量冰和岩石颗粒组成。'},
  {id: 'uranus', name: '天王星', meanAu: 19.1913, radiusKm: 25362, periodDays: 30688, color: '#9adbdc', description: '自转轴接近躺在公转轨道面上。'},
  {id: 'neptune', name: '海王星', meanAu: 30.0690, radiusKm: 24622, periodDays: 60182, color: '#8daeed', description: '目前八颗行星中，轨道最远的一颗。'},
];

export const SOLAR_OBJECTS = [...planets, ...SOLAR_MINOR_OBJECTS];

// The default view spreads out the rocky planets and enlarges all of the spheres.
const illustratedDistances = [0, 1.52, 2.50, 3.48, 4.57, 6.66, 9.0, 11.50, 14.11];
const illustratedRadii = [.92, .17, .23, .26, .20, .62, .50, .38, .37];
const phases = [0, .83, -1.17, 0, 2.44, -.53, 1.26, -2.31, 2.82];
const tilts = [0, 0.034, 177.4, 23.4, 25.2, 3.1, 26.7, 97.8, 28.3];
const spinDays = [25.38, 58.65, -243.02, .99727, 1.02596, .4135, .444, -.7183, .6713];
const spinOffsets = {jupiter: 2.86};
const planeGuideOrbitOpacity = {earth: .93, mercury: .96};
const eclipticEdgeOffsets = {sun: [-17, 18], mercury: [-18, 43], earth: [-20, -36]};
const companionSpans = {earth: 3.55, jupiter: 3.15, saturn: 3.45};
const jupiterStormColor = [223, 109, 74];
const unit = (km) => km / SUN_DISTANCE;
const overviewDirection = new T.Vector3(.12, 1.1, 1.74).normalize();
const detailDirection = new T.Vector3(.2, .42, 1).normalize();

function mapIllustratedRadius(au) {
  for (let i = 1; i < planets.length; i++) {
    if (au > planets[i].meanAu) continue;
    const start = planets[i - 1].meanAu;
    return T.MathUtils.lerp(illustratedDistances[i - 1], illustratedDistances[i], (au - start) / (planets[i].meanAu - start));
  }
  // Compress much longer comet paths beyond Neptune in the illustrative mode.
  return illustratedDistances.at(-1) + 1.49 * Math.log1p((au - planets.at(-1).meanAu) / 20);
}

function placePlanetVector(target, vector, trueScale) {
  target.fromArray(vector);
  if (!trueScale) {
    const distance = target.length();
    if (distance > 0) target.multiplyScalar(mapIllustratedRadius(distance) / distance);
  }
  return target;
}

const subjectCenter = (subject) => subject.focusPosition ?? subject.group.position;

function realScaleRuler(camera, width) {
  const auPerPixel = (camera.right - camera.left) / (width * camera.zoom);
  const typicalAu = auPerPixel * Math.min(112, width * .23);
  const typicalKm = typicalAu * SUN_DISTANCE;
  const [typical, auPerUnit, unitLabel] = typicalAu >= .5
    ? [typicalAu, 1, 'AU']
    : typicalKm >= 1 ? [typicalKm, 1 / SUN_DISTANCE, 'km'] : [typicalKm * 1000, .001 / SUN_DISTANCE, 'm'];
  const order = 10 ** Math.floor(Math.log10(typical));
  const length = Number((order * ([5, 2, 1].find((step) => typical >= step * order) ?? 1)).toPrecision(3));
  return {
    label: `${length.toLocaleString('zh-CN', {maximumFractionDigits: 6})} ${unitLabel}`,
    width: length * auPerUnit / auPerPixel,
  };
}

const bandColors = {
  mercury: [[85, 78, 74], [176, 169, 155]],
  venus: [[164, 107, 57], [243, 215, 150]],
  mars: [[115, 48, 34], [221, 123, 70]],
  jupiter: [[133, 88, 69], [228, 205, 177]],
  saturn: [[156, 132, 95], [238, 220, 174]],
  uranus: [[78, 150, 158], [155, 217, 215]],
  neptune: [[60, 100, 157], [139, 174, 202]],
};

function surfaceTexture(id) {
  const [dark, bright] = bandColors[id];
  const jupiter = id === 'jupiter';
  const canvas = document.createElement('canvas');
  const width = canvas.width = 512, height = canvas.height = 256;
  const ctx = canvas.getContext('2d');
  const image = ctx.createImageData(width, height);
  for (let y = 0; y < height; y++) {
    const latitude = Math.PI * (y / height - .5);
    for (let x = 0; x < width; x++) {
      const longitude = x / width * TAU;
      const eddy = Math.sin(5 * longitude + latitude * 7) * Math.cos(latitude * 12 - 2 * longitude);
      const grain = Math.sin(longitude * 75 + latitude * 121) * Math.cos(latitude * 233 - longitude * 37);
      const spotX = (longitude - .359 * TAU) / .23;
      const spotY = (latitude - .33) / .13;
      const spotRadius = jupiter ? Math.hypot(spotX, spotY) : 0;
      const cyclonicFlow = jupiter ? .72 * Math.exp(-((spotRadius - 1.18) ** 2) * 1.75) : 0;
      const clouds = Math.sin(latitude * 39 + eddy * .46 + .14 * Math.sin(13 * longitude + latitude * 50)
        + cyclonicFlow * Math.sin(2.1 * spotX));
      let tone = .62 + .24 * clouds + .08 * eddy + .035 * grain;
      if (id === 'mercury' || id === 'mars') {
        tone = .51 + .21 * eddy + .18 * Math.sin(latitude * 21 + 17 * longitude) * Math.sin(latitude * 27 - longitude * 9) + .06 * grain;
      }
      const polarIce = id === 'mars' && Math.abs(latitude) > 1.42 ? .64 : 0;
      const spotBlend = jupiter ? 1 - T.MathUtils.smoothstep(spotRadius, .79, 1.22) : 0;
      const spotWhorl = jupiter ? .82 + .14 * Math.cos(15 * spotRadius - 1.8 * Math.atan2(spotY, spotX)) + .06 * eddy : 0;
      const offset = 4 * (y * width + x);
      for (let channel = 0; channel < 3; channel++) {
        const value = dark[channel] + tone * (bright[channel] - dark[channel]);
        const polarValue = value * (1 - polarIce) + 238 * polarIce;
        image.data[offset + channel] = T.MathUtils.lerp(polarValue, jupiterStormColor[channel] * spotWhorl, spotBlend);
      }
      image.data[offset + 3] = 255;
    }
  }
  ctx.putImageData(image, 0, 0);
  if (id === 'mercury' || id === 'mars') {
    // Seeded crater placement for a recognizable rocky surface without remote assets.
    let seed = 143357;
    const random = () => ((seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 2 ** 32);
    for (let i = 0; i < 115; i++) {
      const x = random() * width, y = random() * height;
      const radius = 1 + 11 * random() ** 3;
      for (const shift of [-width, 0, width]) {
        const c = x + shift;
        const crater = ctx.createRadialGradient(c - .22 * radius, y + .16 * radius, 0, c, y, radius);
        crater.addColorStop(0, '#15101700');
        crater.addColorStop(.62, '#20191c65');
        crater.addColorStop(.86, '#f1d5ad60');
        crater.addColorStop(1, '#eacca000');
        ctx.fillStyle = crater;
        ctx.fillRect(c - radius, y - radius, radius * 2, radius * 2);
      }
    }
  }
  const texture = new T.CanvasTexture(canvas);
  texture.colorSpace = T.SRGBColorSpace;
  texture.anisotropy = 4;
  return texture;
}

// A soft locator behind small, backlit disks keeps them legible against
// the galaxy. It is never used for true-scale or individual body views.
function locatorTexture() {
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = 128;
  const ctx = canvas.getContext('2d');
  const halo = ctx.createRadialGradient(64, 64, 0, 64, 64, 64);
  halo.addColorStop(0, '#ffffffcc');
  halo.addColorStop(.28, '#ffffff72');
  halo.addColorStop(.45, '#ffffff2c');
  halo.addColorStop(.69, '#ffffff0d');
  halo.addColorStop(1, '#ffffff00');
  ctx.fillStyle = halo;
  ctx.fillRect(0,0,128,128);
  return new T.CanvasTexture(canvas);
}

function makeOrbit(color, orbitRotation, center) {
  const points = Array.from({length: 384}, (_, index) => {
    const angle = index / 384 * TAU;
    return new T.Vector3(Math.cos(angle), 0, -Math.sin(angle)).applyQuaternion(orbitRotation);
  });
  // Derive phase from the actual position vector. This works for the live
  // elliptical orbit too, regardless of its sampling or epoch.
  return new T.LineLoop(new T.BufferGeometry().setFromPoints(points), new T.ShaderMaterial({
    transparent:true, depthWrite:false,
    uniforms:{
      color:{value:new T.Color(color)}, opacity:{value:.32}, trail:{value:1},
      center:{value:center}, radius:{value:1},
    },
    vertexShader: `
      uniform vec3 center;
      uniform float radius;
      varying vec3 radial;
      varying vec2 offset;
      void main() {
        radial = normalize(position);
        vec4 eye = modelViewMatrix * vec4(position,1.);
        offset = (eye.xy - (viewMatrix * vec4(center,1.)).xy) / radius;
        gl_Position = projectionMatrix * eye;
      }`,
    fragmentShader: `
      uniform vec3 center, color;
      varying vec2 offset;
      uniform float opacity, trail;
      varying vec3 radial;
      void main() {
        vec3 r = normalize(radial), heading = normalize(center);
        float clearDisk = smoothstep(1.02, 1.32, length(offset));
        float tail = step(0., cross(r,heading).y) * pow(max(0.,dot(r,heading)), 4.) * trail;
        gl_FragColor = vec4(mix(color,vec3(1.),tail*.43), (opacity + tail*.62) * clearDisk);
        #include <colorspace_fragment>
      }`,
  }));
}

export function createSolarSystem(renderer, canvas, maps, onPlanet) {
  const scene = new T.Scene();
  addCelestialSky(scene);
  const camera = new T.OrthographicCamera(-1, 1, 1, -1, .001, 150);
  const controls = new OrbitControls(camera, canvas);
  controls.enableDamping = true;
  controls.dampingFactor = .13;
  controls.enablePan = false;
  controls.minZoom = .5;
  controls.maxZoom = 160;
  controls.enabled = false;

  const sphere = new T.SphereGeometry(1, 96, 64);
  const softLight = locatorTexture();
  const bodies = planets.map((object, index) => {
    const group = new T.Group();
    const axis = new T.Group();
    const orbitRotation = orbitalPlaneRotation(object.id);
    axis.rotateZ(tilts[index] * Math.PI / 180);
    axis.quaternion.premultiply(orbitRotation);
    group.add(axis);
    const globe = object.id === 'earth' ? makeEarth(maps, 1, 64) : null;
    const photosphere = index === 0 ? makeSun(1, {loops:true}) : null;
    const surface = photosphere?.surface ?? globe?.surface ?? new T.Mesh(sphere, planetMaterial(object.id, surfaceTexture(object.id)));
    const rotating = photosphere?.group ?? globe?.group ?? surface;
    axis.add(rotating);
    if (globe) {
      const air = atmosphere(1);
      air.material.uniforms.lightDir = globe.surface.material.uniforms.lightDir;
      globe.group.add(air);
    }
    shapePlanet(surface, object.id);
    if (object.id === 'saturn' || object.id === 'uranus') {
      axis.add(planetRings(object.id, surface.material.uniforms.solarDirection.value));
    }
    scene.add(group);
    const trace = index ? makeOrbit(object.color, orbitRotation, group.position) : null;
    let locator;
    if (trace) {
      locator = new T.Sprite(new T.SpriteMaterial({
        map:softLight, color:object.color, transparent:true, toneMapped:false, depthWrite:false,
        opacity:.75, blending:T.AdditiveBlending,
      }));
      locator.scale.setScalar(6.1);
      locator.renderOrder = -1;
      group.add(locator);
      scene.add(trace);
    }
    return {object, group, axis, teachingAxis: axis.quaternion.clone(), rotating, surface, photosphere, trace, locator,
      orbitRotation, teachingOrbit: trace?.geometry, radius: 1, distance: 0};
  });

  const minorBodies = createMinorBodies(scene, mapIllustratedRadius);
  const ecliptic = createEclipticGuide(scene);
  const companions = createSolarCompanions(scene, maps[3]);
  const subjects = [...bodies, ...minorBodies.bodies];
  const lookup = new Map(subjects.map((body) => [body.object.id, body]));
  const previousFocus = new T.Vector3();
  const motion = new T.Vector3();
  const screen = new T.Vector3();
  const frameDirection = new T.Vector3();
  const cometOutward = new T.Vector3();
  const earthBasis = new T.Matrix4();
  const greenwichBasis = new T.Vector3();
  const northBasis = new T.Vector3();
  const westBasis = new T.Vector3();
  let orbitEpoch = null;
  let orbitTrueScale;
  let previousScale, previousPlanet, previousPlaneView;
  let lastWidth = 0, lastHeight = 0;
  let frustumSpan = 0;
  let markers = [];
  let approach;
  controls.addEventListener('start', () => { approach = null; });
  let press;

  function getPlaneView(state) {
    if (!state.showEcliptic || state.solarPlanet !== 'all') return null;
    return Object.hasOwn(ECLIPTIC_CAMERAS, state.solarPlaneView) ? state.solarPlaneView : 'oblique';
  }

  function refreshOrbitGuides(snapshot, epochMs, trueScale) {
    const nextEpoch = snapshot ? epochMs ?? snapshot.epochMs : null;
    if (nextEpoch === orbitEpoch && trueScale === orbitTrueScale) return;
    orbitEpoch = nextEpoch;
    orbitTrueScale = trueScale;
    for (const {object, trace, teachingOrbit} of bodies) {
      if (!trace) continue;
      if (trace.geometry !== teachingOrbit) trace.geometry.dispose();
      trace.geometry = snapshot ? new T.BufferGeometry().setFromPoints(
        livePlanetOrbit(object.id, orbitEpoch).map(position => placePlanetVector(new T.Vector3(), position, trueScale)),
      ) : teachingOrbit;
    }
  }

  function updateBodies(state) {
    const trueScale = state.solarScale === 'true';
    const planeView = getPlaneView(state);
    const snapshot = planeView ? null : state.ephemeris;
    refreshOrbitGuides(snapshot, state.syncEpochMs, trueScale);
    // A foreground Earth can look like a moon of Jupiter in a compressed,
    // orthographic close-up. Restore the wider context when zooming back out.
    const closeUp = !trueScale && camera.zoom > .55 && planets.some(body => body.id === state.solarPlanet);
    const visualOrbits = state.solarOrbits !== false && state.solarPlanet !== 'sun'
      && (!state.immersive || state.solarPlanet === 'all');
    bodies.forEach(({group, axis, teachingAxis, rotating, surface, photosphere, trace, locator, object, orbitRotation}, index) => {
      const radius = trueScale ? unit(equatorialRadius(object)) : illustratedRadii[index];
      const distance = trueScale ? object.meanAu : illustratedDistances[index];
      const angle = index ? phases[index] + TAU * wrap(state.days ?? 0, object.periodDays) / object.periodDays : 0;
      bodies[index].radius = radius;
      bodies[index].distance = distance;
      group.scale.setScalar(radius);
      const currentPosition = snapshot?.planets[object.id];
      if (currentPosition) placePlanetVector(group.position, currentPosition, trueScale);
      else group.position.set(distance * Math.cos(angle), 0, -distance * Math.sin(angle)).applyQuaternion(orbitRotation);
      group.visible = closeUp ? object.id === state.solarPlanet : planeView !== 'edge' || index <= 4;
      if (photosphere) photosphere.update(state.days ?? 0);
      else if (object.id === 'earth' && snapshot?.earthGreenwich && snapshot.earthNorth) {
        greenwichBasis.fromArray(snapshot.earthGreenwich);
        northBasis.fromArray(snapshot.earthNorth);
        westBasis.crossVectors(greenwichBasis, northBasis).normalize();
        earthBasis.makeBasis(greenwichBasis, northBasis, westBasis);
        axis.quaternion.setFromRotationMatrix(earthBasis);
        rotating.rotation.y = 0;
      } else {
        axis.quaternion.copy(teachingAxis);
        rotating.rotation.y = TAU * wrap(state.days ?? 0, Math.abs(spinDays[index])) / spinDays[index]
          + (spinOffsets[object.id] ?? 0);
      }
      if (trace) {
        locator.visible = !state.immersive && !trueScale && !planeView && state.solarPlanet === 'all';
        trace.visible = (visualOrbits || !!planeView) && group.visible;
        trace.scale.setScalar(snapshot ? 1 : distance);
        const uniforms = trace.material.uniforms;
        uniforms.radius.value = radius;
        uniforms.color.value.set(planeView && object.id === 'mercury' ? '#ffd38f' : object.color);
        uniforms.opacity.value = planeView ? planeGuideOrbitOpacity[object.id] ?? .45 : .32;
        uniforms.trail.value = !planeView && state.solarPlanet === 'all' ? 1 : 0;
        trace.renderOrder = planeView ? 1 : 0;
      }
      if (object.id === 'earth') surface.material.uniforms.lightDir.value.copy(group.position).negate().normalize();
      else if (index) surface.material.uniforms.solarDirection.value.copy(group.position).negate().normalize();
    });
    minorBodies.update(state.days ?? 0, trueScale, renderer.getPixelRatio(),
      planeView || closeUp ? 'sun' : state.solarPlanet, visualOrbits && !planeView);
    companions.update({
      days: state.days,
      trueScale,
      focus: planeView ? 'ecliptic' : state.solarPlanet,
      livePositions: snapshot ? {
        'overview-moon': snapshot.moon,
        'overview-hubble': state.liveHubblePosition,
        'overview-webb': state.liveWebbPosition,
      } : null,
      earth: lookup.get('earth').group.position,
      jupiter: lookup.get('jupiter').group.position,
      saturn: lookup.get('saturn').group.position,
    });
    const outerPlanet = planeView === 'edge' ? bodies[4] : bodies.at(-1);
    ecliptic.update(!!planeView, planeView, outerPlanet.distance * 1.10, bodies[1].distance);
  }

  function resizeFrustum(width, height) {
    if (!width || !height) return;
    lastWidth = width;
    lastHeight = height;
    const aspect = width / height;
    const verticalFactor = lookup.has(previousPlanet) ? 1 : previousPlaneView === 'edge' ? .54
      : previousPlaneView || previousScale === 'true' ? .72 : .64;
    const withMoons = companionSpans[previousPlanet] && previousScale !== 'true';
    const safeHeight = frameHeight(camera, canvas, width, height);
    const spanX = Math.max(frustumSpan, frustumSpan * (withMoons ? .73 : verticalFactor) * width / safeHeight);
    const spanY = spanX / aspect;
    camera.left = -spanX / 2;
    camera.right = spanX / 2;
    camera.top = spanY / 2;
    camera.bottom = -spanY / 2;
    camera.updateProjectionMatrix();
  }

  function reset(state, width = lastWidth, height = lastHeight) {
    if (frustumSpan) {
      controls.enableDamping = false;
      controls.update();
      controls.enableDamping = true;
    }
    // The short arrival only runs when changing targets. A pan, wheel,
    // pinch or zoom button immediately gives the camera back to the user.
    const arriving = previousPlanet && previousPlanet !== state.solarPlanet && !state.reduced;
    approach = null;
    camera.zoom = 1;
    updateBodies(state);
    previousPlanet = state.solarPlanet;
    previousScale = state.solarScale;
    previousPlaneView = getPlaneView(state);
    const subject = lookup.get(state.solarPlanet);
    const companionSpan = companionSpans[state.solarPlanet];
    const trueScale = state.solarScale === 'true';
    // Keep one AU per unit for true-scale bodies and distances, including close-ups.
    controls.target.copy(subject ? subjectCenter(subject) : scene.position);
    previousFocus.copy(controls.target);
    const distance = subject ? Math.max(subject.radius * 9, (subject.frameSpan ?? 0) * .84) : trueScale ? 91 : 41;
    frameDirection.copy(subject ? detailDirection : ECLIPTIC_CAMERAS[previousPlaneView] ?? overviewDirection);
    if (subject?.trace) {
      loadPlanetDetail(subject.object.id, subject.surface.material);
      // Start above the illuminated hemisphere, with enough phase to see the terminator.
      frameDirection.copy(subject.group.position).negate().normalize().applyAxisAngle(T.Object3D.DEFAULT_UP, -.74);
      frameDirection.y += subject.object.id === 'saturn' ? -.035 : .19;
      frameDirection.normalize();
    }
    if (subject?.object.kind === 'comet') {
      // Place the initial camera slightly sunward and nearly perpendicular to the ion tail.
      cometOutward.copy(subject.group.position).normalize();
      frameDirection.addScaledVector(cometOutward, -frameDirection.dot(cometOutward));
      if (frameDirection.lengthSq() < .01) frameDirection.set(-cometOutward.z, 0, cometOutward.x);
      frameDirection.normalize().addScaledVector(cometOutward, -.34).normalize();
    }
    camera.position.copy(controls.target).addScaledVector(frameDirection, distance);
    if (arriving && (subject?.trace || subject?.photosphere)) {
      approach = {start: performance.now(), offset: frameDirection.clone().multiplyScalar(distance)};
    }
    camera.near = Math.max(1e-8, distance * .00008);
    // At a real-scale close-up, a solar-system-sized depth range would
    // quantize the orbital guide into the front of a rocky planet.
    camera.far = trueScale && subject ? distance * 8 : Math.max(125, distance * 3);
    const framing = {saturn: 5.34, uranus: 4.6};
    frustumSpan = subject ? subject.frameSpan ?? subject.radius * (framing[subject.object.id] ?? 3.05)
      : trueScale ? 77 : previousPlaneView ? 37.5 : 31.6;
    if (previousPlaneView === 'edge') frustumSpan = bodies[4].distance * 2.43;
    else if (!trueScale && companionSpan) frustumSpan = companionSpan;
    resizeFrustum(width, height);
    controls.update();
  }

  canvas.addEventListener('pointerdown', (event) => {
    if (controls.enabled && event.isPrimary && event.button === 0) press = [event.clientX, event.clientY];
  });
  canvas.addEventListener('pointerup', (event) => {
    const start = press;
    press = undefined;
    if (!controls.enabled || !start || Math.hypot(start[0] - event.clientX, start[1] - event.clientY) > 6) return;
    const rect = canvas.getBoundingClientRect();
    let nearest, radius = 20;
    for (const marker of markers) {
      if (!marker.visible || marker.id.startsWith('ecliptic-')) continue;
      const distance = Math.hypot(marker.x - (event.clientX - rect.left), marker.y - (event.clientY - rect.top));
      if (distance >= radius) continue;
      radius = distance;
      nearest = marker;
    }
    if (nearest) onPlanet?.(nearest.id);
  });

  canvas.addEventListener('pointercancel', () => { press = undefined; });

  return {
    setEnabled(enabled) { controls.enabled = enabled; if (!enabled) approach = null; },
    setInteraction(mode) {
      const pan = mode === 'pan';
      controls.enablePan = pan;
      controls.mouseButtons.LEFT = pan ? T.MOUSE.PAN : T.MOUSE.ROTATE;
      controls.touches.ONE = pan ? T.TOUCH.PAN : T.TOUCH.ROTATE;
    },
    zoom(factor) {
      approach = null;
      camera.zoom = T.MathUtils.clamp(camera.zoom * factor, controls.minZoom, controls.maxZoom);
      camera.updateProjectionMatrix();
    },
    reset,
    render(state, width, height) {
      const planeView = getPlaneView(state);
      if (state.solarScale !== previousScale || state.solarPlanet !== previousPlanet
        || planeView !== previousPlaneView || !frustumSpan) reset(state, width, height);
      else {
        updateBodies(state);
        if (width !== lastWidth || height !== lastHeight || frameChanged(camera, canvas)) resizeFrustum(width, height);
      }
      const subject = lookup.get(state.solarPlanet);
      if (subject) {
        const focus = subjectCenter(subject);
        motion.copy(focus).sub(previousFocus);
        controls.target.add(motion);
        camera.position.add(motion);
        previousFocus.copy(focus);
      }
      if (approach) {
        const t = Math.min(1, (performance.now() - approach.start) / 850);
        const ease = (1 - t) ** 3;
        camera.position.copy(approach.offset).applyAxisAngle(T.Object3D.DEFAULT_UP, .23 * ease).add(controls.target);
        camera.zoom = 1 - .37 * ease;
        camera.updateProjectionMatrix();
        if (t === 1) approach = null;
      }
      updateOrbit(controls, state);
      // OrbitControls restores the physical up axis on every update.
      if (!subject && !planeView && state.solarScale !== 'true') camera.rotateZ(.20);
      camera.updateMatrixWorld();
      minorBodies.updateTails(state.days ?? 0, camera);
      const pixelsPerUnit = width * camera.zoom / (camera.right - camera.left);
      markers = subjects.map(({object, group, markerPosition, markerVisible, radius}) => {
        screen.copy(markerPosition ?? group.position).project(camera);
        const labelShown = planeView !== 'edge' || !!eclipticEdgeOffsets[object.id];
        const visible = labelShown && group.visible && markerVisible !== false && Math.abs(screen.x) < .97
          && Math.abs(screen.y) < .88 && Math.abs(screen.z) <= 1;
        const offset = planeView === 'edge' ? eclipticEdgeOffsets[object.id]
          : object.id === 'comet-hale-bopp' ? [-80, -22] : undefined;
        return {id: object.id, name: object.name, color: object.color, x: (screen.x + 1) * width / 2,
          y: (1 - screen.y) * height / 2, visible, offset, radiusPx:markerPosition ? 0 : (radius ?? 0) * pixelsPerUnit};
      });
      markers.push(...companions.markers(camera, width, height, !state.immersive));
      markers.push(...ecliptic.project(camera, width, height, planeView));
      renderer.render(scene, camera);
      const scale = state.solarScale === 'true' && width > 0 ? realScaleRuler(camera, width) : undefined;
      return {markers, scale, selected: subject?.object};
    },
  };
}
