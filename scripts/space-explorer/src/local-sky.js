import * as T from 'three';
import {makeMoon} from './planet.js';
import {getLocalSky, skyDirection} from './local-sky-data.js';

const degrees = Math.PI / 180;
const up = new T.Vector3(0, 1, 0);
const lunarFront = new T.Vector3(1, 0, 0);
const maxFov = 96;
const minFov = 5;
const markers = [
  {id: 'north', name: '北', color: '#9ad4ff', azimuth: 0},
  {id: 'east', name: '东', color: '#a7dbe9', azimuth: 90},
  {id: 'south', name: '南', color: '#bad3ec', azimuth: 180},
  {id: 'west', name: '西', color: '#a7dbe9', azimuth: 270},
  {id: 'sun', name: '太阳', color: '#ffdc9e'},
  {id: 'moon', name: '月球', color: '#dbe9ff'},
  {id: 'mercury', name: '水星', color: '#dac1bb'},
  {id: 'venus', name: '金星', color: '#fff2d7'},
  {id: 'mars', name: '火星', color: '#f5aa88'},
  {id: 'jupiter', name: '木星', color: '#ffddaf'},
  {id: 'saturn', name: '土星', color: '#f0d59a'},
  {id: 'uranus', name: '天王星', color: '#addce9'},
  {id: 'neptune', name: '海王星', color: '#9fbef0'},
  {id: 'sirius', name: '天狼星', color: '#d8e7ff'},
  {id: 'canopus', name: '老人星', color: '#fff0d9'},
  {id: 'arcturus', name: '大角星', color: '#ffcfa7'},
  {id: 'vega', name: '织女星', color: '#e1e8ff'},
  {id: 'capella', name: '五车二', color: '#fff1d4'},
  {id: 'rigel', name: '参宿七', color: '#dce9ff'},
  {id: 'procyon', name: '南河三', color: '#ffffff'},
  {id: 'betelgeuse', name: '参宿四', color: '#ffd9bc'},
  {id: 'altair', name: '牛郎星', color: '#e4ecff'},
  {id: 'aldebaran', name: '毕宿五', color: '#ffd1a5'},
  {id: 'antares', name: '心宿二', color: '#ffcca6'},
  {id: 'spica', name: '角宿一', color: '#d3e4ff'},
  {id: 'polaris', name: '北极星', color: '#fff4dc'},
  {id: 'deneb', name: '天津四', color: '#e1edff'},
  {id: 'regulus', name: '轩辕十四', color: '#e9eaff'},
  {id: 'pollux', name: '北河三', color: '#ffe1c0'},
  {id: 'acrux', name: '十字架二', color: '#dae9ff'},
  {id: 'achernar', name: '水委一', color: '#d4e7ff'},
  {id: 'dubhe', name: '天枢', color: '#ffebd8'},
  {id: 'hadar', name: '马腹一', color: '#d3e2ff'},
  {id: 'rigil-kentaurus', name: '南门二 A', color: '#fff0d9'},
  {id: 'fomalhaut', name: '北落师门', color: '#e8f1ff'},
];
export const LOCAL_SKY_MARKERS = markers.map(({id, name, color}) => ({id: 'sky-' + id, name, color}));
const markerIndex = new Map(markers.map(marker => [marker.id, marker]));
const cardinalMarkers = markers.filter(marker => Number.isFinite(marker.azimuth));
const azimuthWrap = value => ((value % 360) + 360) % 360;
const bodyName = body => markerIndex.get(body.id)?.name ?? body.name;

function environment() {
  return new T.Mesh(
    new T.SphereGeometry(130, 64, 36),
    new T.ShaderMaterial({
      side: T.BackSide,
      depthWrite: false,
      toneMapped: false,
      uniforms: {
        sunDirection: {value: new T.Vector3(0, 1, 0)},
        sunAltitude: {value: 30},
        sunRadius: {value: .267 * degrees},
        moonDirection: {value: new T.Vector3(0, -1, 0)},
        moonPhase: {value: 0},
        galacticPole: {value: new T.Vector3(0, 1, 0)},
        galacticCenter: {value: new T.Vector3(0, 0, -1)},
      },
      vertexShader: `
        varying vec3 vRay;
        void main() {
          vRay = position;
          gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
        }`,
      fragmentShader: `
        varying vec3 vRay;
        uniform vec3 sunDirection;
        uniform float sunAltitude;
        uniform float sunRadius;
        uniform vec3 moonDirection;
        uniform float moonPhase;
        uniform vec3 galacticPole;
        uniform vec3 galacticCenter;

        float grain(vec2 p) {
          return fract(sin(dot(p, vec2(12.9898,78.233))) * 43758.5453);
        }
        float noise(vec2 p) {
          vec2 cell = floor(p);
          vec2 f = fract(p);
          f = f * f * (3.0 - 2.0 * f);
          return mix(mix(grain(cell), grain(cell + vec2(1,0)), f.x),
                     mix(grain(cell + vec2(0,1)), grain(cell + vec2(1,1)), f.x), f.y);
        }
        void main() {
          vec3 ray = normalize(vRay);
          vec3 sun = normalize(sunDirection);
          float h = max(ray.y, 0.0);
          float fullDay = smoothstep(-4.0, 13.0, sunAltitude);
          float civil = smoothstep(-17.0, -2.0, sunAltitude);
          float heatDistance = (sunAltitude + 2.8) / 6.6;
          float heat = exp(-heatDistance * heatDistance);
          float azSun = dot(normalize(ray.xz + vec2(0.00001)), normalize(sun.xz + vec2(0.00001)));
          float toward = pow(max(0.0, .5 + .5 * azSun), 2.35);
          float angle = acos(clamp(dot(ray, sun), -1.0, 1.0));
          float lowHaze = exp(-12.0 * h);
          float lowerSky = exp(-4.2 * h);

          vec3 fullNight = mix(vec3(.0022,.004,.0105), vec3(.009,.015,.026), lowHaze);
          vec3 moonlessTwilight = mix(vec3(.003,.012,.036), vec3(.024,.078,.119), lowerSky);
          vec3 twilight = moonlessTwilight + heat * toward * vec3(.26,.078,.024) * exp(-14.5 * h);
          twilight += heat * (1.0 - toward) * vec3(.063,.027,.047) * exp(-8.4 * abs(h - .09));
          vec3 daySky = mix(vec3(.062,.253,.535), vec3(.367,.562,.724), exp(-3.65 * sqrt(h)));
          daySky += vec3(.098,.126,.141) * lowHaze * (.25 + .75 * toward);
          vec3 color = mix(mix(fullNight, twilight, civil), daySky, fullDay);

          if (sunAltitude < -12.0 && ray.y > 0.0) {
            float galacticLatitude = dot(ray, galacticPole);
            float alongDisk = dot(ray, normalize(cross(galacticPole, galacticCenter)));
            float towardCore = dot(ray, galacticCenter);
            vec2 clouds = vec2(alongDisk * 15.0 + towardCore * 18.0, galacticLatitude * 48.0);
            float dust = .62 * noise(clouds) + .26 * noise(clouds * 2.8) + .12 * noise(clouds * 8.4);
            float spread = galacticLatitude * (13.0 - 6.0 * max(0.0, towardCore));
            float band = exp(-spread * spread) * (.22 + 1.55 * dust * dust);
            float core = .35 + .65 * pow(max(0.0, .5 + .5 * towardCore), 1.8);
            float darkSky = (1.0 - smoothstep(-23.0, -12.0, sunAltitude)) * (1.0 - .45 * moonPhase * max(0.0, moonDirection.y));
            color += band * core * darkSky * smoothstep(.005,.16,h) * vec3(.014,.020,.032);
          }

          float litMoon = max(0.0, dot(ray, moonDirection));
          float nightBloom = pow(litMoon, 64.0) * pow(moonPhase, 1.5) * (1.0 - fullDay) * step(-.004, moonDirection.y);
          color += nightBloom * vec3(.009,.016,.028);
          float solarHaze = exp(-4.9 * angle) * smoothstep(-12.0, -1.0, sunAltitude);
          color += solarHaze * mix(vec3(.22,.087,.028), vec3(.24,.21,.14), fullDay);
          float halo = exp(-57.0 * angle) * smoothstep(-2.5, 1.0, sunAltitude);
          color += halo * mix(vec3(.86,.38,.15), vec3(.71,.58,.36), fullDay);
          float disk = 1.0 - smoothstep(sunRadius * .91, sunRadius * 1.12, angle);
          vec3 diskColor = mix(vec3(1.0,.48,.20), vec3(1.0,.965,.88), smoothstep(-1.5, 12.0, sunAltitude));
          color = mix(color, diskColor, disk);

          // The ground is an abstract horizon treatment with no reconstructed local landscape.
          float under = max(0.0, -ray.y);
          float azimuth = atan(ray.x, -ray.z);
          float darkGround = smoothstep(0.0, .14, under);
          vec3 ground = mix(vec3(.008,.015,.026), vec3(.020,.038,.049), fullDay);
          ground += mix(vec3(.004,.009,.015), vec3(.033,.048,.049), fullDay) * (1.0 - darkGround);
          ground += civil * heat * toward * vec3(.029,.015,.008) * exp(-31.0 * under);
          float farRidge = .014 + .003 * sin(9.0 * azimuth) + .0027 * sin(28.0 * azimuth) + .001 * sin(65.0 * azimuth);
          float nearRidge = .052 + .012 * sin(5.0 * azimuth + 1.0) + .005 * sin(17.0 * azimuth) + .0019 * sin(43.0 * azimuth);
          ground *= 1.0 - .19 * smoothstep(farRidge, farRidge + .0017, under);
          ground *= 1.0 - .26 * smoothstep(nearRidge, nearRidge + .0012, under);
          ground -= vec3(.002,.003,.004) * darkGround;
          color = mix(ground, color, smoothstep(-.0037, .0013, ray.y));
          color += (grain(gl_FragCoord.xy)-.5) * .00074;
          gl_FragColor = vec4(max(vec3(0.0), color), 1.0);
          #include <colorspace_fragment>
        }`,
    }),
  );
}

function pointCloud() {
  return new T.Points(new T.BufferGeometry(), new T.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    toneMapped: false,
    blending: T.AdditiveBlending,
    uniforms: {dpr: {value: 1}, sunAltitude: {value: 30}, time: {value: 0}},
    vertexShader: `
      uniform float dpr;
      uniform float sunAltitude;
      uniform float time;
      attribute vec3 tint;
      attribute float photometricMagnitude;
      attribute float isPlanet;
      varying vec3 starColor;
      varying float flux;
      varying float planet;
      varying float brilliance;
      void main() {
        vec3 direction = normalize(position);
        float altitude = direction.y;
        float airMass = max(.038, altitude + .045);
        float dimmedMagnitude = photometricMagnitude + .15 / airMass;
        float darkEnough = 1.0 - smoothstep(-12.5 - dimmedMagnitude * 1.08, -3.0 - dimmedMagnitude * 1.8, sunAltitude);
        float visibleAltitude = smoothstep(0.0, .058, altitude);
        float daylightLoss = 1.0 - smoothstep(-3.0, 3.0, sunAltitude);
        float brightness = clamp((6.45 - dimmedMagnitude) / 7.3, .0, 1.3);
        float phase = dot(direction, vec3(43.17,37.91,61.47));
        float flicker = 1.0 + (1.0 - isPlanet) * (.09 + .10 * exp(-8.0 * max(0.0, altitude))) * sin(phase + time * 2.8);
        flux = (.053 + 1.16 * pow(brightness, 1.13)) * darkEnough * visibleAltitude * daylightLoss * flicker;
        starColor = tint;
        planet = isPlanet;
        brilliance = smoothstep(.49, .96, brightness);
        gl_PointSize = dpr * clamp(3.1 + brightness * 5.6 + isPlanet * 1.2, 2.7, 11.0);
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }`,
    fragmentShader: `
      varying vec3 starColor;
      varying float flux;
      varying float planet;
      varying float brilliance;
      void main() {
        vec2 coord = abs(gl_PointCoord.xy * 2.0 - 1.0);
        float radial = length(coord);
        float disk = exp(-8.5 * radial * radial);
        float diffuse = exp(-4.4 * radial * radial);
        float rays = 0.16 * brilliance * (1.0 - planet) * exp(-19.0 * min(coord.x, coord.y) - 2.7 * radial);
        float alpha = min(1.0, flux * (disk + (.15 + .17 * planet) * diffuse + rays));
        if (alpha < .004) discard;
        gl_FragColor = vec4(starColor, alpha);
        #include <colorspace_fragment>
      }`,
  }));
}

function fillPoints(points, stars, planets) {
  const pointCount = stars.length + planets.length;
  const geometry = points.geometry;
  if (geometry.getAttribute('position')?.count !== pointCount) {
    geometry.dispose();
    for (const [attribute, size] of Object.entries({position: 3, tint: 3, photometricMagnitude: 1, isPlanet: 1})) {
      geometry.setAttribute(attribute, new T.BufferAttribute(new Float32Array(pointCount * size), size).setUsage(T.DynamicDrawUsage));
    }
  }
  const {position, tint, photometricMagnitude, isPlanet} = geometry.attributes;
  const color = new T.Color();
  for (let i = 0; i < pointCount; i++) {
    const planetPoint = i >= stars.length;
    const object = planetPoint ? planets[i - stars.length] : stars[i];
    const [x, y, z] = object.vector;
    position.setXYZ(i, x * 101, y * 101, z * 101);
    color.set(object.color).toArray(tint.array, i * 3);
    photometricMagnitude.setX(i, object.magnitude);
    isPlanet.setX(i, Number(planetPoint));
  }
  for (const attribute of [position, tint, photometricMagnitude, isPlanet]) attribute.needsUpdate = true;
}

function observable(body, sunAltitude) {
  if (body.altitude <= 0) return false;
  if (body.id === 'sun') return true;
  if (body.id === 'moon') return body.illumination > (sunAltitude > 0 ? .09 : .02);
  const magnitude = body.magnitude ?? 8;
  const nakedEyeLimit = 6.45 - .15 / Math.max(.038, Math.sin(body.altitude * degrees) + .045);
  const darkEnough = sunAltitude < Math.min(-3, -3 - magnitude * 1.8);
  return magnitude < nakedEyeLimit && darkEnough;
}

function homeView(sky, namedObjects) {
  if (sky.sun.altitude > 2) return [sky.sun.azimuth, T.MathUtils.clamp(sky.sun.altitude - 6, 13, 82)];
  if (sky.sun.altitude > -11) return [sky.sun.azimuth, 15];
  const target = sky.moon.altitude > 6 && sky.moon.illumination > .08 ? sky.moon
    : namedObjects.find(item => item.altitude > 12);
  return target ? [target.azimuth, T.MathUtils.clamp(target.altitude, 23, 74)] : [180, 33];
}

export function createLocalSky(renderer, canvas, maps) {
  const scene = new T.Scene();
  const camera = new T.PerspectiveCamera(57, 1, .025, 150);
  const dome = environment();
  const points = pointCloud();
  const moon = makeMoon(maps[3], 1, 36);
  const direction = new T.Vector3();
  const screen = new T.Vector3();
  const visibleMarkers = [];
  const touches = new Map();
  let enabled = false;
  let zoomFov = 57;
  let longitude = 0, latitude = 0;
  let width = 1, height = 1;
  let azimuth = 180, altitude = 25;
  let lastEpoch, sky, aboveHorizon;

  dome.renderOrder = -100;
  moon.material.transparent = true;
  moon.material.blending = T.AdditiveBlending;
  moon.renderOrder = 2;
  points.frustumCulled = false;
  points.renderOrder = 5;
  scene.add(dome, points, moon);

  function setDirection(newAzimuth, newAltitude) {
    if (!Number.isFinite(newAzimuth) || !Number.isFinite(newAltitude)) return;
    azimuth = azimuthWrap(newAzimuth);
    altitude = T.MathUtils.clamp(newAltitude, -12, 89.8);
  }

  function setZoom(factor) {
    if (Number.isFinite(factor) && factor > 0) zoomFov = T.MathUtils.clamp(zoomFov / factor, minFov, maxFov);
  }

  function readSky(state) {
    const nextLatitude = Number.isFinite(state.skyLat) ? T.MathUtils.clamp(state.skyLat, -90, 90) : 0;
    const nextLongitude = Number.isFinite(state.skyLon) ? T.MathUtils.clamp(state.skyLon, -180, 180) : 0;
    const epoch = Number.isFinite(state.skyEpochMs) ? state.skyEpochMs : Date.now();
    const frameEpoch = Math.floor(epoch / 1000) * 1000;
    if (sky && lastEpoch === frameEpoch && latitude === nextLatitude && longitude === nextLongitude) return sky;
    sky = getLocalSky({latitude: nextLatitude, longitude: nextLongitude, epochMs: frameEpoch});
    latitude = nextLatitude;
    longitude = nextLongitude;
    lastEpoch = frameEpoch;
    const catalogNames = sky.stars.filter(star => markerIndex.has(star.id));
    aboveHorizon = [sky.sun, sky.moon, ...sky.planets, ...catalogNames]
      .filter(body => observable(body, sky.sun.altitude))
      .map(body => ({...body, name: bodyName(body)}))
      .sort((a, b) => a.magnitude - b.magnitude);
    fillPoints(points, sky.stars, sky.planets);
    return sky;
  }

  function updateCamera() {
    camera.aspect = width / height;
    camera.fov = zoomFov;
    camera.updateProjectionMatrix();
    camera.up.copy(up);
    direction.fromArray(skyDirection(azimuth, altitude));
    camera.lookAt(direction);
    camera.updateMatrixWorld(true);
  }

  function configureLight(frame) {
    const {sun, moon: luna} = frame;
    dome.material.uniforms.sunDirection.value.fromArray(sun.vector);
    dome.material.uniforms.sunAltitude.value = sun.altitude;
    dome.material.uniforms.sunRadius.value = (sun.angularRadius ?? .267) * degrees;
    dome.material.uniforms.moonDirection.value.fromArray(luna.vector);
    dome.material.uniforms.moonPhase.value = luna.illumination;
    dome.material.uniforms.galacticPole.value.fromArray(frame.galacticPole);
    dome.material.uniforms.galacticCenter.value.fromArray(frame.galacticCenter);
    points.material.uniforms.sunAltitude.value = sun.altitude;
    points.material.uniforms.dpr.value = renderer.getPixelRatio();
    points.material.uniforms.time.value = performance.now() / 1000;
    moon.visible = observable(luna, sun.altitude);
    if (moon.visible) {
      direction.fromArray(luna.vector);
      moon.position.copy(direction).multiplyScalar(91);
      moon.scale.setScalar(Math.tan((luna.angularRadius ?? .257) * degrees) * 91);
      moon.quaternion.setFromUnitVectors(lunarFront, direction.negate());
      moon.material.uniforms.lightDir.value.fromArray(sun.vector);
    }
  }

  function projectedMarker(body, vector, selected, offset) {
    screen.fromArray(vector).multiplyScalar(92).project(camera);
    return {
      id: 'sky-' + body.id, name: bodyName(body), color: markerIndex.get(body.id)?.color ?? body.color,
      offset, x: width * (.5 + .5 * screen.x), y: height * (.5 - .5 * screen.y),
      visible: selected && Math.abs(screen.x) < .95 && Math.abs(screen.y) < .9 && Math.abs(screen.z) <= 1,
    };
  }

  function buildMarkers(frame, available) {
    visibleMarkers.length = 0;
    for (const marker of cardinalMarkers) {
      const markerAltitude = 1.7;
      visibleMarkers.push(projectedMarker(marker, skyDirection(marker.azimuth, markerAltitude), true, [-10, 9]));
    }
    const celestialBodies = new Set([frame.sun, frame.moon, ...frame.planets].map(body => body.id));
    let count = 0;
    const maxStarLabels = width < 520 ? 4 : 8;
    for (const body of available) {
      const star = !celestialBodies.has(body.id);
      const entry = projectedMarker(body, body.vector, !star || count < maxStarLabels, [9, -17]);
      if (entry.visible && star) count++;
      visibleMarkers.push(entry);
    }
    return visibleMarkers;
  }

  canvas.addEventListener('pointerdown', event => {
    if (!enabled || (event.pointerType === 'mouse' && event.button !== 0)) return;
    touches.set(event.pointerId, [event.clientX, event.clientY]);
    canvas.setPointerCapture(event.pointerId);
    event.preventDefault();
  });
  canvas.addEventListener('pointermove', event => {
    if (!enabled || !touches.has(event.pointerId)) return;
    const [x, y] = touches.get(event.pointerId);
    if (touches.size > 1) {
      const other = Array.from(touches.entries()).find(([id]) => id !== event.pointerId)[1];
      const previous = Math.hypot(other[0] - x, other[1] - y);
      const current = Math.hypot(other[0] - event.clientX, other[1] - event.clientY);
      if (previous > 5 && current > 5) setZoom(current / previous);
    } else {
      const degreesPerPixel = zoomFov / Math.max(1, height);
      setDirection(azimuth - (event.clientX - x) * degreesPerPixel, altitude + (event.clientY - y) * degreesPerPixel);
    }
    touches.set(event.pointerId, [event.clientX, event.clientY]);
    event.preventDefault();
  });
  for (const end of ['pointerup', 'pointercancel', 'lostpointercapture']) {
    canvas.addEventListener(end, event => touches.delete(event.pointerId));
  }
  canvas.addEventListener('wheel', event => {
    if (!enabled) return;
    setZoom(Math.exp(-Math.sign(event.deltaY) * .124));
    event.preventDefault();
  }, {passive: false});
  canvas.addEventListener('keydown', event => {
    if (!enabled) return;
    const offsets = {ArrowLeft: [-5, 0], ArrowRight: [5, 0], ArrowDown: [0, -5], ArrowUp: [0, 5]};
    if (!Object.hasOwn(offsets, event.key)) return;
    const [horizontal, vertical] = offsets[event.key];
    setDirection(azimuth + horizontal, altitude + vertical);
    event.preventDefault();
  });

  return {
    setEnabled(next) {
      enabled = next;
      if (!next) touches.clear();
    },
    // The observer stays at the same coordinates in both interaction modes.
    setInteraction() {},
    setDirection,
    zoom: setZoom,
    reset(state, nextWidth, nextHeight) {
      const current = readSky(state);
      const [lookAzimuth, lookAltitude] = homeView(current, aboveHorizon);
      setDirection(lookAzimuth, lookAltitude);
      zoomFov = nextWidth < nextHeight ? 71 : 57;
    },
    render(state, nextWidth, nextHeight) {
      width = Math.max(1, nextWidth);
      height = Math.max(1, nextHeight);
      const frame = readSky(state);
      updateCamera();
      configureLight(frame);
      renderer.render(scene, camera);
      const mark = buildMarkers(frame, aboveHorizon);
      const inFrame = new Set(mark.filter(label => label.visible).map(label => label.id));
      return {
        markers: mark,
        scale: null,
        metrics: {
          azimuthDeg: azimuth, altitudeDeg: altitude,
          fovDeg: zoomFov, sunAltitudeDeg: frame.sun.altitude,
          twilight: frame.twilight,
          visibleObjects: aboveHorizon,
          inFrameObjects: aboveHorizon.filter(body => inFrame.has('sky-' + body.id)),
          moonIllumination: frame.moon.illumination,
        },
      };
    },
  };
}
