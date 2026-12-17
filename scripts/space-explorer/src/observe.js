import * as T from 'three';
import {
  DEG, EARTH_RADIUS, MOON_RADIUS, SUN_RADIUS, TAU,
} from './dynamics.js';
import {geocentricPositions} from './orbit-positions.js';
import { atmosphere, ensureMapDetail, makeEarth, makeMoon } from './planet.js';
import { cosmicCliffs, southernRing, sunDisc } from './observation-images.js';
import {SOLAR_OBSERVATION_TARGETS, SOLAR_OBSERVATION_IDS, OBSERVATION_POINTING_SOURCES, addSolarObservationPositions, createSolarObservationBodies, observationLabelPlacement} from './observation-solar-targets.js';
export {OBSERVATION_POINTING_SOURCES};

export const OBSERVERS = {
  earth: { title: '地球表面', targets: ['moon', 'sun'] },
  moon: { title: '月球表面', targets: ['earth', 'sun'] },
  hubble: { title: '哈勃所在位置', targets: ['moon', ...SOLAR_OBSERVATION_IDS, 'sun', 'earth'] },
  webb: { title: '韦布所在位置', targets: ['southern-ring', 'cosmic-cliffs', ...SOLAR_OBSERVATION_IDS, 'earth', 'moon', 'sun'] },
};

const webbCredit = 'NASA、ESA、CSA、STScI';
const solarCredit = 'NASA/SDO/AIA · 2026-11-30 03:16 UTC';
const solarDiskFraction = .795;

export const OBSERVATION_TARGETS = {
  ...SOLAR_OBSERVATION_TARGETS,
  earth: { title: '地球', radius: EARTH_RADIUS, description: '地球的受光面取决于太阳、地球和观察点的相对位置。' },
  moon: { title: '月球', radius: MOON_RADIUS, description: '月球的角直径会随地月距离变化。' },
  sun: {
    title: '太阳',
    radius: SUN_RADIUS,
    description: '以太阳的几何角直径绘制。盘面采用 SDO 存档的极紫外着色影像。',
    source: 'https://sdo.gsfc.nasa.gov/data/',
    credit: solarCredit,
  },
  'southern-ring': {
    title: '南环星云',
    description: 'NGC 3132 是一颗演化恒星抛出气体和尘埃形成的行星状星云。',
    source: 'https://science.nasa.gov/asset/webb/southern-ring-nebula-nircam-image/',
    credit: webbCredit,
    distanceLightYears: 2000,
    raDeg: 151.7439167,
    decDeg: -40.4333333,
    imageFovDeg: 2.4 / 60,
    imageAspect: 4833 / 4501,
  },
  'cosmic-cliffs': {
    title: '宇宙悬崖',
    description: 'NGC 3324 中年轻恒星侵蚀气体与尘埃，留下起伏的云壁。',
    source: 'https://science.nasa.gov/asset/webb/cosmic-cliffs-in-the-carina-nebula-nircam-image/',
    credit: webbCredit,
    distanceLightYears: 7600,
    raDeg: 159.2458333,
    decDeg: -58.6166667,
    imageFovDeg: 7.3 / 60,
    imageAspect: 14575 / 8441,
  },
};

const bodies = ['earth', 'moon', 'sun', ...SOLAR_OBSERVATION_IDS.filter(id => !SOLAR_OBSERVATION_TARGETS[id].field)];
const clipExtent = .88;
const worldNorth = new T.Vector3(0, 1, 0);
const kmFormat = new Intl.NumberFormat('zh-CN', { maximumFractionDigits: 0 });

function positionVectors(state) {
  const positions = Object.fromEntries(Object.entries(geocentricPositions(state))
    .map(([id, vector]) => [id, new T.Vector3(...vector)]));
  return addSolarObservationPositions(state, {...positions, earth: new T.Vector3()});
}

function deepDirection(target) {
  // J2000 equatorial coordinates rotated into the simulation's ecliptic basis.
  const ra = target.raDeg * DEG;
  const dec = target.decDeg * DEG;
  const tilt = 23.4393 * DEG;
  const x = Math.cos(dec) * Math.cos(ra);
  const y = Math.cos(dec) * Math.sin(ra);
  const z = Math.sin(dec);
  return new T.Vector3(x, Math.cos(tilt) * z - Math.sin(tilt) * y, -Math.cos(tilt) * y - Math.sin(tilt) * z);
}

function moonFaceAngle(center) {
  return Math.atan2(center.z, -center.x);
}

function angularRadius(radius, distance) {
  return Math.asin(Math.min(1, radius / distance));
}

function degreesLabel(degrees) {
  return degrees < 1 / 60 ? (degrees * 3600).toFixed(degrees < 1 / 3600 ? 2 : 1) + '″' : degrees < 1 ? (degrees * 60).toFixed(1) + '′' : degrees.toFixed(1) + '°';
}

function distanceLabel(km, lightYears) {
  if (lightYears) return '约 ' + kmFormat.format(lightYears) + ' 光年';
  if (km >= 1e7) return (km / 1e8).toFixed(3) + ' 亿 km';
  return kmFormat.format(km) + ' km';
}

function nearestOccultation(observer, targetId, positions, direction, targetDistance, targetRadius) {
  let result = null;
  for (const id of bodies) {
    if (id === targetId || id === observer.id) continue;
    const relative = positions[id].clone().sub(observer.position);
    const distance = relative.length();
    if (distance >= targetDistance || distance <= OBSERVATION_TARGETS[id].radius) continue;
    const radius = angularRadius(OBSERVATION_TARGETS[id].radius, distance);
    const separation = direction.angleTo(relative);
    if (separation >= radius + targetRadius) continue;
    const total = radius >= separation + targetRadius;
    if (total || !result) result = { body: id, total };
    if (total) break;
  }
  return result;
}

function observationFrame(state, aspect) {
  const observerId = Object.hasOwn(OBSERVERS, state.observer) ? state.observer : 'earth';
  const allowed = OBSERVERS[observerId].targets;
  const targetId = allowed.includes(state.target) ? state.target : allowed[0];
  const target = OBSERVATION_TARGETS[targetId];
  const days = Number.isFinite(state.days) ? state.days : 0;
  const positions = positionVectors(state);
  const deep = Boolean(target.imageFovDeg);
  const observerPosition = positions[observerId].clone();

  if (observerId === 'earth' || observerId === 'moon') {
    // Use the target's subpoint on the surface as a moving reference observer.
    const zenith = positions[targetId].clone().sub(observerPosition).normalize();
    observerPosition.addScaledVector(zenith, OBSERVATION_TARGETS[observerId].radius + .002);
  }
  const observer = { id: observerId, position: observerPosition };
  const relativeTarget = deep ? null : positions[targetId].clone().sub(observer.position);
  const distance = relativeTarget?.length() ?? null;
  const direction = deep ? deepDirection(target) : relativeTarget.clone().normalize();
  const targetRadius = deep ? null : angularRadius(target.radius, distance);
  const fitRadius = targetId === 'saturn' ? targetRadius * 2.34 : targetId === 'uranus' ? targetRadius * 2.04 : targetRadius;
  const halfWidth = deep ? Math.tan(target.imageFovDeg * DEG / 2)
    : Math.tan(fitRadius) / (targetId === 'sun' ? solarDiskFraction : 1);
  const halfHeight = deep ? halfWidth / target.imageAspect : halfWidth;
  const fit = target.defaultFovDeg ?? 2 * Math.atan(Math.max(halfHeight, halfWidth / Math.max(.1, aspect)) / clipExtent) / DEG;
  const manual = state.observationFov === 'fit' ? NaN : Number(state.observationFov);
  const fov = Math.min(176, Math.max(.000001, manual > 0 ? manual : fit));
  const observerSun = positions.sun.clone().sub(observer.position);
  const sunElongationDeg = direction.angleTo(observerSun) / DEG;
  const occultation = deep ? null : nearestOccultation(observer, target.anchor ?? targetId, positions, direction, distance, target.field ? angularRadius(OBSERVATION_TARGETS[target.anchor].radius, distance) : targetRadius);
  const litFraction = !deep && targetId !== 'sun'
    ? .5 * (1 - direction.dot(positions.sun.clone().sub(positions[targetId]).normalize())) : null;

  let caution = '';
  const solarPointingAllowed = observerId === 'webb' ? sunElongationDeg >= 85 && sunElongationDeg <= 135
    : observerId === 'hubble' ? sunElongationDeg >= 60 : true;
  if (observerId === 'webb') {
    caution = `${deep ? 'NIRCam 历史影像。' : '望远镜位置的几何模拟。'}日距角约 ${sunElongationDeg.toFixed(1)}°，${solarPointingAllowed ? '落在' : '超出'}韦布 85°–135° 的太阳避让范围。`;
    if (!solarPointingAllowed) caution += ' 此时的模拟方向不能用于真实观测。';
  } else if (observerId === 'hubble') {
    caution = `望远镜位置的几何模拟。日距角约 ${sunElongationDeg.toFixed(1)}°，${solarPointingAllowed ? '满足' : '不满足'}当前低陀螺模式约 60° 的太阳避让要求。`;
    if (!solarPointingAllowed) caution += ' 此时的模拟方向不能用于真实观测。';
  } else {
    caution = '地表视点位于目标直下点，随模拟时间调整。';
  }
  if (SOLAR_OBSERVATION_TARGETS[targetId]) {
    caution += target.parent || target.group === '小行星带' || target.field
      ? ' 行星卫星和小天体采用教学轨道与初相位，未与实时星历同步。'
      : state.ephemeris ? ' 行星中心已按当前星历定位。' : ' 行星按太阳系总览的教学轨道定位。';
    caution += ' 表面为教学渲染；自动适配可数字放大，未模拟波段、曝光或仪器分辨率。';
  }
  if (['webb','hubble'].includes(observerId)) caution += ' 满足日距角只是一项条件，不代表当时一定能排程观测。';
  if (state.ephemeris && observerId === 'webb' && !state.liveWebbPosition) caution += ' 韦布使用教学晕轨道。';
  if (state.ephemeris && observerId === 'hubble' && !state.liveHubblePosition) caution += ' 哈勃使用教学轨道。';
  if (occultation) {
    caution += ' 当前视线被' + OBSERVATION_TARGETS[occultation.body].title + (occultation.total ? '完全遮住。' : '部分遮住。');
  }
  const diameterDeg = deep ? null : 2 * targetRadius / DEG;
  return {
    id: targetId,
    days,
    ephemeris: state.ephemeris,
    positions,
    observer,
    direction,
    fov,
    metrics: {
      title: target.title,
      viewKind: target.field ? '系统视野' : deep ? '观测影像' : '位置视角',
      diameterMeaning: target.field ? targetId === 'asteroid-belt' ? '谷神星视直径' : '系统参考角跨度' : '视直径',
      pointingSource: OBSERVATION_POINTING_SOURCES[observerId] ?? null,
      solarPointingAllowed,
      distanceKm: distance,
      distanceLabel: distanceLabel(distance, target.distanceLightYears),
      diameterDeg,
      diameterLabel: degreesLabel(diameterDeg ?? target.imageFovDeg),
      fov,
      fovLabel: degreesLabel(fov),
      image: deep,
      imageFovDeg: target.imageFovDeg ?? null,
      source: target.source ?? '',
      credit: target.credit ?? '',
      caution,
      occultation,
      sunElongationDeg,
      litFraction,
    },
  };
}

export function observationMetrics(state, aspect = 1) {
  return observationFrame(state, aspect).metrics;
}

function texture(loader, data) {
  const map = loader.load(data);
  map.colorSpace = T.SRGBColorSpace;
  map.anisotropy = 8;
  return map;
}

function makeSolarImage(map, plane) {
  return new T.Mesh(plane, new T.ShaderMaterial({
    uniforms: { map: { value: map } },
    vertexShader: `
      varying vec2 imgUv;
      void main() {
        imgUv = uv;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: `
      uniform sampler2D map;
      varying vec2 imgUv;
      void main() {
        vec3 pixel = texture2D(map, imgUv).rgb;
        float radial = length(imgUv - vec2(.5)) * 2.0;
        float alpha = (1.0 - smoothstep(.91, .998, radial)) * smoothstep(.037, .056, imgUv.y);
        gl_FragColor = vec4(pixel, alpha);
        #include <colorspace_fragment>
      }
    `,
    transparent: true,
    depthWrite: false,
  }));
}

function makeFieldLabel(title) {
  const canvas = document.createElement('canvas');canvas.width=330;canvas.height=84;
  const ctx=canvas.getContext('2d');
  ctx.fillStyle='#07101cdd';ctx.beginPath();ctx.roundRect(2,6,326,70,12);ctx.fill();
  ctx.strokeStyle='#769eb777';ctx.lineWidth=2;ctx.stroke();
  ctx.font='600 31px system-ui, sans-serif';ctx.textBaseline='middle';ctx.textAlign='center';ctx.fillStyle='#c5e5f7';ctx.fillText(title,165,42,302);
  const map=new T.CanvasTexture(canvas);map.colorSpace=T.SRGBColorSpace;
  const label=new T.Sprite(new T.SpriteMaterial({map,transparent:true,depthTest:false,depthWrite:false,toneMapped:false}));label.renderOrder=8;return label;
}

function makeFieldDecoration(scene) {
  let seed=8933;const random=()=>((seed=(Math.imul(seed,1664525)+1013904223)>>>0)/4294967296);
  const count=5000, positions=new Float32Array(count*3),orbits=new Float32Array(count*4);
  for(let i=0;i<count;i++)orbits.set([2.2+random(),random()*TAU,(random()*2-1)*14*DEG,random()*TAU],i*4);
  const geometry=new T.BufferGeometry();geometry.setAttribute('position',new T.BufferAttribute(positions,3));geometry.setAttribute('elements',new T.BufferAttribute(orbits,4));
  const material=new T.ShaderMaterial({uniforms:{days:{value:0},sun:{value:new T.Vector3()},observer:{value:new T.Vector3()},divisor:{value:1}},transparent:true,depthWrite:false,
    vertexShader:`attribute vec4 elements;uniform float days;uniform vec3 sun;uniform vec3 observer;uniform float divisor;void main(){float a=elements.x;float phase=elements.y+6.2831853*days/(365.25*pow(a,1.5));vec3 p=vec3(a*cos(phase),a*sin(phase)*sin(elements.z),-a*sin(phase)*cos(elements.z));float c=cos(elements.w),s=sin(elements.w);p=vec3(c*p.x+s*p.z,p.y,-s*p.x+c*p.z);p=(p*149597870.7+sun-observer)/divisor;gl_Position=projectionMatrix*modelViewMatrix*vec4(p,1.);gl_PointSize=2.4;}`,
    fragmentShader:`void main(){float d=length(gl_PointCoord-vec2(.5));if(d>.5)discard;gl_FragColor=vec4(.92,.73,.48,(1.-smoothstep(.1,.5,d))*.72);}`});
  const samples=new T.Points(geometry,material);samples.frustumCulled=false;samples.visible=false;scene.add(samples);
  const starGeo=new T.BufferGeometry(),starPositions=new Float32Array(180*3);
  for(let i=0;i<180;i++){const x=(random()*2-1)*.07,y=(random()*2-1)*.055;starPositions.set([x,y,-1],i*3);}
  starGeo.setAttribute('position',new T.BufferAttribute(starPositions,3));
  const stars=new T.Points(starGeo,new T.PointsMaterial({color:'#90a6c0',size:1.15,sizeAttenuation:false,transparent:true,opacity:.6,depthWrite:false}));stars.visible=false;scene.add(stars);
  return {
    hide(){samples.visible=stars.visible=false;},
    update(frame,camera){
      samples.visible=stars.visible=frame.id==='asteroid-belt';
      if(!samples.visible)return;
      material.uniforms.days.value=frame.days;material.uniforms.sun.value.copy(frame.positions.sun);
      material.uniforms.observer.value.copy(frame.observer.position);material.uniforms.divisor.value=frame.metrics.distanceKm;
      stars.quaternion.copy(camera.quaternion);stars.position.copy(frame.direction).multiplyScalar(1.8);stars.scale.setScalar(2);
      camera.far=Math.max(camera.far,5);camera.updateProjectionMatrix();
    },
  };
}

// Keep inactive observation imagery and its eight satellite maps out of the
// overview's request queue. The first observation frame creates this scene.
export function createObservation(renderer, maps) {
  let observation;
  return {
    render(state, width, height) {
      observation ??= createObservationScene(renderer, maps);
      return observation.render(state, width, height);
    },
  };
}

function createObservationScene(renderer, maps) {
  const scene = new T.Scene();
  scene.background = new T.Color('#04070d');
  const camera = new T.PerspectiveCamera(1, 1, 1e-6, 100);
  const earth = makeEarth(maps, 1, 112);
  const air = atmosphere(1);
  earth.group.add(air);
  const moon = makeMoon(maps[3], 1, 128, maps[4]);
  const plane = new T.PlaneGeometry(1, 1);
  const loader = new T.TextureLoader();
  const sun = makeSolarImage(null, plane);
  scene.add(earth.group, moon, sun);
  const archive = new T.Mesh(plane, new T.MeshBasicMaterial({ color: 0x000000, toneMapped: false }));
  archive.position.z = -1;
  scene.add(archive);
  const archiveSources = {'southern-ring': southernRing, 'cosmic-cliffs': cosmicCliffs};
  const archives = {};
  const solarBodies = createSolarObservationBodies();
  scene.add(...Object.values(solarBodies.objects));
  const objects = { earth: earth.group, moon, sun, ...solarBodies.objects };
  const fieldDecoration = makeFieldDecoration(scene);
  const fieldLabels = new Map(), fieldDots = new Map(), fieldLeaders = new Map();
  const dotCanvas = document.createElement('canvas');dotCanvas.width=dotCanvas.height=32;
  const dotContext=dotCanvas.getContext('2d');const dotGradient=dotContext.createRadialGradient(16,16,0,16,16,16);
  dotGradient.addColorStop(0,'#e6f7ff');dotGradient.addColorStop(.2,'#9bd8ef');dotGradient.addColorStop(1,'#4aa3e000');dotContext.fillStyle=dotGradient;dotContext.fillRect(0,0,32,32);
  const dotMap=new T.CanvasTexture(dotCanvas);
  for (const id of ['jupiter','io','europa','ganymede','callisto','saturn','titan','enceladus','ceres']) {
    const label = makeFieldLabel(OBSERVATION_TARGETS[id].title);
    label.visible = false;
    fieldLabels.set(id,label);scene.add(label);
    const dot=new T.Sprite(new T.SpriteMaterial({map:dotMap,transparent:true,depthTest:false,depthWrite:false,toneMapped:false}));
    dot.visible=false;dot.renderOrder=7;fieldDots.set(id,dot);scene.add(dot);
    const leader=new T.Line(new T.BufferGeometry().setFromPoints([new T.Vector3(),new T.Vector3()]),new T.LineBasicMaterial({color:'#6da6bf',transparent:true,opacity:.45,depthTest:false,depthWrite:false}));
    leader.visible=false;leader.frustumCulled=false;leader.renderOrder=6;fieldLeaders.set(id,leader);scene.add(leader);
  }
  const scenicSun = new T.Vector3();
  const orientation = new T.Matrix4();
  const greenwich = new T.Vector3(), north = new T.Vector3(), transverse = new T.Vector3();
  const eye = new T.Vector3();
  let lastArchive = '';

  function renderArchive(frame) {
    const source = OBSERVATION_TARGETS[frame.id];
    if (lastArchive !== frame.id) {
      archive.material.map = archives[frame.id] ??= texture(loader, archiveSources[frame.id]);
      archive.material.color.set(0xffffff);
      archive.material.needsUpdate = true;
      lastArchive = frame.id;
    }
    const width = 2 * Math.tan(source.imageFovDeg * DEG / 2);
    archive.scale.set(width, width / source.imageAspect, 1);
    camera.near = .01;
    camera.far = 2;
    camera.up.copy(worldNorth);
    camera.lookAt(0, 0, -1);
  }

  function renderBodies(frame, immersive) {
    const { positions, observer, direction, metrics } = frame;
    const divisor = metrics.distanceKm;
    let closest = 1;
    let furthest = 1;
    const halfField = Math.atan(Math.tan(frame.fov * DEG / 2) * Math.hypot(camera.aspect,1));
    for (const id of bodies) {
      const object = objects[id];
      const relative = positions[id].clone().sub(observer.position);
      const extent = OBSERVATION_TARGETS[id].radius * (id === 'saturn' ? 2.34 : id === 'uranus' ? 2.04 : 1);
      const inField = direction.angleTo(relative) < halfField + angularRadius(extent,relative.length());
      object.visible = id !== observer.id && inField;
      if (!object.visible) continue;
      object.position.copy(positions[id]).sub(observer.position).multiplyScalar(1 / divisor);
      const objectDistance = object.position.length();
      const radius = OBSERVATION_TARGETS[id].radius / divisor;
      closest = Math.min(closest, objectDistance - radius);
      furthest = Math.max(furthest, objectDistance + radius);
      if (id === 'sun') {
        sun.material.uniforms.map.value ??= texture(loader, sunDisc);
        const extent = 2 * Math.tan(angularRadius(radius, objectDistance)) * objectDistance / solarDiskFraction;
        object.scale.set(extent, extent, 1);
        object.lookAt(eye);
      } else {
        object.scale.setScalar(radius);
      }
    }
    solarBodies.update(frame);
    earth.group.rotation.set(0, TAU * frame.days * 1.0027379, 0);
    if (frame.ephemeris) {
      greenwich.fromArray(frame.ephemeris.earthGreenwich);
      north.fromArray(frame.ephemeris.earthNorth);
      transverse.crossVectors(greenwich, north);
      earth.group.quaternion.setFromRotationMatrix(orientation.makeBasis(greenwich, north, transverse));
    }
    moon.rotation.y = moonFaceAngle(positions.moon);
    scenicSun.copy(positions.sun).normalize();
    earth.surface.material.uniforms.lightDir.value.copy(scenicSun);
    air.material.uniforms.lightDir.value.copy(scenicSun);
    moon.material.uniforms.lightDir.value.copy(positions.sun).sub(positions.moon).normalize();
    camera.up.copy(worldNorth);
    if (Math.abs(direction.dot(worldNorth)) > .999) camera.up.set(0, 0, -1);
    camera.lookAt(direction);
    camera.near = Math.max(1e-10, closest * .1);
    camera.far = furthest * 1.3;
    camera.fov = frame.fov;
    camera.updateProjectionMatrix();
    camera.updateMatrixWorld(true);
    const selected = OBSERVATION_TARGETS[frame.id];
    fieldDecoration.update(frame, camera);
    const labelMembers = selected.members ?? [];
    const labelBounds = [];
    for (const [id,label] of fieldLabels) {
      const body = objects[id];
      const relative = positions[id].clone().sub(observer.position);
      const hiddenBy = nearestOccultation(observer,id,positions,relative.clone().normalize(),relative.length(),angularRadius(OBSERVATION_TARGETS[id].radius,relative.length()));
      label.visible = !immersive && labelMembers.includes(id) && body.visible && !hiddenBy?.total;
      const dot=fieldDots.get(id),leader=fieldLeaders.get(id);dot.visible=leader.visible=label.visible;
      if (!label.visible) continue;
      const screen = body.position.clone().project(camera);
      if (Math.abs(screen.x) > .9 || Math.abs(screen.y) > .86) {label.visible=dot.visible=leader.visible=false;continue;}
      const worldPerPixel = 2 * Math.tan(frame.fov * DEG / 2) * relative.length()/divisor / Math.max(1,frame.height);
      label.position.copy(body.position);
      const row = labelMembers.indexOf(id);
      const up = new T.Vector3(0,1,0).applyQuaternion(camera.quaternion);
      const right = new T.Vector3(1,0,0).applyQuaternion(camera.quaternion);
      const pixelRadius = OBSERVATION_TARGETS[id].radius/divisor/worldPerPixel;
      dot.visible = pixelRadius < 2;dot.position.copy(body.position);dot.scale.setScalar(6*worldPerPixel);
      const placement=observationLabelPlacement((screen.x+1)*frame.width/2,(1-screen.y)*frame.height/2,pixelRadius,row,frame.width,frame.height,labelBounds);
      label.position.addScaledVector(up,-placement.dy*worldPerPixel).addScaledVector(right,placement.dx*worldPerPixel);
      label.scale.set(110*worldPerPixel,28*worldPerPixel,1);
      const line=leader.geometry.attributes.position;
      line.setXYZ(0,body.position.x,body.position.y,body.position.z);
      line.setXYZ(1,label.position.x,label.position.y,label.position.z);line.needsUpdate=true;
    }
  }

  return {
    render(state, width, height) {
      camera.aspect = Math.max(1, width) / Math.max(1, height);
      const frame = observationFrame(state, camera.aspect);
      if (frame.id === 'earth') ensureMapDetail(maps, 'earth');
      else if (frame.id === 'moon') ensureMapDetail(maps, 'moon');
      frame.height = height;frame.width = width;
      archive.visible = frame.metrics.image;
      if (archive.visible) {
        for (const object of Object.values(objects)) object.visible = false;
        for (const label of fieldLabels.values()) label.visible = false;
        for (const dot of fieldDots.values()) dot.visible = false;
        for (const leader of fieldLeaders.values()) leader.visible = false;
        fieldDecoration.hide();
        renderArchive(frame);
      } else {
        renderBodies(frame, state.immersive);
      }
      camera.fov = frame.fov;
      camera.updateProjectionMatrix();
      renderer.render(scene, camera);
      return frame.metrics;
    },
  };
}
