import * as T from 'three';
import {
  DEG, EARTH_RADIUS, HALO_PERIOD, HUBBLE_ALTITUDE, HUBBLE_PERIOD, L2_DISTANCE, MOON_DISTANCE,
  MOON_PERIOD, MOON_RADIUS, SUN_DISTANCE, WEBB_WIDTH, hubbleAt, moonAt, webbAt,
} from './dynamics.js';
import {GIANT_MOON_TARGETS, moonPositionKm} from './giant-moon-data.js';

export const SOLAR_COMPANION_MARKERS = [
  {id: 'overview-moon', name: '月球', color: '#c7e1fc', focus: 'earth-moon'},
  {id: 'overview-hubble', name: '哈勃 · 近地', color: '#a0b6ff', focus: 'hubble-orbit'},
  {id: 'overview-webb', name: '韦布 · L2', color: '#ffda90', focus: 'l2'},
  {id: 'overview-jovian', name: '木星卫星', color: '#f5c68f', focus: 'moons-jupiter'},
  {id: 'overview-saturnian', name: '土星卫星', color: '#eed6a0', focus: 'moons-saturn'},
];

const guides = [
  {id: 'overview-moon', period: MOON_PERIOD, at: days => moonAt(days, false),
    distanceKm: MOON_DISTANCE, radiusKm: MOON_RADIUS, illustratedDistance: .72, illustratedRadius: .053},
  {id: 'overview-hubble', period: HUBBLE_PERIOD, at: days => hubbleAt(days, false),
    distanceKm: EARTH_RADIUS + HUBBLE_ALTITUDE, radiusKm: .0066, illustratedDistance: .35, illustratedRadius: .048},
  {id: 'overview-webb', period: HALO_PERIOD, at: webbAt,
    distanceKm: L2_DISTANCE, radiusKm: WEBB_WIDTH / 2000, illustratedDistance: 1.48, illustratedRadius: .058},
];
const sideAnchors = new Map(SOLAR_COMPANION_MARKERS.map(marker => [marker.id, marker]));
const satelliteExtents = {
  io: .85, europa: 1.02, ganymede: 1.22, callisto: 1.47,
  enceladus: .98, rhea: 1.28, titan: 1.55,
};

function orbitGuide(at, period, color, opacity) {
  const positions = Array.from({length: 128}, (_, step) => new T.Vector3(...at(period * step / 128)));
  const geometry = new T.BufferGeometry().setFromPoints(positions);
  const material = new T.LineBasicMaterial({color, transparent: true, opacity, depthWrite: false});
  return new T.LineLoop(geometry, material);
}

function labelWidth(name) {
  return Array.from(name, char => char.charCodeAt(0) > 255 ? 11 : 6.5)
    .reduce((width, characterWidth) => width + characterWidth, 14);
}

function labelBounds(marker, offset, width, height) {
  const size = labelWidth(marker.name);
  const x = T.MathUtils.clamp(marker.x + offset[0], 4, width - size - 4);
  const y = T.MathUtils.clamp(marker.y + offset[1], 5, height - 24);
  return {x, y, width: size, height: 23};
}

function overlap(a, b) {
  return Math.max(0, Math.min(a.x + a.width + 3, b.x + b.width) - Math.max(a.x - 3, b.x))
    * Math.max(0, Math.min(a.y + a.height + 3, b.y + b.height) - Math.max(a.y - 3, b.y));
}

function placeLabel(marker, obstacles, width, height, retained) {
  const size = labelWidth(marker.name);
  const left = -size - 8;
  const horizontal = [8, left, -size / 2, 27, left - 19, 54, left - 46];
  const vertical = [-28, 9, -51, 33, -75, 57, -98, 80];
  const candidates = vertical.flatMap(y => horizontal.map(x => [x, y]));
  if (retained) candidates.unshift(retained);
  let chosen;
  let smallest = Infinity;
  for (const offset of candidates) {
    const rect = labelBounds(marker, offset, width, height);
    const offsetX = rect.x - marker.x;
    const offsetY = rect.y - marker.y;
    const edge = Math.max(0, 52 - rect.y) + Math.max(0, rect.y + rect.height - (height - 54));
    const conflict = obstacles.reduce((cost, other) => cost + overlap(rect, other), 0);
    const shift = Math.hypot(offsetX + size / 2, offsetY + 9);
    const retention = retained ? Math.hypot(offsetX - retained[0], offsetY - retained[1]) * .18 : 0;
    const score = conflict * 2 + shift * .85 + edge * 13 + retention;
    if (score >= smallest) continue;
    smallest = score;
    chosen = {rect, offset: [offsetX, offsetY]};
  }
  obstacles.push(chosen.rect);
  return chosen.offset;
}

export function createSolarCompanions(scene) {
  const sphere = new T.SphereGeometry(1, 14, 10);
  const groups = {earth: new T.Group(), jupiter: new T.Group(), saturn: new T.Group()};
  scene.add(...Object.values(groups));
  groups.jupiter.rotation.z = 3.1 * DEG;
  groups.saturn.rotation.z = 26.7 * DEG;
  const halo = new T.Group();
  groups.earth.add(halo);
  const earthLine = new T.Line(new T.BufferGeometry().setFromPoints([
    new T.Vector3(.26, 0, 0), new T.Vector3(1.48, 0, 0),
  ]), new T.LineDashedMaterial({
    color: '#ffe2ad', dashSize: .075, gapSize: .045, transparent: true, opacity: .58, depthWrite: false,
  }));
  earthLine.computeLineDistances();
  halo.add(earthLine);

  function build(data, group, color, opacity) {
    const point = new T.Mesh(sphere, new T.MeshBasicMaterial({color, toneMapped: false}));
    const line = orbitGuide(data.at, data.period, color, opacity);
    group.add(point, line);
    return {...data, point, line};
  }

  const earthTargets = guides.map(guide => build(guide, guide.id === 'overview-webb' ? halo : groups.earth,
    sideAnchors.get(guide.id).color, guide.id === 'overview-webb' ? .63 : .48));
  const giantTargets = GIANT_MOON_TARGETS.filter(target => target.parent && satelliteExtents[target.id])
    .map(target => build({
      id: target.id,
      period: target.periodDays,
      at: days => moonPositionKm(target, days),
      distanceKm: target.axisKm,
      radiusKm: target.radiusKm,
      illustratedDistance: satelliteExtents[target.id],
      illustratedRadius: target.id === 'titan' || target.id === 'ganymede' ? .062 : .045,
    }, groups[target.parent], target.color, target.id === 'titan' || target.id === 'ganymede' ? .50 : .33));
  const groupsByTarget = {
    'overview-moon': 'earth', 'overview-hubble': 'earth', 'overview-webb': 'earth',
    'overview-jovian': 'jupiter', 'overview-saturnian': 'saturn',
  };
  const byId = new Map([...earthTargets, ...giantTargets].map(target => [target.id, target]));
  const items = [...earthTargets, ...giantTargets];
  const sourcesByMarker = {
    'overview-moon': byId.get('overview-moon'), 'overview-hubble': byId.get('overview-hubble'),
    'overview-webb': byId.get('overview-webb'), 'overview-jovian': byId.get('callisto'),
    'overview-saturnian': byId.get('titan'),
  };
  const anchor = new T.Vector3();
  const retained = new Map();
  let currentScale = false;
  let currentFocus = 'all';
  let currentPositions = null;

  function update({days = 0, trueScale, focus, earth, jupiter, saturn, livePositions = null}) {
    if (currentScale !== trueScale || currentFocus !== focus || Boolean(currentPositions) !== Boolean(livePositions)) retained.clear();
    currentScale = trueScale;
    currentFocus = focus;
    currentPositions = livePositions;
    for (const [id, center] of Object.entries({earth, jupiter, saturn})) {
      groups[id].visible = focus === 'all' || focus === id;
      groups[id].position.copy(center);
    }
    halo.rotation.y = Math.atan2(-earth.z, earth.x);
    earthLine.visible = !trueScale;
    for (const item of items) {
      const factor = trueScale ? 1 / SUN_DISTANCE : item.illustratedDistance / item.distanceKm;
      item.line.scale.setScalar(factor);
      const trackedPosition = livePositions?.[item.id];
      item.point.position.fromArray(trackedPosition ?? item.at(days)).multiplyScalar(factor);
      if (trackedPosition && item.id === 'overview-webb') {
        item.point.position.applyAxisAngle(T.Object3D.DEFAULT_UP, -halo.rotation.y);
      }
      item.point.scale.setScalar(trueScale ? item.radiusKm / SUN_DISTANCE : item.illustratedRadius);
    }
  }

  function project(point, camera, width, height) {
    point.getWorldPosition(anchor).project(camera);
    return {
      x: (1 + anchor.x) * width / 2, y: (1 - anchor.y) * height / 2,
      visible: Math.abs(anchor.x) < .97 && Math.abs(anchor.y) < .89 && Math.abs(anchor.z) <= 1,
    };
  }

  function markers(camera, width, height, existing = []) {
    const worldPerPixel = (camera.right - camera.left) / (width * camera.zoom);
    for (const item of items) {
      item.line.visible = !currentPositions?.[item.id]
        && (!currentScale || item.distanceKm / SUN_DISTANCE >= worldPerPixel * 4);
      if (!currentScale) item.point.scale.setScalar(Math.max(item.illustratedRadius, worldPerPixel * 1.75));
    }
    const obstacles = existing.filter(marker => marker.visible).flatMap(marker => [
      labelBounds(marker, marker.offset ?? [9, -22], width, height),
      {x: marker.x - 5, y: marker.y - 5, width: 10, height: 10},
    ]);
    return SOLAR_COMPANION_MARKERS.map(({id, name, color}) => {
      const source = sourcesByMarker[id];
      const group = groups[groupsByTarget[id]];
      const point = project(source.point, camera, width, height);
      const center = project(group, camera, width, height);
      const resolved = Math.hypot(point.x - center.x, point.y - center.y) >= (id === 'overview-hubble' ? 7 : 11);
      const visible = group.visible && point.visible && (!currentScale || resolved);
      const fallbackName = id === 'overview-webb' ? '韦布 · L2 示意' : id === 'overview-hubble' ? '哈勃 · 示意' : name;
      const marker = {id, name: currentPositions && !currentPositions[id] ? fallbackName : name, color, ...point, visible};
      if (visible) {
        marker.offset = placeLabel(marker, obstacles, width, height, retained.get(id));
        retained.set(id, marker.offset);
      }
      return marker;
    });
  }

  return {update, markers};
}
