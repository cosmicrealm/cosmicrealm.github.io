import {loadPlanetDetail, planetMaterial} from './planet-lighting.js';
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
  enceladus: 1.27, rhea: 1.39, titan: 1.55,
};

function orbitGuide(at, period, color, opacity) {
  const positions = Array.from({length: 128}, (_, step) => new T.Vector3(...at(period * step / 128)));
  const geometry = new T.BufferGeometry().setFromPoints(positions);
  const material = new T.LineBasicMaterial({color, transparent: true, opacity, depthWrite: false});
  return new T.LineLoop(geometry, material);
}

export function createSolarCompanions(scene, moonMap) {
  const sphere = new T.SphereGeometry(1, 28, 18);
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
    const satellite = data.id === 'overview-moon' || Object.hasOwn(satelliteExtents, data.id);
    const material = satellite
      ? planetMaterial(data.id, data.id === 'overview-moon' ? moonMap : null, new T.Vector3(), color)
      : new T.MeshBasicMaterial({color, toneMapped: false});
    const point = new T.Mesh(sphere, material);
    const line = orbitGuide(data.at, data.period, color, opacity);
    group.add(point, line);
    return {...data, point, line, opacity, satellite};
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
  let currentScale = false;
  let lastFocus;
  let currentPositions = null;

  function update({days = 0, trueScale, focus, earth, jupiter, saturn, livePositions = null}) {
    currentScale = trueScale;
    currentPositions = livePositions;
    for (const [id, center] of Object.entries({earth, jupiter, saturn})) {
      groups[id].visible = focus === 'all' || focus === id;
      groups[id].position.copy(center);
    }
    halo.rotation.y = Math.atan2(-earth.z, earth.x);
    for (const item of items) {
      const factor = trueScale ? 1 / SUN_DISTANCE : item.illustratedDistance / item.distanceKm;
      item.line.scale.setScalar(factor);
      if (item.satellite) {
        const {parent, material} = item.point;
        material.uniforms.solarDirection.value.copy(parent.position).negate().normalize();
        if (lastFocus !== focus && parent === groups[focus]) loadPlanetDetail(item.id, material);
        item.line.material.opacity = item.opacity * (focus === 'all' ? .94 : .52);
      }
      const trackedPosition = livePositions?.[item.id];
      item.point.position.fromArray(trackedPosition ?? item.at(days)).multiplyScalar(factor);
      if (trackedPosition && item.id === 'overview-webb') {
        item.point.position.applyAxisAngle(T.Object3D.DEFAULT_UP, -halo.rotation.y);
      }
      if (item.satellite) item.point.rotation.y = Math.atan2(item.point.position.x, item.point.position.z) + Math.PI;
      item.point.scale.setScalar(trueScale ? item.radiusKm / SUN_DISTANCE : item.illustratedRadius);
    }
    lastFocus = focus;
  }

  function project(point, camera, width, height) {
    point.getWorldPosition(anchor).project(camera);
    return {
      x: (1 + anchor.x) * width / 2, y: (1 - anchor.y) * height / 2,
      visible: Math.abs(anchor.x) < .97 && Math.abs(anchor.y) < .89 && Math.abs(anchor.z) <= 1,
    };
  }

  function markers(camera, width, height, guides) {
    earthLine.visible = guides && !currentScale;
    const worldPerPixel = (camera.right - camera.left) / (width * camera.zoom);
    for (const item of items) {
      item.line.visible = guides && !currentPositions?.[item.id]
        && (!currentScale || item.distanceKm / SUN_DISTANCE >= worldPerPixel * 4);
      if (!currentScale) item.point.scale.setScalar(Math.max(item.illustratedRadius, worldPerPixel * 1.75));
    }
    return SOLAR_COMPANION_MARKERS.map(({id, name, color}) => {
      const source = sourcesByMarker[id];
      const group = groups[groupsByTarget[id]];
      const point = project(source.point, camera, width, height);
      const center = project(group, camera, width, height);
      const resolved = Math.hypot(point.x - center.x, point.y - center.y) >= (id === 'overview-hubble' ? 7 : 11);
      const visible = group.visible && point.visible && (!currentScale || resolved);
      const fallbackName = id === 'overview-webb' ? '韦布 · L2 示意' : id === 'overview-hubble' ? '哈勃 · 示意' : name;
      return {id, name: currentPositions && !currentPositions[id] ? fallbackName : name, color, ...point, visible,
        radiusPx:source.point.scale.x / worldPerPixel};
    });
  }

  return {update, markers};
}
