import * as T from 'three';
import {DEG, TAU} from './dynamics.js';

export const ECLIPTIC_REFERENCE = 'https://science.nasa.gov/learn/basics-of-space-flight/chapter2-2/';
export const PLANET_ORBIT_REFERENCE = 'https://ssd.jpl.nasa.gov/planets/approx_pos.html';

// JPL mean ecliptic of J2000, table 1. Orbit radii and circular teaching periods
// remain in solar-system.js. Earth's orbital plane defines the reference.
export const PLANET_ORBIT_PLANES = {
  mercury: {inclination: 7.00498, ascendingNode: 48.33077},
  venus: {inclination: 3.39468, ascendingNode: 76.67984},
  earth: {inclination: 0, ascendingNode: 0},
  mars: {inclination: 1.84969, ascendingNode: 49.55954},
  jupiter: {inclination: 1.30440, ascendingNode: 100.47391},
  saturn: {inclination: 2.48599, ascendingNode: 113.66242},
  uranus: {inclination: .77264, ascendingNode: 74.01693},
  neptune: {inclination: 1.77004, ascendingNode: 131.78423},
};

const vertical = new T.Vector3(0, 1, 0);
const vernal = new T.Vector3(1, 0, 0);
const mercuryNode = PLANET_ORBIT_PLANES.mercury.ascendingNode * DEG;
const edgeLongitude = mercuryNode - 13 * DEG;

export const ECLIPTIC_CAMERAS = {
  oblique: new T.Vector3(.29, 1.35, 1.81).normalize(),
  edge: new T.Vector3(Math.cos(edgeLongitude), .067, -Math.sin(edgeLongitude)).normalize(),
  pole: new T.Vector3(0, 1, .0002).normalize(),
};

export function orbitalPlaneRotation(id) {
  const {inclination, ascendingNode} = PLANET_ORBIT_PLANES[id] ?? PLANET_ORBIT_PLANES.earth;
  const node = ascendingNode * DEG;
  return new T.Quaternion().setFromAxisAngle(vertical, node)
    .multiply(new T.Quaternion().setFromAxisAngle(vernal, inclination * DEG))
    .multiply(new T.Quaternion().setFromAxisAngle(vertical, -node));
}

function circularPoints(radius) {
  return Array.from({length: 192}, (_, index) => {
    const angle = index / 192 * TAU;
    return new T.Vector3(radius * Math.cos(angle), 0, -radius * Math.sin(angle));
  });
}

export function createEclipticGuide(scene) {
  const group = new T.Group();
  group.visible = false;
  scene.add(group);

  const plane = new T.Mesh(
    new T.CircleGeometry(1, 160).rotateX(-Math.PI / 2),
    new T.MeshBasicMaterial({color: '#245671', opacity: .20, transparent: true,
      side: T.DoubleSide, depthWrite: false, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1}),
  );
  plane.renderOrder = -2;
  group.add(plane);

  const outer = new T.LineLoop(
    new T.BufferGeometry().setFromPoints(circularPoints(1)),
    new T.LineBasicMaterial({color: '#8ac9ea', transparent: true, opacity: .61, depthWrite: false}),
  );
  outer.renderOrder = -1;
  group.add(outer);

  const grid = [];
  for (let index = 0; index < 12; index++) {
    const angle = index / 12 * TAU;
    grid.push(new T.Vector3(), new T.Vector3(Math.cos(angle), 0, -Math.sin(angle)));
  }
  for (const radius of [.25, .50, .75]) {
    const ring = circularPoints(radius);
    ring.forEach((point, index) => grid.push(point, ring[(index + 1) % ring.length]));
  }
  const gridLines = new T.LineSegments(new T.BufferGeometry().setFromPoints(grid),
    new T.LineBasicMaterial({color: '#78bddb', transparent: true, opacity: .18, depthWrite: false}));
  gridLines.renderOrder = -1;
  group.add(gridLines);

  const pole = new T.ArrowHelper(vertical, new T.Vector3(), .52, '#a6e2f8', .033, .015);
  group.add(pole);

  const mercuryRotation = orbitalPlaneRotation('mercury');
  const screen = new T.Vector3();
  const markers = [
    {id: 'ecliptic-plane', name: '黄道面 · 地球公转平面', color: '#9ad8f5', offset: [-141, 10], point: new T.Vector3()},
    {id: 'ecliptic-pole', name: '黄道北极方向', color: '#b6e9ff', offset: [8, -23], point: new T.Vector3()},
    {id: 'ecliptic-mercury', name: '水星轨道 · 倾角 7.0°', color: '#ffd38f', offset: [10, -31], point: new T.Vector3()},
  ];

  return {
    update(enabled, mode, radius, mercuryRadius) {
      group.visible = enabled;
      if (!enabled) return;
      group.scale.setScalar(radius);
      pole.visible = mode !== 'pole';
      pole.setLength(mode === 'edge' ? .43 : .53, .037, .020);
      markers[1].point.set(0, radius * (mode === 'edge' ? .43 : .53), 0);
      const mercuryPeak = mercuryNode + Math.PI / 2;
      markers[2].point.set(Math.cos(mercuryPeak), 0, -Math.sin(mercuryPeak))
        .applyQuaternion(mercuryRotation).multiplyScalar(mercuryRadius);
    },
    project(camera, width, height, mode) {
      if (!group.visible) return [];
      const radius = group.scale.x;
      const planeAt = markers[0].point;
      planeAt.setFromMatrixColumn(camera.matrixWorld, 0).setY(0).normalize().multiplyScalar(-.70 * radius);
      if (mode !== 'edge') planeAt.z += radius * .22;
      return markers.map(({point, ...info}, index) => {
        screen.copy(point).project(camera);
        return {
          ...info,
          x: (1 + screen.x) * width / 2,
          y: (1 - screen.y) * height / 2,
          visible: (index === 0 || index === 1 && pole.visible || index === 2 && mode === 'edge')
            && Math.abs(screen.x) < .95 && Math.abs(screen.y) < .88 && Math.abs(screen.z) <= 1,
        };
      });
    },
  };
}
