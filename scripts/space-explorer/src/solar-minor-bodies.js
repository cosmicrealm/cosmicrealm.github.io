import * as T from 'three';
import {rng} from '../vendor/teardown/util.js';
import {DEG, SUN_DISTANCE, TAU, wrap} from './dynamics.js';
import {makeAsteroidBelt} from './asteroid-belt.js';

const dawnSource = 'https://science.nasa.gov/mission/dawn/faq/';
const cometSource = 'https://science.nasa.gov/solar-system/comets/facts/';
const jplHalley = 'https://ssd.jpl.nasa.gov/tools/sbdb_lookup.html#/?sstr=1P';
const jplHaleBopp = 'https://ssd.jpl.nasa.gov/tools/sbdb_lookup.html#/?sstr=C%2F1995%20O1';

export const SOLAR_MINOR_OBJECTS = [
  {
    id: 'asteroid-belt', name: '主小行星带', kind: 'belt', meanAu: 2.7,
    color: '#e7b88a', source: dawnSource,
    description: '主带在火星和木星之间，样本轨道的半长轴集中在 2.2–3.2 AU。演示放大了粒子，真实空间里小行星相隔很远。可点选谷神星与灶神星查看曙光号探测过的两个天体。',
  },
  {
    id: 'comet-halley', name: '哈雷彗星', kind: 'comet', meanAu: 17.9286350486,
    radiusKm: 6, periodDays: 27728.0460879, color: '#83ddf2', source: jplHalley, tailSource: cometSource,
    eccentricity: .9679359957, inclination: 162.1905300439, node: 59.0989472061,
    perihelionArgument: 112.2414314638, startingDays: -24, displayRadius: .074,
    description: '1P/Halley，约 76 年回到太阳附近一次。它在倾斜轨道上逆行，近日点约 0.57 AU，远日点约 35.3 AU。演示中的彗尾已放大。',
  },
  {
    id: 'comet-hale-bopp', name: '海尔–博普彗星', kind: 'comet', meanAu: 177.433383912,
    radiusKm: 30, periodDays: 863279.503487, color: '#f1ca9d', source: jplHaleBopp, tailSource: cometSource,
    eccentricity: .9949810028, inclination: 89.2875942474, node: 282.7334213962,
    perihelionArgument: 130.4146670659, startingDays: 53, displayRadius: .096,
    description: 'C/1995 O1，近日点约 0.89 AU，轨道几乎垂直于黄道面。这组轨道元素折算约 2,360 年一圈。演示中的彗尾已放大。',
  },
  {
    id: 'ceres', name: '谷神星', kind: 'dawn-body', meanAu: 2.77, radiusKm: 470, periodDays: 1682, spinDays: 9.074 / 24,
    color: '#d9dfeb', source: 'https://science.nasa.gov/mission/dawn/science/ceres/',
    eccentricity: .0797, inclination: 10.6, node: 80.2, perihelionArgument: 73.3, startingDays: -330, demoRadius: .076,
    description: '曙光号探访过的矮行星，也是小行星带里最大的天体。绕太阳一周约需 4.6 年。亮斑和撞击坑是教学渲染。',
  },
  {
    id: 'vesta', name: '灶神星', kind: 'dawn-body', meanAu: 2.36, radiusKm: 262.5, periodDays: 1326, spinDays: 5.34 / 24,
    color: '#edccae', source: 'https://science.nasa.gov/mission/dawn/science/vesta/',
    eccentricity: .0902, inclination: 7.14, node: 104, perihelionArgument: 151, startingDays: 284, demoRadius: .056,
    description: '曙光号曾绘制灶神星的表面地形。它绕太阳一周约需 3.6 年，南极附近有巨大的撞击盆地。表面为教学渲染。',
  },
];

// Simulated day zero places each comet near perihelion for the demonstration.
// JPL's osculating elements give the orbit shape and mean motion, not a long-term ephemeris.
export function cometEccentricAnomaly(object, days) {
  const mean = wrap(TAU * (days + object.startingDays) / object.periodDays + Math.PI, TAU) - Math.PI;
  let lower = -Math.PI;
  let upper = Math.PI;
  for (let i = 0; i < 40; i++) {
    const midpoint = (lower + upper) / 2;
    if (midpoint - object.eccentricity * Math.sin(midpoint) < mean) lower = midpoint;
    else upper = midpoint;
  }
  return (lower + upper) / 2;
}

export function cometOrbitPoint(object, anomaly, result = new T.Vector3()) {
  const a = object.meanAu;
  const e = object.eccentricity;
  const planeX = a * (Math.cos(anomaly) - e);
  const planeY = a * Math.sqrt(1 - e * e) * Math.sin(anomaly);
  const inclination = object.inclination * DEG;
  const node = object.node * DEG;
  const perihelion = object.perihelionArgument * DEG;
  const x = planeX * Math.cos(perihelion) - planeY * Math.sin(perihelion);
  const y = planeX * Math.sin(perihelion) + planeY * Math.cos(perihelion);
  return result.set(
    x * Math.cos(node) - y * Math.cos(inclination) * Math.sin(node),
    y * Math.sin(inclination),
    -(x * Math.sin(node) + y * Math.cos(inclination) * Math.cos(node)),
  );
}

function mappedPoint(point, mapRadius) {
  return point.multiplyScalar(mapRadius(point.length()) / point.length());
}

function cometTrace(object, mapRadius, illustrated) {
  const points = Array.from({length: 721}, (_, index) => {
    const point = cometOrbitPoint(object, TAU * index / 720);
    return illustrated ? mappedPoint(point, mapRadius) : point;
  });
  const trace = new T.Line(
    new T.BufferGeometry().setFromPoints(points),
    new T.LineDashedMaterial({color: object.color, transparent: true, opacity: .41, depthWrite: false,
      dashSize: illustrated ? .19 : .22, gapSize: illustrated ? .13 : .15}),
  );
  trace.computeLineDistances();
  return trace;
}

function makeNucleus(object) {
  const geometry = new T.IcosahedronGeometry(1, 4);
  const vertices = geometry.attributes.position;
  for (let i = 0; i < vertices.count; i++) {
    const x = vertices.getX(i), y = vertices.getY(i), z = vertices.getZ(i);
    const contour = 1 + .115 * Math.sin(8 * x + 5 * y) * Math.sin(6 * z - 9 * y)
      + .057 * Math.sin(19 * y + 13 * z) * Math.sin(11 * x);
    vertices.setXYZ(i, x * contour, y * contour * .82, z * contour * (object.id === 'comet-halley' ? .65 : .91));
  }
  geometry.computeVertexNormals();
  return new T.Mesh(geometry, new T.ShaderMaterial({
    uniforms: {solarDirection: {value: new T.Vector3(-1, 0, 0)}},
    vertexShader: `
      varying vec3 rock;
      varying vec3 outward;
      void main() {
        rock = position;
        outward = normalize(mat3(modelMatrix) * normal);
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.);
      }`,
    fragmentShader: `
      varying vec3 rock;
      varying vec3 outward;
      uniform vec3 solarDirection;
      void main() {
        float grain = sin(49. * rock.x + 17. * rock.z) * cos(64. * rock.y - 27. * rock.z);
        float strata = sin(9. * rock.x + 11. * rock.y) * cos(15. * rock.z);
        float sunlight = max(0., dot(normalize(outward), solarDirection));
        vec3 shade = vec3(.29, .26, .24) * (.26 + .74 * sunlight) * (.88 + .075 * grain + .22 * strata);
        gl_FragColor = vec4(shade, 1.);
        #include <colorspace_fragment>
      }`,
  }));
}

function makeTail(color, dust) {
  const geometry = new T.PlaneGeometry(1, 1, 28, 1);
  geometry.translate(.5, 0, 0);
  return new T.Mesh(geometry, new T.ShaderMaterial({
    uniforms: {
      tint: {value: new T.Color(color)}, activity: {value: 0},
      spread: {value: dust ? 1 : .54}, bend: {value: 0},
    },
    transparent: true, side: T.DoubleSide, depthWrite: false,
    vertexShader: `
      varying vec2 localUv;
      uniform float bend;
      void main() {
        localUv = uv;
        vec3 p = position;
        p.y += bend * p.x * p.x;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(p, 1.);
      }`,
    fragmentShader: `
      varying vec2 localUv;
      uniform vec3 tint;
      uniform float activity;
      uniform float spread;
      void main() {
        float stream = localUv.x;
        float off = (localUv.y - .5) * 2.;
        float width = (.20 + .77 * smoothstep(0., 1., stream)) * spread;
        float veil = exp(-3.3 * off * off / (width * width));
        float threads = .88 + .12 * cos(23. * off / width + 11. * stream) * cos(84. * off + 5. * stream);
        float falloff = (1. - smoothstep(.04, 1., stream)) * smoothstep(0., .06, stream);
        gl_FragColor = vec4(tint, veil * threads * falloff * activity);
        #include <colorspace_fragment>
      }`,
  }));
}

function makeComa() {
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = 64;
  const ctx = canvas.getContext('2d');
  const gradient = ctx.createRadialGradient(32, 32, 0, 32, 32, 32);
  gradient.addColorStop(0, '#e9fbffbd');
  gradient.addColorStop(.22, '#b4eefc96');
  gradient.addColorStop(.57, '#72cde625');
  gradient.addColorStop(1, '#78b8e500');
  ctx.fillStyle = gradient;
  ctx.fillRect(0, 0, 64, 64);
  const texture = new T.CanvasTexture(canvas);
  texture.colorSpace = T.SRGBColorSpace;
  return new T.Sprite(new T.SpriteMaterial({map: texture, transparent: true, depthWrite: false, toneMapped: false}));
}

function makeDawnBody(scene, mapRadius, object) {
  const group = new T.Group();
  const isCeres = object.id === 'ceres';
  const geometry = new T.SphereGeometry(1, 112, 76);
  const position = geometry.attributes.position;
  const crater = isCeres ? new T.Vector3(.45, .25, .86).normalize()
    : new T.Vector3(.18, -.96, .20).normalize();
  const random = rng(isCeres ? 660 : 440);
  const pocks = Array.from({length: 24}, () => {
    const angle = TAU * random();
    const vertical = 1 - 2 * random();
    const equator = Math.sqrt(1 - vertical * vertical);
    return new T.Vector4(equator * Math.cos(angle), vertical, equator * Math.sin(angle), .043 + random() ** 2 * .24);
  });
  for (let index = 0; index < position.count; index++) {
    const x = position.getX(index), y = position.getY(index), z = position.getZ(index);
    const nearCrater = x * crater.x + y * crater.y + z * crater.z;
    const rim = T.MathUtils.smoothstep(nearCrater, .69, .76) * (1 - T.MathUtils.smoothstep(nearCrater, .76, .83));
    const basin = T.MathUtils.smoothstep(nearCrater, .76, .99);
    const roughness = (isCeres ? .022 : .049) * Math.cos(7 * x - 8 * z) * Math.sin(7 * y + 4 * z);
    const surface = 1 + roughness + .018 * rim - basin * (isCeres ? .023 : .051);
    position.setXYZ(index, x * surface * (isCeres ? 1.015 : 1.09),
      y * surface * (isCeres ? .97 : .88), z * surface);
  }
  geometry.computeVertexNormals();
  const stone = new T.Mesh(geometry, new T.ShaderMaterial({
    uniforms: {
      sunlight: {value: new T.Vector3()}, rockColor: {value: new T.Color(isCeres ? '#8a888b' : '#8e8077')},
      crater: {value: crater}, pocks: {value: pocks}, brightSalt: {value: isCeres ? .77 : .23},
    },
    vertexShader: `
      varying vec3 face, slope;
      void main() {
        face = normalize(position);
        slope = mat3(modelMatrix) * normal;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.);
      }`,
    fragmentShader: `
      uniform vec3 sunlight, rockColor, crater;
      uniform float brightSalt;
      uniform vec4 pocks[24];
      varying vec3 face, slope;
      void main() {
        vec3 p = normalize(face);
        float primary = dot(p, crater);
        float terrain = .82;
        for (int i = 0; i < 24; i++) {
          vec4 pit = pocks[i];
          float r = sqrt(max(0., 2. * (1. - dot(p, pit.xyz)))) / pit.w;
          float floorWidth = .74 + .17 * sin(float(i) * 12.9);
          terrain -= .21 * (1. - smoothstep(floorWidth, 1., r));
          terrain += .12 * smoothstep(floorWidth, .99, r) * (1. - smoothstep(1., 1.14, r));
        }
        float cells = sin(p.x * 35. - p.y * 48. + sin(p.z * 57.)) * cos(p.z * 41. + p.y * 39.);
        float scratches = sin(p.x * 130. + p.z * 112. + 3. * cells) * cos(p.y * 138. - p.z * 136.);
        terrain += .08 * sin(p.z * 16. + p.x * 19. + .45 * cells) + .03 * scratches;
        float craterRim = smoothstep(.73, .77, primary) * (1. - smoothstep(.8, .86, primary));
        float floorDeposit = smoothstep(.967, .993, primary) * (.54 + .46 * cells);
        vec3 ground = rockColor * (terrain + .15 * craterRim + .13 * brightSalt)
          + vec3(.61, .65, .73) * floorDeposit * brightSalt;
        float direct = max(0., dot(normalize(slope), sunlight));
        gl_FragColor = vec4(ground * (.205 + .94 * direct), 1.);
        #include <colorspace_fragment>
      }`,
  }));
  group.add(stone);
  const realTrace = cometTrace(object, mapRadius, false);
  const demoTrace = cometTrace(object, mapRadius, true);
  scene.add(realTrace, demoTrace, group);
  return {object, group, stone, realTrace, demoTrace, radius: 1};
}

export function createMinorBodies(scene, mapRadius) {
  const sample = new T.Vector3();
  const earlier = new T.Vector3();
  const outward = new T.Vector3();
  const sideways = new T.Vector3();
  const back = new T.Vector3();
  const trail = new T.Vector3();
  const quadRotation = new T.Matrix4();
  const rayToCamera = new T.Vector3();

  const belt = makeAsteroidBelt(scene, mapRadius, SOLAR_MINOR_OBJECTS[0]);
  const dawnBodies = SOLAR_MINOR_OBJECTS.filter(({kind}) => kind === 'dawn-body')
    .map(object => makeDawnBody(scene, mapRadius, object));
  const comets = SOLAR_MINOR_OBJECTS.filter((object) => object.kind === 'comet').map((object) => {
    const group = new T.Group();
    const nucleus = makeNucleus(object);
    group.add(nucleus);
    const realTrace = cometTrace(object, mapRadius, false);
    const demoTrace = cometTrace(object, mapRadius, true);
    const ion = makeTail('#8ed9ff', false);
    const dust = makeTail('#ffe1b0', true);
    const coma = makeComa();
    scene.add(realTrace, demoTrace, group, dust, ion, coma);
    return {object, group, nucleus, realTrace, demoTrace, ion, dust, coma, radius: 1, activity: 0, frameSpan: 1};
  });

  return {
    bodies: [belt, ...comets, ...dawnBodies],
    update(days, trueScale, pixelRatio, selection, showOrbits) {
      belt.update(days, trueScale, pixelRatio, selection);
      const showDawn = selection === belt.object.id || dawnBodies.some(({object}) => object.id === selection);
      for (const body of dawnBodies) {
        const {object, group, stone, realTrace, demoTrace} = body;
        const anomaly = cometEccentricAnomaly(object, days);
        cometOrbitPoint(object, anomaly, group.position);
        if (!trueScale) mappedPoint(group.position, mapRadius);
        body.radius = trueScale ? object.radiusKm / SUN_DISTANCE : object.demoRadius;
        group.scale.setScalar(body.radius);
        group.visible = showDawn;
        stone.rotation.y = TAU * wrap(days, object.spinDays) / object.spinDays + .68;
        stone.material.uniforms.sunlight.value.copy(group.position).negate().normalize();
        realTrace.visible = showDawn && showOrbits && trueScale;
        demoTrace.visible = showDawn && showOrbits && !trueScale;
        realTrace.material.opacity = demoTrace.material.opacity = selection === object.id ? .24 : .37;
      }
      for (const comet of comets) {
        const {object, group, nucleus, realTrace, demoTrace, ion, dust, coma} = comet;
        const anomaly = cometEccentricAnomaly(object, days);
        cometOrbitPoint(object, anomaly, sample);
        const distance = sample.length();
        comet.activity = 1 - T.MathUtils.smoothstep(distance, .85, 4.8);
        comet.radius = trueScale ? object.radiusKm / SUN_DISTANCE : object.displayRadius;
        comet.frameSpan = trueScale ? comet.radius * 4.1 : 1.28 + comet.activity * 2.85;
        group.position.copy(sample);
        if (!trueScale) mappedPoint(group.position, mapRadius);
        nucleus.material.uniforms.solarDirection.value.copy(group.position).negate().normalize();
        nucleus.rotation.set(.37, .19 + (days % 9) * .32, .22);
        group.scale.setScalar(comet.radius);
        const show = selection !== 'sun';
        comet.markerVisible = show;
        group.visible = show;
        realTrace.visible = show && showOrbits && trueScale;
        demoTrace.visible = show && showOrbits && !trueScale;
        const opacity = selection === object.id ? .73 : .33;
        realTrace.material.opacity = demoTrace.material.opacity = opacity;

        const tailVisible = show && !trueScale && comet.activity > .012;
        ion.visible = dust.visible = coma.visible = tailVisible;
        if (!tailVisible) continue;
        ion.position.copy(group.position);
        dust.position.copy(group.position);
        coma.position.copy(group.position);
        const length = .35 + 1.55 * comet.activity;
        ion.scale.set(length, .17 + .15 * comet.activity, 1);
        dust.scale.set(length * .77, .28 + .40 * comet.activity, 1);
        ion.material.uniforms.activity.value = .61 * comet.activity;
        dust.material.uniforms.activity.value = .39 * comet.activity;
        coma.material.opacity = .83 * comet.activity;
        coma.scale.setScalar(.26 + .25 * comet.activity);
      }
    },
    updateTails(days, camera) {
      for (const comet of comets) {
        const {object, group, ion, dust} = comet;
        if (!ion.visible) continue;
        outward.copy(group.position).normalize();
        camera.getWorldDirection(rayToCamera).negate();
        sideways.crossVectors(rayToCamera, outward);
        if (sideways.lengthSq() < 1e-8) sideways.crossVectors(camera.up, outward);
        sideways.normalize();
        back.crossVectors(outward, sideways).normalize();
        quadRotation.makeBasis(outward, sideways, back);
        ion.quaternion.setFromRotationMatrix(quadRotation);
        dust.quaternion.copy(ion.quaternion);
        const previous = cometEccentricAnomaly(object, days - 1);
        const current = cometEccentricAnomaly(object, days);
        cometOrbitPoint(object, previous, earlier);
        cometOrbitPoint(object, current, sample);
        trail.copy(earlier).sub(sample).normalize();
        dust.material.uniforms.bend.value = trail.dot(sideways) * .45;
      }
    },
  };
}
