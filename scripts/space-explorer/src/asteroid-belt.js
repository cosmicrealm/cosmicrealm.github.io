import * as T from 'three';
import {rng} from '../vendor/teardown/util.js';
import {EARTH_YEAR, TAU} from './dynamics.js';

const innerAu = 2.2;
const outerAu = 3.2;
const gaps = [[2.50, .021], [2.82, .018], [2.96, .012]];

function beltRadius(random) {
  for (;;) {
    const radius = T.MathUtils.lerp(innerAu, outerAu, (random() * 1.4 + random() * .6) * .5);
    if (!gaps.some(([center, halfWidth]) => Math.abs(center - radius) < halfWidth)) return radius;
  }
}

function sampleCloud(mapRadius) {
  const random = rng(56171);
  const count = 11240;
  const axes = new Float32Array(count * 2);
  const orbits = new Float32Array(count * 4);
  const particles = new Float32Array(count * 3);
  for (let index = 0; index < count; index++) {
    const radius = beltRadius(random);
    const inclination = random() ** 1.8 * .193;
    const darkCarbon = random() < .54 + .35 * (radius - innerAu);
    axes.set([radius, mapRadius(radius)], 2 * index);
    orbits.set([TAU * random(), inclination, TAU * random(), .003 + .085 * random() ** 1.8], 4 * index);
    const grit = random();
    const size = .6 + 1.45 * grit ** 2 + (index % 37 === 0 ? 1.25 : 0);
    particles.set([size, darkCarbon ? .19 * random() : .64 + .36 * random(), grit], 3 * index);
  }

  const points = new T.BufferGeometry();
  points.setAttribute('position', new T.BufferAttribute(new Float32Array(count * 3), 3));
  points.setAttribute('axes', new T.BufferAttribute(axes, 2));
  points.setAttribute('orbit', new T.BufferAttribute(orbits, 4));
  points.setAttribute('particle', new T.BufferAttribute(particles, 3));
  return points;
}

function makeBand(minDemo, maxDemo) {
  const geometry = new T.RingGeometry(1, 2, 256, 1);
  geometry.rotateX(-Math.PI / 2);
  return new T.Mesh(geometry, new T.ShaderMaterial({
    uniforms: {
      bounds: {value: new T.Vector2(innerAu, outerAu)},
      display: {value: new T.Vector2(minDemo, maxDemo)},
      illustrated: {value: 0}, emphasis: {value: .085},
    },
    side: T.DoubleSide,
    transparent: true,
    depthWrite: false,
    vertexShader: `
      uniform vec2 bounds, display;
      uniform float illustrated;
      varying float radial;
      varying vec2 circlePoint;
      void main() {
        radial = length(position.xz) - 1.;
        circlePoint = normalize(position.xz);
        vec2 radiusRange = mix(bounds, display, illustrated);
        vec3 point = vec3(circlePoint.x, 0., circlePoint.y) * mix(radiusRange.x, radiusRange.y, radial);
        gl_Position = projectionMatrix * modelViewMatrix * vec4(point, 1.);
      }`,
    fragmentShader: `
      uniform float emphasis;
      varying float radial;
      varying vec2 circlePoint;
      void main() {
        float feather = smoothstep(0., .23, radial) * (1. - smoothstep(.77, 1., radial));
        float gaps = smoothstep(.007, .07, abs(radial - .30))
          * smoothstep(.009, .065, abs(radial - .62))
          * smoothstep(.007, .055, abs(radial - .76));
        float variation = .61 + .22 * sin(radial * 49. + circlePoint.x * 2.)
          + .17 * cos(radial * 106. + circlePoint.y * 1.5);
        vec3 hue = mix(vec3(.23, .16, .105), vec3(.17, .208, .28), radial);
        gl_FragColor = vec4(hue, emphasis * feather * gaps * (.64 + .36 * variation));
        #include <colorspace_fragment>
      }`,
  }));
}

export function makeAsteroidBelt(scene, mapRadius, object) {
  const geometry = sampleCloud(mapRadius);
  const grains = new T.Points(geometry, new T.ShaderMaterial({
    uniforms: {days: {value: 0}, illustrated: {value: 0}, dpr: {value: 1}, emphasis: {value: 0}},
    vertexShader: `
      uniform float days, illustrated, dpr, emphasis;
      attribute vec2 axes;
      attribute vec4 orbit;
      attribute vec3 particle;
      varying vec3 style;
      void main() {
        float mean = mod(orbit.x + days * ${(TAU / EARTH_YEAR).toFixed(10)} / pow(axes.x, 1.5), 6.28318531);
        float e = orbit.w;
        float anomaly = mean + e * sin(mean);
        anomaly -= (anomaly - e * sin(anomaly) - mean) / (1. - e * cos(anomaly));
        float x = cos(anomaly) - e;
        float transverse = sin(anomaly) * sqrt(1. - e * e);
        float y = transverse * cos(orbit.y);
        float node = orbit.z;
        float radius = mix(axes.x, axes.y, illustrated);
        vec3 point = radius * vec3(x * cos(node) - y * sin(node), transverse * sin(orbit.y), -x * sin(node) - y * cos(node));
        gl_Position = projectionMatrix * modelViewMatrix * vec4(point, 1.);
        gl_PointSize = particle.x * dpr * mix(1.15, 1.85, emphasis);
        style = particle;
      }`,
    fragmentShader: `
      uniform float emphasis;
      varying vec3 style;
      void main() {
        vec2 point = (gl_PointCoord - vec2(.5)) * 2.;
        float shape = 1. - smoothstep(.18, 1., length(point * vec2(1., 1.07)));
        float lit = clamp(.83 - dot(point, vec2(.51, .38)), .18, 1.2);
        vec3 rock = mix(vec3(.35, .46, .66), vec3(1., .65, .33), style.y);
        float energy = (.18 + .51 * style.z) * (.74 + .26 * style.y);
        gl_FragColor = vec4(rock * lit, shape * energy * mix(.78, 1., emphasis));
        #include <colorspace_fragment>
      }`,
    transparent: true, depthWrite: false,
  }));
  grains.frustumCulled = false;
  const band = makeBand(mapRadius(innerAu), mapRadius(outerAu));
  band.frustumCulled = false;
  const group = new T.Group();
  group.add(band, grains);
  scene.add(group);
  return {
    object, group, focusPosition: new T.Vector3(), markerPosition: new T.Vector3(),
    update(days, trueScale, pixelRatio, selection) {
      const selected = selection === object.id;
      const mode = trueScale ? 0 : 1;
      grains.material.uniforms.days.value = days;
      grains.material.uniforms.illustrated.value = mode;
      grains.material.uniforms.dpr.value = pixelRatio;
      grains.material.uniforms.emphasis.value = selected ? 1 : 0;
      band.material.uniforms.illustrated.value = mode;
      band.material.uniforms.emphasis.value = selected ? .195 : .086;
      band.visible = !trueScale;
      group.visible = selection !== 'sun';
      this.markerVisible = group.visible;
      const radius = trueScale ? object.meanAu : mapRadius(object.meanAu);
      this.markerPosition.set(-radius * .46, .024, -radius * Math.sqrt(1 - .46 ** 2));
      this.frameSpan = (trueScale ? outerAu : mapRadius(outerAu)) * 2.49;
      this.radius = this.frameSpan / 3.65;
    },
  };
}
