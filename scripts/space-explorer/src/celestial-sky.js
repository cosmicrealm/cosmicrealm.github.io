import * as T from 'three';
import {rng} from '../vendor/teardown/util.js';
import {spaceBackdrop} from './space-backdrop.js';

// Project the panorama and unresolved stars with the same angular field. A
// parallel projection has no sky FOV, so give it a wide virtual window. Camera
// translation, distance units and the near/far clip range never enter the sky.
const skyProjection = `
  vec2 windowSize() {
    float aspect = projectionMatrix[1][1] / projectionMatrix[0][0];
    return vec2(aspect, 1.) * (1.66 / max(aspect, 1.25));
  }`;

let resources;
function skyResources() {
  const galaxy = new T.TextureLoader().load(spaceBackdrop);
  galaxy.wrapS = T.RepeatWrapping;
  const dust = new T.Mesh(new T.PlaneGeometry(2, 2), new T.ShaderMaterial({
    depthWrite: false, depthTest: false, toneMapped: false,
    uniforms: {galaxy: {value: galaxy}},
    vertexShader: `
      ${skyProjection}
      varying vec3 ray;
      varying vec2 screen;
      void main() {
        screen = position.xy;
        ray = vec3(screen * windowSize(), -1.) * mat3(viewMatrix);
        gl_Position = vec4(screen, 1., 1.);
      }`,
    fragmentShader: `
      uniform sampler2D galaxy;
      varying vec3 ray;
      varying vec2 screen;
      void main() {
        vec3 d = normalize(ray);
        d.yz = mat2(.87, .493, -.493, .87) * d.yz;
        d.xy = mat2(.895, -.446, .446, .895) * d.xy;
        vec2 st = vec2(.43 + atan(d.x, -d.z) * .159155, .5 + asin(clamp(d.y, -1., 1.)) * .31831);
        // Grade the original display-referred ESO panorama, retaining its dust lanes.
        vec3 sky = texture2D(galaxy, st).rgb;
        float band = exp(-10. * d.y * d.y);
        vec3 tint = mix(vec3(.53,.92,1.4), vec3(1.08,.68,1.15), smoothstep(-.75,.45,d.x));
        vec3 color = vec3(.009,.019,.041) + mix(tint,vec3(1.),.35) * sky * (.32 + sky * .37);
        color += band * tint * vec3(.017, .021, .038);
        gl_FragColor = vec4(color * (1. - .24 * dot(screen,screen)), 1.);
      }`,
  }));
  dust.renderOrder = -1000;
  dust.frustumCulled = false;

  const random = rng(1818);
  const coords = [], seeds = [];
  for (let i = 0; i < 9300; i++) {
    const y = random() * 2 - 1;
    const a = random() * Math.PI * 2, r = Math.sqrt(1 - y * y);
    coords.push(r * Math.cos(a), y, r * Math.sin(a));
    seeds.push(random() ** 14, random());
  }
  const field = new T.BufferGeometry();
  field.setAttribute('position', new T.Float32BufferAttribute(coords, 3));
  field.setAttribute('seed', new T.Float32BufferAttribute(seeds, 2));
  const stars = new T.Points(field, new T.ShaderMaterial({
    transparent:true, depthWrite:false, blending:T.AdditiveBlending, toneMapped:false,
    uniforms: {ratio:{value:1}, time:{value:0}},
    vertexShader: `
      ${skyProjection}
      uniform float ratio, time;
      attribute vec2 seed;
      varying vec3 tint;
      varying float flare;
      void main() {
        vec3 p = mat3(viewMatrix) * position;
        flare = smoothstep(.76, .995, seed.x);
        gl_Position = vec4(p.xy / windowSize(), -p.z, -p.z);
        gl_PointSize = ratio * (1.28 + 2.8 * seed.x + 13. * flare);
        float pulse = .92 + .08 * sin(time * (.6 + seed.y) + seed.x * 137.);
        tint = mix(vec3(.53,.77,1.),vec3(1.,.85,.67),seed.y) * (.28 + .92 * seed.x) * pulse;
      }`,
    fragmentShader: `
      varying vec3 tint;
      varying float flare;
      void main() {
        vec2 p = abs(gl_PointCoord - .5) * 2.;
        float r = length(p);
        float star = 1. - smoothstep(0., 1., r);
        float spark = exp(-r * 12.) * 2.3 + .29 * exp(-r * 3.8)
          + .58 * exp(-min(p.x,p.y) * 32.) * star;
        gl_FragColor = vec4(tint, mix(star, spark, flare));
      }`,
  }));
  stars.frustumCulled = false;
  stars.renderOrder = -999;
  return {dust, stars, motion:matchMedia('(prefers-reduced-motion: reduce)')};
}

export function addCelestialSky(scene) {
  const {dust, stars, motion} = resources ??= skyResources();
  const points = stars.clone();
  points.onBeforeRender = renderer => {
    points.material.uniforms.ratio.value = renderer.getPixelRatio();
    points.material.uniforms.time.value = motion.matches ? 0 : performance.now() * .001;
  };
  scene.add(dust.clone(), points);
}
