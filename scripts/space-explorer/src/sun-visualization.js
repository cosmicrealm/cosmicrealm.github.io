import * as T from 'three';

// Illustrative photosphere, with surface granulation and limb darkening.
let coronaTexture;

const surfaceVertex = `
varying vec3 shellPoint;
varying vec3 viewNormal;
void main() {
  shellPoint = normalize(position);
  viewNormal = normalMatrix * normal;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}`;

const surfaceFragment = `
uniform float spotStrength;
varying vec3 shellPoint;
varying vec3 viewNormal;
float hash(vec3 p) {
  p = fract(p * .1031);
  p += dot(p, p.yzx + 33.33);
  return fract((p.x + p.y) * p.z);
}
float noise(vec3 p) {
  vec3 i = floor(p);
  vec3 f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  float t0 = mix(hash(i), hash(i + vec3(1,0,0)), f.x);
  float t1 = mix(hash(i + vec3(0,1,0)), hash(i + vec3(1,1,0)), f.x);
  float t2 = mix(hash(i + vec3(0,0,1)), hash(i + vec3(1,0,1)), f.x);
  float t3 = mix(hash(i + vec3(0,1,1)), hash(i + vec3(1,1,1)), f.x);
  return mix(mix(t0,t1,f.y),mix(t2,t3,f.y),f.z);
}
float activeSpot(vec3 p, vec3 location, float size, float disorder) {
  float separation = distance(p, normalize(location)) + disorder * .065;
  return 1.0 - smoothstep(size * .34, size, separation);
}
void main() {
  vec3 p = normalize(shellPoint);
  float mu = max(normalize(viewNormal).z, 0.0);
  float warp = noise(p * 12.0 + 19.0) - .5;
  float broad = noise(p * 25.0 + warp) - .5;
  float eddies = noise(p * 66.0 + vec3(warp, broad, -warp) * 1.8);
  float grain = noise(p * 181.0 + vec3(broad, warp, -broad) * 2.3);
  float structure = .43 * eddies + .57 * grain;
  float detail = .84 + .46 * structure + .135 * broad;
  float spots = max(activeSpot(p,vec3(-.48,.20,.85),.080,grain-.50),
    activeSpot(p,vec3(-.32,.18,.93),.057,grain-.50));
  spots = max(spots,activeSpot(p,vec3(.50,-.29,.82),.051,eddies-.50));
  spots = max(spots,activeSpot(p,vec3(.68,-.27,.76),.109,grain-.50) * .91);
  spots = max(spots,activeSpot(p,vec3(.2,.29,-.90),.088,grain-.50));
  float limb = .41 + .70 * mu - .11 * mu * mu;
  vec3 hot = mix(vec3(.91,.365,.095), vec3(1.0,.785,.395), clamp(.20 + .70 * mu + .32 * (structure - .5),0.0,1.0));
  vec3 intensity = hot * limb * detail * (1.0 - .80 * spots * spotStrength);
  gl_FragColor = vec4(intensity, 1.0);
  #include <colorspace_fragment>
}`;

function glowTexture() {
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = 256;
  const ctx = canvas.getContext('2d');
  const image = ctx.createImageData(256, 256);
  for (let y = 0; y < 256; y++) {
    for (let x = 0; x < 256; x++) {
      const px = (x + .5 - 128) / 128, py = (y + .5 - 128) / 128;
      const radius = Math.hypot(px, py);
      const angle = Math.atan2(py, px);
      const horizon = .59;
      const s = Math.max(0, radius - horizon);
      const envelope = Math.max(0, (1 - radius) / (1 - horizon));
      const tendrils = .69 + .19 * Math.sin(7 * angle + 3.7 * radius) + .11 * Math.sin(19 * angle + 10.9 * radius);
      const alpha = Math.min(1, (.29 * Math.exp(-s * 31) + .21 * Math.exp(-s * 8) * tendrils) * envelope);
      const offset = 4 * (y * 256 + x);
      image.data[offset] = 255;
      image.data[offset + 1] = 126;
      image.data[offset + 2] = 57;
      image.data[offset + 3] = Math.round(255 * alpha);
    }
  }
  ctx.putImageData(image, 0, 0);
  const texture = new T.CanvasTexture(canvas);
  texture.colorSpace = T.SRGBColorSpace;
  return texture;
}

export function makeSun(radius) {
  const group = new T.Group();
  const surface = new T.Mesh(new T.SphereGeometry(radius, 112, 76), new T.ShaderMaterial({
    uniforms: {spotStrength: {value: 1}},
    vertexShader: surfaceVertex,
    fragmentShader: surfaceFragment,
    toneMapped: false,
  }));
  const glow = new T.Sprite(new T.SpriteMaterial({
    map: coronaTexture ??= glowTexture(), opacity: .9, transparent: true, blending: T.AdditiveBlending,
    depthWrite: false, toneMapped: false,
  }));
  glow.renderOrder = -1;
  glow.scale.setScalar(2 * radius / .59);
  group.add(glow, surface);
  return {
    group, surface,
    setSpotsVisible(visible) { surface.material.uniforms.spotStrength.value = Number(visible); },
    update(days) { surface.rotation.y = (days % 25.38) / 25.38 * Math.PI * 2; },
  };
}
