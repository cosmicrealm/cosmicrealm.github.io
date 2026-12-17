import * as T from 'three';

// Illustrative photosphere, with surface granulation and limb darkening.
let magneticLoops;

const surfaceVertex = `
varying vec3 shellPoint;
varying vec3 viewNormal;
void main() {
  shellPoint = normalize(position);
  viewNormal = normalMatrix * normal;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}`;

const surfaceFragment = `
uniform float spotStrength, phase;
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
  // Warp convection cells on the sphere itself, avoiding a longitude seam.
  vec3 flow = vec3(sin(phase), cos(phase), sin(phase * 2.));
  float warp = noise(p*7. + .34*flow) - .5;
  float broad = noise(p*15. + 2.8*warp - .64*flow) - .5;
  vec3 turbulence = vec3(broad, warp, -broad);
  float eddies = noise(p*38. + turbulence*4.6);
  float grain = noise(p*157. + 4.*turbulence + eddies*2.5);
  float cells = abs(noise(p*84. - turbulence*5. + .75*flow) - .48);
  // Fade frequencies near the Nyquist limit as the Sun recedes.
  float pixel = max(length(dFdx(p)),length(dFdy(p)));
  float structure = .47 + (.23*broad + .43*(eddies-.5)) * (1.-smoothstep(.009,.046,pixel))
    + (.31*(grain-.5) + .32*(cells-.18)) * (1.-smoothstep(.003,.012,pixel));
  float spots = max(activeSpot(p,vec3(-.48,.20,.85),.080,grain-.50),
    activeSpot(p,vec3(-.32,.18,.93),.057,grain-.50));
  spots = max(spots,activeSpot(p,vec3(.50,-.29,.82),.051,eddies-.50));
  spots = max(spots,activeSpot(p,vec3(.68,-.27,.76),.109,grain-.50) * .91);
  spots = max(spots,activeSpot(p,vec3(.2,.29,-.90),.088,grain-.50));
  float heat = smoothstep(.125, .93, structure + .21*mu - .081);
  heat = mix(heat, .36+.48*mu, smoothstep(.008,.046,pixel));
  vec3 embers = mix(vec3(.55,.017,.002), vec3(1.46,.325,.016), heat);
  vec3 plasma = mix(embers, vec3(2.1,1.19,.35), pow(heat,2.9));
  float edge = pow(1. - mu, 5.);
  vec3 intensity = plasma * (.48 + .52*mu) + edge * vec3(1.47,.39,.065);
  intensity *= 1. - .94 * spots * spotStrength;
  gl_FragColor = vec4(intensity, 1.);
  #include <colorspace_fragment>
}`;

function corona(radius, phase) {
  const glow = new T.Mesh(new T.PlaneGeometry(2, 2), new T.ShaderMaterial({
    uniforms: {radius:{value:radius}, phase},
    transparent:true, depthWrite:false, blending:T.AdditiveBlending, toneMapped:false,
    vertexShader: `
      uniform float radius;
      varying vec2 offset;
      void main() {
        offset = position.xy * 4.5;
        vec4 center = modelViewMatrix[3];
        center.xy += offset * radius * length(modelViewMatrix[0].xyz);
        gl_Position = projectionMatrix * center;
      }`,
    fragmentShader: `
      uniform float phase;
      varying vec2 offset;
      void main() {
        float r = length(offset);
        if (r > 4.5) discard;
        float h = max(0., r - 1.);
        float a = atan(offset.y, offset.x);
        float bend = a + .048*sin(a*7. + h*2. - phase) + .024*cos(a*13.-h+phase);
        float plumes = .51 + .23*cos(7.*bend + phase) + .17*sin(17.*bend - phase) + .09*sin(39.*bend);
        float strands = .65 + .19*cos(79.*bend) + .12*sin(133.*bend+phase);
        float broad = .64 + .25*cos(6.*a + phase) + .11*sin(15.*a - h);
        float outer = (.65 + .35*cos(bend*2.)) * exp(-h*1.4);
        float rays = strands * plumes * exp(-h*(7.2 - 2.9*plumes))
          + .42*broad*broad*exp(-h*2.5);
        vec3 light = vec3(1.,.62,.21)*.75*exp(-h*25.) + vec3(1.,.31,.052)*(.76*rays + .19*outer);
        gl_FragColor = vec4(light, 1. - smoothstep(2.3,3.5,h));
      }`,
  }));
  glow.renderOrder = -2;
  // Include the halo in culling when the photosphere is just outside the view.
  glow.geometry.boundingSphere = new T.Sphere(new T.Vector3(), 4.5 * radius);
  return glow;
}

// Bundles of fine, connected arches with both ends on the surface. A single
// draw call lets the sphere occlude the far-side filaments at any view angle.
function loopGeometry() {
  const vertices = [], arcs = [];
  const up = new T.Vector3(0,1,0);
  const pos = new T.Vector3();
  for (let i = 0; i < 23; i++) {
    const lon = i * 2.4, lat = .69 * Math.sin(5.8*i + .8);
    const root = new T.Vector3(Math.cos(lon)*Math.cos(lat), Math.sin(lat), Math.sin(lon)*Math.cos(lat));
    const along = new T.Vector3().crossVectors(root, up).normalize().applyAxisAngle(root, i*1.7+.6);
    const across = new T.Vector3().crossVectors(along, root);
    const height = .055 + .14 * (.5 + .5*Math.cos(i*4.3)) ** 3;
    for (let j = 0; j < 13; j++) {
      for (let k = 0; k < 32; k++) for (const end of [k, k+1]) {
        const a = Math.PI * end / 32;
        const t = Math.sin(a);
        const radius = height * (.61 + j*.038);
        pos.copy(root).addScaledVector(along, Math.cos(a)*radius*.75 + t*.018*Math.sin(j))
          .addScaledVector(across, .018*Math.sin(a*3.1 + j*.97)).normalize();
        vertices.push(pos.x,pos.y,pos.z);
        arcs.push(t*radius, i*2.+j*.28, a);
      }
    }
  }
  const geometry = new T.BufferGeometry();
  geometry.setAttribute('position',new T.Float32BufferAttribute(vertices,3));
  geometry.setAttribute('arc',new T.Float32BufferAttribute(arcs,3));
  geometry.boundingSphere = new T.Sphere(new T.Vector3(),1.3);
  return geometry;
}

function prominences(phase) {
  return new T.LineSegments(magneticLoops ??= loopGeometry(), new T.ShaderMaterial({
    uniforms: {phase}, transparent:true, depthWrite:false, blending:T.AdditiveBlending, toneMapped:false,
    vertexShader: `
      attribute vec3 arc;
      uniform float phase;
      varying float strength;
      void main() {
        float wave = sin(phase*2. + arc.y + arc.z*2.);
        vec3 p = position * (.996 + arc.x * (1. + .14*wave));
        strength = .16 + .08*wave + .05*cos(phase*5. + 5.*arc.z);
        gl_Position = projectionMatrix * modelViewMatrix * vec4(p,1.);
      }`,
    fragmentShader: `
      varying float strength;
      void main() { gl_FragColor = vec4(1.,.31,.042,strength); }`,
  }));
}

export function makeSun(radius, {loops = false} = {}) {
  const group = new T.Group();
  const phase = {value:0};
  const surface = new T.Mesh(new T.SphereGeometry(radius, 112, 76), new T.ShaderMaterial({
    uniforms: {spotStrength: {value: 1}, phase},
    vertexShader: surfaceVertex,
    fragmentShader: surfaceFragment,
    toneMapped: false,
  }));
  if (loops) {
    const arcs = prominences(phase);
    arcs.scale.setScalar(radius);
    surface.add(arcs);
  }
  group.add(corona(radius,phase), surface);
  return {
    group, surface,
    setSpotsVisible(visible) { surface.material.uniforms.spotStrength.value = Number(visible); },
    update(days) {
      surface.rotation.y = (days % 25.38) / 25.38 * Math.PI * 2;
      phase.value = surface.rotation.y * 3;
    },
  };
}
