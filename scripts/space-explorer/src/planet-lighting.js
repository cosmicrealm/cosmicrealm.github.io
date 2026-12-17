import * as T from 'three';
import {giantMoonMaps} from './giant-moon-maps.js';
import {GIANT_MOON_TARGETS} from './giant-moon-data.js';
import mercury from '../media/planet-mercury.jpg';
import venus from '../media/planet-venus_atmosphere.jpg';
import mars from '../media/planet-mars.jpg';
import uranus from '../media/planet-uranus.jpg';
import neptune from '../media/planet-neptune.jpg';

// Solar System Scope (CC BY 4.0) and the Cassini Jupiter map. The overview
// keeps the small procedural maps until a visitor actually approaches a body.
const sources = {mercury, venus, mars, uranus, neptune, ...giantMoonMaps};
const loaded = new Map();
const loading = new WeakSet();
export function loadPlanetDetail(id, material) {
  if (!Object.hasOwn(sources, id) || material.uniforms.detailed.value || loading.has(material)) return;
  loading.add(material);
  let pending = loaded.get(id);
  if (!pending) {
    pending = new T.TextureLoader().loadAsync(sources[id]).then(texture => {
      texture.colorSpace = T.SRGBColorSpace;
      texture.anisotropy = 4;
      texture.wrapS = T.RepeatWrapping;
      return texture;
    });
    loaded.set(id, pending);
  }
  pending.then(texture => {
    const map = material.uniforms.surfaceMap;
    map.value?.dispose();
    map.value = texture;
    material.uniforms.detailed.value = true;
  }).catch(() => loaded.delete(id)).finally(() => loading.delete(material)); // Keep the preview on a failed request.
}

const giants = new Map(GIANT_MOON_TARGETS.filter(item => !item.parent).map(item => [item.id, item]));
export const equatorialRadius = body => giants.get(body.id)?.equatorialRadiusKm ?? body.radiusKm;
// Deliberately exaggerate the optical depth at the limb for a small screen.
// Width is the falloff envelope in radii, not an altitude or pressure scale.
const atmospheres = {
  venus:   {tint:0xffdb9b, width:.078, opacity:.94},
  mars:    {tint:0xffa174, width:.031, opacity:.56},
  jupiter: {tint:0xffd6b7, width:.040, opacity:.71},
  saturn:  {tint:0xffe1a2, width:.052, opacity:.77},
  uranus:  {tint:0x8af0ef, width:.056, opacity:.83},
  neptune: {tint:0x68acff, width:.055, opacity:.85},
};

export function shapePlanet(surface, id) {
  const giant = giants.get(id);
  if (giant) surface.scale.y = giant.polarRadiusKm / giant.equatorialRadiusKm;
  const profile = atmospheres[id];
  if (!profile) return;

  // The opaque globe masks the back of the shell. Work in the unscaled
  // sphere's coordinates so grazing rays follow the flattened poles too.
  const air = new T.Mesh(surface.geometry, new T.ShaderMaterial({
    side:T.BackSide, transparent:true, depthWrite:false, blending:T.AdditiveBlending,
    uniforms: {
      solarDirection:surface.material.uniforms.solarDirection,
      tint:surface.material.uniforms.air,
      width:{value:profile.width}, opacity:{value:profile.opacity},
    },
    vertexShader: `
      uniform vec3 solarDirection;
      varying vec3 point, ray, light;
      void main() {
        vec4 eye = modelViewMatrix * vec4(position, 1.);
        vec3 x = modelViewMatrix[0].xyz, y = modelViewMatrix[1].xyz, z = modelViewMatrix[2].xyz;
        vec3 towardEye = isOrthographic ? vec3(0.,0.,1.) : -eye.xyz;
        ray = (towardEye * mat3(modelViewMatrix)) / vec3(dot(x,x), dot(y,y), dot(z,z));
        light = normalize(solarDirection * mat3(modelMatrix));
        point = position;
        gl_Position = projectionMatrix * eye;
      }`,
    fragmentShader: `
      uniform vec3 tint;
      uniform float width, opacity;
      varying vec3 point, ray, light;
      void main() {
        vec3 view = normalize(ray);
        vec3 tangent = point - dot(point, view) * view;
        float height = clamp((length(tangent) * (1.+width) - 1.) / width, 0., 1.);
        float sun = dot(tangent, light);
        float day = smoothstep(-.25,.5,sun);
        float backlight = smoothstep(.35,1.,-dot(view,light));
        float intensity = .035 + .93*day + .38*backlight*smoothstep(-.42,.06,sun);
        float density = (.63*exp(-8.*height) + .37*exp(-2.65*height)) * (1.-smoothstep(.64,1.,height));
        vec3 color = mix(tint, vec3(1.), .45*density);
        gl_FragColor = vec4(color, opacity * density * intensity);
        #include <colorspace_fragment>
      }`,
  }));
  air.scale.setScalar(1 + profile.width);
  surface.add(air);
}

// The visible rings and the shadows they cast share the same gaps. Fade
// sub-pixel bands out at a distance so they don't shimmer when zooming.
const ringProfile = `
  float density(float r) {
    float edges = smoothstep(1.24,1.28,r) * (1. - smoothstep(2.30,2.33,r));
    float gap = smoothstep(.022,.038,abs(r-2.013)) * (.33 + .67*smoothstep(.002,.006,abs(r-2.257)));
    float fine = 1. - smoothstep(.003,.023,fwidth(r));
    float bands = .89 + .05*sin(71.*r) + fine*(.09*sin(196.*r)+.048*sin(557.*r+sin(83.*r)));
    return clamp(edges * gap * bands * (.26 + .81*smoothstep(1.49,1.54,r) - .33*smoothstep(2.,2.1,r)), 0., 1.);
  }`;

export function planetMaterial(id, preview = null, direction = new T.Vector3(), color = '#ffffff') {
  return new T.ShaderMaterial({
    defines: {
      RINGED: Number(id === 'saturn'), JOVIAN: Number(id === 'jupiter'),
      HAZE: Number(id === 'titan'), HAS_PREVIEW: Number(!!preview),
    },
    uniforms: {
      surfaceMap: {value:preview}, detailed: {value:false}, solarDirection:{value:direction},
      air:{value:new T.Color(atmospheres[id]?.tint ?? (id === 'titan' ? 0xff9b38 : 0x000000))}, tint:{value:new T.Color(color)},
      gain:{value:id === 'callisto' ? 1.65 : 1},
      // PIA08417 includes marginal text and coordinate ticks outside its map.
      inset:{value:id === 'enceladus' ? new T.Vector2(27/960, 28/507) : new T.Vector2()},
    },
    vertexShader: `
      uniform vec3 solarDirection;
      varying vec2 tex;
      varying vec3 viewNormal, localLight, point, toEye;
      void main() {
        tex = uv;
        viewNormal = normalize(normalMatrix * normal);
        // Inverse rotation and scale, including the gas giants' polar flattening.
        vec3 x = modelMatrix[0].xyz, y = modelMatrix[1].xyz, z = modelMatrix[2].xyz;
        localLight = normalize((solarDirection * mat3(modelMatrix)) / vec3(dot(x,x),dot(y,y),dot(z,z)));
        point = position;
        vec4 eye = modelViewMatrix * vec4(position, 1.);
        toEye = isOrthographic ? vec3(0.,0.,1.) : -eye.xyz;
        gl_Position = projectionMatrix * eye;
      }`,
    fragmentShader: `
      uniform sampler2D surfaceMap;
      uniform vec3 solarDirection, air, tint;
      uniform bool detailed;
      uniform vec2 inset;
      uniform float gain;
      varying vec2 tex;
      varying vec3 viewNormal, localLight, point, toEye;
      ${ringProfile}
      void main() {
        vec3 n = normalize(viewNormal);
        float cosine = dot(n, mat3(viewMatrix) * solarDirection);
        float day = smoothstep(-.065, .2, cosine);
        float limb = 1. - clamp(dot(n,normalize(toEye)), 0., 1.);
        vec2 margin = inset * (1. + min(.9, fwidth(tex.x)*11.));
        vec3 albedo = texture2D(surfaceMap,mix(margin,1.-margin,tex)).rgb * gain;
        #if !HAS_PREVIEW
          if (!detailed) albedo = tint * .67;
        #endif
        #if HAZE
          float wisps = .025*sin(tex.y*41.+3.*sin(tex.x*6.283)) + .012*sin(tex.y*89.);
          albedo = mix(albedo, vec3(.82,.34,.085)*(1.+wisps),.89);
        #endif
        #if JOVIAN
          float storm = 1. - smoothstep(.35,1.1,length((tex - vec2(.359,.388)) / vec2(.035,.036)));
          if (detailed) albedo *= mix(vec3(1.),vec3(1.24,.65,.52),storm);
        #endif
        float shadow = 0.;
        #if RINGED
          // Intersect a ray from the oblate globe toward the Sun with the equator.
          float t = -point.y / (abs(localLight.y) < .0001 ? .0001 : localLight.y);
          shadow = step(.0,t) * density(length(point.xz + localLight.xz*t));
        #endif
        vec3 reflected = mix(vec3(dot(albedo,vec3(.21,.72,.07))),albedo,1.18);
        vec3 light = max(reflected,vec3(.002)) * (vec3(.012,.019,.036) +
          1.15 * pow(max(cosine, 0.), .76) * (1. - .9*shadow));
        light += air * (pow(limb,3.)*.23 + pow(limb,14.)*.47) * (.035 + .94*day) * (1. - .68*shadow);
        // Soft scattering near the terminator, absent on bare rock.
        light += air * (.018 + .035*limb) * exp(-abs(cosine)*11.) * (1. - shadow);
        gl_FragColor = vec4(light,1.);
        #include <colorspace_fragment>
      }`,
  });
}

// Inner ring radii in equatorial units, from NASA's Uranus Rings Fact Sheet.
// The narrow bands are drawn with a minimum screen width for visibility.
const uranusBands = `
  float band(float r, float center, float px) {
    return 1. - smoothstep(0., max(.001,px), abs(r-center));
  }
  float density(float r) {
    float px = max(.001, fwidth(r));
    float inner = band(r,1.637,px) + band(r,1.652,px) + band(r,1.666,px);
    float middle = band(r,1.750,px) + band(r,1.786,px) + band(r,1.834,px)
      + band(r,1.863,px) + band(r,1.900,px) + band(r,1.957,px);
    return min(.64, .14*inner + .23*middle + .54*band(r,2.006,px*1.4));
  }`;

export function planetRings(id, direction) {
  const uranus = id === 'uranus';
  const geometry = new T.RingGeometry(uranus ? 1.55 : 1.24, uranus ? 2.08 : 2.33, 256, 1);
  geometry.rotateX(Math.PI / 2);
  const material = new T.ShaderMaterial({
    side:T.DoubleSide, transparent:true, depthWrite:false,
    uniforms:{solarDirection:{value:direction}},
    vertexShader: `
      uniform vec3 solarDirection;
      varying vec3 ringPoint, localLight;
      void main() {
        ringPoint = position;
        localLight = normalize(solarDirection * mat3(modelMatrix));
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position,1.);
      }`,
    fragmentShader: `
      varying vec3 ringPoint, localLight;
      ${uranus ? uranusBands : ringProfile}
      void main() {
        float r = length(ringPoint.xz);
        vec3 ray = normalize(localLight * vec3(1., ${uranus ? '1.' : '60268./54364.'}, 1.));
        float behind = min(dot(ringPoint,ray),0.);
        float illumination = smoothstep(.985,1.018,length(ringPoint-behind*ray));
        float bright = .61 + .2*sin(27.*r) + .09*sin(79.*r) + .07*sin(117.*r);
        vec3 ice = mix(vec3(.24,.17,.125),vec3(.97,.87,.72),bright);
        ${uranus ? 'ice = vec3(.53,.71,.78);' : ''}
        gl_FragColor = vec4(ice * (.048 + .95*illumination),density(r));
        #include <colorspace_fragment>
      }`,
  });
  return new T.Mesh(geometry,material);
}
