import * as T from 'three';
import {earthDay, earthCloud, earthNight, moonSurface, mapPreviews} from './textures.js';
import {moonElevation} from './moon-relief.js';

const mapDetails = new WeakMap();
const mapSources = [earthDay, earthCloud, earthNight, moonSurface, moonElevation];
const detailGroups = {earth: [0, 1, 2], moon: [3, 4], all: [0, 1, 2, 3, 4]};
const detailRetryMs = 30_000;
const previewWaitMs = 2_500;

function placeholderMap(color) {
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = 1;
  const context = canvas.getContext('2d');
  context.fillStyle = color;
  context.fillRect(0, 0, 1, 1);
  const texture = new T.Texture(canvas);
  texture.needsUpdate = true;
  texture.userData.texelSize = new T.Vector2(1, 1);
  return texture;
}

function replaceMapImage(texture, image) {
  // WebGL2 storage has immutable dimensions. Release the old GPU allocation
  // before replacing a preview, while retaining every material's JS reference.
  texture.dispose();
  texture.image = image;
  texture.userData.texelSize.set(1 / image.width, 1 / image.height);
  texture.needsUpdate = true;
}

export async function loadMaps() {
  const loader = new T.ImageLoader();
  // The overview needs only 70 KB of previews. The 2 MB elevation map is useful
  // only for a close lunar view; RGB(125,0,0) decodes to approximately zero height.
  const images = ['#173951', '#000000', '#000000', '#91908d', '#7d0000'].map(placeholderMap);
  for (const texture of images) {
    texture.colorSpace = T.SRGBColorSpace;
    texture.anisotropy = 8;
  }
  images[1].colorSpace = T.NoColorSpace;
  images[1].wrapS = T.RepeatWrapping;
  const [,,, lunarAlbedo, relief] = images;
  lunarAlbedo.wrapS = T.RepeatWrapping;
  relief.colorSpace = T.NoColorSpace;
  relief.wrapS = T.RepeatWrapping;
  relief.generateMipmaps = false;
  relief.minFilter = T.LinearFilter;
  relief.anisotropy = 1;
  const details = images.map(() => ({ready: false, pending: null, attemptedAt: -Infinity}));
  mapDetails.set(images, details);
  const previews = Promise.all(mapPreviews.map(async (source, index) => {
    try {
      const image = await loader.loadAsync(source);
      // A delayed preview may finish after the user has opened a detailed view.
      if (!details[index].ready) replaceMapImage(images[index], image);
    } catch {
      // A missing preview must not prevent the simulator from opening. Detail
      // requests can still replace the fallback when that view is selected.
    }
  }));
  let timeout;
  try {
    // A stalled map must not keep the controls and other scenes behind a loading
    // screen. Unfinished previews still upgrade their shared textures later.
    await Promise.race([previews, new Promise(resolve => { timeout = setTimeout(resolve, previewWaitMs); })]);
  } finally {
    clearTimeout(timeout);
  }
  return images;
}

/** Upgrade only a visited detail view, without replacing shared Texture objects. */
export function ensureMapDetail(maps, subject = 'all') {
  const entries = mapDetails.get(maps);
  if (!entries) return Promise.resolve([]);
  const indices = detailGroups[subject] ?? [];
  return Promise.all(indices.map(index => {
    const entry = entries[index];
    if (entry.ready) return true;
    if (entry.pending) return entry.pending;
    if (Date.now() - entry.attemptedAt < detailRetryMs) return false;
    entry.attemptedAt = Date.now();
    entry.pending = new T.ImageLoader().loadAsync(mapSources[index]).then(image => {
      replaceMapImage(maps[index], image);
      entry.ready = true;
      return true;
    }).catch(() => false).finally(() => { entry.pending = null; });
    return entry.pending;
  }));
}

const surfaceVertex = `
varying vec2 tex;
varying vec3 world;
varying vec3 direction;
varying vec3 localSun;
uniform vec3 lightDir;
void main() {
  localSun = normalize(lightDir * mat3(modelMatrix));
  tex = uv;
  world = (modelMatrix * vec4(position, 1.0)).xyz;
  direction = normalize(mat3(modelMatrix) * normal);
  gl_Position = projectionMatrix * viewMatrix * vec4(world, 1.0);
}`;

const earthFragment = `
uniform sampler2D dayMap;
uniform sampler2D cloudsMap;
uniform sampler2D nightMap;
uniform vec3 lightDir;
uniform float clouds;
uniform float latLines;
uniform float mapProjection;
varying vec3 localSun;
varying vec2 tex;
varying vec3 world;
varying vec3 direction;

void main() {
  float longitude = (tex.x - .5) * 6.28318530718;
  float latitude = (tex.y - .5) * 3.14159265359;
  vec3 globeNormal = vec3(cos(latitude) * cos(longitude), sin(latitude), -cos(latitude) * sin(longitude));
  vec3 outward = normalize(mix(direction, globeNormal, mapProjection));
  float incident = dot(outward, lightDir);
  float sunlit = smoothstep(-.115, .13, incident);
  float flux = pow(max(incident, 0.), .72);
  vec3 ground = texture2D(dayMap, tex).rgb;
  vec3 city = texture2D(nightMap, tex).rgb;
  float cloud = smoothstep(.16, .91, texture2D(cloudsMap, tex).r) * clouds;
  vec3 viewSky = isOrthographic ? vec3(0.,0.,1.) * mat3(viewMatrix) : normalize(cameraPosition - world);
  float globe = 1. - mapProjection;
  float grazing = 1. - clamp(dot(outward,viewSky),0.,1.);
  float water = smoothstep(.0007, .010, ground.b - max(ground.r,ground.g));
  vec3 day = ground * (.16 + 1.33*flux);
  day += vec3(.002,.026,.084) * water * (.15 + .85*flux) * globe;
  if (mapProjection < .5) {
    // Project the sunward cloud sample back onto the globe along the local
    // longitude/latitude tangents. Keep atlas cells and coastlines registered.
    vec3 east = normalize(vec3(-sin(longitude),0.,-cos(longitude)));
    vec3 north = cross(globeNormal,east);
    vec2 shift = vec2(dot(east,localSun),dot(north,localSun)*2.) * .00082 / max(.38, incident);
    float cover = smoothstep(.22,.86,texture2D(cloudsMap,tex+shift).r);
    day *= 1. - .43*cover*clouds;
  }
  vec3 night = ground * vec3(.028,.047,.105) + city * vec3(1.15,.83,.54) + vec3(.0006,.0012,.005);
  night *= 1. - cloud * .54;
  day = mix(day, vec3(.91,.96,1.) * (.105 + .98*flux), cloud * .93);
  vec3 light = mix(night,day,sunlit);
  vec3 halfDir = normalize(viewSky + lightDir + vec3(.00001));
  float glint = pow(max(dot(outward,halfDir),0.),68.);
  light += vec3(.82,.95,1.) * (.17*glint + .74*pow(glint,6.)) * water * (1.-cloud) * flux * globe;
  float twilight = exp(-abs(incident)*17.);
  light += globe * twilight * vec3(.065,.017,.004) * (.13 + grazing);
  vec3 scatter = vec3(.035,.21,.68)*pow(grazing,2.4) + vec3(.48,.85,1.)*pow(grazing,10.);
  light += scatter * (.042 + .92*sunlit) * globe;
  vec2 cell = tex * vec2(12.0, 6.0);
  vec2 d = abs(fract(cell + .5) - .5) / max(fwidth(cell), vec2(.0001));
  float grid = (1.0 - smoothstep(.17, 1.0, min(d.x, d.y))) * latLines;
  light = mix(light, vec3(.30,.65,.70), grid * .42);
  gl_FragColor = vec4(light, 1.0);
  #include <colorspace_fragment>
}`;

export function earthMaterial(maps, mapProjection = false) {
  return new T.ShaderMaterial({
    uniforms: {
      dayMap: {value: maps[0]}, cloudsMap: {value: maps[1]}, nightMap: {value: maps[2]},
      lightDir: {value: new T.Vector3(-1, 0, 0)}, clouds: {value: 1}, latLines: {value: 0}, mapProjection: {value: Number(mapProjection)},
    },
    vertexShader: surfaceVertex, fragmentShader: earthFragment,
  });
}

export function makeEarth(maps, radius, smooth = 64) {
  const group = new T.Group();
  const surface = new T.Mesh(new T.SphereGeometry(radius, smooth, Math.round(smooth * .65)), earthMaterial(maps));
  group.add(surface);
  return {group, surface};
}

export function atmosphere(radius) {
  const material = new T.ShaderMaterial({
    uniforms: {lightDir: {value: new T.Vector3(-1, 0, 0)}},
    vertexShader: surfaceVertex,
    fragmentShader: `
      uniform vec3 lightDir;
      varying vec3 world;
      varying vec3 direction;
      void main() {
        vec3 n = normalize(direction);
        vec3 view = isOrthographic ? vec3(0.,0.,1.) * mat3(viewMatrix) : normalize(cameraPosition - world);
        // Minimum ray altitude in Earth radii. The planet masks the far
        // surface, leaving a bright thin limb fading into space.
        vec3 tangent = n - dot(n,view)*view;
        float height = max(0., length(tangent)*1.055 - 1.);
        float day = smoothstep(-.23,.37,dot(tangent,lightDir));
        float glow = .71*exp(-height*165.) + .29*exp(-height*53.);
        vec3 tint = mix(vec3(.08,.34,1.),vec3(.39,.78,1.),glow);
        gl_FragColor = vec4(tint, glow*(.13 + .87*day)*(1. - smoothstep(.03,.055,height)));
      }`,
    transparent: true, depthWrite: false, side: T.BackSide, blending: T.AdditiveBlending,
  });
  return new T.Mesh(new T.SphereGeometry(radius * 1.055, 112, 76), material);
}

// LOLA heights are referenced to a sphere of mean radius 1737.4 km. Use that
// scale for both the silhouette and the solar ray checks near the terminator.
const lunaHeightShader = `
const float lunaRadiusKm = 1737.4;
const float lunaPi = 3.14159265359;
const float lunaTau = 6.28318530718;
#ifdef LUNAR_RELIEF
uniform sampler2D elevationMap;
uniform float reliefStrength;

float surfaceHeight(vec2 uv) {
  vec2 channels = texture2D(elevationMap, uv).rg;
  return (dot(channels, vec2(4080.0, 15.0)) * (21.5 / 4095.0) - 10.5) * reliefStrength;
}
#endif
`;

const moonVertex = `
varying vec2 tex;
varying vec3 radial;
varying vec3 localRadial;
varying vec3 east;
varying vec3 world;
${lunaHeightShader}

void main() {
  tex = uv;
  localRadial = normalize(position);
  radial = normalize(mat3(modelMatrix) * localRadial);
  float lon = (uv.x - .5) * lunaTau;
  east = normalize(mat3(modelMatrix) * vec3(-sin(lon), 0.0, -cos(lon)));
  vec3 surface = position;
  #ifdef LUNAR_RELIEF
  surface += position * (surfaceHeight(uv) / lunaRadiusKm);
  #endif
  world = (modelMatrix * vec4(surface, 1.0)).xyz;
  gl_Position = projectionMatrix * viewMatrix * vec4(world, 1.0);
}
`;

const moonFragment = `
uniform sampler2D map;
uniform vec3 lightDir;
uniform vec2 heightTexel;
varying vec2 tex;
varying vec3 radial;
varying vec3 localRadial;
varying vec3 east;
varying vec3 world;
${lunaHeightShader}

#ifdef LUNAR_RELIEF
vec2 lunarUv(vec3 direction) {
  return vec2(.5 + atan(-direction.z, direction.x) / lunaTau,
              .5 + asin(clamp(direction.y, -1.0, 1.0)) / lunaPi);
}

float terrainVisibility(vec3 localUp, vec3 localLight, float sunAltitude) {
  if (sunAltitude >= .37) return 1.0;
  if (sunAltitude <= -.055) return 0.0;
  vec3 tangent = normalize(localLight - sunAltitude * localUp);
  float origin = surfaceHeight(tex);
  float horizonSlope = -.0047;
  float rayDistance = 3.1;
  for (int sampleIndex = 0; sampleIndex < 8; sampleIndex++) {
    float arc = rayDistance / lunaRadiusKm;
    vec3 sampleDirection = localUp * cos(arc) + tangent * sin(arc);
    float curvature = lunaRadiusKm * (1.0 - cos(arc));
    float sampleSlope = (surfaceHeight(lunarUv(sampleDirection)) - origin - curvature) / rayDistance;
    horizonSlope = max(horizonSlope, sampleSlope);
    rayDistance *= 1.72;
  }
  float sunSlope = sunAltitude / sqrt(1.0 - sunAltitude * sunAltitude);
  return smoothstep(horizonSlope - .0047, horizonSlope + .0047, sunSlope);
}
#endif

void main() {
  vec3 outward = normalize(radial);
  vec3 sunlight = normalize(lightDir);
  vec3 regolithNormal = outward;
  float baseIncidence = dot(outward, sunlight);
  float visibility = smoothstep(-.0047, .0047, baseIncidence);

  #ifdef LUNAR_RELIEF
  vec3 localUp = normalize(localRadial);
  vec3 eastward = normalize(east - outward * dot(outward, east));
  vec3 northward = cross(outward, eastward);
  float cosLat = sqrt(max(0.0, 1.0 - localUp.y * localUp.y));
  vec2 u = vec2(heightTexel.x, 0.0);
  vec2 v = vec2(0.0, heightTexel.y);
  float riseEast = surfaceHeight(tex + u) - surfaceHeight(tex - u);
  float riseNorth = surfaceHeight(tex + v) - surfaceHeight(tex - v);
  float slopeEast = riseEast / (2.0 * lunaRadiusKm * lunaTau * heightTexel.x * max(.08, cosLat));
  float slopeNorth = riseNorth / (2.0 * lunaRadiusKm * lunaPi * heightTexel.y);
  float poleFade = smoothstep(.035, .12, cosLat);
  regolithNormal = normalize(outward - poleFade * (slopeEast * eastward + slopeNorth * northward));
  if (reliefStrength > 0.0) {
    float lon = (tex.x - .5) * lunaTau;
    vec3 localEast = vec3(-sin(lon), 0.0, -cos(lon));
    vec3 localNorth = cross(localUp, localEast);
    vec3 localLight = baseIncidence * localUp + dot(sunlight, eastward) * localEast
                    + dot(sunlight, northward) * localNorth;
    visibility = terrainVisibility(localUp, localLight, baseIncidence);
  }
  #endif

  vec3 viewer = normalize(cameraPosition - world);
  float incoming = max(dot(regolithNormal, sunlight), 0.0);
  float outgoing = max(dot(regolithNormal, viewer), .055);
  // The lunar regolith scatters toward the incident direction. A mixed
  // Lommel–Seeliger and Lambert term preserves the lit limb at low phase.
  float scattered = .73 * (2.0 * incoming / (incoming + outgoing)) + .27 * incoming;
  vec3 albedo = texture2D(map, tex).rgb;
  float luminance = dot(albedo, vec3(.2126, .7152, .0722));
  albedo = mix(vec3(luminance), albedo, .57);
  vec3 color = albedo * (vec3(.023, .027, .038) + vec3(1.08, 1.055, 1.03) * visibility * scattered);
  gl_FragColor = vec4(color, 1.0);
  #include <colorspace_fragment>
}
`;

export function makeMoon(texture, radius, detail = 48, relief) {
  const geometry = new T.SphereGeometry(radius, detail, Math.round(detail * .66));
  const material = new T.ShaderMaterial({
    defines: relief ? {LUNAR_RELIEF: 1} : {},
    uniforms: {
      map: {value: texture},
      lightDir: {value: new T.Vector3(-1, 0, 0)},
      elevationMap: {value: relief ?? null},
      heightTexel: {value: relief?.userData.texelSize ?? new T.Vector2(1 / (relief?.image?.width ?? 1), 1 / (relief?.image?.height ?? 1))},
      reliefStrength: {value: 1},
    },
    vertexShader: moonVertex,
    fragmentShader: moonFragment,
  });
  return new T.Mesh(geometry, material);
}
