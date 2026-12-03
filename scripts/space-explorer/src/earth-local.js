import * as T from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
import {EARTH_LOCAL_BOUNDS, CITY_COVER_BOUNDS, ELEVATION_WIDTH, ELEVATION_HEIGHT, ELEVATION, LAND_COVER, CITY_COVER} from './earth-local-data.js';

export {EARTH_LOCAL_BOUNDS};

export const EARTH_LOCAL_PLACES = [
  {id: 'xi-an', title: '西安', lat: 34.25944, lon: 108.94704, spanKm: 25,
    description: '西安建成区位于关中平原南部，北面可见渭河，向南是秦岭北麓。金色来自卫星分类识别的建成区。'},
  {id: 'qinling', title: '秦岭 · 终南山', lat: 33.93333, lon: 109.01667, spanKm: 40,
    description: '终南山位于秦岭北部，从山脊向北可以辨认陡峭的峡谷和山前平原。'},
  {id: 'weihe', title: '渭河', lat: 34.39193, lon: 108.86017, spanKm: 32,
    description: '渭河从西向东流经关中平原。此处标记落在咸阳与西安之间的河段附近。'},
  {id: 'xianyang', title: '咸阳', lat: 34.338, lon: 108.709, spanKm: 24,
    description: '咸阳城区跨越渭河，沿河可观察两岸建成区的分布。'},
  {id: 'terracotta', title: '兵马俑坑', lat: 34.385194, lon: 109.273444, spanKm: 16,
    description: '兵马俑坑在西安城区东北、骊山北麓。地标采用联合国教科文组织公布的坐标。'},
  {id: 'dayanta', title: '大雁塔', lat: 34.219722, lon: 108.959444, spanKm: 13, localOnly: true,
    description: '大雁塔位于西安建成区南部。地标采用联合国教科文组织公布的坐标。'},
];

const placeStyles = {
  'xi-an': ['#ffda9f', [9, -24]],
  qinling: ['#dbf0ad', [9, -19]],
  weihe: ['#95eafc', [-48, -23]],
  xianyang: ['#ffda9f', [-65, 7]],
  terracotta: ['#ffda9f', [9, -14]],
  dayanta: ['#ffda9f', [-47, 8]],
};
export const EARTH_LOCAL_MARKERS = [
  ...EARTH_LOCAL_PLACES.map(({id, title}) => ({id, name: title, color: placeStyles[id][0]})),
  {id: 'earth-local-pin', name: '选定位置', color: '#bafbff', interactive: false},
];

export const EARTH_LOCAL_SOURCES = [
  {title: '高程 · NASA SRTM / Mapzen', href: 'https://registry.opendata.aws/terrain-tiles/'},
  {title: '© ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data (2021) processed by ESA WorldCover consortium · CC BY 4.0', href: 'https://doi.org/10.5281/zenodo.7254221'},
  {title: '西安坐标 · OpenStreetMap', href: 'https://wiki.openstreetmap.org/wiki/Xian'},
  {title: '终南山坐标 · GeoNames', href: 'https://www.geonames.org/advanced-search.html?country=CN&q=Zhongnan%20Shan'},
  {title: '兵马俑坐标 · UNESCO', href: 'https://whc.unesco.org/en/list/441/maps/'},
  {title: '大雁塔坐标 · UNESCO', href: 'https://whc.unesco.org/en/list/1442/maps/'},
];

const {minLat, maxLat, minLon, maxLon} = EARTH_LOCAL_BOUNDS;
const centerLat = (minLat + maxLat) / 2;
const centerLon = (minLon + maxLon) / 2;
const depthKm = (maxLat - minLat) * 111.195;
const widthKm = (maxLon - minLon) * 111.195 * Math.cos(centerLat * T.MathUtils.DEG2RAD);
const elevationScale = .0032;
const detailDirection = new T.Vector3(-.12, .94, .55).normalize();
const regionalDirection = new T.Vector3(-.24, .83, .71).normalize();
const cityDirection = new T.Vector3(.01, 1, .17).normalize();
const layerIndexes = {hybrid: 0, terrain: 1, city: 2};
const uvFromGeography = (lat, lon) => [(lon - minLon) / (maxLon - minLon), (maxLat - lat) / (maxLat - minLat)];

const vertexShader = `
  varying vec2 vUv;
  varying vec3 vSurfaceNormal;
  varying float vHeight;
  void main() {
    vUv = uv;
    vSurfaceNormal = normal;
    vHeight = position.y;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }
`;
const fragmentShader = `
  uniform sampler2D landCover;
  uniform sampler2D cityCover;
  uniform vec4 cityRect;
  uniform float cityDetail;
  uniform int mapLayer;
  uniform bool showGrid;
  varying vec2 vUv;
  varying vec3 vSurfaceNormal;
  varying float vHeight;

  vec3 readCover(vec2 uv) {
    vec3 major = texture2D(landCover, uv).rgb;
    vec2 uvFine = (uv - cityRect.xy) / (cityRect.zw - cityRect.xy);
    vec2 toEdge = min(uvFine, 1.0 - uvFine);
    float blend = cityDetail * smoothstep(0.0, 0.04, min(toEdge.x, toEdge.y));
    vec3 local = texture2D(cityCover, clamp(uvFine, 0.0, 1.0)).rgb;
    return mix(major, local, blend);
  }

  void main() {
    vec3 cover = readCover(vUv);
    vec3 normal = normalize(vSurfaceNormal);
    vec3 light = normalize(vec3(-0.65, 0.63, -0.47));
    float sun = max(0.0, dot(normal, light));
    float elevation = vHeight / 3.2;
    float slope = 1.0 - max(normal.y, 0.0);
    float built = smoothstep(.10, .77, cover.g);
    float water = smoothstep(.08, .67, cover.b);

    vec3 lowland = mix(vec3(.126, .204, .199), vec3(.374, .442, .274), smoothstep(.20, .40, cover.r));
    vec3 forest = mix(vec3(.200, .335, .282), vec3(.451, .517, .378), smoothstep(.85, 2.5, elevation));
    vec3 land = mix(lowland, forest, smoothstep(.32, .66, cover.r));
    land = mix(land, vec3(.694, .671, .511), smoothstep(2.55, 3.5, elevation) * .66 + slope * .035);
    land *= .63 + .65 * sun;
    vec3 builtColor = mix(vec3(.73, .529, .310), vec3(.99, .810, .544), .45 + .42 * cover.g);
    vec3 waterColor = mix(vec3(.080, .332, .425), vec3(.175, .579, .696), water);

    if (mapLayer == 1) {
      land = mix(vec3(.165, .306, .330), vec3(.519, .555, .370), smoothstep(.30, 2.5, elevation));
      land = mix(land, vec3(.787, .745, .569), smoothstep(2.2, 3.5, elevation));
      land *= .49 + .85 * sun;
      float contourCoord = vHeight / .8;
      float contour = abs(fract(contourCoord + .5) - .5);
      land *= 1.0 - (1.0 - smoothstep(.018, .018 + min(.28, fwidth(contourCoord)), contour)) * .24;
    } else if (mapLayer == 2) {
      land = mix(vec3(.085, .154, .180), vec3(.252, .327, .316), smoothstep(.29, 2.8, elevation));
      land *= .64 + .54 * sun;
      land = mix(land, builtColor, built * .98);
    } else {
      land = mix(land, builtColor, built * .70);
    }

    vec3 color = mix(land, waterColor, water * .96);
    if (showGrid) {
      vec2 geographic = vec2(108.30, 33.59) + vUv * vec2(1.15, 1.01);
      vec2 stepGrid = geographic / .1;
      vec2 distance = abs(fract(stepGrid + .5) - .5) / max(fwidth(stepGrid), vec2(.0001));
      float grid = 1.0 - smoothstep(.12, 1.25, min(distance.x, distance.y));
      color = mix(color, vec3(.53, .76, .81), grid * .22);
    }
    gl_FragColor = vec4(color, 1.0);
  }
`;

function decodeElevation(payload) {
  const binary = atob(payload);
  const data = new Uint16Array(binary.length / 2);
  for (let i = 0; i < data.length; ++i) {
    data[i] = binary.charCodeAt(i * 2) + binary.charCodeAt(i * 2 + 1) * 256;
  }
  return data;
}

function elevationAt(data, u, v) {
  const x = T.MathUtils.clamp(u, 0, 1) * (ELEVATION_WIDTH - 1);
  const y = T.MathUtils.clamp(v, 0, 1) * (ELEVATION_HEIGHT - 1);
  const left = Math.floor(x);
  const right = Math.min(ELEVATION_WIDTH - 1, left + 1);
  const top = Math.floor(y);
  const bottom = Math.min(ELEVATION_HEIGHT - 1, top + 1);
  const north = T.MathUtils.lerp(data[left + top * ELEVATION_WIDTH], data[right + top * ELEVATION_WIDTH], x - left);
  const south = T.MathUtils.lerp(data[left + bottom * ELEVATION_WIDTH], data[right + bottom * ELEVATION_WIDTH], x - left);
  return T.MathUtils.lerp(north, south, y - top);
}

function worldPoint(data, lat, lon, clearance = 0) {
  const [u, v] = uvFromGeography(lat, lon);
  return new T.Vector3((u - .5) * widthKm, elevationAt(data, u, v) * elevationScale + clearance, (v - .5) * depthKm);
}

function constructTerrain(data, material) {
  const geometry = new T.PlaneGeometry(widthKm, depthKm, ELEVATION_WIDTH - 1, ELEVATION_HEIGHT - 1);
  geometry.rotateX(-Math.PI / 2);
  const p = geometry.getAttribute('position');
  for (let i = 0; i < data.length; ++i) p.setY(i, data[i] * elevationScale);
  geometry.computeVertexNormals();
  geometry.computeBoundingBox();

  const top = new T.Mesh(geometry, material);
  const darkSkirt = new T.MeshBasicMaterial({color: '#192329', side: T.DoubleSide, toneMapped: false});
  const sides = [];
  const rim = [];
  const lastX = ELEVATION_WIDTH - 1;
  const lastY = ELEVATION_HEIGHT - 1;
  const perimeter = [
    ...Array.from({length: ELEVATION_WIDTH}, (_, x) => x),
    ...Array.from({length: lastY}, (_, y) => lastX + (y + 1) * ELEVATION_WIDTH),
    ...Array.from({length: lastX}, (_, x) => lastX - x - 1 + lastY * ELEVATION_WIDTH),
    ...Array.from({length: lastY - 1}, (_, y) => (lastY - y - 1) * ELEVATION_WIDTH),
  ];
  for (let i = 0; i < perimeter.length; ++i) {
    const a = new T.Vector3().fromBufferAttribute(p, perimeter[i]);
    const b = new T.Vector3().fromBufferAttribute(p, perimeter[(i + 1) % perimeter.length]);
    const baseA = new T.Vector3(a.x, -.33, a.z);
    const baseB = new T.Vector3(b.x, -.33, b.z);
    sides.push(...a, ...baseA, ...b, ...baseA, ...baseB, ...b);
    rim.push(a.add(new T.Vector3(0, .08, 0)));
  }
  const wall = new T.BufferGeometry();
  wall.setAttribute('position', new T.Float32BufferAttribute(sides, 3));
  const trim = new T.LineLoop(
    new T.BufferGeometry().setFromPoints(rim),
    new T.LineBasicMaterial({color: '#77989c', transparent: true, opacity: .65, toneMapped: false}),
  );
  return {top, wall: new T.Mesh(wall, darkSkirt), trim};
}

function createPin() {
  const ring = new T.Mesh(new T.RingGeometry(.78, 1, 44), new T.MeshBasicMaterial({
    color: '#b8fbff', side: T.DoubleSide, transparent: true, opacity: .8, depthTest: false, toneMapped: false,
  }));
  ring.rotation.x = -Math.PI / 2;
  ring.renderOrder = 5;
  const point = new T.Mesh(new T.SphereGeometry(.22, 12, 8), new T.MeshBasicMaterial({
    color: '#e2fcff', depthTest: false, toneMapped: false,
  }));
  point.renderOrder = 6;
  const group = new T.Group();
  group.add(ring, point);
  return group;
}

function loadCover(url, fallback, renderer) {
  const fallbackMap = new T.DataTexture(new Uint8Array([...fallback, 255]), 1, 1);
  fallbackMap.needsUpdate = true;
  const result = {value: fallbackMap};
  new T.TextureLoader().load(url, texture => {
    texture.anisotropy = Math.min(renderer.capabilities.getMaxAnisotropy(), 8);
    result.value = texture;
    fallbackMap.dispose();
  });
  return result;
}

function niceRuler(pixelSpan, unitsPerPixel) {
  const candidate = pixelSpan * unitsPerPixel;
  const power = 10 ** Math.floor(Math.log10(candidate));
  const km = [5, 2, 1].find(size => size * power <= candidate) * power;
  return {width: km / unitsPerPixel, label: km >= 1 ? km + ' km' : Math.round(km * 1000) + ' m'};
}

export function createEarthLocal(renderer, canvas, maps, onPick) {
  const elevation = decodeElevation(ELEVATION);
  const coarseCover = loadCover(LAND_COVER, [142, 0, 0], renderer);
  const fineCover = loadCover(CITY_COVER, [142, 0, 0], renderer);
  const scene = new T.Scene();
  const [left, top] = uvFromGeography(CITY_COVER_BOUNDS.maxLat, CITY_COVER_BOUNDS.minLon);
  const [right, bottom] = uvFromGeography(CITY_COVER_BOUNDS.minLat, CITY_COVER_BOUNDS.maxLon);
  const material = new T.ShaderMaterial({
    vertexShader,
    fragmentShader,
    uniforms: {
      landCover: coarseCover, cityCover: fineCover,
      cityRect: {value: new T.Vector4(left, 1 - bottom, right, 1 - top)},
      cityDetail: {value: 0},
      mapLayer: {value: 0},
      showGrid: {value: false},
    },
  });
  const terrain = constructTerrain(elevation, material);
  const selectionPin = createPin();
  scene.add(terrain.top, terrain.wall, terrain.trim, selectionPin);

  const camera = new T.OrthographicCamera(-70, 70, 50, -50, .1, 750);
  camera.position.set(-36, 148, 125);
  const controls = new OrbitControls(camera, canvas);
  controls.enabled = false;
  controls.enableDamping = true;
  controls.enablePan = false;
  controls.dampingFactor = .19;
  controls.zoomSpeed = 1.04;
  controls.minZoom = .35;
  controls.maxZoom = 10;
  controls.minPolarAngle = .025;
  controls.maxPolarAngle = Math.PI * .474;
  const scratch = new T.Vector3();
  const ray = new T.Raycaster();
  const pointer = new T.Vector2();
  let gesture;
  let previousView;
  let previousLayer;
  let ready = false;
  let width = 1, height = 1;
  let horizontalKm = 128;
  let cameraMotion;
  const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');
  controls.addEventListener('start', () => { cameraMotion = undefined; });
  const anchors = EARTH_LOCAL_PLACES.map(({id, title, lat, lon, localOnly}) => ({
    id, name: title, color: placeStyles[id][0], offset: placeStyles[id][1],
    position: worldPoint(elevation, lat, lon, .16), localOnly,
  }));
  const pinAnchor = new T.Vector3();

  function coordinate(state) {
    const fallback = EARTH_LOCAL_PLACES[0];
    return [
      Number.isFinite(state.earthLocalLat) ? T.MathUtils.clamp(state.earthLocalLat, minLat, maxLat) : fallback.lat,
      Number.isFinite(state.earthLocalLon) ? T.MathUtils.clamp(state.earthLocalLon, minLon, maxLon) : fallback.lon,
    ];
  }

  function size(w, h) {
    width = Math.max(1, w || 1);
    height = Math.max(1, h || 1);
    const aspect = width / height;
    const fittedWidth = Math.max(horizontalKm, horizontalKm * .83 * aspect);
    camera.left = -fittedWidth / 2;
    camera.right = fittedWidth / 2;
    camera.top = fittedWidth / aspect / 2;
    camera.bottom = -camera.top;
    camera.updateProjectionMatrix();
  }

  function reset(state, w = width, h = height) {
    const view = state.earthLocalView ?? 'regional';
    previousView = view;
    previousLayer = state.earthLocalLayer;
    const [lat, lon] = coordinate(state);
    const place = EARTH_LOCAL_PLACES.find(site => Math.hypot(lat - site.lat, lon - site.lon) < .0001);
    const detail = view === 'detail';
    const target = detail ? worldPoint(elevation, lat, lon) : new T.Vector3(0, 1.7, .2);
    const span = detail ? place?.spanKm ?? 20 : 127;
    const direction = state.earthLocalLayer === 'city' ? cityDirection : (detail ? detailDirection : regionalDirection);
    const position = target.clone().addScaledVector(direction, 174);
    const currentSpan = horizontalKm / camera.zoom;
    camera.zoom = 1;
    if (ready && !reducedMotion.matches &&
        (controls.target.distanceToSquared(target) > .005 || camera.position.distanceToSquared(position) > .005 ||
         Math.abs(currentSpan - span) > .08)) {
      cameraMotion = {
        started: performance.now(), target, position, span, currentSpan,
        fromTarget: controls.target.clone(), fromPosition: camera.position.clone(),
      };
      horizontalKm = currentSpan;
    } else {
      cameraMotion = undefined;
      controls.target.copy(target);
      camera.position.copy(position);
      horizontalKm = span;
    }
    size(w, h);
    controls.update();
    ready = true;
  }

  function advanceCamera() {
    if (!cameraMotion) return;
    const {started, target, position, span, currentSpan, fromTarget, fromPosition} = cameraMotion;
    const t = Math.min(1, (performance.now() - started) / 680);
    const easing = 1 - (1 - t) ** 3;
    controls.target.lerpVectors(fromTarget, target, easing);
    camera.position.lerpVectors(fromPosition, position, easing);
    horizontalKm = Math.exp(T.MathUtils.lerp(Math.log(currentSpan), Math.log(span), easing));
    size(width, height);
    if (t === 1) cameraMotion = undefined;
  }

  function project({id, name, color, offset, position}) {
    scratch.copy(position).project(camera);
    return {
      id, name, color, offset,
      x: (scratch.x + 1) * width * .5,
      y: (1 - scratch.y) * height * .5,
      visible: Math.abs(scratch.x) < .96 && Math.abs(scratch.y) < .88 && scratch.z >= -1 && scratch.z <= 1,
    };
  }

  function beginPick(event) {
    if (!controls.enabled || !event.isPrimary || event.button !== 0) return;
    gesture = {x: event.clientX, y: event.clientY};
  }
  function endPick(event) {
    const start = gesture;
    gesture = undefined;
    if (!start || !controls.enabled || Math.hypot(event.clientX - start.x, event.clientY - start.y) > 5) return;
    const rect = canvas.getBoundingClientRect();
    pointer.set((event.clientX - rect.left) / rect.width * 2 - 1, 1 - (event.clientY - rect.top) / rect.height * 2);
    ray.setFromCamera(pointer, camera);
    const hit = ray.intersectObject(terrain.top, false)[0];
    if (!hit) return;
    const lon = centerLon + hit.point.x / widthKm * (maxLon - minLon);
    const lat = centerLat - hit.point.z / depthKm * (maxLat - minLat);
    onPick?.(lat, lon);
  }
  canvas.addEventListener('pointerdown', beginPick);
  canvas.addEventListener('pointerup', endPick);
  canvas.addEventListener('pointercancel', () => { gesture = undefined; });

  return {
    setEnabled(on) {
      controls.enabled = on;
      if (!on) {
        gesture = undefined;
        cameraMotion = undefined;
        ready = false;
      }
    },
    setInteraction(mode) {
      const pan = mode === 'pan';
      controls.enablePan = pan;
      controls.mouseButtons.LEFT = pan ? T.MOUSE.PAN : T.MOUSE.ROTATE;
      controls.touches.ONE = pan ? T.TOUCH.PAN : T.TOUCH.ROTATE;
    },
    reset,
    zoom(factor) {
      cameraMotion = undefined;
      camera.zoom = T.MathUtils.clamp(camera.zoom * factor, controls.minZoom, controls.maxZoom);
      camera.updateProjectionMatrix();
    },
    render(state, w, h) {
      if (!ready || (state.earthLocalView ?? 'regional') !== previousView || state.earthLocalLayer !== previousLayer) {
        reset(state, w, h);
      } else if (width !== w || height !== h) size(w, h);
      advanceCamera();
      const [lat, lon] = coordinate(state);
      const [u, v] = uvFromGeography(lat, lon);
      const elevationM = Math.round(elevationAt(elevation, u, v) / 10) * 10;
      const kmPerPixel = (camera.right - camera.left) / camera.zoom / width;
      material.uniforms.mapLayer.value = layerIndexes[state.earthLocalLayer] ?? 0;
      material.uniforms.showGrid.value = Boolean(state.earthLocalGrid);
      material.uniforms.cityDetail.value = fineCover.value.isDataTexture ? 0 : 1 - T.MathUtils.smoothstep(kmPerPixel, .05, .12);
      selectionPin.position.copy(worldPoint(elevation, lat, lon, Math.max(.12, kmPerPixel * 1.4)));
      selectionPin.scale.setScalar(Math.max(.069, kmPerPixel * 8.5));
      pinAnchor.copy(selectionPin.position);
      controls.update();
      renderer.render(scene, camera);
      const markers = anchors.map(anchor => {
        const marker = project(anchor);
        marker.visible &&= !anchor.localOnly || kmPerPixel < .075;
        return marker;
      });
      const picked = EARTH_LOCAL_PLACES.find(site => Math.hypot(lat - site.lat, lon - site.lon) < .00025);
      const pinLabel = project({
        id: 'earth-local-pin', name: '选定位置', color: '#bafbff', offset: [9, 10], position: pinAnchor,
      });
      pinLabel.visible &&= !picked;
      markers.push(pinLabel);
      const distanceFromCityKm = Math.hypot((lat - EARTH_LOCAL_PLACES[0].lat) * 111.195,
        (lon - EARTH_LOCAL_PLACES[0].lon) * 111.195 * Math.cos(centerLat * T.MathUtils.DEG2RAD));
      return {
        markers,
        scale: niceRuler(Math.min(136, width * .28), kmPerPixel),
        metrics: {
          lat, lon, elevationM, distanceFromCityKm, place: picked?.id ?? null,
          hasDetail: material.uniforms.cityDetail.value > .01 &&
            lat >= CITY_COVER_BOUNDS.minLat && lat <= CITY_COVER_BOUNDS.maxLat &&
            lon >= CITY_COVER_BOUNDS.minLon && lon <= CITY_COVER_BOUNDS.maxLon,
        },
      };
    },
  };
}
