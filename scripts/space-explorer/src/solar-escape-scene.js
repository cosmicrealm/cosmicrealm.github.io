import {updateOrbit} from './camera-frame.js';
import * as T from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
import {Line2} from 'three/addons/lines/Line2.js';
import {LineGeometry} from 'three/addons/lines/LineGeometry.js';
import {LineMaterial} from 'three/addons/lines/LineMaterial.js';
import {EARTH_RADIUS, SUN_DISTANCE, SUN_RADIUS, TAU} from './dynamics.js';
import {atmosphere, makeEarth} from './planet.js';
import {makeSun} from './sun-visualization.js';
import {SOLAR_ESCAPE_INFO, solarEscapeAt} from './solar-escape-dynamics.js';

const colors = {second: '#79e4f1', third: '#ffbf71'};
const probes = Object.keys(colors);
const neptuneRadius = 30.069;
const day = 86_400;
const cameraDirections = {
  earth: new T.Vector3(.70, 1.48, -.47).normalize(),
  solar: new T.Vector3(.22, 1.10, -.73).normalize(),
};
const up = new T.Vector3(0, 1, 0);
const earthRadiusAu = EARTH_RADIUS / SUN_DISTANCE;
const sunRadiusAu = SUN_RADIUS / SUN_DISTANCE;

function line(points, color, opacity, lineWidth = 1) {
  const geometry = new LineGeometry();
  geometry.setPositions(points.flatMap(vector => vector.toArray()));
  const material = new LineMaterial({
    color, opacity, linewidth: lineWidth, transparent: true, depthWrite: false, toneMapped: false,
  });
  return new Line2(geometry, material);
}

function ring(radius, color, opacity) {
  const points = Array.from({length: 257}, (_, index) => {
    const angle = index / 256 * TAU;
    return new T.Vector3(Math.cos(angle) * radius, 0, Math.sin(angle) * radius);
  });
  return line(points, color, opacity);
}

function markerTexture(shape) {
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = 64;
  const ctx = canvas.getContext('2d');
  const glow = ctx.createRadialGradient(32, 32, 3, 32, 32, 31);
  glow.addColorStop(0, 'rgba(255,255,255,.75)');
  glow.addColorStop(.43, 'rgba(255,255,255,.26)');
  glow.addColorStop(1, 'rgba(255,255,255,0)');
  ctx.fillStyle = glow;
  ctx.fillRect(0, 0, 64, 64);
  ctx.fillStyle = '#fff';
  ctx.beginPath();
  if (shape === 'diamond') {
    ctx.moveTo(32, 22);
    ctx.lineTo(42, 32);
    ctx.lineTo(32, 42);
    ctx.lineTo(22, 32);
    ctx.closePath();
  } else ctx.arc(32, 32, shape === 'dot' ? 7 : 9, 0, TAU);
  ctx.fill();
  return new T.CanvasTexture(canvas);
}

function makeMarker(scene, map, id, name, color, offset, size = 24) {
  const sprite = new T.Sprite(new T.SpriteMaterial({
    map, color, transparent: true, depthWrite: false, depthTest: false, toneMapped: false,
  }));
  sprite.renderOrder = 3;
  scene.add(sprite);
  return {id, name, color, offset, size, sprite};
}

function globe(maps) {
  const earth = makeEarth(maps, 1, 80);
  const air = atmosphere(1);
  earth.group.add(air);
  earth.air = air;
  return earth;
}

function setEarthLight(earth, light) {
  earth.surface.material.uniforms.lightDir.value.copy(light);
  earth.air.material.uniforms.lightDir.value.copy(light);
}

function coordinate(values, units = 1) {
  return new T.Vector3(...values).multiplyScalar(1 / units);
}

function makeTrajectory(scene, {start, end, id, frame, units}) {
  const count = frame === 'near' ? 360 : 900;
  const positions = Array.from({length: count + 1}, (_, index) => {
    const state = solarEscapeAt(T.MathUtils.lerp(start, end, index / count));
    return coordinate(state[frame][id], units);
  });
  const guide = line(positions, colors[id], id === 'second' ? .36 : .41, 1.1);
  const haze = line(positions, colors[id], .17, 6.3);
  const traveled = line(positions, colors[id], .98, 2.3);
  haze.renderOrder = 1;
  traveled.renderOrder = id === 'second' ? 2.1 : 2;
  scene.add(guide, haze, traveled);
  return {
    show(progress) {
      const fraction = T.MathUtils.clamp((progress - start) / (end - start), 0, 1);
      haze.geometry.instanceCount = traveled.geometry.instanceCount = Math.floor(fraction * count);
    },
  };
}

function makeEarthScene(maps, textures, boundary) {
  const scene = new T.Scene();
  const earth = globe(maps);
  setEarthLight(earth, new T.Vector3(-.55, .72, .13).normalize());
  scene.add(earth.group);
  const tracks = Object.fromEntries(probes.map(id => [id,
    makeTrajectory(scene, {id, frame: 'near', units: EARTH_RADIUS, start: 0, end: boundary})]));
  const markers = [
    makeMarker(scene, textures.dot, 'earth', '地球', '#98cfff', [-19, 12], 20),
    makeMarker(scene, textures.circle, 'second', '二速探测器', colors.second, [-67, 12]),
    makeMarker(scene, textures.diamond, 'third', '三速探测器', colors.third, [12, -25]),
  ];
  for (const marker of markers) if (marker.id === 'earth') marker.sprite.material.opacity = .50;
  const positions = [new T.Vector3(), new T.Vector3()];
  return {
    scene, markers, positions,
    update(metrics) {
      const progress = Math.min(metrics.progress, boundary);
      const local = progress === metrics.progress ? metrics : solarEscapeAt(progress);
      earth.group.rotation.y = local.elapsedSeconds / (day * .99727) * TAU;
      probes.forEach((id, i) => {
        const position = positions[i];
        position.fromArray(local.near[id]).multiplyScalar(1 / EARTH_RADIUS);
        markers[i + 1].sprite.position.copy(position);
        tracks[id].show(progress);
      });
    },
  };
}

function makeSolarScene(maps, textures) {
  const scene = new T.Scene();
  const sun = makeSun(1);
  const earth = globe(maps);
  scene.add(sun.group, earth.group);
  scene.add(ring(1, '#7bb4e3', .35));
  const outerGuides = new T.Group();
  for (const radius of [5.203, 9.537, 19.191]) outerGuides.add(ring(radius, '#5d7d9e', .28));
  outerGuides.add(ring(neptuneRadius, '#8198c3', .48));
  scene.add(outerGuides);

  const tracks = {
    second: makeTrajectory(scene, {id: 'second', frame: 'far', units: 1, start: 0, end: SOLAR_ESCAPE_INFO.secondOrbit.firstLapProgress}),
    third: makeTrajectory(scene, {id: 'third', frame: 'far', units: 1, start: 0, end: 1}),
  };
  const markers = [
    makeMarker(scene, textures.dot, 'sun', '太阳', '#ffe0a0', [-17, -31], 22),
    makeMarker(scene, textures.dot, 'earth', '地球', '#9abfe2', [-22, 15], 19),
    makeMarker(scene, textures.circle, 'second', '二速探测器', colors.second, [-68, -24]),
    makeMarker(scene, textures.diamond, 'third', '三速探测器', colors.third, [12, -24]),
    makeMarker(scene, textures.dot, 'neptune', '海王星轨道 · 30 AU', '#a9b8df', [-50, 13], 18),
  ];
  const cross = solarEscapeAt(SOLAR_ESCAPE_INFO.neptuneProgress).far.third;
  const referenceAngle = Math.atan2(cross[2], cross[0]) + .27;
  markers[4].sprite.position.set(neptuneRadius * Math.cos(referenceAngle), 0, neptuneRadius * Math.sin(referenceAngle));
  markers[1].sprite.material.opacity = .64;
  markers[4].sprite.material.opacity = .69;
  const last = coordinate(solarEscapeAt(1).far.third);
  const beforeLast = coordinate(solarEscapeAt(.997).far.third);
  const exitArrow = new T.ArrowHelper(beforeLast.sub(last).negate().normalize(), last, 1, colors.third);
  exitArrow.visible = false;
  scene.add(exitArrow);
  const earthLight = new T.Vector3();

  return {
    scene, markers,
    objects: {sun, earth, exitArrow},
    update(metrics, outer) {
      const {elapsedSeconds} = metrics;
      sun.update(elapsedSeconds / day);
      earth.group.position.fromArray(metrics.earth);
      earth.group.rotation.y = elapsedSeconds / (.99727 * day) * TAU;
      earthLight.copy(earth.group.position).negate().normalize();
      setEarthLight(earth, earthLight);
      markers[1].sprite.position.copy(earth.group.position);
      probes.forEach((id, index) => {
        markers[index + 2].sprite.position.fromArray(metrics.far[id]);
        tracks[id].show(metrics.progress);
      });
      outerGuides.visible = markers[4].sprite.visible = outer;
    },
  };
}

function makeOrbitInset(renderer, texture) {
  const scene = new T.Scene();
  const camera = new T.OrthographicCamera(-1, 1, 1, -1, .01, 20);
  camera.position.set(0, 8, -3.2);
  camera.lookAt(0, 0, 0);
  const sun = makeSun(.123);
  const movingProbe = makeMarker(scene, texture, 'second', '', colors.second, [0, 0]).sprite;
  const track = makeTrajectory(scene, {
    id: 'second', frame: 'far', units: 1, start: 0, end: SOLAR_ESCAPE_INFO.secondOrbit.firstLapProgress,
  });
  scene.add(sun.group, ring(1, '#6a91ba', .32));

  const labelCanvas = document.createElement('canvas');
  labelCanvas.width = 220;
  labelCanvas.height = 36;
  const ctx = labelCanvas.getContext('2d');
  ctx.font = '600 22px system-ui, sans-serif';
  ctx.textBaseline = 'middle';
  ctx.fillStyle = '#bfe9f5';
  ctx.fillText('二速绕日近景', 0, 18);
  const labelTexture = new T.CanvasTexture(labelCanvas);
  labelTexture.colorSpace = T.SRGBColorSpace;
  const label = new T.Sprite(new T.SpriteMaterial({
    map: labelTexture, transparent: true, depthTest: false, depthWrite: false, toneMapped: false,
  }));
  label.renderOrder = 5;
  scene.add(label);
  const viewport = new T.Vector4(), scissor = new T.Vector4(), color = new T.Color();
  const screen = new T.Vector3();

  return {
    render(width, height, metrics) {
      const insetWidth = Math.min(226, Math.floor(width * .42));
      const insetHeight = Math.min(147, Math.round(insetWidth * .73));
      const viewportLeft = width - insetWidth - (width < 720 ? 11 : 21);
      const insetTop = width < 650 ? 162 : 68;
      const viewportBottom = height - insetHeight - insetTop;
      if (insetWidth < 105 || viewportBottom < 92) return;
      const spanY = 2.83;
      const spanX = spanY * (insetWidth - 2) / (insetHeight - 2);
      camera.left = -spanX / 2;
      camera.right = spanX / 2;
      camera.top = spanY / 2 + .20;
      camera.bottom = -spanY / 2 + .20;
      camera.updateProjectionMatrix();
      camera.updateMatrixWorld();

      const worldPerPixel = spanY / (insetHeight - 2);
      screen.set(44 / insetWidth, 1 - 30 / insetHeight, 0).unproject(camera);
      label.position.copy(screen);
      label.scale.set(worldPerPixel * 110, worldPerPixel * 18, 1);
      movingProbe.position.fromArray(metrics.far.second);
      movingProbe.scale.setScalar(19 * worldPerPixel);
      track.show(metrics.progress);
      sun.update(metrics.elapsedSeconds / day);

      renderer.getViewport(viewport);
      renderer.getScissor(scissor);
      renderer.getClearColor(color);
      const alpha = renderer.getClearAlpha();
      const scissorTest = renderer.getScissorTest();
      renderer.setScissorTest(true);
      renderer.setScissor(viewportLeft, viewportBottom, insetWidth, insetHeight);
      renderer.setClearColor('#3c5771', 1);
      renderer.clear(true, false, false);
      renderer.setViewport(viewportLeft + 1, viewportBottom + 1, insetWidth - 2, insetHeight - 2);
      renderer.setScissor(viewportLeft + 1, viewportBottom + 1, insetWidth - 2, insetHeight - 2);
      renderer.setClearColor('#0a1523', 1);
      renderer.render(scene, camera);
      renderer.setViewport(viewport);
      renderer.setScissor(scissor);
      renderer.setScissorTest(scissorTest);
      renderer.setClearColor(color, alpha);
    },
  };
}

function viewFor(state, metrics) {
  if (['earth', 'solar', 'outer'].includes(state.escapeCamera)) return state.escapeCamera;
  if (metrics.phase === 'earth') return 'earth';
  return metrics.thirdDistanceAu > 5.8 ? 'outer' : 'solar';
}

function niceScale(worldPerPixel, width, isEarth) {
  const units = isEarth ? EARTH_RADIUS : 1;
  const perPixel = worldPerPixel * units;
  const order = 10 ** Math.floor(Math.log10(perPixel * Math.min(125, width * .18)));
  const multiple = Math.min(125, width * .18) * perPixel / order;
  const distance = order * (multiple >= 5 ? 5 : multiple >= 2 ? 2 : 1);
  const label = !isEarth && distance < .01
    ? (distance * SUN_DISTANCE).toLocaleString('zh-CN', {maximumFractionDigits: 0}) + ' km'
    : distance.toLocaleString('zh-CN', {maximumFractionDigits: 3}) + (isEarth ? ' km' : ' AU');
  return {width: distance / perPixel, label};
}

export function createSolarEscapeScene(renderer, canvas, maps) {
  const textures = {circle: markerTexture('circle'), diamond: markerTexture('diamond'), dot: markerTexture('dot')};
  const boundary = SOLAR_ESCAPE_INFO.phaseBoundaryProgress;
  const close = makeEarthScene(maps, textures, boundary);
  const wide = makeSolarScene(maps, textures);
  const inset = makeOrbitInset(renderer, textures.circle);
  const camera = new T.OrthographicCamera(-1, 1, 1, -1, .005, 6000);
  const controls = new OrbitControls(camera, canvas);
  controls.enabled = false;
  controls.enableDamping = true;
  controls.dampingFactor = .17;
  controls.minZoom = .5;
  controls.maxZoom = 18;
  controls.enablePan = true;
  const anchor = new T.Vector3();
  const previousAnchor = new T.Vector3();
  const shift = new T.Vector3();
  const right = new T.Vector3();
  const vertical = new T.Vector3();
  const projected = new T.Vector3();
  let currentView = '';
  let previousCamera = '';
  let previousProgress = 0;

  function frame(view, metrics, width, height, reset, state) {
    const earth = view === 'earth';
    const direction = earth ? cameraDirections.earth : cameraDirections.solar;
    right.crossVectors(up, direction).normalize();
    vertical.crossVectors(direction, right).normalize();
    const points = earth ? close.positions : [wide.markers[3].sprite.position];
    const padding = earth ? 1.4 : 1.48;
    const base = earth ? 1.18 : view === 'outer' ? 2.28 : 1.40;
    let minX = -base, maxX = base, minY = -base, maxY = base;
    for (const point of points) {
      const horizontal = right.dot(point);
      const elevation = vertical.dot(point);
      minX = Math.min(minX, horizontal);
      maxX = Math.max(maxX, horizontal);
      minY = Math.min(minY, elevation);
      maxY = Math.max(maxY, elevation);
    }
    const aspect = Math.max(.01, width / Math.max(height, 1));
    const wideExtent = (maxX - minX) * padding;
    const tallExtent = (maxY - minY) * padding;
    const horizontalExtent = Math.max(wideExtent, tallExtent * aspect);
    const verticalExtent = horizontalExtent / aspect;
    // A slight camera offset keeps the trajectories clear of the lower-left canvas controls.
    anchor.copy(right).multiplyScalar(.5 * (maxX + minX) - .025 * horizontalExtent)
      .addScaledVector(vertical, .5 * (maxY + minY) - .005 * verticalExtent);
    camera.left = -horizontalExtent / 2;
    camera.right = horizontalExtent / 2;
    camera.top = verticalExtent / 2;
    camera.bottom = -verticalExtent / 2;

    if (reset) {
      controls.enableDamping = false;
      controls.update();
      controls.target.copy(anchor);
      camera.position.copy(anchor).addScaledVector(direction, earth ? 2200 : 135);
      camera.zoom = 1;
      controls.enableDamping = true;
    } else {
      shift.subVectors(anchor, previousAnchor);
      camera.position.add(shift);
      controls.target.add(shift);
    }
    previousAnchor.copy(anchor);
    camera.updateProjectionMatrix();
    updateOrbit(controls, state);
  }

  function prepare(state, width, height, reset) {
    const metrics = solarEscapeAt(state.escapeProgress ?? 0);
    const view = viewFor(state, metrics);
    const isLocal = view === 'earth';
    const current = isLocal ? close : wide;
    current.update(metrics, view === 'outer');
    const changedScene = (currentView === 'earth') !== isLocal;
    const changedPreset = previousCamera !== (state.escapeCamera ?? 'auto');
    const jumped = Math.abs(metrics.progress - previousProgress) > .15;
    frame(view, metrics, width, height, reset || !currentView || changedScene || changedPreset || jumped, state);
    currentView = view;
    previousCamera = state.escapeCamera ?? 'auto';
    previousProgress = metrics.progress;
    return {metrics, view, current, isLocal};
  }

  function projectLabels(entries, width, height) {
    return entries.map(({id, name, color, offset, sprite}) => {
      projected.copy(sprite.position).project(camera);
      return {id, name, color, offset,
        x: (projected.x + 1) * width / 2, y: (1 - projected.y) * height / 2,
        visible: sprite.visible && Math.abs(projected.x) < .98 && Math.abs(projected.y) < .94 && Math.abs(projected.z) <= 1,
      };
    });
  }

  return {
    setEnabled(enabled) { controls.enabled = enabled; },
    setInteraction(mode) {
      const pan = mode === 'pan';
      controls.mouseButtons.LEFT = pan ? T.MOUSE.PAN : T.MOUSE.ROTATE;
      controls.touches.ONE = pan ? T.TOUCH.PAN : T.TOUCH.ROTATE;
    },
    zoom(factor) {
      if (!Number.isFinite(factor) || factor <= 0) return;
      camera.zoom = T.MathUtils.clamp(camera.zoom * factor, controls.minZoom, controls.maxZoom);
      camera.updateProjectionMatrix();
    },
    reset(state, width, height) { prepare(state, width, height, true); },
    render(state, width, height) {
      const {metrics, view, current, isLocal} = prepare(state, width, height, false);
      const perPixel = (camera.right - camera.left) / (Math.max(1, width) * camera.zoom);
      for (const {sprite, size} of current.markers) sprite.scale.setScalar(size * perPixel);
      if (!isLocal) {
        const {sun, earth, exitArrow} = wide.objects;
        const trueScale = state.solarScale === 'true';
        const sunRadius = view === 'outer' ? Math.min(.31, 13 * perPixel) : 18 * perPixel;
        const earthRadius = view === 'outer' ? Math.min(.085, 5 * perPixel) : 7 * perPixel;
        sun.group.scale.setScalar(trueScale ? sunRadiusAu : Math.max(sunRadiusAu, sunRadius));
        earth.group.scale.setScalar(trueScale ? earthRadiusAu : Math.max(earthRadiusAu, earthRadius));
        exitArrow.visible = view === 'outer' && metrics.progress >= 1;
        exitArrow.setLength((width < 650 ? 28 : 50) * perPixel, 7 * perPixel, 6 * perPixel);
      }
      renderer.render(current.scene, camera);
      if (!state.immersive && view === 'outer') inset.render(width, height, metrics);
      return {
        metrics: {...metrics, camera: view},
        markers: projectLabels(current.markers, width, height),
        scale: niceScale(perPixel, width, isLocal),
      };
    },
  };
}
