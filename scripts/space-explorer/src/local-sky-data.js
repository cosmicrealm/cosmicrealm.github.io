import {DEG, MOON_RADIUS, SUN_DISTANCE, SUN_RADIUS, wrap} from './dynamics.js';
import {EPHEMERIS_MOON_SOURCE, EPHEMERIS_SOURCE, liveEphemerisAt} from './live-ephemeris.js';
import {BRIGHT_STARS, STAR_CATALOG_SOURCE} from './local-sky-stars.js';

export const SKY_SOURCES = Object.freeze({
  planets: EPHEMERIS_SOURCE,
  moon: EPHEMERIS_MOON_SOURCE,
  stars: STAR_CATALOG_SOURCE,
  coordinates: 'https://aa.usno.navy.mil/faq/alt_az',
});

export const SKY_CARDINALS = Object.freeze([
  {id: 'north', name: '北', azimuth: 0, azimuthDeg: 0},
  {id: 'east', name: '东', azimuth: 90, azimuthDeg: 90},
  {id: 'south', name: '南', azimuth: 180, azimuthDeg: 180},
  {id: 'west', name: '西', azimuth: 270, azimuthDeg: 270},
]);

const namedStars = {
  7588: ['achernar', '水委一'],
  11767: ['polaris', '北极星'],
  21421: ['aldebaran', '毕宿五'],
  24436: ['rigel', '参宿七'],
  24608: ['capella', '五车二'],
  27989: ['betelgeuse', '参宿四'],
  30438: ['canopus', '老人星'],
  32349: ['sirius', '天狼星'],
  37279: ['procyon', '南河三'],
  37826: ['pollux', '北河三'],
  49669: ['regulus', '轩辕十四'],
  54061: ['dubhe', '天枢'],
  60718: ['acrux', '十字架二'],
  65474: ['spica', '角宿一'],
  68702: ['hadar', '马腹一'],
  69673: ['arcturus', '大角星'],
  71683: ['rigil-kentaurus', '南门二 A'],
  80763: ['antares', '心宿二'],
  91262: ['vega', '织女星'],
  97649: ['altair', '牛郎星'],
  102098: ['deneb', '天津四'],
  113368: ['fomalhaut', '北落师门'],
};
export const SKY_STAR_MARKERS = Object.freeze(Object.values(namedStars).map(([id]) => id));

// Reference visual magnitude at 1 AU from both the Sun and the observer, at full phase.
const planetAppearance = {
  mercury: {name: '水星', color: '#dad1c1', magnitudeAtUnitDistance: -0.42},
  venus: {name: '金星', color: '#ffebbf', magnitudeAtUnitDistance: -4.40},
  mars: {name: '火星', color: '#ffad7c', magnitudeAtUnitDistance: -1.52},
  jupiter: {name: '木星', color: '#ffe8c1', magnitudeAtUnitDistance: -9.40},
  saturn: {name: '土星', color: '#f8dd9b', magnitudeAtUnitDistance: -8.88},
  uranus: {name: '天王星', color: '#c4f3ed', magnitudeAtUnitDistance: -7.19},
  neptune: {name: '海王星', color: '#adc7ff', magnitudeAtUnitDistance: -6.87},
};

const earthEquatorialRadiusKm = 6378.137;
const earthEccentricitySquared = 6.69437999014e-3;
const obliquity = 23.43928 * DEG;
const cosObliquity = Math.cos(obliquity);
const sinObliquity = Math.sin(obliquity);

const dot = ([x, y, z], [a, b, c]) => x * a + y * b + z * c;
const cross = ([x, y, z], [a, b, c]) => [y * c - z * b, z * a - x * c, x * b - y * a];
const subtract = ([x, y, z], [a, b, c]) => [x - a, y - b, z - c];
const combine = ([x, y, z], scaleA, [a, b, c], scaleB) => [
  x * scaleA + a * scaleB, y * scaleA + b * scaleB, z * scaleA + c * scaleB,
];
const unit = vector => {
  const length = Math.hypot(...vector);
  return vector.map(coordinate => coordinate / length);
};
const clampCosine = cosine => Math.max(-1, Math.min(1, cosine));

export function skyDirection(azimuthDeg, altitudeDeg) {
  const azimuth = azimuthDeg * DEG;
  const altitude = altitudeDeg * DEG;
  const horizontal = Math.cos(altitude);
  return [horizontal * Math.sin(azimuth), Math.sin(altitude), -horizontal * Math.cos(azimuth)];
}

function observerAt(latitude, longitude, earthGreenwich, earthNorth) {
  const lat = latitude * DEG;
  const lon = longitude * DEG;
  const cosLat = Math.cos(lat);
  const sinLat = Math.sin(lat);
  const cosLon = Math.cos(lon);
  const sinLon = Math.sin(lon);
  const greenwichEast = cross(earthNorth, earthGreenwich);
  const meridian = combine(earthGreenwich, cosLon, greenwichEast, sinLon);
  const radius = earthEquatorialRadiusKm / Math.sqrt(1 - earthEccentricitySquared * sinLat ** 2);
  return {
    east: combine(earthGreenwich, -sinLon, greenwichEast, cosLon),
    north: combine(meridian, -sinLat, earthNorth, cosLat),
    up: combine(meridian, cosLat, earthNorth, sinLat),
    offset: combine(meridian, radius * cosLat, earthNorth, radius * (1 - earthEccentricitySquared) * sinLat),
  };
}

function horizontalCoordinates(direction, basis) {
  const east = dot(direction, basis.east);
  const up = dot(direction, basis.up);
  const north = dot(direction, basis.north);
  const azimuth = wrap(Math.atan2(east, north) / DEG, 360);
  const altitude = Math.atan2(up, Math.hypot(east, north)) / DEG;
  return {azimuth, altitude, azimuthDeg: azimuth, altitudeDeg: altitude, vector: [east, up, -north], visible: altitude >= 0};
}

function positionAboveHorizon(metadata, offsetKm, basis) {
  const distanceKm = Math.hypot(...offsetKm);
  return {...metadata, distanceKm, ...horizontalCoordinates(offsetKm.map(component => component / distanceKm), basis)};
}

function twilightAt(altitude) {
  if (altitude >= 0) return '白昼';
  if (altitude >= -6) return '民用曙暮光';
  if (altitude >= -12) return '航海曙暮光';
  if (altitude >= -18) return '天文曙暮光';
  return '夜间';
}

function bvToColor(bv) {
  if (bv === null) return '#ecefff';
  if (bv < .05) return '#c1d5ff';
  if (bv < .35) return '#e3eaff';
  if (bv < .70) return '#fff4df';
  if (bv < 1.15) return '#ffddb5';
  return '#ffc494';
}

function equatorialDirection(raDeg, decDeg) {
  const ra = raDeg * DEG;
  const dec = decDeg * DEG;
  const horizontal = Math.cos(dec);
  const x = horizontal * Math.cos(ra);
  const y = horizontal * Math.sin(ra);
  const north = Math.sin(dec);
  return [x, -y * sinObliquity + north * cosObliquity, -(y * cosObliquity + north * sinObliquity)];
}

// IAU Galactic frame, expressed in J2000 equatorial coordinates.
const galacticPolePosition = equatorialDirection(192.85948, 27.12825);
const galacticCenterPosition = equatorialDirection(266.4051, -28.936175);

const stars = BRIGHT_STARS.map(([hip, raDeg, decDeg, magnitude, bv]) => {
  const [id, name] = namedStars[hip] || [`hip-${hip}`, `HIP ${hip}`];
  const position = equatorialDirection(raDeg, decDeg);
  return {id, name, named: Boolean(namedStars[hip]), magnitude, color: bvToColor(bv), position};
});

/** Geometric sky for a UTC instant, WGS84 latitude and east-positive longitude. */
export function getLocalSky({latitude, longitude, epochMs = Date.now()}) {
  if (!Number.isFinite(latitude) || Math.abs(latitude) > 90 || !Number.isFinite(longitude) || Math.abs(longitude) > 180) {
    throw new RangeError('Enter latitude between −90° and 90° and longitude between −180° and 180°');
  }

  const ephemeris = liveEphemerisAt(epochMs);
  const basis = observerAt(latitude, longitude, ephemeris.earthGreenwich, ephemeris.earthNorth);
  const earthToBody = heliocentric => subtract(heliocentric, ephemeris.planets.earth).map(coordinate => coordinate * SUN_DISTANCE);
  const sunPosition = earthToBody(ephemeris.planets.sun);
  const moonPosition = ephemeris.moon;
  const observerToSun = subtract(sunPosition, basis.offset);
  const observerToMoon = subtract(moonPosition, basis.offset);
  const moonPhaseCosine = clampCosine(dot(unit(subtract(sunPosition, moonPosition)), unit(subtract(basis.offset, moonPosition))));
  const moonPhaseDeg = Math.acos(moonPhaseCosine) / DEG;
  const sun = positionAboveHorizon({id: 'sun', name: '太阳', color: '#fff2ce', magnitude: -26.74}, observerToSun, basis);
  const moon = positionAboveHorizon({
    id: 'moon', name: '月球', color: '#f1ede3',
    magnitude: -12.74 + .026 * moonPhaseDeg + 4e-9 * moonPhaseDeg ** 4,
    illumination: (1 + moonPhaseCosine) / 2,
  }, observerToMoon, basis);
  sun.angularRadius = Math.asin(SUN_RADIUS / sun.distanceKm) / DEG;
  moon.angularRadius = Math.asin(MOON_RADIUS / moon.distanceKm) / DEG;

  const planets = Object.entries(planetAppearance).map(([id, {name, color, magnitudeAtUnitDistance}]) => {
    const heliocentric = ephemeris.planets[id];
    const rangeAu = Math.hypot(...heliocentric);
    const offset = subtract(earthToBody(heliocentric), basis.offset);
    // The Lambert phase function approximates brightness; it omits Saturn's rings.
    const phase = Math.acos(clampCosine(dot(unit(heliocentric), unit(offset))));
    const phaseLight = (Math.sin(phase) + (Math.PI - phase) * Math.cos(phase)) / Math.PI;
    const magnitude = magnitudeAtUnitDistance + 5 * Math.log10(rangeAu * Math.hypot(...offset) / SUN_DISTANCE)
      - 2.5 * Math.log10(Math.max(.001, phaseLight));
    return positionAboveHorizon({id, name, color, magnitude}, offset, basis);
  });

  const localStars = stars.map(({position, ...metadata}) => ({
    ...metadata,
    ...horizontalCoordinates(position, basis),
  }));

  const galacticPole = horizontalCoordinates(galacticPolePosition, basis).vector;
  const galacticCenter = horizontalCoordinates(galacticCenterPosition, basis).vector;
  return {
    latitude, longitude, epochMs, sun, moon, planets, stars: localStars, galacticPole, galacticCenter,
    groundAngle: 0, twilight: twilightAt(sun.altitude),
  };
}
