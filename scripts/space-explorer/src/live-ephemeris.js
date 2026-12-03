import {DEG, SUN_DISTANCE, TAU, wrap} from './dynamics.js';

export const EPHEMERIS_SOURCE = 'https://ssd.jpl.nasa.gov/planets/approx_pos.html';
export const EPHEMERIS_MOON_SOURCE = 'https://ntrs.nasa.gov/citations/19890007522';
export const EPHEMERIS_SOLAR_SOURCE = 'https://repository.library.noaa.gov/view/noaa/49337';

// JPL Table 1 bases and rates per Julian century for a, e, I, L, perihelion, node.
// Axes of the published elements refer to the mean J2000 ecliptic and equinox.
const elements = {
  mercury: [
    [.38709927, .20563593, 7.00497902, 252.25032350, 77.45779628, 48.33076593],
    [.00000037, .00001906, -.00594749, 149472.67411175, .16047689, -.12534081],
  ],
  venus: [
    [.72333566, .00677672, 3.39467605, 181.97909950, 131.60246718, 76.67984255],
    [.00000390, -.00004107, -.00078890, 58517.81538729, .00268329, -.27769418],
  ],
  earth: [
    [1.00000261, .01671123, -.00001531, 100.46457166, 102.93768193, 0],
    [.00000562, -.00004392, -.01294668, 35999.37244981, .32327364, 0],
  ],
  mars: [
    [1.52371034, .09339410, 1.84969142, -4.55343205, -23.94362959, 49.55953891],
    [.00001847, .00007882, -.00813131, 19140.30268499, .44441088, -.29257343],
  ],
  jupiter: [
    [5.20288700, .04838624, 1.30439695, 34.39644051, 14.72847983, 100.47390909],
    [-.00011607, -.00013253, -.00183714, 3034.74612775, .21252668, .20469106],
  ],
  saturn: [
    [9.53667594, .05386179, 2.48599187, 49.95424423, 92.59887831, 113.66242448],
    [-.00125060, -.00050991, .00193609, 1222.49362201, -.41897216, -.28867794],
  ],
  uranus: [
    [19.18916464, .04725744, .77263783, 313.23810451, 170.95427630, 74.01692503],
    [-.00196176, -.00004397, -.00242939, 428.48202785, .40805281, .04240589],
  ],
  neptune: [
    [30.06992276, .00859048, 1.77004347, -55.12002969, 44.96476227, 131.78422574],
    [.00026291, .00005105, .00035372, 218.45945325, -.32241464, -.00508664],
  ],
};

const dayMs = 86_400_000;
const j2000Ms = Date.UTC(2000, 0, 1, 12);
const firstEpochMs = Date.UTC(1800, 0, 1);
const endEpochMs = Date.UTC(2051, 0, 1);
const modernEpochMs = Date.UTC(1972, 0, 1);
const earthEquatorialRadiusKm = 6378.137;
const moonBarycenterRatio = 1 / 82.300569;
const degreesSigned = value => wrap(value + 180, 360) - 180;
const sinDegrees = value => Math.sin(value * DEG);
const cosDegrees = value => Math.cos(value * DEG);

function elementsAt(centuries, [base, rate]) {
  return base.map((value, index) => value + rate[index] * centuries);
}

function planetPosition(orbit) {
  const [, e, , longitude, perihelion] = orbit;
  const mean = degreesSigned(longitude - perihelion) * DEG;
  let eccentric = mean + e * Math.sin(mean);
  for (let index = 0; index < 5; index++) {
    eccentric -= (eccentric - e * Math.sin(eccentric) - mean) / (1 - e * Math.cos(eccentric));
  }
  return eclipticOrbitPoint(orbit, eccentric);
}

function eclipticOrbitPoint([axis, e, inclinationDeg, , perihelion, nodeDeg], eccentric) {
  const orbitX = axis * (Math.cos(eccentric) - e);
  const orbitY = axis * Math.sqrt(1 - e * e) * Math.sin(eccentric);
  const arg = (perihelion - nodeDeg) * DEG;
  const node = nodeDeg * DEG;
  const tilt = inclinationDeg * DEG;
  const alongNode = orbitX * Math.cos(arg) - orbitY * Math.sin(arg);
  const acrossNode = orbitX * Math.sin(arg) + orbitY * Math.cos(arg);
  return [
    alongNode * Math.cos(node) - acrossNode * Math.cos(tilt) * Math.sin(node),
    acrossNode * Math.sin(tilt),
    -(alongNode * Math.sin(node) + acrossNode * Math.cos(tilt) * Math.cos(node)),
  ];
}

function lunarPosition(centuries) {
  const t = centuries;
  // Astronomical Almanac short lunar theory, published by NASA in Appendix H.
  const anomaly = 134.9 + 477198.85 * t;
  const evection = 259.2 - 413335.38 * t;
  const variation = 235.7 + 890534.23 * t;
  const doubleAnomaly = 269.9 + 954397.70 * t;
  const longitudeOfDate = 218.32 + 481267.883 * t
    + 6.29 * sinDegrees(anomaly) - 1.27 * sinDegrees(evection)
    + .66 * sinDegrees(variation) + .21 * sinDegrees(doubleAnomaly)
    - .19 * sinDegrees(357.5 + 35999.05 * t) - .11 * sinDegrees(186.6 + 966404.05 * t);
  const latitude = 5.13 * sinDegrees(93.3 + 483202.03 * t)
    + .28 * sinDegrees(228.2 + 960400.87 * t)
    - .28 * sinDegrees(318.3 + 6003.18 * t) - .17 * sinDegrees(217.6 - 407332.20 * t);
  const parallax = .9508 + .0518 * cosDegrees(anomaly) + .0095 * cosDegrees(evection)
    + .0078 * cosDegrees(variation) + .0028 * cosDegrees(doubleAnomaly);
  // Remove the leading equinox precession to put the short lunar series in the
  // same fixed orientation as the planets. The small plane tilt is neglected.
  const longitude = wrap(longitudeOfDate - (1.3970 + .00031 * t) * t, 360);
  const rangeKm = earthEquatorialRadiusKm / sinDegrees(parallax);
  const planarRangeKm = rangeKm * cosDegrees(latitude);
  return [planarRangeKm * cosDegrees(longitude), rangeKm * sinDegrees(latitude), -planarRangeKm * sinDegrees(longitude)];
}

function timesAt(epochMs) {
  if (!Number.isFinite(epochMs) || epochMs < firstEpochMs || epochMs >= endEpochMs) {
    throw new RangeError('The offline ephemeris supports calendar years 1800 through 2050');
  }
  const utcDays = (epochMs - j2000Ms) / dayMs;
  // The current TT−UTC offset keeps the clock consistent with the JPL element
  // timescale to the precision of this short model (TDB–TT stays below 2 ms).
  const dynamicalDays = utcDays + (epochMs >= modernEpochMs ? 69_184 / dayMs : 0);
  return {utcDays, dynamicalDays, centuries: dynamicalDays / 36525};
}

function subsolarAt(dynamicalDays, siderealDegrees) {
  const anomaly = 357.529 + .98560028 * dynamicalDays;
  const meanLongitude = 280.459 + .98564736 * dynamicalDays;
  const longitude = (meanLongitude + 1.915 * sinDegrees(anomaly) + .020 * sinDegrees(2 * anomaly)) * DEG;
  const obliquity = (23.439 - .00000036 * dynamicalDays) * DEG;
  const rightAscension = Math.atan2(Math.cos(obliquity) * Math.sin(longitude), Math.cos(longitude)) / DEG;
  return {
    subsolarLongitudeDeg: degreesSigned(rightAscension - siderealDegrees),
    subsolarLatitudeDeg: Math.asin(Math.sin(obliquity) * Math.sin(longitude)) / DEG,
  };
}

function earthOrientationAt(utcDays, centuries) {
  const utcCenturies = utcDays / 36525;
  const siderealDegrees = wrap(280.46061837 + 360.98564736629 * utcDays
    + utcCenturies ** 2 * (.000387933 - utcCenturies / 38710000), 360);
  const earthSpinRadians = siderealDegrees * DEG;
  const t = centuries;
  // IAU 1976 mean equator and equinox precession, date back to J2000.
  const arcsecond = DEG / 3600;
  const zeta = t * (2306.2181 + t * (.30188 + t * .017998)) * arcsecond;
  const z = t * (2306.2181 + t * (1.09468 + t * .018203)) * arcsecond;
  const theta = t * (2004.3109 - t * (.42665 + t * .041833)) * arcsecond;
  const obliquity = 23.43928 * DEG;
  const toScene = ([x, y, up]) => {
    const alongZ = x * Math.cos(z) + y * Math.sin(z);
    const acrossZ = -x * Math.sin(z) + y * Math.cos(z);
    const alongTheta = alongZ * Math.cos(theta) + up * Math.sin(theta);
    const eqNorth = -alongZ * Math.sin(theta) + up * Math.cos(theta);
    const eqX = alongTheta * Math.cos(zeta) + acrossZ * Math.sin(zeta);
    const eqY = -alongTheta * Math.sin(zeta) + acrossZ * Math.cos(zeta);
    return [
      eqX,
      -eqY * Math.sin(obliquity) + eqNorth * Math.cos(obliquity),
      -(eqY * Math.cos(obliquity) + eqNorth * Math.sin(obliquity)),
    ];
  };
  return {
    siderealDegrees,
    earthSpinRadians,
    earthGreenwich: toScene([Math.cos(earthSpinRadians), Math.sin(earthSpinRadians), 0]),
    earthNorth: toScene([0, 0, 1]),
  };
}

/**
 * One UTC instant. Planets are heliocentric AU and the Moon is geocentric km.
 * All vectors use the scene's fixed J2000 ecliptic axes: x, north, −y.
 */
export function liveEphemerisAt(epochMs = Date.now()) {
  const {utcDays, dynamicalDays, centuries} = timesAt(epochMs);
  const {siderealDegrees, ...orientation} = earthOrientationAt(utcDays, centuries);
  const moon = lunarPosition(centuries);
  const planets = {sun: [0, 0, 0]};
  for (const [name, orbit] of Object.entries(elements)) planets[name] = planetPosition(elementsAt(centuries, orbit));
  // The published planet elements are for the Earth–Moon barycenter.
  planets.earth = planets.earth.map((value, index) => value - moon[index] * moonBarycenterRatio / SUN_DISTANCE);
  return {
    epochMs, planets, moon, ...orientation, ...subsolarAt(dynamicalDays, siderealDegrees),
    source: EPHEMERIS_SOURCE,
  };
}

/**
 * Sample the approximate instantaneous heliocentric orbit in AU for a LineLoop.
 * Earth's outline follows the Earth–Moon barycenter, as in the published fit.
 */
export function livePlanetOrbit(id, epochMs, steps = 128) {
  const {centuries} = timesAt(epochMs);
  if (id === 'sun') return [];
  if (!Object.hasOwn(elements, id) || !Number.isInteger(steps) || steps < 3) {
    throw new RangeError('Orbit sampling expects a planet and at least three steps');
  }
  const orbit = elementsAt(centuries, elements[id]);
  return Array.from({length: steps}, (_, index) => eclipticOrbitPoint(orbit, index * TAU / steps));
}

/**
 * Rotate an Earth-centered relative vector so +X points away from the Sun.
 * Use the ecliptic north projected perpendicular to the Sun line for +Y.
 * Rotation preserves the input vector units.
 */
export function toEarthSunFrame(vector, earthVector) {
  const earthRange = Math.hypot(...earthVector);
  const [earthX, earthY, earthZ] = earthVector.map(value => value / earthRange);
  const planarRange = Math.hypot(earthX, earthZ);
  const sideX = -earthZ / planarRange;
  const sideZ = earthX / planarRange;
  const [x, y, z] = vector;
  return [
    x * earthX + y * earthY + z * earthZ,
    -x * earthY * sideZ + y * planarRange + z * earthY * sideX,
    x * sideX + z * sideZ,
  ];
}
