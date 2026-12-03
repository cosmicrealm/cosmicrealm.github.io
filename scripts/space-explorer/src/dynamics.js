export const TAU = Math.PI * 2;
export const DEG = Math.PI / 180;
export const KM_PER_UNIT = 1_000_000;
export const EARTH_RADIUS = 6371.0088;
export const MOON_RADIUS = 1737.4;
export const SUN_RADIUS = 695700;
export const SUN_DISTANCE = 149597870.7;
export const L2_DISTANCE = 1500000;
export const WEBB_WIDTH = 21.197;
export const HALO_PERIOD = 168;
export const MOON_PERIOD = 27.321661;
export const MOON_DISTANCE = 384400;
export const EARTH_YEAR = 365.256;
export const wrap = (n, max) => ((n % max) + max) % max;

// Representative Earth–Sun rotating-frame halo matched to NASA's published
// 168-day period and approximate 250,000–830,000 km range from the L2 point.
export function webbAt(days) {
  const a = TAU * days / HALO_PERIOD + 1.37;
  return [
    L2_DISTANCE - 118000 * Math.cos(a) - 24000 * Math.cos(2 * a),
    229000 * Math.cos(a) + 15000 * Math.cos(3 * a),
    821000 * Math.sin(a),
  ];
}

export function moonAt(days, rotating) {
  const mean = wrap(TAU * days / MOON_PERIOD + 0.78, TAU);
  const eccentricity = .0549;
  let eccentric = mean;
  for (let i = 0; i < 5; i++) eccentric -=
    (eccentric - eccentricity * Math.sin(eccentric) - mean) / (1 - eccentricity * Math.cos(eccentric));
  const x = MOON_DISTANCE * (Math.cos(eccentric) - eccentricity);
  const z = MOON_DISTANCE * Math.sqrt(1 - eccentricity ** 2) * Math.sin(eccentric);
  const i = 5.145 * DEG;
  const node = 0.82 - (rotating ? TAU * days / EARTH_YEAR : 0);
  return [
    x * Math.cos(node) - z * Math.cos(i) * Math.sin(node),
    z * Math.sin(i),
    -(x * Math.sin(node) + z * Math.cos(i) * Math.cos(node)),
  ];
}

export function illumination(days) {
  const angle = TAU * days / EARTH_YEAR;
  return [-Math.cos(angle), 0, Math.sin(angle)];
}

export const distance = (vector) => Math.hypot(...vector);

export const MINUTES_PER_DAY = 1440;
export const HUBBLE_ALTITUDE = 483;
export const HUBBLE_INCLINATION = 28.5;
const hubbleRadius = EARTH_RADIUS + HUBBLE_ALTITUDE;
const earthMu = 398600.4418;
export const HUBBLE_SPEED = Math.sqrt(earthMu / hubbleRadius);
export const HUBBLE_PERIOD = TAU * hubbleRadius / HUBBLE_SPEED / (MINUTES_PER_DAY * 60);

// Circular teaching orbit at NASA's representative altitude and inclination.
export function hubbleAt(days, rotating) {
  const angle = TAU * wrap(days, HUBBLE_PERIOD) / HUBBLE_PERIOD + 1.84;
  const node = .55 - (rotating ? TAU * days / EARTH_YEAR : 0);
  const inclination = HUBBLE_INCLINATION * DEG;
  const equatorX = Math.cos(angle) * hubbleRadius;
  const equatorY = Math.sin(angle) * hubbleRadius * Math.cos(inclination);
  return [
    Math.cos(node) * equatorX - Math.sin(node) * equatorY,
    Math.sin(angle) * hubbleRadius * Math.sin(inclination),
    -(Math.sin(node) * equatorX + Math.cos(node) * equatorY),
  ];
}
