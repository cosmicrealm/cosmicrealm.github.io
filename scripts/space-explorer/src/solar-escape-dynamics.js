import {EARTH_RADIUS, SUN_DISTANCE, TAU, wrap} from './dynamics.js';

const EARTH_MU = 398600.4418; // km³/s²
const SUN_MU = 132712440018; // km³/s²
const DAY = 86400;
const EDGE_AU = 45;
const NEPTUNE_AU = 30;
const EARTH_PHASE_FRACTION = .24;
const EARTH_SPHERE_OF_INFLUENCE = SUN_DISTANCE * (EARTH_MU / SUN_MU) ** .4;
const earthCircularSpeed = Math.sqrt(SUN_MU / SUN_DISTANCE);
const earthCircularOmega = earthCircularSpeed / SUN_DISTANCE;
const earthYear = TAU / earthCircularOmega;
const secondLaunchSpeed = Math.sqrt(2 * EARTH_MU / EARTH_RADIUS);
const solarEscapeSpeed = Math.SQRT2 * earthCircularSpeed;
const excessSpeed = solarEscapeSpeed - earthCircularSpeed;
const thirdSurfaceReference = Math.hypot(secondLaunchSpeed, excessSpeed);

// Work in the orbital plane with positive y prograde. Convert y to −z when
// returning coordinates so the animation agrees with the existing solar scene.
const asWorldVector = ([x, y], unit = 1) => [x / unit, 0, -y / unit];
const norm = ([x, y]) => Math.hypot(x, y);
const plus = ([x, y], [dx, dy]) => [x + dx, y + dy];
const minus = ([x, y], [dx, dy]) => [x - dx, y - dy];
const specificEnergy = (position, velocity, mu) => norm(velocity) ** 2 / 2 - mu / norm(position);

function earthAt(seconds) {
  const angle = seconds * earthCircularOmega;
  const cosine = Math.cos(angle), sine = Math.sin(angle);
  return {
    position: [SUN_DISTANCE * cosine, SUN_DISTANCE * sine],
    velocity: [-earthCircularSpeed * sine, earthCircularSpeed * cosine],
  };
}

function earthFlightTime(radius, remainingSpeedSquared) {
  if (remainingSpeedSquared <= 1e-10) {
    return 2 * (radius ** 1.5 - EARTH_RADIUS ** 1.5) / (3 * Math.sqrt(2 * EARTH_MU));
  }
  // Radial escape: integrate dr / sqrt(v∞² + 2GM/r) from the surface.
  const primitive = (r) => {
    const s = Math.sqrt(remainingSpeedSquared * r / (2 * EARTH_MU));
    return s * Math.hypot(1, s) - Math.asinh(s);
  };
  return 2 * EARTH_MU * (primitive(radius) - primitive(EARTH_RADIUS)) / remainingSpeedSquared ** 1.5;
}

function radialDepartureAt(seconds, remainingSpeedSquared) {
  let radius = EARTH_RADIUS;
  if (seconds <= 0) {
    return {position: [0, radius], velocity: [0, Math.sqrt(remainingSpeedSquared + 2 * EARTH_MU / radius)]};
  }
  if (remainingSpeedSquared <= 1e-10) {
    radius = (EARTH_RADIUS ** 1.5 + seconds * 1.5 * Math.sqrt(2 * EARTH_MU)) ** (2 / 3);
  } else {
    let low = EARTH_RADIUS, high = EARTH_SPHERE_OF_INFLUENCE;
    for (let i = 0; i < 40; i++) {
      const mid = (low + high) / 2;
      if (earthFlightTime(mid, remainingSpeedSquared) < seconds) low = mid;
      else high = mid;
    }
    radius = (low + high) / 2;
  }
  return {position: [0, radius], velocity: [0, Math.sqrt(remainingSpeedSquared + 2 * EARTH_MU / radius)]};
}

function departureHandoff(launchSpeed) {
  const remainingSpeedSquared = Math.max(0, launchSpeed ** 2 - secondLaunchSpeed ** 2);
  const seconds = earthFlightTime(EARTH_SPHERE_OF_INFLUENCE, remainingSpeedSquared);
  const earth = earthAt(seconds);
  // The teaching launch is radial, from the point facing Earth's initial
  // direction of travel. The inertial line of departure stays fixed.
  const position = plus(earth.position, [0, EARTH_SPHERE_OF_INFLUENCE]);
  const velocity = plus(earth.velocity, [0, Math.sqrt(remainingSpeedSquared + 2 * EARTH_MU / EARTH_SPHERE_OF_INFLUENCE)]);
  return {
    launchSpeed, remainingSpeedSquared, seconds, position, velocity,
    energy: specificEnergy(position, velocity, SUN_MU),
  };
}

function findThirdHandoff() {
  // Calibrate the ideal surface threshold to the finite sphere used by this
  // patched-conic model so position and velocity both match at the handoff.
  let low = secondLaunchSpeed, high = thirdSurfaceReference + 1;
  for (let i = 0; i < 52; i++) {
    const mid = (low + high) / 2;
    if (departureHandoff(mid).energy < 0) low = mid;
    else high = mid;
  }
  return departureHandoff((low + high) / 2);
}

function solarOrbit(handoff, parabolic) {
  const {position: [x, y], velocity: [vx, vy]} = handoff;
  const radius = norm(handoff.position);
  const angularMomentum = x * vy - y * vx;
  const p = angularMomentum ** 2 / SUN_MU;
  const eccentricityVector = [vy * angularMomentum / SUN_MU - x / radius, -vx * angularMomentum / SUN_MU - y / radius];
  const orientation = Math.atan2(eccentricityVector[1], eccentricityVector[0]);
  const eccentricity = parabolic ? 1 : norm(eccentricityVector);
  const trueAnomaly = Math.atan2(y, x) - orientation;
  const cos = Math.cos(orientation), sin = Math.sin(orientation);
  const rotate = ([u, v]) => [u * cos - v * sin, u * sin + v * cos];
  const perihelion = p / (1 + eccentricity);
  if (parabolic) {
    // Barker's equation, inverted analytically for the open trajectory.
    const timeFactor = Math.sqrt(2 * perihelion ** 3 / SUN_MU);
    const d0 = Math.tan(trueAnomaly / 2);
    const initialBarker = d0 + d0 ** 3 / 3;
    return {
      perihelion,
      at(seconds) {
        const barker = initialBarker + (seconds - handoff.seconds) / timeFactor;
        const d = 2 * Math.sinh(Math.asinh(1.5 * barker) / 3);
        const speedFactor = 2 * Math.sqrt(SUN_MU / p) / (1 + d * d);
        return {
          position: rotate([perihelion * (1 - d * d), p * d]),
          velocity: rotate([-speedFactor * d, speedFactor]),
        };
      },
      secondsAtDistance(au) {
        const d = Math.sqrt(au * SUN_DISTANCE / perihelion - 1);
        return handoff.seconds + timeFactor * (d + d ** 3 / 3 - initialBarker);
      },
    };
  }
  const semiMajorAxis = -SUN_MU / (2 * handoff.energy);
  const root = Math.sqrt(1 - eccentricity ** 2);
  const initialEccentricAnomaly = Math.atan2(root * Math.sin(trueAnomaly), eccentricity + Math.cos(trueAnomaly));
  const initialMeanAnomaly = initialEccentricAnomaly - eccentricity * Math.sin(initialEccentricAnomaly);
  const meanMotion = Math.sqrt(SUN_MU / semiMajorAxis ** 3);
  return {
    perihelion, aphelion: semiMajorAxis * (1 + eccentricity),
    periodSeconds: TAU / meanMotion,
    at(seconds) {
      const meanAnomaly = wrap(initialMeanAnomaly + (seconds - handoff.seconds) * meanMotion, TAU);
      let anomaly = meanAnomaly;
      for (let i = 0; i < 6; i++) {
        anomaly -= (anomaly - eccentricity * Math.sin(anomaly) - meanAnomaly) / (1 - eccentricity * Math.cos(anomaly));
      }
      const c = Math.cos(anomaly), s = Math.sin(anomaly);
      const speedFactor = semiMajorAxis * meanMotion / (1 - eccentricity * c);
      return {
        position: rotate([semiMajorAxis * (c - eccentricity), semiMajorAxis * root * s]),
        velocity: rotate([-speedFactor * s, speedFactor * root * c]),
      };
    },
  };
}

const secondHandoff = departureHandoff(secondLaunchSpeed);
const thirdHandoff = findThirdHandoff();
const secondOrbit = solarOrbit(secondHandoff, false);
const thirdOrbit = solarOrbit(thirdHandoff, true);
const boundarySeconds = Math.max(secondHandoff.seconds, thirdHandoff.seconds);
const durationSeconds = thirdOrbit.secondsAtDistance(EDGE_AU);
const earthPace = 15 * 60;
const solarPace = 45 * DAY;
const earthWindow = Math.log1p(boundarySeconds / earthPace);
const solarWindow = Math.log1p((durationSeconds - boundarySeconds) / solarPace);

function elapsedAtProgress(progress) {
  if (progress < EARTH_PHASE_FRACTION) {
    return earthPace * Math.expm1(progress / EARTH_PHASE_FRACTION * earthWindow);
  }
  const fraction = (progress - EARTH_PHASE_FRACTION) / (1 - EARTH_PHASE_FRACTION);
  return boundarySeconds + solarPace * Math.expm1(fraction * solarWindow);
}

export function solarEscapeProgressAt(seconds) {
  seconds = Number.isFinite(seconds) ? Math.min(Math.max(seconds, 0), durationSeconds) : 0;
  if (seconds <= boundarySeconds) return Math.log1p(seconds / earthPace) / earthWindow * EARTH_PHASE_FRACTION;
  return EARTH_PHASE_FRACTION + (1 - EARTH_PHASE_FRACTION) * Math.log1p((seconds - boundarySeconds) / solarPace) / solarWindow;
}

export const SOLAR_ESCAPE_INFO = {
  secondSpeedKmS: secondLaunchSpeed,
  thirdSpeedKmS: thirdHandoff.launchSpeed,
  thirdReferenceSpeedKmS: thirdSurfaceReference,
  earthOrbitalSpeedKmS: earthCircularSpeed,
  solarEscapeSpeedKmS: solarEscapeSpeed,
  excessSpeedKmS: excessSpeed,
  departureRadiusKm: EARTH_SPHERE_OF_INFLUENCE,
  departureSeconds: boundarySeconds,
  durationSeconds,
  phaseBoundaryProgress: EARTH_PHASE_FRACTION,
  secondPatchProgress: solarEscapeProgressAt(secondHandoff.seconds),
  thirdPatchProgress: solarEscapeProgressAt(thirdHandoff.seconds),
  solarYearProgress: solarEscapeProgressAt(earthYear),
  neptuneProgress: solarEscapeProgressAt(thirdOrbit.secondsAtDistance(NEPTUNE_AU)),
  edgeProgress: 1,
  edgeAu: EDGE_AU,
  secondOrbit: {
    perihelionAu: secondOrbit.perihelion / SUN_DISTANCE,
    aphelionAu: secondOrbit.aphelion / SUN_DISTANCE,
    periodSeconds: secondOrbit.periodSeconds,
    firstLapProgress: solarEscapeProgressAt(secondHandoff.seconds + secondOrbit.periodSeconds),
    energyKm2S2: secondHandoff.energy,
  },
  thirdOrbit: {perihelionAu: thirdOrbit.perihelion / SUN_DISTANCE, energyKm2S2: thirdHandoff.energy},
};

function probeAt(seconds, earth, handoff, orbit) {
  // Inverting the logarithmic time control can round a patch timestamp down
  // by one floating-point step. Treat the same physical instant consistently.
  const leftEarth = seconds >= handoff.seconds - 1e-8;
  const relative = leftEarth ? null : radialDepartureAt(seconds, handoff.remainingSpeedSquared);
  const solar = leftEarth ? orbit.at(seconds) : {
    position: plus(earth.position, relative.position),
    velocity: plus(earth.velocity, relative.velocity),
  };
  const earthPosition = relative?.position ?? minus(solar.position, earth.position);
  const earthVelocity = relative?.velocity ?? minus(solar.velocity, earth.velocity);
  return {
    leftEarth,
    earthPosition: asWorldVector(earthPosition),
    solarPosition: asWorldVector(solar.position, SUN_DISTANCE),
    earthDistanceKm: norm(earthPosition),
    solarDistanceAu: norm(solar.position) / SUN_DISTANCE,
    earthSpeedKmS: norm(earthVelocity),
    solarSpeedKmS: norm(solar.velocity),
  };
}

export function solarEscapeAt(progress = 0) {
  progress = Number.isFinite(progress) ? Math.min(Math.max(progress, 0), 1) : 0;
  const elapsedSeconds = elapsedAtProgress(progress);
  const earth = earthAt(elapsedSeconds);
  const second = probeAt(elapsedSeconds, earth, secondHandoff, secondOrbit);
  const third = probeAt(elapsedSeconds, earth, thirdHandoff, thirdOrbit);
  const phase = progress < EARTH_PHASE_FRACTION ? 'earth' : 'sun';
  return {
    progress, phase, elapsedSeconds, earth: asWorldVector(earth.position, SUN_DISTANCE),
    near: {second: second.earthPosition, third: third.earthPosition},
    far: {second: second.solarPosition, third: third.solarPosition},
    secondDistanceAu: second.solarDistanceAu, thirdDistanceAu: third.solarDistanceAu,
    secondSpeedKmS: phase === 'earth' ? second.earthSpeedKmS : second.solarSpeedKmS,
    thirdSpeedKmS: phase === 'earth' ? third.earthSpeedKmS : third.solarSpeedKmS,
    second, third,
  };
}
