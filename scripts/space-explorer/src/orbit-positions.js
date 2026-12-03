import {EARTH_YEAR, SUN_DISTANCE, TAU, hubbleAt, illumination, moonAt, webbAt} from './dynamics.js';
import {toEarthSunFrame} from './live-ephemeris.js';

export function geocentricPositions(state, rotating = false) {
  const {days, ephemeris, liveHubblePosition, liveWebbPosition} = state;
  const earth = ephemeris?.planets.earth;
  const solarLongitude = earth ? Math.atan2(-earth[2], earth[0]) : TAU * days / EARTH_YEAR;
  const cos = Math.cos(solarLongitude);
  const sin = Math.sin(solarLongitude);
  const point = vector => earth && rotating ? toEarthSunFrame(vector, earth) : vector;
  const webb = webbAt(days);
  const sun = earth ? earth.map(component => -component * SUN_DISTANCE)
    : rotating ? [-SUN_DISTANCE, 0, 0] : illumination(days).map(component => component * SUN_DISTANCE);
  return {
    sun: point(sun),
    moon: ephemeris ? point(ephemeris.moon) : moonAt(days, rotating),
    hubble: liveHubblePosition ? point(liveHubblePosition) : hubbleAt(days, rotating),
    webb: liveWebbPosition ? point(liveWebbPosition)
      : rotating ? webb : [cos * webb[0] + sin * webb[2], webb[1], -sin * webb[0] + cos * webb[2]],
  };
}
