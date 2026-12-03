import {TAU} from './dynamics.js';

// Akeson et al. (2021) and Kervella et al. (2017). The outer ellipse uses the
// published rounded eccentricity and the representative near-apastron distance.
const binary = {periodYears: 79.9, semiMajorAu: 23.4, eccentricity: .52, start: 2.61};
const outer = {periodYears: 550_000, semiMajorAu: 12_950 / 1.5, eccentricity: .50, start: Math.PI};
const aMass = 1.1055;
const bMass = .9373;
const proximaMass = .1221;
const binaryMass = aMass + bMass;
const systemMass = binaryMass + proximaMass;

export const ALPHA_ORBIT_WINDOWS = {
  inner: {id: 'inner', name: '播放双星一圈', years: binary.periodYears},
  outer: {id: 'outer', name: '播放外轨一圈', years: outer.periodYears},
};

export const ALPHA_ORBITS = {
  binary, outer,
  aShare: -bMass / binaryMass,
  bShare: aMass / binaryMass,
  abShare: -proximaMass / systemMass,
  proximaShare: binaryMass / systemMass,
};

function solveKepler(years, elements) {
  const mean = (elements.start + TAU * (years % elements.periodYears) / elements.periodYears + TAU) % TAU;
  let eccentric = mean;
  for (let index = 0; index < 7; index++) {
    eccentric -= (eccentric - elements.eccentricity * Math.sin(eccentric) - mean) /
      (1 - elements.eccentricity * Math.cos(eccentric));
  }
  return {mean, eccentric};
}

function separationAu(orbit, eccentric) {
  return orbit.semiMajorAu * (1 - orbit.eccentricity * Math.cos(eccentric));
}

export function alphaCentauriAt(years = 0) {
  const time = Number.isFinite(years) ? years : 0;
  const innerMotion = solveKepler(time, binary);
  const outerMotion = solveKepler(time, outer);
  return {
    years: time,
    inner: innerMotion,
    outer: outerMotion,
    binarySeparationAu: separationAu(binary, innerMotion.eccentric),
    proximaSeparationAu: separationAu(outer, outerMotion.eccentric),
  };
}
