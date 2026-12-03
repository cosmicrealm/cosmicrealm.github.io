import {rng} from '../vendor/teardown/util.js';

const starTints = ['197,221,255', '227,235,255', '255,245,225', '254,207,161'];

function haze(ctx, x, y, width, height, tint, opacity) {
  ctx.save();
  ctx.translate(x, y);
  ctx.scale(width, height);
  const veil = ctx.createRadialGradient(0, 0, 0, 0, 0, 1);
  veil.addColorStop(0, `rgba(${tint},${opacity})`);
  veil.addColorStop(.44, `rgba(${tint},${opacity * .52})`);
  veil.addColorStop(1, `rgba(${tint},0)`);
  ctx.fillStyle = veil;
  ctx.fillRect(-1, -1, 2, 2);
  ctx.restore();
}

function paintStarField() {
  const canvas = document.createElement('canvas');
  const width = canvas.width = 1720;
  const height = canvas.height = 1000;
  const ctx = canvas.getContext('2d');
  const random = rng(114727);

  // This color grading is illustrative. The existing ESO image remains the visible dust band.
  haze(ctx, width * .15, height * .54, width * .38, height * .34, '72,122,175', .17);
  haze(ctx, width * .48, height * .49, width * .34, height * .15, '167,103,100', .13);
  haze(ctx, width * .8, height * .58, width * .36, height * .31, '111,86,151', .19);
  haze(ctx, width * .58, height * .21, width * .5, height * .33, '65,94,173', .11);

  for (let i = 0; i < 2500; i++) {
    const x = random() * width;
    // More unresolved stars project into the galactic band than into the rest of the sky.
    const y = i < 875
      ? height * (.5 + .42 * (random() + random() + random() - 1.5) / 1.5)
      : random() * height;
    const brightness = random() ** 7;
    const color = starTints[Math.floor(random() * starTints.length)];
    const radius = .27 + brightness * 1.03;
    ctx.fillStyle = `rgba(${color},${.073 + brightness * .65})`;
    ctx.beginPath();
    ctx.arc(x, y, radius, 0, 2 * Math.PI);
    ctx.fill();
    if (brightness > .9) haze(ctx, x, y, 5.6, 5.6, color, .29 * brightness);
  }
  return canvas;
}

export function installStarField(stage) {
  stage.style.setProperty('--extra-stars', 'none');
  paintStarField().toBlob((image) => {
    if (image) stage.style.setProperty('--extra-stars', `url("${URL.createObjectURL(image)}")`);
  }, 'image/webp', .88);
  const layer = document.createElement('div');
  layer.className = 'star-sparks';
  layer.setAttribute('aria-hidden', 'true');
  Object.assign(layer.style, {position: 'absolute', inset: '0', zIndex: '0', overflow: 'hidden', pointerEvents: 'none'});

  const random = rng(611089);
  const stars = Array.from({length: 23}, (_, index) => {
    const star = document.createElement('span');
    const tint = starTints[index % starTints.length];
    const size = 6 + random() * 8;
    const left = 5 + (index % 6 + .18 + random() * .65) * 15;
    const top = 9 + (Math.floor(index / 6) + .15 + random() * .68) * 20.5;
    const diffraction = index % 5 === 0
      ? `, linear-gradient(90deg,transparent,rgba(${tint},.5),transparent) center/100% 1px no-repeat, linear-gradient(transparent,rgba(${tint},.5),transparent) center/1px 100% no-repeat`
      : '';
    Object.assign(star.style, {
      position: 'absolute', left: `${left}%`, top: `${top}%`,
      width: `${size}px`, height: `${size}px`, translate: '-50% -50%',
      background: `radial-gradient(circle,rgba(${tint},1) 0 7%,rgba(${tint},.61) 14%,rgba(${tint},.16) 29%,rgba(${tint},0) 65%)${diffraction}`,
      opacity: '.58',
    });
    layer.append(star);
    return {star, delay: -random() * 10500, duration: 4400 + random() * 7400};
  });
  stage.append(layer);

  const motion = matchMedia('(prefers-reduced-motion: reduce)');
  let animations = [];
  function animateStars() {
    for (const animation of animations) animation.cancel();
    animations = motion.matches || !layer.animate ? [] : stars.map(({star, delay, duration}) => star.animate([
      {opacity: .28, offset: 0}, {opacity: .36, offset: .25},
      {opacity: .98, offset: .46}, {opacity: .52, offset: .67}, {opacity: .28, offset: 1},
    ], {delay, duration, easing: 'ease-in-out', iterations: Infinity}));
  }
  animateStars();
  motion.addEventListener('change', animateStars);
}
