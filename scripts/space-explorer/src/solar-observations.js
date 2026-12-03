import {spotMedia, spotPoster, flareMedia, flarePoster} from './solar-observations-media.js';

const href = 'https://svs.gsfc.nasa.gov/4002/';
const credit = 'NASA SDO / NASA Scientific Visualization Studio';

export const SOLAR_OBSERVATIONS = [
  {
    id: 'spots',
    name: '黑子横穿日面 · AR 2665',
    date: '2017 年 7 月',
    wavelength: 'HMI 可见光连续谱 · 6173 Å 附近',
    description: '近两周的观测压缩到约 16 秒。留意黑子从画面左侧转到右侧，以及同一组黑子的形状变化。图像以可见光观测重建，并以橙色着色。',
    media: spotMedia,
    poster: spotPoster,
    href,
    credit,
  },
  {
    id: 'flare',
    name: '同一活动区的 M1.3 耀斑',
    date: '2017 年 7 月 9 日',
    wavelength: 'AIA 极紫外 · 171 Å',
    description: '追踪日面左下方的亮区。这里与黑子回放来自同一太阳活动区。画面以伪彩色呈现极紫外辐射，可以看到日冕的亮弧和局部辐射增强。',
    media: flareMedia,
    poster: flarePoster,
    href,
    credit,
  },
];
