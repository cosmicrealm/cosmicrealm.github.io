import mediaAsset1 from '../media/mission-replay-evidence-01.webp';
import mediaAsset2 from '../media/mission-replay-evidence-02.webp';
import mediaAsset3 from '../media/mission-replay-evidence-03.webp';

// NASA mission imagery. Downscaled and encoded WebP for offline viewing.
export const MISSION_EVIDENCE = {
  "pale-dot": {
    "image": mediaAsset1,
    "caption": "暗淡蓝点 · 旅行者 1 号于 1990 年 2 月 14 日拍摄，2020 年重处理。NASA / JPL-Caltech。",
    "source": "https://science.nasa.gov/mission/voyager/voyager-1s-pale-blue-dot/"
  },
  "pluto": {
    "image": mediaAsset2,
    "caption": "冥王星自然色 · 新视野号于 2015 年 7 月 14 日拍摄。NASA / JHUAPL / SwRI。",
    "source": "https://science.nasa.gov/resource/true-colors-of-pluto/"
  },
  "arrokoth": {
    "image": mediaAsset3,
    "caption": "两瓣相连的阿罗科思 · 新视野号于 2019 年 1 月 1 日拍摄。NASA / JHUAPL / SwRI。",
    "source": "https://science.nasa.gov/resource/kuiper-belt-object-arrokoth-2014-mu69/"
  }
};
