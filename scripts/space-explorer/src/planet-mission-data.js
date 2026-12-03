// Historical mission stages. The timeline is evenly spaced for teaching, not elapsed time.
// Calendar dates follow the cited mission chronology. Arrival dates use UTC where stated.
const cassiniSource = 'https://science.nasa.gov/mission/cassini/the-journey/timeline/';
const spiritSource = 'https://science.nasa.gov/mission/mer-spirit/';
const opportunitySource = 'https://science.nasa.gov/mission/mer-opportunity/';
const galileoSource = 'https://science.nasa.gov/mission/galileo/';
const galileoEncounters = 'https://science.nasa.gov/wp-content/uploads/2023/09/galileo.pdf';
const junoSource = 'https://science.nasa.gov/mission/juno/juno-orbits/';

export const EXPEDITION_TARGETS = [
  {
    id: 'cassini', name: '卡西尼与惠更斯',
    description: '回顾土星轨道探测、泰坦着陆和大终曲。任务阶段示意，轨迹与器件尺寸作了教学放大。',
    source: cassiniSource,
    events: [
      { id: 'arrival', name: '土星轨道插入', date: '2004-07-01', progress: 0,
        description: '卡西尼点火减速，被土星引力俘获。环绕器开始长期研究土星、光环与卫星。日期为 UTC。',
        source: 'https://ntrs.nasa.gov/api/citations/20090022173/downloads/20090022173.pdf' },
      { id: 'release', name: '释放惠更斯', date: '2004-12-25', progress: 0.25,
        description: '惠更斯与卡西尼分离，独立滑行约 21 天前往泰坦。卡西尼承担接收和转发着陆器数据的工作。日期为 UTC。',
        source: 'https://ntrs.nasa.gov/api/citations/20090022173/downloads/20090022173.pdf' },
      { id: 'titan', name: '降落泰坦', date: '2005-01-14', progress: 0.5,
        description: '惠更斯在降落伞下穿越泰坦浓厚的大气并着陆，直接测量大气和地表，帮助理解这个寒冷世界。',
        source: 'https://ntrs.nasa.gov/api/citations/20090022173/downloads/20090022173.pdf' },
      { id: 'rings', name: '大终曲穿环', date: '2017-04-26', progress: 0.75,
        description: '卡西尼首次穿过土星与最内侧光环之间的缝隙，开启 22 次近距离环绕，研究此前难以接近的区域。', source: cassiniSource },
      { id: 'finale', name: '最后的俯冲', date: '2017-09-15', progress: 1,
        description: '卡西尼进入土星大气并结束任务。这种处置避免它日后意外撞上可能适居的卫星。此处回放历史任务。', source: cassiniSource },
    ],
  },
  {
    id: 'spirit', name: '勇气号 Spirit',
    description: '在古谢夫陨石坑跟随六轮地质学家寻找过去的水。地形、车辙与机械臂动作是任务阶段示意。',
    source: spiritSource,
    events: [
      { id: 'landing', name: '古谢夫着陆', date: '2004-01-04', progress: 0,
        description: '气囊帮助勇气号在古谢夫陨石坑着陆，随后展开太阳能板与仪器。这里采用 UTC 日期，美国太平洋时间为 1 月 3 日。', source: spiritSource },
      { id: 'rock', name: '磨开岩石表面', date: '2004-02-06', progress: 0.25,
        description: '岩石磨削工具处理 Adirondack 岩石，机械臂仪器检查新暴露的内部，比较岩石内部与风化表面的差异。', source: spiritSource },
      { id: 'hill', name: 'Husband Hill 山顶全景', date: '2005-08-23', progress: 0.5,
        description: '勇气号从 Husband Hill 山顶拍摄全景，俯瞰散布着沙丘与露头的地形。全景影像把近处岩石放回更广阔的地质环境中。',
        source: 'https://science.nasa.gov/photojournal/postcard-above-tennessee-valley/' },
      { id: 'homeplate', name: 'Home Plate 软土', date: '2009-05-01', progress: 0.75,
        description: '勇气号在 Home Plate 附近陷入软土。车轮与土壤的相互作用展示了漫游车在异星地形上的挑战。', source: spiritSource },
      { id: 'lastcontact', name: '最后一次通信', date: '2010-03-22', progress: 1,
        description: '此后地面未能恢复联络，2011 年结束恢复尝试。勇气号累计行驶约 7.73 千米，留下过去水活动的重要证据。', source: spiritSource },
    ],
  },
  {
    id: 'opportunity', name: '机遇号 Opportunity',
    description: '沿火星陨石坑边缘阅读岩层记录。车辙、岩石和坑壁采用简化地形，节点回放历史探索。',
    source: opportunitySource,
    events: [
      { id: 'landing', name: '鹰坑着陆', date: '2004-01-25', progress: 0,
        description: '机遇号落在子午线高原的鹰坑内，开始检查裸露岩层。这里采用 UTC 日期，美国太平洋时间为 1 月 24 日。', source: opportunitySource },
      { id: 'endurance', name: '向坚忍坑出发', date: '2004-03-22', progress: 0.25,
        description: '机遇号驶出鹰坑，前往坚忍坑。通过更深的坑壁岩层，可以比较火星不同年代留下的地质记录。', source: opportunitySource },
      { id: 'victoria', name: '进入维多利亚坑', date: '2007-09-11', progress: 0.5,
        description: '穿过沙尘暴季后，机遇号驶入维多利亚坑，在坑内研究土壤和岩层，延续对过去水环境的调查。', source: opportunitySource },
      { id: 'endeavour', name: '抵达奋进坑', date: '2011-08-09', progress: 0.75,
        description: '经过近三年的路程，机遇号抵达直径约 22 千米的奋进坑。坑缘让它接触更古老的岩石。', source: opportunitySource },
      { id: 'lastcontact', name: '沙尘暴中的告别', date: '2018-06-10', progress: 1,
        description: '全球性沙尘暴削弱太阳能供电，这是最后收到通信的日期。任务于 2019 年宣告结束，总里程约 45.16 千米。', source: opportunitySource },
    ],
  },
  {
    id: 'galileo', name: '伽利略号 Galileo',
    description: '把木星环绕器与大气探测器放在同一任务中理解。这里展示历史任务阶段与简化的卫星近掠。',
    source: galileoSource,
    events: [
      { id: 'release', name: '释放大气探测器', date: '1995-07-12', progress: 0,
        description: '伽利略号释放独立的大气探测器。小探测器前往木星云层，主飞船准备进入木星轨道。', source: galileoSource },
      { id: 'entry', name: '进入木星大气', date: '1995-12-07', progress: 0.25,
        description: '大气探测器下降测量温度、压力和成分，环绕器接收数据。当天主飞船进入木星轨道，开始长期探测。',
        source: 'https://nssdc.gsfc.nasa.gov/planetary/galileo.html' },
      { id: 'europa', name: '近掠木卫二', date: '1997-12-16', progress: 0.5,
        description: '伽利略号从约 201 千米高度近掠木卫二。冰壳观测与磁场测量共同帮助科学家研究潜在的地下海洋。', source: galileoEncounters },
      { id: 'io', name: '近掠木卫一', date: '1999-10-11', progress: 0.75,
        description: '飞船从约 611 千米高度掠过木卫一。多次近掠追踪这个活跃火山世界不断变化的地表。', source: galileoEncounters },
      { id: 'finale', name: '木星任务终点', date: '2003-09-21', progress: 1,
        description: '伽利略号受控进入木星大气，结束近八年的环绕探测，并避免意外撞击木卫二。', source: galileoSource },
    ],
  },
  {
    id: 'juno', name: '朱诺号 Juno',
    description: '三片太阳能翼随朱诺号掠过木星两极，并回顾三个大卫星的历史近掠。轨道形状作教学简化。',
    source: junoSource,
    events: [
      { id: 'arrival', name: '进入极轨道', date: '2016-07-05', progress: 0,
        description: '朱诺号进入木星极轨道，以掠过两极的方式研究这颗巨行星。日期为 UTC，美国太平洋时间为 7 月 4 日。', source: junoSource },
      { id: 'polar', name: '首次科学近木点', date: '2016-08-27', progress: 0.25,
        description: '朱诺号靠近云顶约 4200 千米，沿极轨道采集数据。近木点是椭圆轨道上最靠近木星的位置。', source: junoSource },
      { id: 'ganymede', name: '近掠木卫三', date: '2021-06-07', progress: 0.5,
        description: '近距离影像揭示木卫三的陨石坑、明暗地形和长条构造，帮助研究冰壳的历史。',
        source: 'https://science.nasa.gov/jupiter/jupiter-moons/ganymede/' },
      { id: 'europa', name: '近掠木卫二', date: '2022-09-29', progress: 0.75,
        description: '朱诺号掠过木卫二，拍摄交错的裂纹与冰壳地形，为研究这个海洋卫星提供新的近距离资料。',
        source: 'https://www.nasa.gov/missions/europa-clipper/nasas-juno-shares-first-image-from-flyby-of-jupiters-moon-europa/' },
      { id: 'io', name: '近掠火山世界', date: '2023-12-30', progress: 1,
        description: '朱诺号从约 1500 千米高度近掠木卫一，观察火山地表。这里回放这一历史节点，并非任务实时位置。',
        source: 'https://science.nasa.gov/image-detail/io-from-juno-close-flyby-p57-15850-2/' },
    ],
  },
];

export function expeditionAt(id, progress = 0) {
  const target = EXPEDITION_TARGETS.find(item => item.id === id) || EXPEDITION_TARGETS[0];
  const value = Number(progress);
  const normalized = Number.isFinite(value) ? Math.max(0, Math.min(1, value)) : 0;
  let phase = 0;
  for (let index = 1; index < target.events.length; index += 1) {
    if (normalized >= target.events[index].progress) phase = index;
  }
  const event = target.events[phase];
  return { target, event, progress: normalized, date: event.date, phase,
    title: event.name, description: event.description };
}
