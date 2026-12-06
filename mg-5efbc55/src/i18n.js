// Words on the page in Korean and English. The language follows the browser (Korean if it is
// Korean, otherwise English) unless ?lang=ko|en is given or the player has switched it.
export const TEXT = {
  ko: {
    title: '힌터랜드', pageTitle: 'Hinterland · 힌터랜드',
    description: '산맥 위에 물이 흐르고 마을이 자라는 시뮬레이션',
    pause: '멈춤', normal: '보통', menu: '메뉴', climateLabel: '기후', lookLabel: '보기', langLabel: '언어',
    dry: '건조', temperate: '온대', wet: '습윤', natural: '자연', simLook: '시뮬레이션', resetView: '처음 시점으로',
    regenSure: '한 번 더 누르면 새 지형',
    chronicle: '연대기', share: '링크 복사', save: '저장', load: '이어 보기', loadAt: (y) => `이어 보기 · ${y}년`,
    saved: (y) => `${y}년째 세계를 저장했어요`, saving: '저장하는 중…', noSave: '저장한 세계가 없어요', loadFailed: '저장한 세계를 불러오지 못했어요',
    copied: (y) => `링크를 복사했어요 (같은 지형을 ${y}년까지 돌려서 열어요)`, follow: '따라가기', following: '따라가는 중',
    chartKey: { people: '사람', woods: '숲 %', snow: '눈 %', warm: '기온', wet: '비' },
    noChronicle: '아직 기록이 없어요',
    wellCoast: '물: 우물 (바닷물은 못 마심)',
    land: {
      fire: '산불이 남', storm: '큰 폭풍이 지나감', snowAdvance: '눈이 넓어지고 빙하가 내려옴', snowRetreat: '눈이 줄고 빙하가 물러남',
    },
    notice: {
      found: (n) => `${n} 마을이 생겼어요`, flood: (n) => `${n}에 홍수`, ruin: (n) => `${n}: 사람들이 모두 떠남`,
      damBreak: (n) => `${n}: 보가 터짐`, hall: (n) => `${n}: 회관을 지음`, harbor: (n) => `${n}: 부두를 놓음`,
      mill: (n) => `${n}: 물레방아를 세움`, palisade: (n) => `${n}: 목책을 두름`, granary: (n) => `${n}: 곳간을 지음`,
      tower: (n) => `${n}: 탑을 올려 고을이 됨`,
      levee: (n) => `${n}: 강가에 둑을 쌓음`, leveeUp: (n) => `${n}: 둑을 더 높임`,
      guardStone: (n) => `${n}: 강둑에 돌을 쌓음`, guardWattle: (n) => `${n}: 강둑에 버들 말뚝을 박음`,
      woodlot: (n) => `${n}: 마을 숲을 정함`, peat: (n) => `${n}: 이탄을 캐기 시작함`, stoneHouses: (n) => `${n}: 돌집을 짓기 시작함`,
      plant: (n) => `${n}: 나무를 심음`, fire: (n) => `${n} 근처에 산불`,
    },
    stone: '돌', rain: '비', tree: '나무', spring: '샘',
    climateName: { dry: '기후: 건조', temperate: '기후: 온대', wet: '기후: 습윤' },
    fast: '빠르게', regen: '새 지형', toSim: '시뮬레이션', toNatural: '자연', lang: 'EN',
    touches: '손길: 10년에 하나씩 차올라요', close: '닫기',
    // the slow climate, named by whichever swing stands out most right now
    climate: (wet, warm) => spellName(wet, warm, ['비가 잦은 시기', '가문 시기', '따뜻한 시기', '추운 시기', '고른 날씨']),
    clock: (y, s) => `${y}년 · ${s}`,
    clockVillages: (y, s, n, p) => `${y}년 · ${s}\n마을 ${n}곳 ${p}명`,
    computing: (y) => `${y}년까지 계산 중`,
    loading: '불러오는 중',
    noCore: '이 브라우저에서는 시뮬레이션을 불러오지 못했어요',
    meaning: (m) => `이름 풀이: ${m}`,
    now: (pop, peak, cap) => `${pop}명 · 가장 많을 때 ${peak}명 · 땅이 먹여 살릴 수 있는 수 ${cap}명`,
    ruinNow: (y, peak) => `폐허 · ${y}년에 비었어요 · 가장 많을 때 ${peak}명`,
    founded: (y) => `세운 해 ${y}년`, river: '물: 강가', well: '물: 우물에 기댐',
    wood: (w) => `땔감: ${w}`, woodLevels: ['넉넉함', '빠듯함', '모자람'], floods: (n) => `홍수 ${n}번`,
    year: (y) => `${y}년`,
  },
  en: {
    title: 'Hinterland', pageTitle: 'Hinterland',
    description: 'Water runs down a mountain range and villages grow along it',
    pause: 'Pause', normal: 'Normal', menu: 'Menu', climateLabel: 'Climate', lookLabel: 'Look', langLabel: 'Language',
    dry: 'Dry', temperate: 'Temperate', wet: 'Wet', natural: 'Natural', simLook: 'Simulation', resetView: 'Reset view',
    regenSure: 'Press again for new land',
    chronicle: 'Chronicle', share: 'Copy link', save: 'Save', load: 'Continue', loadAt: (y) => `Continue · year ${y}`,
    saved: (y) => `Saved the world at year ${y}`, saving: 'Saving…', noSave: 'No saved world yet', loadFailed: 'Could not open the saved world',
    copied: (y) => `Link copied (it opens the same land, run to year ${y})`, follow: 'Follow', following: 'Following',
    chartKey: { people: 'People', woods: 'Woods %', snow: 'Snow %', warm: 'Warmth', wet: 'Rain' },
    noChronicle: 'Nothing recorded yet',
    wellCoast: 'Water: wells (sea water is salt)',
    land: {
      fire: 'A wildfire', storm: 'A great storm passed', snowAdvance: 'The snow spread; the glaciers came down', snowRetreat: 'The snow shrank; the glaciers drew back',
    },
    notice: {
      found: (n) => `${n} was founded`, flood: (n) => `Flood at ${n}`, ruin: (n) => `${n} was abandoned`,
      damBreak: (n) => `${n}: the dam burst`, hall: (n) => `${n} built a hall`, harbor: (n) => `${n} built a jetty`,
      mill: (n) => `${n} built a watermill`, palisade: (n) => `${n} put up a palisade`, granary: (n) => `${n} built a granary`,
      tower: (n) => `${n} raised a tower: a town now`,
      levee: (n) => `${n} built a levee`, leveeUp: (n) => `${n} raised its levee`,
      guardStone: (n) => `${n} faced its riverbank with stone`, guardWattle: (n) => `${n} staked its riverbank with willow`,
      woodlot: (n) => `${n} set a common wood aside`, peat: (n) => `${n} began cutting peat`, stoneHouses: (n) => `${n} began building in stone`,
      plant: (n) => `${n} planted trees`, fire: (n) => `Wildfire near ${n}`,
    },
    stone: 'Stone', rain: 'Rain', tree: 'Tree', spring: 'Spring',
    climateName: { dry: 'Climate: dry', temperate: 'Climate: temperate', wet: 'Climate: wet' },
    fast: 'Faster', regen: 'New land', toSim: 'Simulation', toNatural: 'Natural', lang: '한',
    touches: 'Touches: one comes back every 10 years', close: 'Close',
    climate: (wet, warm) => spellName(wet, warm, ['Wet years', 'Dry years', 'Warm years', 'Cold years', 'Mild years']),
    clock: (y, s) => `Year ${y} · ${s}`,
    clockVillages: (y, s, n, p) => `Year ${y} · ${s}\n${n} villages · ${p} people`, // two lines: too long for one on a phone
    computing: (y) => `Computing to year ${y}`,
    loading: 'Loading',
    noCore: 'The simulation could not be loaded in this browser',
    meaning: (m) => m,
    now: (pop, peak, cap) => `${pop} people · peak ${peak} · the land can feed ${cap}`,
    ruinNow: (y, peak) => `Ruins · abandoned in year ${y} · peak ${peak}`,
    founded: (y) => `Founded in year ${y}`, river: 'Water: river', well: 'Water: wells',
    wood: (w) => `Firewood: ${w}`, woodLevels: ['plenty', 'tight', 'short'], floods: (n) => `Floods: ${n}`,
    year: (y) => `Year ${y}`,
  },
};

function spellName(wet, warm, n) {
  const w = (wet - 1) / 0.15, t = warm / 0.6;     // how far each swing is from normal
  if (Math.max(Math.abs(w), Math.abs(t)) < 0.6) return n[4];
  return Math.abs(w) >= Math.abs(t) ? (w > 0 ? n[0] : n[1]) : (t > 0 ? n[2] : n[3]);
}

// object particle: 을/를 after a word, depending on whether its last syllable ends in a consonant
const eul = (w) => { const c = w.charCodeAt(w.length - 1) - 0xac00; return c >= 0 && c < 11172 && c % 28 ? '을' : '를'; };
// direction particle: (으)로 — no 으 after a vowel or after ㄹ
const ro = (w) => { const c = (w.charCodeAt(w.length - 1) - 0xac00) % 28; return c === 0 || c === 8 ? '로' : '으로'; };

// one line of a village's history
export function storyLine(lang, e) {
  if (lang === 'en') {
    switch (e.kind) {
      case 'found': return e.fromEn ? (e.far ? `Settlers crossed the ridge from ${e.fromEn} and founded it` : `Founded by settlers from ${e.fromEn}`) : 'First settled';
      case 'child': return e.far ? `Some left over the ridge and founded ${e.nameEn}` : `Founded ${e.nameEn}`;
      case 'flood': return `A flood took ${e.lost} people`;
      case 'woodShort': return 'Firewood began to run short';
      case 'woodOk': return 'Firewood recovered';
      case 'riverGone': return 'The river moved away; wells only';
      case 'riverBack': return 'The river came back';
      case 'ruin': return 'Everyone left';
      case 'moved': return 'The water took its ground; it moved to drier land';
      case 'levee': return 'Built a levee along the river';
      case 'leveeUp': return 'The water came over the levee; raised it higher';
      case 'woodlot': return 'Firewood ran short; set a common wood aside, cut in turn';
      case 'peat': return 'Firewood ran short; began cutting peat from the bog';
      case 'stoneHouses': return 'Firewood ran short; began building in stone';
      case 'plant': return 'Planted young trees on open ground';
      case 'fire': return 'A wildfire ran through the woods nearby';
      case 'guardStone': return 'Faced its riverbank with stone to hold the river';
      case 'guardWattle': return 'Staked its riverbank with wattle and willow to hold the river';
      case 'weir': return 'Dammed a stream for a pond';
      case 'hall': return 'Built a meeting hall on the square';
      case 'harbor': return 'Built a jetty; boats went out';
      case 'mill': return 'Built a watermill on the stream';
      case 'palisade': return 'Put up a palisade round the houses';
      case 'granary': return 'Built a granary';
      case 'tower': return 'Raised a tower: a small town now';
      case 'damBreak': return 'The dam burst';
      case 'joined': return `The people of ${e.nameEn} joined`;
      case 'merged': return `Joined ${e.nameEn}`;
      case 'floodedOut': return `Under water; its people went to ${e.nameEn}`;
      default: return e.kind;
    }
  }
  switch (e.kind) {
    case 'found': return e.from ? (e.far ? `${e.from}에서 산 너머로 옮겨 와 세움` : `${e.from}에서 사람들이 와서 세움`) : '처음 사람들이 자리 잡음';
    case 'child': return e.far ? `사람들이 산 너머로 떠나 ${e.name}${eul(e.name)} 세움` : `${e.name}${eul(e.name)} 세움`;
    case 'flood': return `홍수로 ${e.lost}명을 잃음`;
    case 'woodShort': return '땔감이 모자라기 시작함';
    case 'woodOk': return '땔감 사정이 나아짐';
    case 'riverGone': return '강이 멀어져 우물에 기댐';
    case 'riverBack': return '강이 다시 가까워짐';
    case 'ruin': return '사람들이 모두 떠남';
    case 'moved': return '물에 잠겨 마른 땅으로 옮김';
    case 'levee': return '강가에 둑을 쌓음';
    case 'leveeUp': return '물이 둑을 넘어 둑을 더 높임';
    case 'woodlot': return '땔감이 모자라 마을 숲을 정해 돌려 가며 벰';
    case 'peat': return '땔감이 모자라 늪에서 이탄을 캐 땔감으로 씀';
    case 'stoneHouses': return '땔감이 모자라 돌로 집을 짓기 시작함';
    case 'plant': return '빈 땅에 어린나무를 심음';
    case 'fire': return '근처 숲에 산불이 남';
    case 'guardStone': return '강둑에 돌을 쌓아 물길을 붙잡음';
    case 'guardWattle': return '강둑에 버들 말뚝과 섶을 엮어 물길을 붙잡음';
    case 'weir': return '개울을 막아 보를 만듦';
    case 'hall': return '마당에 회관을 지음';
    case 'harbor': return '부두를 놓고 배를 띄움';
    case 'mill': return '개울에 물레방아를 세움';
    case 'palisade': return '집들 둘레에 목책을 두름';
    case 'granary': return '곳간을 지음';
    case 'tower': return '탑을 올림: 작은 고을이 됨';
    case 'damBreak': return '보가 터짐';
    case 'joined': return `${e.name} 사람들이 합쳐 옴`;
    case 'merged': return `${e.name}에 합쳐짐`;
    case 'floodedOut': return `물에 잠겨 사람들이 ${e.name}${ro(e.name)} 감`;
    default: return e.kind;
  }
}

export function pickLang(params) {
  const q = params.get('lang');
  if (q === 'ko' || q === 'en') return q;
  try { const s = localStorage.getItem('lang'); if (s === 'ko' || s === 'en') return s; } catch {}
  return (navigator.language || '').toLowerCase().startsWith('ko') ? 'ko' : 'en';
}
