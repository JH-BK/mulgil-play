// Words on the page in Korean and English. The language follows the browser (Korean if it is
// Korean, otherwise English) unless ?lang=ko|en is given or the player has switched it.
export const TEXT = {
  ko: {
    title: '이름 미정', pageTitle: '이름 미정',
    description: '산맥 위에 물이 흐르고 마을이 자라는 시뮬레이션',
    hint: '도구를 고르고 땅을 톡 · 마을을 누르면 마을 이야기',
    // the model runs fast on purpose; said once, under the hint (see README, 실제와의 비교)
    speedNote: '빨리 감은 모형이에요: 땅과 강은 실제보다 수십 배, 마을은 열 배쯤 빨리 변해요',
    stone: '돌', rain: '비', tree: '나무', spring: '샘',
    fast: '빠르게', regen: '새 지형', toSim: '시뮬레이션', toNatural: '자연', lang: 'EN',
    touches: '손길: 10년에 하나씩 차올라요', close: '닫기',
    // the slow climate, named by whichever swing stands out most right now
    climate: (wet, warm) => spellName(wet, warm, ['비가 잦은 시기', '가문 시기', '따뜻한 시기', '추운 시기', '고른 날씨']),
    clock: (y, s) => `${y}년 · ${s}`,
    clockVillages: (y, s, n, p) => `${y}년 · ${s}\n마을 ${n}곳 ${p}명`,
    computing: (y) => `${y}년까지 계산 중`,
    meaning: (m) => `이름 풀이: ${m}`,
    now: (pop, peak, cap) => `${pop}명 · 가장 많을 때 ${peak}명 · 땅이 먹여 살릴 수 있는 수 ${cap}명`,
    ruinNow: (y, peak) => `폐허 · ${y}년에 비었어요 · 가장 많을 때 ${peak}명`,
    founded: (y) => `세운 해 ${y}년`, river: '물: 강가', well: '물: 우물에 기댐',
    wood: (w) => `땔감: ${w}`, woodLevels: ['넉넉함', '빠듯함', '모자람'], floods: (n) => `홍수 ${n}번`,
    year: (y) => `${y}년`,
    // what came of the player's touches, and big weather (see followTouches in worker.js)
    notes: {
      stoneDry: () => '돌 둘레에 물길이 없어요. 물이 흐르는 골에 놓아야 물길이 바뀌어요',
      stoneMoved: (y) => `돌을 놓은 지 ${y}년: 물길이 옮겨 갔어요`,
      treePlanted: () => '어린나무를 심었어요. 숲이 되기까지 수십 년 걸려요',
      treeGrown: (y) => `심은 나무가 ${y}년 만에 숲이 되었어요`,
      springRiver: () => '샘물이 개울이 되어 흘러요',
      springVillage: (y) => `샘을 낸 지 ${y}년: 샘물 곁에 새 마을이 생겼어요`,
      rainFlood: () => '부른 비로 개울이 넘쳤어요',
      rainVillage: () => '부른 비에 마을이 물에 잠겼어요',
      rainQuiet: () => '부른 비는 땅에 스며들고 개울로 빠져나갔어요',
      greatStorm: () => '큰비가 몰려와요',
    },
  },
  en: {
    title: 'Untitled', pageTitle: 'Untitled',
    description: 'Water runs down a mountain range and villages grow along it',
    hint: 'Pick a tool and tap the ground · tap a village for its story',
    speedNote: 'A fast-forwarded model: land and rivers change tens of times faster than real ones, villages about ten times',
    stone: 'Stone', rain: 'Rain', tree: 'Tree', spring: 'Spring',
    fast: 'Faster', regen: 'New land', toSim: 'Simulation', toNatural: 'Natural', lang: '한',
    touches: 'Touches: one comes back every 10 years', close: 'Close',
    climate: (wet, warm) => spellName(wet, warm, ['Wet years', 'Dry years', 'Warm years', 'Cold years', 'Mild years']),
    clock: (y, s) => `Year ${y} · ${s}`,
    clockVillages: (y, s, n, p) => `Year ${y} · ${s}\n${n} villages · ${p} people`, // two lines: too long for one on a phone
    computing: (y) => `Computing to year ${y}`,
    meaning: (m) => m,
    now: (pop, peak, cap) => `${pop} people · peak ${peak} · the land can feed ${cap}`,
    ruinNow: (y, peak) => `Ruins · abandoned in year ${y} · peak ${peak}`,
    founded: (y) => `Founded in year ${y}`, river: 'Water: river', well: 'Water: wells',
    wood: (w) => `Firewood: ${w}`, woodLevels: ['plenty', 'tight', 'short'], floods: (n) => `Floods: ${n}`,
    year: (y) => `Year ${y}`,
    notes: {
      stoneDry: () => 'No stream runs by this stone. Put one in a valley with water to turn a stream',
      stoneMoved: (y) => `${y} years after the stone: the stream has moved`,
      treePlanted: () => 'Saplings planted. It takes decades to become a wood',
      treeGrown: (y) => `The planted trees became a wood in ${y} years`,
      springRiver: () => "The spring's water now runs as a stream",
      springVillage: (y) => `${y} years after the spring: a new village by its water`,
      rainFlood: () => 'The rain you called flooded the brooks',
      rainVillage: () => 'The rain you called flooded a village',
      rainQuiet: () => 'The rain you called soaked in and ran off down the streams',
      greatStorm: () => 'A great storm is coming',
    },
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
      case 'weir': return 'Dammed a stream for a pond';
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
    case 'weir': return '개울을 막아 보를 만듦';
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
