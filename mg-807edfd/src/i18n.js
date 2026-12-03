// Words on the page in Korean and English. The language follows the browser (Korean if it is
// Korean, otherwise English) unless ?lang=ko|en is given or the player has switched it.
export const TEXT = {
  ko: {
    title: '이름 미정', pageTitle: '이름 미정',
    description: '산맥 위에 물이 흐르고 마을이 자라는 시뮬레이션',
    hint: '도구를 고르고 땅을 톡 · 마을을 누르면 마을 이야기',
    stone: '돌', rain: '비', tree: '나무', spring: '샘',
    fast: '빠르게', regen: '새 지형', toSim: '시뮬레이션', toNatural: '자연', lang: 'EN',
    touches: '손길: 10년에 하나씩 차올라요', close: '닫기',
    seasons: ['봄', '여름', '가을', '겨울'],
    clock: (y, s) => `${y}년 · ${s}`,
    clockVillages: (y, s, n, p) => `${y}년 · ${s} · 마을 ${n}곳 ${p}명`,
    computing: (y) => `${y}년까지 계산 중`,
    meaning: (m) => `이름 풀이: ${m}`,
    now: (pop, peak, cap) => `${pop}명 · 가장 많을 때 ${peak}명 · 땅이 먹여 살릴 수 있는 수 ${cap}명`,
    ruinNow: (y, peak) => `폐허 · ${y}년에 비었어요 · 가장 많을 때 ${peak}명`,
    founded: (y) => `세운 해 ${y}년`, river: '물: 강가', well: '물: 우물에 기댐',
    wood: (w) => `땔감: ${w}`, woodLevels: ['넉넉함', '빠듯함', '모자람'], floods: (n) => `홍수 ${n}번`,
    year: (y) => `${y}년`,
  },
  en: {
    title: 'Untitled', pageTitle: 'Untitled',
    description: 'Water runs down a mountain range and villages grow along it',
    hint: 'Pick a tool and tap the ground · tap a village for its story',
    stone: 'Stone', rain: 'Rain', tree: 'Tree', spring: 'Spring',
    fast: 'Faster', regen: 'New land', toSim: 'Simulation', toNatural: 'Natural', lang: '한',
    touches: 'Touches: one comes back every 10 years', close: 'Close',
    seasons: ['Spring', 'Summer', 'Autumn', 'Winter'],
    clock: (y, s) => `Year ${y} · ${s}`,
    clockVillages: (y, s, n, p) => `Year ${y} · ${s}\n${n} villages · ${p} people`, // two lines: too long for one on a phone
    computing: (y) => `Computing to year ${y}`,
    meaning: (m) => m,
    now: (pop, peak, cap) => `${pop} people · peak ${peak} · the land can feed ${cap}`,
    ruinNow: (y, peak) => `Ruins · abandoned in year ${y} · peak ${peak}`,
    founded: (y) => `Founded in year ${y}`, river: 'Water: river', well: 'Water: wells',
    wood: (w) => `Firewood: ${w}`, woodLevels: ['plenty', 'tight', 'short'], floods: (n) => `Floods: ${n}`,
    year: (y) => `Year ${y}`,
  },
};

// object particle: 을/를 after a word, depending on whether its last syllable ends in a consonant
const eul = (w) => { const c = w.charCodeAt(w.length - 1) - 0xac00; return c >= 0 && c < 11172 && c % 28 ? '을' : '를'; };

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
    default: return e.kind;
  }
}

export function pickLang(params) {
  const q = params.get('lang');
  if (q === 'ko' || q === 'en') return q;
  try { const s = localStorage.getItem('lang'); if (s === 'ko' || s === 'en') return s; } catch {}
  return (navigator.language || '').toLowerCase().startsWith('ko') ? 'ko' : 'en';
}
