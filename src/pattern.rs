// Wykorzystanie narzędzi GenAI w zakresie: szkic modułu wzorców mikrostruktury (pkt 5 – zajęcia 10)
// – narzędzie: Claude (Anthropic). Kod zweryfikowany, uruchomiony i przetestowany przez autora.
//
// Generacja cyfrowej mikrostruktury z zadanym wzorcem (paternem).
// Wzorzec = lista etapów. Każdy etap ma:
//   - pas wierszy, w którym komórki mogą rosnąć (reszta siatki jest "zamrożona"),
//   - zarodki dokładane na początku etapu,
//   - regułę rozrostu,
//   - warunek końca (pas pełny albo zadana liczba kroków).
// Kiedy etap się kończy, startuje następny – wszystko w jednym przebiegu automatu.

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Pattern {
    /// zwykły tryb: zarodkowanie i reguła z panelu
    None,
    /// druk 3D warstwa po warstwie: każda warstwa rośnie kierunkowo w górę na poprzedniej
    AmLayers,
    /// cienka warstwa wg modelu Thorntona: drobne ziarna przy podłożu, nad nimi kolumny (strefa T)
    ThorntonZoneT,
    /// naprzemienne pasma drobnych i grubych ziaren
    Bands,
    /// mikrostruktura bimodalna: zarodkowanie w dwóch falach (duże + małe ziarna)
    Bimodal,
}

impl Pattern {
    pub fn from_index(i: i32) -> Self {
        match i {
            1 => Pattern::AmLayers,
            2 => Pattern::ThorntonZoneT,
            3 => Pattern::Bands,
            4 => Pattern::Bimodal,
            _ => Pattern::None,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub enum StageRule {
    /// reguła izotropowa (najczęstszy sąsiad)
    Isotropic,
    /// reguła kierunkowa z gradientem w górę (−90°); rozrzut, k i m z panelu
    DirectionalUp,
}

#[derive(Clone, Copy, Debug)]
pub enum Seeds {
    None,
    /// `n` zarodków losowo w wierszach [ya, yb)
    Rows { n: usize, ya: usize, yb: usize },
    /// pasma poziome: `count` pasm, `n` zarodków łącznie, ułamek `fine` trafia do pasm drobnych (parzystych)
    Bands { n: usize, count: usize, fine: f32 },
}

#[derive(Clone, Copy, Debug)]
pub enum End {
    /// pas wierszy etapu jest pełny
    Full,
    /// po zadanej liczbie kroków (albo wcześniej, jeśli pas się zapełni)
    Steps(usize),
}

#[derive(Clone, Copy, Debug)]
pub struct Stage {
    pub y0: usize,
    pub y1: usize,
    pub seeds: Seeds,
    pub rule: StageRule,
    pub end: End,
}

/// Buduje etapy wzorca dla siatki o wysokości `h`.
/// `n` – liczba zarodków z panelu, `layers` – liczba warstw (tylko AmLayers).
pub fn stages(p: Pattern, n: usize, layers: usize, h: usize) -> Vec<Stage> {
    let n = n.max(1);
    match p {
        Pattern::None => vec![],

        Pattern::AmLayers => {
            // warstwy od dołu; ostatnia (górna) dostaje resztę wierszy
            let l = layers.clamp(1, 32);
            let lh = (h / l).max(1);
            (0..l)
                .map(|i| {
                    let y1 = h - i * lh;
                    let y0 = if i == l - 1 { 0 } else { y1 - lh };
                    // 1. warstwa: zarodki na podłożu. Kolejne: pas drobnych zarodków na dnie warstwy
                    // (granica przetopienia) – część kolumn z warstwy niżej rośnie dalej (epitaksja),
                    // część zostaje zablokowana przez nowe ziarna, więc granice warstw są widoczne.
                    let seeds = if i == 0 {
                        Seeds::Rows { n, ya: y1 - 1, yb: y1 }
                    } else {
                        Seeds::Rows { n: n * 2, ya: y1 - 4.min(lh), yb: y1 }
                    };
                    Stage {
                        y0,
                        y1,
                        seeds,
                        rule: StageRule::DirectionalUp,
                        end: End::Full,
                    }
                })
                .collect()
        }

        Pattern::ThorntonZoneT => {
            // dolne 20% wysokości: dużo zarodków i rozrost izotropowy -> drobne ziarna równoosiowe;
            // reszta: bez nowych zarodków, rozrost kierunkowy w górę -> konkurencja i kolumny
            let band = h / 5;
            vec![
                Stage { y0: h - band, y1: h, seeds: Seeds::Rows { n: n * 4, ya: h - band, yb: h }, rule: StageRule::Isotropic, end: End::Full },
                Stage { y0: 0, y1: h - band, seeds: Seeds::None, rule: StageRule::DirectionalUp, end: End::Full },
            ]
        }

        Pattern::Bands => vec![Stage {
            y0: 0,
            y1: h,
            seeds: Seeds::Bands { n: n * 4, count: BANDS, fine: 0.85 },
            rule: StageRule::Isotropic,
            end: End::Full,
        }],

        Pattern::Bimodal => vec![
            // 1. fala: mało zarodków, rosną przez h/8 kroków -> duże ziarna
            Stage { y0: 0, y1: h, seeds: Seeds::Rows { n: (n / 4).max(1), ya: 0, yb: h }, rule: StageRule::Isotropic, end: End::Steps(h / 8) },
            // 2. fala: dużo zarodków w pozostałych pustych miejscach -> drobne ziarna
            Stage { y0: 0, y1: h, seeds: Seeds::Rows { n: n * 6, ya: 0, yb: h }, rule: StageRule::Isotropic, end: End::Full },
        ],
    }
}

/// Strefy wierszy: ziarno nie przechodzi do innej strefy. Używane tylko przez pasma.
pub fn zones(p: Pattern, h: usize) -> Vec<u16> {
    match p {
        Pattern::Bands => {
            let bh = (h / BANDS).max(1);
            (0..h).map(|y| (y / bh).min(BANDS - 1) as u16).collect()
        }
        _ => vec![0; h],
    }
}

const BANDS: usize = 6;

/// Stawia zarodki etapu na siatce.
pub fn place(seeds: Seeds, g: &mut crate::ca::Grid, rng: &mut crate::ca::Rng) {
    match seeds {
        Seeds::None => {}
        Seeds::Rows { n, ya, yb } => {
            g.seed_rows(n, ya, yb, rng);
        }
        Seeds::Bands { n, count, fine } => {
            let count = count.max(2);
            let bh = g.h / count;
            let (n_fine, n_coarse) = (n as f32 * fine, n as f32 * (1.0 - fine));
            let half = (count / 2) as f32;
            for b in 0..count {
                let ya = b * bh;
                let yb = if b == count - 1 { g.h } else { ya + bh };
                let k = if b % 2 == 0 { n_fine / half } else { n_coarse / half };
                g.seed_rows((k.round() as usize).max(1), ya, yb, rng);
            }
        }
    }
}
