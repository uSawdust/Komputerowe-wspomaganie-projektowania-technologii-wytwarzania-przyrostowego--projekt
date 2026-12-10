// Wykorzystanie narzędzi GenAI w zakresie: szkic modułu CA (sąsiedztwa VN/Moore/losowe,
// zarodkowanie, rozrost kierunkowy, wersja 3D, Monte Carlo Potts) – narzędzie: Claude (Anthropic).
// Kod zweryfikowany, uruchomiony i przetestowany przez autora.

use std::f32::consts::PI;

// ---------- prosty generator (bez zewnętrznych crate'ów) ----------
pub struct Rng(u64);
impl Rng {
    pub fn new(seed: u64) -> Self { Rng(seed ^ 0x9E37_79B9_7F4A_7C15) }
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    pub fn f32(&mut self) -> f32 { (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32 }
    pub fn below(&mut self, n: usize) -> usize { (self.next_u64() % n as u64) as usize }
    fn gauss(&mut self) -> f32 {
        let (u1, u2) = (self.f32().max(1e-7), self.f32());
        (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()
    }
}

// ---------- sąsiedztwa ----------
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Neighborhood { VonNeumann, Moore, PentagonalRandom, HexagonalRandom }

const VN: [(i32, i32); 4] = [(0, -1), (1, 0), (0, 1), (-1, 0)];
const MOORE: [(i32, i32); 8] = [(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)];
// blok 2x3 zawierający komórkę środkową, bez niej = 5 sąsiadów (4 warianty)
const PENTA: [[(i32, i32); 5]; 4] = [
    [(-1, -1), (0, -1), (-1, 0), (-1, 1), (0, 1)],
    [(0, -1), (1, -1), (1, 0), (0, 1), (1, 1)],
    [(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0)],
    [(-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)],
];
// 6 sąsiadów, 2 warianty (lustrzane)
const HEX: [[(i32, i32); 6]; 2] = [
    [(0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1)],
    [(-1, -1), (0, -1), (-1, 0), (1, 0), (0, 1), (1, 1)],
];

impl Neighborhood {
    /// Losowe sąsiedztwa losują wariant osobno dla każdej komórki w każdym kroku.
    fn offsets(self, rng: &mut Rng) -> &'static [(i32, i32)] {
        match self {
            Neighborhood::VonNeumann => &VN,
            Neighborhood::Moore => &MOORE,
            Neighborhood::PentagonalRandom => &PENTA[rng.below(4)],
            Neighborhood::HexagonalRandom => &HEX[rng.below(2)],
        }
    }
}

// sąsiedztwa 3D (tylko klasyczne – warianty losowe pentagonalne/heksagonalne są zdefiniowane dla 2D)
const VN3: [(i32, i32, i32); 6] = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)];
const MOORE3: [(i32, i32, i32); 26] = {
    let mut t = [(0, 0, 0); 26];
    let mut k = 0;
    let mut dz = -1;
    while dz <= 1 {
        let mut dy = -1;
        while dy <= 1 {
            let mut dx = -1;
            while dx <= 1 {
                if !(dx == 0 && dy == 0 && dz == 0) { t[k] = (dx, dy, dz); k += 1; }
                dx += 1;
            }
            dy += 1;
        }
        dz += 1;
    }
    t
};

// ---------- zarodkowanie ----------
#[derive(Clone, Copy, Debug)]
pub enum Nucleation {
    Random,
    /// gęstość zarodków rośnie liniowo wzdłuż osi X (gradient)
    GradientX,
    /// gęstość zarodków rośnie liniowo wzdłuż osi Y
    GradientY,
    /// zagęszczenie: zarodki skupione wokół losowych ognisk (sigma w komórkach)
    Clustered { clusters: usize, sigma: f32 },
    /// zarodki tylko przy dolnej krawędzi (podłoże) – pod rozrost kolumnowy
    Substrate,
}

// ---------- reguła rozrostu ----------
#[derive(Clone, Copy, Debug)]
pub struct Directional {
    /// kierunek gradientu temperatury [rad], układ ekranu (y w dół): -PI/2 = w górę
    pub dir: f32,
    /// rozrzut orientacji ziaren wokół `dir` [rad] (±spread)
    pub spread: f32,
    /// wykładnik anizotropii krystalicznej (4-krotna symetria), większy = ostrzejsze ramiona
    pub k: f32,
    /// wykładnik czynnika termicznego, większy = silniejsze wydłużenie w kierunku gradientu
    pub m: f32,
    /// minimalne prawdopodobieństwo (0..1) – bez tego rozrost by stanął
    pub floor: f32,
}

#[derive(Clone, Copy, Debug)]
pub enum Rule { Isotropic, Directional(Directional) }

// ---------- siatka ----------
pub struct Grid {
    pub w: usize,
    pub h: usize,
    /// głębokość: 1 = siatka 2D, >1 = siatka 3D (indeks = (z*h + y)*w + x)
    pub d: usize,
    pub cells: Vec<u32>, // 0 = pusta, >0 = id ziarna
    next: Vec<u32>,
    /// periodyczność w osi X (i w Y, jeśli `periodic_y`)
    pub periodic: bool,
    /// periodyczność w osi Y – wyłączana dla wzorców warstwowych (pkt 5), żeby góra nie "widziała" dołu
    pub periodic_y: bool,
    /// aktywny pas wierszy [od, do) – tylko w nim komórki mogą się zmieniać (wzorce, pkt 5)
    pub active: (usize, usize),
    /// strefa każdego wiersza – sąsiad z innej strefy jest ignorowany (twarde granice pasm, pkt 5)
    pub row_zone: Vec<u16>,
    pub jitter: Vec<f32>, // losowy współczynnik orientacji ziarna w [-1,1] (indeks = id); theta = dir + jitter*spread liczone na żywo
}

impl Grid {
    pub fn new(w: usize, h: usize, periodic: bool) -> Self {
        Grid {
            w, h, d: 1, cells: vec![0; w * h], next: vec![0; w * h],
            periodic, periodic_y: periodic, active: (0, h), row_zone: vec![0; h], jitter: vec![0.0],
        }
    }

    /// Siatka 3D n×n×n.
    pub fn new3(n: usize, periodic: bool) -> Self {
        let mut g = Grid::new(n, n, periodic);
        g.d = n;
        g.cells = vec![0; n * n * n];
        g.next = vec![0; n * n * n];
        g
    }

    pub fn is3d(&self) -> bool { self.d > 1 }

    /// Liczba pustych komórek w wierszach [ya, yb).
    pub fn empty_in_rows(&self, ya: usize, yb: usize) -> usize {
        self.cells[ya * self.w..yb * self.w].iter().filter(|&&c| c == 0).count()
    }

    /// Liczba ziaren faktycznie widocznych na siatce (po cofnięciu kroków część id znika).
    pub fn visible_grains(&self) -> usize {
        let mut seen = vec![false; self.jitter.len()];
        let mut n = 0;
        for &c in &self.cells {
            if c != 0 && !seen[c as usize] { seen[c as usize] = true; n += 1; }
        }
        n
    }

    /// Losowe zarodki w pustych komórkach wierszy [ya, yb). Zwraca liczbę postawionych.
    pub fn seed_rows(&mut self, n: usize, ya: usize, yb: usize, rng: &mut Rng) -> usize {
        let (mut placed, mut tries) = (0, 0);
        while placed < n && tries < n * 200 + 100 {
            tries += 1;
            let (x, y) = (rng.below(self.w), ya + rng.below((yb - ya).max(1)));
            let i = y * self.w + x;
            if self.cells[i] != 0 { continue; }
            let id = self.add_grain(rng);
            self.cells[i] = id;
            placed += 1;
        }
        placed
    }

    pub fn empty_count(&self) -> usize { self.cells.iter().filter(|&&c| c == 0).count() }
    pub fn grain_count(&self) -> usize { self.jitter.len() - 1 }

    fn add_grain(&mut self, rng: &mut Rng) -> u32 {
        self.jitter.push(rng.f32() * 2.0 - 1.0);
        (self.jitter.len() - 1) as u32
    }

    pub fn place_seeds(&mut self, n: usize, mode: Nucleation, rng: &mut Rng) {
        let (w, h) = (self.w, self.h);
        let centers: Vec<(f32, f32)> = match mode {
            Nucleation::Clustered { clusters, .. } =>
                (0..clusters.max(1)).map(|_| (rng.f32() * w as f32, rng.f32() * h as f32)).collect(),
            _ => vec![],
        };
        let mut placed = 0;
        let mut tries = 0;
        while placed < n && tries < n * 200 {
            tries += 1;
            let (x, y) = match mode {
                Nucleation::Random => (rng.below(w), rng.below(h)),
                Nucleation::GradientX => {
                    let (x, y) = (rng.below(w), rng.below(h));
                    let p = 0.03 + 0.97 * x as f32 / (w - 1) as f32;
                    if rng.f32() > p { continue; }
                    (x, y)
                }
                Nucleation::GradientY => {
                    let (x, y) = (rng.below(w), rng.below(h));
                    let p = 0.03 + 0.97 * y as f32 / (h - 1) as f32;
                    if rng.f32() > p { continue; }
                    (x, y)
                }
                Nucleation::Clustered { sigma, .. } => {
                    let c = centers[rng.below(centers.len())];
                    let x = (c.0 + rng.gauss() * sigma).round() as i64;
                    let y = (c.1 + rng.gauss() * sigma).round() as i64;
                    (x.rem_euclid(w as i64) as usize, y.rem_euclid(h as i64) as usize)
                }
                Nucleation::Substrate => (rng.below(w), h - 1),
            };
            // w 3D losowana jest też współrzędna z (ogniska: z rozkładu normalnego wokół środka siatki)
            let z = match (self.d > 1, mode) {
                (false, _) => 0,
                (true, Nucleation::Clustered { sigma, .. }) =>
                    ((self.d as f32 / 2.0 + rng.gauss() * sigma).round() as i64).rem_euclid(self.d as i64) as usize,
                (true, _) => rng.below(self.d),
            };
            let i = (z * h + y) * w + x;
            if self.cells[i] != 0 { continue; }
            let id = self.add_grain(rng);
            self.cells[i] = id;
            placed += 1;
        }
    }

    #[inline]
    fn at(&self, x: i32, y: i32) -> Option<usize> {
        let (w, h) = (self.w as i32, self.h as i32);
        let x = if self.periodic { x.rem_euclid(w) } else if x < 0 || x >= w { return None } else { x };
        let y = if self.periodic_y { y.rem_euclid(h) } else if y < 0 || y >= h { return None } else { y };
        Some((y * w + x) as usize)
    }

    /// Jeden krok synchroniczny (podwójny bufor). Zwraca liczbę zmienionych komórek.
    pub fn step(&mut self, nb: Neighborhood, rule: &Rule, rng: &mut Rng) -> usize {
        self.next.copy_from_slice(&self.cells);
        // kąt wektora sąsiad -> komórka dla każdego przesunięcia (dx,dy) z {-1,0,1}^2
        let phi_tab: [f32; 9] = std::array::from_fn(|k| {
            let (dx, dy) = ((k % 3) as i32 - 1, (k / 3) as i32 - 1);
            (-dy as f32).atan2(-dx as f32)
        });
        let mut changed = 0;
        for y in self.active.0 as i32..self.active.1 as i32 {
            for x in 0..self.w as i32 {
                let i = y as usize * self.w + x as usize;
                if self.cells[i] != 0 { continue; }
                let offs = nb.offsets(rng);
                let zone = self.row_zone[y as usize];
                let mut cand = [0u32; 8];
                let mut nc = 0;
                match rule {
                    Rule::Isotropic => {
                        for &(dx, dy) in offs {
                            if let Some(j) = self.at(x + dx, y + dy) {
                                if self.row_zone[j / self.w] != zone { continue; }
                                let g = self.cells[j];
                                if g != 0 { cand[nc] = g; nc += 1; }
                            }
                        }
                        if nc == 0 { continue; }
                        // najczęstsze ziarno wśród sąsiadów; remis rozstrzygany losowo,
                        // inaczej wygrywałby zawsze sąsiad sprawdzany pierwszy (np. górny)
                        let (mut best_n, mut ties, mut nt) = (0, [0u32; 8], 0);
                        for a in 0..nc {
                            let n = cand[..nc].iter().filter(|&&g| g == cand[a]).count();
                            if n > best_n { best_n = n; nt = 0; }
                            if n == best_n && !ties[..nt].contains(&cand[a]) { ties[nt] = cand[a]; nt += 1; }
                        }
                        self.next[i] = if nt == 1 { ties[0] } else { ties[rng.below(nt)] };
                        changed += 1;
                    }
                    Rule::Directional(d) => {
                        for &(dx, dy) in offs {
                            if let Some(j) = self.at(x + dx, y + dy) {
                                if self.row_zone[j / self.w] != zone { continue; }
                                let g = self.cells[j];
                                if g == 0 { continue; }
                                // wektor sąsiad -> komórka = (-dx,-dy)
                                let phi = phi_tab[((dy + 1) * 3 + (dx + 1)) as usize];
                                if rng.f32() < d.prob(d.dir + self.jitter[g as usize] * d.spread, phi) {
                                    cand[nc] = g; nc += 1;
                                }
                            }
                        }
                        if nc == 0 { continue; }
                        self.next[i] = cand[rng.below(nc)];
                        changed += 1;
                    }
                }
            }
        }
        std::mem::swap(&mut self.cells, &mut self.next);
        changed
    }
}

impl Grid {
    #[inline]
    fn at3(&self, x: i32, y: i32, z: i32) -> Option<usize> {
        let (w, h, d) = (self.w as i32, self.h as i32, self.d as i32);
        let wrap = |v: i32, n: i32| if self.periodic { Some(v.rem_euclid(n)) } else if v < 0 || v >= n { None } else { Some(v) };
        Some(((wrap(z, d)? * h + wrap(y, h)?) * w + wrap(x, w)?) as usize)
    }

    /// Indeksy sąsiadów komórki `i` (2D albo 3D) – wspólne dla rozrostu 3D i Monte Carlo.
    fn neighbors(&self, i: usize, nb: Neighborhood, rng: &mut Rng, out: &mut [usize; 26]) -> usize {
        let (w, h) = (self.w, self.h);
        let (x, y, z) = ((i % w) as i32, ((i / w) % h) as i32, (i / (w * h)) as i32);
        let mut n = 0;
        if self.d > 1 {
            let offs: &[(i32, i32, i32)] = if nb == Neighborhood::VonNeumann { &VN3 } else { &MOORE3 };
            for &(dx, dy, dz) in offs {
                if let Some(j) = self.at3(x + dx, y + dy, z + dz) { out[n] = j; n += 1; }
            }
        } else {
            for &(dx, dy) in nb.offsets(rng) {
                if let Some(j) = self.at(x + dx, y + dy) { out[n] = j; n += 1; }
            }
        }
        n
    }

    /// Krok rozrostu CA w 3D (reguła izotropowa: najczęstsze ziarno wśród sąsiadów, remis losowo).
    pub fn step3d(&mut self, nb: Neighborhood, rng: &mut Rng) -> usize {
        self.next.copy_from_slice(&self.cells);
        let mut nbr = [0usize; 26];
        let mut changed = 0;
        for i in 0..self.cells.len() {
            if self.cells[i] != 0 { continue; }
            let k = self.neighbors(i, nb, rng, &mut nbr);
            let (mut cand, mut nc) = ([0u32; 26], 0);
            for &j in &nbr[..k] {
                if self.cells[j] != 0 { cand[nc] = self.cells[j]; nc += 1; }
            }
            if nc == 0 { continue; }
            let (mut best_n, mut ties, mut nt) = (0, [0u32; 26], 0);
            for a in 0..nc {
                let c = cand[..nc].iter().filter(|&&g| g == cand[a]).count();
                if c > best_n { best_n = c; nt = 0; }
                if c == best_n && !ties[..nt].contains(&cand[a]) { ties[nt] = cand[a]; nt += 1; }
            }
            self.next[i] = ties[rng.below(nt)];
            changed += 1;
        }
        std::mem::swap(&mut self.cells, &mut self.next);
        changed
    }

    /// Start Monte Carlo: każda komórka dostaje losowy stan z {1..q}.
    pub fn fill_random_states(&mut self, q: usize, rng: &mut Rng) {
        let first = self.jitter.len() as u32;
        for _ in 0..q.max(1) { self.add_grain(rng); }
        for c in self.cells.iter_mut() {
            *c = first + rng.below(q.max(1)) as u32;
        }
    }

    /// Jeden krok Monte Carlo (MCS) – model Pottsa.
    /// Energia komórki: E = J · liczba sąsiadów o innym stanie (J = 1, Hamiltonian H = Σ (1 − δ(Si, Sj))).
    /// Każda komórka jest odwiedzana raz, w losowej kolejności; aktualizacja w miejscu (bez drugiej przestrzeni).
    /// Nowy stan = stan losowego sąsiada; akceptacja gdy ΔE ≤ 0, a przy kT > 0 także z p = exp(−ΔE / kT).
    /// Komórki puste (np. po niedokończonym CA) są pomijane. Zwraca liczbę zmian.
    pub fn mc_step(&mut self, nb: Neighborhood, kt: f32, rng: &mut Rng, order: &mut Vec<u32>) -> usize {
        let n = self.cells.len();
        if order.len() != n { *order = (0..n as u32).collect(); }
        // losowa permutacja (Fisher–Yates)
        for k in (1..n).rev() { order.swap(k, rng.below(k + 1)); }
        let mut nbr = [0usize; 26];
        let mut changed = 0;
        for &oi in order.iter() {
            let i = oi as usize;
            let s = self.cells[i];
            if s == 0 { continue; }
            let k = self.neighbors(i, nb, rng, &mut nbr);
            let nbs = &nbr[..k];
            // kandydat: stan losowego (niepustego) sąsiada różnego od obecnego
            let (mut other, mut no) = ([0u32; 26], 0);
            for &j in nbs {
                let c = self.cells[j];
                if c != 0 && c != s { other[no] = c; no += 1; }
            }
            if no == 0 { continue; } // komórka wewnątrz ziarna – nic do zrobienia
            let cand = other[rng.below(no)];
            let e = |state: u32| nbs.iter().filter(|&&j| { let c = self.cells[j]; c != 0 && c != state }).count() as f32;
            let de = e(cand) - e(s);
            if de <= 0.0 || (kt > 0.0 && rng.f32() < (-de / kt).exp()) {
                self.cells[i] = cand;
                changed += 1;
            }
        }
        changed
    }
}

impl Directional {
    /// Prawdopodobieństwo przejęcia komórki przez ziarno o orientacji `theta`
    /// z sąsiada leżącego w kierunku `phi`.
    fn prob(&self, theta: f32, phi: f32) -> f32 {
        let crystal = (0.5 * (1.0 + (4.0 * (phi - theta)).cos())).powf(self.k);
        let thermal = (0.5 * (1.0 + (phi - self.dir).cos())).powf(self.m);
        (self.floor + (1.0 - self.floor) * crystal * thermal).clamp(0.0, 1.0)
    }
}

/// Stały kolor z id ziarna (do rysowania w GUI).
pub fn color(id: u32) -> [u8; 3] {
    if id == 0 { return [255, 255, 255]; }
    let mut h = id.wrapping_mul(2654435761);
    h ^= h >> 15; h = h.wrapping_mul(2246822519); h ^= h >> 13;
    [(h & 0xFF) as u8 | 0x30, ((h >> 8) & 0xFF) as u8 | 0x30, ((h >> 16) & 0xFF) as u8 | 0x30]
}
