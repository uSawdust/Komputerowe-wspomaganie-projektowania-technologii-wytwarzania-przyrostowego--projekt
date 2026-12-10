// Wykorzystanie narzędzi GenAI w zakresie: szkielet projektu, logika CA, sąsiedztwa,
// zarodkowanie, rozrost kierunkowy, GUI, oś czasu, tryb 3D (widok kostki), Monte Carlo; weryfikacja i testy: autor.
slint::include_modules!();

mod ca;
mod pattern;

use ca::{color, Directional, Grid, Neighborhood, Nucleation, Rng, Rule};
use pattern::{End, Pattern, Stage, StageRule};
use slint::{Rgb8Pixel, SharedPixelBuffer};
use std::{cell::RefCell, rc::Rc, time::Duration};

const W: usize = 256;
const H: usize = 256;
const N3: usize = 64; // bok siatki 3D (64³ = 262 144 komórek)
const VOX: f32 = 5.0; // piksele na woksel w widoku kostki
const EMPTY: [u8; 3] = [0x11, 0x0b, 0x00]; // puste komórki (#110b00)
const BORDER: [u8; 3] = [0x12, 0x12, 0x10]; // granice ziaren (#121210)

/// Stan etapu wzorca (pkt 5) po danym kroku – zapisywany w historii, żeby oś czasu cofała też etapy.
#[derive(Clone, Copy, Default)]
struct Meta {
    stage: usize,       // numer bieżącego etapu wzorca
    stage_steps: usize, // kroki wykonane w tym etapie
    stall: usize,       // ile kolejnych kroków nic się nie zmieniło (zabezpieczenie przed zawieszeniem)
}

/// Stan symulacji + historia kroków (oś czasu).
/// `hist[k]` = (zmiany w kroku k+1 jako (indeks, stara wartość, nowa wartość), stan etapu po kroku),
/// `pos` = ile kroków jest nałożonych. Stara wartość jest potrzebna dla Monte Carlo (ziarno -> inne ziarno).
struct Sim {
    grid: Grid,
    rng: Rng,
    hist: Vec<(Vec<(u32, u32, u32)>, Meta)>,
    pos: usize,
    stages: Vec<Stage>, // pusty = zwykły tryb (bez wzorca)
    meta: Meta,
    mc: bool,        // metoda: false = automat komórkowy, true = Monte Carlo (Potts)
    order: Vec<u32>, // bufor kolejności odwiedzania komórek w MC
}

impl Sim {
    #[allow(clippy::too_many_arguments)]
    fn reset(&mut self, n_seeds: usize, nuc: Nucleation, periodic: bool, pat: Pattern, layers: usize, three_d: bool, mc: bool) {
        self.grid = if three_d { Grid::new3(N3, periodic) } else { Grid::new(W, H, periodic) };
        self.mc = mc;
        // wzorce (pkt 5) są zdefiniowane tylko dla CA 2D
        let pat = if three_d || mc { Pattern::None } else { pat };
        self.stages = pattern::stages(pat, n_seeds, layers, H);
        if !three_d {
            self.grid.row_zone = pattern::zones(pat, H);
        }
        self.meta = Meta::default();
        if mc {
            // Monte Carlo startuje z przestrzeni wypełnionej losowymi stanami 1..Q
            self.grid.fill_random_states(n_seeds, &mut self.rng);
        } else if let Some(st) = self.stages.first().copied() {
            pattern::place(st.seeds, &mut self.grid, &mut self.rng);
        } else {
            self.grid.place_seeds(n_seeds, nuc, &mut self.rng);
        }
        self.hist.clear();
        self.pos = 0;
    }

    /// Czy bieżący etap wzorca się skończył.
    fn stage_done(&self) -> bool {
        let st = &self.stages[self.meta.stage];
        self.grid.empty_in_rows(st.y0, st.y1) == 0
            || self.meta.stall >= 60
            || matches!(st.end, End::Steps(n) if self.meta.stage_steps >= n)
    }

    /// Koniec całej symulacji (na końcu historii nie ma już czego liczyć).
    fn finished(&self) -> bool {
        if self.pos < self.hist.len() {
            return false;
        }
        if self.mc {
            // MC nie ma naturalnego końca – działa do Stop (chyba że siatka jest zupełnie pusta)
            return self.grid.empty_count() == self.grid.cells.len();
        }
        if self.stages.is_empty() || self.grid.is3d() {
            self.grid.grain_count() == 0 || self.grid.empty_count() == 0
        } else {
            self.meta.stage + 1 == self.stages.len() && self.stage_done()
        }
    }

    /// Krok w przód: najpierw odtwarza zapisaną historię, potem liczy nowe kroki.
    fn forward(&mut self, nb: Neighborhood, rule: &Rule, dir: Directional, periodic: bool, kt: f32) -> bool {
        if self.pos < self.hist.len() {
            for &(i, _, g) in &self.hist[self.pos].0 {
                self.grid.cells[i as usize] = g;
            }
            self.meta = self.hist[self.pos].1;
            self.pos += 1;
            return true;
        }
        if self.finished() {
            return false;
        }
        let before = self.grid.cells.clone();
        if self.mc {
            // Monte Carlo (Potts) – 2D albo 3D, jeden krok = jedno odwiedzenie każdej komórki (MCS)
            self.grid.active = (0, self.grid.h);
            self.grid.periodic = periodic;
            self.grid.periodic_y = periodic;
            self.grid.mc_step(nb, kt, &mut self.rng, &mut self.order);
        } else if self.grid.is3d() {
            // CA 3D – reguła izotropowa
            self.grid.periodic = periodic;
            self.grid.step3d(nb, &mut self.rng);
        } else if self.stages.is_empty() {
            // zwykły tryb – cała siatka, ustawienia z panelu
            self.grid.active = (0, H);
            self.grid.periodic = periodic;
            self.grid.periodic_y = periodic;
            self.grid.step(nb, rule, &mut self.rng);
        } else {
            // wzorzec: przejście do następnego etapu + jego zarodki
            if self.stage_done() {
                self.meta = Meta { stage: self.meta.stage + 1, ..Meta::default() };
                let seeds = self.stages[self.meta.stage].seeds;
                pattern::place(seeds, &mut self.grid, &mut self.rng);
            }
            let st = self.stages[self.meta.stage];
            self.grid.active = (st.y0, st.y1);
            self.grid.periodic = periodic; // w poziomie wg panelu
            self.grid.periodic_y = false; // w pionie nigdy – warstwy nie mogą się "zawijać"
            let r = match st.rule {
                StageRule::Isotropic => Rule::Isotropic,
                StageRule::DirectionalUp => Rule::Directional(Directional { dir: -std::f32::consts::FRAC_PI_2, ..dir }),
            };
            let changed = self.grid.step(nb, &r, &mut self.rng);
            self.meta.stage_steps += 1;
            self.meta.stall = if changed == 0 { self.meta.stall + 1 } else { 0 };
        }
        // zapis zmian do osi czasu: (indeks, stara wartość, nowa wartość)
        let diff: Vec<(u32, u32, u32)> = self
            .grid
            .cells
            .iter()
            .zip(&before)
            .enumerate()
            .filter(|(_, (now, old))| now != old)
            .map(|(i, (now, old))| (i as u32, *old, *now))
            .collect();
        self.hist.push((diff, self.meta));
        self.pos += 1;
        true
    }

    /// Krok wstecz: przywraca stare wartości komórek zmienionych w ostatnim kroku i stan etapu.
    fn back(&mut self) -> bool {
        if self.pos == 0 {
            return false;
        }
        self.pos -= 1;
        for &(i, old, _) in &self.hist[self.pos].0 {
            self.grid.cells[i as usize] = old;
        }
        self.meta = if self.pos == 0 { Meta::default() } else { self.hist[self.pos - 1].1 };
        true
    }

    /// Skok do kroku `t` w obrębie zapisanej historii.
    fn seek(&mut self, t: usize) {
        let t = t.min(self.hist.len());
        while self.pos > t {
            self.back();
        }
        while self.pos < t {
            for &(i, _, g) in &self.hist[self.pos].0 {
                self.grid.cells[i as usize] = g;
            }
            self.meta = self.hist[self.pos].1;
            self.pos += 1;
        }
    }

    /// Po zmianie ustawień rozrostu kroki "z przyszłości" są nieaktualne – odcinamy je.
    fn drop_future(&mut self) {
        self.hist.truncate(self.pos);
    }
}

/// Zapis wyniku (pkt 5): obraz PNG + plik tekstowy "x y id" (do FEM / OVITO).
/// Pliki trafiają do folderu `wyniki` obok miejsca uruchomienia programu.
fn export(g: &Grid, borders: bool, view: View) -> std::io::Result<String> {
    use std::io::Write;
    let dir = std::path::Path::new("wyniki");
    std::fs::create_dir_all(dir)?;
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let base = dir.join(format!("mikrostruktura_{stamp}"));

    // PNG – to samo, co widać na ekranie
    let img = to_image(g, borders, view);
    let buf = img.to_rgb8().expect("obraz RGB");
    let f = std::fs::File::create(base.with_extension("png"))?;
    let mut enc = png::Encoder::new(std::io::BufWriter::new(f), buf.width(), buf.height());
    enc.set_color(png::ColorType::Rgb);
    enc.set_depth(png::BitDepth::Eight);
    let bytes: Vec<u8> = buf.as_slice().iter().flat_map(|p| [p.r, p.g, p.b]).collect();
    enc.write_header()
        .and_then(|mut w| w.write_image_data(&bytes))
        .map_err(std::io::Error::other)?;

    // TXT – jedna linia na komórkę: x y id (2D) albo x y z id (3D); id 0 = pusta
    let mut t = std::io::BufWriter::new(std::fs::File::create(base.with_extension("txt"))?);
    if g.is3d() {
        writeln!(t, "# Generator mikrostruktur, siatka {}x{}x{}, ziaren: {}", g.w, g.h, g.d, g.visible_grains())?;
        writeln!(t, "# x y z id")?;
        for z in 0..g.d {
            for y in 0..g.h {
                for x in 0..g.w {
                    writeln!(t, "{} {} {} {}", x, y, z, g.cells[(z * g.h + y) * g.w + x])?;
                }
            }
        }
    } else {
        writeln!(t, "# Generator mikrostruktur, siatka {}x{}, ziaren: {}", g.w, g.h, g.visible_grains())?;
        writeln!(t, "# x y id")?;
        for y in 0..g.h {
            for x in 0..g.w {
                writeln!(t, "{} {} {}", x, y, g.cells[y * g.w + x])?;
            }
        }
    }
    Ok(base.display().to_string())
}

/// Jak pokazać siatkę 3D: kostka (3 widoczne ściany) albo przekrój XY na głębokości z.
#[derive(Clone, Copy)]
enum View {
    Cube,
    Slice(usize),
}

fn to_image(g: &Grid, borders: bool, view: View) -> slint::Image {
    if !g.is3d() {
        return to_image_2d(g, borders);
    }
    match view {
        View::Cube => cube_image(g, borders),
        View::Slice(z) => slice_image(g, borders, z.min(g.d - 1)),
    }
}

fn cell_rgb(c: u32) -> [u8; 3] {
    if c == 0 { EMPTY } else { color(c) }
}

/// Przekrój XY siatki 3D na głębokości z.
fn slice_image(g: &Grid, borders: bool, z: usize) -> slint::Image {
    let (w, h) = (g.w, g.h);
    let mut buf = SharedPixelBuffer::<Rgb8Pixel>::new(w as u32, h as u32);
    let px = buf.make_mut_slice();
    let at = |x: usize, y: usize| g.cells[(z * h + y) * w + x];
    for y in 0..h {
        for x in 0..w {
            let c = at(x, y);
            let edge = borders && c != 0
                && ((x + 1 < w && at(x + 1, y) != c && at(x + 1, y) != 0)
                    || (y + 1 < h && at(x, y + 1) != c && at(x, y + 1) != 0));
            let rgb = if edge { BORDER } else { cell_rgb(c) };
            px[y * w + x] = Rgb8Pixel { r: rgb[0], g: rgb[1], b: rgb[2] };
        }
    }
    slint::Image::from_rgb8(buf)
}

/// Kostka 3D w rzucie izometrycznym: rysowane są trzy widoczne ściany (górna, prawa, przednia).
/// Dla każdego piksela obrazu odwracamy rzut i sprawdzamy, na którą ścianę i w który woksel trafia.
/// Układ: a = x (w prawo), b = z (w głąb), u = n−1−y (w górę) – więc y = n−1 (podłoże) jest na dole.
fn cube_image(g: &Grid, borders: bool) -> slint::Image {
    let n = g.w as f32;
    let (c, s) = (30f32.to_radians().cos(), 0.5f32);
    let (iw, ih) = ((2.0 * n * c * VOX).ceil() as u32, (2.0 * n * VOX).ceil() as u32);
    let mut buf = SharedPixelBuffer::<Rgb8Pixel>::new(iw, ih);
    let px = buf.make_mut_slice();
    let nn = g.w;
    let vox = |x: usize, y: usize, z: usize| g.cells[(z * nn + y) * nn + x];
    let bg = [0x12u8, 0x12, 0x10];
    for py in 0..ih {
        for pxx in 0..iw {
            let sx = (pxx as f32 + 0.5) / VOX - n * c;
            let sy = (py as f32 + 0.5) / VOX - n;
            // (woksel x,y,z, sąsiad wzdłuż 1. osi ściany, sąsiad wzdłuż 2. osi, cieniowanie)
            let mut hit: Option<([usize; 3], [i32; 3], [i32; 3], f32)> = None;
            // ściana górna u = n  (osie a, b)
            let (a, b) = ((sx / c + (sy + n) / s) / 2.0, ((sy + n) / s - sx / c) / 2.0);
            if (0.0..n).contains(&a) && (0.0..n).contains(&b) {
                hit = Some(([a as usize, 0, b as usize], [1, 0, 0], [0, 0, 1], 1.0));
            }
            // ściana prawa a = n  (osie b, u)
            if hit.is_none() {
                let b = n - sx / c;
                let u = (n + b) * s - sy;
                if (0.0..n).contains(&b) && (0.0..n).contains(&u) {
                    hit = Some(([nn - 1, nn - 1 - u as usize, b as usize], [0, 0, 1], [0, 1, 0], 0.78));
                }
            }
            // ściana przednia b = n  (osie a, u)
            if hit.is_none() {
                let a = sx / c + n;
                let u = (a + n) * s - sy;
                if (0.0..n).contains(&a) && (0.0..n).contains(&u) {
                    hit = Some(([a as usize, nn - 1 - u as usize, nn - 1], [1, 0, 0], [0, 1, 0], 0.6));
                }
            }
            let rgb = match hit {
                None => bg,
                Some(([x, y, z], d1, d2, shade)) => {
                    let cv = vox(x, y, z);
                    let differs = |d: [i32; 3]| {
                        let (qx, qy, qz) = (x as i32 + d[0], y as i32 + d[1], z as i32 + d[2]);
                        let inside = |v: i32| v >= 0 && v < nn as i32;
                        inside(qx) && inside(qy) && inside(qz) && {
                            let o = vox(qx as usize, qy as usize, qz as usize);
                            o != cv && o != 0
                        }
                    };
                    let base = if borders && cv != 0 && (differs(d1) || differs(d2)) { BORDER } else { cell_rgb(cv) };
                    [(base[0] as f32 * shade) as u8, (base[1] as f32 * shade) as u8, (base[2] as f32 * shade) as u8]
                }
            };
            px[(py * iw + pxx) as usize] = Rgb8Pixel { r: rgb[0], g: rgb[1], b: rgb[2] };
        }
    }
    slint::Image::from_rgb8(buf)
}

fn to_image_2d(g: &Grid, borders: bool) -> slint::Image {
    let mut buf = SharedPixelBuffer::<Rgb8Pixel>::new(g.w as u32, g.h as u32);
    let px = buf.make_mut_slice();
    for y in 0..g.h {
        for x in 0..g.w {
            let i = y * g.w + x;
            let c = g.cells[i];
            let rgb = if c == 0 {
                EMPTY
            } else if borders
                && ((x + 1 < g.w && g.cells[i + 1] != c && g.cells[i + 1] != 0)
                    || (y + 1 < g.h && g.cells[i + g.w] != c && g.cells[i + g.w] != 0))
            {
                BORDER
            } else {
                color(c)
            };
            px[i] = Rgb8Pixel { r: rgb[0], g: rgb[1], b: rgb[2] };
        }
    }
    slint::Image::from_rgb8(buf)
}

fn read_nb(ui: &MainWindow) -> Neighborhood {
    match ui.get_nb_index() {
        1 => Neighborhood::Moore,
        2 => Neighborhood::PentagonalRandom,
        3 => Neighborhood::HexagonalRandom,
        _ => Neighborhood::VonNeumann,
    }
}

fn read_nucleation(ui: &MainWindow) -> Nucleation {
    match ui.get_nuc_index() {
        1 => Nucleation::GradientX,
        2 => Nucleation::GradientY,
        3 => Nucleation::Clustered { clusters: 4, sigma: 14.0 },
        4 => Nucleation::Substrate,
        _ => Nucleation::Random,
    }
}

fn read_dir(ui: &MainWindow) -> Directional {
    Directional {
        dir: ui.get_dir_deg().to_radians(),
        spread: ui.get_spread_deg().to_radians(),
        k: ui.get_aniso_k(),
        m: ui.get_thermal_m(),
        floor: 0.03,
    }
}

fn read_rule(ui: &MainWindow) -> Rule {
    if ui.get_rule_index() == 1 {
        Rule::Directional(read_dir(ui))
    } else {
        Rule::Isotropic
    }
}

fn read_view(ui: &MainWindow) -> View {
    if ui.get_view3d_index() == 1 {
        View::Slice(ui.get_slice_z().round().max(0.0) as usize)
    } else {
        View::Cube
    }
}

fn refresh(ui: &MainWindow, s: &Sim) {
    let g = &s.grid;
    let total = g.cells.len() as f32;
    let empty = g.empty_count();
    ui.set_frame(to_image(g, ui.get_borders(), read_view(ui)));
    ui.set_fill(1.0 - empty as f32 / total);
    ui.set_cur_step(s.pos as i32);
    ui.set_max_step(s.hist.len() as i32);
    ui.set_timeline_pos(s.pos as f32);
    ui.set_can_back(s.pos > 0);
    ui.set_can_forward(!s.finished());
    let stage = if s.stages.len() > 1 {
        format!("   |   Etap wzorca: {} / {}", s.meta.stage + 1, s.stages.len())
    } else {
        String::new()
    };
    let dims = if g.is3d() { format!("   |   3D {}×{}×{}", g.w, g.h, g.d) } else { String::new() };
    let method = if s.mc { "MC" } else { "CA" };
    ui.set_status(format!("{method}   |   Ziaren: {}   |   Puste: {}{}{}", g.visible_grains(), empty, stage, dims).into());
}

fn main() {
    let ui = MainWindow::new().unwrap();
    let seed = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(1);
    let sim = Rc::new(RefCell::new(Sim {
        grid: Grid::new(W, H, true),
        rng: Rng::new(seed),
        hist: Vec::new(),
        pos: 0,
        stages: Vec::new(),
        meta: Meta::default(),
        mc: false,
        order: Vec::new(),
    }));
    let timer = Rc::new(slint::Timer::default());

    // zatrzymanie animacji (wspólne dla Stop, kroków ręcznych i suwaka)
    let halt = {
        let (ui_w, timer) = (ui.as_weak(), timer.clone());
        move || {
            timer.stop();
            if let Some(ui) = ui_w.upgrade() {
                ui.set_running(false);
            }
        }
    };

    ui.on_reset({
        let (ui_w, sim, halt) = (ui.as_weak(), sim.clone(), halt.clone());
        move || {
            let ui = ui_w.unwrap();
            halt();
            let three_d = ui.get_dim_index() == 1;
            if three_d && ui.get_nb_index() > 1 {
                ui.set_nb_index(1); // w 3D tylko von Neumann (6) i Moore (26)
            }
            let mut s = sim.borrow_mut();
            s.reset(
                ui.get_n_seeds().max(0) as usize,
                read_nucleation(&ui),
                ui.get_periodic(),
                Pattern::from_index(ui.get_pattern_index()),
                ui.get_layers().max(1) as usize,
                three_d,
                ui.get_method_index() == 1,
            );
            refresh(&ui, &s);
        }
    });

    ui.on_step_forward({
        let (ui_w, sim, halt) = (ui.as_weak(), sim.clone(), halt.clone());
        move || {
            let ui = ui_w.unwrap();
            halt();
            let mut s = sim.borrow_mut();
            s.forward(read_nb(&ui), &read_rule(&ui), read_dir(&ui), ui.get_periodic(), ui.get_kt());
            refresh(&ui, &s);
        }
    });

    ui.on_step_back({
        let (ui_w, sim, halt) = (ui.as_weak(), sim.clone(), halt.clone());
        move || {
            let ui = ui_w.unwrap();
            halt();
            let mut s = sim.borrow_mut();
            s.back();
            refresh(&ui, &s);
        }
    });

    ui.on_seek({
        let (ui_w, sim, halt) = (ui.as_weak(), sim.clone(), halt.clone());
        move |t| {
            let ui = ui_w.unwrap();
            halt();
            let mut s = sim.borrow_mut();
            s.seek(t.max(0) as usize);
            refresh(&ui, &s);
        }
    });

    ui.on_settings_changed({
        let (ui_w, sim) = (ui.as_weak(), sim.clone());
        move || {
            let ui = ui_w.unwrap();
            let mut s = sim.borrow_mut();
            s.drop_future();
            // zmiana metody bez resetu: MC działa dalej na bieżącej mikrostrukturze (np. wygładzanie granic po CA)
            s.mc = ui.get_method_index() == 1;
            refresh(&ui, &s);
        }
    });

    ui.on_run({
        let (ui_w, sim, timer) = (ui.as_weak(), sim.clone(), timer.clone());
        move || {
            let ui = ui_w.unwrap();
            if sim.borrow().finished() {
                return;
            }
            ui.set_running(true);
            let (ui_w, sim, t) = (ui_w.clone(), sim.clone(), Rc::downgrade(&timer));
            timer.start(slint::TimerMode::Repeated, Duration::from_millis(30), move || {
                let ui = ui_w.unwrap();
                let mut s = sim.borrow_mut();
                let (nb, rule, dir, periodic, kt) = (read_nb(&ui), read_rule(&ui), read_dir(&ui), ui.get_periodic(), ui.get_kt());
                for _ in 0..ui.get_steps_per_frame().max(1) {
                    if !s.forward(nb, &rule, dir, periodic, kt) {
                        break;
                    }
                }
                refresh(&ui, &s);
                if s.finished() {
                    if let Some(t) = t.upgrade() {
                        t.stop();
                    }
                    ui.set_running(false);
                }
            });
        }
    });

    ui.on_stop({
        let halt = halt.clone();
        move || halt()
    });

    ui.on_save({
        let (ui_w, sim) = (ui.as_weak(), sim.clone());
        move || {
            let ui = ui_w.unwrap();
            let msg = match export(&sim.borrow().grid, ui.get_borders(), read_view(&ui)) {
                Ok(p) => format!("Zapisano: {p}.png + .txt"),
                Err(e) => format!("Błąd zapisu: {e}"),
            };
            ui.set_save_msg(msg.into());
        }
    });

    ui.on_redraw({
        let (ui_w, sim) = (ui.as_weak(), sim.clone());
        move || refresh(&ui_w.unwrap(), &sim.borrow())
    });

    ui.invoke_reset();
    ui.run().unwrap();
}
