# Rozrost ziaren metodą CA/MC

Projekt z przedmiotu **Komputerowe wspomaganie projektowania technologii wytwarzania przyrostowego** (AGH). Symulacja rozrostu ziaren i generowanie cyfrowych mikrostruktur w przestrzeni 2D/3D metodami automatów komórkowych (CA) i Monte Carlo (MC).

## Zakres projektu

- Rozrost ziaren metodą CA/MC
- Zarodkowanie: losowe, z zagęszczeniem, z gradientem
- Sąsiedztwo: von Neumanna oraz jedno losowe (pentagonalne lub heksagonalne)
- Periodyczne warunki brzegowe
- Kierunkowy rozrost ziaren
- Generowanie mikrostruktury z zadanymi wzorcami
- GUI z wizualizacją
<img width="924" height="611" alt="image" src="https://github.com/user-attachments/assets/cbce208d-6f2d-4661-9bac-dc064b65cb4b" />
<img width="918" height="605" alt="image" src="https://github.com/user-attachments/assets/b1ebfd72-2f3a-47e4-97af-a1eefef80a7c" />


## Uruchomienie

Projekt jest napisany w języku Rust, a GUI w bibliotece Slint.

1. Zainstaluj Rust przez [rustup](https://rustup.rs).
2. Doinstaluj narzędzia systemowe:
   - Windows: Visual Studio Build Tools z pakietem „Desktop development with C++”
   - Ubuntu/Debian: `sudo apt install build-essential pkg-config libfontconfig1-dev`
   - macOS: `xcode-select --install`
3. W katalogu z plikiem `Cargo.toml` uruchom:

```bash
cargo run --release
```

Cargo sam pobierze Slint i pozostałe zależności. Pierwsza kompilacja może potrwać kilka minut.

## Użycie

1. Ustaw rozmiar przestrzeni i liczbę zarodków.
2. Wybierz sposób zarodkowania, sąsiedztwo i warunki brzegowe.
3. Uruchom symulację.

## Wykorzystanie narzędzi GenAI

README i szkic modułu wzorców mikrostruktury przygotowano z pomocą Claude Sonnet 5.5.
## Autor

`[Julia Piśniakowska]`
