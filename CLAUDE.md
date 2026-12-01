# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

Course materials for *Programación en GPUs* (LFIS428, IFA-UV): Marp slide decks, CUDA/C/Python example codes and a Hugo site published to https://crisbh.github.io/gpu-LFIS428/. All course content (slides, pages, code comments, program output) is written in Spanish.

## Commands

- `make slides`: render every `slides/*.md` to `static/slides/*.html` (needs `marp`). Rebuilds when the deck, `slides/themes/curso.css`, `scripts/expand-includes.py` or any file under `static/code/` changes.
- `make site`: build slides, check out the `themes/hugo-book` submodule if missing, then `hugo server` at http://localhost:1313/gpu-LFIS428/. `make all` does the same.
- `make check`: `scripts/check-links.py`, validates figure, download, `@include` and deck references. CI runs it first and fails the deploy on any broken reference; run it after editing slides or content pages.
- `make clean`: remove generated HTML, `.slides-build/` and `public/`.
- There are no tests or build for the example codes. Each source file states how to compile and run it in its header comment (CUDA: `nvcc -arch=sm_75 file.cu -o file.x`, targeting the Colab T4; CPU references: `gcc -O2 file.c -lm -o file.x`).

## How the pieces fit

- Slides: `slides/<name>.md` (Marp, front matter `theme: curso`, `math: katex`). Before marp runs, `scripts/expand-includes.py` expands `@include[lang]{path[:a-b]}` lines into fenced code blocks, so slides quote the real files in `static/code/` instead of pasted copies. Paths are relative to the repo root. `cuda`/`cu` fences are aliased to `cpp` (highlight.js has no CUDA grammar). Line ranges in `@include` break silently when the source file is edited: re-check them after changing an included file.
- Images for slides live in `static/slides/images/` and are referenced from decks as `images/...`.
- A new deck only appears on the site once linked from `content/slides/_index.md`. Downloadable codes are listed by hand in `content/codigos/_index.md` (links `../code/...`, served from `static/code/`).
- Content pages link to deck slides as `../slides/<deck>.html#<slide number>` (e.g. in `content/calendario/_index.md`); inserting or removing slides shifts these numbers.
- Generated `static/slides/*.html` is gitignored; CI (`.github/workflows/deploy.yml`) rebuilds slides and the site on every push to `main` and deploys to GitHub Pages. The CI slide loop duplicates the Makefile rule: change both together.
- Hugo uses the `hugo-book` theme (submodule). `themes/relearn` is an unused submodule. `layouts/partials/docs/menu-hugo.html` overrides the theme only to stop internal menu links opening in a new tab. Top menu entries are in `hugo.toml`.
- Pages with `draft: true` (e.g. `calendario`) are not published; some menu entries in `hugo.toml` and deck links are commented out until released.

## Final project (`static/code/proyectos/`)

- One folder per topic with a single-file, dependency-free C reference (`<topic>_cpu.c`) that students port to CUDA. Each writes its final fields with `escribir_salida()` (Schrödinger: `escribir_salida_compleja()`, which splits the interleaved complex array) to a binary file (header of 4 int32: nx, ny, ncampos, bytes per real; then fields in `[y][x]` order). Students get only the C file, so each must be self-explanatory; its header documents the physics, method, arguments, output and how to validate.
- `archivo/proyectos/comparar.py` (CPU vs GPU diff of two output files) and `graficar.py` read that format. They are instructor tools, kept out of `static/` so they are not published.
- The topic list is duplicated in `content/homeworks/_index.md`, `slides/proyectos.md` and the `TOPICS` dict of `scripts/asignar-temas.py`; keep them consistent.
- `scripts/asignar-temas.py preferencias.csv [--semilla N]` assigns topics to groups by minimum-cost matching. The preferences CSV contains student names and must not be committed (`preferencias*.csv` is gitignored).
- `archivo/proyectos/` holds retired project topics, not published.

## Not part of the site

`reference/` and `curso-programacion-gpu-uv/` are gitignored local material. `notes` is a gitignored symlink to `~/MEGA/work/Teaching/notes/cuda-course-LFIS` (session notes, investigations, feedback); write dated notes files there, not in this file. `static/props/` holds class-demo PDFs and scripts.
