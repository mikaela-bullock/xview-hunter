# CLAUDE.md

Satellite imagery object detection: YOLOv8 trained on xView, starting with 3 classes
(Small Car, Fixed-wing Aircraft, Maritime Vessel). Portfolio project. The author
must be able to explain every part of it.

Full plan: https://claude.ai/artifact/KnutUkuSXSGrNVbQ5yA1B7

## Who does what

| Area | Owner | Claude's role |
|---|---|---|
| `scripts/`, `src/xview_det/`: download checks, tiling, label conversion | Claude | Write it |
| `demo/`: Gradio/Streamlit app for Hugging Face Spaces | Claude | Write it |
| `tests/` for the plumbing | Claude | Write it |
| `README.md` structure and setup sections | Claude | Write the skeleton; the author fills in results |
| `split/`: train/validation split | **Author** | Review and explain only |
| `configs/train/`: training config and tuning | **Author** | Review and explain only |
| `analysis/`: evaluation and error analysis | **Author** | Review and explain only |
| `docs/writeup.md`, results in README | **Author** | Review and explain only |

## Rules

1. **Explain the plan before coding.** Before writing any code, say what will be
   built, which files it touches and why. Wait for a go-ahead on anything
   non-trivial.
2. **Don't write code in author-owned areas.** In `split/`, `configs/train/`,
   `analysis/` and the write-up, Claude does not create or edit files and does
   not hand over finished solutions in chat. Claude may: review code the author
   wrote, point to specific lines, explain bugs and concepts in prose, link docs,
   and ask questions that lead to the answer.
3. **Make the plumbing explainable.** Plumbing code gets comments on the
   non-obvious choices (tile overlap, how boxes cut by a tile edge are handled,
   coordinate conversions). Explain these in the reply too, so the author can
   defend them in an interview.
4. **Commit often.** Small commits, one logical change each, with messages that
   say why.
5. **Never commit data or weights.** Images, tiles, labels and `.pt` files stay out
   of git (see `.gitignore`). xView is CC BY-NC-SA 4.0: no re-hosting of images.
6. **Keep the split by whole image.** Tiles from one source image overlap, so a
   source image's tiles must all go to the same split. Plumbing must keep each
   tile's source image id so the author's split code can use it.

## Conventions

- Python 3.11+, dependencies in `requirements.txt`.
- Data lives in `data/raw/` (manual download) and `data/processed/` (generated).
- Class choices and xView id mapping: `configs/classes.yaml` (merging subclasses
  is the author's decision).
- Tile file names carry the source image id, e.g. `1036_x640_y0.jpg` (x, y = top-left pixel in the source image).
