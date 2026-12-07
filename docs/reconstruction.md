# Document Reconstruction & Export Guide (Module 7)

## Reconstruction Modes

| Feature | `layout_preserving` | `clean_academic` |
| --- | --- | --- |
| Page/Slide Dimensions | Preserves source `width x height` when `preserve_dimensions=true` | Standardized A4 (`595 x 842 pt`) for PDF/DOCX, 16:9 (`960 x 540 pt`) for PPTX |
| Positioning | Places text, images, and tables at original `bounding_box` coordinates, shifting overlapping elements downward and spilling overflow to continuation pages/slides | Single-column flowing typography with structured heading hierarchy and clean spacing |
| Best For | Multi-column PDFs, presentations with diagrams, faithful page-by-page alignment | Heavy translation text expansion, cross-format conversion (e.g. PDF -> DOCX), mobile/e-reader readability |

*Note: Translated text frequently expands or contracts relative to the source language. Layout-preserving mode prioritizes preventing clipping/overlap over rigid pixel-identity, emitting warnings whenever reflow or continuation pages occur.*

## Translation Export Policies

1. `approved_only`: Exports only `COMPLETED` non-stale translations (equations remain verbatim). Pending, `needs_review`, failed, or missing blocks are omitted and logged as `unresolved_translation_omitted` warnings.
2. `approved_with_original_fallback`: Exports approved translations and retains original/OCR-corrected source text for unresolved blocks (`fallback_to_original_for_unresolved` warning).
3. `original_only`: Exports source/OCR-corrected content without translations.
4. `bilingual`: Renders original text paired with approved translated text (or explicit `[LANG unresolved: ...]` marker when unresolved).

## Local Unicode & Indian-Script Font Configuration

`FontRegistry` searches:
1. `CUSTOM_FONTS_DIR` (default `./data/fonts`)
2. User/system font folders (`~/Library/Fonts`, `/Library/Fonts`, `/System/Library/Fonts`, `/System/Library/Fonts/Supplemental`, `/usr/share/fonts/truetype/noto`)

To add custom local fonts (e.g., Noto Sans fonts on Linux or custom family overrides):
- Place `.ttf` or `.ttc` files inside `./data/fonts` (gitignored), OR pass `font_overrides={"devanagari": "/path/to/NotoSansDevanagari-Regular.ttf"}` in `ReconstructionOptions`.
- PyMuPDF `Font.has_glyph()` checks every non-whitespace character before rendering; missing glyphs trigger `missing_glyphs_detected` warnings in `ExportValidationReport`.

## Format Capability Matrix

| Capability | PDF | DOCX | PPTX |
| --- | --- | --- | --- |
| Headings & Paragraphs | Supported | Supported | Supported |
| Lists | Supported | Supported (`List Bullet`) | Supported |
| Tables | Supported (bordered grid + page-split) | Supported (`Table Grid`) | Supported (native slide table) |
| Images & Captions | Supported (aspect preserved) | Supported (aspect preserved) | Supported (aspect preserved) |
| Equations | Text + `EQUATION_REGION` PNG fallback | Text + optional snapshot | Text + optional snapshot |
| Hyperlinks | Preserved in text | Native `w:hyperlink` XML | Preserved in text |
| Speaker Notes | Rendered as labeled notes block | Rendered as `[Speaker Notes]` | Native `notes_slide` |
| Diagram Pixel Editing | Unsupported (retains original visual) | Unsupported (retains original visual) | Unsupported (retains original visual) |

## Frontend Integration Contract (Phase 8 Readiness)

- `GET /api/v1/reconstruction/formats` — populate format, mode, policy, and local script font availability selectors.
- `POST /api/v1/reconstruction/documents/{document_id}/export` — trigger sync or background (`run_in_background=true`) export with page/section filters.
- `GET /api/v1/reconstruction/jobs/{job_id}` & `/report` — poll progress, display warnings (`overflow_count`, `missing_glyph_count`, `unresolved_translation_omitted`), and visual comparison metrics.
- `GET /api/v1/reconstruction/jobs/{job_id}/download` — secure browser download (`Content-Disposition: attachment`).
- `GET /api/v1/reconstruction/exports`, `POST /jobs/{job_id}/cancel`, `DELETE /jobs/{job_id}` — export history and cleanup.
