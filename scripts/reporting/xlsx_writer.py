"""Lightweight, dependency-free styled OOXML (.xlsx) workbook writer using stdlib zipfile + XML.

Produces valid Excel 2007+ workbooks with:
- Bold colored header rows (white text on deep slate/navy fill)
- Alternating zebra row shading
- Thin grid borders
- Auto-fitted column widths
- Frozen header row & auto-filter
- Proper numeric vs string cell typing (4-decimal float formatting optional)
"""
from __future__ import annotations

import zipfile
from xml.sax.saxutils import escape
from pathlib import Path
from typing import Any, List, Sequence, Tuple


def _col_letter(idx: int) -> str:
    """1-indexed column number -> Excel column letters."""
    out = []
    while idx > 0:
        idx, rem = divmod(idx - 1, 26)
        out.append(chr(65 + rem))
    return "".join(reversed(out))


_STYLES_XML = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
  <numFmts count="1">
    <numFmt numFmtId="164" formatCode="0.0000"/>
  </numFmts>
  <fonts count="3">
    <font><sz val="10"/><name val="Calibri"/><color rgb="FF1F2937"/></font>
    <font><b/><sz val="10"/><name val="Calibri"/><color rgb="FFFFFFFF"/></font>
    <font><b/><sz val="10"/><name val="Calibri"/><color rgb="FF0F172A"/></font>
  </fonts>
  <fills count="4">
    <fill><patternFill patternType="none"/></fill>
    <fill><patternFill patternType="gray125"/></fill>
    <fill><patternFill patternType="solid"><fgColor rgb="FF1E3A5F"/></patternFill></fill>
    <fill><patternFill patternType="solid"><fgColor rgb="FFF1F5F9"/></patternFill></fill>
  </fills>
  <borders count="2">
    <border><left/><right/><top/><bottom/><diagonal/></border>
    <border>
      <left style="thin"><color rgb="FFD1D5DB"/></left>
      <right style="thin"><color rgb="FFD1D5DB"/></right>
      <top style="thin"><color rgb="FFD1D5DB"/></top>
      <bottom style="thin"><color rgb="FFD1D5DB"/></bottom>
      <diagonal/>
    </border>
  </borders>
  <cellStyleXfs count="1">
    <xf numFmtId="0" fontId="0" fillId="0" borderId="0"/>
  </cellStyleXfs>
  <cellXfs count="6">
    <xf numFmtId="0" fontId="0" fillId="0" borderId="1" xfId="0" applyBorder="1" applyAlignment="1"><alignment vertical="center"/></xf>
    <xf numFmtId="0" fontId="1" fillId="2" borderId="1" xfId="0" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment vertical="center" wrapText="1"/></xf>
    <xf numFmtId="0" fontId="0" fillId="3" borderId="1" xfId="0" applyFill="1" applyBorder="1" applyAlignment="1"><alignment vertical="center"/></xf>
    <xf numFmtId="164" fontId="0" fillId="0" borderId="1" xfId="0" applyNumberFormat="1" applyBorder="1" applyAlignment="1"><alignment horizontal="right" vertical="center"/></xf>
    <xf numFmtId="164" fontId="0" fillId="3" borderId="1" xfId="0" applyNumberFormat="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="right" vertical="center"/></xf>
    <xf numFmtId="0" fontId="2" fillId="3" borderId="1" xfId="0" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment vertical="center"/></xf>
  </cellXfs>
</styleSheet>"""


def _build_sheet_xml(headers: Sequence[str], rows: Sequence[Sequence[Any]], float_cols: set[int] | None = None) -> str:
    float_cols = float_cols or set()
    ncols = len(headers)
    nrows = len(rows) + 1
    last_col = _col_letter(max(1, ncols))

    # Estimate column widths
    widths = [min(max(len(str(h)) + 4, 12), 48) for h in headers]
    for r in rows[:200]:
        for j, val in enumerate(r):
            if j < ncols and val is not None:
                s = f"{val:.4f}" if (j in float_cols and isinstance(val, (int, float))) else str(val)
                widths[j] = min(max(widths[j], len(s) + 3), 50)

    cols_xml = "".join(
        f'<col min="{j+1}" max="{j+1}" width="{w}" customWidth="1"/>'
        for j, w in enumerate(widths)
    )

    lines = [
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">',
        f'<dimension ref="A1:{last_col}{nrows}"/>',
        '<sheetViews><sheetView workbookViewId="0"><pane ySplit="1" topLeftCell="A2" activePane="bottomLeft" state="frozen"/></sheetView></sheetViews>',
        f'<cols>{cols_xml}</cols>',
        '<sheetData>',
    ]

    # Header row
    lines.append('<row r="1" ht="24" customHeight="1">')
    for j, h in enumerate(headers):
        ref = f"{_col_letter(j+1)}1"
        txt = escape(str(h))
        lines.append(f'<c r="{ref}" s="1" t="inlineStr"><is><t>{txt}</t></is></c>')
    lines.append('</row>')

    # Data rows
    for i, row in enumerate(rows, start=2):
        alt = (i % 2 == 1)
        lines.append(f'<row r="{i}">')
        for j, val in enumerate(row):
            ref = f"{_col_letter(j+1)}{i}"
            if val is None or (isinstance(val, float) and (val != val)):
                s_idx = 2 if alt else 0
                lines.append(f'<c r="{ref}" s="{s_idx}"/>')
            elif isinstance(val, bool):
                s_idx = 2 if alt else 0
                lines.append(f'<c r="{ref}" s="{s_idx}" t="b"><v>{1 if val else 0}</v></c>')
            elif isinstance(val, int):
                s_idx = 2 if alt else 0
                lines.append(f'<c r="{ref}" s="{s_idx}"><v>{val}</v></c>')
            elif isinstance(val, float):
                s_idx = (4 if alt else 3) if j in float_cols else (2 if alt else 0)
                lines.append(f'<c r="{ref}" s="{s_idx}"><v>{val!r}</v></c>')
            else:
                s_idx = 2 if alt else 0
                txt = escape(str(val))
                lines.append(f'<c r="{ref}" s="{s_idx}" t="inlineStr"><is><t>{txt}</t></is></c>')
        lines.append('</row>')

    lines.append('</sheetData>')
    lines.append(f'<autoFilter ref="A1:{last_col}{nrows}"/>')
    lines.append('</worksheet>')
    return "\n".join(lines)


def write_xlsx(out_path: str | Path, sheets: Sequence[Tuple[str, Sequence[str], Sequence[Sequence[Any]], set[int] | None]]) -> Path:
    """Write a styled multi-sheet Excel .xlsx workbook."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    wb_sheets = []
    ct_overrides = []
    rels_xml = []
    for idx, (name, _, _, _) in enumerate(sheets, start=1):
        safe_name = escape(name[:31].replace(":", " ").replace("/", "-").replace("\\", "-"))
        wb_sheets.append(f'<sheet name="{safe_name}" sheetId="{idx}" r:id="rId{idx}"/>')
        ct_overrides.append(
            f'<Override PartName="/xl/worksheets/sheet{idx}.xml" '
            'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
        )
        rels_xml.append(
            f'<Relationship Id="rId{idx}" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
            f'Target="worksheets/sheet{idx}.xml"/>'
        )

    styles_rid = len(sheets) + 1
    rels_xml.append(
        f'<Relationship Id="rId{styles_rid}" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" '
        'Target="styles.xml"/>'
    )

    content_types = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
        '<Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>'
        + "".join(ct_overrides) +
        '</Types>'
    )
    root_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>'
        '</Relationships>'
    )
    workbook_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        '<sheets>' + "".join(wb_sheets) + '</sheets>'
        '</workbook>'
    )
    wb_rels_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        + "".join(rels_xml) +
        '</Relationships>'
    )

    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", root_rels)
        zf.writestr("xl/workbook.xml", workbook_xml)
        zf.writestr("xl/_rels/workbook.xml.rels", wb_rels_xml)
        zf.writestr("xl/styles.xml", _STYLES_XML)
        for idx, (_, headers, rows, fcols) in enumerate(sheets, start=1):
            zf.writestr(f"xl/worksheets/sheet{idx}.xml", _build_sheet_xml(headers, rows, fcols))

    return out_path
