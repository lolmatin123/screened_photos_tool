#!/usr/bin/env python3
import csv
import sys
import xml.etree.ElementTree as ET
import zipfile


NS = {
    "a": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
}


def col_index(cell_ref: str) -> int:
    letters = ""
    for char in cell_ref:
        if char.isalpha():
            letters += char.upper()
        else:
            break
    value = 0
    for char in letters:
        value = value * 26 + (ord(char) - ord("A") + 1)
    return max(0, value - 1)


def read_shared_strings(zf):
    try:
        data = zf.read("xl/sharedStrings.xml")
    except KeyError:
        return []
    root = ET.fromstring(data)
    values = []
    for item in root.findall("a:si", NS):
        parts = []
        for text in item.findall(".//a:t", NS):
            parts.append(text.text or "")
        values.append("".join(parts))
    return values


def first_sheet_path(zf):
    workbook = ET.fromstring(zf.read("xl/workbook.xml"))
    sheet = workbook.find("a:sheets/a:sheet", NS)
    if sheet is None:
        return "xl/worksheets/sheet1.xml"
    rel_id = sheet.attrib.get(f"{{{NS['r']}}}id")
    if not rel_id:
        return "xl/worksheets/sheet1.xml"
    rels = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
    rel_ns = {"pr": "http://schemas.openxmlformats.org/package/2006/relationships"}
    for rel in rels.findall("pr:Relationship", rel_ns):
        if rel.attrib.get("Id") == rel_id:
            target = rel.attrib.get("Target", "worksheets/sheet1.xml")
            return "xl/" + target.lstrip("/")
    return "xl/worksheets/sheet1.xml"


def cell_value(cell, shared_strings):
    cell_type = cell.attrib.get("t")
    if cell_type == "inlineStr":
        parts = [node.text or "" for node in cell.findall(".//a:t", NS)]
        return "".join(parts)
    value = cell.find("a:v", NS)
    raw = value.text if value is not None else ""
    if cell_type == "s":
        try:
            return shared_strings[int(raw)]
        except Exception:
            return ""
    return raw or ""


def rows_from_xlsx(path):
    with zipfile.ZipFile(path) as zf:
        shared_strings = read_shared_strings(zf)
        sheet_xml = ET.fromstring(zf.read(first_sheet_path(zf)))
        rows = []
        for row in sheet_xml.findall(".//a:sheetData/a:row", NS):
            values = []
            for cell in row.findall("a:c", NS):
                idx = col_index(cell.attrib.get("r", "A1"))
                while len(values) <= idx:
                    values.append("")
                values[idx] = cell_value(cell, shared_strings)
            rows.append(values)
        for index, row in enumerate(rows):
            if "image_path" in row and "human_label" in row:
                return rows[index:]
        return rows


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: labels_xlsx_to_csv.py /path/to/labels.xlsx", file=sys.stderr)
        return 2
    writer = csv.writer(sys.stdout, lineterminator="\n")
    for row in rows_from_xlsx(sys.argv[1]):
        writer.writerow(row)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
