"""
TBX11K audit script.

Run from the TBX11K root (the folder that contains imgs/, lists/, annotations/):
    python tbx11k_audit.py
or point to it:
    python tbx11k_audit.py --root "C:/Users/Jay/Downloads/SP/TBX11K/TBX11K"

Needs: Pillow  (pip install pillow). Everything else is standard library.
Outputs: prints a report, saves tbx11k_audit_report.txt and xml_audit.csv
"""
import argparse
import csv
import json
import re
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
ACTIVE = "ActiveTuberculosis"
LATENT = "ObsoletePulmonaryTuberculosis"
AGE_PAT = re.compile(r"\b(age|patientage|patient_age|birth|dob|sex|gender)\b", re.I)
TOL = 1e-6
SCALE_DIFF_TOL = 0.01  

lines = []


def out(s=""):
    print(s)
    lines.append(s)


def read_list(p):
    if not p.exists():
        return None
    items = []
    for ln in p.read_text(encoding="utf-8", errors="ignore").splitlines():
        ln = ln.strip().replace("\\", "/")
        if ln:
            items.append(ln)
    return items


def count_images(folder):
    if not folder.exists():
        return None
    return sum(1 for f in folder.rglob("*") if f.suffix.lower() in IMG_EXT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    root = Path(ap.parse_args().root).resolve()
    imgs, lists, xml_dir = root / "imgs", root / "lists", root / "annotations" / "xml"
    out(f"Root: {root}")
    for p in (imgs, lists, xml_dir):
        if not p.exists():
            out(f"!! Missing folder: {p}")
            return

    # ---------- Item 3: counts ----------
    out("\n=== ITEM 3: FILE COUNTS ===")
    for sub in ["tb", "health", "sick", "extra", "test"]:
        out(f"imgs/{sub}: {count_images(imgs / sub)} image files (recursive)")

    out("\nImages listed in each list file, by top folder:")
    list_sets = {}
    for name in ["TBX11K_train", "TBX11K_val", "TBX11K_trainval",
                 "all_train", "all_val", "all_trainval", "all_test"]:
        items = read_list(lists / f"{name}.txt")
        if items is None:
            out(f"  {name}.txt: NOT FOUND")
            continue
        list_sets[name] = items
        top = Counter(i.split("/")[0] for i in items)
        missing = sum(1 for i in items if not (imgs / i).exists())
        out(f"  {name}.txt: {len(items)} lines | {dict(top)} | missing on disk: {missing}")

    if "TBX11K_trainval" in list_sets:
        tv = list_sets["TBX11K_trainval"]
        tr = set(list_sets.get("TBX11K_train", []))
        va = set(list_sets.get("TBX11K_val", []))
        out(f"\nTBX11K_trainval = {len(tv)} (expected 8,400). "
            f"train+val == trainval: {set(tv) == (tr | va)}; train/val overlap: {len(tr & va)}")
        top = Counter(i.split("/")[0] for i in tv)
        out(f"LABELED PART (TBX11K_trainval) by folder: {dict(top)}   <- use for Table 3.3")
        n_tb_folder = count_images(imgs / "tb")
        out(f"Cross-check: imgs/tb has {n_tb_folder} files; trainval lists {top.get('tb', 0)} TB images; "
            f"expected 800 for both.")
        if len(tv) != len(set(tv)):
            out(f"!! Duplicate lines in trainval list: {len(tv) - len(set(tv))}")

    # ---------- Items 1 and 2: XML audit ----------
    out("\n=== ITEMS 1 & 2: XML AUDIT ===")
    index = {}
    for f in imgs.rglob("*"):
        if f.suffix.lower() in IMG_EXT:
            index.setdefault(f.stem, []).append(f)

    xml_files = sorted(xml_dir.glob("*.xml"))
    out(f"XML files found: {len(xml_files)}")
    rows = []
    name_counter = Counter()
    all_tags = Counter()
    category_counter = Counter()
    rescaled, no_box, no_image, bad_boxes = [], [], [], []
    uneven_scale = []  
    size_pairs = Counter()
    actual_sizes = Counter()
    unusual_dirs = Counter()

    for xf in xml_files:
        stem = xf.stem
        try:
            root_el = ET.parse(xf).getroot()
        except ET.ParseError as e:
            out(f"!! Could not parse {xf.name}: {e}")
            continue
        for el in root_el.iter():
            all_tags[el.tag] += 1

        imgp = None
        if stem in index:
            tbm = [p for p in index[stem] if p.parent.name == "tb"]
            imgp = (tbm or index[stem])[0]
            unusual_dirs[imgp.parent.name] += 1
        else:
            no_image.append(xf.name)

        aw = ah = None
        if imgp:
            with Image.open(imgp) as im:
                aw, ah = im.size
            actual_sizes[(aw, ah)] += 1

        sz = root_el.find("size")
        xw = xh = None
        if sz is not None and sz.find("width") is not None and sz.find("height") is not None:
            xw, xh = float(sz.find("width").text), float(sz.find("height").text)
            size_pairs[(int(xw), int(xh))] += 1

        sx = (aw / xw) if (aw and xw) else None
        sy = (ah / xh) if (ah and xh) else None
        needs_rescale = bool(sx is not None and (abs(sx - 1) > TOL or abs(sy - 1) > TOL))
        if needs_rescale:
            rescaled.append(stem)

        if sx is not None and sy is not None and abs(sx - sy) > SCALE_DIFF_TOL:
            uneven_scale.append(stem)

        objs = root_el.findall("object")
        names = []
        n_oob = n_degenerate = 0
        for ob in objs:
            nm = (ob.findtext("name") or "").strip()
            names.append(nm)
            name_counter[nm] += 1
            bb = ob.find("bndbox")
            if bb is None:
                n_degenerate += 1
                continue
            x1, y1, x2, y2 = (float(bb.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
            if x2 <= x1 or y2 <= y1:
                n_degenerate += 1
            if sx is not None:
                X1, X2, Y1, Y2 = x1 * sx, x2 * sx, y1 * sy, y2 * sy
                if X1 < 0 or Y1 < 0 or X2 > aw or Y2 > ah:
                    n_oob += 1
        if n_oob or n_degenerate:
            bad_boxes.append((stem, n_oob, n_degenerate))

        has_a, has_l = ACTIVE in names, LATENT in names
        if not objs:
            cat = "no_boxes"
            no_box.append(xf.name)
        elif has_a and has_l:
            cat = "active+latent"
        elif has_a:
            cat = "active_only"
        elif has_l:
            cat = "latent_only"
        else:
            cat = "other_names:" + "|".join(sorted(set(names)))
        category_counter[cat] += 1

        rows.append({
            "xml": xf.name, "image_found": str(imgp) if imgp else "",
            "xml_w": xw, "xml_h": xh, "actual_w": aw, "actual_h": ah,
            "scale_x": round(sx, 5) if sx else "", "scale_y": round(sy, 5) if sy else "",
            "needs_rescale": needs_rescale, "n_boxes": len(objs),
            "n_active": names.count(ACTIVE), "n_latent": names.count(LATENT),
            "category": cat, "boxes_out_of_bounds": n_oob, "boxes_degenerate": n_degenerate,
        })

    with open(root / "xml_audit.csv", "w", newline="", encoding="utf-8") as f:
        if rows:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    out(f"Image found for XML: {len(xml_files) - len(no_image)}; XMLs with no matching image: {len(no_image)} {no_image[:5]}")
    out(f"Folders the matched images live in: {dict(unusual_dirs)}")
    out(f"Actual image sizes: {dict(actual_sizes)}")
    out(f"Most common XML-recorded sizes: {size_pairs.most_common(5)} (distinct: {len(size_pairs)})")
    out(f"\n>>> ITEM 1  [N] files needing rescale (scale != 1.0): {len(rescaled)} of {len(xml_files)}")
    out(f">>> ITEM 1b files where x and y scale factors differ by more than {SCALE_DIFF_TOL}: "
        f"{len(uneven_scale)} of {len(xml_files)}  (paper says 528)")
    out(f">>> Boxes out of bounds or zero/negative size after rescale: "
        f"{len(bad_boxes)} images {bad_boxes[:10]}")
    out(f"\nObject names found: {dict(name_counter)}")
    out(f"Total boxes: {sum(name_counter.values())}")
    out(f"Category counts (images): {dict(category_counter)}")
    out(f">>> ITEM 2  XML files with NO boxes: {no_box}")
    for nb in no_box:
        out(f"\n--- Full content of {nb} ---")
        out((xml_dir / nb).read_text(encoding="utf-8", errors="ignore"))

    if "TBX11K_trainval" in list_sets:
        tb_in_list = {Path(i).stem for i in list_sets["TBX11K_trainval"] if i.startswith("tb/")}
        xml_stems = {x.stem for x in xml_files}
        out(f"\nTB images in trainval list without an XML: {len(tb_in_list - xml_stems)} {sorted(tb_in_list - xml_stems)[:5]}")
        out(f"XMLs not in trainval list: {len(xml_stems - tb_in_list)} {sorted(xml_stems - tb_in_list)[:5]}")

    # ---------- Item 6: imgs/extra ----------
    out("\n=== ITEM 6: imgs/extra ===")
    extra = imgs / "extra"
    if extra.exists():
        subs = defaultdict(Counter)
        for f in extra.rglob("*"):
            if f.is_file():
                rel = f.relative_to(extra)
                key = rel.parts[0] if len(rel.parts) > 1 else "(top level)"
                subs[key][f.suffix.lower() or "(none)"] += 1
        for k, v in sorted(subs.items()):
            out(f"  {k}: {dict(v)}")
        non_img = [f for f in extra.rglob("*") if f.is_file() and f.suffix.lower() not in IMG_EXT]
        out(f"Non-image files in extra (possible label/metadata files): {[str(f.relative_to(extra)) for f in non_img][:20]}")
        extra_in_lists = {n: sum(1 for i in v if i.startswith("extra/")) for n, v in list_sets.items()}
        out(f"Lines starting with 'extra/' per list: {extra_in_lists}")
        out("Note: labels for extra images are NOT in annotations/xml; check how the subfolders are named "
            "(e.g. tb vs health) and whether all_*.txt gives a label via the folder.")
    else:
        out("imgs/extra not found.")

    # ---------- Item 7: age metadata ----------
    out("\n=== ITEM 7: AGE / DEMOGRAPHIC METADATA SEARCH ===")
    out(f"Distinct XML tags across all annotations: {dict(all_tags)}")
    hits = [t for t in all_tags if AGE_PAT.search(t)]
    out(f"XML tags that look age/sex-related: {hits or 'none'}")

    jf = root / "annotations" / "json" / "TBX11K_trainval.json"
    if jf.exists():
        try:
            data = json.loads(jf.read_text(encoding="utf-8"))
            img_keys = set()
            for im in data.get("images", [])[:50]:
                img_keys |= set(im.keys())
            out(f"COCO json image-entry keys: {sorted(img_keys)}")
            out(f"COCO keys that look age-related: {[k for k in img_keys if AGE_PAT.search(k)] or 'none'}")
        except Exception as e:
            out(f"Could not read {jf.name}: {e}")

    keys = Counter()
    checked = 0
    for name in ("TBX11K_trainval",):
        for rel in list_sets.get(name, []):
            p = imgs / rel
            if not p.exists():
                continue
            with Image.open(p) as im:
                checked += 1
                for k in im.info.keys():
                    keys[str(k)] += 1
                try:
                    if im.getexif():
                        keys["(EXIF present)"] += 1
                except Exception:
                    pass
    out(f"Image-header metadata keys across {checked} labeled images: {dict(keys) or 'none'}")
    out(f"Age-like keys in image headers: {[k for k in keys if AGE_PAT.search(k)] or 'none'}")

    readme = root / "README.md"
    if readme.exists():
        txt = readme.read_text(encoding="utf-8", errors="ignore")
        out(f"README mentions age/sex/gender: {bool(AGE_PAT.search(txt))}")
    out("\nIf nothing above shows an age field, report: 'no age metadata found in the distributed files'.")

    (root / "tbx11k_audit_report.txt").write_text("\n".join(lines), encoding="utf-8")
    out(f"\nSaved: {root / 'tbx11k_audit_report.txt'} and {root / 'xml_audit.csv'}")


if __name__ == "__main__":
    main()