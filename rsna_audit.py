"""
RSNA Pneumonia Detection Challenge audit (stage 2 training files).

Run from the rsna-pneumonia-detection-challenge folder:
    pip install pydicom pandas
    python rsna_audit.py
or:
    python rsna_audit.py --root "C:/Users/Jay/Downloads/SP/rsna-pneumonia-detection-challenge"

Outputs: printed report, rsna_audit_report.txt, rsna_dicom_audit.csv (one row per image).
Reads only the original files; nothing is modified.
"""
import argparse
import re
from pathlib import Path

import pandas as pd
import pydicom

lines = []


def out(s=""):
    print(s)
    lines.append(str(s))


def parse_age_years(raw):
    """DICOM age strings look like '058Y', '006M', '014D', '002W'. Returns (years or None, note)."""
    if raw is None or str(raw).strip() == "":
        return None, "missing"
    s = str(raw).strip().upper()
    m = re.fullmatch(r"(\d{1,4})\s*([DWMY])?", s)
    if not m:
        return None, "unparseable"
    n, unit = int(m.group(1)), m.group(2) or "Y"
    years = {"D": n / 365.25, "W": n / 52.18, "M": n / 12.0, "Y": float(n)}[unit]
    return years, "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    root = Path(ap.parse_args().root).resolve()
    lab_p = root / "stage_2_train_labels.csv"
    cls_p = root / "stage_2_detailed_class_info.csv"
    img_dir = root / "stage_2_train_images"
    for p in (lab_p, cls_p, img_dir):
        if not p.exists():
            out(f"!! Missing: {p}")
            return
    out(f"Root: {root}")

    # ---------- labels ----------
    labels = pd.read_csv(lab_p)
    cls = pd.read_csv(cls_p)
    out("\n=== LABEL FILES ===")
    out(f"stage_2_train_labels.csv rows: {len(labels)}  | unique patientId: {labels.patientId.nunique()}")
    out(f"stage_2_detailed_class_info.csv rows: {len(cls)}  | unique patientId: {cls.patientId.nunique()}")

    per_img_cls = cls.groupby("patientId")["class"].nunique()
    out(f"Images with more than one distinct class: {(per_img_cls > 1).sum()} (should be 0)")
    img_cls = cls.drop_duplicates("patientId").set_index("patientId")["class"]
    out("\nUnique images per class (use for Table 3.3):")
    out(img_cls.value_counts().to_string())

    tgt = labels.groupby("patientId")["Target"].max()
    chk = pd.concat([img_cls, tgt], axis=1).dropna()
    out("\nCross-check class vs Target (rows = class, cols = Target):")
    out(pd.crosstab(chk["class"], chk["Target"]).to_string())
    nbox = labels.dropna(subset=["x"]).groupby("patientId").size()
    out(f"\nBoxes total: {int(labels.x.notna().sum())} | images with boxes: {len(nbox)} | "
        f"max boxes on one image: {int(nbox.max()) if len(nbox) else 0}")

    # ---------- DICOM headers ----------
    files = {f.stem: f for f in img_dir.glob("*.dcm")}
    out("\n=== DICOM FILES ===")
    out(f"DICOM files in stage_2_train_images: {len(files)}")
    ids = set(img_cls.index)
    out(f"Labeled IDs without a DICOM: {len(ids - set(files))} | DICOMs without a label: {len(set(files) - ids)}")

    rows = []
    for i, (pid, f) in enumerate(files.items(), 1):
        try:
            ds = pydicom.dcmread(str(f), stop_before_pixels=True)
            raw_age = getattr(ds, "PatientAge", None)
            years, note = parse_age_years(raw_age)
            rows.append({
                "patientId": pid,
                "PatientAge_raw": raw_age if raw_age is not None else "",
                "age_years": years, "age_note": note,
                "ViewPosition": str(getattr(ds, "ViewPosition", "") or "").strip().upper(),
                "PatientSex": str(getattr(ds, "PatientSex", "") or "").strip().upper(),
                "Photometric": str(getattr(ds, "PhotometricInterpretation", "")),
                "Rows": getattr(ds, "Rows", None), "Columns": getattr(ds, "Columns", None),
                "Modality": str(getattr(ds, "Modality", "")),
                "BodyPart": str(getattr(ds, "BodyPartExamined", "")),
            })
        except Exception as e:
            rows.append({"patientId": pid, "age_note": f"read_error: {e}"})
        if i % 3000 == 0:
            print(f"  ...read {i} headers")

    df = pd.DataFrame(rows)
    df["class"] = df.patientId.map(img_cls)
    df.to_csv(root / "rsna_dicom_audit.csv", index=False)

    out("\n=== ITEM 4: AGE AND VIEW ===")
    out(f"Headers read: {len(df)} | read errors: {df.age_note.astype(str).str.startswith('read_error').sum()}")
    out("\nAge parse status:")
    out(df.age_note.value_counts().to_string())
    a = df.age_years.dropna()
    if len(a):
        out(f"\nAge (years): min {a.min():.1f} | median {a.median():.1f} | max {a.max():.1f}")
        out(f">>> Under 18 years: {(a < 18).sum()}  | exactly <18 by class:")
        out(df[df.age_years < 18]["class"].value_counts().to_string() or "none")
        out(f"Implausible ages (>110): {(a > 110).sum()}  -> {df[df.age_years > 110].PatientAge_raw.tolist()[:10]}")
        out(f"Age units seen (raw suffixes): {df.PatientAge_raw.astype(str).str[-1:].value_counts().to_dict()}")
    out("\nViewPosition counts (blank = missing):")
    out(df.ViewPosition.replace("", "(missing)").value_counts().to_string())
    out("\nViewPosition by class:")
    out(pd.crosstab(df["class"], df.ViewPosition.replace("", "(missing)")).to_string())
    out("\nSex counts:")
    out(df.PatientSex.replace("", "(missing)").value_counts().to_string())
    out("\nImage size (Rows x Columns):")
    out((df.Rows.astype(str) + " x " + df.Columns.astype(str)).value_counts().head(5).to_string())
    out(f"\nPhotometricInterpretation: {df.Photometric.value_counts().to_dict()}  "
        f"(MONOCHROME1 needs inversion, Section 3.4.1)")
    out(f"Modality: {df.Modality.value_counts().to_dict()} | BodyPartExamined: {df.BodyPart.value_counts().to_dict()}")

    (root / "rsna_audit_report.txt").write_text("\n".join(lines), encoding="utf-8")
    out(f"\nSaved: rsna_audit_report.txt and rsna_dicom_audit.csv in {root}")


if __name__ == "__main__":
    main()