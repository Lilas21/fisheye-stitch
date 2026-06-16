import argparse, glob, os, sys
import numpy as np
import cv2 as cv # type: ignore

# ------------------------------------------------------------
# Hilfsfunktion: Bild laden (robust, auch bei Umlauten im Pfad)
# ------------------------------------------------------------
def imread_any(p):
    im = cv.imdecode(np.fromfile(p, dtype=np.uint8), cv.IMREAD_COLOR)
    if im is None:
        raise FileNotFoundError(f"Bild konnte nicht geladen werden: {p}")
    return im

# ------------------------------------------------------------
# Defish-Funktion (Fisheye entzerren)
# ------------------------------------------------------------
def defish_equidistant(img, fov_deg=180, out_w=None, out_h=None, model="sin"):
    """
    Robuste Defish-Funktion ohne Kalibrierung.
    - Kreis-Crop mit int (kein uint16-Under/Overflow)
    - Crop nur, wenn gültig/groß genug
    - FOV geklemmt; tan/sin abgesichert
    """
    im = img.copy()
    h, w = im.shape[:2]
    if h == 0 or w == 0:
        raise ValueError("Eingabebild leer.")

    # --- Kreis erkennen & optional croppen ---
    try:
        g = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
        g = cv.medianBlur(g, 5)
        rows = g.shape[0]
        circles = cv.HoughCircles(
            g, cv.HOUGH_GRADIENT, dp=1.2, minDist=rows // 2,
            param1=80, param2=30,
            minRadius=rows // 4, maxRadius=min(g.shape) // 2
        )
        if circles is not None:
            c = np.around(circles)[0, 0]
            x, y, r = int(c[0]), int(c[1]), int(c[2])
            x0, x1 = x - r, x + r
            y0, y1 = y - r, y + r
            x0 = max(0, min(x0, im.shape[1]-1))
            x1 = max(0, min(x1, im.shape[1]))
            y0 = max(0, min(y0, im.shape[0]-1))
            y1 = max(0, min(y1, im.shape[0]))
            if (x1 - x0) >= 40 and (y1 - y0) >= 40 and x1 > x0 and y1 > y0:
                im = im[y0:y1, x0:x1]
                h, w = im.shape[:2]
    except Exception:
        pass

    # --- Ausgabegroesse ---
    if out_w is None: out_w = max(16, int(w * 0.9))
    if out_h is None: out_h = max(16, int(h * 0.9))

    # --- Parameter & Gitter ---
    fov_deg = float(np.clip(fov_deg, 120.0, 200.0))
    fov = np.deg2rad(fov_deg)
    f   = max(1e-6, w / fov)
    cx, cy = w / 2.0, h / 2.0

    xg, yg = np.meshgrid(np.arange(out_w, dtype=np.float32),
                         np.arange(out_h, dtype=np.float32))
    xt = (xg - out_w / 2.0) / f
    yt = (yg - out_h / 2.0) / f
    r  = np.sqrt(xt * xt + yt * yt)

    # begrenzen, damit tan(r) nicht explodiert
    r = np.clip(r, 0.0, np.pi/2 - 1e-3)
    r_safe = np.where(r == 0.0, 1.0, r).astype(np.float32)

    if model == "tan":
        r_src = np.tan(r)
    else:  # 'sin'
        r_src = np.sin(r)

    scale = (r_src / r_safe).astype(np.float32)
    xs = (cx + f * scale * xt).astype(np.float32)
    ys = (cy + f * scale * yt).astype(np.float32)

    out = cv.remap(im, xs, ys, interpolation=cv.INTER_LINEAR,
                   borderMode=cv.BORDER_REPLICATE)
    if out.size == 0:
        raise ValueError("Remap-Output leer – pruefe Eingabebild/Parameter.")
    return out

# ------------------------------------------------------------
# Stitching
# ------------------------------------------------------------
def try_stitch(imgs, out_path):
    tried = []
    for mode_name, mode in [("PANORAMA", getattr(cv, "Stitcher_PANORAMA", 0)),
                            ("SCANS",    getattr(cv, "Stitcher_SCANS", 1))]:
        try:
            stitcher = cv.Stitcher_create(mode)
        except AttributeError:
            stitcher = cv.Stitcher.create(mode)

        # 1) Fisheye-Warper probieren (mehr Überlappung am Rand)
        ok_warper = False
        for warper in [getattr(cv.detail, "FisheyeWarper", None),
                       getattr(cv.detail, "SphericalWarper", None)]:
            if warper is None: 
                continue
            try:
                stitcher.setWarper(warper())
                ok_warper = True
                break
            except Exception:
                pass

        # 2) Mehr/robustere Features
        for finder_ctor in [
            getattr(cv.detail, "AKAZEFeaturesFinder", None),
            getattr(cv.detail, "ORBFeaturesFinder", None),
            getattr(cv.detail, "SIFTFeaturesFinder", None),
        ]:
            if finder_ctor is None:
                continue
            try:
                stitcher.setFeaturesFinder(finder_ctor())
                status, pano = stitcher.stitch(imgs)
                tried.append((f"{mode_name}+{finder_ctor.__name__}"
                              f"+{'fisheye' if ok_warper else 'spherical'}", status))
                if status == 0:
                    cv.imwrite(out_path, pano)
                    print(f"OK: {out_path}  (Mode={mode_name})")
                    return True
            except Exception:
                continue

        # Fallback ohne gesonderten Finder
        status, pano = stitcher.stitch(imgs)
        tried.append((mode_name, status))
        if status == 0:
            cv.imwrite(out_path, pano)
            print(f"OK: {out_path}  (Mode={mode_name})")
            return True

    print("Stitching fehlgeschlagen. Versuche andere Reihenfolge/FOV/Bilder.")
    for m, s in tried:
        print(f"- {m}: Status={s}")
    return False

# ------------------------------------------------------------
# main()
# ------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Fisheye -> Defish -> Stitch")
    ap.add_argument("--dir",  type=str, help="Ordner mit Bildern (wird sortiert)")
    ap.add_argument("--imgs", nargs="+", help="Einzelne Dateien angeben")
    ap.add_argument("--out",  type=str, default="out/panorama.jpg")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--fov",   type=float, default=175.0)
    ap.add_argument("--model", type=str, default="sin", choices=["sin","tan"])
    args = ap.parse_args()

    # Eingaben sammeln
    if not args.imgs and not args.dir:
        print("Entweder --imgs oder --dir angeben"); sys.exit(1)
    paths = sorted(glob.glob(os.path.join(args.dir, "*.*"))) if args.dir else args.imgs
    if len(paths) == 0:
        print("Keine Eingabebilder gefunden."); sys.exit(1)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    # Laden + Debug
    raws = [imread_any(p) for p in paths]
    print("Eingabebilder:")
    for p, im in zip(paths, raws):
        print(f" - {os.path.basename(p)} -> {im.shape if im is not None else None}")

    # Defish
    h, w = raws[0].shape[:2]
    out_w, out_h = int(w * 0.9), int(h * 0.9)
    imgs = [defish_equidistant(im, fov_deg=args.fov, out_w=out_w, out_h=out_h, model=args.model)
        for im in raws]


    # optional skalieren
    if args.scale != 1.0:
        imgs = [cv.resize(im, None, fx=args.scale, fy=args.scale, interpolation=cv.INTER_AREA)
                for im in imgs]

    # Debug-Exports
    os.makedirs("out", exist_ok=True)
    for i, im in enumerate(imgs, 1):
        cv.imwrite(f"out/defish_{i:02d}.jpg", im)

    # Stitching
    ok = try_stitch(imgs, args.out)
    if not ok:
        sys.exit(1)

if __name__ == "__main__":
    main()
