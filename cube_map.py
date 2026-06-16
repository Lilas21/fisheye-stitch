# cube_map.py — 6 Cube-Faces (front, right, back, left, up, down) -> equirectangular Panorama
import cv2 as cv
import numpy as np
import argparse, os, sys

# Wir nehmen folgende Konvention:
#  front = +Z,  back = -Z,  right = +X,  left = -X,  up = +Y,  down = -Y
# Alle Faces müssen QUADRATISCH und GLEICH GROSS sein (z.B. 512x512).

def imread(p):
    im = cv.imdecode(np.fromfile(p, dtype=np.uint8), cv.IMREAD_COLOR)
    if im is None: raise FileNotFoundError(p)
    return im

def face_uv_to_xyz(face, u, v):
    # u,v in [-1,1], Rückgabe 3D-Richtung (x,y,z)
    if face == "right":   # +X
        x =  1.0; y = -v; z = -u
    elif face == "left":  # -X
        x = -1.0; y = -v; z =  u
    elif face == "up":    # +Y
        x =  u;  y =  1.0; z =  v
    elif face == "down":  # -Y
        x =  u;  y = -1.0; z = -v
    elif face == "front": # +Z
        x =  u;  y = -v;  z =  1.0
    elif face == "back":  # -Z
        x = -u;  y = -v;  z = -1.0
    else:
        raise ValueError("unknown face: " + face)
    vec = np.stack([x,y,z], axis=-1)
    return vec

def xyz_to_face_uv(vec):
    # wähle face = Achse mit größter Absolutkomponente
    ax = np.abs(vec)
    idx = np.argmax(ax, axis=-1)  # 0:x, 1:y, 2:z
    x = vec[...,0]; y = vec[...,1]; z = vec[...,2]
    # init
    face = np.full(idx.shape, -1, dtype=np.int8)
    u = np.zeros_like(x); v = np.zeros_like(y)

    # +X / -X
    mask = (idx==0) & (x>0)
    face[mask] = 0  # right
    u[mask] = -z[mask]/np.abs(x[mask])
    v[mask] = -y[mask]/np.abs(x[mask])

    mask = (idx==0) & (x<=0)
    face[mask] = 1  # left
    u[mask] =  z[mask]/np.abs(x[mask])
    v[mask] = -y[mask]/np.abs(x[mask])

    # +Y / -Y
    mask = (idx==1) & (y>0)
    face[mask] = 2  # up
    u[mask] =  x[mask]/np.abs(y[mask])
    v[mask] =  z[mask]/np.abs(y[mask])

    mask = (idx==1) & (y<=0)
    face[mask] = 3  # down
    u[mask] =  x[mask]/np.abs(y[mask])
    v[mask] = -z[mask]/np.abs(y[mask])

    # +Z / -Z
    mask = (idx==2) & (z>0)
    face[mask] = 4  # front
    u[mask] =  x[mask]/np.abs(z[mask])
    v[mask] = -y[mask]/np.abs(z[mask])

    mask = (idx==2) & (z<=0)
    face[mask] = 5  # back
    u[mask] = -x[mask]/np.abs(z[mask])
    v[mask] = -y[mask]/np.abs(z[mask])

    return face, u, v  # u,v in [-1,1]

def build_equirect(front, right, back, left, up, down, out_w=None, rot_yaw_deg=0.0):
    # alle Prüfungen
    faces = {"front":front,"right":right,"back":back,"left":left,"up":up,"down":down}
    for k,im in faces.items():
        if im is None: raise ValueError(f"{k} is None")
        h,w = im.shape[:2]
        if h!=w: raise ValueError(f"{k} must be square, got {w}x{h}")
    N = front.shape[0]
    # Ausgabegröße: 2N x N falls nicht gesetzt
    if out_w is None: out_w = 2*N
    out_h = out_w//2

    # Gitter der Zielbilder (lon/lat)
    x = np.linspace(0, out_w-1, out_w, dtype=np.float32)
    y = np.linspace(0, out_h-1, out_h, dtype=np.float32)
    xv, yv = np.meshgrid(x, y)
    lon = (xv / out_w) * 2*np.pi - np.pi         # [-pi, pi]
    lat = (yv / out_h) * np.pi - (np.pi/2)       # [-pi/2, pi/2]

    # optional Yaw-Rotation (um +Y)
    yaw = np.deg2rad(rot_yaw_deg)
    cy, sy = np.cos(yaw), np.sin(yaw)

    # sphärische Dir-Vektoren
    X = np.cos(lat) * np.cos(lon)
    Z = np.cos(lat) * np.sin(lon)
    Y = np.sin(lat)
    # yaw anwenden
    Xr =  cy*X + sy*Z
    Zr = -sy*X + cy*Z
    Yr =  Y

    vec = np.stack([Xr, Yr, Zr], axis=-1).astype(np.float32)
    face_idx, u, v = xyz_to_face_uv(vec)  # u,v in [-1,1]

    # Mapping für jede Face vorbereiten
    # u,v -> Pixelkoordinaten in [0, N-1]
    def uv_to_xy(u, v, N):
        # u: links->-1, rechts->+1  ; v: oben->-1, unten->+1
        Xc = (u + 1) * 0.5 * (N - 1)
        Yc = (v + 1) * 0.5 * (N - 1)
        return Xc.astype(np.float32), Yc.astype(np.float32)

    out = np.zeros((out_h, out_w, 3), dtype=np.uint8)
    idx_to_name = {0:"right",1:"left",2:"up",3:"down",4:"front",5:"back"}
    imgs = {
        "right": right, "left": left, "up": up, "down": down, "front": front, "back": back
    }

    for k in range(6):
        name = idx_to_name[k]
        mask = (face_idx == k)
        if not np.any(mask): continue
        u_k = u.copy(); v_k = v.copy()
        Xc, Yc = uv_to_xy(u_k[mask], v_k[mask], N)
        mapx = np.zeros((out_h, out_w), np.float32)
        mapy = np.zeros((out_h, out_w), np.float32)
        mapx[mask] = Xc
        mapy[mask] = Yc

        # Für Pixel außerhalb dieser Face: Dummy (-1), damit remap sie ignoriert
        mapx[~mask] = -1
        mapy[~mask] = -1

        sampled = cv.remap(imgs[name], mapx, mapy, interpolation=cv.INTER_LINEAR,
                           borderMode=cv.BORDER_CONSTANT, borderValue=0)
        # Nur Maske schreiben
        out[mask] = sampled[mask]

    return out

def main():
    ap = argparse.ArgumentParser(description="Cube faces -> equirectangular")
    ap.add_argument("--front", required=True)
    ap.add_argument("--right", required=True)
    ap.add_argument("--back",  required=True)
    ap.add_argument("--left",  required=True)
    ap.add_argument("--up",    required=True)
    ap.add_argument("--down",  required=True)
    ap.add_argument("--out",   default="out\\pano_equirect.jpg")
    ap.add_argument("--yaw",   type=float, default=0.0, help="Rotation um Y-Achse in Grad")
    ap.add_argument("--width", type=int, default=0, help="Ausgabe-Breite (0=2*N)")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    F = imread(args.front)
    R = imread(args.right)
    B = imread(args.back)
    L = imread(args.left)
    U = imread(args.up)
    D = imread(args.down)

    N = F.shape[0]
    out_w = (2*N) if args.width<=0 else args.width

    pano = build_equirect(F, R, B, L, U, D, out_w=out_w, rot_yaw_deg=args.yaw)
    cv.imwrite(args.out, pano)
    print("OK:", args.out, pano.shape)

if __name__ == "__main__":
    main()
