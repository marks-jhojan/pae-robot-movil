#!/usr/bin/env python3
"""Captura la ventana de gzclient (X11/Xwayland) como imágenes PNG y video MP4.

Lee únicamente el contenido de la ventana cuyo título contiene "Gazebo" (XGetImage);
no captura el resto del escritorio. Requiere DISPLAY y XAUTHORITY de la sesión gráfica.
Uso: python3 captura_gazebo.py --salida evidencias/video --duracion 40 --fps 10 [--capturas 5,15,25]
"""
import argparse
import ctypes as C
import json
import subprocess
import time
from pathlib import Path

import imageio_ffmpeg
from PIL import Image


class XImage(C.Structure):
    _fields_ = [("width", C.c_int), ("height", C.c_int), ("xoffset", C.c_int), ("format", C.c_int), ("data", C.c_void_p),
                ("byte_order", C.c_int), ("bitmap_unit", C.c_int), ("bitmap_bit_order", C.c_int), ("bitmap_pad", C.c_int),
                ("depth", C.c_int), ("bytes_per_line", C.c_int), ("bits_per_pixel", C.c_int), ("red_mask", C.c_ulong),
                ("green_mask", C.c_ulong), ("blue_mask", C.c_ulong), ("obdata", C.c_void_p)]


class XWindowAttributes(C.Structure):
    _fields_ = [("x", C.c_int), ("y", C.c_int), ("width", C.c_int), ("height", C.c_int), ("border_width", C.c_int),
                ("depth", C.c_int), ("visual", C.c_void_p), ("root", C.c_ulong), ("class", C.c_int), ("bit_gravity", C.c_int),
                ("win_gravity", C.c_int), ("backing_store", C.c_int), ("backing_planes", C.c_ulong), ("backing_pixel", C.c_ulong),
                ("save_under", C.c_int), ("colormap", C.c_ulong), ("map_installed", C.c_int), ("map_state", C.c_int),
                ("all_event_masks", C.c_long), ("your_event_mask", C.c_long), ("do_not_propagate_mask", C.c_long),
                ("override_redirect", C.c_int), ("screen", C.c_void_p)]


class X11:
    def __init__(self):
        x = C.CDLL("libX11.so.6")
        x.XOpenDisplay.restype = C.c_void_p
        x.XDefaultRootWindow.argtypes = [C.c_void_p]; x.XDefaultRootWindow.restype = C.c_ulong
        x.XQueryTree.argtypes = [C.c_void_p, C.c_ulong, C.POINTER(C.c_ulong), C.POINTER(C.c_ulong),
                                 C.POINTER(C.POINTER(C.c_ulong)), C.POINTER(C.c_uint)]
        x.XFetchName.argtypes = [C.c_void_p, C.c_ulong, C.POINTER(C.c_char_p)]
        x.XGetWindowAttributes.argtypes = [C.c_void_p, C.c_ulong, C.POINTER(XWindowAttributes)]
        x.XGetImage.argtypes = [C.c_void_p, C.c_ulong, C.c_int, C.c_int, C.c_uint, C.c_uint, C.c_ulong, C.c_int]
        x.XGetImage.restype = C.POINTER(XImage)
        x.XDestroyImage.argtypes = [C.POINTER(XImage)]
        self.x, self.d = x, x.XOpenDisplay(None)
        if not self.d:
            raise RuntimeError("Sin conexión X11 (revise DISPLAY/XAUTHORITY)")
        self._h = C.CFUNCTYPE(C.c_int, C.c_void_p, C.c_void_p)(lambda a, b: 0)
        x.XSetErrorHandler(C.cast(self._h, C.c_void_p))

    def buscar(self, texto, w=None):
        w = w or self.x.XDefaultRootWindow(self.d)
        nombre = C.c_char_p()
        if self.x.XFetchName(self.d, w, C.byref(nombre)) and nombre.value and texto in nombre.value.decode(errors="ignore"):
            a = XWindowAttributes(); self.x.XGetWindowAttributes(self.d, w, C.byref(a))
            if a.map_state == 2 and a.width > 200:
                return w
        r, p, hijos, n = C.c_ulong(), C.c_ulong(), C.POINTER(C.c_ulong)(), C.c_uint()
        if self.x.XQueryTree(self.d, w, C.byref(r), C.byref(p), C.byref(hijos), C.byref(n)):
            for i in range(n.value):
                f = self.buscar(texto, hijos[i])
                if f:
                    return f
        return None

    def capturar(self, w):
        a = XWindowAttributes(); self.x.XGetWindowAttributes(self.d, w, C.byref(a))
        img = self.x.XGetImage(self.d, w, 0, 0, a.width, a.height, C.c_ulong(-1).value, 2)
        if not img:
            raise RuntimeError("XGetImage falló")
        v = img.contents
        im = Image.frombytes("RGB", (v.width, v.height), C.string_at(v.data, v.bytes_per_line * v.height), "raw", "BGRX", v.bytes_per_line)
        self.x.XDestroyImage(img)
        return im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--salida", required=True); ap.add_argument("--duracion", type=float, default=40)
    ap.add_argument("--fps", type=int, default=10); ap.add_argument("--capturas", default="")
    ap.add_argument("--nombre", default="video_ejecucion")
    a = ap.parse_args()
    out = Path(a.salida); out.mkdir(parents=True, exist_ok=True)
    x = X11()
    t_lim = time.monotonic() + 30
    w = None
    while w is None and time.monotonic() < t_lim:
        w = x.buscar("Gazebo"); time.sleep(0.5)
    if w is None:
        raise SystemExit("No se encontró la ventana de Gazebo")
    im = x.capturar(w); W, H = im.size[0] // 2 * 2, im.size[1] // 2 * 2
    proc = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                             "-r", str(a.fps), "-i", "-", "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "24",
                             "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out / f"{a.nombre}.mp4")],
                            stdin=subprocess.PIPE, stderr=(out / "ffmpeg.log").open("w"))
    marcas = sorted(float(s) for s in a.capturas.split(",") if s)
    t0, n, capt, sig = time.monotonic(), 0, 0, time.monotonic()
    while time.monotonic() - t0 < a.duracion:
        im = x.capturar(w).crop((0, 0, W, H)); capt += 1
        # Si la captura se atrasa (ventana lenta), se repite el fotograma para que el video conserve la duración real
        debidos = max(1, int((time.monotonic() - t0) * a.fps) + 1 - n)
        datos = im.tobytes()
        for _ in range(debidos):
            proc.stdin.write(datos)
        n += debidos
        if marcas and time.monotonic() - t0 >= marcas[0]:
            im.save(out / f"captura_t{int(marcas.pop(0)):02d}s.png")
        sig += 1 / a.fps; time.sleep(max(0, sig - time.monotonic()))
    proc.stdin.close(); rc = proc.wait(timeout=60)
    (out / f"{a.nombre}_metadatos.json").write_text(json.dumps({"inicio_unix": time.time() - (time.monotonic() - t0), "frames": n,
                                                                  "fps": a.fps, "capturas_distintas": capt, "tam": [W, H], "codigo_ffmpeg": rc,
                                                                  "fuente": "ventana gzclient (XGetImage)"}), encoding="utf-8")
    print("VIDEO", n, "fotogramas", capt, "capturas distintas", rc, flush=True)


if __name__ == "__main__":
    main()
