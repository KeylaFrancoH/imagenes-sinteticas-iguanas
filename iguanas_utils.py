"""Funciones comunes a los notebooks del proyecto (dataset BIOS, solo fotos RGB).

Se importa desde los tres notebooks con `import iguanas_utils as iu`.
Todo lo que se guarda queda dentro de la carpeta del proyecto (BASE).
"""
import os
import glob

import numpy as np
from PIL import Image
from scipy import ndimage

SEMILLA = 42
SPLITS = ['train', 'val', 'test']

# Nombre de la carpeta del proyecto en Google Drive (Mi unidad/imagenes_sinteticas)
CARPETA_DRIVE = '/content/drive/MyDrive/imagenes_sinteticas'


# ----------------------------------------------------------------------------
# Rutas
# ----------------------------------------------------------------------------
def carpeta_base():
    """Devuelve la carpeta del proyecto y crea las subcarpetas de salida.

    En Colab monta Google Drive y usa CARPETA_DRIVE. Fuera de Colab usa la
    carpeta actual (la del notebook).
    """
    try:
        import google.colab  # noqa: F401
        en_colab = True
    except ImportError:
        en_colab = False
    if en_colab:
        base = CARPETA_DRIVE
    else:
        base = os.path.abspath('.')
    for sub in ['datos', 'resultados/figuras', 'resultados/tablas', 'resultados/baseline_dcgan']:
        os.makedirs(os.path.join(base, sub), exist_ok=True)
    return base


def descargar_bios():
    import kagglehub
    return kagglehub.dataset_download("hvelesaca/iguanadataset")


# ----------------------------------------------------------------------------
# Lectura del dataset (solo BIOS_RGB)
# ----------------------------------------------------------------------------
def numero(f):
    return os.path.splitext(os.path.basename(f))[0]


def particion_original(f):
    return next(p for p in f.replace('\\', '/').split('/') if p in SPLITS)


def listar_fotos(path):
    """Las 148 fotos RGB (train, val y test originales juntas)."""
    return sorted(glob.glob(os.path.join(path, 'BIOS_RGB', '*', 'Imgs', '*.*')), key=numero)


def ruta_gt(f):
    return os.path.join(os.path.dirname(os.path.dirname(f)), 'GT', numero(f) + '.png')


def leer_foto(f):
    return np.array(Image.open(f).convert('RGB'))


def leer_mascara(f, tamano=None):
    """Máscara booleana. Las GT miden 1024x768; se redimensionan con NEAREST."""
    m = Image.open(ruta_gt(f)).convert('L')
    if tamano is not None and m.size != tamano:
        m = m.resize(tamano, Image.NEAREST)
    return np.array(m) > 127


def mascara_valida(g, negro_exacto=2, min_pixeles=500):
    """False en las franjas negras que deja el registro foto-térmica.

    Son regiones casi negras, grandes y pegadas al borde de la imagen.
    """
    etiquetas, _ = ndimage.label(g <= negro_exacto)
    bordes = np.concatenate([etiquetas[0], etiquetas[-1], etiquetas[:, 0], etiquetas[:, -1]])
    tocan_borde = set(np.unique(bordes)) - {0}
    tamano_comp = np.bincount(etiquetas.ravel())
    invalidas = [k for k in tocan_borde if tamano_comp[k] >= min_pixeles]
    return ~np.isin(etiquetas, invalidas)


def caja(m):
    """Caja (x0, y0, x1, y1) de la máscara booleana."""
    ys, xs = np.where(m)
    return xs.min(), ys.min(), xs.max() + 1, ys.max() + 1


def mancha_principal(m):
    """La mancha (componente conexa) más grande de la máscara: normalmente el cuerpo.

    Muchas máscaras vienen partidas porque hojas o ramas tapan a la iguana, o
    porque la cola fina queda como un trozo separado.
    """
    etiquetas, n = ndimage.label(m)
    if n <= 1:
        return m
    tam = np.bincount(etiquetas.ravel())
    tam[0] = 0
    return etiquetas == tam.argmax()


# ----------------------------------------------------------------------------
# Lugares físicos y división sin fuga (revisada a mano en el análisis anterior)
# ----------------------------------------------------------------------------
LUGARES_RANGOS = {
    'L01_copa_arbol':         ['001-005'],
    'L02_arbol_hojas_largas': ['006-008'],
    'L03_parque_urbano':      ['009-012', '019-021'],
    'L04_arbol_grande':       ['027-047'],
    'L05_reja_banca':         ['048-049', '164-170'],
    'L06_baranda_blanca':     ['051-053', '066-081'],
    'L07_orilla_puente':      ['054-065'],
    'L08_rama_quebrada':      ['082-087', '149'],
    'L09_baranda_grava':      ['088-106'],
    'L10_rama_hojas':         ['107-122'],
    'L11_pared_columna':      ['123-132'],
    'L12_rama_agua':          ['135-137', '147-148'],
    'L13_roca_blanca':        ['139-146'],
    'L14_matorral_tronco':    ['150-156'],
    'L15_cesped_abierto':     ['158-162'],
    'L16_hojas_tallos':       ['173-175'],
}
# Lugares que nunca se usan para entrenar el generador (se reservan para evaluar)
TEST_LUGARES = ['L11_pared_columna', 'L12_rama_agua', 'L15_cesped_abierto', 'L16_hojas_tallos']


def asignar_lugares(nums):
    lugar_de = {}
    for lugar, rangos in LUGARES_RANGOS.items():
        for r in rangos:
            a, _, b = r.partition('-')
            for n in nums:
                if int(a) <= int(n) <= int(b or a):
                    assert n not in lugar_de, f"{n} está en dos lugares"
                    lugar_de[n] = lugar
    faltan = [n for n in nums if n not in lugar_de]
    assert not faltan, f"Fotos sin lugar: {faltan}"
    return lugar_de


def particion_nueva(lugar):
    return 'test' if lugar in TEST_LUGARES else 'dev'


# ----------------------------------------------------------------------------
# Recortes centrados en la iguana
# ----------------------------------------------------------------------------
def recortar(foto, mascara, valida, cx, cy, lado, angulo=0.0, espejo=False, salida=64):
    """Recorte cuadrado de `lado` px centrado en (cx, cy), girado `angulo` grados.

    Acepta arreglos numpy o imágenes PIL (más rápido si se reutilizan).
    Devuelve (imagen uint8 salida x salida x 3, máscara bool, fracción inválida).
    Lo que cae fuera de la foto cuenta como inválido.
    """
    a_pil = lambda x, mult: x if isinstance(x, Image.Image) else Image.fromarray(x.astype(np.uint8) * mult)
    grande = int(np.ceil(lado * 1.42)) + 2          # margen para poder girar sin esquinas vacías
    x0, y0 = int(round(cx - grande / 2)), int(round(cy - grande / 2))
    box = (x0, y0, x0 + grande, y0 + grande)
    img = a_pil(foto, 1).crop(box)
    msk = a_pil(mascara, 255).crop(box)
    val = a_pil(valida, 255).crop(box)  # fuera de la foto -> 0
    if angulo:
        img = img.rotate(angulo, resample=Image.BILINEAR)
        msk = msk.rotate(angulo, resample=Image.NEAREST)
        val = val.rotate(angulo, resample=Image.NEAREST)
    c = (grande - lado) / 2
    box2 = (int(round(c)), int(round(c)), int(round(c)) + int(lado), int(round(c)) + int(lado))
    img, msk, val = img.crop(box2), msk.crop(box2), val.crop(box2)
    if espejo:
        img, msk, val = [x.transpose(Image.FLIP_LEFT_RIGHT) for x in (img, msk, val)]
    img = img.resize((salida, salida), Image.LANCZOS)
    msk = np.array(msk.resize((salida, salida), Image.BILINEAR)) > 127
    invalida = 1 - np.array(val, dtype=float).mean() / 255
    return np.array(img), msk, invalida


def superponer(img, msk, color=(255, 0, 0), alpha=0.45):
    out = img.astype(float).copy()
    out[msk] = (1 - alpha) * out[msk] + alpha * np.array(color)
    return out.astype(np.uint8)


def contorno(msk):
    return msk & ~ndimage.binary_erosion(msk, iterations=1)
