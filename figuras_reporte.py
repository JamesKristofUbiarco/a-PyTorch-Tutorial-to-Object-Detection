"""Genera las figuras del reporte a partir de resultados_reporte/ (correr después de evaluar_reporte.py).

Uso:  python figuras_reporte.py [--resultados CARPETA] [--cache CARPETA]
La figura de ejemplos necesita el caché de detecciones que deja evaluar_reporte.py; si no está, se omite.
"""
import argparse
import csv
import glob
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import torch
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from PIL import Image

RAIZ = Path(__file__).resolve().parent
sys.path.insert(0, str(RAIZ))
import evaluar_reporte as E  # noqa: E402

_ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
_ap.add_argument('--resultados', default=str(RAIZ / 'resultados_reporte'))
_ap.add_argument('--cache', default=None, help='carpeta con bloque_*.pt del checkpoint de 24,000 pasos')
_args = _ap.parse_args()
RES = Path(_args.resultados).resolve()
CACHE = Path(_args.cache).resolve() if _args.cache else RES / 'cache' / 'checkpoint_ssd300'
FIG = RES / 'figuras'
FIG.mkdir(exist_ok=True)
AZUL, GRIS, ROJO, NARANJA, TINTA = '#2563a8', '#9aa3ad', '#c0392b', '#d97a00', '#222222'
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#555555', 'savefig.dpi': 170, 'savefig.bbox': 'tight',
                     'font.family': 'DejaVu Sans'})
# AP por clase publicado en el README del tutorial (sgrvinod), mAP 77.2
TUTORIAL = {'aeroplane': 78.88, 'bicycle': 83.52, 'bird': 76.23, 'boat': 72.18, 'bottle': 45.98, 'bus': 87.05,
            'car': 86.56, 'cat': 88.29, 'chair': 59.17, 'cow': 82.56, 'diningtable': 75.69, 'dog': 85.63,
            'horse': 87.78, 'motorbike': 83.17, 'person': 78.84, 'pottedplant': 50.72, 'sheep': 79.37,
            'sofa': 79.98, 'train': 86.56, 'tvmonitor': 74.92}
final = json.load(open(RES / 'metricas_checkpoint_ssd300.json'))        # 24,000 pasos, sin decaimiento
std = final['por_solapamiento_nms']['0.45']
previo = RES / 'metricas_saved_models_checkpoint_ssd300.json'            # 22,000 pasos
previo = json.load(open(previo)) if previo.exists() else None
epocas = [json.load(open(p)) for p in sorted(RES.glob('metricas_checkpoint_epoca_*.json'))]   # continuación con lr 0.0001
mapa = lambda r: 100 * r['por_solapamiento_nms']['0.45']['mAP']
mejor = max(epocas, key=mapa) if epocas else None


def arquitectura():
    fig, ax = plt.subplots(figsize=(11, 4.3))
    ax.set_xlim(0, 110); ax.set_ylim(0, 44); ax.axis('off')

    def caja(x, y, w, h, texto, color, fc='white', size=9, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.3,rounding_size=0.8', fc=fc, ec=color, lw=1.4))
        ax.text(x + w / 2, y + h / 2, texto, ha='center', va='center', fontsize=size, color=TINTA,
                fontweight='bold' if bold else 'normal')

    def flecha(x1, y1, x2, y2, color='#555555'):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>', mutation_scale=10, color=color, lw=1.1))

    caja(1, 27, 11, 9, 'Imagen\n300×300×3', '#555555')
    ax.add_patch(Rectangle((15, 23.5), 31.5, 17.5, fc='#eef3f9', ec='none'))
    ax.text(30.7, 39.3, 'Base VGG-16 (preentrenada en ImageNet)', ha='center', fontsize=9, color=AZUL, fontweight='bold')
    caja(16.5, 27, 13, 9, 'conv1_1 …\nconv4_3\n38×38', AZUL)
    caja(32, 27, 13, 9, 'conv5, conv6,\nconv7\n19×19', AZUL)
    ax.add_patch(Rectangle((49, 23.5), 44.5, 17.5, fc='#fbf1e3', ec='none'))
    ax.text(71.2, 39.3, 'Convoluciones auxiliares', ha='center', fontsize=9, color=NARANJA, fontweight='bold')
    nombres = [('conv8_2', '10×10'), ('conv9_2', '5×5'), ('conv10_2', '3×3'), ('conv11_2', '1×1')]
    xs = [50.5, 61.3, 72.1, 82.9]
    for (n, t), x in zip(nombres, xs):
        caja(x, 27, 9.3, 9, f'{n}\n{t}', NARANJA)
    flecha(12.4, 31.5, 16.2, 31.5); flecha(29.9, 31.5, 31.7, 31.5); flecha(45.4, 31.5, 50.2, 31.5)
    for a, b in zip(xs[:-1], xs[1:]):
        flecha(a + 9.6, 31.5, b - 0.3, 31.5)
    caja(5, 9.5, 99, 7, 'Convoluciones de predicción (3×3) sobre los 6 mapas:  4 ajustes de caja  +  21 puntajes de clase por prior',
         '#3c8d5a', fc='#edf6f0')
    priors = [5776, 2166, 600, 150, 36, 4]
    for x, p in zip([23, 38.5, 55.1, 65.9, 76.7, 87.5], priors):
        flecha(x, 26.4, x, 17.1, '#3c8d5a')
        ax.text(x + 0.8, 21.3, f'{p:,}', fontsize=8, color='#3c8d5a', va='center')
    ax.text(16.3, 21.3, 'priors:', fontsize=8, color='#3c8d5a', va='center', ha='right')
    caja(5, 0.8, 72, 5.2, '8,732 predicciones  →  decodificar  →  umbral de confianza  →  NMS por clase', '#555555')
    flecha(41, 9.1, 41, 6.5)
    caja(88, 0.8, 16, 5.2, 'Cajas + clase', '#555555', size=9, bold=True)
    flecha(77.6, 3.4, 87.6, 3.4)
    fig.savefig(FIG / 'fig1_arquitectura.png'); plt.close(fig)


def ap_por_clase():
    ap = {k: 100 * v for k, v in std['AP_por_clase'].items()}
    nuevo = {k: 100 * v for k, v in mejor['por_solapamiento_nms']['0.45']['AP_por_clase'].items()} if mejor else None
    ref = nuevo or ap
    clases = sorted(ref, key=lambda k: ref[k])
    y = np.arange(len(clases))
    claro = '#9cc0e6'
    if nuevo:
        fig, ax = plt.subplots(figsize=(8, 11))
        series = [(0.27, TUTORIAL, GRIS, '#5d6670', 'Tutorial original (mAP 77.2)'),
                  (0.0, nuevo, AZUL, AZUL, f'Este proyecto, con decaimiento del lr (mAP {mapa(mejor):.1f})'),
                  (-0.27, ap, claro, '#5b86b5', f'Este proyecto, 24,000 pasos sin decaimiento (mAP {100 * std["mAP"]:.1f})')]
        alto, pad = 0.26, 58
    else:
        fig, ax = plt.subplots(figsize=(8, 6.4))
        series = [(0.2, TUTORIAL, GRIS, '#5d6670', 'Tutorial original (mAP 77.2)'),
                  (-0.2, ap, AZUL, AZUL, f'Este proyecto, 24,000 pasos (mAP {100 * std["mAP"]:.1f})')]
        alto, pad = 0.38, 42
    for dy, datos, color, tinta, etiqueta in series:
        ax.barh(y + dy, [datos[c] for c in clases], height=alto, color=color, label=etiqueta)
        for i, c in enumerate(clases):
            ax.text(datos[c] + 0.7, i + dy, f'{datos[c]:.1f}', va='center', fontsize=7.5, color=tinta)
    ax.set_yticks(y); ax.set_yticklabels(clases)
    ax.set_xlabel('AP (%) en VOC2007 test, IoU > 0.5'); ax.set_xlim(0, 100)
    ax.legend(loc='lower left', bbox_to_anchor=(0, 1.0), frameon=False, ncol=1)
    ax.set_title('Precisión promedio por clase', loc='left', fontweight='bold', pad=pad)
    fig.savefig(FIG / 'fig3_ap_por_clase.png'); plt.close(fig)


def entrenamiento():
    """Pérdida de entrenamiento y de prueba, y mAP por checkpoint, alrededor de la continuación con lr decaído."""
    f_pasos, f_epocas = RES / 'entrenamiento' / 'registro_pasos.csv', RES / 'entrenamiento' / 'registro_epocas.csv'
    if not (epocas and f_pasos.exists() and f_epocas.exists()):
        print('Sin registros de la continuación: se omite la figura de entrenamiento.')
        return
    pasos = [r for r in csv.DictReader(open(f_pasos)) if int(r['paso_en_epoca']) % 50 == 0]   # solo tramos completos de 50 pasos
    por_epoca = [r for r in csv.DictReader(open(f_epocas)) if r['perdida_entrenamiento']]
    puntos = ([previo] if previo else []) + [final] + epocas
    x_eval = [r['pasos'] for r in puntos]
    inicio, fin = final['pasos'], epocas[-1]['pasos']
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 4.3))
    for ax in (a, b):
        ax.axvspan(inicio, fin + 110, color='#eef3f9', zorder=0)
        ax.axvline(inicio, color='#777', lw=0.9, ls=':')
        ax.set_xlim(min(x_eval) - 200, fin + 110); ax.set_xlabel('Pasos de entrenamiento'); ax.grid(color='#e6e6e6', lw=0.6)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f'{int(v):,}'))
    a.plot([int(r['pasos_totales']) for r in pasos], [float(r['perdida_entrenamiento']) for r in pasos], color=GRIS, lw=1,
           label='Entrenamiento (cada 50 pasos)')
    a.plot([int(r['pasos_totales']) for r in por_epoca], [float(r['perdida_entrenamiento']) for r in por_epoca], color=AZUL,
           marker='o', ms=4, lw=1.8, label='Entrenamiento (media por época)')
    a.plot(x_eval, [r['perdida_test'] for r in puntos], color=NARANJA, marker='s', ms=4.5, lw=1.8,
           label=f'Prueba ({final["imagenes"]:,} imágenes)')
    a.set_ylabel('Pérdida MultiBox'); a.set_ylim(2.55, 3.12)
    a.text(min(x_eval) + 50, 2.60, 'lr = 0.001\n(sin registro de\nentrenamiento)', fontsize=8.5, color='#555', va='bottom')
    a.text(inicio + 80, 2.57, 'lr = 0.0001 (con registro)', fontsize=8.5, color=AZUL, va='bottom')
    a.legend(frameon=False, loc='upper right', fontsize=8.5)
    a.set_title('Pérdida', loc='left', fontweight='bold')
    y_map = [mapa(r) for r in puntos]
    b.plot(x_eval, y_map, color='#1b7f5a', marker='o', ms=5, lw=1.8)
    for xv, yv in zip(x_eval, y_map):
        b.annotate(f'{yv:.1f}', (xv, yv), textcoords='offset points', xytext=(-2, 8), ha='center', fontsize=8.5, color='#1b7f5a')
    b.set_ylabel('mAP (%) en VOC2007 test'); b.set_ylim(min(y_map) - 0.9, max(y_map) + 0.9)
    b.text(inicio + 80, min(y_map) - 0.75, 'lr = 0.0001', fontsize=8.5, color=AZUL, va='bottom')
    b.text(min(x_eval) + 50, min(y_map) - 0.75, 'lr = 0.001', fontsize=8.5, color='#555', va='bottom')
    b.set_title('mAP por checkpoint', loc='left', fontweight='bold')
    fig.savefig(FIG / 'fig2_entrenamiento.png'); plt.close(fig)


def curvas_pr():
    elegidas = [('cat', '#1b7f5a'), ('car', AZUL), ('person', '#6b4fa3'), ('chair', NARANJA), ('bottle', ROJO)]
    fig, ax = plt.subplots(figsize=(6.6, 5))
    for c, color in elegidas:
        cur = std['curvas_PR'][c]
        ax.plot(cur['recall'], cur['precision'], color=color, lw=1.8,
                label=f'{c} (AP {100 * std["AP_por_clase"][c]:.1f})')
    ax.set_xlabel('Recall'); ax.set_ylabel('Precisión'); ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    ax.grid(color='#e6e6e6', lw=0.6); ax.legend(frameon=False, loc='lower left')
    ax.set_title('Curvas precisión-recall, checkpoint de 24,000 pasos', loc='left', fontweight='bold')
    fig.savefig(FIG / 'fig4_curvas_pr.png'); plt.close(fig)


def umbral():
    filas = std['por_umbral_de_confianza']
    x = [f['umbral'] for f in filas]
    fig, ax = plt.subplots(figsize=(6.6, 4.4))
    for clave, nombre, color in [('precision', 'Precisión', AZUL), ('recall', 'Recall', NARANJA), ('F1', 'F1', TINTA)]:
        yv = [f[clave] for f in filas]
        ax.plot(x, yv, marker='o', ms=4, color=color, lw=1.8, ls='--' if clave == 'F1' else '-')
        ax.text(x[-1] + 0.015, yv[-1], nombre, color=color, va='center', fontsize=9)
    mejor = max(filas, key=lambda f: f['F1'])
    ax.annotate(f'F1 máximo {mejor["F1"]:.2f}\nen umbral {mejor["umbral"]}', (mejor['umbral'], mejor['F1']),
                (mejor['umbral'] - 0.02, mejor['F1'] - 0.27), fontsize=8.5, ha='center',
                arrowprops=dict(arrowstyle='-', color='#777777', lw=0.8))
    ax.set_xlabel('Confianza mínima'); ax.set_xlim(0.05, 1.02); ax.set_ylim(0, 1.02)
    ax.grid(color='#e6e6e6', lw=0.6)
    ax.set_title('Efecto del umbral de confianza (NMS 0.45)', loc='left', fontweight='bold')
    fig.savefig(FIG / 'fig6_umbral_confianza.png'); plt.close(fig)


def ejemplos(umbral_conf=0.4):
    archivos = sorted(glob.glob(str(CACHE / 'bloque_*.pt')))
    if not archivos:
        print(f'Sin caché de detecciones en {CACHE}: se omite la figura de ejemplos.')
        return
    rutas, objetos = E.cargar_test()
    bloques = [torch.load(p, weights_only=False) for p in archivos]
    dets = [d for b in bloques for d in b['dets'][0.45]]
    resumen = []
    for i, ((cajas, clases, punt), obj) in enumerate(zip(dets, objetos)):
        m = punt >= umbral_conf
        cajas, clases, punt = cajas[m], clases[m], punt[m]
        gt = np.array(obj['boxes']).reshape(-1, 4); gl = np.array(obj['labels']); gd = np.array(obj['difficulties'])
        usado = np.zeros(len(gt), dtype=bool); estado = []
        for d in np.argsort(-punt):
            cand = np.where(gl == clases[d])[0]
            ok = False
            if len(cand):
                ious = E.iou_una_a_muchas(cajas[d], gt[cand]); j = int(ious.argmax())
                if ious[j] > 0.5 and not usado[cand[j]]:
                    usado[cand[j]] = True; ok = True
            estado.append((d, ok))
        fn = int(((~usado) & (gd == 0)).sum()); fp = sum(1 for _, ok in estado if not ok); tp = sum(1 for _, ok in estado if ok)
        area_min = float(((gt[:, 2] - gt[:, 0]) * (gt[:, 3] - gt[:, 1])).min())
        resumen.append(dict(i=i, tp=tp, fp=fp, fn=fn, n=len(gt), clases=len(set(gl.tolist())), dificiles=int(gd.sum()),
                            area_min=area_min, cajas=cajas, etiquetas=clases, punt=punt, estado=dict(estado), usado=usado))
    aciertos = sorted([r for r in resumen if r['fp'] == 0 and r['fn'] == 0 and r['dificiles'] == 0 and 3 <= r['n'] <= 6 and r['clases'] >= 2],
                      key=lambda r: (-r['clases'], -r['n'], r['i']))[:3]
    fallos = [sorted([r for r in resumen if r['fn'] >= 3 and r['fp'] == 0 and r['n'] <= 8 and r['dificiles'] == 0], key=lambda r: (r['area_min'], r['i']))[0],
              sorted([r for r in resumen if r['fp'] >= 2 and r['fn'] == 0 and r['n'] <= 4], key=lambda r: (-r['fp'], r['i']))[0],
              sorted([r for r in resumen if r['fn'] >= 2 and r['tp'] >= 2 and r['fp'] >= 1 and r['n'] <= 8 and r['dificiles'] == 0], key=lambda r: (-r['clases'], r['i']))[0]]
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 7.6))
    for fila, (grupo, titulo) in enumerate([(aciertos, 'Acierto'), (fallos, 'Fallo')]):
        for col, r in enumerate(grupo):
            ax = axes[fila, col]
            im = Image.open(rutas[r['i']]).convert('RGB'); w, h = im.size
            ax.imshow(im); ax.axis('off')
            obj = objetos[r['i']]
            gt = np.array(obj['boxes']).reshape(-1, 4) * [w, h, w, h]
            for j, (g, lab, dif) in enumerate(zip(gt, obj['labels'], obj['difficulties'])):
                if not r['usado'][j] and not dif:
                    ax.add_patch(Rectangle(g[:2], g[2] - g[0], g[3] - g[1], fill=False, ec=ROJO, lw=1.8, ls='--'))
                    ax.text(g[0] + 2, g[3] - 3, E.rev_label_map[lab], color='white', fontsize=7,
                            bbox=dict(fc=ROJO, ec='none', pad=1), va='bottom')
            for d in range(len(r['punt'])):
                b = r['cajas'][d] * [w, h, w, h]; color = AZUL if r['estado'][d] else NARANJA
                ax.add_patch(Rectangle(b[:2], b[2] - b[0], b[3] - b[1], fill=False, ec=color, lw=2))
                ax.text(b[0] + 2, b[1] + 2, f'{E.rev_label_map[int(r["etiquetas"][d])]} {r["punt"][d]:.0%}', color='white',
                        fontsize=7, va='top', bbox=dict(fc=color, ec='none', pad=1))
            pl = lambda n, s, p: f'{n} {s if n == 1 else p}'
            ax.set_title(f'{titulo}: {pl(r["tp"], "correcta", "correctas")}, {pl(r["fp"], "falsa", "falsas")}, '
                         f'{pl(r["fn"], "no detectada", "no detectadas")}', fontsize=9.5, loc='left')
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([], [], color=AZUL, lw=2, label='Detección correcta'),
                        Line2D([], [], color=NARANJA, lw=2, label='Detección falsa'),
                        Line2D([], [], color=ROJO, lw=1.8, ls='--', label='Objeto real no detectado')],
               loc='lower center', ncol=3, frameon=False, fontsize=10)
    fig.subplots_adjust(wspace=0.04, hspace=0.12, bottom=0.06)
    fig.savefig(FIG / 'fig5_ejemplos.png'); plt.close(fig)
    json.dump({'umbral': umbral_conf, 'aciertos': [str(rutas[r['i']].name) for r in aciertos],
               'fallos': [str(rutas[r['i']].name) for r in fallos]}, open(RES / 'ejemplos_usados.json', 'w'))


if __name__ == '__main__':
    arquitectura(); entrenamiento(); ap_por_clase(); curvas_pr(); umbral(); ejemplos()
    print('Figuras en', FIG)
