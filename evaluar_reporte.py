"""Evaluación reanudable del SSD300 para el reporte.

Evalúa uno o varios checkpoints sobre VOC2007 test y guarda en `resultados_reporte/`:
mAP y AP por clase (métrica VOC07 de 11 puntos, igual que eval.py y el paper),
curvas precisión-recall, precisión/recall/F1 por umbral de confianza, efecto del
solapamiento de NMS, pérdida MultiBox en test y tiempo de inferencia.

Uso (desde la raíz del proyecto):
    uv run python evaluar_reporte.py                     # ambos checkpoints, dispositivo auto
    uv run python evaluar_reporte.py --device mps --batch 32

No modifica checkpoints ni datos. Si se interrumpe, al relanzarlo continúa donde quedó.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms.functional as FT
from PIL import Image
from torchvision.ops import batched_nms

RAIZ = Path(__file__).resolve().parent
sys.path.insert(0, str(RAIZ))
from model import MultiBoxLoss  # noqa: E402  (también hace importable SSD300 para torch.load)
from utils import cxcy_to_xy, gcxgcy_to_cxcy, label_map, rev_label_map  # noqa: E402

MIN_SCORE, TOP_K = 0.01, 200           # valores obligatorios para comparar con el paper
SOLAPAMIENTOS = (0.30, 0.45, 0.60)     # 0.45 es el estándar; los otros dos son el experimento de NMS
UMBRALES_CONF = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
MEDIA, DESV = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def ruta_local(ruta_json):
    """Los JSON guardan rutas absolutas de la máquina donde se generaron; se reubican al proyecto."""
    partes = Path(ruta_json).parts
    return RAIZ.joinpath(*partes[partes.index('data'):])


def cargar_test(limite=None):
    imagenes = json.load(open(RAIZ / 'TEST_images.json'))
    objetos = json.load(open(RAIZ / 'TEST_objects.json'))
    assert len(imagenes) == len(objetos)
    if limite:
        imagenes, objetos = imagenes[:limite], objetos[:limite]
    rutas = [ruta_local(p) for p in imagenes]
    for ruta, obj in zip(rutas, objetos):   # las anotaciones vienen en pixeles; el modelo trabaja en fracciones
        with Image.open(ruta) as im:
            w, h = im.size
        obj['boxes'] = (np.array(obj['boxes'], dtype=np.float64).reshape(-1, 4) / [w, h, w, h]).tolist()
    return rutas, objetos


def preparar(ruta, obj):
    """Misma transformación que el split TEST del tutorial: 300x300, normalización ImageNet, cajas fraccionarias."""
    with Image.open(ruta) as im:
        tensor = FT.normalize(FT.to_tensor(FT.resize(im.convert('RGB'), (300, 300))), MEDIA, DESV)
    return tensor, torch.tensor(obj['boxes'], dtype=torch.float), torch.tensor(obj['labels'], dtype=torch.long)


def decodificar(locs, logits, priors, solapamiento):
    """Cajas finales de una imagen: umbral 0.01, NMS por clase y las 200 mejores (igual que SSD300.detect_objects)."""
    cajas = cxcy_to_xy(gcxgcy_to_cxcy(locs, priors))
    puntajes = logits.softmax(dim=-1)[:, 1:]
    idx, clases = (puntajes > MIN_SCORE).nonzero(as_tuple=True)
    cajas, puntajes, clases = cajas[idx], puntajes[idx, clases], clases + 1
    quedan = batched_nms(cajas, puntajes, clases, solapamiento)[:TOP_K]
    return cajas[quedan].numpy(), clases[quedan].numpy(), puntajes[quedan].numpy()


def inferir(ruta_ckpt, dispositivo, rutas, objetos, dir_cache, lote, tam_bloque, limite_t, t0):
    """Pasa el conjunto de prueba por el modelo en bloques guardados a disco. Devuelve True si terminó."""
    n_bloques = (len(rutas) + tam_bloque - 1) // tam_bloque
    faltan = [b for b in range(n_bloques) if not (dir_cache / f'bloque_{b:04d}.pt').exists()]
    if not faltan:
        return True
    ckpt = torch.load(ruta_ckpt, map_location='cpu', weights_only=False)
    modelo = ckpt['model'].to(dispositivo).eval()
    priors = modelo.priors_cxcy.detach().cpu()
    modelo.priors_cxcy = modelo.priors_cxcy.to(dispositivo)
    criterio = MultiBoxLoss(priors_cxcy=priors)
    json.dump({'epoca': ckpt.get('epoch', -1) + 1, 'pasos': ckpt.get('steps')}, open(dir_cache / 'meta.json', 'w'))
    for b in faltan:
        if limite_t and time.time() - t0 > limite_t:
            return False
        ini, fin = b * tam_bloque, min((b + 1) * tam_bloque, len(rutas))
        dets = {s: [] for s in SOLAPAMIENTOS}
        perdida, t_red = 0.0, 0.0
        for i in range(ini, fin, lote):
            datos = [preparar(rutas[j], objetos[j]) for j in range(i, min(i + lote, fin))]
            imgs = torch.stack([d[0] for d in datos]).to(dispositivo)
            with torch.inference_mode():
                t = time.perf_counter()
                locs, logits = modelo(imgs)
                locs, logits = locs.cpu(), logits.cpu()   # .cpu() también sincroniza MPS/CUDA para medir bien
                t_red += time.perf_counter() - t
                perdida += criterio(locs, logits, [d[1] for d in datos], [d[2] for d in datos]).item() * len(datos)
                for k in range(len(datos)):
                    for s in SOLAPAMIENTOS:
                        dets[s].append(decodificar(locs[k], logits[k], priors, s))
        torch.save({'dets': dets, 'perdida_suma': perdida, 't_red': t_red, 'n': fin - ini, 'lote': lote,
                    'dispositivo': str(dispositivo)}, dir_cache / f'bloque_{b:04d}.pt')
        print(f'  {ruta_ckpt.name}: {fin}/{len(rutas)} imágenes ({(fin - ini) / max(t_red, 1e-9):.1f} img/s en la red)',
              flush=True)
    return True


def iou_una_a_muchas(caja, cajas):
    x1, y1 = np.maximum(caja[0], cajas[:, 0]), np.maximum(caja[1], cajas[:, 1])
    x2, y2 = np.minimum(caja[2], cajas[:, 2]), np.minimum(caja[3], cajas[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = (caja[2] - caja[0]) * (caja[3] - caja[1])
    areas = (cajas[:, 2] - cajas[:, 0]) * (cajas[:, 3] - cajas[:, 1])
    return inter / (area + areas - inter)


def metricas(dets, objetos, detalle):
    """AP por clase y mAP con el mismo criterio que utils.calculate_mAP (IoU > 0.5, 11 puntos, difíciles ignorados)."""
    verdad = []
    for obj in objetos:
        verdad.append((np.array(obj['boxes'], dtype=np.float64).reshape(-1, 4), np.array(obj['labels']),
                       np.array(obj['difficulties'])))
    aps, curvas, por_clase = {}, {}, {}
    tp_total = {t: 0 for t in UMBRALES_CONF}
    fp_total = {t: 0 for t in UMBRALES_CONF}
    faciles_total = 0
    for c in range(1, len(label_map)):
        nombre = rev_label_map[c]
        gt, n_faciles = {}, 0
        for i, (cajas, etiquetas, dificiles) in enumerate(verdad):
            m = etiquetas == c
            if m.any():
                gt[i] = (cajas[m], dificiles[m], np.zeros(m.sum(), dtype=bool))
                n_faciles += int((dificiles[m] == 0).sum())
        faciles_total += n_faciles
        img_ids, cajas_d, punt_d = [], [], []
        for i, (cajas, clases, puntajes) in enumerate(dets):
            m = clases == c
            if m.any():
                img_ids.append(np.full(m.sum(), i)); cajas_d.append(cajas[m]); punt_d.append(puntajes[m])
        if not punt_d:
            aps[nombre] = 0.0
            continue
        img_ids, cajas_d, punt_d = np.concatenate(img_ids), np.concatenate(cajas_d), np.concatenate(punt_d)
        orden = np.argsort(-punt_d, kind='stable')
        img_ids, cajas_d, punt_d = img_ids[orden], cajas_d[orden], punt_d[orden]
        tp, fp = np.zeros(len(punt_d)), np.zeros(len(punt_d))
        for d in range(len(punt_d)):
            g = gt.get(int(img_ids[d]))
            if g is None:
                fp[d] = 1
                continue
            ious = iou_una_a_muchas(cajas_d[d], g[0])
            j = int(ious.argmax())
            if ious[j] > 0.5:
                if g[1][j] == 0:          # una coincidencia con un objeto "difícil" no cuenta ni a favor ni en contra
                    if not g[2][j]:
                        tp[d] = 1
                        g[2][j] = True
                    else:
                        fp[d] = 1
            else:
                fp[d] = 1
        ctp, cfp = np.cumsum(tp), np.cumsum(fp)
        precision, recall = ctp / (ctp + cfp + 1e-10), ctp / max(n_faciles, 1)
        # tolerancia: 3/5 debe contar como recall >= 0.6 aunque el flotante quede un pelo abajo
        aps[nombre] = float(np.mean([precision[recall >= t - 1e-9].max() if (recall >= t - 1e-9).any() else 0.0
                                     for t in np.linspace(0, 1, 11)]))
        if detalle:
            # un punto por cada objeto recuperado (donde el recall cambia), reducido a ~300 puntos parejos en recall
            idx = np.flatnonzero(tp == 1)
            idx = idx[np.unique(np.linspace(0, len(idx) - 1, min(len(idx), 300)).astype(int))] if len(idx) else idx
            curvas[nombre] = {'recall': recall[idx].round(4).tolist(), 'precision': precision[idx].round(4).tolist()}
            por_clase[nombre] = {'objetos': n_faciles}
            for t in UMBRALES_CONF:
                k = int((punt_d >= t).sum())
                tp_total[t] += int(ctp[k - 1]) if k else 0
                fp_total[t] += int(cfp[k - 1]) if k else 0
    salida = {'mAP': float(np.mean(list(aps.values()))), 'AP_por_clase': aps}
    if detalle:
        salida['curvas_PR'] = curvas
        salida['objetos_por_clase'] = {k: v['objetos'] for k, v in por_clase.items()}
        salida['por_umbral_de_confianza'] = []
        for t in UMBRALES_CONF:
            p = tp_total[t] / max(tp_total[t] + fp_total[t], 1)
            r = tp_total[t] / max(faciles_total, 1)
            salida['por_umbral_de_confianza'].append({'umbral': t, 'precision': p, 'recall': r,
                                                      'F1': 2 * p * r / max(p + r, 1e-10),
                                                      'detecciones': tp_total[t] + fp_total[t]})
    return salida


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--checkpoints', nargs='+', default=['saved_models/checkpoint_ssd300.pth.tar', 'checkpoint_ssd300.pth.tar'])
    ap.add_argument('--salida', default='resultados_reporte')
    ap.add_argument('--device', default='auto', choices=['auto', 'cpu', 'mps', 'cuda'])
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--bloque', type=int, default=64, help='imágenes por bloque guardado')
    ap.add_argument('--limite', type=int, default=None, help='usar solo las primeras N imágenes (prueba rápida)')
    ap.add_argument('--max-segundos', type=float, default=None, help='detenerse tras este tiempo; relanzar para continuar')
    a = ap.parse_args()
    t0 = time.time()
    nombre = a.device
    if nombre == 'auto':
        nombre = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    dispositivo = torch.device(nombre)
    rutas, objetos = cargar_test(a.limite)
    salida = RAIZ / a.salida
    completo = True
    for ck in a.checkpoints:
        ruta_ckpt = (RAIZ / ck).resolve()
        etiqueta = '_'.join(Path(ck).with_suffix('').with_suffix('').parts).replace('.', '')
        sufijo = f'_primeras{a.limite}' if a.limite else ''
        dir_cache = salida / 'cache' / (etiqueta + sufijo)
        dir_cache.mkdir(parents=True, exist_ok=True)
        if not inferir(ruta_ckpt, dispositivo, rutas, objetos, dir_cache, a.batch, a.bloque, a.max_segundos, t0):
            completo = False
            print(f'PENDIENTE: {ck} quedó a medias; vuelve a lanzar el mismo comando para continuar.')
            break
        bloques = [torch.load(p, weights_only=False) for p in sorted(dir_cache.glob('bloque_*.pt'))]
        n = sum(b['n'] for b in bloques)
        res = json.load(open(dir_cache / 'meta.json'))
        res.update({'checkpoint': ck, 'imagenes': n, 'dispositivo': bloques[0]['dispositivo'], 'lote': bloques[0]['lote'],
                    'perdida_test': sum(b['perdida_suma'] for b in bloques) / n,
                    'ms_por_imagen_red': 1000 * sum(b['t_red'] for b in bloques) / n,
                    'min_score': MIN_SCORE, 'top_k': TOP_K, 'por_solapamiento_nms': {}})
        for s in SOLAPAMIENTOS:
            dets = [d for b in bloques for d in b['dets'][s]]
            res['por_solapamiento_nms'][f'{s:.2f}'] = metricas(dets, objetos, detalle=(s == 0.45))
        destino = salida / f'metricas_{etiqueta}{sufijo}.json'
        json.dump(res, open(destino, 'w'), indent=1)
        std = res['por_solapamiento_nms']['0.45']
        print(f"LISTO {ck}: época {res['epoca']}, pasos {res['pasos']}, mAP {100 * std['mAP']:.2f}, "
              f"pérdida test {res['perdida_test']:.4f}, {res['ms_por_imagen_red']:.0f} ms/img -> {destino.name}")
    sys.exit(0 if completo else 3)


if __name__ == '__main__':
    main()
