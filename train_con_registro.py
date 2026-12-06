"""Continúa el entrenamiento del SSD300 desde un checkpoint, AHORA CON REGISTRO, y con el learning rate decaído.

Qué hace distinto a train.py:
  * guarda la pérdida de entrenamiento cada 50 pasos y la pérdida en prueba cada época (CSV);
  * guarda un checkpoint por época en una carpeta aparte (no sobrescribe checkpoint_ssd300.pth.tar);
  * usa lr = 1e-4, la fase de decaimiento que el entrenamiento original nunca alcanzó;
  * si se corta (apagón, suspensión), al relanzarlo continúa desde la última época guardada.

Uso en Mac (desde la raíz del proyecto; caffeinate evita que la Mac se duerma):
    caffeinate -i uv run python train_con_registro.py
Prueba rápida de que todo funciona (unos segundos):
    uv run python train_con_registro.py --prueba-pasos 5
"""
import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

RAIZ = Path(__file__).resolve().parent
sys.path.insert(0, str(RAIZ))
from model import MultiBoxLoss  # noqa: E402
from utils import transform  # noqa: E402

MOMENTUM, WEIGHT_DECAY = 0.9, 5e-4   # los mismos del entrenamiento original


class VOC(Dataset):
    """Igual que PascalVOCDataset, pero reubica las rutas de los JSON a esta máquina."""

    def __init__(self, split, indices=None):
        self.split = split
        imagenes = json.load(open(RAIZ / f'{split}_images.json'))
        self.objetos = json.load(open(RAIZ / f'{split}_objects.json'))
        self.rutas = []
        for p in imagenes:
            partes = Path(p).parts
            self.rutas.append(str(RAIZ.joinpath(*partes[partes.index('data'):])))
        self.indices = list(indices) if indices is not None else list(range(len(self.rutas)))

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, k):
        i = self.indices[k]
        imagen = Image.open(self.rutas[i]).convert('RGB')
        o = self.objetos[i]
        imagen, cajas, etiquetas, _ = transform(imagen, torch.FloatTensor(o['boxes']), torch.LongTensor(o['labels']),
                                                torch.ByteTensor(o['difficulties']), split=self.split)
        return imagen, cajas, etiquetas


def juntar(lote):
    return torch.stack([b[0] for b in lote]), [b[1] for b in lote], [b[2] for b in lote]


def perdida_en_prueba(modelo, criterio, cargador, dispositivo):
    modelo.eval()
    suma, n = 0.0, 0
    with torch.no_grad():
        for imgs, cajas, etiquetas in cargador:
            locs, puntajes = modelo(imgs.to(dispositivo))
            p = criterio(locs.float(), puntajes.float(), [c.to(dispositivo) for c in cajas], [e.to(dispositivo) for e in etiquetas])
            suma += p.item() * imgs.size(0)
            n += imgs.size(0)
    modelo.train()
    return suma / n


def agregar_fila(ruta, encabezado, fila):
    nuevo = not ruta.exists() or ruta.stat().st_size == 0
    with open(ruta, 'a', newline='') as f:
        w = csv.writer(f)
        if nuevo:
            w.writerow(encabezado)
        w.writerow(fila)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--checkpoint', default='checkpoint_ssd300.pth.tar', help='punto de partida')
    ap.add_argument('--epocas', type=int, default=5)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--workers', type=int, default=None, help='procesos que preparan imágenes (por defecto, núcleos - 2)')
    ap.add_argument('--device', default='auto', choices=['auto', 'cpu', 'mps', 'cuda'])
    ap.add_argument('--val-imagenes', type=int, default=1000, help='imágenes de prueba para la pérdida de validación')
    ap.add_argument('--salida', default='resultados_reporte/entrenamiento')
    ap.add_argument('--amp', action='store_true', help='precisión mixta float16 (experimental en MPS; más rápido si funciona)')
    ap.add_argument('--prueba-pasos', type=int, default=None, help='solo N pasos, para verificar que todo corre')
    a = ap.parse_args()

    nombre = a.device
    if nombre == 'auto':
        nombre = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    dispositivo = torch.device(nombre)
    if dispositivo.type == 'cuda':
        torch.backends.cudnn.benchmark = True      # entrada de tamaño fijo: cuDNN elige el algoritmo más rápido
    workers = a.workers if a.workers is not None else max(2, min(10, (os.cpu_count() or 4) - 2))
    salida = RAIZ / a.salida / ('prueba' if a.prueba_pasos else '')
    salida.mkdir(parents=True, exist_ok=True)

    # ¿Hay épocas ya guardadas de una corrida anterior? Entonces se continúa desde la última.
    previos = [] if a.prueba_pasos else sorted(salida.glob('checkpoint_epoca_*.pth.tar'))
    origen = previos[-1] if previos else RAIZ / a.checkpoint
    ckpt = torch.load(origen, map_location='cpu', weights_only=False)
    modelo = ckpt['model'].to(dispositivo)
    modelo.priors_cxcy = modelo.priors_cxcy.to(dispositivo)
    pasos = ckpt.get('steps') or 0
    hechas = len(previos)                                   # épocas de ESTA continuación ya completadas
    epoca_inicial = ckpt.get('epoch', -1) - hechas          # contador de épocas del checkpoint de partida original
    print(f'Dispositivo: {dispositivo} | workers: {workers} | lote: {a.batch} | lr: {a.lr} | amp: {a.amp}')
    print(f'Partiendo de {origen.name} ({pasos} pasos). Épocas de continuación hechas: {hechas} de {a.epocas}.')

    # Optimizador nuevo con la misma receta (sesgos al doble de lr, como el original) y el lr decaído.
    sesgos = [p for n, p in modelo.named_parameters() if p.requires_grad and n.endswith('.bias')]
    resto = [p for n, p in modelo.named_parameters() if p.requires_grad and not n.endswith('.bias')]
    optimizador = torch.optim.SGD([{'params': sesgos, 'lr': 2 * a.lr}, {'params': resto}], lr=a.lr,
                                  momentum=MOMENTUM, weight_decay=WEIGHT_DECAY)
    criterio = MultiBoxLoss(priors_cxcy=modelo.priors_cxcy).to(dispositivo)

    entren = VOC('TRAIN')
    n_test = len(json.load(open(RAIZ / 'TEST_images.json')))
    n_val = min(a.val_imagenes, n_test) if not a.prueba_pasos else 16
    val = VOC('TEST', indices=range(0, n_test, max(1, n_test // n_val)))   # repartidas en todo el conjunto, siempre las mismas
    opciones = dict(num_workers=workers, collate_fn=juntar, persistent_workers=workers > 0,
                    pin_memory=dispositivo.type == 'cuda')
    c_entren = DataLoader(entren, batch_size=a.batch, shuffle=True, drop_last=False, **opciones)
    c_val = DataLoader(val, batch_size=a.batch, shuffle=False, **opciones)
    pasos_por_epoca = len(c_entren)

    f_pasos, f_epocas = salida / 'registro_pasos.csv', salida / 'registro_epocas.csv'
    if a.prueba_pasos:
        for f in (f_pasos, f_epocas):
            f.write_text('')            # la prueba siempre empieza con registros vacíos
    if hechas == 0 and (a.prueba_pasos or not f_epocas.exists()):
        base = perdida_en_prueba(modelo, criterio, c_val, dispositivo)
        agregar_fila(f_epocas, ['epoca_continuacion', 'pasos_totales', 'lr', 'perdida_entrenamiento', 'perdida_prueba', 'minutos'],
                     [0, pasos, a.lr, '', f'{base:.5f}', 0])
        print(f'Pérdida en prueba antes de continuar ({len(val)} imágenes): {base:.4f}')

    modelo.train()
    for ep in range(hechas + 1, a.epocas + 1):
        t_epoca = time.time()
        acum = torch.zeros((), device=dispositivo)      # se acumula en el dispositivo para no frenar la GPU en cada paso
        acum_epoca, n_epoca, t_tramo = 0.0, 0, time.time()
        for i, (imgs, cajas, etiquetas) in enumerate(c_entren, 1):
            imgs = imgs.to(dispositivo)
            cajas = [c.to(dispositivo) for c in cajas]
            etiquetas = [e.to(dispositivo) for e in etiquetas]
            with torch.autocast(device_type=dispositivo.type, dtype=torch.float16, enabled=a.amp):
                locs, puntajes = modelo(imgs)
            perdida = criterio(locs.float(), puntajes.float(), cajas, etiquetas)   # la pérdida siempre en float32
            optimizador.zero_grad(set_to_none=True)
            perdida.backward()
            optimizador.step()
            acum += perdida.detach()
            pasos += 1
            if i % 50 == 0 or i == pasos_por_epoca or (a.prueba_pasos and i == a.prueba_pasos):
                tramo = 50 if i % 50 == 0 else (i % 50 or 50)
                media = acum.item() / tramo
                if media != media:
                    sys.exit('La pérdida dio NaN. Si usaste --amp, vuelve a lanzar sin esa opción.')
                acum_epoca += media * tramo; n_epoca += tramo
                seg = time.time() - t_tramo
                agregar_fila(f_pasos, ['pasos_totales', 'epoca_continuacion', 'paso_en_epoca', 'lr', 'perdida_entrenamiento', 'pasos_por_segundo'],
                             [pasos, ep, i, a.lr, f'{media:.5f}', f'{tramo / seg:.3f}'])
                faltan = (pasos_por_epoca - i) + (a.epocas - ep) * pasos_por_epoca
                print(f'época {ep}/{a.epocas} paso {i}/{pasos_por_epoca} | pérdida {media:.4f} | {tramo / seg:.2f} pasos/s | '
                      f'faltan ~{faltan * seg / tramo / 60:.0f} min de entrenamiento', flush=True)
                acum.zero_(); t_tramo = time.time()
            if a.prueba_pasos and i >= a.prueba_pasos:
                break
        p_val = perdida_en_prueba(modelo, criterio, c_val, dispositivo)
        minutos = (time.time() - t_epoca) / 60
        destino = salida / f'checkpoint_epoca_{ep:02d}.pth.tar'
        torch.save({'epoch': epoca_inicial + ep, 'model': modelo, 'optimizer': optimizador, 'steps': pasos}, destino)
        agregar_fila(f_epocas, ['epoca_continuacion', 'pasos_totales', 'lr', 'perdida_entrenamiento', 'perdida_prueba', 'minutos'],
                     [ep, pasos, a.lr, f'{acum_epoca / max(n_epoca, 1):.5f}', f'{p_val:.5f}', f'{minutos:.1f}'])
        print(f'== Época {ep} lista en {minutos:.1f} min | pérdida entrenamiento {acum_epoca / max(n_epoca, 1):.4f} | '
              f'pérdida prueba {p_val:.4f} | guardado {destino.name}', flush=True)
        if a.prueba_pasos:
            print('PRUEBA OK: el entrenamiento, el registro y el guardado funcionan.')
            return
    print(f'TERMINADO. Registros y checkpoints en {salida}')


if __name__ == '__main__':
    main()
