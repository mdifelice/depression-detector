from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.font_manager as fm
import numpy as np
from PIL import Image
import textwrap

NAVY = '#16172c'
BLUE = '#1861fc'
LIGHT = '#f5f7fb'
WHITE = '#ffffff'
GRAY = '#5a6275'

FONT_DIR = 'docs/assets'
REG = f'{FONT_DIR}/Manrope-Regular.ttf'
MED = f'{FONT_DIR}/Manrope-Medium.ttf'
SEMIB = f'{FONT_DIR}/Manrope-SemiBold.ttf'
BOLD = f'{FONT_DIR}/Manrope-Bold.ttf'

logo_src = Image.open('docs/assets/gemis-logo-web.png').convert('RGBA')
# Make white version cleanly
arr = np.array(logo_src).copy()
mask = arr[:, :, 3] > 20
arr[mask, 0:3] = 255
logo_white = Image.fromarray(arr)

PRODUCT_SHORT = 'Sistema de apoyo a la decisión clínica para el diagnóstico de depresión'


def crop_white(img, pad=8):
    a = np.array(img.convert('RGB'))
    nw = np.any(a < 250, axis=2)
    rows = np.where(nw.any(axis=1))[0]
    cols = np.where(nw.any(axis=0))[0]
    if len(rows) == 0:
        return img
    return img.crop((
        max(0, cols[0] - pad),
        max(0, rows[0] - pad),
        min(img.size[0], cols[-1] + pad),
        min(img.size[1], rows[-1] + pad),
    ))


# Real charts from the actual system (cropped to remove excess whitespace)
shap_img = crop_white(Image.open('data/3c376b2f-3522-4e3e-8c75-4aef366fad4f/charts/shap_beeswarm.png').convert('RGB'))
roc_img = crop_white(Image.open('data/3c376b2f-3522-4e3e-8c75-4aef366fad4f/charts/ExtraTreesClassifier_roc.png').convert('RGB'))


def fp(size, weight='regular', italic=False):
    fname = REG
    if weight == 'bold':
        fname = BOLD
    elif weight == 'semibold':
        fname = SEMIB
    elif weight == 'medium':
        fname = MED
    return fm.FontProperties(fname=fname, size=size, style='italic' if italic else 'normal')


def tx(fig, x, y, text, size=10, weight='regular', italic=False, color=NAVY, ha='left', va='top', linespacing=1.5):
    fig.text(x, y, text, ha=ha, va=va, fontproperties=fp(size, weight, italic), color=color, linespacing=linespacing)


def add_logo(fig, img, x, y, width, anchor='left_center'):
    """Place logo using an axes for crisp rendering. width is fraction of figure width."""
    fig_w = fig.get_figwidth()
    fig_h = fig.get_figheight()
    aspect = img.size[0] / img.size[1]
    w = width
    h = w / aspect * (fig_w / fig_h)
    if anchor == 'left_center':
        ax = fig.add_axes([x, y - h/2, w, h], zorder=10)
    else:
        ax = fig.add_axes([x - w/2, y - h/2, w, h], zorder=10)
    ax.imshow(np.array(img), interpolation='lanczos')
    ax.axis('off')
    ax.set_aspect('equal')


def add_image_contained(fig, img, box_x, box_y, box_w, box_h, pad=0.01):
    """Place image inside box, preserving aspect ratio, centered, clipped."""
    # inner area
    ix = box_x + pad
    iy = box_y + pad
    iw = box_w - 2*pad
    ih = box_h - 2*pad
    fig_w = fig.get_figwidth()
    fig_h = fig.get_figheight()
    # compute size that fits
    img_aspect = img.size[0] / img.size[1]
    box_aspect = (iw * fig_w) / (ih * fig_h)
    if img_aspect > box_aspect:
        # width-limited
        dw = iw
        dh = iw * fig_w / img_aspect / fig_h
    else:
        dh = ih
        dw = ih * fig_h * img_aspect / fig_w
    dx = ix + (iw - dw) / 2
    dy = iy + (ih - dh) / 2
    ax = fig.add_axes([dx, dy, dw, dh], zorder=5)
    ax.imshow(np.array(img), interpolation='lanczos', aspect='auto')
    ax.axis('off')
    ax.set_xlim(0, img.size[0])
    ax.set_ylim(img.size[1], 0)


def footer(fig, page, total):
    fig.text(0.5, 0.03, f'GEMIS · {PRODUCT_SHORT} · Página {page}/{total}', ha='center', va='bottom',
             fontproperties=fp(6.8), color='#8a90a0')
    fig.add_artist(plt.Line2D([0.07,0.93],[0.05,0.05], transform=fig.transFigure, color='#d9deea', linewidth=0.8))


def rounded(fig, xy, w, h, color, ec=None, lw=1, zorder=1):
    fig.patches.append(mpatches.FancyBboxPatch(xy, w, h, boxstyle="round,pad=0.008,rounding_size=0.015",
                    transform=fig.transFigure, facecolor=color, edgecolor=ec or color, linewidth=lw, zorder=zorder))


def wrap(text, width):
    return '\n'.join(textwrap.wrap(text, width=width))


with PdfPages('docs/depression-detector-brochure-es.pdf') as pdf:
    # PAGE 1
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.patch.set_facecolor(WHITE)

    banner_bottom = 0.77
    fig.patches.append(mpatches.Rectangle((0, banner_bottom), 1, 1-banner_bottom, transform=fig.transFigure, color=NAVY, zorder=0))
    fig.patches.append(mpatches.Rectangle((0, banner_bottom-0.012), 1, 0.012, transform=fig.transFigure, color=BLUE, zorder=0))

    # logo - smaller, crisp
    add_logo(fig, logo_white, x=0.07, y=0.935, width=0.3)

    tx(fig, 0.07, 0.865, 'Sistema de apoyo a la decisión clínica\npara el diagnóstico de depresión',
       size=24, weight='bold', color=WHITE, linespacing=1.25)

    # Subtitle outside dark background
    tx(fig, 0.07, 0.735, 'Convierte datos clínicos o de investigación en orientación útil para acompañar la detección\ntemprana de la depresión, con resultados claros y explicables.',
       size=10.5, weight='medium', color='#3a4050', linespacing=1.55)

    rounded(fig, (0.07, 0.64), 0.36, 0.04, '#eaf0ff', ec=BLUE, lw=1)
    tx(fig, 0.25, 0.66, 'Guía para personas usuarias', size=9, weight='semibold', color=BLUE, ha='center', va='center')

    # What is box - compact
    rounded(fig, (0.07, 0.32), 0.86, 0.27, LIGHT, ec='#d9deea', lw=1)
    tx(fig, 0.10, 0.565, '¿Qué es?', size=16, weight='bold', color=NAVY)
    body = (
        "Es una aplicación web para equipos de salud, investigación o gestión que trabajan con datos\n"
        "y quieren aprovecharlos mejor.\n\n"
        "A partir de un conjunto de datos histórico (por ejemplo, encuestas, escalas o registros\n"
        "anonimizados), el sistema analiza qué variables se asociaron con casos de depresión y aprende\n"
        "patrones a partir de esos ejemplos. Luego puede estimar la probabilidad de un caso nuevo y\n"
        "mostrar qué factores influyeron más en esa estimación.\n\n"
        "No reemplaza la evaluación profesional: es un apoyo para organizar la información, priorizar\n"
        "casos y tomar decisiones con más evidencia."
    )
    tx(fig, 0.10, 0.525, body, size=9.3, color='#2f3542', linespacing=1.6)

    fig.patches.append(mpatches.Rectangle((0,0.075),1,0.012, transform=fig.transFigure, color=BLUE, zorder=0))
    footer(fig,1,4)
    pdf.savefig(fig); plt.close(fig)

    # PAGE 2
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.patch.set_facecolor(WHITE)
    fig.patches.append(mpatches.Rectangle((0,0.94),1,0.06, transform=fig.transFigure, color=NAVY))
    fig.patches.append(mpatches.Rectangle((0,0.93),1,0.01, transform=fig.transFigure, color=BLUE))
    tx(fig, 0.07, 0.962, '¿Cómo funciona?', size=21, weight='bold', color=WHITE, va='center')
    tx(fig, 0.07, 0.905, 'El proceso es guiado y no requiere programar. Cada paso deja tus datos listos para el siguiente:', size=9.5, color=GRAY)

    steps = [
        ('1. Subí tu conjunto de datos',
         'Cargás un archivo CSV o Excel. El sistema reconoce las columnas, muestra una vista previa y te permite asignar un nombre y una descripción. Cada conjunto queda guardado de forma privada en tu cuenta.',
         BLUE),
        ('2. Configurá qué querés analizar',
         'Elegís la columna objetivo (lo que querés predecir, por ejemplo un diagnóstico) y marcás qué valores cuentan como caso positivo. También podés indicar columnas a ignorar, valores faltantes y categorías.',
         '#2a7de1'),
        ('3. El sistema aprende con algoritmos de inducción',
         'La aplicación prueba varios algoritmos de inducción: métodos de aprendizaje automático que descubren patrones y reglas a partir de ejemplos históricos. Compara su desempeño con validaciones internas y selecciona el modelo más confiable.',
         '#2e9b6f'),
        ('4. Revisá resultados y comparaciones',
         'Ves tablas y gráficos con métricas claras (aciertos, capacidad de distinguir casos y errores) para cada modelo. Así entendés por qué se recomendó uno y cuál es su rendimiento esperado.',
         '#d18a12'),
        ('5. Predecí casos nuevos y entendé el porqué',
         'Ingresás los datos de un caso nuevo y obtenés una estimación. Además, el sistema muestra una explicación visual de qué variables empujaron el resultado, para que la decisión sea transparente.',
         '#d95f5f'),
    ]

    top = 0.872
    box_h = 0.118
    gap = 0.030
    for i,(title, desc, color) in enumerate(steps):
        y = top - i*(box_h+gap)
        rounded(fig, (0.07, y-box_h), 0.86, box_h, WHITE, ec='#d9deea', lw=1)
        fig.patches.append(mpatches.FancyBboxPatch((0.07, y-box_h), 0.012, box_h, boxstyle="round,pad=0.0,rounding_size=0.008",
                        transform=fig.transFigure, facecolor=color, edgecolor=color, linewidth=0, zorder=2))
        tx(fig, 0.10, y-0.018, title, size=10.5, weight='bold', color=NAVY)
        tx(fig, 0.10, y-0.044, wrap(desc, 98), size=8.8, color='#3a4050', linespacing=1.5)

    # important note (fixed - no overlap)
    note_y = top - 5*(box_h+gap) - 0.005
    rounded(fig, (0.07, note_y-0.060), 0.86, 0.060, '#f0f7f3', ec='#bfe0cf', lw=1)
    tx(fig, 0.10, note_y-0.016, 'Importante:', size=8.8, weight='bold', color='#1f6a4a')
    tx(fig, 0.19, note_y-0.016, 'La herramienta brinda apoyo para el análisis. Los resultados deben ser interpretados', size=8.8, color='#2f5a46')
    tx(fig, 0.10, note_y-0.038, 'por profesionales y nunca reemplazan una evaluación clínica.', size=8.8, color='#2f5a46')
    footer(fig,2,4)
    pdf.savefig(fig); plt.close(fig)

    # PAGE 3
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.patch.set_facecolor(WHITE)
    fig.patches.append(mpatches.Rectangle((0,0.94),1,0.06, transform=fig.transFigure, color=NAVY))
    fig.patches.append(mpatches.Rectangle((0,0.93),1,0.01, transform=fig.transFigure, color=BLUE))
    tx(fig, 0.07, 0.962, '¿Qué obtenés?', size=21, weight='bold', color=WHITE, va='center')

    items = [
        ('Un espacio de trabajo por conjunto de datos', 'Cada carga tiene su propia configuración, entrenamiento y resultados. Podés volver cuando quieras.'),
        ('Comparación transparente de modelos', 'El sistema compara varios algoritmos de inducción y muestra cuál funcionó mejor para tu caso.'),
        ('Un modelo recomendado', 'Se selecciona automáticamente el modelo con mejor equilibrio, usando validaciones sobre los datos.'),
        ('Predicciones para casos nuevos', 'Una pantalla simple para completar datos y recibir una estimación con apoyo visual.'),
        ('Explicaciones comprensibles', 'Gráficos que muestran qué variables pesaron más en la predicción global y en un caso puntual.'),
    ]
    y = 0.895
    for t,d in items:
        r = 0.0042
        fig.patches.append(mpatches.Ellipse((0.092, y-0.010), r*2, r*2*8.27/11.69, transform=fig.transFigure, color=BLUE, zorder=3))
        tx(fig, 0.112, y, t, size=10.2, weight='bold', color=NAVY)
        tx(fig, 0.112, y-0.023, wrap(d, 100), size=8.8, color='#3a4050', linespacing=1.45)
        y -= 0.066

    tx(fig, 0.07, 0.545, 'Ejemplos reales generados por el sistema', size=12, weight='bold', color=NAVY)
    tx(fig, 0.07, 0.525, 'Estas imágenes provienen de un análisis real realizado en la plataforma.', size=8.8, italic=True, color='#6a7282')

    # Chart cards - contained images
    # ROC
    rounded(fig, (0.07, 0.28), 0.38, 0.22, WHITE, ec='#d9deea', lw=1)
    add_image_contained(fig, roc_img, 0.07, 0.275, 0.38, 0.215, pad=0.015)
    tx(fig, 0.26, 0.240, 'Curva ROC de un modelo', size=8.2, weight='semibold', color=NAVY, ha='center', va='top')

    # SHAP
    rounded(fig, (0.48, 0.28), 0.45, 0.22, WHITE, ec='#d9deea', lw=1)
    add_image_contained(fig, shap_img, 0.48, 0.275, 0.45, 0.215, pad=0.015)
    tx(fig, 0.705, 0.240, 'Explicación: impacto de variables', size=8.2, weight='semibold', color=NAVY, ha='center', va='top')

    rounded(fig, (0.07,0.10),0.86,0.115, LIGHT, ec='#d9deea', lw=1)
    tx(fig, 0.10, 0.198, '¿Qué necesitás para usarlo?', size=11.5, weight='bold', color=NAVY)
    need = (
        "• Un archivo CSV o Excel con datos históricos y una columna que indique el resultado a estudiar.\n"
        "• Una cuenta autorizada por el equipo administrador.\n"
        "• Un momento para revisar la configuración: definir la columna objetivo y qué valores son positivos."
    )
    tx(fig, 0.10, 0.172, need, size=8.8, color='#3a4050', linespacing=1.6)
    footer(fig,3,4)
    pdf.savefig(fig); plt.close(fig)

    # PAGE 4
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.patch.set_facecolor(WHITE)
    fig.patches.append(mpatches.Rectangle((0,0.94),1,0.06, transform=fig.transFigure, color=NAVY))
    fig.patches.append(mpatches.Rectangle((0,0.93),1,0.01, transform=fig.transFigure, color=BLUE))
    tx(fig, 0.07, 0.962, 'Transparencia y acompañamiento', size=21, weight='bold', color=WHITE, va='center')
    tx(fig, 0.07, 0.90, 'Diseñado para que confíes en lo que ves', size=14, weight='bold', color=NAVY)

    blocks = [
        ('Aprendizaje a partir de tus datos',
         'El sistema no usa respuestas genéricas: aprende de los ejemplos que vos cargás. Por eso los resultados reflejan la realidad de tu conjunto de datos y conviene revisarlos cuando la información cambia.'),
        ('Algoritmos de inducción, explicados en simple',
         '“Inducción” significa aprender patrones generales a partir de casos concretos. La herramienta prueba varios de estos algoritmos, los compara con la misma vara y conserva el que mejor desempeño obtuvo.'),
        ('Resultados que se pueden entender',
         'Además de una predicción, ves métricas y explicaciones visuales. Esto ayuda a conversar el resultado con el equipo, justificar decisiones y detectar cuándo hace falta más información.'),
        ('Uso responsable',
         'La depresión es una condición de salud compleja. El sistema está pensado como apoyo para la detección y el análisis, no como diagnóstico automático ni como reemplazo de una consulta profesional.'),
    ]
    top = 0.855
    box_h = 0.128
    gap = 0.030
    for i,(t,d) in enumerate(blocks):
        y = top - i*(box_h+gap)
        rounded(fig, (0.07, y-box_h), 0.86, box_h, WHITE, ec='#d9deea', lw=1)
        fig.patches.append(mpatches.FancyBboxPatch((0.07, y-box_h), 0.012, box_h, boxstyle="round,pad=0.0,rounding_size=0.008",
                        transform=fig.transFigure, facecolor=BLUE, edgecolor=BLUE, linewidth=0, zorder=2))
        tx(fig, 0.10, y-0.022, t, size=10.8, weight='bold', color=NAVY)
        tx(fig, 0.10, y-0.052, wrap(d, 100), size=8.9, color='#3a4050', linespacing=1.55)

    rounded(fig, (0.07,0.10),0.86,0.13, NAVY, ec=NAVY)
    tx(fig, 0.5, 0.195, '¿Listo para empezar?', size=16, weight='bold', color=WHITE, ha='center', va='center')
    tx(fig, 0.5, 0.150, 'Ingresá con tu cuenta autorizada, cargá un conjunto de datos y dejá que el sistema\nte ayude a descubrir patrones valiosos para apoyar la decisión clínica.',
       size=9.5, color='#d7def0', ha='center', va='center', linespacing=1.55)
    tx(fig, 0.5, 0.112, 'Desarrollado por GEMIS', size=8.8, color='#9fb3ff', ha='center', va='center')

    footer(fig,4,4)
    pdf.savefig(fig); plt.close(fig)

print('ok')
