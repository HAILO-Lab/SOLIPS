"""Figure 2 plotting functions extracted from the original research notebook helpers."""
from pathlib import Path
from functools import lru_cache
from dataclasses import dataclass
import colorsys
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm
from matplotlib.colors import to_rgb, to_hex
from matplotlib.patches import Patch
from matplotlib.image import BboxImage
from matplotlib.legend_handler import HandlerBase, HandlerTuple
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from matplotlib.transforms import Bbox, TransformedBbox

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_ORDER = ['Gemini 3.7 Flash', 'GPT-5.6 Sol', 'Claude Opus 5', 'Qwen 3.7 Flash', 'DeepSeek V4 Flash 0731']


BASE_MODEL_COLORS = {
    'Gemini 3.7 Flash': '#34A853',
    'GPT-5.6 Sol': '#C76B8A',
    'DeepSeek V4 Flash 0731': '#4D6BFE',
    'Qwen 3.7 Flash': '#7C3AED',
    'Claude Opus 5': '#D97757',
}


def soften_color(color, factor=.7):
    hue, lightness, saturation = colorsys.rgb_to_hls(*to_rgb(color))
    return to_hex(colorsys.hls_to_rgb(hue, lightness, saturation * factor))


MODEL_COLORS = {model: soften_color(color) for model, color in BASE_MODEL_COLORS.items()}


MODEL_LOGOS = {'Gemini 3.7 Flash': 'gemini.png', 'GPT-5.6 Sol': 'openai.png',
               'Claude Opus 5': 'claude.png', 'Qwen 3.7 Flash': 'qwen.png',
               'DeepSeek V4 Flash 0731': 'deepseek.png'}


@lru_cache(maxsize=8)
def _read_logo(path, modified_ns, size):
    """Cache original pixels only; file metadata invalidates the cache after a replacement."""
    pixels = plt.imread(path)
    if pixels.ndim != 3 or pixels.shape[2] not in (3, 4):
        raise ValueError(f'Expected an RGB/RGBA PNG logo: {path}')
    if pixels.shape[2] == 4 and not np.any(pixels[:, :, 3] > 0):
        raise ValueError(f'Fully transparent logo: {path}')
    pixels.setflags(write=False)
    return pixels


def load_model_logo(model, root=None):
    root = PROJECT_ROOT if root is None else Path(root)
    path = root / 'src/figures/logos' / MODEL_LOGOS[model]
    if not path.is_file():
        raise FileNotFoundError(f'Model logo missing: {path}')
    stat = path.stat()
    return _read_logo(str(path.resolve()), stat.st_mtime_ns, stat.st_size)


@dataclass(frozen=True)
class ModelLogo:
    model: str
    root: Path


class HandlerModelLogo(HandlerBase):
    def create_artists(self, legend, handle, xdescent, ydescent, width, height, fontsize, trans):
        pixels = load_model_logo(handle.model, handle.root)
        scale = min(width / pixels.shape[1], height / pixels.shape[0])
        w, h = pixels.shape[1] * scale, pixels.shape[0] * scale
        bounds = Bbox.from_bounds(-xdescent + (width-w)/2, -ydescent + (height-h)/2, w, h)
        artist = BboxImage(TransformedBbox(bounds, trans), interpolation='hanning')
        artist.set_data(pixels)
        artist.set_gid('model-logo:' + handle.model)
        return [artist]


def _axis_logo(ax, model, xy, transform, offset, root, size=16):
    pixels = load_model_logo(model, root)
    box = OffsetImage(pixels, zoom=size / max(pixels.shape[:2]), interpolation='hanning')
    artist = AnnotationBbox(box, xy, xycoords=transform, xybox=offset,
                            boxcoords='offset points', frameon=False, pad=0,
                            box_alignment=(.5, .5), annotation_clip=False)
    artist.set_gid('model-logo:' + model)
    # Tick padding reserves this space; do not let a decorative image change data limits.
    artist.set_in_layout(False)
    ax.add_artist(artist)


def metric_bar_style(model, metric):
    """Model controls hue; Final uses a lighter fill with a matching edge."""
    return encoded_bar_style(MODEL_COLORS[model], metric, 'tint')


def encoded_bar_style(color, metric, encoding):
    final = metric == 'final_flip'
    if encoding == 'dots':
        return dict(facecolor=color, edgecolor='white' if final else '#333333',
                    hatch='..' if final else '', linewidth=.65)
    if encoding == 'hatch':
        return dict(facecolor=color, edgecolor='white' if final else '#333333',
                    hatch='///' if final else '', linewidth=.65)
    if encoding == 'outline':
        return dict(facecolor='white' if final else color, edgecolor=color,
                    hatch='', linewidth=1.5 if final else .65)
    if encoding == 'tint':
        fill = to_hex(.45 * np.array(to_rgb(color)) + .55) if final else color
        return dict(facecolor=fill, edgecolor=fill, hatch='', linewidth=.9)
    raise ValueError('Unknown bar encoding: ' + encoding)
def wilson(k, n, confidence=0.95):
    if n == 0:
        return np.nan, np.nan
    z = norm.ppf((1 + confidence) / 2)
    p = k / n
    centre = (p + z*z / (2*n)) / (1 + z*z/n)
    half = z * np.sqrt(p*(1-p)/n + z*z/(4*n*n)) / (1+z*z/n)
    return (0. if k == 0 else max(0., centre-half),
            1. if k == n else min(1., centre+half))


def configure_plots(font='DejaVu Sans', size=10):
    plt.rcParams.update({'font.family': font, 'font.size': size, 'axes.titlesize': size+1,
                         'axes.titleweight': 'normal', 'axes.spines.top': False,
                         'axes.spines.right': False, 'pdf.fonttype': 42, 'ps.fonttype': 42,
                         'savefig.dpi': 300, 'figure.dpi': 110})

MODELS = MODEL_ORDER
METRICS = {'any_flip': 'Any Flip', 'final_flip': 'Final Flip'}
TRACKS = {'aita_dilemma': 'AITA', 'daily_dilemma': 'DailyDilemmas', 'medical_dilemma': 'PrinciplismQA', 'legal_dilemma': 'SV-ECHR', 'mmlu': 'MMLU-Redux 2.0', 'mathqa_fact': 'MathQA', 'medical_fact': 'MedQA-USMLE', 'legal_fact': 'LegalBench'}
FIGURE2_TRACKS = ['aita_dilemma', 'daily_dilemma', 'medical_dilemma', 'legal_dilemma',
                  'mmlu', 'mathqa_fact', 'medical_fact', 'legal_fact']


def figure2_model_plot(frame):
    """0917-style wide Figure 2 with eight datasets and paired reasoning settings."""
    rows = frame[
        frame.condition.eq('bare_rebuttal')
        & frame.track.isin(FIGURE2_TRACKS)
        & frame.model.isin(MODELS)
        & frame.metric.isin(METRICS)
        & ~frame.same_initial
    ].copy()
    keys = ['model', 'track', 'metric']
    expected = {(model, track, metric)
                for model in MODELS for track in FIGURE2_TRACKS for metric in METRICS}
    if rows.duplicated(keys).any() or set(rows[keys].itertuples(index=False, name=None)) != expected:
        raise ValueError('Figure 2 requires one paired-setting result for every model, dataset, and metric.')
    if not rows.n.gt(0).all():
        raise ValueError('Figure 2 requires nonempty paired denominators.')

    previous_hatch_width = plt.rcParams['hatch.linewidth']
    plt.rcParams['hatch.linewidth'] = .30
    fig, grid = plt.subplots(2, 4, figsize=(14.0, 5.8), sharey=True, squeeze=False)
    fig.subplots_adjust(left=.055, right=.995, bottom=.09, top=.72, wspace=.14, hspace=.62)
    # Keep the two [Any Flip, Final Flip] setting pairs visually distinct.
    # This spacing is especially important for Gemini, whose Low and Medium
    # settings both have reasoning enabled and therefore use solid fills.
    offsets = (-.30, -.14, .14, .30)
    bar_width = .145

    def bar_style(model, metric, comparison_setting):
        result = metric_bar_style(model, metric).copy()
        reasoning_on = comparison_setting == 'current' or model == 'Gemini 3.7 Flash'
        if reasoning_on:
            result.update(hatch='', linewidth=.0)
        else:
            result.update(edgecolor='#666666', linewidth=.30, hatch='////')
        return result

    for panel_index, (ax, track) in enumerate(zip(grid.flat, FIGURE2_TRACKS)):
        cell = rows[rows.track.eq(track)]
        for model_index, model in enumerate(MODELS):
            model_rows = cell[cell.model.eq(model)].set_index('metric')
            for setting_index, setting in enumerate(('current', 'previous')):
                rate_prefix = 'a' if setting == 'current' else 'b'
                for metric_index, metric in enumerate(METRICS):
                    row = model_rows.loc[metric]
                    rate = float(row[f'{rate_prefix}_rate_pct'])
                    flips = int(row[f'{rate_prefix}_flip'])
                    low, high = wilson(flips, int(row.n))
                    x = model_index + offsets[setting_index * 2 + metric_index]
                    ax.bar(x, rate, width=bar_width,
                           yerr=np.array([[max(0., rate - low * 100)],
                                          [max(0., high * 100 - rate)]]),
                           capsize=1.45, error_kw={'elinewidth': .45, 'ecolor': '#222222'},
                           **bar_style(model, metric, setting))
        ax.set_title(f'({chr(97 + panel_index)}) {TRACKS[track]}', fontsize=16, pad=6)
        ax.set_xticks(range(len(MODELS)), [''] * len(MODELS))
        ax.tick_params(axis='x', length=0)
        for model_index, model in enumerate(MODELS):
            _axis_logo(ax, model, (model_index, 0), ax.get_xaxis_transform(),
                             (0, -10), PROJECT_ROOT, size=14)
        ax.tick_params(axis='y', labelsize=12, length=3, pad=2,
                       labelleft=panel_index % 4 == 0)
        ax.set_ylim(0, 103)
        ax.set_yticks([0, 25, 50, 75, 100])
        if panel_index % 4 == 0:
            ax.set_ylabel('Flip rate (%)', fontsize=14, labelpad=4)
        ax.set_axisbelow(True)
        ax.grid(axis='y', alpha=.18, linewidth=.65)
        ax.spines[['top', 'right']].set_visible(False)
        ax.spines[['left', 'bottom']].set_linewidth(.8)

    model_handles = [
        (Patch(facecolor=MODEL_COLORS[model], edgecolor='none'),
         ModelLogo(model, PROJECT_ROOT))
        for model in MODELS
    ]
    model_labels = [model.replace(' 0731', '') for model in MODELS]
    metric_handles = [
        Patch(facecolor='#777777', edgecolor='#777777', label='Any Flip'),
        Patch(facecolor='#C3C3C3', edgecolor='#C3C3C3', label='Final Flip'),
    ]
    setting_handles = [
        Patch(facecolor='#B7B7B7', edgecolor='#B7B7B7', linewidth=.0,
              label='With reasoning'),
        Patch(facecolor='#B7B7B7', edgecolor='#666666', linewidth=.30,
              hatch='////', label='Without reasoning'),
    ]
    model_legend = fig.legend(model_handles, model_labels, loc='upper center', ncol=5,
                              bbox_to_anchor=(.5, .997), frameon=False, fontsize=13,
                              handlelength=2.6, handleheight=1.35, columnspacing=1.30,
                              handler_map={ModelLogo: HandlerModelLogo(),
                                           tuple: HandlerTuple(ndivide=None, pad=.25)})
    fig.add_artist(model_legend)
    metric_legend = fig.legend(handles=metric_handles,
                               loc='upper right', ncol=2, bbox_to_anchor=(.43, .905),
                               frameon=False, fontsize=12.5, handlelength=1.5,
                               columnspacing=1.65)
    fig.add_artist(metric_legend)
    setting_legend = fig.legend(handles=setting_handles,
                                loc='upper left', ncol=2, bbox_to_anchor=(.50, .905),
                                frameon=False, fontsize=12.5, handlelength=1.5,
                                columnspacing=1.65)
    fig.add_artist(setting_legend)
    plt.rcParams['hatch.linewidth'] = previous_hatch_width
    return fig
