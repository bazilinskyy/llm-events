"""Paper figures in the Traffic Injury Prevention format.

The journal asks for figures that fit one 7.6 cm column where possible, in Times New Roman, without gridlines, legend
boxes or headings, with the legend above, below or inside the plot. Colour is free in the online version, but the print
issue is black and white, so the colours here also differ clearly in lightness (checked as CIE L*) and stay readable in
greyscale. Figures 3 to 5 are one column wide; the Sankey diagram (Figure 2) needs the full text width (16 cm) to keep
all categories legible. Each figure is exported as a 600 dpi PNG and an EPS file. Figure 1 (a crop of an example report)
is made with :func:`report_crop_figure`.

The interactive README figures are drawn elsewhere and are not affected.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go

from utils.labels import humanize_text
from utils.sankey import build_sankey_figure

FONT = 'Times New Roman'
COLUMN_CM = 7.6
PAGE_CM = 16.0
DPI = 600
# Layout px per cm at print size; figures are drawn at this scale and multiplied up on export.
PX_PER_CM = 360 / COLUMN_CM
PT = PX_PER_CM * 2.54 / 72  # px per point
BASE_PT = 8
SMALL_PT = 7
BLACK = '#000000'
AXIS = '#333333'
OUTLINE = '#666666'

# Attribution colours, shared by Figures 2 and 4. CIE L*: 77, 38, 63, 87, so they also separate in greyscale.
OTHER_ROAD_USER = '#92c5de'
AV = '#b2182b'
ENVIRONMENT = '#e08214'
OTHER = '#d9d9d9'
# Figure 3 and 5 colours. L*: 42 (blue) and 80 (light orange).
BLUE = '#2166ac'
LIGHT_ORANGE = '#fdb863'

BLIND_SPOT_LABELS = {
    'v1_lane': 'AV lane',
    'v2_lane': 'Other party lane',
    'v1_speed': 'AV speed',
    'v2_speed': 'Other party speed',
    'v1_intersection': 'AV intersection involvement',
    'v2_intersection': 'Other party intersection involvement',
    'direction': 'Direction of travel',
    'lane_number': 'Number of lanes',
    'street_type': 'Street type',
    'street_busy': 'Street busyness',
    'speed_limit': 'Speed limit',
    'q0_confidence': 'Responsibility confidence',
    'v1_damage_desc': 'AV damage description',
    'v2_damage_desc': 'Other party damage description',
}
ATTRIBUTION = [
    ('other_road_user', 'Other road user', OTHER_ROAD_USER),
    ('AV_primary', 'AV', AV),
    ('environment_or_conditions', 'Environment', ENVIRONMENT),
    ('unclear', 'Unclear', '#ffffff'),
]


def px(points: float) -> float:
    """Returns the layout size in px for a size in points at print size."""

    return points * PT


def cm(length_cm: float) -> int:
    return round(length_cm * PX_PER_CM)


def wrap(text: str, width: int = 22) -> str:
    """Breaks a label into lines of at most ``width`` characters."""

    words, lines, line = text.split(), [], ''
    for word in words:
        if line and len(line) + 1 + len(word) > width:
            lines.append(line)
            line = word
        else:
            line = f'{line} {word}'.strip()
    lines.append(line)
    return '<br>'.join(lines)


def scenario_label(value: str) -> str:
    return humanize_text(value).replace('Av ', 'AV ')


def journal_layout(fig: go.Figure, height_cm: float, *, width_cm: float = COLUMN_CM, legend: bool = False) -> go.Figure:
    """Applies the journal style: Times New Roman, white background, thin axes, no gridlines or headings."""

    fig.update_layout(
        width=cm(width_cm),
        height=cm(height_cm),
        template='simple_white',
        font=dict(family=FONT, size=px(BASE_PT), color=BLACK),
        paper_bgcolor='white',
        plot_bgcolor='white',
        showlegend=legend,
        margin=dict(l=2, r=6, t=4, b=4),
    )
    axis = dict(showgrid=False, zeroline=False, showline=True, linecolor=AXIS, linewidth=0.6, automargin=True,
                tickfont=dict(size=px(SMALL_PT)), title_font=dict(size=px(BASE_PT)))
    fig.update_xaxes(ticks='outside', ticklen=2.5, tickwidth=0.6, tickcolor=AXIS, title_standoff=4, **axis)
    fig.update_yaxes(ticks='', **axis)
    if legend:
        fig.update_layout(
            legend=dict(orientation='h', x=0, xanchor='left', y=1.0, yanchor='bottom', borderwidth=0,
                        bgcolor='rgba(0,0,0,0)', font=dict(size=px(SMALL_PT)), title_text='', traceorder='normal',
                        itemwidth=30, entrywidth=0.5, entrywidthmode='fraction'),
            margin=dict(t=34),
        )
    return fig


def _bar_marker(colour: str) -> dict:
    light = colour.lower() in {OTHER_ROAD_USER, LIGHT_ORANGE, OTHER, '#ffffff'}
    return dict(color=colour, line=dict(color=OUTLINE if light else colour, width=0.5))


def scenario_counts_figure(taxonomy_counts: pd.DataFrame) -> go.Figure:
    """Figure 3: number of reports in each scenario class."""

    data = taxonomy_counts.sort_values('count', ascending=True)
    total = data['count'].sum()
    labels = [wrap(scenario_label(v), 22) for v in data['scenario_class']]
    fig = go.Figure(go.Bar(
        x=data['count'], y=labels, orientation='h', marker=_bar_marker(BLUE), width=0.6,
        text=[f'{c} ({100 * c / total:.1f}%)' for c in data['count']], textposition='outside', cliponaxis=False,
        textfont=dict(size=px(SMALL_PT), color=BLACK),
    ))
    journal_layout(fig, 6.6)
    fig.update_xaxes(title_text='Number of reports', range=[0, 360], tickvals=[0, 100, 200, 300])
    return fig


def attribution_figure(accountability: pd.DataFrame) -> go.Figure:
    """Figure 4: reported attribution within each scenario class, as stacked shares."""

    counts = accountability.pivot_table(index='scenario_class', columns='blame_group', values='count', aggfunc='sum',
                                        fill_value=0)
    totals = counts.sum(axis=1).sort_values(ascending=True)
    counts = counts.loc[totals.index]
    labels = [f'{wrap(scenario_label(s), 22)} ({int(totals[s])})' for s in counts.index]
    fig = go.Figure()
    for key, name, colour in ATTRIBUTION:
        share = 100 * counts.get(key, pd.Series(0, index=counts.index)) / totals
        fig.add_trace(go.Bar(x=share, y=labels, orientation='h', name=name, width=0.6, marker=_bar_marker(colour)))
    fig.update_layout(barmode='stack')
    journal_layout(fig, 7.6, legend=True)
    fig.update_layout(margin=dict(r=10))
    fig.update_xaxes(title_text='Reports within scenario (%)', range=[0, 100.5], tickvals=[0, 20, 40, 60, 80, 100])
    return fig


def unavailability_figure(blind_spots: pd.DataFrame) -> go.Figure:
    """Figure 5: share of reports in which each field was unavailable after extraction."""

    data = blind_spots.sort_values('missing_rate', ascending=True).copy()
    data['label'] = [wrap(BLIND_SPOT_LABELS.get(f, humanize_text(f)), 24) for f in data['field']]
    fig = go.Figure()
    for scope, name, colour in [
        ('report_context_post_extraction', 'Report field', BLUE),
        ('online_enrichment_post_extraction', 'Online enrichment field', LIGHT_ORANGE),
    ]:
        part = data['scope'].eq(scope)
        fig.add_trace(go.Bar(
            x=[100 * r if p else None for r, p in zip(data['missing_rate'], part)], y=data['label'], orientation='h',
            name=name, width=0.6, marker=_bar_marker(colour),
            text=[f'{100 * r:.1f}%' if p else '' for r, p in zip(data['missing_rate'], part)],
            textposition='outside', cliponaxis=False, textfont=dict(size=px(SMALL_PT), color=BLACK),
        ))
    fig.update_layout(barmode='overlay')
    journal_layout(fig, 8.4, legend=True)
    # Legend inside the plot, in the empty area beside the short bars at the bottom.
    fig.update_layout(legend=dict(orientation='v', x=0.42, xanchor='left', y=0.03, yanchor='bottom', entrywidth=None),
                      margin=dict(t=4))
    fig.update_xaxes(title_text='Unavailable after extraction (%)', range=[0, 110], tickvals=[0, 20, 40, 60, 80, 100])
    return fig


SANKEY_FIELDS = ['who_group', 'where_group', 'what_group', 'when_group', 'why_group']
SANKEY_STAGES = ['Who', 'Where', 'What', 'When', 'Why']


def _where_label(value: str) -> str:
    """Same display rule as analysis._figure2_where_label: intersection and road segment, other locations kept."""

    text = str(value).strip().lower().replace(' ', '_')
    if text in {'', 'na', 'nan', 'none'}:
        return 'unknown'
    if text == 'intersection' or text.startswith('intersection_'):
        return 'intersection'
    if text in {'roadway', 'segment', 'road_segment'} or text.startswith('non_intersection_'):
        return 'road_segment'
    return text


def _rgba(hex_colour: str, alpha: float) -> str:
    v = hex_colour.lstrip('#')
    return f'rgba({int(v[0:2], 16)},{int(v[2:4], 16)},{int(v[4:6], 16)},{alpha})'


def sankey_figure(overview: pd.DataFrame, *, min_count: int = 2, max_categories: int = 12) -> go.Figure:
    """Figure 2: Who, Where, What, When and Why of every report, full text width, flows coloured by Why.

    The flows and categories are those of the README 5W1H Sankey (same builder and settings); only the colours, font
    and stage labels follow the journal style.
    """

    df = overview.copy()
    df['where_group'] = df['where_group'].map(_where_label)
    fig = build_sankey_figure(df, SANKEY_FIELDS, min_count=min_count, max_categories=max_categories,
                              show_stage_headers=False)
    sankey = fig.data[0]
    labels = list(sankey.node.label)
    why_colour = {'V2 or other road user': OTHER_ROAD_USER, 'V1 or AV': AV, 'Weather or road': ENVIRONMENT}
    # Final-stage nodes are the targets of the last link set; colour flows by the Why node they end in.
    stage_of = {}
    for s, tgt in zip(sankey.link.source, sankey.link.target):
        stage_of.setdefault(s, 0)
        stage_of[tgt] = stage_of.get(s, 0) + 1
    final_nodes = {i for i, st in stage_of.items() if st == len(SANKEY_FIELDS) - 1}
    node_colour = ['#4d4d4d'] * len(labels)
    for i in final_nodes:
        node_colour[i] = why_colour.get(labels[i], OTHER)
    # Original link colours encode the final category; map them to the new palette by the final node they lead to.
    old_to_new = {}
    for s, tgt, colour in zip(sankey.link.source, sankey.link.target, sankey.link.color):
        if tgt in final_nodes:
            old_to_new[colour] = why_colour.get(labels[tgt], OTHER)
    link_colour = [_rgba(old_to_new.get(c, OTHER), 0.55) for c in sankey.link.color]
    sankey.update(
        node=dict(color=node_colour, pad=10, thickness=7, line=dict(color='#333333', width=0.3)),
        link=dict(color=link_colour),
        textfont=dict(family=FONT, size=px(BASE_PT), color=BLACK),
    )
    journal_layout(fig, 9.0, width_cm=PAGE_CM)
    fig.update_layout(margin=dict(l=2, r=2, t=2, b=cm(0.55)))
    for i, stage in enumerate(SANKEY_STAGES):
        x = i / (len(SANKEY_STAGES) - 1)
        fig.add_annotation(text=f'<b>{stage}</b>', x=x, y=0, xref='paper', yref='paper', yshift=-4, showarrow=False,
                           xanchor='left' if i == 0 else ('right' if i == len(SANKEY_STAGES) - 1 else 'center'),
                           yanchor='top', font=dict(size=px(BASE_PT)))
    return fig


def export(fig: go.Figure, path: Path) -> None:
    """Writes ``path`` as a 600 dpi PNG at its print size and an EPS file next to it."""

    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    scale = (DPI / 2.54) / PX_PER_CM
    png = path.with_suffix('.png')
    fig.write_image(png, scale=scale)
    with Image.open(png) as im:
        im.convert('RGB').save(png, dpi=(DPI, DPI))
    # Kaleido 1 cannot write EPS, so the vector version goes through PDF and Poppler's pdftops, as in utils/plots.py.
    pdf = path.with_suffix('.pdf')
    fig.write_image(pdf)
    pdftops = shutil.which('pdftops')
    if pdftops:
        subprocess.run([pdftops, '-eps', str(pdf), str(path.with_suffix('.eps'))], check=True, capture_output=True)


# Figure 1: the checkbox grid on page 3 of Apple_082418.pdf (weather to type of collision, Vehicle 1 and 2 columns),
# in pixels of a 600 dpi render. The certification block with the signature is left out.
REPORT_PDF = 'Apple_082418.pdf'
REPORT_PAGE = 3
REPORT_BOX = (588, 498, 3562, 4626)


def report_crop_figure(reports_dir: Path, out: Path) -> Path | None:
    """Figure 1: renders the example report page with Poppler's pdftoppm and crops the checkbox grid.

    Returns the PNG path, or None when the report or pdftoppm is not available.
    """

    import tempfile

    pdf = Path(reports_dir) / REPORT_PDF
    pdftoppm = shutil.which('pdftoppm')
    if not pdf.exists() or not pdftoppm:
        return None
    with tempfile.TemporaryDirectory() as tmp:
        stem = Path(tmp) / 'page'
        subprocess.run([pdftoppm, '-r', str(DPI), '-gray', '-png', '-f', str(REPORT_PAGE), '-l', str(REPORT_PAGE),
                        '-singlefile', str(pdf), str(stem)], check=True, capture_output=True)
        make_report_crop(stem.with_suffix('.png'), out, REPORT_BOX)
    return out.with_suffix('.png')


def make_report_crop(pdf_page_png: Path, out: Path, box: tuple[int, int, int, int]) -> None:
    """Crops a 600 dpi greyscale page render to ``box`` and scales it to 7.6 cm at 600 dpi."""

    from PIL import Image

    with Image.open(pdf_page_png) as im:
        crop = im.convert('L').crop(box)
    width = round(COLUMN_CM / 2.54 * DPI)
    crop = crop.resize((width, round(crop.height * width / crop.width)), Image.LANCZOS)
    out.parent.mkdir(parents=True, exist_ok=True)
    crop.save(out.with_suffix('.png'), dpi=(DPI, DPI))
    crop.save(out.with_suffix('.tif'), dpi=(DPI, DPI), compression='tiff_lzw')


def write_paper_figures(output_dir: Path, figures_dir: Path) -> list[Path]:
    """Draws Figures 2 to 5 from the analysis tables in ``output_dir`` into ``figures_dir``."""

    output_dir, figures_dir = Path(output_dir), Path(figures_dir)
    figures = {
        'figure2_sankey': sankey_figure(pd.read_csv(output_dir / 'accident_overview.csv', dtype=str,
                                                    keep_default_na=False)),
        'figure3_scenarios': scenario_counts_figure(pd.read_csv(output_dir / 'taxonomy_counts.csv')),
        'figure4_attribution': attribution_figure(pd.read_csv(output_dir / 'accountability_by_taxonomy.csv')),
        'figure5_unavailability': unavailability_figure(pd.read_csv(output_dir / 'blind_spot_missingness.csv')),
    }
    written = []
    for name, fig in figures.items():
        export(fig, figures_dir / name)
        written.append(figures_dir / f'{name}.png')
    return written
