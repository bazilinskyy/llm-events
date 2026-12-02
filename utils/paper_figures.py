"""Paper figures in the Traffic Injury Prevention format.

The journal prints figures in one column (7.6 cm wide), in black and white, in Times New Roman, without gridlines,
legend boxes or headings, and with the legend below the plot. This module draws Figures 2 to 5 of the paper in that
format from the tables that ``analysis.py`` writes to the output folder, and exports each as a 600 dpi PNG and an EPS
file. Figure 1 (a crop of an example report) is made with :func:`make_report_crop`.

The interactive README figures are drawn elsewhere and are not affected.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go

from utils.labels import humanize_text

FONT = 'Times New Roman'
WIDTH_CM = 7.6
DPI = 600
# The layout is drawn 360 px wide and scaled on export, so 1 pt at print size is 360 / 216 px.
WIDTH_PX = 360
PT = WIDTH_PX / (WIDTH_CM / 2.54 * 72)
BASE_PT = 8
SMALL_PT = 7
BLACK = '#000000'
GREYS = {'black': '#1a1a1a', 'dark': '#4d4d4d', 'mid': '#8c8c8c', 'light': '#cfcfcf', 'white': '#ffffff'}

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
    ('other_road_user', 'Other road user', GREYS['light']),
    ('AV_primary', 'AV', GREYS['black']),
    ('environment_or_conditions', 'Environment', GREYS['mid']),
    ('unclear', 'Unclear', GREYS['white']),
]


def px(points: float) -> float:
    """Returns the layout size in px for a size in points at print size."""

    return points * PT


def height_px(height_cm: float) -> int:
    return round(height_cm / WIDTH_CM * WIDTH_PX)


def wrap(text: str, width: int = 22) -> str:
    """Breaks a label into lines of at most ``width`` characters for the narrow column."""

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


def journal_layout(fig: go.Figure, height_cm: float, *, legend: bool = False, bottom_px: float = 30) -> go.Figure:
    """Applies the journal style: Times New Roman, white background, no gridlines or headings."""

    fig.update_layout(
        width=WIDTH_PX,
        height=height_px(height_cm),
        template='simple_white',
        font=dict(family=FONT, size=px(BASE_PT), color=BLACK),
        paper_bgcolor='white',
        plot_bgcolor='white',
        showlegend=legend,
        margin=dict(l=4, r=8, t=6, b=bottom_px),
    )
    fig.update_xaxes(showgrid=False, zeroline=False, showline=True, linecolor=BLACK, linewidth=0.8, ticks='outside',
                     ticklen=3, tickcolor=BLACK, tickfont=dict(size=px(SMALL_PT)), title_font=dict(size=px(BASE_PT)),
                     automargin=True)
    fig.update_yaxes(showgrid=False, zeroline=False, showline=True, linecolor=BLACK, linewidth=0.8, ticks='',
                     tickfont=dict(size=px(SMALL_PT)), automargin=True)
    if legend:
        # Legend above the plot (the journal allows top, bottom or inside, never at the right), without a box.
        fig.update_layout(legend=dict(orientation='h', x=0, xanchor='left', y=1.0, yanchor='bottom', borderwidth=0,
                                      bgcolor='rgba(0,0,0,0)', font=dict(size=px(SMALL_PT)), title_text='',
                                      itemwidth=30, traceorder='normal', entrywidth=0.5, entrywidthmode='fraction'),
                          margin=dict(t=46))
    return fig


def scenario_counts_figure(taxonomy_counts: pd.DataFrame) -> go.Figure:
    """Figure 3: number of reports in each scenario class."""

    data = taxonomy_counts.sort_values('count', ascending=True)
    total = data['count'].sum()
    labels = [wrap(scenario_label(v), 24) for v in data['scenario_class']]
    fig = go.Figure(go.Bar(
        x=data['count'], y=labels, orientation='h', marker=dict(color=GREYS['dark'], line=dict(width=0)), width=0.65,
        text=[f'{c} ({100 * c / total:.1f}%)' for c in data['count']], textposition='outside', cliponaxis=False,
        textfont=dict(size=px(SMALL_PT), color=BLACK),
    ))
    journal_layout(fig, 7.0)
    fig.update_xaxes(title_text='Number of reports', range=[0, 360], dtick=100)
    return fig


def attribution_figure(accountability: pd.DataFrame) -> go.Figure:
    """Figure 4: reported attribution within each scenario class, as stacked shares."""

    counts = accountability.pivot_table(index='scenario_class', columns='blame_group', values='count', aggfunc='sum',
                                        fill_value=0)
    totals = counts.sum(axis=1).sort_values(ascending=True)
    counts = counts.loc[totals.index]
    labels = [f'{wrap(scenario_label(s), 24)}<br>(n = {int(totals[s])})' for s in counts.index]
    fig = go.Figure()
    for key, name, colour in ATTRIBUTION:
        share = 100 * counts.get(key, pd.Series(0, index=counts.index)) / totals
        fig.add_trace(go.Bar(
            x=share, y=labels, orientation='h', name=name, width=0.65,
            marker=dict(color=colour, line=dict(color=BLACK, width=0.6)),
        ))
    fig.update_layout(barmode='stack', bargap=0.3)
    journal_layout(fig, 9.6, legend=True)
    fig.update_xaxes(title_text='Reports within scenario (%)', range=[0, 100.5], tickvals=[0, 20, 40, 60, 80, 100])
    return fig


def unavailability_figure(blind_spots: pd.DataFrame) -> go.Figure:
    """Figure 5: share of reports in which each field was unavailable after extraction."""

    data = blind_spots.sort_values('missing_rate', ascending=True).copy()
    data['label'] = [wrap(BLIND_SPOT_LABELS.get(f, humanize_text(f)), 26) for f in data['field']]
    fig = go.Figure()
    for scope, name, colour in [
        ('report_context_post_extraction', 'Report field', GREYS['dark']),
        ('online_enrichment_post_extraction', 'Online enrichment field', GREYS['white']),
    ]:
        part = data['scope'].eq(scope)
        fig.add_trace(go.Bar(
            x=[100 * r if p else None for r, p in zip(data['missing_rate'], part)], y=data['label'], orientation='h',
            name=name, width=0.65, marker=dict(color=colour, line=dict(color=BLACK, width=0.6)),
            text=[f'{100 * r:.1f}%' if p else '' for r, p in zip(data['missing_rate'], part)],
            textposition='outside', cliponaxis=False, textfont=dict(size=px(SMALL_PT), color=BLACK),
        ))
    fig.update_layout(barmode='overlay')
    journal_layout(fig, 9.2, legend=True)
    # Legend inside the plot, in the empty area beside the short bars at the bottom.
    fig.update_layout(legend=dict(orientation='v', x=0.4, xanchor='left', y=0.04, yanchor='bottom', entrywidth=None),
                      margin=dict(t=6))
    fig.update_xaxes(title_text='Unavailable after extraction (%)', range=[0, 110], tickvals=[0, 20, 40, 60, 80, 100])
    return fig


SANKEY_STAGES = [
    ('who_group', 'Who', {'vehicle': 'Vehicle', 'NA': 'Not stated'}, 'Other'),
    ('where_group', 'Where', {
        'intersection_roadway': 'Intersection', 'intersection_two-way': 'Intersection',
        'intersection_one-way': 'Intersection', 'non_intersection_roadway': 'Road segment',
        'non_intersection_two-way': 'Road segment', 'non_intersection_one-way': 'Road segment'}, 'Other'),
    ('what_group', 'What', {
        'rear_end': 'Rear end', 'side_swipe': 'Side swipe', 'broadside': 'Broadside', 'head_on': 'Head on',
        'object': 'Object', 'NA': 'Not stated'}, 'Other'),
    ('when_group', 'When', {'morning': 'Morning', 'afternoon': 'Afternoon', 'evening': 'Evening', 'night': 'Night'},
     'Unknown'),
    ('why_group', 'Why', {'v2_or_other_road_user': 'Other road user', 'v1_or_av': 'AV',
                          'weather_or_road': 'Weather'}, 'Other'),
]
WHY_SHADES = {'Other road user': GREYS['light'], 'AV': GREYS['black'], 'Weather': GREYS['mid'], 'Other': '#5c5c5c'}


def _alpha(hex_colour: str, alpha: float) -> str:
    v = hex_colour.lstrip('#')
    return f'rgba({int(v[0:2], 16)},{int(v[2:4], 16)},{int(v[4:6], 16)},{alpha})'


def sankey_figure(overview: pd.DataFrame) -> go.Figure:
    """Figure 2: Who, Where, What, When and Why of every report, with flows shaded by the Why category."""

    df = pd.DataFrame({
        name: overview[field].fillna('NA').astype(str).map(lambda v, m=mapping, o=other: m.get(v, o))
        for field, name, mapping, other in SANKEY_STAGES
    })
    stages = [s[1] for s in SANKEY_STAGES]
    nodes, index = [], {}
    for stage in stages:
        order = df[stage].value_counts()
        residual = [v for v in order.index if v in {'Other', 'Other or unclear', 'Not stated', 'Unknown'}]
        ordered = [v for v in order.index if v not in residual] + residual
        if stage == 'When':
            # The small Unknown node goes on top so its label does not collide with the Why labels at the bottom.
            ordered = [v for v in ordered if v == 'Unknown'] + [v for v in ordered if v != 'Unknown']
        for value in ordered:
            index[(stage, value)] = len(nodes)
            nodes.append((stage, value))
    source, target, value, colour = [], [], [], []
    for a, b in zip(stages, stages[1:]):
        flows = df.groupby([a, b, 'Why']).size()
        for (va, vb, why), n in flows.items():
            source.append(index[(a, va)])
            target.append(index[(b, vb)])
            value.append(int(n))
            colour.append(_alpha(WHY_SHADES[why], 0.55))
    node_colour = [WHY_SHADES[v] if s == 'Why' else GREYS['dark'] for s, v in nodes]
    columns = {stage: i / (len(stages) - 1) for i, stage in enumerate(stages)}
    # Fixed node positions: nodes are stacked in the given order with a constant gap, so small nodes keep their
    # place and their labels do not collide. Plotly takes y as the node centre.
    gap = 0.03
    total = len(df)
    ys = {}
    for stage in stages:
        members = [(i, v) for i, (s, v) in enumerate(nodes) if s == stage]
        scale = 1 - gap * (len(members) - 1)
        top = 0.0
        for i, v in members:
            h = (df[stage] == v).sum() / total * scale
            ys[i] = top + h / 2
            top += h + gap
    fig = go.Figure(go.Sankey(
        arrangement='fixed',
        node=dict(label=[v for _, v in nodes], color=node_colour, pad=11, thickness=5,
                  line=dict(color=BLACK, width=0.4),
                  x=[min(max(columns[s], 0.001), 0.999) for s, _ in nodes],
                  y=[min(max(ys[i], 0.001), 0.999) for i in range(len(nodes))]),
        link=dict(source=source, target=target, value=value, color=colour),
        textfont=dict(family=FONT, size=px(SMALL_PT), color=BLACK),
    ))
    journal_layout(fig, 10.5, bottom_px=24)
    for stage, x in columns.items():
        fig.add_annotation(text=f'<b>{stage}</b>', x=x, y=-0.02, xref='paper', yref='paper', showarrow=False,
                           xanchor='center' if 0 < x < 1 else ('left' if x == 0 else 'right'), yanchor='top',
                           font=dict(size=px(BASE_PT)))
    fig.update_layout(margin=dict(l=4, r=4, t=4, b=24))
    return fig


def export(fig: go.Figure, path: Path) -> None:
    """Writes ``path`` as a 600 dpi PNG (7.6 cm wide) and an EPS file next to it."""

    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    scale = (WIDTH_CM / 2.54 * DPI) / WIDTH_PX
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
    width = round(WIDTH_CM / 2.54 * DPI)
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
