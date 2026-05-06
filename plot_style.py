from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path


LATEX_BODY_FONT_SIZE_PT = 10.0
DEFAULT_LATEX_TEXTWIDTH_IN = 6.3
TEXTWIDTH_RATIO_CHOICES = (0.6, 0.8, 1.0)


@dataclass(frozen=True)
class ArticleFigureSpec:
    width_ratio: float
    textwidth_in: float
    aspect_ratio: float
    font_size: float

    @property
    def width_in(self) -> float:
        return self.width_ratio * self.textwidth_in

    @property
    def height_in(self) -> float:
        return self.width_in / self.aspect_ratio

    @property
    def figsize(self) -> tuple[float, float]:
        return (self.width_in, self.height_in)

    @property
    def title_size(self) -> float:
        return self.font_size + 1.0

    @property
    def label_size(self) -> float:
        return self.font_size

    @property
    def tick_size(self) -> float:
        return self.font_size

    @property
    def legend_size(self) -> float:
        return self.font_size

    def smaller(self, delta: float, minimum: float = 8.0) -> float:
        return max(minimum, self.font_size - delta)


def add_article_figure_args(
    parser: argparse.ArgumentParser,
    *,
    default_width_ratio: float = 0.8,
    default_font_size: float = LATEX_BODY_FONT_SIZE_PT,
    default_textwidth_in: float = DEFAULT_LATEX_TEXTWIDTH_IN,
) -> None:
    parser.add_argument(
        "--textwidth-ratio",
        type=float,
        choices=TEXTWIDTH_RATIO_CHOICES,
        default=default_width_ratio,
        help=(
            "Figure width as a fraction of LaTeX text width. "
            "Use 0.6, 0.8, or 1.0 for article-sized figures."
        ),
    )
    parser.add_argument(
        "--latex-textwidth-in",
        type=float,
        default=default_textwidth_in,
        help="LaTeX text width in inches used to derive the figure canvas size.",
    )
    parser.add_argument(
        "--font-size",
        type=float,
        default=default_font_size,
        help=(
            "Base font size in points. Defaults to normal LaTeX body text size "
            "(10pt)."
        ),
    )


def build_article_figure_spec(
    *,
    width_ratio: float,
    aspect_ratio: float,
    font_size: float,
    textwidth_in: float = DEFAULT_LATEX_TEXTWIDTH_IN,
) -> ArticleFigureSpec:
    if font_size <= 0:
        raise ValueError("--font-size must be > 0.")
    if textwidth_in <= 0:
        raise ValueError("--latex-textwidth-in must be > 0.")
    if aspect_ratio <= 0:
        raise ValueError("aspect_ratio must be > 0.")
    return ArticleFigureSpec(
        width_ratio=width_ratio,
        textwidth_in=textwidth_in,
        aspect_ratio=aspect_ratio,
        font_size=font_size,
    )


def setup_matplotlib(plt, font_size: float) -> None:
    from matplotlib import font_manager

    font_family = "DejaVu Sans"
    for font_path in (
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
    ):
        if Path(font_path).exists():
            font_manager.fontManager.addfont(font_path)
            font_family = font_manager.FontProperties(fname=font_path).get_name()
            break

    title_font_size = font_size + 1.0

    plt.rcParams.update(
        {
            "font.size": font_size,
            "font.family": font_family,
            "font.sans-serif": [font_family],
            "axes.titlesize": title_font_size,
            "axes.labelsize": font_size,
            "xtick.labelsize": font_size,
            "ytick.labelsize": font_size,
            "legend.fontsize": font_size,
            "legend.title_fontsize": font_size,
            "figure.titlesize": title_font_size,
            "axes.unicode_minus": False,
        }
    )
