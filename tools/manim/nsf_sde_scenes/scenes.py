"""Manim scenes for the Neural Stochastic Flows project page.

Three clips: Euler–Maruyama stepping (``EulerMaruyama``), an ensemble of paths turning
into a transition density and then into one-step sampling (``EnsemblePathsToDensity``),
and the flow (Chapman–Kolmogorov) consistency check (``ChapmanKolmogorovConsistency``).

The palette, the fonts and the line weights are those of the Interdomain Attention
animations, so that the project pages share one look. The background is the card colour
of the page: ``#ffffff`` in the light theme, ``#0b1120`` in the dark one.

Render with ``tools/manim/render_scenes.sh``. The theme comes from the
``SDE_ANIMATION_THEME`` environment variable (``light`` or ``dark``).
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from manim import (
    DOWN,
    LEFT,
    RIGHT,
    UP,
    ArcBetweenPoints,
    Axes,
    CapStyleType,
    Create,
    CurvedArrow,
    DecimalNumber,
    Dot,
    DoubleArrow,
    FadeIn,
    FadeOut,
    LaggedStart,
    Line,
    LineJointType,
    MathTex,
    Scene,
    Text,
    UpdateFromAlphaFunc,
    ValueTracker,
    VGroup,
    VMobject,
    config,
)
from manim.utils.color import color_gradient

# ---------------------------------------------------------------------------
# Theme: the palette of the Interdomain Attention animations
# ---------------------------------------------------------------------------

THEMES = {
    "light": {
        "background": "#ffffff",
        "foreground": "#0f172a",
        "muted": "#64748b",
        "primary": "#2563eb",
        "tertiary": "#0f766e",
        "highlight": "#dc2626",
    },
    "dark": {
        "background": "#0b1120",
        "foreground": "#e5e7eb",
        "muted": "#94a3b8",
        "primary": "#60a5fa",
        "tertiary": "#2dd4bf",
        "highlight": "#fb7185",
    },
}

DEFAULT_THEME_NAME = "light"
THEME_NAME = os.environ.get("SDE_ANIMATION_THEME", DEFAULT_THEME_NAME).lower()
if THEME_NAME not in THEMES:
    THEME_NAME = DEFAULT_THEME_NAME

COLORS = THEMES[THEME_NAME]
FG = COLORS["foreground"]
MUTED = COLORS["muted"]
PRIMARY = COLORS["primary"]  # paths, densities, the one-step transition
SECONDARY = COLORS["highlight"]  # the two-step transition, the far end of colour ramps
ANNOTATION = COLORS["tertiary"]  # step arrows, the start state, the comparison arrow

FONT = "Inter"
config.background_color = COLORS["background"]
config.default_font = FONT

AXES_STROKE_WIDTH = 1.5
GRID_STROKE_WIDTH = 1.2
PATH_STROKE_WIDTH = 2.0
ENSEMBLE_STROKE_WIDTH = 1.5
CALLOUT_STROKE_WIDTH = 2.0
ARROW_STROKE_WIDTH = 3.4
ARROW_TIP_LENGTH = 0.22

# Text sizes, chosen so that labels stay readable when a 1280 px frame is shown 360 px wide.
AXIS_LABEL_SIZE = 28
AXIS_TEX_SCALE = 0.9
TITLE_SIZE = 34
TITLE_TEX_SCALE = 1.05
# The Chapman–Kolmogorov panel titles: the two-step line has to end before the comparison
# arrow, which limits both titles to this size.
PANEL_TITLE_SIZE = 26
PANEL_TEX_SCALE = 0.84
COMPARISON_X = 3.5  # x position of the arrow that joins the two densities

GRID_INITIAL_OPACITY = 0.5
GRID_FINAL_OPACITY = 0.3

# ---------------------------------------------------------------------------
# Text: words in Inter, maths in LaTeX, on a common baseline
# ---------------------------------------------------------------------------


def label(text: str, size: float = 30, color: str = FG, weight: str = "NORMAL", slant: str = "NORMAL") -> Text:
    """Words in Inter. ``baseline`` is the height of the baseline above the bottom edge."""
    mob = Text("H" + text, font=FONT, font_size=size, color=color, weight=weight, slant=slant)
    anchor = mob[0]
    mob.remove(anchor)
    mob.baseline = anchor.get_bottom()[1] - mob.get_bottom()[1]
    mob.tight = text[:1] in ":;,."
    return mob


def tex(source: str, scale: float = 1.0, color: str = FG) -> MathTex:
    """Maths in LaTeX, with the same ``baseline`` attribute as ``label``."""
    mob = MathTex(r"\mathrm{H}", source, color=color).scale(scale)
    anchor = mob[0]
    mob.remove(anchor)
    mob.baseline = anchor.get_bottom()[1] - mob.get_bottom()[1]
    mob.tight = False
    return mob


def inline(*parts: VMobject, gap: float = 0.18) -> VGroup:
    """Set words and maths next to each other on one baseline."""
    for prev, part in zip(parts, parts[1:]):
        part.next_to(prev, RIGHT, buff=0.04 if part.tight else gap)
        part.shift(UP * (prev.get_bottom()[1] + prev.baseline - part.get_bottom()[1] - part.baseline))
    return VGroup(*parts)


# ---------------------------------------------------------------------------
# SDE helpers
# ---------------------------------------------------------------------------


@dataclass
class SDESpec:
    """A scalar SDE ``dX_t = f(X_t, t) dt + g(X_t, t) dW_t``."""

    drift: Callable[[np.ndarray, float], np.ndarray]
    diffusion: Callable[[np.ndarray, float], np.ndarray]


def euler_maruyama(
    sde: SDESpec,
    x0: float,
    t0: float,
    t1: float,
    num_steps: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate one path with Euler–Maruyama.

    Returns:
        Times and states, both of shape ``(num_steps + 1,)``.
    """
    times = np.linspace(t0, t1, num_steps + 1)
    dt = times[1] - times[0]
    xs = np.zeros_like(times)
    xs[0] = x0
    for k in range(num_steps):
        t = times[k]
        x = xs[k]
        drift_val = sde.drift(np.array([x]), t)[0]
        diff_val = sde.diffusion(np.array([x]), t)[0]
        dw = rng.normal(loc=0.0, scale=np.sqrt(dt))
        xs[k + 1] = x + drift_val * dt + diff_val * dw
    return times, xs


def make_ou_sde(kappa: float = 1.0, theta: float = 0.0, sigma: float = 1.0) -> SDESpec:
    """The Ornstein–Uhlenbeck SDE ``dX_t = kappa (theta - X_t) dt + sigma dW_t``."""

    def drift(x: np.ndarray, t: float) -> np.ndarray:
        return kappa * (theta - x)

    def diffusion(x: np.ndarray, t: float) -> np.ndarray:
        return np.full_like(x, sigma)

    return SDESpec(drift=drift, diffusion=diffusion)


# ---------------------------------------------------------------------------
# Mobject builders
# ---------------------------------------------------------------------------


def plot_frame(x_length: float, y_length: float, center: np.ndarray) -> tuple[Axes, Line, Line]:
    """Time on ``[0, 1]`` against state on ``[-3, 3]``: coordinates, time axis, state axis."""
    axes = Axes(
        x_range=[0, 1.0, 0.1],
        y_range=[-3, 3, 1],
        x_length=x_length,
        y_length=y_length,
        tips=False,
        axis_config={"include_ticks": False},
    ).move_to(center)
    corner = axes.c2p(0, -3)
    lines = [
        Line(corner, end, stroke_color=MUTED, stroke_width=AXES_STROKE_WIDTH)
        for end in (axes.c2p(1.0, -3), axes.c2p(0, 3))
    ]
    for line in lines:
        line.set_cap_style(CapStyleType.ROUND)
    return axes, lines[0], lines[1]


def polyline(points: list[np.ndarray], color: str, width: float, opacity: float = 1.0) -> VMobject:
    path = VMobject(stroke_color=color, stroke_width=width, stroke_opacity=opacity)
    path.set_points_as_corners(points)
    path.joint_type = LineJointType.ROUND
    return path


def sweep_arrow(start: np.ndarray, end: np.ndarray, angle: float, color: str) -> CurvedArrow:
    """A transition drawn as one curved arrow from a state to a later time."""
    return CurvedArrow(
        start,
        end,
        angle=angle,
        color=color,
        stroke_width=ARROW_STROKE_WIDTH,
        tip_length=ARROW_TIP_LENGTH,
    )


def direct_samples(axes: Axes) -> list[tuple[CurvedArrow, VGroup]]:
    """One-step transitions from ``x_0 = 0`` to four times, each with ten samples."""
    times = [0.25, 0.5, 0.75, 1.0]
    colors = color_gradient([PRIMARY, SECONDARY], len(times))
    rng = np.random.default_rng(7)
    end_offset = 0.03  # stop the arrow short of the sample column
    steps = []
    for t_val, color in zip(times, colors):
        std = 0.6 * np.sqrt(t_val + 1e-6)
        samples = rng.normal(0, std, size=10)
        dots = VGroup(*[Dot(axes.c2p(t_val, s), color=color, radius=0.04) for s in samples])
        arrow = sweep_arrow(axes.c2p(0.0, 0.0), axes.c2p(max(t_val - end_offset, 0.02), 0.0), -0.85, color)
        steps.append((arrow, dots))
    return steps


# ---------------------------------------------------------------------------
# Scene: Euler–Maruyama, step by step, then at a fine step size
# ---------------------------------------------------------------------------


class EulerMaruyama(Scene):
    """Euler–Maruyama simulation of an SDE: a few coarse steps, then the fine grid."""

    def construct(self) -> None:
        axes, time_axis, state_axis = plot_frame(10, 4.6, DOWN * 0.4)
        x_label = inline(label("Time", AXIS_LABEL_SIZE, MUTED), tex("t", AXIS_TEX_SCALE, MUTED))
        x_label.next_to(time_axis, DOWN, buff=0.25)
        y_label = inline(label("State", AXIS_LABEL_SIZE, MUTED), tex("x", AXIS_TEX_SCALE, MUTED))
        y_label.next_to(state_axis, LEFT, buff=0.25)
        self.add(state_axis, time_axis, x_label, y_label)

        discretise_text = inline(
            label("Discretise time:", TITLE_SIZE), tex(r"t=0, \Delta t, 2\Delta t, \dots", TITLE_TEX_SCALE)
        )
        recursive_text = inline(
            label("Each", color=ANNOTATION),
            tex("x_{k+1}", color=ANNOTATION),
            label("needs", color=ANNOTATION),
            tex("x_k", color=ANNOTATION),
            label(": iterate step by step.", color=ANNOTATION),
        )
        discretise_text.to_edge(UP, buff=0.35)
        recursive_text.next_to(discretise_text, DOWN, buff=0.2)
        self.play(FadeIn(discretise_text), FadeIn(recursive_text))

        sde = make_ou_sde(kappa=1.2, theta=0.0, sigma=0.8)
        x0, t0, t1 = 0.0, 0.0, 1.0
        num_steps_dense = 120
        stretch = 10.0  # the grid starts ten times coarser than the fine step size

        times_dense, xs_dense = euler_maruyama(sde, x0, t0, t1, num_steps_dense, np.random.default_rng(42))

        # One grid line per fine time step, first spread out to the coarse spacing.
        y_bottom = axes.c2p(0, -3)[1]
        y_top = axes.c2p(0, 3)[1]
        x_left = axes.c2p(0, 0)[0]
        x_right = axes.c2p(1.0, 0)[0]
        dense_x = np.array([axes.c2p(t, 0)[0] for t in times_dense])
        coarse_x = x_left + stretch * (dense_x - x_left)
        grid = VGroup(
            *[
                Line(
                    [x, y_bottom, 0],
                    [x, y_top, 0],
                    stroke_color=MUTED,
                    stroke_width=GRID_STROKE_WIDTH,
                    stroke_opacity=0.0,
                )
                for x in coarse_x
            ]
        )
        visible = [line for line, x in zip(grid, coarse_x) if x < x_right - 1e-6]
        for line in visible:
            line.set_stroke(opacity=GRID_INITIAL_OPACITY)
        self.add(grid)

        indicator_y = y_top - 0.2
        dt_arrow = DoubleArrow(
            start=[coarse_x[0], indicator_y, 0],
            end=[coarse_x[1], indicator_y, 0],
            color=ANNOTATION,
            stroke_width=CALLOUT_STROKE_WIDTH,
            tip_length=0.14,
            buff=0,  # the arrowheads land on the grid lines
        )
        dt_label = tex(r"\Delta t", AXIS_TEX_SCALE, ANNOTATION).next_to(dt_arrow, UP, buff=0.1)
        self.play(FadeIn(VGroup(*visible)), FadeIn(dt_arrow), FadeIn(dt_label))

        # A coarse path whose vertices lie on the visible grid lines.
        num_steps_coarse = len(visible) - 1
        _, xs_coarse = euler_maruyama(
            sde,
            x0,
            t0,
            float(times_dense[num_steps_coarse]),
            num_steps_coarse,
            np.random.default_rng(42),
        )
        coarse_points = [
            np.array([coarse_x[j], axes.c2p(0, xs_coarse[j])[1], 0.0]) for j in range(num_steps_coarse + 1)
        ]
        segments = VGroup(
            *[
                Line(start, end, stroke_color=PRIMARY, stroke_width=PATH_STROKE_WIDTH)
                for start, end in zip(coarse_points, coarse_points[1:])
            ]
        )
        dots = VGroup(*[Dot(point, radius=0.05, color=PRIMARY) for point in coarse_points])
        self.play(FadeIn(dots[0]))

        # The first steps show an arrow from x_k to x_{k+1}; the rest follow quickly.
        for i, segment in enumerate(segments):
            end_dot = dots[i + 1]
            if i < 5:
                arrow = CurvedArrow(
                    segment.get_start(),
                    segment.get_end(),
                    color=ANNOTATION,
                    stroke_width=CALLOUT_STROKE_WIDTH,
                    tip_length=0.15,
                )
                self.play(Create(arrow), run_time=0.3)
                self.play(FadeOut(arrow), Create(segment), FadeIn(end_dot), run_time=0.4)
            else:
                self.play(Create(segment), FadeIn(end_dot), run_time=0.1)
        self.wait(0.6)
        self.play(FadeOut(segments), FadeOut(dots), FadeOut(dt_arrow), FadeOut(dt_label))

        # Squeeze the grid to the fine spacing. A line shows only inside the plot.
        def squeeze(mob: VGroup, alpha: float) -> None:
            opacity = GRID_INITIAL_OPACITY + alpha * (GRID_FINAL_OPACITY - GRID_INITIAL_OPACITY)
            for line, x_from, x_to in zip(mob, coarse_x, dense_x):
                x = x_from + alpha * (x_to - x_from)
                line.put_start_and_end_on([x, y_bottom, 0], [x, y_top, 0])
                line.set_stroke(opacity=opacity if x <= x_right + 1e-6 else 0.0)

        self.play(UpdateFromAlphaFunc(grid, squeeze), run_time=2.0)
        self.play(FadeOut(discretise_text), FadeOut(recursive_text))

        num_dense_paths = 5
        dense_states = [xs_dense]
        for idx in range(1, num_dense_paths):
            _, xs_path = euler_maruyama(sde, x0, t0, t1, num_steps_dense, np.random.default_rng(42 + idx))
            dense_states.append(xs_path)
        dense_colors = color_gradient([PRIMARY, SECONDARY], num_dense_paths)
        dense_paths = [
            polyline([axes.c2p(t, x) for t, x in zip(times_dense, xs_path)], color, PATH_STROKE_WIDTH)
            for xs_path, color in zip(dense_states, dense_colors)
        ]
        self.play(*[Create(path) for path in dense_paths], run_time=1.4)
        self.play(FadeOut(grid))
        self.wait(0.8)


# ----------------------------------------------------------------------
# Scene: many trajectories, their density over time, one-step sampling
# ----------------------------------------------------------------------


class EnsemblePathsToDensity(Scene):
    """Many paths from one start, the density they form at each time, then direct samples."""

    def construct(self) -> None:
        axes, time_axis, state_axis = plot_frame(10, 4.6, DOWN * 0.4)
        x_label = inline(label("Time", AXIS_LABEL_SIZE, MUTED), tex("t", AXIS_TEX_SCALE, MUTED))
        x_label.next_to(time_axis, DOWN, buff=0.25)
        y_label = inline(label("State", AXIS_LABEL_SIZE, MUTED), tex("x", AXIS_TEX_SCALE, MUTED))
        y_label.next_to(state_axis, LEFT, buff=0.25)
        self.add(state_axis, time_axis, x_label, y_label)

        sde = make_ou_sde(kappa=1.2, theta=0.0, sigma=0.8)
        x0, t0, t1 = 0.0, 0.0, 1.0
        num_steps = 300
        num_paths = 50

        rng = np.random.default_rng(123)
        paths = []
        all_xs = []
        for _ in range(num_paths):
            times, xs = euler_maruyama(sde, x0, t0, t1, num_steps, rng)
            paths.append(
                polyline(
                    [axes.c2p(t, x) for t, x in zip(times, xs)],
                    PRIMARY,
                    ENSEMBLE_STROKE_WIDTH,
                    opacity=0.35,
                )
            )
            all_xs.append(xs)
        xs_matrix = np.asarray(all_xs)  # (num_paths, num_steps + 1)
        ensemble = VGroup(*paths)

        self.play(LaggedStart(*[Create(path) for path in paths], lag_ratio=0.02, run_time=1.4))
        self.wait(0.8)
        self.play(
            LaggedStart(
                *[path.animate.set_stroke(color=MUTED, opacity=0.25) for path in paths],
                lag_ratio=0.02,
                run_time=0.6,
            )
        )

        # The density of the paths at time ``current_t``, drawn as a slice across the plot.
        current_t = ValueTracker(1.0)
        y_vals = np.linspace(-3, 3, 200)
        half_width = 0.15
        y_bottom = axes.c2p(0, -3)[1]
        y_top = axes.c2p(0, 3)[1]
        y_pix = np.array([axes.c2p(0, y)[1] for y in y_vals])

        def density_outline(t: float) -> list[np.ndarray]:
            idx = int(np.clip(round((t - t0) / (t1 - t0) * num_steps), 0, num_steps))
            samples = xs_matrix[:, idx]
            bandwidth = 1.06 * (np.std(samples) + 1e-6) * len(samples) ** (-1 / 5) + 1e-3
            z = (y_vals[:, None] - samples[None, :]) / bandwidth
            dens = np.exp(-0.5 * z**2).mean(axis=1) / (bandwidth * np.sqrt(2 * np.pi))
            dens /= dens.max() + 1e-8
            x = axes.c2p(t, 0.0)[0]
            left = [np.array([x - half_width * d, y, 0.0]) for d, y in zip(dens, y_pix)]
            right = [np.array([x + half_width * d, y, 0.0]) for d, y in zip(dens, y_pix)]
            return [*left, *right[::-1], left[0]]

        slice_line = Line(axes.c2p(1.0, -3), axes.c2p(1.0, 3), stroke_color=PRIMARY, stroke_width=1.5)
        density = VMobject(stroke_color=PRIMARY, stroke_width=1.5, fill_color=PRIMARY, fill_opacity=0.85)
        density.set_points_as_corners(density_outline(1.0))
        density_slice = VGroup(slice_line, density).set_z_index(2)

        words = label("Distribution at")
        equals = tex("t =")
        title_row = inline(words, equals)
        t_value = DecimalNumber(1.00, num_decimal_places=2, font_size=48, color=FG)
        t_value.next_to(equals, RIGHT, buff=0.2)
        t_value.shift(UP * (equals.get_bottom()[1] + equals.baseline - t_value.get_bottom()[1]))
        subtitle = tex(r"p(x_t\mid x_0;\,\Delta t)")
        subtitle.next_to(VGroup(title_row, t_value), DOWN, buff=0.14)
        t_label = VGroup(title_row, t_value, subtitle)
        label_y = y_top + 0.25 + t_label.height / 2
        label_x_max = config.frame_width / 2 - 0.5 - t_label.width / 2

        def place_label(group: VGroup) -> None:
            t = float(current_t.get_value())
            t_value.set_value(t)
            x = float(np.clip(axes.c2p(t, 0)[0], -label_x_max, label_x_max))
            group.move_to([x, label_y, 0])

        def place_slice(group: VGroup) -> None:
            t = float(current_t.get_value())
            x = axes.c2p(t, 0)[0]
            slice_line.put_start_and_end_on([x, y_bottom, 0], [x, y_top, 0])
            density.set_points_as_corners(density_outline(t))

        place_label(t_label)
        self.play(FadeIn(density_slice), FadeIn(t_label))
        density_slice.add_updater(place_slice)
        t_label.add_updater(place_label)

        # Sweep the slice across time; the density is recomputed on every frame.
        self.play(current_t.animate.set_value(0.02), run_time=1.6)
        self.play(current_t.animate.set_value(0.9), run_time=1.6)
        self.play(current_t.animate.set_value(0.5), run_time=1.2)
        self.wait(0.6)

        density_slice.clear_updaters()
        t_label.clear_updaters()
        self.play(FadeOut(density_slice), FadeOut(t_label), FadeOut(ensemble))

        # One-step sampling: no path in between, samples appear directly at the target time.
        title = label("One-step sampling at arbitrary time", TITLE_SIZE).to_edge(UP, buff=0.35)
        formula = tex(r"x_t \sim p_\theta(x_t \mid x_s;\, \Delta t)", TITLE_TEX_SCALE)
        formula.next_to(title, DOWN, buff=0.18)
        self.play(FadeIn(title), FadeIn(formula))

        start_dot = Dot(axes.c2p(0.0, 0.0), color=ANNOTATION, radius=0.07).set_z_index(3)
        self.play(FadeIn(start_dot))

        for arrow, dots in direct_samples(axes):
            self.play(
                Create(arrow),
                LaggedStart(*[FadeIn(dot) for dot in dots], lag_ratio=0.05, run_time=0.6),
            )
            self.wait(0.2)

        self.wait(0.8)


class EnsemblePathsToDensityFinalFrame(Scene):
    """The last frame of ``EnsemblePathsToDensity`` at half height and without text, for stills."""

    def construct(self) -> None:
        axes, time_axis, state_axis = plot_frame(10, 2.5, np.zeros(3))
        self.add(state_axis, time_axis)
        self.add(Dot(axes.c2p(0.0, 0.0), color=ANNOTATION, radius=0.07).set_z_index(3))
        for arrow, dots in direct_samples(axes):
            self.add(arrow, dots)
        self.wait(0.1)


# ----------------------------------------------------------------------
# Scene: one step against two steps, and the distributions to match
# ----------------------------------------------------------------------


class ChapmanKolmogorovConsistency(Scene):
    """The flow property as a picture.

    Top: one arrow from ``s`` to ``u`` and the samples at ``u``. Bottom: two arrows,
    ``s`` to ``t`` to ``u``, and the samples at ``t`` and at ``u``. The samples then turn
    into densities, and an arrow on the right marks the two densities at ``u`` to match.
    """

    def construct(self) -> None:
        # Each panel stacks, from the top: title, plot, tick labels, axis label.
        axes_top, time_top, state_top = plot_frame(7.4, 1.8, np.array([-0.75, 2.13, 0.0]))
        axes_bot, time_bot, state_bot = plot_frame(7.4, 1.8, np.array([-0.75, -1.72, 0.0]))
        self.add(time_top, state_top, time_bot, state_bot)

        s, t, u = 0.0, 0.5, 1.0  # positions on the plot
        s_actual, t_actual, u_actual = 0.0, 0.4, 1.0  # times used for the samples

        def ticks(axes: Axes) -> tuple[VGroup, float]:
            group = VGroup()
            for position, symbol in ((s, "s"), (t, "t"), (u, "u")):
                group.add(
                    Line(
                        axes.c2p(position, -3),
                        axes.c2p(position, -2.75),
                        stroke_color=MUTED,
                        stroke_width=AXES_STROKE_WIDTH,
                    )
                )
            baseline = axes.c2p(0, -3)[1] - 0.5
            for position, symbol in ((s, "s"), (t, "t"), (u, "u")):
                mark = tex(symbol, AXIS_TEX_SCALE)
                mark.move_to([axes.c2p(position, 0)[0], 0, 0])
                mark.shift(UP * (baseline - mark.get_bottom()[1] - mark.baseline))
                group.add(mark)
            return group, baseline

        ticks_top, baseline_top = ticks(axes_top)
        ticks_bot, baseline_bot = ticks(axes_bot)

        for state_axis in (state_top, state_bot):
            y_label = inline(label("State", AXIS_LABEL_SIZE, MUTED), tex("x", AXIS_TEX_SCALE, MUTED))
            self.add(y_label.next_to(state_axis, LEFT, buff=0.25))
        for time_axis, baseline in ((time_top, baseline_top), (time_bot, baseline_bot)):
            x_label = label("Time", AXIS_LABEL_SIZE, MUTED)
            x_label.move_to([time_axis.get_center()[0], baseline - 0.25 - x_label.height / 2, 0])
            self.add(x_label)

        sub_top = inline(
            label("One-step:", PANEL_TITLE_SIZE), tex(r"x_u \sim p_\theta(x_u\mid x_s;\,u-s)", PANEL_TEX_SCALE)
        )
        sub_bot = inline(
            label("Two-step:", PANEL_TITLE_SIZE),
            tex(
                r"x_u \sim \textstyle\int p_\theta(x_u\mid x_t;\,u-t)\,p_\theta(x_t\mid x_s;\,t-s)"
                r"\,\mathrm{d}x_t",
                PANEL_TEX_SCALE,
            ),
        )
        sub_top.next_to(state_top.get_end(), UP, buff=0.22).set_x(time_top.get_center()[0])
        sub_bot.next_to(state_bot.get_end(), UP, buff=0.22)
        # The two-step line is wider than its panel: centre it between the left margin and the
        # comparison arrow on the right, which it must not reach.
        sub_bot.set_x((-config.frame_width / 2 + 0.35 + COMPARISON_X - 0.35) / 2)
        self.play(FadeIn(sub_top), FadeIn(sub_bot))
        self.play(FadeIn(ticks_top), FadeIn(ticks_bot))

        # ===== Model: a transition that deliberately breaks the flow property =====
        kappa, sigma = 1.2, 0.8
        lam = 0.7
        x_s = 0.0
        rng = np.random.default_rng(123)

        def a_of_dt(dt: float) -> float:
            # OU contraction raised to (1 + c * lam): a mild semigroup violation.
            return float(np.exp(-kappa * dt) ** (1.0 + 0.35 * lam))

        def v_of_dt(dt: float) -> float:
            # A blend of the OU variance (semigroup) and the Brownian one (not).
            v_ou = (sigma**2 / (2.0 * kappa)) * (1.0 - np.exp(-2.0 * kappa * dt))
            v_bm = (sigma**2) * dt
            return float((1.0 - lam) * v_ou + lam * v_bm)

        def bimodal(dt: float, n: int, low: float, high: float) -> np.ndarray:
            mean, std = a_of_dt(dt) * x_s, np.sqrt(max(v_of_dt(dt), 1e-9))
            n1 = n // 2
            return np.concatenate([mean + std * rng.normal(size=n1) + low, mean + std * rng.normal(size=n - n1) + high])

        def sample_one_step(n: int) -> np.ndarray:
            return bimodal(u_actual - s_actual, n, -1.0, 1.2)

        def sample_two_step(n: int) -> tuple[np.ndarray, np.ndarray]:
            # Both columns are one-step samples from s: the picture needs the two time
            # points, not a faithful composition.
            x_t = bimodal(t_actual - s_actual, n, -0.9, 1.1)
            x_u = bimodal(u_actual - s_actual, n, -1.0, 1.2)
            return x_t, x_u

        # ===== Stage 1: arrows and samples =====
        n_vis = 14
        dot_top_s = Dot(axes_top.c2p(s, x_s), color=ANNOTATION, radius=0.07).set_z_index(3)
        dot_bot_s = Dot(axes_bot.c2p(s, x_s), color=ANNOTATION, radius=0.07).set_z_index(3)

        arr_top = sweep_arrow(axes_top.c2p(s, 0.0), axes_top.c2p(u - 0.03, 0.0), -0.7, PRIMARY)
        dots_top_u = VGroup(*[Dot(axes_top.c2p(u, y), color=PRIMARY, radius=0.04) for y in sample_one_step(n_vis)])
        self.play(FadeIn(dot_top_s), FadeIn(dot_bot_s))

        arr_b1 = sweep_arrow(axes_bot.c2p(s, 0.0), axes_bot.c2p(t - 0.02, 0.0), 0.8, SECONDARY)
        arr_b2 = sweep_arrow(axes_bot.c2p(t, 0.0), axes_bot.c2p(u - 0.03, 0.0), 0.8, SECONDARY)
        xt, xu = sample_two_step(n_vis)
        dots_bot_t = VGroup(*[Dot(axes_bot.c2p(t, y), color=SECONDARY, radius=0.04) for y in xt])
        dots_bot_u = VGroup(*[Dot(axes_bot.c2p(u, y), color=SECONDARY, radius=0.04) for y in xu])

        self.play(Create(arr_top))
        self.play(LaggedStart(*[FadeIn(d) for d in dots_top_u], lag_ratio=0.05, run_time=0.5))
        self.play(Create(arr_b1))
        self.play(LaggedStart(*[FadeIn(d) for d in dots_bot_t], lag_ratio=0.05, run_time=0.5))
        self.play(Create(arr_b2))
        self.play(LaggedStart(*[FadeIn(d) for d in dots_bot_u], lag_ratio=0.05, run_time=0.5))
        self.wait(0.4)

        # ===== Stage 2: the samples become densities =====
        y_grid = np.linspace(-3.0, 3.0, 161)
        ys_center = 0.5 * (y_grid[:-1] + y_grid[1:])
        lobe_width, eps = 0.04, 1e-6

        def kde_density(samples: np.ndarray, bw: float) -> np.ndarray:
            z = (ys_center[:, None] - samples[None, :]) / (bw + eps)
            dens = np.exp(-0.5 * z**2).mean(axis=1) / (np.sqrt(2 * np.pi) * (bw + eps))
            return dens / (dens.sum() * (ys_center[1] - ys_center[0]) + eps)

        n_back = 1500
        d1 = kde_density(sample_one_step(n_back), bw=0.25)
        xt2, xu2 = sample_two_step(n_back)
        dt = kde_density(xt2, bw=0.15)  # a narrower bandwidth for the intermediate density
        d2 = kde_density(xu2, bw=0.25)

        alpha = ValueTracker(0.0)

        def density_patch(axes: Axes, time_pos: float, density: np.ndarray, color: str) -> VMobject:
            patch = VMobject()

            def grow(mob: VMobject) -> None:
                a = alpha.get_value()
                widths = a * lobe_width * density / (density.max() + eps)
                left = [axes.c2p(time_pos - w, y) for w, y in zip(widths, ys_center)]
                right = [axes.c2p(time_pos + w, y) for w, y in zip(widths, ys_center)]
                mob.set_points_as_corners([*left, *right[::-1], left[0]])
                mob.make_smooth()
                mob.set_style(
                    stroke_color=color,
                    stroke_width=1.5,
                    stroke_opacity=0.8 * a,
                    fill_color=color,
                    fill_opacity=0.3 * a,
                )

            grow(patch)
            patch.add_updater(grow)
            return patch

        top_patch = density_patch(axes_top, u, d1, PRIMARY)
        bot_t_patch = density_patch(axes_bot, t, dt, SECONDARY)
        bot_u_patch = density_patch(axes_bot, u, d2, SECONDARY)
        self.add(top_patch, bot_t_patch, bot_u_patch)

        self.play(
            LaggedStart(
                *[
                    LaggedStart(*[FadeOut(d) for d in column], lag_ratio=0.05)
                    for column in (dots_top_u, dots_bot_t, dots_bot_u)
                ],
                lag_ratio=0.15,
            ),
            alpha.animate.set_value(1.0),
            run_time=1.8,
        )
        for patch in (top_patch, bot_t_patch, bot_u_patch):
            patch.clear_updaters()
        self.wait(0.3)

        # ===== Stage 3: the two densities at u, joined by a double-headed arrow =====
        right_x = COMPARISON_X
        top_y = axes_top.c2p(u, 0.0)[1]
        bot_y = axes_bot.c2p(u, 0.0)[1]
        center_y = (top_y + bot_y) / 2
        reach = 0.6  # the arrow spans this fraction of the distance between the densities
        comp_arrow = ArcBetweenPoints(
            np.array([right_x, center_y + (top_y - center_y) * reach, 0]),
            np.array([right_x, center_y + (bot_y - center_y) * reach, 0]),
            angle=-0.5,
            color=ANNOTATION,
            stroke_width=ARROW_STROKE_WIDTH,
        )
        comp_arrow.add_tip(at_start=True, tip_length=ARROW_TIP_LENGTH, tip_width=ARROW_TIP_LENGTH)
        comp_arrow.add_tip(at_start=False, tip_length=ARROW_TIP_LENGTH, tip_width=ARROW_TIP_LENGTH)

        match_txt = Text("Match these\ndistributions", font=FONT, font_size=30, slant="ITALIC", color=FG)
        match_txt.next_to(comp_arrow, RIGHT, buff=0.25)

        self.play(FadeIn(comp_arrow), FadeIn(match_txt))
        self.wait(1.0)
