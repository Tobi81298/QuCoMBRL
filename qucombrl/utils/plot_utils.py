import sys, os

import copy

import matplotlib
import matplotlib.pyplot as plt
from matplotlib import cm
import matplotlib.colors as mcolors
from matplotlib.cm import ScalarMappable
import numpy as np
import io, base64
from PIL import Image
# import ipywidgets as widgets
from IPython.display import display
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas

import qucombrl.utils.utils
import qucombrl.utils.math_utils
from qucombrl.utils.coloring_phase import phase_to_rgb


def set_size(width_pt, fraction=1, subplots=(1, 1)):
    """Setzt die Abbildungsgröße, um Skalierung in LaTeX zu vermeiden."""
    # Breite des Dokuments in Zoll
    fig_width_pt = width_pt * fraction
    inches_per_pt = 1 / 72.27

    # Goldener Schnitt für ästhetische Höhe
    golden_ratio = (5**.5 - 1) / 2

    fig_width_in = fig_width_pt * inches_per_pt
    fig_height_in = fig_width_in * golden_ratio * (subplots[0] / subplots[1])

    return (fig_width_in, fig_height_in)


def create_plot_pp(phase_data, amps, title="PP phase plot", timestep=0.5, set_color_black=False, fig_size=(12, 8), no_plotting=False):
    """
    Create a plot of the phase data with the amplitudes as the alpha channel
    args:   phase_data: 2D array of phase data
            amps: 2D array of amplitudes
            title: title of the plot
            set_color_black: boolean to set the background color to black
            fig_size: size of the figure
            no_plotting: boolean to not show the plot
            timestep: time step in mus
    """

    cmap = copy.copy(plt.get_cmap('hsv'))
    hsv_modified = cm.get_cmap('hsv', 256)

    ## pick values empirically and make each quadrant of same width
    blue2red =hsv_modified(np.linspace(0.65, 1., 256))
    red2yellow = hsv_modified(np.linspace(0.,0.17,256))
    yellow2green = hsv_modified(np.linspace(0.17,0.3, 256))
    green2blue = hsv_modified(np.linspace(0.3, 0.65,256))
    my_map = np.concatenate(( green2blue, blue2red, red2yellow, yellow2green))
    SDcmp = matplotlib.colors.ListedColormap(my_map)

    fig, ax = plt.subplots(figsize=fig_size, sharex=True)  # 1 row, 4 columns


    plot = np.zeros((phase_data.shape[0], phase_data.shape[1], 4))  # Initialize RGBA image
    phase_shifted = math_utils.phase_to_range_0_1(phase_data)

    for i in range(phase_shifted.shape[0]):
        plot[i, :, :] = SDcmp(phase_shifted[i, :])
        plot[i, :, -1] = amps[i, :]

    if no_plotting == False:
        
        ax.imshow(plot, interpolation='nearest', origin='lower', aspect='auto', extent=[0,timestep*int(phase_data.shape[1]),0,timestep*int(phase_data.shape[1])])
        ax.set_title(title)  # Set title for each subplot
        ax.set_ylabel("T in $\mu s$")
        ax.set_xlabel("t in $\mu s$")


        if set_color_black == True:
            ax.set_facecolor('black')
    else:
        plt.close()
        return plot
    
def center_padding(array, pad_value=0):
    # array shape
    N, M = array.shape
    
    result = np.empty_like(array)
    
    for i in range(N):
        row = array[i]
        # Find the non-pad region
        non_pad = row[row != pad_value]
        pad_len = M - len(non_pad)
        
        # Divide padding equally
        pad_before = pad_len // 2
        pad_after = pad_len - pad_before
        
        # Construct the new row
        new_row = np.pad(non_pad, (pad_before, pad_after), mode='constant', constant_values=pad_value)
        result[i] = new_row
    
    return result

def create_plot_ur(
    phase_data, amps,
    timestep=0.5,
    title="UR phase plot",
    set_color_black=False,
    fig_size=(12, 8),
    no_plotting=False,
    phase_constant=True,
    xticks=None,
    yticks=None,
    save_name=None,
    only_xticks=False,
    only_yticks=False,
    xlabel="t in $\mu s$",
    ylabel="T in $\mu s$",
    pad_inches=0.1,
    # NEW: colormap argument
    #   None               -> original phase_to_rgb custom coloring (default)
    #   'twilight'         -> perceptually uniform cyclic, colorblind safe
    #   'twilight_shifted' -> same, dark at 0 and 2pi
    #   'hsv'              -> classic rainbow cyclic
    #   any cyclic matplotlib colormap name or object
    colormap=None,
    ax=None,
    center_time_axis=False,
):
    # --- preprocess ---
    phase_data_centered = center_padding(phase_data)
    amps_centered = center_padding(amps)
    if phase_constant:
        amps_centered[amps_centered != 0] = 1

    # --- apply coloring ---
    if colormap is None:
        # default phase colours
        rgb_image = phase_to_rgb(phase_data_centered)  # shape (H, W, 3)
        alpha = np.expand_dims(amps_centered, axis=-1)
        rgba_image = np.concatenate([rgb_image, alpha], axis=-1)
    else:
        # Matplotlib cyclic colormap path
        # Wrap phase to [0, 2pi] then normalize to [0, 1] so the
        # colormap is genuinely periodic: color(0) == color(2pi)
        cmap_obj = plt.get_cmap(colormap) if isinstance(colormap, str) else colormap
        phase_wrapped = np.mod(phase_data_centered, 2 * np.pi)
        phase_normalized = phase_wrapped / (2 * np.pi)
        rgba_image = cmap_obj(phase_normalized).copy()  # shape (H, W, 4)
        rgba_image[..., 3] = amps_centered               # apply amplitude as alpha

    # --- compute x extent (needed for both no_plotting return and imshow) ---
    N = int(phase_data_centered.shape[1])
    if center_time_axis:
        x_start = -timestep * N / 2
        x_end   =  timestep * N / 2
    else:
        x_start = 0
        x_end   = timestep * N

    # --- plotting or return ---
    if no_plotting:
        return rgba_image, phase_data_centered, timestep

    own_figure = ax is None
    if own_figure:
        fig, ax = plt.subplots(figsize=fig_size)
    else:
        fig = ax.get_figure()
    ax.imshow(
        rgba_image, interpolation="nearest", origin="lower", aspect="auto",
        extent=[
            x_start,
            x_end,
            timestep * np.count_nonzero(phase_data_centered[0]),
            timestep * N,
        ]
    )

    # Manuelle Tick-Positionen setzen
    if xticks is not None:
        ax.set_xticks(xticks)
    if yticks is not None:
        ax.set_yticks(yticks)

    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xlabel(xlabel)

    if only_xticks == True:
        ax.set_xticklabels([])
    if only_yticks == True:
        ax.set_yticklabels([])
    if set_color_black:
        ax.set_facecolor("black")

    # Add colorbar when using matplotlib colormap
    if colormap is not None:
        sm = ScalarMappable(
            cmap=plt.get_cmap(colormap) if isinstance(colormap, str) else colormap,
            norm=mcolors.Normalize(vmin=0, vmax=2 * np.pi)
        )
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=ax, pad=0.02)
        cbar.set_label(r'Phase $\varphi(t)$ (rad)', fontsize=9)
        cbar.set_ticks([0, np.pi / 2, np.pi, 3 * np.pi / 2, 2 * np.pi])
        cbar.set_ticklabels(
            [r'$0$', r'$\pi/2$', r'$\pi$', r'$3\pi/2$', r'$2\pi$'],
            fontsize=8
        )

    if own_figure:
        if save_name is not None:
            plt.savefig(save_name, format='pdf', bbox_inches='tight',
                        pad_inches=pad_inches)
        plt.show()

    return ax

def create_plot_ur_image(phase_data, amps, timestep=0.5, phase_constant=True):
    """Return an RGBA image for later imshow plotting."""
    phase_data_centered = center_padding(phase_data)
    amps_centered = center_padding(amps)

    if phase_constant:
        amps_centered[amps_centered != 0] = 1

    rgb_image = phase_to_rgb(phase_data_centered)
    alpha = np.expand_dims(amps_centered, axis=-1)
    rgba_image = np.concatenate([rgb_image, alpha], axis=-1)

    return rgba_image

def create_two_plots_ur(
    phase_data_left, amps_left,
    phase_data_right, amps_right,
    timestep=0.5,
    titles=("Left plot", "Right plot"),
    fig_size=(6,16),
    set_color_black=False,
    phase_constant=True,
    xticks=None,
    yticks=None,
    fontsize=None,  # Steuert nun die Größe für ALLES im Plot
    rows=1, 
    cols=2
):
    """
    Erstellt zwei UR-Phasenplots mit einer globalen Schriftgröße für alle Textelemente.
    """

    # ---- Compute RGBA images ----
    img_left  = create_plot_ur_image(phase_data_left,  amps_left,
                                     timestep=timestep,
                                     phase_constant=phase_constant)
    img_right = create_plot_ur_image(phase_data_right, amps_right,
                                     timestep=timestep,
                                     phase_constant=phase_constant)

    # ---- Plotting ----
    fig, axes = plt.subplots(rows, cols, figsize=fig_size)

    for ax, img, title in zip(axes, [img_left, img_right], titles):
        ax.imshow(img, interpolation="nearest", origin="lower", aspect="auto", extent=[
            0,
            timestep * int(phase_data_left.shape[1]),
            timestep * np.count_nonzero(phase_data_left[0]),
            timestep * int(phase_data_left.shape[1])
        ])
        
        # Titel und Achsenbeschriftungen mit der gewählten Schriftgröße
        ax.set_title(title, fontsize=fontsize)
        ax.set_xlabel("t in $\mu s$", fontsize=fontsize)
        ax.set_ylabel("T in $\mu s$", fontsize=fontsize)

        # Manuelle Tick-Positionen setzen
        if xticks is not None:
            ax.set_xticks(xticks)
        if yticks is not None:
            ax.set_yticks(yticks)

        # Schriftgröße der Tick-Labels (Zahlen an den Achsen)
        if fontsize is not None:
            ax.tick_params(axis='both', labelsize=fontsize)

        if set_color_black:
            ax.set_facecolor("black")

    plt.tight_layout()
    plt.show()


def interactive_two_plots_ur(
    phase_left_seq, amps_left_seq,
    phase_right_seq, amps_right_seq,
    offsetpoints,
    Tpoints=None,
    timestep=0.5,                 # 1 index = timestep microseconds (e.g. 0.5 µs)
    titles=("Left plot", "Right plot"),
    fig_size=(16, 6),
    set_color_black=False,
    phase_constant=True,
    interval_ms=50,
    repeat=True,
    save_path=None,
    fit_mode="fill",
    layout_mode="horizontal",
    px_per_in=120,
    auto_box_height=False,
    box_height_px=None,
    box_width_px=None,            # NEW: explicitly set width (px) of each plot box (each column)
    origin="lower",
    phase_plot_height_px=180,
    phase_plot_width_scale=1.0,   # 1.0 => same width as top image column; <1 shrinks and centers
    x_axis_start_us=0.0,
    x_axis_end_us=450.0,
    center_pulse=True,            # center nonzero pulse within the fixed x-axis window
    # Horizontal shift of the PHASE LINEPLOT image relative to the upper plots:
    phase_plot_x_shift_px=-35,      # positive => shift right, negative => shift left
    phase_plot_x_shift_px_left=None,   # optional per-side override
    phase_plot_x_shift_px_right=None,  # optional per-side override
):



    n_frames = len(phase_left_seq)
    offsetpoints = np.asarray(offsetpoints)

    if len(offsetpoints) != n_frames:
        raise ValueError("len(offsetpoints) must match number of frames.")
    if not (len(amps_left_seq) == len(phase_right_seq) == len(amps_right_seq) == n_frames):
        raise ValueError("All *_seq inputs must have the same length.")
    if fit_mode not in {"fill", "contain", "cover"}:
        raise ValueError("fit_mode must be one of: 'fill', 'contain', 'cover'.")
    if layout_mode not in {"horizontal", "vertical"}:
        raise ValueError("layout_mode must be one of: 'horizontal', 'vertical'.")
    if origin not in {"lower", "upper"}:
        raise ValueError("origin must be 'lower' or 'upper'.")

    # --- infer number of T options from first frame (if 2D) ---
    ph0 = np.asarray(phase_left_seq[0])
    n_T = int(ph0.shape[0]) if ph0.ndim >= 2 else 1

    if Tpoints is None:
        Tpoints = list(range(n_T))
    else:
        if n_T != 1 and len(Tpoints) != n_T:
            raise ValueError("len(Tpoints) must match number of pulse-length rows in phase_*_seq[i].")

    # --- sample image to get aspect ratio ---
    sample = create_plot_ur_image(
        phase_left_seq[0], amps_left_seq[0],
        timestep=timestep, phase_constant=phase_constant
    )
    H, W = int(sample.shape[0]), int(sample.shape[1])

    # --- sizing / pixel budget ---
    gap_px = 12
    total_h_px = int(fig_size[1] * px_per_in)

    if box_width_px is not None:
        each_w_px = int(box_width_px)
        total_w_px = (each_w_px * 2 + gap_px) if layout_mode == "horizontal" else each_w_px
    else:
        total_w_px = int(fig_size[0] * px_per_in)
        each_w_px = (total_w_px - gap_px) // 2 if layout_mode == "horizontal" else total_w_px

    if box_height_px is not None:
        each_h_px = int(box_height_px)
    elif auto_box_height and fit_mode == "contain":
        each_h_px = max(60, int(each_w_px * (H / W)))
    else:
        each_h_px = total_h_px

    phase_w_px = int(each_w_px * float(phase_plot_width_scale))

    # shift selection (pixels)
    shift_left = int(phase_plot_x_shift_px if phase_plot_x_shift_px_left is None else phase_plot_x_shift_px_left)
    shift_right = int(phase_plot_x_shift_px if phase_plot_x_shift_px_right is None else phase_plot_x_shift_px_right)

    # ---- helper: numpy image -> data URI ----
    def _to_png_data_uri(arr: np.ndarray) -> str:
        arr = np.asarray(arr)

        if origin == "lower":
            arr = np.flipud(arr)

        if np.issubdtype(arr.dtype, np.floating):
            mx = float(np.nanmax(arr)) if arr.size else 1.0
            if mx <= 1.0:
                arr = arr * 255.0
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        elif arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)

        if arr.ndim == 2:
            img = Image.fromarray(arr, mode="L")
        elif arr.ndim == 3 and arr.shape[2] == 3:
            img = Image.fromarray(arr, mode="RGB")
        elif arr.ndim == 3 and arr.shape[2] == 4:
            img = Image.fromarray(arr, mode="RGBA")
        else:
            raise ValueError(f"Unsupported image shape: {arr.shape}")

        bio = io.BytesIO()
        img.save(bio, format="PNG")
        b64 = base64.b64encode(bio.getvalue()).decode("ascii")
        return f"data:image/png;base64,{b64}"

    def _select_phase_row(phase_arr, t_idx: int):
        arr = np.asarray(phase_arr)
        if arr.ndim == 1:
            return arr
        t_idx = int(np.clip(t_idx, 0, arr.shape[0] - 1))
        return arr[t_idx]

    # ---- phase row -> line plot png uri ----
    def _phase_row_to_uri(phase_row_1d: np.ndarray) -> str:
        y_full = np.asarray(phase_row_1d).astype(np.float64)
        n = int(y_full.size)

        # time axis: one index = timestep microseconds
        t_full = float(x_axis_start_us) + np.arange(n) * float(timestep)

        # unwrap only the nonzero region, then place it into y_plot with optional centering
        mask = (y_full != 0)
        y_plot = np.full(n, np.nan, dtype=np.float64)

        if np.any(mask):
            src_idx = np.where(mask)[0]
            y_unwrapped = np.unwrap(y_full[mask])

            if center_pulse:
                first, last = int(src_idx[0]), int(src_idx[-1])
                mid_src = 0.5 * (first + last)
                mid_target = 0.5 * (n - 1)
                shift = int(np.round(mid_target - mid_src))
            else:
                shift = 0

            dst_idx = src_idx + shift
            valid = (dst_idx >= 0) & (dst_idx < n)
            y_plot[dst_idx[valid]] = y_unwrapped[valid]

        # figure size matches the phase plot box (so the PNG aligns visually)
        fig_w_in = max(2.0, phase_w_px / px_per_in)
        fig_h_in = max(1.2, phase_plot_height_px / px_per_in)

        fig = Figure(figsize=(fig_w_in, fig_h_in), dpi=px_per_in)
        canvas = FigureCanvas(fig)
        ax = fig.add_subplot(111)

        ax.plot(t_full, y_plot)

        ax.set_xlim(float(x_axis_start_us), float(x_axis_end_us))
        ax.set_ylabel("phase (rad)")
        ax.set_xlabel("time (µs)")

        # stable margins
        fig.subplots_adjust(left=0.10, right=0.98, bottom=0.28, top=0.95)

        bio = io.BytesIO()
        canvas.print_png(bio)
        b64 = base64.b64encode(bio.getvalue()).decode("ascii")
        return f"data:image/png;base64,{b64}"

    # ---- caches ----
    cache_left_img, cache_right_img = {}, {}
    cache_left_phase, cache_right_phase = {}, {}

    def _left_img_uri(i: int) -> str:
        if i not in cache_left_img:
            img = create_plot_ur_image(
                phase_left_seq[i], amps_left_seq[i],
                timestep=timestep, phase_constant=phase_constant
            )
            cache_left_img[i] = _to_png_data_uri(img)
        return cache_left_img[i]

    def _right_img_uri(i: int) -> str:
        if i not in cache_right_img:
            img = create_plot_ur_image(
                phase_right_seq[i], amps_right_seq[i],
                timestep=timestep, phase_constant=phase_constant
            )
            cache_right_img[i] = _to_png_data_uri(img)
        return cache_right_img[i]

    def _left_phase_uri(i: int, t_idx: int) -> str:
        key = (i, int(t_idx))
        if key not in cache_left_phase:
            row = _select_phase_row(phase_left_seq[i], t_idx)
            cache_left_phase[key] = _phase_row_to_uri(row)
        return cache_left_phase[key]

    def _right_phase_uri(i: int, t_idx: int) -> str:
        key = (i, int(t_idx))
        if key not in cache_right_phase:
            row = _select_phase_row(phase_right_seq[i], t_idx)
            cache_right_phase[key] = _phase_row_to_uri(row)
        return cache_right_phase[key]

    # ---- HTML containers ----
    left_html = widgets.HTML()
    right_html = widgets.HTML()
    left_phase_html = widgets.HTML()
    right_phase_html = widgets.HTML()

    left_img_box = widgets.Box(
        [left_html],
        layout=widgets.Layout(width=f"{each_w_px}px", height=f"{each_h_px}px", flex="0 0 auto")
    )
    right_img_box = widgets.Box(
        [right_html],
        layout=widgets.Layout(width=f"{each_w_px}px", height=f"{each_h_px}px", flex="0 0 auto")
    )

    # phase plots: width scaled and centered under image; overflow hidden prevents cross-column overlap
    left_phase_box = widgets.Box(
        [left_phase_html],
        layout=widgets.Layout(
            width=f"{phase_w_px}px",
            height=f"{phase_plot_height_px}px",
            margin="0 auto",
            flex="0 0 auto"
        )
    )
    right_phase_box = widgets.Box(
        [right_phase_html],
        layout=widgets.Layout(
            width=f"{phase_w_px}px",
            height=f"{phase_plot_height_px}px",
            margin="0 auto",
            flex="0 0 auto"
        )
    )

    # ---- CSS ----
    bg = "#000" if set_color_black else "transparent"
    css = widgets.HTML(f"""
    <style>
      .ur-imgbox {{
        background: {bg};
        overflow: hidden;
        display: flex;
      }}
      .ur-imgbox img {{
        width: 100%;
        height: 100%;
        object-fit: {fit_mode};
        image-rendering: pixelated;
        display: block;
      }}
      .ur-linebox {{
        background: transparent;
        overflow: hidden;
        display: flex;
        justify-content: center;
      }}
      .ur-linebox img {{
        width: 100%;
        height: 100%;
        object-fit: contain;
        display: block;
      }}
    </style>
    """)

    left_img_box.add_class("ur-imgbox")
    right_img_box.add_class("ur-imgbox")
    left_phase_box.add_class("ur-linebox")
    right_phase_box.add_class("ur-linebox")

    # ---- controls ----
    offset_readout = widgets.HTML()
    T_readout = widgets.HTML()

    frame_slider = widgets.IntSlider(
        value=0, min=0, max=n_frames - 1, step=1,
        description="Offset", continuous_update=True
    )

    if n_T <= 1:
        T_slider = widgets.IntSlider(value=0, min=0, max=0, step=1, description="T", disabled=True)
    else:
        T_slider = widgets.IntSlider(value=0, min=0, max=n_T - 1, step=1, description="T", continuous_update=True)

    play = widgets.Play(value=0, min=0, max=n_frames - 1, step=1, interval=interval_ms)
    widgets.jslink((play, "value"), (frame_slider, "value"))

    btn_prev = widgets.Button(description="Prev")
    btn_next = widgets.Button(description="Next")

    def _set_view(frame_i: int, t_idx: int):
        left_html.value  = f'<img src="{_left_img_uri(frame_i)}" />'
        right_html.value = f'<img src="{_right_img_uri(frame_i)}" />'

        # Apply horizontal shift via CSS transform; overflow:hidden ensures no spillover.
        left_phase_html.value = (
            f'<img src="{_left_phase_uri(frame_i, t_idx)}" '
            f'style="transform: translateX({shift_left}px);" />'
        )
        right_phase_html.value = (
            f'<img src="{_right_phase_uri(frame_i, t_idx)}" '
            f'style="transform: translateX({shift_right}px);" />'
        )

        offset_readout.value = f"<b>Offset:</b> {offsetpoints[frame_i]} &nbsp;&nbsp; <b>({frame_i+1}/{n_frames})</b>"
        if n_T <= 1:
            T_readout.value = "<b>T:</b> (single pulse)"
        else:
            T_readout.value = f"<b>T:</b> {Tpoints[int(t_idx)]} &nbsp;&nbsp; <b>(row {int(t_idx)+1}/{n_T})</b>"

    def _step(delta: int):
        i = frame_slider.value + delta
        if repeat:
            i %= n_frames
        else:
            i = max(0, min(n_frames - 1, i))
        frame_slider.value = i

    btn_prev.on_click(lambda _: _step(-1))
    btn_next.on_click(lambda _: _step(+1))
    frame_slider.observe(lambda ch: _set_view(int(ch["new"]), int(T_slider.value)), names="value")
    T_slider.observe(lambda ch: _set_view(int(frame_slider.value), int(ch["new"])), names="value")

    controls = widgets.VBox([
        widgets.HBox([btn_prev, btn_next, play]),
        frame_slider,
        T_slider,
        widgets.HBox([offset_readout, widgets.HTML("&nbsp;&nbsp;"), T_readout]),
    ])

    # ---- layout ----
    left_stack = widgets.VBox(
        [left_img_box, left_phase_box],
        layout=widgets.Layout(width=f"{each_w_px}px", flex="0 0 auto")
    )
    right_stack = widgets.VBox(
        [right_img_box, right_phase_box],
        layout=widgets.Layout(width=f"{each_w_px}px", flex="0 0 auto")
    )

    if layout_mode == "horizontal":
        title_row = widgets.HBox(
            [
                widgets.HTML(f"<b>{titles[0]}</b>", layout=widgets.Layout(width=f"{each_w_px}px")),
                widgets.HTML(f"<b>{titles[1]}</b>", layout=widgets.Layout(width=f"{each_w_px}px")),
            ],
            layout=widgets.Layout(gap=f"{gap_px}px", width=f"{total_w_px}px")
        )

        content_row = widgets.HBox(
            [left_stack, right_stack],
            layout=widgets.Layout(
                gap=f"{gap_px}px",
                width=f"{total_w_px}px",
                justify_content="space-between"
            )
        )
        ui = widgets.VBox([css, controls, title_row, content_row])
    else:
        ui = widgets.VBox([
            css, controls,
            widgets.HTML(f"<b>{titles[0]}</b>"),
            left_stack,
            widgets.HTML(f"<b>{titles[1]}</b>"),
            right_stack
        ])

    display(ui)
    _set_view(0, int(T_slider.value))

    return {
        "ui": ui,
        "frame_slider": frame_slider,
        "T_slider": T_slider,
        "play": play,
        "img_shape": (H, W),
        "layout_px": {
            "each_w_px": each_w_px,
            "each_h_px": each_h_px,
            "phase_w_px": phase_w_px,
            "phase_plot_height_px": phase_plot_height_px,
            "total_w_px": total_w_px,
            "gap_px": gap_px,
        },
        "phase_shift_px": {"left": shift_left, "right": shift_right},
    }
