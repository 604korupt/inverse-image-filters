import os
import numpy as np
from PIL import Image
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.widgets import Button, RadioButtons

from pipeline import (
    NAMED_KERNELS, DISPLAY_LABELS, KERNEL_COLORS,
    ACTIVATIONS, ACTIVATION_COLORS,
    FILTER_TYPES, FILTER_COLORS,
    IMAGE_PATHS,
    TARGET_BRIGHTNESS, TARGET_CONTRAST, TARGET_TINT_R, TARGET_TINT_G, TARGET_TINT_B,
    CONV_LR, COLOR_LR, MAX_COLOR_STEPS, MAX_CONV_STEPS, DOWNSAMPLE,
    BG, FG, GRID_COL, BTN_COL, BTN_HOV,
    act_forward,
    apply_filter_raw, apply_filter, color_grad_step,
    apply_conv_filter_raw, apply_conv_filter, conv_grad_step,
    verify_gradients, verify_conv_gradients,
)

current = os.path.dirname(os.path.realpath(__file__))

class FilterApp:
    def __init__(self, images):
        self.images = images
        self.image_names = list(images.keys())
        self.current_image_name = self.image_names[0]
        self.current_act = 'identity'
        self.current_filter_type = 'Filter'

        self.playing = {name: False for name in list(NAMED_KERNELS.keys()) + ['color']}
        self._reset_state()
        self._build_ui()
        self._full_render()

    def _load_scene(self):
        name = self.current_image_name
        inp = self.images[name]['input']
        gray = self.images[name]['gray']
        tgt_color = apply_filter_raw(inp, TARGET_BRIGHTNESS, TARGET_CONTRAST,
                                      TARGET_TINT_R, TARGET_TINT_G, TARGET_TINT_B)
        h, w, _ = inp.shape
        ys = list(range(0, h, DOWNSAMPLE))
        xs = list(range(0, w, DOWNSAMPLE))
        ys2 = list(range(1, h - 1, DOWNSAMPLE))
        xs2 = list(range(1, w - 1, DOWNSAMPLE))
        tgt_convs = {k: apply_conv_filter_raw(gray, v) for k, v in NAMED_KERNELS.items()}
        return inp, gray, tgt_color, ys, xs, ys2, xs2, tgt_convs

    def _reset_state(self):
        (self.input_img, self.img_gray, self.target_color,
         self.ys, self.xs, self.ys2, self.xs2, self.tgt_convs) = self._load_scene()

        self.brightness = 1.0
        self.contrast = 1.0
        self.tint_r = 1.0
        self.tint_g = 1.0
        self.tint_b = 1.0
        self.color_loss = []
        self.color_steps = 0

        self.kernels = {k: np.array([0, 0, 0, 0, 1, 0, 0, 0, 0], dtype=np.float32) for k in NAMED_KERNELS}
        self.conv_loss = {k: [] for k in NAMED_KERNELS}
        self.conv_steps = {k: 0 for k in NAMED_KERNELS}

    def _build_ui(self):
        matplotlib.rcParams['toolbar'] = 'None'
        self.fig = plt.figure(figsize=(15, 7.5), dpi=100, facecolor=BG)
        self.suptitle = self.fig.suptitle(
            'Gradient Descent Image Filters', fontsize=12, color=FG, y=0.97)

        gs = gridspec.GridSpec(4, 4, figure=self.fig,
                                left=0.04, right=0.98, top=0.91, bottom=0.22,
                                hspace=0.55, wspace=0.35)

        self.ax_in = self.fig.add_subplot(gs[0, 0])
        self.ax_tgt_c = self.fig.add_subplot(gs[0, 1])
        self.ax_out_c = self.fig.add_subplot(gs[0, 2])
        self.ax_loss_c = self.fig.add_subplot(gs[0, 3])

        self.ax_tgt_k = {}
        self.ax_out_k = {}
        self.ax_loss_k = {}
        for col, kname in enumerate(NAMED_KERNELS):
            self.ax_tgt_k[kname] = self.fig.add_subplot(gs[1, col])
            self.ax_out_k[kname] = self.fig.add_subplot(gs[2, col])
            self.ax_loss_k[kname] = self.fig.add_subplot(gs[3, col])

        for ax in [self.ax_in, self.ax_tgt_c, self.ax_out_c] + \
                  list(self.ax_tgt_k.values()) + list(self.ax_out_k.values()):
            ax.set_facecolor(BG)
        for ax in [self.ax_loss_c] + list(self.ax_loss_k.values()):
            ax.set_facecolor(BG)
            ax.tick_params(colors=FG, labelsize=6)
            for spine in ax.spines.values():
                spine.set_color(GRID_COL)

        bh = 0.038
        by_bot = 0.095

        def _row(cx, by):
            return [
                self.fig.add_axes([cx - 0.055, by, 0.060, bh]),
                self.fig.add_axes([cx + 0.025, by, 0.050, bh]),
            ]

        emboss_cx = 0.125
        sobel_cx = 0.375
        edge_cx = 0.625

        e_axes = _row(emboss_cx, by_bot)
        s_axes = _row(sobel_cx, by_bot)
        d_axes = _row(edge_cx, by_bot)

        self.btn_emboss = [self._make_toggle_btn(e_axes[0]), self._make_btn(e_axes[1], '↺')]
        self.btn_sobel = [self._make_toggle_btn(s_axes[0]), self._make_btn(s_axes[1], '↺')]
        self.btn_edge = [self._make_toggle_btn(d_axes[0]), self._make_btn(d_axes[1], '↺')]

        for ax in e_axes + s_axes + d_axes:
            ax.set_facecolor(BG)

        self.fig.text(emboss_cx - 0.075, by_bot + bh + 0.005, 'Emboss', color=FG, fontsize=7, ha='center')
        self.fig.text(sobel_cx - 0.075, by_bot + bh + 0.005, 'Sobel', color=FG, fontsize=7, ha='center')
        self.fig.text(edge_cx - 0.075, by_bot + bh + 0.005, 'Edge', color=FG, fontsize=7, ha='center')

        for kname, btns in zip(NAMED_KERNELS, [self.btn_emboss, self.btn_sobel, self.btn_edge]):
            def make_handlers(k, b):
                b[0].on_clicked(lambda e, _k=k: self._toggle(_k))
                b[1].on_clicked(lambda e, _k=k: self._reset_one(_k))
            make_handlers(kname, btns)

        ax_scene = self.fig.add_axes([0.815, 0.580, 0.13, 0.105])
        ax_scene.set_facecolor(BG)
        self.radio_scene = RadioButtons(ax_scene, self.image_names, activecolor='#7777ff')
        for lbl in self.radio_scene.labels:
            lbl.set_color(FG)
            lbl.set_fontsize(8)
        self.radio_scene.on_clicked(self._on_scene)
        self.fig.text(0.880, 0.693, 'Scene:', color='#aaaacc', fontsize=8, ha='center')

        ax_act = self.fig.add_axes([0.815, 0.360, 0.13, 0.170])
        ax_act.set_facecolor(BG)
        self.radio_act = RadioButtons(ax_act, ACTIVATIONS, activecolor='#7777ff')
        for lbl in self.radio_act.labels:
            lbl.set_color(FG)
            lbl.set_fontsize(7)
        self.radio_act.on_clicked(self._on_activation)
        self.fig.text(0.880, 0.538, 'Activation:', color='#aaaacc', fontsize=8, ha='center')

        ax_filt = self.fig.add_axes([0.815, 0.220, 0.13, 0.105])
        ax_filt.set_facecolor(BG)
        self.radio_filt = RadioButtons(ax_filt, FILTER_TYPES, activecolor='#7777ff')
        for lbl in self.radio_filt.labels:
            lbl.set_color(FG)
            lbl.set_fontsize(7)
        self.radio_filt.on_clicked(self._on_filter_type)
        self.fig.text(0.880, 0.332, 'Filter type:', color='#aaaacc', fontsize=8, ha='center')

        c_cx = 0.855
        c_by = 0.130
        c_axes = [
            self.fig.add_axes([c_cx - 0.035, c_by, 0.060, bh]),
            self.fig.add_axes([c_cx + 0.035, c_by, 0.050, bh]),
        ]
        for ax in c_axes:
            ax.set_facecolor(BG)
        self.btn_color = [self._make_toggle_btn(c_axes[0]), self._make_btn(c_axes[1], '↺')]
        self.fig.text(c_cx, c_by + bh + 0.005, 'Color Filter', color=FG, fontsize=7, ha='center')
        self.btn_color[0].on_clicked(lambda e: self._toggle('color'))
        self.btn_color[1].on_clicked(lambda e: self._reset_one('color'))

        self.timer = self.fig.canvas.new_timer(interval=30)
        self.timer.add_callback(self._tick)
        self.timer.start()

    def _make_btn(self, ax, label):
        b = Button(ax, label, color=BTN_COL, hovercolor=BTN_HOV)
        b.label.set_color(FG)
        b.label.set_fontsize(9)
        return b

    def _make_toggle_btn(self, ax):
        b = self._make_btn(ax, '▶')
        b._state = 'play'
        return b

    def _toggle(self, key):
        btn_map = {
            'color': self.btn_color, 'emboss': self.btn_emboss,
            'sobel': self.btn_sobel, 'edge': self.btn_edge,
        }
        self.playing[key] = not self.playing[key]
        btn = btn_map[key][0]
        if self.playing[key]:
            btn.label.set_text('||')
            btn._state = 'pause'
        else:
            btn.label.set_text('▶')
            btn._state = 'play'

    def _reset_one(self, key):
        self.playing[key] = False
        btn_map = {
            'color': self.btn_color, 'emboss': self.btn_emboss,
            'sobel': self.btn_sobel, 'edge': self.btn_edge,
        }
        btn_map[key][0].label.set_text('▶')
        btn_map[key][0]._state = 'play'
        if key == 'color':
            self.brightness = 1.0
            self.contrast = 1.0
            self.tint_r = 1.0
            self.tint_g = 1.0
            self.tint_b = 1.0
            self.color_loss = []
            self.color_steps = 0
            self._render_color()
        else:
            self.kernels[key] = np.array([0, 0, 0, 0, 1, 0, 0, 0, 0], dtype=np.float32)
            self.conv_loss[key] = []
            self.conv_steps[key] = 0
            self._render_kernel(key)
        self.fig.canvas.draw_idle()

    def _on_scene(self, label):
        self._stop_all()
        self.current_image_name = label
        self._reset_state()
        self._full_render()

    def _on_activation(self, label):
        self._stop_all()
        self.current_act = label
        self._reset_state()
        self._full_render()

    def _on_filter_type(self, label):
        self._stop_all()
        self.current_filter_type = label
        self._reset_state()
        self._full_render()

    def _stop_all(self):
        for k in self.playing:
            self.playing[k] = False
        for btns in [self.btn_color, self.btn_emboss, self.btn_sobel, self.btn_edge]:
            btns[0].label.set_text('▶')
            btns[0]._state = 'play'

    def _tick(self):
        changed = False
        act = self.current_act

        if self.playing['color']:
            if self.color_steps >= MAX_COLOR_STEPS:
                self.playing['color'] = False
                self.btn_color[0].label.set_text('▶')
                self.btn_color[0]._state = 'play'
            else:
                br, co, tr, tg, tb, loss = color_grad_step(
                    self.input_img, self.target_color,
                    self.brightness, self.contrast,
                    self.tint_r, self.tint_g, self.tint_b,
                    act, self.ys, self.xs, COLOR_LR,
                    filter_type=self.current_filter_type)
                self.brightness, self.contrast = br, co
                self.tint_r, self.tint_g, self.tint_b = tr, tg, tb
                self.color_loss.append(loss)
                self.color_steps += 1
                self._render_color()
                changed = True

        btn_list = {'emboss': self.btn_emboss, 'sobel': self.btn_sobel, 'edge': self.btn_edge}
        for kname in NAMED_KERNELS:
            if self.playing[kname]:
                if self.conv_steps[kname] >= MAX_CONV_STEPS:
                    self.playing[kname] = False
                    btn_list[kname][0].label.set_text('▶')
                    btn_list[kname][0]._state = 'play'
                else:
                    new_k, loss = conv_grad_step(
                        self.img_gray, self.kernels[kname],
                        self.tgt_convs[kname], act,
                        self.ys2, self.xs2, CONV_LR)
                    self.kernels[kname] = new_k
                    self.conv_loss[kname].append(loss)
                    self.conv_steps[kname] += 1
                    self._render_kernel(kname)
                    changed = True

        if changed:
            status_parts = []
            if self.playing['color']:
                status_parts.append(f'Color: step {self.color_steps}')
            for k in NAMED_KERNELS:
                if self.playing[k]:
                    status_parts.append(f'{DISPLAY_LABELS[k]}: step {self.conv_steps[k]}')
            status = '  |  '.join(status_parts) if status_parts else 'Paused'
            self.suptitle.set_text(
                f'Gradient Descent Image Filters  [{self.current_image_name}]'
                f'  act={act}  filt={self.current_filter_type}  —  {status}')
            self.fig.canvas.draw_idle()

    def _render_color(self):
        act = self.current_act
        if self.color_steps == 0:
            rec = self.input_img.copy()
        else:
            rec = apply_filter(self.input_img, self.brightness, self.contrast,
                                self.tint_r, self.tint_g, self.tint_b, act,
                                filter_type=self.current_filter_type)

        self.ax_in.cla()
        self.ax_in.imshow(self.input_img)
        self.ax_in.axis('off')
        self.ax_in.set_title(f'Input [{self.current_image_name}]', fontsize=7, color=FG)

        tgt_display = apply_filter_raw(self.input_img, TARGET_BRIGHTNESS, TARGET_CONTRAST,
                                        TARGET_TINT_R, TARGET_TINT_G, TARGET_TINT_B)
        self.ax_tgt_c.cla()
        self.ax_tgt_c.imshow(np.clip(tgt_display, 0, 1))
        self.ax_tgt_c.set_title(
            f'Target  br={TARGET_BRIGHTNESS:.2f} co={TARGET_CONTRAST:.2f}\n'
            f'tr={TARGET_TINT_R:.2f} tg={TARGET_TINT_G:.2f} tb={TARGET_TINT_B:.2f}',
            fontsize=6, color=FG)
        self.ax_tgt_c.axis('off')

        self.ax_out_c.cla()
        self.ax_out_c.imshow(rec)
        self.ax_out_c.set_title(
            f'Recovered [{self.current_filter_type}]  br={self.brightness:.2f} co={self.contrast:.2f}\n'
            f'tr={self.tint_r:.2f} tg={self.tint_g:.2f} tb={self.tint_b:.2f}',
            fontsize=6, color=FG)
        self.ax_out_c.axis('off')

        self.ax_loss_c.cla()
        self.ax_loss_c.set_facecolor(BG)
        self.ax_loss_c.tick_params(colors=FG, labelsize=6)
        for spine in self.ax_loss_c.spines.values():
            spine.set_color(GRID_COL)
        if self.color_loss:
            self.ax_loss_c.plot(self.color_loss, color=ACTIVATION_COLORS[act], linewidth=1.5)
        loss = self.color_loss[-1] if self.color_loss else 0.0
        self.ax_loss_c.set_title(f'Color MSE Loss  loss={loss:.4f}\nact={act}', fontsize=7, color=FG)
        self.ax_loss_c.set_xlabel('Step', fontsize=6, color=FG)
        self.ax_loss_c.set_ylabel('Loss', fontsize=6, color=FG)
        self.ax_loss_c.grid(True, color=GRID_COL, linewidth=0.6, alpha=0.6)
        self.fig.canvas.draw_idle()

    def _render_kernel(self, kname):
        act = self.current_act
        label = DISPLAY_LABELS[kname]
        kernel = self.kernels[kname]
        target_kernel = NAMED_KERNELS[kname]

        tgt_out = np.clip(self.tgt_convs[kname], 0, 1)
        self.ax_tgt_k[kname].cla()
        self.ax_tgt_k[kname].imshow(tgt_out, cmap='gray')
        k_str = ', '.join(f'{v:.1f}' for v in target_kernel)
        self.ax_tgt_k[kname].set_title(f'{label} Target\n[{k_str}]', fontsize=6, color=FG)
        self.ax_tgt_k[kname].axis('off')

        rec_out = np.clip(apply_conv_filter_raw(self.img_gray, kernel), 0, 1)
        self.ax_out_k[kname].cla()
        self.ax_out_k[kname].imshow(rec_out, cmap='gray')
        k_str_rec = ', '.join(f'{v:.2f}' for v in kernel)
        self.ax_out_k[kname].set_title(f'{label} Recovered\n[{k_str_rec}]', fontsize=6, color=FG)
        self.ax_out_k[kname].axis('off')

        self.ax_loss_k[kname].cla()
        self.ax_loss_k[kname].set_facecolor(BG)
        self.ax_loss_k[kname].tick_params(colors=FG, labelsize=6)
        for spine in self.ax_loss_k[kname].spines.values():
            spine.set_color(GRID_COL)
        if self.conv_loss[kname]:
            self.ax_loss_k[kname].plot(self.conv_loss[kname], color=KERNEL_COLORS[kname], linewidth=1.5)
        loss = self.conv_loss[kname][-1] if self.conv_loss[kname] else 0.0
        self.ax_loss_k[kname].set_title(f'{label} MSE Loss  loss={loss:.4f}\nact={act}', fontsize=7, color=FG)
        self.ax_loss_k[kname].set_xlabel('Step', fontsize=6, color=FG)
        self.ax_loss_k[kname].set_ylabel('Loss', fontsize=6, color=FG)
        self.ax_loss_k[kname].grid(True, color=GRID_COL, linewidth=0.6, alpha=0.6)

    def _full_render(self):
        self._render_color()
        for kname in NAMED_KERNELS:
            self._render_kernel(kname)
        self.suptitle.set_text(
            f'Gradient Descent Image Filters  [{self.current_image_name}]'
            f'  act={self.current_act}  filt={self.current_filter_type}  —  Paused')
        self.fig.canvas.draw_idle()

def main():
    print('Gradient Verification: Color Filter')
    for act in ACTIVATIONS:
        print(f'Activation: {act}')
        ok_color = verify_gradients(act, brightness=1.0, contrast=1.0,
                                     tint_r=1.0, tint_g=1.0, tint_b=1.0,
                                     input_r=0.6, target_r=0.3)
        print('All color gradients match finite differences.\n' if ok_color
              else 'WARNING: color gradient mismatches.\n')

    print('Gradient Verification: Conv Kernel')
    test_kernel = list(NAMED_KERNELS['edge'])
    test_patch = [0.1, 0.5, 0.3, 0.4, 0.8, 0.2, 0.6, 0.3, 0.7]
    test_target = float(np.dot(test_kernel, test_patch)) * 0.9
    for act in ACTIVATIONS:
        print(f'Activation: {act}')
        ok_conv = verify_conv_gradients(act, test_kernel, test_patch, test_target)
        print('All conv kernel gradients match finite differences.\n' if ok_conv
              else 'WARNING: conv kernel gradient mismatches.\n')

    images = {}
    for name, fname in IMAGE_PATHS.items():
        path = os.path.join(current, fname)
        if not os.path.exists(path):
            print(f'Warning: {path} not found, skipping.')
            continue
        pil = Image.open(path).convert('RGB')
        pil_small = pil.resize((pil.width // 4, pil.height // 4), Image.LANCZOS)
        arr = np.array(pil_small).astype(np.float32) / 255.0
        images[name] = {'input': arr, 'gray': np.mean(arr, axis=2).astype(np.float32)}

    if not images:
        raise RuntimeError('No images found.')

    app = FilterApp(images)
    plt.show()

if __name__ == '__main__':
    main()
