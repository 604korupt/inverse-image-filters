import numpy as np

NAMED_KERNELS = {
    'emboss': np.array([-2, -1, 0, -1, 1, 1, 0, 1, 2], dtype=np.float32),
    'sobel': np.array([-1, -2, -1, 0, 0, 0, 1, 2, 1], dtype=np.float32),
    'edge': np.array([-1, -1, -1, -1, 8, -1, -1, -1, -1], dtype=np.float32),
}
DISPLAY_LABELS = {'emboss': 'Emboss', 'sobel': 'Sobel', 'edge': 'Edge'}
KERNEL_COLORS = {'emboss': '#ff8866', 'sobel': '#66ffaa', 'edge': '#ffdd44'}

ACTIVATIONS = ['identity', 'swish', 'softplus', 'tanh', 'square']
ACTIVATION_COLORS = {
    'identity': '#7799ff',
    'swish': '#ff8866',
    'softplus': '#66ffaa',
    'tanh': '#ffdd44',
    'square': '#cc88ff',
}

FILTER_TYPES = ['Filter', 'WarmFilter', 'CoolFilter']
FILTER_COLORS = {
    'Filter': '#aaaacc',
    'WarmFilter': '#ff9944',
    'CoolFilter': '#44aaff',
}

IMAGE_PATHS = {'beach': 'images/beach.png', 'car': 'images/car.png', 'soap bubble': 'images/soap_bubble.png'}

TARGET_BRIGHTNESS = 0.70
TARGET_CONTRAST = 1.30
TARGET_TINT_R = 0.85
TARGET_TINT_G = 0.90
TARGET_TINT_B = 1.15
CONV_LR = 0.1
COLOR_LR = 0.05
MAX_COLOR_STEPS = 300
MAX_CONV_STEPS = 1000
DOWNSAMPLE = 4
BG = '#1e1e2e'
FG = '#ddddff'
GRID_COL = '#333355'
BTN_COL = '#2d2d4e'
BTN_HOV = '#4444aa'

class Filter:
    def __init__(self, brightness, contrast, tint_r, tint_g, tint_b):
        self.brightness = brightness
        self.contrast = contrast
        self.tint_r = tint_r
        self.tint_g = tint_g
        self.tint_b = tint_b

    def apply_r(self, r):
        v = r * self.brightness
        v = (v - 0.5) * self.contrast + 0.5
        return v * self.tint_r

    def apply_g(self, g):
        v = g * self.brightness
        v = (v - 0.5) * self.contrast + 0.5
        return v * self.tint_g

    def apply_b(self, b):
        v = b * self.brightness
        v = (v - 0.5) * self.contrast + 0.5
        return v * self.tint_b

    def grad_r(self, r):
        pre_tint = (r * self.brightness - 0.5) * self.contrast + 0.5
        d_tint_r = pre_tint
        d_contrast = self.tint_r * (r * self.brightness - 0.5)
        d_brightness = self.tint_r * self.contrast * r
        return d_brightness, d_contrast, d_tint_r

    def grad_g(self, g):
        pre_tint = (g * self.brightness - 0.5) * self.contrast + 0.5
        d_tint_g = pre_tint
        d_contrast = self.tint_g * (g * self.brightness - 0.5)
        d_brightness = self.tint_g * self.contrast * g
        return d_brightness, d_contrast, d_tint_g

    def grad_b(self, b):
        pre_tint = (b * self.brightness - 0.5) * self.contrast + 0.5
        d_tint_b = pre_tint
        d_contrast = self.tint_b * (b * self.brightness - 0.5)
        d_brightness = self.tint_b * self.contrast * b
        return d_brightness, d_contrast, d_tint_b

class WarmFilter(Filter):
    def apply_r(self, r):
        v = r * self.brightness
        v = (v - 0.5) * self.contrast + 0.5
        return v * self.tint_r * 1.1

    def apply_b(self, b):
        v = b * self.brightness
        v = (v - 0.5) * self.contrast + 0.5
        return v * self.tint_b * 0.9

    def grad_r(self, r):
        pre_tint = (r * self.brightness - 0.5) * self.contrast + 0.5
        d_tint_r = pre_tint * 1.1
        d_contrast = self.tint_r * 1.1 * (r * self.brightness - 0.5)
        d_brightness = self.tint_r * 1.1 * self.contrast * r
        return d_brightness, d_contrast, d_tint_r

    def grad_b(self, b):
        pre_tint = (b * self.brightness - 0.5) * self.contrast + 0.5
        d_tint_b = pre_tint * 0.9
        d_contrast = self.tint_b * 0.9 * (b * self.brightness - 0.5)
        d_brightness = self.tint_b * 0.9 * self.contrast * b
        return d_brightness, d_contrast, d_tint_b

class CoolFilter(Filter):
    def apply_r(self, r):
        v = r * self.brightness
        v = (v - 0.5) * self.contrast + 0.5
        return v * self.tint_r * 0.9

    def apply_b(self, b):
        v = b * self.brightness
        v = (v - 0.5) * self.contrast + 0.5
        return v * self.tint_b * 1.1

    def grad_r(self, r):
        pre_tint = (r * self.brightness - 0.5) * self.contrast + 0.5
        d_tint_r = pre_tint * 0.9
        d_contrast = self.tint_r * 0.9 * (r * self.brightness - 0.5)
        d_brightness = self.tint_r * 0.9 * self.contrast * r
        return d_brightness, d_contrast, d_tint_r

    def grad_b(self, b):
        pre_tint = (b * self.brightness - 0.5) * self.contrast + 0.5
        d_tint_b = pre_tint * 1.1
        d_contrast = self.tint_b * 1.1 * (b * self.brightness - 0.5)
        d_brightness = self.tint_b * 1.1 * self.contrast * b
        return d_brightness, d_contrast, d_tint_b

FILTER_CLASSES = {'Filter': Filter, 'WarmFilter': WarmFilter, 'CoolFilter': CoolFilter}

def act_forward(x, act):
    if act == 'identity':
        return x
    if act == 'swish':
        return x * (1.0 / (1.0 + np.exp(-x)))
    if act == 'softplus':
        return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0)
    if act == 'tanh':
        return np.tanh(x)
    if act == 'square':
        return x * x
    raise ValueError(act)

def act_grad(x, act):
    if act == 'identity':
        return np.ones_like(x)
    if act == 'swish':
        s = 1.0 / (1.0 + np.exp(-x))
        return s + x * s * (1.0 - s)
    if act == 'softplus':
        return 1.0 / (1.0 + np.exp(-x))
    if act == 'tanh':
        t = np.tanh(x)
        return 1.0 - t * t
    if act == 'square':
        return 2.0 * x
    raise ValueError(act)

def _filter_tint_mults(filter_type):
    cls = FILTER_CLASSES[filter_type]
    probe = cls(brightness=0.0, contrast=0.0, tint_r=1.0, tint_g=1.0, tint_b=1.0)
    mr = probe.apply_r(0.0) / 0.5
    mg = probe.apply_g(0.0) / 0.5
    mb = probe.apply_b(0.0) / 0.5
    return mr, mg, mb

def apply_filter_raw(input_img, brightness, contrast, tint_r, tint_g, tint_b, filter_type='Filter'):
    mr, mg, mb = _filter_tint_mults(filter_type)
    r = input_img[..., 0] * brightness
    g = input_img[..., 1] * brightness
    b = input_img[..., 2] * brightness
    r = (r - 0.5) * contrast + 0.5
    g = (g - 0.5) * contrast + 0.5
    b = (b - 0.5) * contrast + 0.5
    out = np.stack([r * tint_r * mr, g * tint_g * mg, b * tint_b * mb], axis=-1)
    return out.astype(np.float32)

def apply_filter(input_img, brightness, contrast, tint_r, tint_g, tint_b, act='identity', filter_type='Filter'):
    raw = apply_filter_raw(input_img, brightness, contrast, tint_r, tint_g, tint_b, filter_type)
    out = act_forward(raw, act)
    return np.clip(out, 0.0, 1.0).astype(np.float32)

def color_grad_step(input_img, target_raw, brightness, contrast, tint_r, tint_g, tint_b, act, ys, xs, lr,
                     filter_type='Filter'):
    mr, mg, mb = _filter_tint_mults(filter_type)
    sub_in = input_img[np.ix_(ys, xs)]
    sub_tgt = target_raw[np.ix_(ys, xs)]
    n = sub_in.shape[0] * sub_in.shape[1]

    raw = apply_filter_raw(sub_in, brightness, contrast, tint_r, tint_g, tint_b, filter_type)
    activated = act_forward(raw, act)
    diff = activated - sub_tgt
    loss = float(np.mean(diff * diff))

    dloss_dactivated = 2.0 * diff
    dactivated_draw = act_grad(raw, act)
    draw = dloss_dactivated * dactivated_draw

    r = sub_in[..., 0]
    g = sub_in[..., 1]
    b = sub_in[..., 2]
    pre_tint_r = ((r * brightness) - 0.5) * contrast + 0.5
    pre_tint_g = ((g * brightness) - 0.5) * contrast + 0.5
    pre_tint_b = ((b * brightness) - 0.5) * contrast + 0.5

    draw_r = draw[..., 0]
    draw_g = draw[..., 1]
    draw_b = draw[..., 2]

    g_tr = float(np.sum(draw_r * pre_tint_r * mr)) / n
    g_tg = float(np.sum(draw_g * pre_tint_g * mg)) / n
    g_tb = float(np.sum(draw_b * pre_tint_b * mb)) / n

    dpre_dcontrast_r = r * brightness - 0.5
    dpre_dcontrast_g = g * brightness - 0.5
    dpre_dcontrast_b = b * brightness - 0.5
    g_co = float(np.sum(draw_r * tint_r * mr * dpre_dcontrast_r +
                         draw_g * tint_g * mg * dpre_dcontrast_g +
                         draw_b * tint_b * mb * dpre_dcontrast_b)) / n

    g_br = float(np.sum(draw_r * tint_r * mr * contrast * r +
                         draw_g * tint_g * mg * contrast * g +
                         draw_b * tint_b * mb * contrast * b)) / n

    brightness = max(0.1, brightness - lr * g_br)
    contrast = max(0.1, contrast - lr * g_co)
    tint_r = max(0.1, tint_r - lr * g_tr)
    tint_g = max(0.1, tint_g - lr * g_tg)
    tint_b = max(0.1, tint_b - lr * g_tb)

    return brightness, contrast, tint_r, tint_g, tint_b, loss

def apply_conv_filter_raw(img_gray, kernel):
    h, w = img_gray.shape
    out = np.zeros((h, w), dtype=np.float32)
    k = kernel.reshape(3, 3)
    patches = np.stack([
        img_gray[0:h - 2, 0:w - 2], img_gray[0:h - 2, 1:w - 1], img_gray[0:h - 2, 2:w],
        img_gray[1:h - 1, 0:w - 2], img_gray[1:h - 1, 1:w - 1], img_gray[1:h - 1, 2:w],
        img_gray[2:h, 0:w - 2], img_gray[2:h, 1:w - 1], img_gray[2:h, 2:w],
    ], axis=-1)
    raw = patches @ kernel
    out[1:h - 1, 1:w - 1] = raw
    return out

def apply_conv_filter(img_gray, kernel, act='identity'):
    raw = apply_conv_filter_raw(img_gray, kernel)
    out = act_forward(raw, act)
    return np.clip(out, 0.0, 1.0).astype(np.float32)

def conv_grad_step(img_gray, kernel, target_raw, act, ys2, xs2, lr):
    h, w = img_gray.shape
    patches = np.stack([
        img_gray[np.array(ys2)[:, None] - 1, np.array(xs2)[None, :] - 1],
        img_gray[np.array(ys2)[:, None] - 1, np.array(xs2)[None, :]],
        img_gray[np.array(ys2)[:, None] - 1, np.array(xs2)[None, :] + 1],
        img_gray[np.array(ys2)[:, None], np.array(xs2)[None, :] - 1],
        img_gray[np.array(ys2)[:, None], np.array(xs2)[None, :]],
        img_gray[np.array(ys2)[:, None], np.array(xs2)[None, :] + 1],
        img_gray[np.array(ys2)[:, None] + 1, np.array(xs2)[None, :] - 1],
        img_gray[np.array(ys2)[:, None] + 1, np.array(xs2)[None, :]],
        img_gray[np.array(ys2)[:, None] + 1, np.array(xs2)[None, :] + 1],
    ], axis=-1)

    sub_tgt = target_raw[np.ix_(ys2, xs2)]
    n = patches.shape[0] * patches.shape[1]

    raw = patches @ kernel
    activated = act_forward(raw, act)
    diff = activated - sub_tgt
    loss = float(np.mean(diff * diff))

    dloss_dactivated = 2.0 * diff
    dactivated_draw = act_grad(raw, act)
    draw = dloss_dactivated * dactivated_draw

    grad = np.tensordot(draw, patches, axes=([0, 1], [0, 1])) / n
    kernel = kernel - lr * grad
    return kernel.astype(np.float32), loss

def verify_gradients(act, brightness=1.0, contrast=1.0, tint_r=1.0, tint_g=1.0, tint_b=1.0,
                      input_r=0.6, target_r=0.3, eps=1e-3):
    def loss_fn(br, co, tr):
        v = input_r * br
        v = (v - 0.5) * co + 0.5
        v = v * tr
        a = act_forward(np.array([v], dtype=np.float64), act)[0]
        d = a - target_r
        return d * d

    base = loss_fn(brightness, contrast, tint_r)
    fd_br = (loss_fn(brightness + eps, contrast, tint_r) - loss_fn(brightness - eps, contrast, tint_r)) / (2 * eps)
    fd_co = (loss_fn(brightness, contrast + eps, tint_r) - loss_fn(brightness, contrast - eps, tint_r)) / (2 * eps)
    fd_tr = (loss_fn(brightness, contrast, tint_r + eps) - loss_fn(brightness, contrast, tint_r - eps)) / (2 * eps)

    v = input_r * brightness
    v = (v - 0.5) * contrast + 0.5
    pre_tint = v
    raw = pre_tint * tint_r
    diff = act_forward(np.array([raw]), act)[0] - target_r
    dact = act_grad(np.array([raw]), act)[0]
    draw = 2.0 * diff * dact
    an_tr = draw * pre_tint
    an_co = draw * tint_r * (input_r * brightness - 0.5)
    an_br = draw * tint_r * contrast * input_r

    ok = (abs(an_br - fd_br) < 1e-2 and abs(an_co - fd_co) < 1e-2 and abs(an_tr - fd_tr) < 1e-2)
    return ok

def verify_conv_gradients(act, kernel, patch, target, eps=1e-3):
    kernel = np.array(kernel, dtype=np.float64)
    patch = np.array(patch, dtype=np.float64)

    def loss_fn(k):
        raw = float(np.dot(k, patch))
        a = act_forward(np.array([raw]), act)[0]
        d = a - target
        return d * d

    ok = True
    raw = float(np.dot(kernel, patch))
    diff = act_forward(np.array([raw]), act)[0] - target
    dact = act_grad(np.array([raw]), act)[0]
    draw = 2.0 * diff * dact
    for idx in range(9):
        k_plus = kernel.copy(); k_plus[idx] += eps
        k_minus = kernel.copy(); k_minus[idx] -= eps
        fd = (loss_fn(k_plus) - loss_fn(k_minus)) / (2 * eps)
        an = draw * patch[idx]
        if abs(an - fd) > 1e-2:
            ok = False
    return ok
