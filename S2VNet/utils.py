import numpy as np
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import math

def show_images(data, cmap='jet', save_path='Berlin.png'):
    """
    data: H x W x N
    Automatically adapts grid and margins.
    """

    H, W, N = data.shape

    # adaptive grid
    cols = math.ceil(math.sqrt(N))
    rows = math.ceil(N / cols)

    # adapt figure size to image aspect ratio
    aspect = W / H
    fig_w = cols * 3
    fig_h = rows * 3 / aspect

    fig, axes = plt.subplots(rows, cols, figsize=(fig_w, fig_h))

    axes = np.array(axes).reshape(-1)

    for i in range(N):
        axes[i].imshow(data[:, :, i], cmap=cmap)
        axes[i].axis("off")

    # hide empty axes
    for i in range(N, len(axes)):
        axes[i].axis("off")

    # adaptive spacing
    margin = 0.02
    wspace = 0.02 if cols > 1 else 0
    hspace = 0.02 if rows > 1 else 0

    plt.subplots_adjust(
        left=margin,
        right=1 - margin,
        top=1 - margin,
        bottom=margin,
        wspace=wspace,
        hspace=hspace
    )

    plt.savefig(save_path)
    plt.close(fig)

    
def display_map_and_save(map, save_dir, show=False):

    # map: ndarray: h*w
    # save_dir: str, e.g. './classification_map.png'

    n_classes = np.max(map).astype(np.int16)
    colors = plt.cm.jet(np.linspace(0, 1, n_classes))
    colors = np.vstack([[[0,0,0,1]], colors])  # Black for background
    class_cmap = ListedColormap(colors)
    
    HU2018_color_table = [
        [ 51, 205,  52],  # h18c01
        [173, 255,  48],  # h18c02
        [  0, 128, 129],  # h18c03
        [ 35, 139,  35],  # h18c04
        [ 47,  79,  78],  # h18c05
        [139,  69,  18],  # h18c06
        [  3, 255, 255],  # h18c07
        [255, 255, 255],  # h18c08
        [211, 211, 211],  # h18c09
        [254,   1,   0],  # h18c10
        [169, 169, 169],  # h18c11
        [105, 105, 105],  # h18c12
        [139,   0,   0],  # h18c13
        [200, 101,   1],  # h18c14
        [255, 165,   0],  # h18c15
        [255, 255,   5],  # h18c16
        [218, 165,  33],  # h18c17
        [255,   0, 254],  # h18c18
        [  0,   0, 254],  # h18c19
        [ 64, 224, 208],  # h18c20
    ]
    color_table = np.array(HU2018_color_table, dtype=np.float32)

    if color_table.max() > 1.0:
        color_table = color_table / 255.0

    color_table = color_table[:n_classes]

    # Add alpha channel if needed
    if color_table.shape[1] == 3:
        alpha = np.ones((color_table.shape[0], 1), dtype=np.float32)
        color_table = np.concatenate([color_table, alpha], axis=1)

    background = np.array([[0, 0, 0, 1]], dtype=np.float32)
    colors = np.vstack([background, color_table])
    class_cmap = ListedColormap(colors)
    
    # norm = colors.Normalize(vmin=0, vmax=np.max(map).astype(np.int16))
    height, width = map.shape
    fig, ax = plt.subplots()
    ax.imshow(map, cmap=class_cmap, vmin=0, vmax=n_classes)
    plt.axis('off')
    fig.set_size_inches(width / 100.0, height / 100.0)
    plt.gca().xaxis.set_major_locator(plt.NullLocator())
    plt.gca().yaxis.set_major_locator(plt.NullLocator())
    plt.subplots_adjust(left=0, bottom=0, right=1, top=1, wspace=0, hspace=0)
    plt.margins(0, 0)

    plt.savefig(save_dir)

    if show:
        plt.show()
    plt.close(fig)
    
    
class AvgrageMeter(object):
  def __init__(self):
    self.reset()

  def reset(self):
    self.avg = 0
    self.sum = 0
    self.cnt = 0

  def update(self, val, n=1):
    self.sum += val * n
    self.cnt += n
    self.avg = self.sum / self.cnt

def accuracy(output, target, topk=(1,)):
    maxk = max(topk)
    batch_size = target.size(0)

    _, pred = output.topk(maxk, 1, True, True)
    pred = pred.t()
    correct = pred.eq(target.view(1, -1).expand_as(pred))

    res = []
    for k in topk:
        correct_k = correct[:k].view(-1).float().sum(0)
        res.append(correct_k.mul_(100.0/batch_size))
    return res, target, pred.squeeze()

def output_metric(tar, pre):
    matrix = confusion_matrix(tar, pre)
    OA, AA_mean, Kappa, AA = cal_results(matrix)
    return OA, AA_mean, Kappa, AA

def cal_results(matrix):
    shape = np.shape(matrix)
    number = 0
    sum = 0
    AA = np.zeros([shape[0]], dtype=np.float32)
    for i in range(shape[0]):
        number += matrix[i, i]
        AA[i] = matrix[i, i] / np.sum(matrix[i, :])
        sum += np.sum(matrix[i, :]) * np.sum(matrix[:, i])
    OA = number / np.sum(matrix)
    AA_mean = np.mean(AA)
    pe = sum / (np.sum(matrix) ** 2)
    Kappa = (OA - pe) / (1 - pe)
    return OA, AA_mean, Kappa, AA

def print_args(args):
    for k, v in zip(args.keys(), args.values()):
        print("{0}: {1}".format(k,v))

class NonZeroClipper(object):
    def __call__(self, module):
        if hasattr(module, 'weight'):
           w = module.weight.data
           w.clamp_(1e-6, 1)
