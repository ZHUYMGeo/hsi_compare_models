import numpy as np
from sklearn.metrics import confusion_matrix
from matplotlib import colors
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import math

def show_images(data, dir, cmap='jet'):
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

    plt.savefig(dir)
    plt.close(fig)

    
def show_abu(data):
    abu = data
    fig, axes = plt.subplots(1, 7, figsize=(21, 3))

    # for i in range(3):
    for j in range(7):
        axes[j].imshow(abu[:, :, j], cmap='jet')
        axes[j].axis("off")

    # add space between images
    plt.subplots_adjust(wspace=0.08, hspace=0.08)

    plt.savefig('abu.png', bbox_inches='tight', pad_inches=0.1)
    plt.close(fig)
    
def display_map_and_save(map, save_dir, show=False):

    # map: ndarray: h*w
    # save_dir: str, e.g. './classification_map.png'

    n_classes = np.max(map).astype(np.int16)
    colors = plt.cm.jet(np.linspace(0, 1, n_classes))
    colors = np.vstack([[[0,0,0,1]], colors])  # Black for background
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
    
indian_colors = ['#FFFFFF', '#ffd400','#ff9e09','#267000','#a67000','#ffa6e3','#7b68ee',
                 '#ff7f50','#5f9ea0','#3cb371','#da70d6','#90ee90','#4682b4',
                 '#faa460','#9acd32','#6b8e23','#6e7955', '#69359c' ,'#1e50a2']

pavia_colors = ['#000000', '#ffadbd', '#49b678', '#ff9938', '#316bb9', '#ff361f',
                '#5b42a2', '#824324', '#b4bebe', '#66d3d8']

xuzhou = ['#FFFFFF', '#ee7680', '#9cd3e9', '#788a40', '#575655', '#02845e',
          '#f5c54b', '#f1b574', '#90ee90', '#bf9fbb']

MUUFL = ['#FFFFFF', '#53ab48', '#89ba43', '#d98e34', '#3c8345', '#905236',
         '#69bcc8', '#c7b0c9', '#9d5796', '#030e70', '#905236', '#6f6a3e']


salinas_colors = ['#000000', '#895b8a', '#006e54', '#e6b422', '#8b968d', '#5a544b',
              '#ad7e4e', '#ee827c', '#008899', '#cca4e3', '#6b6882', '#fef263',
              '#028760', '#727171', '#a16d5d', '#00a497', '#ad7d4c']

Houston_color = ['#000000', '#934b43', '#f1d77e', '#9394e7', '#b1ce46', '#5f97d2', '#ee7a6d'
                 , '#62e197', '#9dc3e7', '#ffbe7a', '#b883d3', '#458b00', '#7f7f7f', '#8b8378',
                 '#4b3621', '#3eb489', '#808000', '#69359c', '#2c1608', '#d2b48c', '#f49ac2']

WHU_Longkou = ['#000000', '#726d40', '#88cb7f', '#316745', '#312520', '#a2d7dd', '#546E7A', '#007bbb', '#eaedf7', '#b3ada0']

WHU_Honghu = ['#000000', '#934b43', '#f1d77e', '#9394e7', '#b1ce46', '#5f97d2', '#ee7a6d'
                 , '#62e197', '#9dc3e7', '#ffbe7a', '#b883d3', '#458b00', '#7f7f7f', '#8b8378',
                 '#4b3621', '#3eb489', '#808000', '#69359c', '#2c1608', '#d2b48c', '#f49ac2', '#726d40', '#88cb7f']

WHU_Hanchuan = ['#000000', '#f47983', '#928178', '#7b8d42', '#595857', '#028760', '#fbca4d', '#f7b977',
                '#a0d8ef', '#c4a3bf', '#006e54', '#00a497', '#cd5e3c', '#a2d7dd', '#e0c38c', '#93b69c', '#1e50a2']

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
