import torch
import torch.utils.data as Data
import os
from scipy.io import loadmat
import numpy as np
import scipy.io as sio
import pdb
from spectral import open_image
import matplotlib.pyplot as plt
import pandas as pd
def percentile_stretch(band, lower=2, upper=98):
    """Apply percentile stretch to a single band"""
    p_low, p_high = np.percentile(band, (lower, upper))
    
    # 防止除0
    if p_high - p_low < 1e-8:
        return np.zeros_like(band)
    
    band = (band - p_low) / (p_high - p_low)
    band = np.clip(band, 0, 1)
    return band


def ImageStretching(image):
    channels = image.shape[2]
    band_list = []
    image_data = (image - np.min(image)) / (np.max(image) - np.min(image))
    H, W, C = image_data.shape
    data = image_data.reshape(-1, C)
    from sklearn.decomposition import PCA

    # data shape: [N_pixels, 200]
    pca = PCA(n_components=3, whiten=False)

    data_pca = pca.fit_transform(data)   # [N_pixels, 30]
    image_pca = data_pca.reshape(H, W, 3)
    for i in range(3):
        band = image_pca[:, :, i]
        image_pca[:, :, i] = percentile_stretch(band, 2, 98)
    fig = plt.figure(figsize=(6,6))
    plt.imshow(image_pca)
    plt.tight_layout()
    plt.axis('off')
    plt.savefig("PCA.pdf", dpi=300, bbox_inches='tight')
    plt.close(fig)
    
    
def get_mask(target, train_prop, val_prop, save_dir=None):
    assert train_prop + val_prop <= 1
    train_mask = np.zeros([target.shape[0], target.shape[1]])
    val_mask = train_mask.copy()
    test_mask = train_mask.copy()

    for i in range(1, int(target.max()) + 1):
        indx = np.argwhere(target == i)
        train_num = max(round(train_prop * len(indx)), 3)
        val_num = max(round(val_prop * len(indx)), 3)

        np.random.shuffle(indx)
        train_indx = indx[: train_num]
        val_indx = indx[train_num:train_num + val_num]
        test_indx = indx[train_num + val_num:]

        train_mask[train_indx[:, 0], train_indx[:, 1]] = 1
        val_mask[val_indx[:, 0], val_indx[:, 1]] = 1
        test_mask[test_indx[:, 0], test_indx[:, 1]] = 1

    if save_dir:
        folder_name = 'masks_{}_{}'.format(train_prop, val_prop)
        save_dir = os.path.join(save_dir, folder_name)
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)
        sio.savemat(os.path.join(save_dir, 'train_mask.mat'),
                    {'train_mask': train_mask})
        sio.savemat(os.path.join(save_dir, 'val_mask.mat'),
                    {'val_mask': val_mask})
        sio.savemat(os.path.join(save_dir, 'test_mask.mat'),
                    {'test_mask': test_mask})

    return train_mask, val_mask, test_mask

def fixed_class_num_mask(target, each_class_num, val_each_num, min_num=5):
    class_num = target.max().astype(int)  # 

    target_count = target[target != 0]  # 
    assert class_num * each_class_num < len(target_count)

    num_i_ = pd.value_counts(target_count).sort_index().values  # 
    # val = (val_total_num / class_num).astype(int)
    val = val_each_num
    train_mask = np.zeros((target.shape[0], target.shape[1]))
    val_mask = train_mask.copy()
    test_mask = train_mask.copy()

    for i in range(1, target.max() + 1):
        idx = np.argwhere(target == i)
        if num_i_[i - 1] < each_class_num:
            class_i_num_train = min(num_i_[i - 1], min_num)
            class_i_num_val = val

            np.random.shuffle(idx)
            train_idx = idx[:class_i_num_train]
            val_idx = idx[class_i_num_train:class_i_num_train + class_i_num_val]
            test_idx = idx[class_i_num_train + class_i_num_val:]

            train_mask[train_idx[:, 0], train_idx[:, 1]] = 1
            val_mask[val_idx[:, 0], val_idx[:, 1]] = 1
            test_mask[test_idx[:, 0], test_idx[:, 1]] = 1

        else:
            class_i_num_val = val

            np.random.shuffle(idx)
            train_idx = idx[:each_class_num]
            val_idx = idx[each_class_num:each_class_num + class_i_num_val]
            test_idx = idx[each_class_num + class_i_num_val:]

            train_mask[train_idx[:, 0], train_idx[:, 1]] = 1
            val_mask[val_idx[:, 0], val_idx[:, 1]] = 1
            test_mask[test_idx[:, 0], test_idx[:, 1]] = 1

    return train_mask, val_mask, test_mask
 
def prepare_dataset(args, samples_type='ratio'):
    # prepare data
    if args.dataset == 'Indian':
        input = sio.loadmat('/s2/benchmark_datasets/hyperspectral/indian_pines/Indian_pines_corrected.mat')['indian_pines_corrected']
        label = sio.loadmat("/s2/benchmark_datasets/hyperspectral/indian_pines/Indian_pines_gt.mat")['indian_pines_gt']
        train_mask, val_mask, test_mask = get_mask(label, 0.1, 0.01)
        TR = label * train_mask
        TE = label * test_mask
        TV = label * val_mask
        num_classes = 16
        # input = data['input'] #(145,145,200)
    elif args.dataset == 'Berlin':
        data = loadmat('./data/Berlin/data_HS_LR.mat')
        data_train = loadmat('./data/Berlin/TrainImage.mat')
        data_test = loadmat('./data/Berlin/TestImage.mat')
        TR = data_train['TrainImage']
        TE = data_test['TestImage']
        input = data['data_HS_LR'] #(1723,476,244)
    elif args.dataset == 'Augsburg':
        data = loadmat('./data/Augsburg/data_HS_LR.mat')
        data_train = loadmat('./data/Augsburg/TrainImage.mat')
        data_test = loadmat('./data/Augsburg/TestImage.mat')
        TR = data_train['TrainImage']
        TE = data_test['TestImage']
        input = data['data_HS_LR'] #(332,485,180)
    elif args.dataset == 'Utopia':
        input = sio.loadmat("/mnt/storage/benchmark_datasets/hyperspectral/Mars/Utopia.mat")["Utopia"]
        label = sio.loadmat("/mnt/storage/benchmark_datasets/hyperspectral/Mars/Utopia_gt.mat")['Utopia_gt']
        train_mask, val_mask, test_mask = fixed_class_num_mask(label, 5, 5, min_num=5)
        TR = label * train_mask
        TE = label * test_mask
        TV = label * val_mask
        num_classes = 9
 
    elif args.dataset == 'Houston':
        H, W = 1905, 349
        data = sio.loadmat("/mnt/storage/benchmark_datasets/hyperspectral/Houston_em.mat")['Y']
        C = data.shape[0]
        input = data.reshape(C, H, W).transpose(2, 1, 0)
        label = sio.loadmat("/mnt/storage/benchmark_datasets/hyperspectral/Houston_gt.mat")['Houston_gt']
        train_mask, val_mask, test_mask = fixed_class_num_mask(label, 30, 5, min_num=5)
        TR = label * train_mask
        TE = label * test_mask
        TV = label * val_mask
        num_classes = 15
    elif args.dataset == 'HU18':
        # H, W = 1905, 349
        # data = sio.loadmat("/mnt/storage/benchmark_datasets/hyperspectral/Houston_em.mat")['Y']
        # C = data.shape[0]
        # input = data.reshape(C, H, W).transpose(2, 1, 0)
        # label = sio.loadmat("/mnt/storage/benchmark_datasets/hyperspectral/Houston_gt.mat")['Houston_gt']
        input = sio.loadmat("/mnt/storage/benchmark_datasets/hyperspectral/Houston_18/Houston.mat")["Houston"]
        label = sio.loadmat("/mnt/storage/benchmark_datasets/hyperspectral/Houston_18/Houston_gt.mat")['Houston_gt']
        
        train_mask, val_mask, test_mask = fixed_class_num_mask(label, 30, 5, min_num=5)
        TR = label * train_mask
        TE = label * test_mask
        TV = label * val_mask
        num_classes = 20
    elif args.dataset == 'Pavia': 
        input = sio.loadmat("/s2/benchmark_datasets/hyperspectral/Pavia University/PaviaU.mat")['paviaU']
        label = sio.loadmat("/s2/benchmark_datasets/hyperspectral/Pavia University/PaviaU_gt.mat")['paviaU_gt']
        train_mask, val_mask, test_mask = get_mask(label, 0.01, 0.01)
        TR = label * train_mask
        TE = label * test_mask
        TV = label * val_mask
        num_classes = 9
    elif args.dataset == 'QUH': 
        data_path = "/mnt/storage/benchmark_datasets/hyperspectral/QUH-Tangdaowan.mat"
        gt_path = "/mnt/storage/benchmark_datasets/hyperspectral/QUH-Tangdaowan_GT.mat"
    
        input = sio.loadmat(data_path)["Tangdaowan"]# 1740 × 860 × 176
        label = sio.loadmat(gt_path)['TangdaowanGT']
        train_mask, val_mask, test_mask = get_mask(label, 0.01, 0.01)
        TR = label * train_mask
        TE = label * test_mask
        TV = label * val_mask
        num_classes = 18
    elif args.dataset == "Tea":
        img = open_image("/s3/benchmark_datasets/hyperspectral/PHI_FangluTeaFarm.hdr")   # point to .hdr
        input = img.load()    
        input = np.array(input)# usually returns [H, W, B]
        gt_path = "/s3/benchmark_datasets/hyperspectral/PHI_GroundTruthFanglu.img"
        gt = np.fromfile(gt_path, dtype=np.uint8)
        gt = gt.reshape(1, 512, 348)   # BSQ: (bands, lines, samples)
        label = gt[0]    
        ImageStretching(input)
        train_mask, val_mask, test_mask = get_mask(label, 0.01, 0.01)
        TR = label * train_mask
        TE = label * test_mask
        TV = label * val_mask
        num_classes = 10
    elif args.dataset == "YYC":
        #input = sio.loadmat("/mnt/storage/benchmark_datasets/hyperspectral/ZY_YC_data147.mat")['Data']
        #label = sio.loadmat("/mnt/storage/benchmark_datasets/hyperspectral/ZY_YC_gt7.mat")['DataClass']
        input = sio.loadmat("/s3/benchmark_datasets/hyperspectral/GF_YC_data.mat")['Data']
        label = sio.loadmat("/s3/benchmark_datasets/hyperspectral/GF_YC_gt.mat")['DataClass']
        train_mask, val_mask, test_mask = get_mask(label, 0.01, 0.01)
        TR = label * train_mask
        TE = label * test_mask
        TV = label * val_mask
        num_classes = 7
        
    else:
        raise ValueError("Unknown dataset")

    # label = TR + TE
    # num_classes = np.int(np.max(TR))
    # train data change to the ratio of train samples
    if samples_type == 'ratio':
        training_ratio = 1 # range from 0 to 1, e.g. training_ratio=0.5 means 50% training samples.
        print('Train data change to the ratio of train samples: {}'.format(training_ratio))
        train_idx, TR = split_train_data_clssnum(TR, num_classes, training_ratio)

    # normalize data by band norm
    input_normalize = np.zeros(input.shape)
    for i in range(input.shape[2]):
        input_max = np.max(input[:,:,i])
        input_min = np.min(input[:,:,i])
        input_normalize[:,:,i] = (input[:,:,i]-input_min)/(input_max-input_min)
    # data size
    height, width, band = input.shape
    print("height={0},width={1},band={2}".format(height, width, band))
    #-------------------------------------------------------------------------------
    #-------------------------------------------------------------------------------
    # obtain train and test data
    total_pos_train, total_pos_test, total_pos_true, number_train, number_test, number_true = chooose_train_and_test_point(TR, TE, label, num_classes)
    total_pos_val, _, _, number_val, number_test, _ = chooose_train_and_test_point(TV, TE, label, num_classes)
    mirror_image = mirror_hsi(height, width, band, input_normalize, patch=args.patches)
    x_train_band, x_test_band, x_true_band = train_and_test_data(mirror_image, band, total_pos_train, total_pos_test, patch=args.patches, true_point=total_pos_true)
    x_val_band, _, x_val_true_band = train_and_test_data(mirror_image, band, total_pos_val, total_pos_test, patch=args.patches, true_point=total_pos_true)
    y_train, y_test, y_true = train_and_test_label(number_train, number_test, num_classes, number_true)
    y_val, _, _ = train_and_test_label(number_val, number_test, num_classes, number_true)
    #-------------------------------------------------------------------------------
    # load data
    x_train=torch.from_numpy(x_train_band.transpose(0,3,2,1)).type(torch.FloatTensor) #[695, 200, 7, 7]
    y_train=torch.from_numpy(y_train).type(torch.LongTensor) #[695]
    Label_train=Data.TensorDataset(x_train, y_train)
    label_train_loader=Data.DataLoader(Label_train,batch_size=args.batch_size,shuffle=True)
    
    x_val=torch.from_numpy(x_val_band.transpose(0,3,2,1)).type(torch.FloatTensor) #[695, 200, 7, 7]
    y_val=torch.from_numpy(y_val).type(torch.LongTensor) #[695]
    Label_val=Data.TensorDataset(x_val, y_val)
    label_val_loader=Data.DataLoader(Label_val,batch_size=args.batch_size,shuffle=True)

    x_test=torch.from_numpy(x_test_band.transpose(0,3,2,1)).type(torch.FloatTensor) # [9671, 200, 7, 7]
    y_test=torch.from_numpy(y_test).type(torch.LongTensor) # [9671]
    Label_test=Data.TensorDataset(x_test, y_test)
    label_test_loader=Data.DataLoader(Label_test,batch_size=args.batch_size,shuffle=True)
    x_true=torch.from_numpy(x_true_band.transpose(0,3,2,1)).type(torch.FloatTensor)
    y_true=torch.from_numpy(y_true).type(torch.LongTensor)
    Label_true=Data.TensorDataset(x_true)
    label_true_loader=Data.DataLoader(Label_true,batch_size=args.batch_size,shuffle=False)
    return label_train_loader, label_val_loader, label_test_loader, label_true_loader, band, height, width, num_classes, label, total_pos_true

# split dataset by training set ratio
def split_train_data_clssnum(gt, num_classes, train_num_ratio):
    train_idx = []

    TR = np.zeros_like(gt)
    for i in range(num_classes):
        idx = np.argwhere(gt == i + 1)
        samplesCount = len(idx)
        # print("Class", i, ":", samplesCount)
        sample_num = np.ceil(train_num_ratio * samplesCount).astype('int32')
        train_idx.append(idx[: sample_num])

        for j in range(sample_num):
            TR[idx[j,0], idx[j,1]] = i + 1

    train_idx = np.concatenate(train_idx, axis=0)
    return train_idx, TR

# 定位训练和测试样本
def chooose_train_and_test_point(train_data, test_data, true_data, num_classes):
    number_train = []
    pos_train = {}
    number_test = []
    pos_test = {}
    number_true = []
    pos_true = {}
    #-------------------------for train data------------------------------------
    for i in range(num_classes):
        each_class = []
        each_class = np.argwhere(train_data==(i+1))
        number_train.append(each_class.shape[0])
        pos_train[i] = each_class

    total_pos_train = pos_train[0]
    for i in range(1, num_classes):
        total_pos_train = np.r_[total_pos_train, pos_train[i]] #(695,2)
    total_pos_train = total_pos_train.astype(int)
    #--------------------------for test data------------------------------------
    for i in range(num_classes):
        each_class = []
        each_class = np.argwhere(test_data==(i+1))
        number_test.append(each_class.shape[0])
        pos_test[i] = each_class

    total_pos_test = pos_test[0]
    for i in range(1, num_classes):
        total_pos_test = np.r_[total_pos_test, pos_test[i]] #(9671,2)
    total_pos_test = total_pos_test.astype(int)
    #--------------------------for true data------------------------------------
    for i in range(num_classes+1):
        each_class = []
        each_class = np.argwhere(true_data==i)
        number_true.append(each_class.shape[0])
        pos_true[i] = each_class

    total_pos_true = pos_true[0]
    for i in range(1, num_classes+1):
        total_pos_true = np.r_[total_pos_true, pos_true[i]]
    total_pos_true = total_pos_true.astype(int)

    return total_pos_train, total_pos_test, total_pos_true, number_train, number_test, number_true

# 边界拓展：镜像
def mirror_hsi(height, width, band, input_normalize, patch=5):
    padding=patch//2
    mirror_hsi=np.zeros((height+2*padding,width+2*padding,band),dtype=np.float32)
    #中心区域
    mirror_hsi[padding:(padding+height),padding:(padding+width),:]=input_normalize
    #左边镜像
    for i in range(padding):
        mirror_hsi[padding:(height+padding),i,:]=input_normalize[:,padding-i-1,:]
    #右边镜像
    for i in range(padding):
        mirror_hsi[padding:(height+padding),width+padding+i,:]=input_normalize[:,width-1-i,:]
    #上边镜像
    for i in range(padding):
        mirror_hsi[i,:,:]=mirror_hsi[padding*2-i-1,:,:]
    #下边镜像
    for i in range(padding):
        mirror_hsi[height+padding+i,:,:]=mirror_hsi[height+padding-1-i,:,:]

    print("**************************************************")
    print("patch is : {}".format(patch))
    print("mirror_image shape : [{0},{1},{2}]".format(mirror_hsi.shape[0],mirror_hsi.shape[1],mirror_hsi.shape[2]))
    print("**************************************************")
    return mirror_hsi

# 获取patch的图像数据
def gain_neighborhood_pixel(mirror_image, point, i, patch=5):
    x = point[i,0]
    y = point[i,1]
    temp_image = mirror_image[x:(x+patch),y:(y+patch),:]
    return temp_image

# 汇总训练数据和测试数据
def get_all_patches(data, patch_size):
    """get patches of all data points in the HSI data

    Parameters
    ----------
    data: ndarray, C*H*W
    patch_size: int, e.g. 13

    Returns
    -------
    patch_data: ndarray, N*C*P*P, N=H*W, P is patch size

    """
    width = patch_size // 2
    mask = np.ones((data.shape[1], data.shape[2]))  # 145*145

    patch_data = np.zeros((data.shape[1] * data.shape[2], data.shape[0],
                           patch_size, patch_size), dtype='float32')
    data = np.pad(data, ((0, 0), (width, width), (width, width)), 'reflect')
    mask = np.pad(mask, ((width, width), (width, width)), 'constant')

    index = np.argwhere(mask)
    for i, loc in enumerate(index):
        patch_data[i, :, :, :] = data[:, loc[0] - width:loc[0] + width + 1,
                                 loc[1] - width:loc[1] + width + 1]

    return patch_data

def train_and_test_data(mirror_image, band, train_point, test_point, patch=5, true_point=None):
    x_train = np.zeros((train_point.shape[0], patch, patch, band), dtype=np.float32)
    x_test = np.zeros((test_point.shape[0], patch, patch, band), dtype=np.float32)

    for i in range(train_point.shape[0]):
        x_train[i,:,:,:] = gain_neighborhood_pixel(mirror_image, train_point, i, patch)
    for j in range(test_point.shape[0]):
        x_test[j,:,:,:] = gain_neighborhood_pixel(mirror_image, test_point, j, patch)

    print("x_train shape = {}, type = {}".format(x_train.shape,x_train.dtype))
    print("x_test  shape = {}, type = {}".format(x_test.shape,x_test.dtype))
    if true_point.all() != None:
        padding=patch//2
        x_true = get_all_patches(mirror_image[padding:-padding, padding:-padding, :].transpose(2, 0, 1), patch)
    # #if true_point != None:
    #     x_true = np.zeros((true_point.shape[0], patch, patch, band), dtype=float)
    #     for k in range(true_point.shape[0]):
    #         x_true[k,:,:,:] = gain_neighborhood_pixel(mirror_image, true_point, k, patch)
    #     print("x_true  shape = {}, type = {}".format(x_true.shape,x_test.dtype))
        print("**************************************************")
        return x_train, x_test, x_true.transpose(0, 2, 3, 1)
    else:
        print("**************************************************")
        return x_train, x_test

# 标签y_train, y_test
def train_and_test_label(number_train, number_test, num_classes, number_true=None):
    y_train = []
    y_test = []
    for i in range(num_classes):
        for j in range(number_train[i]):
            y_train.append(i)
        for k in range(number_test[i]):
            y_test.append(i)
    y_train = np.array(y_train)
    y_test = np.array(y_test)
    print("y_train: shape = {} ,type = {}".format(y_train.shape,y_train.dtype))
    print("y_test: shape = {} ,type = {}".format(y_test.shape,y_test.dtype))

    if number_true != None:
        y_true = []
        for i in range(num_classes+1):
            for j in range(number_true[i]):
                y_true.append(i)
        y_true = np.array(y_true)
        print("y_true: shape = {} ,type = {}".format(y_true.shape,y_true.dtype))
        print("**************************************************")
        return y_train, y_test, y_true
    else:
        print("**************************************************")
        return y_train, y_test
