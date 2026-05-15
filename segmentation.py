import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import cv2
import random

import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Dataset
import torch
import torch.optim as optim
import torch.nn as nn
import os
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import torchvision
from torchvision import datasets, models, transforms
from flask import Flask, request, render_template, redirect, url_for
from PIL import Image
import shutil
from sklearn.model_selection import train_test_split
import torch.optim as optim
from torch.optim import lr_scheduler
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
from torchvision.transforms import RandomHorizontalFlip, RandomRotation, ColorJitter
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image
import warnings
warnings.filterwarnings("ignore")

import glob
from sklearn.model_selection import train_test_split

# 定义数据集路径，可根据实际情况修改
DATASET_PATH = "./Dataset_BUSI_with_GT/"


def load_and_prepare_data():
    """
    加载并准备数据，包括读取图像和掩码路径，划分数据集等操作
    """
    masks = glob.glob(os.path.join(DATASET_PATH, "*/*_mask.png"))
    images = [mask_image.replace("_mask", "") for mask_image in masks]
    series = list(zip(images, masks))

    dataset = pd.DataFrame(series, columns=['image_path', 'mask_path'])

    train, test = train_test_split(dataset, test_size=0.25, random_state=42)

    print(f"Train shape: {train.shape}")
    print(f"Test shape: {test.shape}")

    return train, test


def plot_train_label(image_mask):
    """
    绘制训练数据的图像、掩码及叠加效果
    """
    image = cv2.imread(image_mask[0])
    mask = cv2.imread(image_mask[1])

    f, axarr = plt.subplots(1, 3, figsize=(5, 5))

    axarr[0].imshow(np.squeeze(image), cmap='gray', origin='lower')
    axarr[0].set_ylabel('Axial View', fontsize=14)
    axarr[0].set_xticks([])
    axarr[0].set_yticks([])
    axarr[0].set_title('CT', fontsize=14)

    axarr[1].imshow(np.squeeze(mask), cmap='jet', origin='lower')
    axarr[1].axis('off')
    axarr[1].set_title('Mask', fontsize=14)

    axarr[2].imshow(np.squeeze(image), cmap='gray', alpha=1, origin='lower')
    axarr[2].imshow(np.squeeze(mask), cmap='jet', alpha=0.5, origin='lower')
    axarr[2].axis('off')
    axarr[2].set_title('Overlay', fontsize=14)

    plt.tight_layout()
    plt.subplots_adjust(wspace=0, hspace=0)
    plt.show()


class CustomImageMaskDataset(Dataset):
    """
    自定义数据集类，用于加载图像和掩码数据
    """
    def __init__(self, dataframe, image_transform=None):
        self.data = dataframe
        self.image_transform = image_transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        image_path = self.data.iloc[idx]['image_path']
        mask_path = self.data.iloc[idx]['mask_path']

        image = Image.open(image_path).convert('L')
        mask = Image.open(mask_path).convert('L')

        if self.image_transform:
            image = self.image_transform(image)
            mask = self.image_transform(mask)

        return image, mask


def create_dataloaders(train_data, test_data, batch_size=16):
    """
    创建训练集和测试集的数据加载器
    """
    image_size = 128

    train_transforms = transforms.Compose([
        transforms.Resize([image_size, image_size]),
        transforms.ToTensor(),
    ])

    val_transforms = transforms.Compose([
        transforms.Resize([image_size, image_size]),
        transforms.ToTensor(),
    ])

    train_dataset = CustomImageMaskDataset(train_data, train_transforms)
    test_dataset = CustomImageMaskDataset(test_data, val_transforms)

    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_dataloader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_dataloader, test_dataloader


class ConvBlock(nn.Module):
    def __init__(self, input_channel, out_channel, dropout):
        super(ConvBlock, self).__init__()
        # 定义第一个卷积层
        self.conv2d_1 = nn.Conv2d(input_channel, out_channel, kernel_size=3, padding=1)
        # 定义第一个卷积层后的批量归一化层
        self.batchnorm_1 = nn.BatchNorm2d(out_channel)
        # 定义第一个卷积层后的ReLU激活函数
        self.relu_1 = nn.ReLU()
        # 定义随机失活层
        self.dropout = nn.Dropout(dropout)
        # 定义第二个卷积层
        self.conv2d_2 = nn.Conv2d(out_channel, out_channel, kernel_size=3, padding=1)
        # 定义第二个卷积层后的批量归一化层
        self.batchnorm_2 = nn.BatchNorm2d(out_channel)
        # 定义第二个卷积层后的ReLU激活函数
        self.relu_2 = nn.ReLU()
    def forward(self, x):
        # 对输入数据进行第一个卷积层的卷积操作
        x = self.conv2d_1(x)
        # 对第一个卷积层的输出进行批量归一化操作
        x = self.batchnorm_1(x)
        # 对批量归一化后的输出应用ReLU激活函数
        x = self.relu_1(x)

        # 对激活后的输出应用随机失活操作
        x = self.dropout(x)

        # 对经过随机失活处理的数据进行第二个卷积层的卷积操作
        x = self.conv2d_2(x)
        # 对第二个卷积层的输出进行批量归一化操作
        x = self.batchnorm_2(x)
        # 对批量归一化后的输出应用ReLU激活函数
        x = self.relu_2(x)

        return x

# 定义 Encoder 类，继承自 nn.Module，构建编码器模块
class Encoder(nn.Module):
    """
    编码器模块，含卷积块与最大池化层。
    用于提取特征并下采样获取抽象语义特征。
    """
    def __init__(self, input_channel, out_channel, dropout):
        super(Encoder, self).__init__()
        # 实例化卷积块，处理输入特征
        self.conv2d_1 = ConvBlock(input_channel, out_channel, dropout)
        # 定义 2x2 最大池化层，降低分辨率
        self.maxpool = nn.MaxPool2d((2, 2))
        # 定义随机失活层，防过拟合
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # 先经卷积块提取特征
        x = self.conv2d_1(x)
        # 再经最大池化下采样
        p = self.maxpool(x)
        # 最后随机失活处理
        p = self.dropout(p)

        return x, p

class Decoder(nn.Module):
    """
    解码器模块，包含转置卷积层和卷积块。
    主要作用是进行上采样并融合来自编码器的特征信息，以逐步恢复图像分辨率并生成更精确的分割结果。
    """
    def __init__(self, input_channel, output_channel, dropout):
        super(Decoder, self).__init__()
        # 定义转置卷积层，用于上采样操作，将低分辨率特征图放大
        self.conv_t = nn.ConvTranspose2d(input_channel, output_channel, stride=2, kernel_size=2)
        """
        nn.ConvTranspose2d 是转置卷积层，用于实现上采样。
        - input_channel: 输入数据的通道数。
        - output_channel: 输出数据的通道数，即上采样后特征图的通道数。
        - stride=2, kernel_size=2: 设置步长为 2 和卷积核大小为 2，使特征图在空间维度上放大两倍。
        """
        # 实例化卷积块，用于处理融合后的特征
        self.conv2d_1 = ConvBlock(output_channel * 2, output_channel, dropout)
        """
        这里的卷积块输入通道数为上采样后的通道数与对应编码器层特征通道数之和（output_channel * 2），
        用于进一步提取和融合特征，增强模型对图像细节的重建能力。
        """
        # 定义随机失活层，防止过拟合
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, skip):
        # 先对输入 x 进行转置卷积上采样操作
        x = self.conv_t(x)
        # 将上采样后的特征 x 与来自编码器的对应特征 skip 在通道维度上拼接
        x = torch.cat([x, skip], dim=1)
        # 对拼接后的特征进行随机失活操作
        x = self.dropout(x)
        # 最后通过卷积块处理融合后的特征，得到最终输出
        x = self.conv2d_1(x)

        return x

class Unet(nn.Module):
    """
    UNet模型类，包含编码器、解码器和最终分类层
    """
    def __init__(self, input_channel=1):
        super().__init__()
        self.encoder_1 = Encoder(input_channel, 64, 0.07)
        self.encoder_2 = Encoder(64, 128, 0.08)
        self.encoder_3 = Encoder(128, 256, 0.09)
        self.encoder_4 = Encoder(256, 512, 0.1)

        self.conv_block = ConvBlock(512, 1024, 0.11)

        self.decoder_1 = Decoder(1024, 512, 0.1)
        self.decoder_2 = Decoder(512, 256, 0.09)
        self.decoder_3 = Decoder(256, 128, 0.08)
        self.decoder_4 = Decoder(128, 64, 0.07)

        self.cls = nn.Conv2d(64, 1, kernel_size=1, padding=0)
        self.relu = nn.Sigmoid()
    
    def forward(self, x):
        """ ------ Encoder ------"""
        x1, p1 = self.encoder_1(x)
        x2, p2 = self.encoder_2(p1)
        x3, p3 = self.encoder_3(p2)
        x4, p4 = self.encoder_4(p3)

        """ ------ BottleNeck ------"""
        x5 = self.conv_block(p4)

        """ ------ Decoder ------"""
        x6 = self.decoder_1(x5, x4)
        x7 = self.decoder_2(x6, x3)
        x8 = self.decoder_3(x7, x2)
        x9 = self.decoder_4(x8, x1)

        """ ------ Final Layer ------"""
        x_final = self.cls(x9)
        x_final = self.relu(x_final)

        return x_final


class Trainer:
    """
    训练器类，用于训练模型并记录训练和验证指标
    """
    def __init__(self, model, num_epochs, optimizer, criterion, device):
        self.num_epochs = num_epochs
        self.optimizer = optimizer
        self.criterion = criterion
        self.model = model
        self.device = device
        self.log_interval = 15

        # Lists to store training and validation metrics
        self.train_losses = []
        self.val_losses = []
        self.train_dices = []
        self.val_dices = []

        # Best model and its metrics
        self.best_model = None
        self.best_dice = 0.0
        self.best_epoch = 0

    def dice_coeff(self, predicted, target, smooth=1e-5):
        intersection = torch.sum(predicted * target)
        union = torch.sum(predicted) + torch.sum(target)
        dice = (2. * intersection + smooth) / (union + smooth)
        return dice

    def iou(self, pred_mask, true_mask):
        intersection = torch.logical_and(pred_mask, true_mask).sum().item()
        union = torch.logical_or(pred_mask, true_mask).sum().item()
        iou_score = intersection / union if union!= 0 else 0.0
        return iou_score

    def train(self, train_dataloader, test_dataloader):
        for epoch in range(self.num_epochs):
            self.model.train()
            train_loss = 0
            train_dice = 0
            for batch in train_dataloader:
                inputs, targets = batch
                inputs, targets = inputs.to(self.device), targets.to(self.device)

                self.optimizer.zero_grad()

                outputs = self.model(inputs)
                loss = self.criterion(outputs, targets)
                loss.backward()
                self.optimizer.step()

                train_loss += loss.item()
                predicted_mask = outputs.squeeze() > 0.5
                train_dice += self.dice_coeff(predicted_mask, targets)

            train_loss /= len(train_dataloader)
            train_dice /= len(train_dataloader)

            self.train_losses.append(train_loss)
            self.train_dices.append(train_dice)

            self.model.eval()
            val_loss = 0
            val_dice = 0
            with torch.no_grad():
                for batch in test_dataloader:
                    inputs, targets = batch
                    inputs, targets = inputs.to(self.device), targets.to(self.device)

                    outputs = self.model(inputs)
                    loss = self.criterion(outputs, targets)

                    val_loss += loss.item()
                    predicted_mask = outputs.squeeze() > 0.5
                    val_dice += self.dice_coeff(predicted_mask, targets)

            val_loss /= len(test_dataloader)
            val_dice /= len(test_dataloader)

            self.val_losses.append(val_loss)
            self.val_dices.append(val_dice)

            if val_dice > self.best_dice:
                self.best_dice = val_dice
                self.best_model = self.model.state_dict()
                self.best_epoch = epoch

            if epoch % self.log_interval == 0:
                print(f'Epoch {epoch}: Train Loss: {train_loss:.4f}, Train Dice: {train_dice:.4f}, '
                      f'Val Loss: {val_loss:.4f}, Val Dice: {val_dice:.4f}')

        print(f'Best Dice: {self.best_dice:.4f} at Epoch {self.best_epoch}')
        self.model.load_state_dict(self.best_model)


if __name__ == "__main__":
    train_data, test_data = load_and_prepare_data()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    model = Unet()
    model.to(device)

    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.BCEWithLogitsLoss()

    trainer = Trainer(model, num_epochs=100, optimizer=optimizer, criterion=criterion, device=device)
    train_dataloader, test_dataloader = create_dataloaders(train_data, test_data)

    trainer.train(train_dataloader, test_dataloader)

    # 以下是加载预训练模型并进行预测的部分，可根据实际需求调整
    test_unet_model = torch.load('C:/Users/S3218/Desktop/Computer design competition/modelTrain/best_model_epoch2.pth')
    test_unet_model.eval()
    train_unet_transforms = transforms.Compose([
        transforms.Resize([128, 128]),
        transforms.ToTensor(),
    ])

    with torch.no_grad():
        img = Image.open('C:/Users/S3218/Desktop/Computer design competition/modelTrain/Dataset_BUSI_with_GT/normal/normal (10).png').convert('L')
        inputs = train_unet_transforms(img).to(device)
        inputs = inputs.unsqueeze(0)
        outputs = test_unet_model(inputs)
        pred = outputs.squeeze()

    plt.imshow(pred, cmap='gray')
    plt.show()