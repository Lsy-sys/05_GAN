import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import torchvision.utils as vutils
import numpy as np
import matplotlib.pyplot as plt
import os

# --- 1. 实验设置 & 超参数 (Experimental Settings) ---
BATCH_SIZE = 64
IMAGE_SIZE = 32
CHANNELS = 3
Z_DIM = 100  # 噪声向量的维度
NUM_EPOCHS = 50  # 训练轮数 (建议至少50轮)
LR = 0.0002  # 学习率
BETA1 = 0.5  # Adam优化器的beta1，对GAN稳定性至关重要
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 创建结果保存目录
os.makedirs("images", exist_ok=True)

print(f"Using device: {DEVICE}")

# --- 2. 数据准备 (Data Preparation) ---
# 预处理：缩放 -> 转Tensor -> 归一化到 [-1, 1] (匹配Tanh输出)
transform = transforms.Compose([
    transforms.Resize(IMAGE_SIZE),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
])

# 下载并加载 CIFAR-10
dataset = torchvision.datasets.CIFAR10(root='./data', train=True,
                                       download=True, transform=transform)
dataloader = torch.utils.data.DataLoader(dataset, batch_size=BATCH_SIZE,
                                         shuffle=True, num_workers=2)


# --- 3. 模型定义 (Model Architecture) ---

# 权重初始化函数 (DCGAN 标准设置)
def weights_init(m):
    classname = m.__class__.__name__
    if 'Conv' in classname:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif 'BatchNorm' in classname:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)


class Generator(nn.Module):
    def __init__(self):
        super(Generator, self).__init__()
        # 输入是 Z_DIM 维度的噪声，输出是 3 x 32 x 32 的图像
        self.main = nn.Sequential(
            # 输入: Z_DIM x 1 x 1 -> 4 x 4
            nn.ConvTranspose2d(Z_DIM, 256, 4, 1, 0, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(True),

            # 4 x 4 -> 8 x 8
            nn.ConvTranspose2d(256, 128, 4, 2, 1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(True),

            # 8 x 8 -> 16 x 16
            nn.ConvTranspose2d(128, 64, 4, 2, 1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(True),

            # 16 x 16 -> 32 x 32
            nn.ConvTranspose2d(64, CHANNELS, 4, 2, 1, bias=False),
            nn.Tanh()  # 输出范围 [-1, 1]
        )

    def forward(self, input):
        return self.main(input)


class Discriminator(nn.Module):
    def __init__(self):
        super(Discriminator, self).__init__()
        self.main = nn.Sequential(
            # 输入: 3 x 32 x 32 -> 16 x 16
            # 判别器第一层通常不加 BatchNorm
            nn.Conv2d(CHANNELS, 64, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),

            # 16 x 16 -> 8 x 8
            nn.Conv2d(64, 128, 4, 2, 1, bias=False),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),

            # 8 x 8 -> 4 x 4
            nn.Conv2d(128, 256, 4, 2, 1, bias=False),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),

            # 4 x 4 -> 1 (概率值)
            nn.Conv2d(256, 1, 4, 1, 0, bias=False),
            nn.Sigmoid()
        )

    def forward(self, input):
        return self.main(input).view(-1, 1).squeeze(1)




    # 2. (可选) 保存模型权重
    # torch.save(netG.state_dict(), 'netG.pth')
    # torch.save(netD.state_dict(), 'netD.pth')

print("Training Finished.")

# --- 6. 绘制 Loss 曲线 (用于报告) ---


# 把原来散落在外面的执行代码，全部缩进放到这个判断语句下面：
if __name__ == '__main__':
    # --- 1. 实验设置 ---
    BATCH_SIZE = 64
    IMAGE_SIZE = 32
    CHANNELS = 3
    Z_DIM = 100
    NUM_EPOCHS = 50
    LR = 0.0002
    BETA1 = 0.5
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    os.makedirs("images", exist_ok=True)
    print(f"Using device: {DEVICE}")

    # --- 2. 数据准备 ---
    transform = transforms.Compose([
        transforms.Resize(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])

    # 下载并加载 CIFAR-10
    dataset = torchvision.datasets.CIFAR10(root='./data', train=True,
                                           download=True, transform=transform)

    # !!! 关键点：这里的 num_workers=2 在 Windows 下必须在 if __name__ 内部运行 !!!
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=BATCH_SIZE,
                                             shuffle=True, num_workers=2)

    # --- 3. 模型定义与初始化 ---
    netG = Generator().to(DEVICE)
    netG.apply(weights_init)
    netD = Discriminator().to(DEVICE)
    netD.apply(weights_init)

    # --- 4. 损失函数与优化器 ---
    criterion = nn.BCELoss()
    optimizerD = optim.Adam(netD.parameters(), lr=LR, betas=(BETA1, 0.999))
    optimizerG = optim.Adam(netG.parameters(), lr=LR, betas=(BETA1, 0.999))

    fixed_noise = torch.randn(64, Z_DIM, 1, 1, device=DEVICE)

    # --- 5. 训练循环 ---
    print("Starting Training Loop...")

    # 用于记录Loss，画图用
    G_losses = []
    D_losses = []

    for epoch in range(NUM_EPOCHS):
        for i, data in enumerate(dataloader, 0):

            ############################
            # (1) 更新判别器 D: 最大化 log(D(x)) + log(1 - D(G(z)))
            ############################
            netD.zero_grad()

            # 1.1 训练真实图片
            real_cpu = data[0].to(DEVICE)
            b_size = real_cpu.size(0)
            label = torch.full((b_size,), 1.0, dtype=torch.float, device=DEVICE)  # 真实标签为 1

            output = netD(real_cpu)
            errD_real = criterion(output, label)
            errD_real.backward()
            D_x = output.mean().item()

            # 1.2 训练假图片
            noise = torch.randn(b_size, Z_DIM, 1, 1, device=DEVICE)
            fake = netG(noise)
            label.fill_(0.0)  # 假图片标签为 0

            output = netD(fake.detach())  # detach() 避免梯度传回 G
            errD_fake = criterion(output, label)
            errD_fake.backward()
            D_G_z1 = output.mean().item()

            errD = errD_real + errD_fake
            optimizerD.step()

            ############################
            # (2) 更新生成器 G: 最大化 log(D(G(z)))
            ############################
            netG.zero_grad()
            label.fill_(1.0)  # 生成器的目的是让判别器认为是真的 (标签设为1)

            output = netD(fake)
            errG = criterion(output, label)
            errG.backward()
            D_G_z2 = output.mean().item()

            optimizerG.step()

            # 保存 Loss
            if i % 50 == 0:
                print(f'[{epoch}/{NUM_EPOCHS}][{i}/{len(dataloader)}] '
                      f'Loss_D: {errD.item():.4f} Loss_G: {errG.item():.4f} '
                      f'D(x): {D_x:.4f} D(G(z)): {D_G_z1:.4f} / {D_G_z2:.4f}')

            G_losses.append(errG.item())
            D_losses.append(errD.item())

        # --- 每个 Epoch 结束后的操作 ---

        # 1. 保存生成图片
        with torch.no_grad():
            fake = netG(fixed_noise).detach().cpu()
        vutils.save_image(fake, f'images/fake_samples_epoch_{epoch:03d}.png', normalize=True)

    print("Training Finished.")
    plt.figure(figsize=(10, 5))
    plt.title("Generator and Discriminator Loss During Training")
    plt.plot(G_losses, label="G")
    plt.plot(D_losses, label="D")
    plt.xlabel("iterations")
    plt.ylabel("Loss")
    plt.legend()
    plt.savefig("loss_plot.png")  # 保存 Loss 图
    plt.show()

