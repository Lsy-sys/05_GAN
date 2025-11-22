import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import torchvision.utils as vutils
import numpy as np
import matplotlib.pyplot as plt
import os

# --- 1. 实验设置 ---
BATCH_SIZE = 64
IMAGE_SIZE = 32
CHANNELS = 3
Z_DIM = 100  # 噪声维度
NUM_CLASSES = 10  # CIFAR-10 有10类
EMBED_SIZE = 10  # 标签嵌入维度 (用于Generator)
NUM_EPOCHS = 50  # 建议跑 50-100 轮
LR = 0.0002
BETA1 = 0.5
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

os.makedirs("images_cgan", exist_ok=True)  # 创建专门保存cGAN结果的文件夹
print(f"Using device: {DEVICE}")

# --- 2. 数据准备 ---
transform = transforms.Compose([
    transforms.Resize(IMAGE_SIZE),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
])

dataset = torchvision.datasets.CIFAR10(root='./data', train=True,
                                       download=True, transform=transform)

# !!! 关键修正：Windows下 num_workers=0 避免多进程报错 !!!
dataloader = torch.utils.data.DataLoader(dataset, batch_size=BATCH_SIZE,
                                         shuffle=True, num_workers=0)


# --- 3. 模型定义 (核心修改部分) ---

# 权重初始化
def weights_init(m):
    classname = m.__class__.__name__
    if 'Conv' in classname:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif 'BatchNorm' in classname:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)


class ConditionalGenerator(nn.Module):
    def __init__(self):
        super(ConditionalGenerator, self).__init__()
        # 定义标签的 Embedding: 输入类别索引，输出 Embedding 向量
        self.label_emb = nn.Embedding(NUM_CLASSES, EMBED_SIZE)

        # 输入通道数 = 噪声维度 + 标签嵌入维度
        in_channels = Z_DIM + EMBED_SIZE

        self.main = nn.Sequential(
            # Input: (Z_DIM + EMBED_SIZE) x 1 x 1
            nn.ConvTranspose2d(in_channels, 256, 4, 1, 0, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(True),

            nn.ConvTranspose2d(256, 128, 4, 2, 1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(True),

            nn.ConvTranspose2d(128, 64, 4, 2, 1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(True),

            nn.ConvTranspose2d(64, CHANNELS, 4, 2, 1, bias=False),
            nn.Tanh()
        )

    def forward(self, noise, labels):
        # 1. 处理标签: (Batch) -> (Batch, Embed_Size)
        c = self.label_emb(labels)
        # 2. 调整形状以进行拼接: (Batch, Embed_Size, 1, 1)
        c = c.view(c.shape[0], c.shape[1], 1, 1)
        # 3. 将噪声和标签拼接: 维度变为 100 + 10 = 110
        x = torch.cat([noise, c], 1)
        return self.main(x)


class ConditionalDiscriminator(nn.Module):
    def __init__(self):
        super(ConditionalDiscriminator, self).__init__()
        # 为判别器定义标签 Embedding
        # 这里我们将标签映射为一张图片的大小 (32*32)，以便和图像在通道上拼接
        self.label_emb = nn.Embedding(NUM_CLASSES, IMAGE_SIZE * IMAGE_SIZE)

        # 输入通道数 = 图像通道(3) + 标签通道(1)
        self.main = nn.Sequential(
            nn.Conv2d(CHANNELS + 1, 64, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(64, 128, 4, 2, 1, bias=False),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(128, 256, 4, 2, 1, bias=False),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(256, 1, 4, 1, 0, bias=False),
            nn.Sigmoid()
        )

    def forward(self, img, labels):
        # 1. 处理标签: (Batch) -> (Batch, 32*32)
        c = self.label_emb(labels)
        # 2. 调整形状为图片大小: (Batch, 1, 32, 32)
        c = c.view(c.shape[0], 1, IMAGE_SIZE, IMAGE_SIZE)
        # 3. 将图像和标签拼接: Channel变为 3 + 1 = 4
        x = torch.cat([img, c], 1)
        return self.main(x).view(-1, 1).squeeze(1)


# 初始化模型
netG = ConditionalGenerator().to(DEVICE)
netG.apply(weights_init)
netD = ConditionalDiscriminator().to(DEVICE)
netD.apply(weights_init)

# --- 4. 训练循环 (包含标签处理) ---
criterion = nn.BCELoss()
optimizerD = optim.Adam(netD.parameters(), lr=LR, betas=(BETA1, 0.999))
optimizerG = optim.Adam(netG.parameters(), lr=LR, betas=(BETA1, 0.999))

# **重要**：创建一个固定的标签列表，用于在训练过程中观察生成效果
# 生成 100 张图，每 10 张对应一个类别 (0-9)
fixed_noise = torch.randn(100, Z_DIM, 1, 1, device=DEVICE)
fixed_labels = torch.tensor([i for i in range(10) for _ in range(10)], device=DEVICE)
# 上面这行代码会生成 [0,0,..,0, 1,1,..,1, ..., 9,9,..,9]

print("Starting cGAN Training...")

G_losses = []
D_losses = []

for epoch in range(NUM_EPOCHS):
    for i, (data, labels) in enumerate(dataloader, 0):

        # 准备真实数据
        real_cpu = data.to(DEVICE)
        labels = labels.to(DEVICE)  # 真实标签
        b_size = real_cpu.size(0)

        # 标签定义
        real_target = torch.full((b_size,), 1.0, dtype=torch.float, device=DEVICE)
        fake_target = torch.full((b_size,), 0.0, dtype=torch.float, device=DEVICE)

        ############################
        # (1) 更新 D
        ############################
        netD.zero_grad()

        # 训练真实图片 (传入 real_cpu 和 labels)
        output = netD(real_cpu, labels)
        errD_real = criterion(output, real_target)
        errD_real.backward()

        # 训练假图片
        # 生成随机噪声 和 随机标签
        noise = torch.randn(b_size, Z_DIM, 1, 1, device=DEVICE)
        gen_labels = torch.randint(0, NUM_CLASSES, (b_size,), device=DEVICE)

        fake = netG(noise, gen_labels)

        # D 判断假图片 (传入 fake 和 gen_labels)
        output = netD(fake.detach(), gen_labels)
        errD_fake = criterion(output, fake_target)
        errD_fake.backward()

        errD = errD_real + errD_fake
        optimizerD.step()

        ############################
        # (2) 更新 G
        ############################
        netG.zero_grad()

        # G 想骗过 D，所以 target 设为 1
        output = netD(fake, gen_labels)
        errG = criterion(output, real_target)
        errG.backward()

        optimizerG.step()

        # 记录 Loss
        G_losses.append(errG.item())
        D_losses.append(errD.item())

        if i % 100 == 0:
            print(f'[{epoch}/{NUM_EPOCHS}][{i}/{len(dataloader)}] Loss_D: {errD.item():.4f} Loss_G: {errG.item():.4f}')

    # --- 保存生成图片 ---
    with torch.no_grad():
        # 使用固定的噪声和标签生成图片，便于观察模型是否学会了类别控制
        fake = netG(fixed_noise, fixed_labels).detach().cpu()

    # nrow=10 表示每行显示 10 张图（正好对应我们的 fixed_labels 设置，每一行是一个类别）
    vutils.save_image(fake, f'images_cgan/cgan_epoch_{epoch:03d}.png', normalize=True, nrow=10)

print("Training Finished.")

# 绘制 Loss
plt.figure(figsize=(10, 5))
plt.plot(G_losses, label="G")
plt.plot(D_losses, label="D")
plt.legend()
plt.savefig("images_cgan/loss_plot.png")
plt.show()