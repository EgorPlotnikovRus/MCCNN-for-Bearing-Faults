from torch import nn
import torch
import numpy as np

class IPAM(nn.Module):
    def __init__(self, in_channels):
        super(IPAM, self).__init__()
        self.in_channels = in_channels
        self.conv2d_X = nn.Conv2d(in_channels=self.in_channels,
                      out_channels=self.in_channels,
                      kernel_size=1)
    
        self.conv2d_Y = nn.Conv2d(in_channels=self.in_channels,
                      out_channels=self.in_channels,
                      kernel_size=self.in_channels // 2 + 1,
                      padding=int(np.round(self.in_channels // 4 - 1 / 2)))

        self.conv2d_Z = nn.Conv2d(in_channels=self.in_channels,
                      out_channels=self.in_channels,
                      kernel_size=self.in_channels // 4 + 1,
                      padding=int(np.round(self.in_channels // 8 - 1 / 4)))

        self.softmax = torch.nn.Softmax(dim=-2)
        
        
    def forward(self, x):
        X = self.conv2d_X(x)
        Y = self.conv2d_Y(x)
        Z = self.conv2d_Z(x)

        X = torch.reshape(X, (X.shape[0], X.shape[1], -1))
        Y = torch.reshape(Y, (Y.shape[0], Y.shape[1], -1))
        Z = torch.reshape(Z, (Z.shape[0], Z.shape[1], -1))

        S = self.softmax(X.permute(0, 2, 1) @ Y)

        B = Z @ S
        B = B.reshape(x.shape)
        
        out = x + B
        
        return out


class ICAM(nn.Module):
    def __init__(self, in_channels, height, width):
        super(ICAM, self).__init__()
        self.in_channels = in_channels
        self.height = height
        self.width = width

        self.conv2d_X = nn.Conv2d(in_channels=self.in_channels,
                      out_channels=self.in_channels,
                      kernel_size=1)
    
        self.conv2d_Y = nn.Conv2d(in_channels=self.in_channels,
                      out_channels=self.in_channels,
                      kernel_size=(self.height // 2 + 1, self.width // 2 + 1),
                      padding=(int(np.round(self.height // 4 - 1 / 2)), int(np.round(self.width // 4 - 1 / 2)))
        )

        self.conv2d_Z = nn.Conv2d(in_channels=self.in_channels,
                      out_channels=self.in_channels,
                      kernel_size=(self.height // 4 + 1, self.width // 4 + 1),
                      padding=(int(np.round(self.height // 8 - 1 / 4)), int(np.round(self.width // 8 - 1 / 4)))
        )

        self.softmax = torch.nn.Softmax(dim=-1)
        
        
    def forward(self, x):
        X = self.conv2d_X(x)
        Y = self.conv2d_Y(x)
        Z = self.conv2d_Z(x)

        X = torch.reshape(X, (X.shape[0], X.shape[1], -1))
        Y = torch.reshape(Y, (Y.shape[0], Y.shape[1], -1))
        Z = torch.reshape(Z, (Z.shape[0], Z.shape[1], -1))

        M = self.softmax(Y @ Z.permute(0, 2, 1))

        B = M @ X
        B = B.reshape(x.shape)
        
        out = x + B
        
        return out


class IDAM(nn.Module):
    def __init__(self, in_channels, height, width):
        super(IDAM, self).__init__()
        self.in_channels = in_channels
        self.height = height
        self.width = width

        self.ipam = IPAM(in_channels=in_channels)
        self.icam = ICAM(in_channels=in_channels, height=height, width=width)
        
    def forward(self, x):
        out = self.ipam(x) + self.icam(x)
    
        return out

class ISEAM(nn.Module):
    def __init__(self, in_channels, kernel_size=3, stride=2, reduction_ratio=16):
        super(ISEAM, self).__init__()
        self.in_channels = in_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.reduction_ratio = reduction_ratio
        
        self.lmp = torch.nn.MaxPool2d(kernel_size=self.kernel_size, stride=self.stride)
        self.lap = torch.nn.AvgPool2d(kernel_size=self.kernel_size, stride=self.stride)
        self.gap = torch.nn.AdaptiveAvgPool2d((1, 1))
        self.fc1 = torch.nn.Linear(in_features=self.in_channels, out_features=self.in_channels // reduction_ratio)
        self.relu = torch.nn.modules.activation.ReLU()
        self.fc2 = torch.nn.Linear(in_features=self.in_channels // reduction_ratio, out_features=self.in_channels)
        self.sigmoid = torch.nn.Sigmoid()
        
    def forward(self, x):
        y_max = self.lmp(x)
        y_avg = self.lap(x)


        z_max = self.gap(y_max)
        z_avg = self.gap(y_avg)

        z_c = (z_max + z_avg).squeeze(-1).squeeze(-1)

        out = self.sigmoid(self.fc2(self.relu(self.fc1(z_c))))

        out = x * out.unsqueeze(-1).unsqueeze(-1)
        return out


class MCCNN(nn.Module):
    def __init__(self, height, width, conv_kernel_size, pool_kernel_size, filters, conv_stride=1, pool_stride=2):
        super(MCCNN, self).__init__()
        self.height = height
        self.width = width
        self.conv_kernel_size = conv_kernel_size
        self.pool_kernel_size = pool_kernel_size
        self.filters = filters
        self.conv_stride = conv_stride
        self.pool_stride = pool_stride
        
        self.net_1 = torch.nn.ModuleList([
             torch.nn.Conv2d(in_channels=1,
                             out_channels=self.filters[0][0],
                             kernel_size=self.conv_kernel_size[0][0], 
                             padding=(self.conv_kernel_size[0][0] - 1) // 2),
            torch.nn.MaxPool2d(kernel_size=self.pool_kernel_size[0][0], 
                               stride=self.pool_stride),
            IDAM(in_channels=self.filters[0][0], height=self.height // 2, width=self.width // 2),
            torch.nn.Conv2d(in_channels=self.filters[0][0],
                             out_channels=self.filters[0][1],
                             kernel_size=self.conv_kernel_size[0][1],
                             padding=(self.conv_kernel_size[0][1] - 1) // 2),
            torch.nn.MaxPool2d(kernel_size=self.pool_kernel_size[0][1], 
                               stride=self.pool_stride),
            ISEAM(in_channels=self.filters[0][1])
        ])

        self.net_2 = torch.nn.ModuleList([
             torch.nn.Conv2d(in_channels=1,
                             out_channels=self.filters[1][0],
                             kernel_size=self.conv_kernel_size[1][0],
                             padding=(self.conv_kernel_size[1][0] - 1) // 2),
            torch.nn.MaxPool2d(kernel_size=self.pool_kernel_size[1][0], 
                               stride=self.pool_stride),
            IDAM(in_channels=self.filters[1][0], height=self.height // 2, width=self.width // 2),
            torch.nn.Conv2d(in_channels=self.filters[1][0],
                             out_channels=self.filters[1][1],
                             kernel_size=self.conv_kernel_size[1][1],
                             padding=(self.conv_kernel_size[1][1] - 1) // 2),
            torch.nn.MaxPool2d(kernel_size=self.pool_kernel_size[1][1], 
                               stride=self.pool_stride),
            ISEAM(in_channels=self.filters[1][1])
        ])

        self.net_3 = torch.nn.ModuleList([
             torch.nn.Conv2d(in_channels=1,
                             out_channels=self.filters[2][0],
                             kernel_size=self.conv_kernel_size[2][0],
                             padding=(self.conv_kernel_size[2][0] - 1) // 2),
            torch.nn.MaxPool2d(kernel_size=self.pool_kernel_size[2][0], 
                               stride=self.pool_stride),
            IDAM(in_channels=self.filters[2][0], height=self.height // 2, width=self.width // 2),
            torch.nn.Conv2d(in_channels=self.filters[2][0],
                             out_channels=self.filters[2][1],
                             kernel_size=self.conv_kernel_size[2][1],
                             padding=(self.conv_kernel_size[2][1] - 1) // 2),
            torch.nn.MaxPool2d(kernel_size=self.pool_kernel_size[2][1], 
                               stride=self.pool_stride),
            ISEAM(in_channels=self.filters[2][1])
        ])

        self.fc1 = torch.nn.Linear(in_features=self.height//4 * self.width//4 * (self.filters[0][1] + self.filters[1][1] + self.filters[2][1]), out_features=512)
        self.relu = torch.nn.modules.activation.ReLU()
        self.fc2 = torch.nn.Linear(in_features=512, out_features=10)

        
    def forward(self, x):
        x = x.unsqueeze(1)
        x = torch.nn.functional.interpolate(x, size=(64, 64), mode='bilinear', align_corners=False).float()
        
        x_1 = x
        for layer in self.net_1:
            x_1 = layer(x_1)
    
        x_2 = x
        for layer in self.net_2:
            x_2 = layer(x_2)
    
        x_3 = x
        for layer in self.net_3:
            x_3 = layer(x_3)
        
        x_v = torch.cat([x_1, x_2, x_3], dim=1).flatten(start_dim=1)

        out = self.fc2(self.relu(self.fc1(x_v)))
                
        return out