import os
from tqdm import tqdm

import numpy as np
import seaborn as sns
from sklearn.metrics import confusion_matrix, f1_score, classification_report

import torch

from .data_processing import path_to_class, class_to_index, index_to_class, get_train_val_test_data, get_train_val_test_loaders, get_cwt
from .model import MCCNN 

import warnings
warnings.filterwarnings("ignore", category=FutureWarning)


def calculate_accuracy(y_pred, y_true):
    correct = (torch.argmax(y_pred, 1) == y_true).sum().item()
    accuracy = correct / y_true.size(0) 
    return accuracy
    
def fit_model(train_loader, val_loader, model, lr=0.001, epoches=5, device='cpu'):
    model = model.to(device)
    loss_func = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    best_val_loss = 1000.0

    best_model = None

    for epoch in range(epoches): 
        model.train()
        total_train_loss = 0
        total_val_loss = 0 
        val_acc = 0
        num_train_batches = 0
        num_val_batches = 0
        
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch + 1}", leave=True)
        for (X, y) in progress_bar:
            optimizer.zero_grad()
            X, y = X.to(device), y.to(device)
            pred = model(X)
            loss = loss_func(pred, y)
            total_train_loss += loss.item()
            loss.backward()
            optimizer.step()
            num_train_batches += 1

        print(f"train loss after {epoch} epoch = {total_train_loss / num_train_batches}")


        model.eval()

        progress_bar = tqdm(val_loader, desc=f"Epoch {epoch + 1}", leave=True)
        with torch.no_grad():
            for (X, y) in progress_bar:
                X, y = X.to(device), y.to(device)
                pred = model(X)
                loss = loss_func(pred, y)
                total_val_loss += loss.item()
                num_val_batches += 1
                val_acc += calculate_accuracy(pred, y)
                
        print(f"val loss after {epoch} epoch = {total_val_loss / num_val_batches}     acc = {val_acc / num_val_batches}")

        if(total_val_loss / num_val_batches < best_val_loss):
            best_val_loss = total_val_loss / num_val_batches
            best_model = model

    return best_model

def test(test_loader, model, device):
    model = model.to(device)
    model.eval()
    res_pred = list()
    res_y = list()
    progress_bar = tqdm(test_loader, leave=True)
    
    with torch.no_grad():
        for (X, y) in progress_bar:
            X, y = X.to(device), y.to(device)
            pred = model(X)

            res_pred.append(torch.argmax(pred, dim=1))
            res_y.append(y)

        res_pred = torch.cat(res_pred)
        res_y = torch.cat(res_y)

    sns.heatmap(confusion_matrix(res_y.to('cpu'), res_pred.to('cpu')), annot=True, fmt=".0f", xticklabels=list(path_to_class.values()), yticklabels=list(path_to_class.values()))
    report = classification_report(res_y.to('cpu'), res_pred.to('cpu'), target_names=list(path_to_class.values()))
    print(report)

if __name__ == "__main__":
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    train_data, val_data, test_data = get_train_val_test_data(s=128, window_size=1024)
    train_loader, val_loader, test_loader = get_train_val_test_loaders(train_data, val_data, test_data, class_to_index, batch_size=32)

    conv_kernel_size = [[9, 5], [9, 7], [9, 3]]
    pool_kernel_size = [[2, 2], [2, 2], [2, 2]]
    filters = [[64, 32], [32, 16], [128, 64]]
    conv_stride = 1
    pool_stride = 2
    
    mccnn = MCCNN(height=64, width=64, conv_kernel_size=conv_kernel_size, 
              pool_kernel_size=pool_kernel_size, filters=filters, conv_stride=conv_stride, pool_stride=pool_stride)
    
    best_model = fit_model(train_loader, val_loader, mccnn, lr=0.00001, epoches=10, device=device)
    
    if not os.path.exists(r"..\checkpoints"):
        os.makedirs(r"..\checkpoints")
    
    torch.save(best_model.state_dict(), r"..\checkpoints\model.pth")