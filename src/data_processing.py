import numpy as np
from scipy.io import loadmat
import pywt
from tqdm import tqdm

from torch.utils.data import DataLoader, Dataset

def get_cwt(signal, sampling_rate=12000, totalscal=256, wavelet='cmor'):
    segment_length = len(signal)
    Fc = pywt.central_frequency(wavelet)  
    c = 2 * Fc * totalscal 
    
    scales = c / np.arange(1, totalscal + 1)
    
    i = 0
    t = np.linspace(0, len(signal)/sampling_rate, len(signal))
    
    coefficients, frequencies = pywt.cwt(np.array(signal), scales, wavelet, sampling_period=1/sampling_rate)
    coefficients = np.abs(coefficients)

    return coefficients

class SignalDataset(Dataset):
    def __init__(self, data, class_to_index):
        self.data = data
        self.class_to_index = class_to_index
        
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, index):
        return get_cwt(self.data[index]["signal"][:, 0]), self.class_to_index[self.data[index]["class"]]

path_to_class = {
    r"data\Normal\0.mat" : "Normal",
    r"data\07\B\0.mat" : "BF007",
    r"data\07\IR\0.mat" : "IF007",
    r"data\07\OR\0.mat" : "OF007",
    r"data\14\B\0.mat" : "BF014",
    r"data\14\IR\0.mat" : "IF014",
    r"data\14\OR\0.mat" : "OF014",
    r"data\21\B\0.mat" : "BF021",
    r"data\21\IR\0.mat" : "IF021",
    r"data\21\OR\0.mat" : "OF021"
}

class_to_index = dict(zip(list(path_to_class.values()), list(range(10))))
index_to_class = dict(zip(list(range(10)), list(path_to_class.values())))

def get_train_val_test_data(s=128, window_size=1024):
    train_data, val_data, test_data = list(), list(), list()
    
    for path in tqdm(list(path_to_class.keys())):
        data = loadmat(path)
        signal = data[list(data.keys())[3]]
    
        train_end_index = int(len(signal) * 0.6)
        val_end_index = int(len(signal) * 0.2) + train_end_index
        test_end_index = len(signal) - 1
    
        for i in range(0, train_end_index + 1 - s, s):
            train_data.append({"signal": signal[i:i + window_size], "class": path_to_class[path]})
    
        for i in range(train_end_index + 1, val_end_index + 1 - s, s):
            val_data.append({"signal": signal[i:i + window_size], "class": path_to_class[path]})
    
        for i in range(val_end_index + 1, test_end_index + 1 - s, s):
            if len(signal[i:i + window_size]) == window_size:
                test_data.append({"signal": signal[i:i + window_size], "class": path_to_class[path]})

    return train_data, val_data, test_data

def get_train_val_test_loaders(train_data, val_data, test_data, class_to_index, batch_size=16):
    train_dataset = SignalDataset(train_data, class_to_index)
    val_dataset = SignalDataset(val_data, class_to_index)
    test_dataset = SignalDataset(test_data, class_to_index)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader,test_loader
    