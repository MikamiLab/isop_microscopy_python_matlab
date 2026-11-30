import numpy as np
import math
import tifffile as tiff
import pandas as pd

class Cutting():
    
    def __init__(self, file_path, z):
        
        df = pd.read_csv(file_path, header=None)
        self.crop_param_array = df.to_numpy()

        z_depth = z
        height = 300
        width = 140
        
        self.new_stack = np.zeros((z_depth, height, width), dtype=np.uint16)

    def setup(self):
        return self.crop_param_array, self.new_stack
    
    def adjust_brightness(p, delta):
        return np.clip((p - 100) * (1 + delta) + 100, 0, 65535)
