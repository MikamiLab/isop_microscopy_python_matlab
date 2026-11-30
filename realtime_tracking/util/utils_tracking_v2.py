'''
original code is Tracking_kalmanfilter.py (Commits on Apr 19, 2024)
Shishido add some code and modify original code for using in the project. 
'''

# Standard library imports
import time

# Third-party library imports
import cupy as cp

# from cupyx.profiler import benchmark
import numpy as np
import matplotlib.pyplot as plt
# import torch
from skimage.feature import peak_local_max

# from cucim.skimage.feature import peak_local_max    # For use with cupy
from scipy.ndimage import maximum_filter as maximum_filter_cpu
from scipy.ndimage import gaussian_filter as gaussian_filter_cpu
from cupyx.scipy.ndimage import maximum_filter as maximum_filter_gpu
from cupyx.scipy.ndimage import gaussian_filter as gaussian_filter_gpu

# from cucim.skimage.util import crop    # Alternative cropping function for use with cupy
from skimage import io
from skimage import measure
from skimage.segmentation import watershed

import napari  # Added import for napari

# Local/application-specific imports
#from util.utils import check_image_information, transform_for_napari

#from filterpy.kalman import KalmanFilter
from scipy.optimize import linear_sum_assignment,curve_fit
from scipy import ndimage
from scipy.spatial.distance import squareform, pdist

class Detect2Tracking:
    """
    A class for detecting and tracking objects in a 3D image stack.

    Attributes:
    - path: str
        The path to the image file.
    - device: torch.device
        The device (CPU or GPU) used for processing.

    Methods:
    - __init__(self, img_path)
        Initializes the Detect2Tracking object with the image path and device information.
    - read_img_single_vol(self, t, ch=1, do_check=True)
        Reads a single volume of the image and returns it.
    - plot_coordinate_on_mip(self, mip_img, coordinate)
        Plots the coordinates on the maximum intensity projection (MIP) image.
    - custom_peak_local_max(self, img, min_dist, detect_num, footprint, threshold, do_profile=False)
        Finds local maxima in an image and returns their coordinates and intensities.
    - custom_detect_roi(self, t, min_dist, detect_num, footprint, do_profile=False)
        Detects regions of interest (ROIs) in a single volume of the image and returns the coordinates and a record.
    - reshape_array(self, origin_coordinate_list, next_coordinate_array)
        Reshapes an array of coordinates to include an additional dimension.
    - record_peak(self, peak_record, peak)
        Appends a new set of peak coordinates to the existing record of peaks.
    """
    def __init__(self):
        """
        Initializes the Detect2Tracking object.

        Parameters:
        - img_path: str
            The path to the image file.
        """
        self.filters = {}
        self.observed_points = []  # 追跡された座標のリストを保持
        self.predicted_points = []  # 予測された座標のリストを保持

    def read_img_single_vol(self, t, ch=1, do_check=True):
        """
        Reads a single volume of the image and returns it.

        Parameters:
        - t: int
            The time index of the volume to read.
        - ch: int, optional
            The channel index of the volume to read.
        - do_check: bool, optional
            Whether to check the image information.

        Returns:
        - img: ndarray
            The single volume of the image.
        """
        try:
            img = io.imread(self.path + f"t{t}.aivia.tif")
            img = img[ch]
            print("Done read image!")
            if do_check:
                check_image_information(img)
            return img

        except FileNotFoundError as f:
            print(f"Image loading error occurs: {f}")

    def plot_coordinate_on_mip(self, mip_img, coordinate):
        """
        Plots the coordinates on the maximum intensity projection (MIP) image.

        Parameters:
        - mip_img: ndarray
            The maximum intensity projection (MIP) image.
        - coordinate: ndarray
            The coordinates to plot on the MIP image.
        """
        plt.imshow(mip_img, cmap="gray")
        plt.scatter(coordinate[:, 2], coordinate[:, 1], s=10, c="red")
        plt.show()
    
    def plot_coordinate_on_mip_with_num(self, mip_img, coordinate, save_flag, folder):
        """
        Plots the coordinates on the maximum intensity projection (MIP) image and labels each point with its index.

        Parameters:
        - mip_img: ndarray
            The maximum intensity projection (MIP) image.
        - coordinate: ndarray
            The coordinates to plot on the MIP image.
        """
        plt.figure(dpi=150)  # DPIを指定
        plt.imshow(mip_img, cmap="gray")
        plt.scatter(coordinate[:, 2], coordinate[:, 1], s=10, c="red")
        
        # 各点にインデックスを追加
        for i, (x, y) in enumerate(zip(coordinate[:, 2], coordinate[:, 1])):
            plt.text(x, y, str(i), color="red", fontsize=8, ha='right', va='bottom')
        
        if save_flag:
            plt.savefig(f"{folder}\detected.jpeg", format="jpeg")

        plt.show()

    
    def make_montage_img(image, gap=10):
        """
        Create a montage image by combining multiple images.

        Parameters:
        img (numpy.ndarray): The input image array with shape (nz, ny, nx).
        gap (int, optional): The gap size between images in the montage. Default is 10.

        Returns:
        numpy.ndarray: The montage image with shape (ny+nz+10, nx+nz+10).
        """
        # if len(img.shape)==4:
        #     nz, ny, nx = img[1].shape
        #     montage = np.zeros((ny+nz+10, nx+nz+10), dtype=img.dtype)
        #     montage[:ny, :nx] = np.max(img[1], axis=0)
        #     montage[ny+gap:, :nx] = np.max(img[1], axis=1)
        #     montage[:ny, nx+gap:] = np.max(img[1], axis=2).transpose()
        #     return montage
        # else:
        img =np.array(image)
        nz, ny, nx = img.shape[0], img.shape[1], img.shape[2]
        montage = np.zeros((ny+nz+10, nx+nz+10), dtype=img.dtype)
        montage[:ny, :nx] = np.max(img, axis=0)
        montage[ny+gap:, :nx] = np.max(img, axis=1)
        montage[:ny, nx+gap:] = np.max(img, axis=2).transpose()
        return montage
    
    def plot_coordinate_on_mip_montage(self, mip_img, coordinate):
        """
        Plots the coordinates on the maximum intensity projection (MIP) image.

        Parameters:
        - mip_img: ndarray
            The maximum intensity projection (MIP) image.
        - coordinate: ndarray
            The coordinates to plot on the MIP image.
        """
        img = self.make_montage_img(mip_img)
        
        plt.imshow(img, cmap="gray")
        plt.scatter(coordinate[:, 2], coordinate[:, 1], s=10, c="red")
        plt.scatter(coordinate[:, 2], coordinate[:, 1]+mip_img.shape[1]+10, s=10, c="red")
        plt.scatter(coordinate[:, 0]+mip_img.shape[2]+10, coordinate[:, 1], s=10, c="red")
        plt.show()

    def custom_peak_local_max(
        self, 
        img, 
        min_dist, 
        detect_num, 
        footprint, 
        threshold, 
        use_gpu, 
        do_profile=False
    ):
        """
        Finds local maxima in an image and returns their coordinates and intensities.

        Parameters:
        - img: ndarray
            Input image.
        - min_dist: int
            Minimum number of pixels separating peaks.
        - detect_num: int
            Number of peaks to detect.
        - footprint: ndarray, optional
            Structuring element used to define the neighborhood of each pixel.
        - threshold: float, optional
            Minimum intensity value for a peak to be considered valid.
        - do_profile: bool, optional
            Whether to profile the function execution time.

        Returns:
        - peaks_with_intensities: ndarray
            Array of shape (N, 3) containing the coordinates (x, y) and intensities of the detected peaks.
        """
        # Apply a maximum filter to the image with the specified size or footprint.
        # This creates a filtered image where each pixel's value is replaced by the maximum value
        # in its neighborhood defined by the footprint or the size.
        if use_gpu:
            xp = cp
            _local_max = maximum_filter_gpu(img, size=2 * min_dist + 1, footprint=footprint)
        else:
            xp = np
            _local_max = maximum_filter_cpu(img, size=2 * min_dist + 1, footprint=footprint)

        # Create a mask where true values correspond to pixels that are equal to the local maxima.
        # This is a way to identify potential peak locations.
        _peak_mask = img == _local_max

        # Initialize a mask to exclude peaks at the edges of the image.
        # This is done to avoid detecting peaks at the boundaries, where the analysis might be less reliable.
        edge_exclusion_mask = xp.ones_like(_peak_mask)
        edge_exclusion_mask[:min_dist, :, :] = 0
        edge_exclusion_mask[-min_dist:, :, :] = 0
        edge_exclusion_mask[:, :min_dist, :] = 0
        edge_exclusion_mask[:, -min_dist:, :] = 0
        edge_exclusion_mask[:, :, :min_dist] = 0
        edge_exclusion_mask[:, :, -min_dist:] = 0

        # Combine the peak mask with the edge exclusion mask to eliminate edge peaks.
        _peak_mask = xp.logical_and(_peak_mask, edge_exclusion_mask)

        # Find the coordinates of all potential peaks after applying the edge exclusion.
        peaks = xp.argwhere(_peak_mask)

        # Retrieve the intensity values of the detected peaks.
        intensities = img[_peak_mask]

        # Filter out peaks with intensities below the specified threshold.
        valid_idx = xp.where(intensities >= threshold)[0]

        # If more valid peaks are found than the desired number, select the top `detect_num` based on intensity.
        # Otherwise, use all valid peaks.
        if len(valid_idx) > detect_num:
            idx = xp.argsort(intensities[valid_idx])[::-1][:detect_num]
        else:
            idx = xp.argsort(intensities[valid_idx])[::-1]

        # Sort the peaks and their intensities based on the filtering and selection done above.
        sorted_peaks = peaks[valid_idx][idx]
        sorted_intensities = intensities[valid_idx][idx]

        # Combine the peak coordinates with their intensities for the final output.
        peaks_with_intensities = xp.concatenate(
            (sorted_peaks, sorted_intensities[:, xp.newaxis]), axis=1
        )

        # Optionally sort the resulting peaks by their spatial coordinates (useful for consistent ordering).
        peaks_idx = xp.argsort(peaks_with_intensities[:, 0])
        peaks_with_intensities = peaks_with_intensities[peaks_idx]

        return peaks_with_intensities

    def custom_detect_roi(
        self, 
        image, 
        t, 
        min_dist, 
        detect_num, 
        footprint, 
        use_gpu,
        do_profile=False
    ):
        """
        Detect regions of interest (ROIs) in a single volume of an image at time t,
        using custom peak detection settings.

        Parameters:
        - t (int): The time point (volume) of the image to analyze.
        - min_dist (int): The minimum distance between detected peaks, to avoid clustering.
        - detect_num (int): The maximum number of peaks to detect.
        - footprint (numpy.ndarray): The local region around each pixel considered for the peak.
        - do_profile (bool, optional): Flag to enable profiling information (timing).

        Returns:
        - peaks_with_intensities (numpy.ndarray): Array containing the detected peaks along with their intensities.
        - peak_record_initial (numpy.ndarray): Initial record of the detected peaks with a time index column prepended.

        The function first reads a single volume of the image at time t, then uses a custom peak detection method
        to identify the most prominent peaks based on the specified parameters. The detected peaks are then prepared
        for further analysis by adding a time index and initializing a record for tracking.
        """

        # Read a single volume of the image at the specified time point.
            ## original code
            # img = self.read_img_single_vol(t, ch=1)
            # print(f"Image shape: {img.shape}")
        ## shishido's code
        if use_gpu:
            xp = cp
            img = xp.asarray(image)
        else:
            xp = np
            img = image

        # Start timing the detection process if profiling is enabled.
            # start = time.time()

        # Detect peaks within the image using the specified parameters.
        # Returns coordinates and intensities of detected peaks.
        peaks_with_intensities = self.custom_peak_local_max(
            img, min_dist, detect_num, footprint, 200, use_gpu
        )  # shape: (track_num, 4)

        # Print the time taken for detection if profiling is enabled.
            # print(f"Detection complete at {time.time() - start} s")

        # Initialize a column of zeros to serve as the time index for each detected peak.
        time_index_column = xp.zeros((peaks_with_intensities.shape[0], 1), dtype=int)

        # Concatenate the time index column with the detected peaks and their intensities.
        peaks_with_intensities_reshaped = xp.hstack(
            (time_index_column, peaks_with_intensities)
        )

        # Initialize the peak record array with dimensions suitable for storing the detected peaks over time.
        peak_record_initial = xp.zeros(
            (
                1,
                peaks_with_intensities_reshaped.shape[0],
                peaks_with_intensities_reshaped.shape[1],
            )
        )

        # Insert the reshaped peaks_with_intensities data into the first entry of the peak record.
        peak_record_initial[0, :, :] = peaks_with_intensities_reshaped

        if use_gpu:
            peaks_with_intensities = xp.asnumpy(peaks_with_intensities)
            peak_record_initial = xp.asnumpy(peak_record_initial)

        return peaks_with_intensities, peak_record_initial
    
    def custom_peak_local_max_sort(
        self, 
        img, 
        min_dist, 
        detect_num, 
        footprint, 
        threshold, 
        use_gpu, 
        do_profile=False
    ):
        """
        Finds local maxima in an image and returns their coordinates and intensities.

        Parameters:
        - img: ndarray
            Input image.
        - min_dist: int
            Minimum number of pixels separating peaks.
        - detect_num: int
            Number of peaks to detect.
        - footprint: ndarray, optional
            Structuring element used to define the neighborhood of each pixel.
        - threshold: float, optional
            Minimum intensity value for a peak to be considered valid.
        - do_profile: bool, optional
            Whether to profile the function execution time.

        Returns:
        - peaks_with_intensities: ndarray
            Array of shape (N, 3) containing the coordinates (x, y) and intensities of the detected peaks.
        """
        # Apply a maximum filter to the image with the specified size or footprint.
        if use_gpu:
            xp = cp
            # ** UserWarning: ignoring size because footprint is set **
            # _local_max = maximum_filter_gpu(img, size=2 * min_dist + 1, footprint=footprint)
            _local_max = maximum_filter_gpu(img, footprint=footprint) 
        else:
            xp = np
            # _local_max = maximum_filter_cpu(img, size=2 * min_dist + 1, footprint=footprint)
            _local_max = maximum_filter_cpu(img, footprint=footprint)

        # Create a mask where true values correspond to pixels that are equal to the local maxima.
        _peak_mask = img == _local_max

        ## ** mask処理により，エッジのピークを除外することができるが，端の存在する輝度値の高い細胞がｓ検出されない ** 
        # Initialize a mask to exclude peaks at the edges of the image.
        # edge_exclusion_mask = xp.ones_like(_peak_mask)
        # edge_exclusion_mask[:min_dist, :, :] = 0
        # edge_exclusion_mask[-min_dist:, :, :] = 0
        # edge_exclusion_mask[:, :min_dist, :] = 0
        # edge_exclusion_mask[:, -min_dist:, :] = 0
        # edge_exclusion_mask[:, :, :min_dist] = 0
        # edge_exclusion_mask[:, :, -min_dist:] = 0

        # # Combine the peak mask with the edge exclusion mask to eliminate edge peaks.
        # _peak_mask = xp.logical_and(_peak_mask, edge_exclusion_mask)

        # Find the coordinates of all potential peaks after applying the edge exclusion.
        peaks = xp.argwhere(_peak_mask)

        # Retrieve the intensity values of the detected peaks.
        intensities = img[_peak_mask]

        # Filter out peaks with intensities below the specified threshold.
        valid_idx = xp.where(intensities >= threshold)[0]

        # If no valid peaks exist after filtering, return an empty array.
        if len(valid_idx) == 0:
            return xp.array([])

        # Sort the valid peaks by intensity (in descending order).
        sorted_idx = xp.argsort(intensities[valid_idx])[::-1]

        # Select the top `detect_num` peaks based on the sorted intensities.
        if len(sorted_idx) > detect_num:
            selected_idx = sorted_idx[:detect_num]
        else:
            selected_idx = sorted_idx

        # Extract the coordinates and intensities of the selected peaks.
        sorted_peaks = peaks[valid_idx][selected_idx]
        sorted_intensities = intensities[valid_idx][selected_idx]
        # print(f"sorted peaks = {sorted_peaks.get()}")
        # print(f"sorted intensities = {sorted_intensities.get()}")
        # 近接するピークを削除．25.4.28追加
        distances = squareform(pdist(sorted_peaks.get()))
        # print(f"distances = {distances}")
        # print(f"Distances shape: {distances.shape}")
        np.fill_diagonal(distances, np.inf)  # 自己距離を無限大に設定
        keep_flags = np.ones(len(sorted_peaks), dtype=bool) # 削除対象を管理するフラグ
        # 各ピークについて処理
        for i in range(len(sorted_peaks)):
            if not keep_flags[i]:
                continue  # すでに削除対象になっている場合はスキップ

            # 現在のピークに近接するピークを取得
            close_indices = np.where(distances[i] < min_dist)[0]

            # 自分自身を除く近接ピークを削除対象に設定
            for j in close_indices:
                if j != i:
                    keep_flags[j] = False
        
        # mask = np.all(distances >= min_dist, axis=0)
        # filtered_peaks = sorted_peaks[mask]
        # filtered_intensities = sorted_intensities[mask]
        filtered_peaks = sorted_peaks[keep_flags]
        filtered_intensities = sorted_intensities[keep_flags]
        # print(f"Filtered peaks:\n{filtered_peaks}")
        # print(f"Filtered intensities:\n{filtered_intensities}")
        
        # Combine the peak coordinates with their intensities for the final output.
        peaks_with_intensities = xp.concatenate(
            (filtered_peaks, filtered_intensities[:, xp.newaxis]), axis=1
        )

        return peaks_with_intensities


    def custom_detect_roi_sort(
        self, 
        image, 
        t, 
        min_dist, 
        detect_num,
        threshold, 
        footprint, 
        use_gpu,
        do_profile=False
    ):
        """
        Detect regions of interest (ROIs) in a single volume of an image at time t,
        using custom peak detection settings.

        Parameters:
        - t (int): The time point (volume) of the image to analyze.
        - min_dist (int): The minimum distance between detected peaks, to avoid clustering.
        - detect_num (int): The maximum number of peaks to detect.
        -threshold (float): The intensity threshold used to consider as a peak. Default is 200.
        - footprint (numpy.ndarray): The local region around each pixel considered for the peak.
        - do_profile (bool, optional): Flag to enable profiling information (timing).

        Returns:
        - peaks_with_intensities (numpy.ndarray): Array containing the detected peaks along with their intensities.
        - peak_record_initial (numpy.ndarray): Initial record of the detected peaks with a time index column prepended.

        The function first reads a single volume of the image at time t, then uses a custom peak detection method
        to identify the most prominent peaks based on the specified parameters. The detected peaks are then prepared
        for further analysis by adding a time index and initializing a record for tracking.
        """

        # Read a single volume of the image at the specified time point.
            ## original code
            # img = self.read_img_single_vol(t, ch=1)
            # print(f"Image shape: {img.shape}")
        ## shishido's code
        if use_gpu:
            xp = cp
            img = xp.asarray(image)
        else:
            xp = np
            img = image

        # Start timing the detection process if profiling is enabled.
            # start = time.time()

        # Detect peaks within the image using the specified parameters.
        # Returns coordinates and intensities of detected peaks.
        peaks_with_intensities = self.custom_peak_local_max_sort(
            img, min_dist, detect_num, footprint, threshold, use_gpu
        )  # shape: (track_num, 4)

        # Print the time taken for detection if profiling is enabled.
            # print(f"Detection complete at {time.time() - start} s")

        # Initialize a column of zeros to serve as the time index for each detected peak.
        time_index_column = xp.zeros((peaks_with_intensities.shape[0], 1), dtype=int)

        # Concatenate the time index column with the detected peaks and their intensities.
        peaks_with_intensities_reshaped = xp.hstack(
            (time_index_column, peaks_with_intensities)
        )

        # Initialize the peak record array with dimensions suitable for storing the detected peaks over time.
        peak_record_initial = xp.zeros(
            (
                1,
                peaks_with_intensities_reshaped.shape[0],
                peaks_with_intensities_reshaped.shape[1],
            )
        )

        # Insert the reshaped peaks_with_intensities data into the first entry of the peak record.
        peak_record_initial[0, :, :] = peaks_with_intensities_reshaped

        if use_gpu:
            peaks_with_intensities = xp.asnumpy(peaks_with_intensities)
            peak_record_initial = xp.asnumpy(peak_record_initial)

        return peaks_with_intensities, peak_record_initial

    def reshape_array(self, origin_coordinate_list, next_coordinate_array):
        """
        Reshape an array of coordinates to include an additional dimension.

        This method takes an existing list of origin coordinates and a numpy array of next coordinates,
        then reshapes the next coordinate array to have an additional dimension, initializing
        the new dimension with zeros.

        Parameters:
        - origin_coordinate_list: list
            A list containing the original coordinates. The length of this list determines
            the first dimension of the new shape.
        - next_coordinate_array: numpy.ndarray
            An array containing the next set of coordinates. Its second dimension's size
            determines the second dimension of the new shape, with an additional offset.

        Returns:
        - next_coordinate_array_reshaped: numpy.ndarray
            The reshaped array with the new dimension added and initialized to zeros.
        """
        # Calculate the new shape based on the length of the original coordinate list
        # and the second dimension of the next coordinate array, with an additional dimension added.
        new_shape = (
            len(origin_coordinate_list),
            next_coordinate_array.shape[1] + 1,
        )  # (number of tracks, 4)

        # Initialize a new array with zeros based on the calculated shape.
        next_coordinate_array_reshaped = np.zeros(new_shape)

        # Copy the contents of the next coordinate array into the new array, starting from the second column,
        # leaving the first column as zeros. This effectively adds a new dimension to the array.
        next_coordinate_array_reshaped[:, 1:] = next_coordinate_array

        return next_coordinate_array_reshaped

    def record_peak(self, peak_record, peak):
        """
        Append a new set of peak coordinates to the existing record of peaks.

        This method takes an existing record of peaks and a new set of peak coordinates,
        then appends the new peaks to the record, expanding the record array.

        Parameters:
        - peak_record: numpy.ndarray
            The existing record of peaks, to which the new peaks will be appended.
        - peak: numpy.ndarray
            The new set of peak coordinates to append to the record. Expected to have one less dimension
            than the peak record, as it represents a single entry.

        Returns:
        - peak_record: numpy.ndarray
            The updated record of peaks with the new peaks appended.
        """
        # Append the new peak to the existing peak record. The 'None' in the indexing
        # adds a new axis to 'peak', making its dimensions compatible with 'peak_record' for concatenation.
        # This operation effectively adds a new set of coordinates as a new entry in the peak record.
        # Convert peak to a NumPy array if it is a list
        if isinstance(peak_record, np.ndarray):
            peak_record = peak_record.tolist()
        if isinstance(peak, list):
            if len(peak) == 0:
                raise ValueError("The 'peak' list is empty and cannot be processed.")
            peak = np.array(peak, dtype=object)
        
        # if peak.shape[1] < peak_record.shape[2]:
        #     padding = np.zeros((peak.shape[0], peak_record.shape[2] - peak.shape[1]))
        #     peak = np.hstack((peak, padding))
        peak_record.append(peak.tolist())
        # peak_record = np.concatenate((peak_record, peak[None, :, :]), axis=0)

        return peak_record

    def find_closest_to_center_where(self, indices, center):
        """
        Finds the index of the point in 'indices' that is closest to the 'center'.

        This function calculates the Euclidean distance from each point in 'indices'
        to the 'center' and returns the point (index) that is closest to the center.

        Parameters:
        - indices (np.ndarray): An array of indices (points), where each point is represented as [z, y, x].
        - center (np.ndarray): The center point, represented as [z, y, x].

        Returns:
        - np.ndarray: The coordinates of the point in 'indices' that is closest to the 'center'.
        """
        # Convert the list of indices to a NumPy array for efficient mathematical operations.
        indices_array = np.array(indices)
        # Calculate the Euclidean distance from each point in 'indices' to the 'center'.
        distances = np.linalg.norm(indices_array - center, axis=1)
        # Find the index of the point with the minimum distance to the 'center'.
        closest_idx = np.argmin(distances)
        # Return the coordinates of the closest point.
        return indices_array[closest_idx]

    def tracking_using_intensity(
        self,
        img,
        z_around,
        y_around,
        x_around,
        pre_coordinate_with_intensity,
        peak_record_with_intensity,
        threshold,
        sigma=1.0,
        do_profile=False,
    ):
        """
        Tracks the intensity peaks in an image by comparing them to previous frame intensities.

        This function crops regions around previous intensity peaks in the given image,
        computes the difference in intensity within these regions to the previous intensities,
        and updates the peak records based on the intensity differences.

        Parameters:
        - img (np.ndarray): The 3D image array in which to track intensity peaks.
        - z_around, y_around, x_around (int): The sizes of the regions to crop around each peak in the z, y, and x dimensions, respectively.
        - pre_coordinate_with_intensity (list): The list of coordinates with their corresponding intensities from the previous frame.
        - peak_record_with_intensity (list): The list to which the updated peak records will be added.
        - threshold (float): The intensity difference threshold used to consider if a peak has moved.
        - do_profile (bool, optional): If True, prints profiling information such as time taken.

        Returns:
        - list: The updated list of tracked coordinates with their intensities.
        - list: The updated peak record with intensities.
        """
        if do_profile:
            print("------------------")
            start = time.time()

        # Extract the shape of the image for boundary checks.
        shapex, shapey, shapez = img.shape[2], img.shape[1], img.shape[0]

        # Unpack the previous coordinates and their intensities.
        pz, py, px, pre_intensity = np.array(pre_coordinate_with_intensity).T
        if do_profile:
            print(f"pre_intensity: {pre_intensity}")

        # Determine the start and end indices for cropping around each peak, ensuring they are within the image bounds.
        crop_z_start = np.maximum((pz - z_around).astype(np.int16), 0)
        crop_z_end = np.minimum((pz + z_around + 1).astype(np.int16), shapez)
        crop_y_start = np.maximum((py - y_around).astype(np.int16), 0)
        crop_y_end = np.minimum((py + y_around + 1).astype(np.int16), shapey)
        crop_x_start = np.maximum((px - x_around).astype(np.int16), 0)
        crop_x_end = np.minimum((px + x_around + 1).astype(np.int16), shapex)

        # Crop regions around each previous peak for the current frame.
        cropped_images = [
            img[z_start:z_end, y_start:y_end, x_start:x_end]
            for z_start, z_end, y_start, y_end, x_start, x_end in zip(
                crop_z_start,
                crop_z_end,
                crop_y_start,
                crop_y_end,
                crop_x_start,
                crop_x_end,
            )
        ]
        
        # Apply Gaussian filter to each cropped image
        smoothed_cropped_images = [
            gaussian_filter_cpu(cropped_img, sigma=sigma)
            for cropped_img in cropped_images
        ]

        # Compute the absolute difference in intensities within the cropped regions to the previous frame's intensities.
        intensity_diffs = [
            np.abs(cropped_img.astype(np.float32) - intensity.astype(np.float32))
            for cropped_img, intensity in zip(smoothed_cropped_images, pre_intensity)
        ]

        min_diff_indices = []
        for intensity_diff, cropped_img in zip(
            intensity_diffs, smoothed_cropped_images
        ):
            # Find indices where the intensity difference is below the threshold.
            below_threshold = np.argwhere(intensity_diff <= threshold)
            if below_threshold.size > 0:
                # Calculate the center of the cropped region.
                center = np.array(cropped_img.shape) // 2
                # Find the index closest to the center among those below the threshold.
                closest_idx = self.find_closest_to_center_where(below_threshold, center)
                min_diff_indices.append(closest_idx)
            else:
                # If no indices are below the threshold, choose the index with the minimum intensity difference.
                # min_diff_idx = np.unravel_index(
                #     np.argmin(intensity_diff, axis=None), cropped_img.shape
                # )
                # min_diff_indices.append(np.array(min_diff_idx))
                # use max intensity instead of min intensity
                max_intensity_idx = np.unravel_index(
                    np.argmax(cropped_img, axis=None), cropped_img.shape
                )
                min_diff_indices.append(np.array(max_intensity_idx))

        # Convert the indices of minimum difference back to the original coordinate system and record them with their intensities.
        tracked_coordinates_with_intensity = [
            np.array(
                [
                    # max(0, min(shapez-1, z_start + min_diff_idx[0])),
                    # max(0, min(shapey-1, y_start + min_diff_idx[1])),
                    # max(0, min(shapex-1, x_start + min_diff_idx[2])),
                    z_start + min_diff_idx[0],
                    y_start + min_diff_idx[1],
                    x_start + min_diff_idx[2],
                    cropped_img[tuple(min_diff_idx)],
                ]
            )
            for (z_start, y_start, x_start), min_diff_idx, cropped_img in zip(
                zip(crop_z_start, crop_y_start, crop_x_start),
                min_diff_indices,
                smoothed_cropped_images,
            )
        ]

        if do_profile:
            print(
                f"tracked_coordinates_with_intensity: {len(tracked_coordinates_with_intensity)}"
            )

        # Update the peak record with the newly tracked coordinates and their intensities.
        next_coordinate_array = np.asarray(tracked_coordinates_with_intensity)
        next_coordinate_array_reshaped = self.reshape_array(
            tracked_coordinates_with_intensity, next_coordinate_array
        )
        peak_record_with_intensity = self.record_peak(
            peak_record_with_intensity, next_coordinate_array_reshaped
        )

        if do_profile:
            print(f"Total time: {time.time() - start} s")
            print("------------------")

        return tracked_coordinates_with_intensity, peak_record_with_intensity


    def tracking_using_intensity_v2(
        self,
        img,
        z_around,
        y_around,
        x_around,
        pre_track_point,
        all_track_point,
        threshold,
        sigma=1.0,
        do_profile=False,
    ):
        """
        Tracks the intensity peaks in an image by comparing them to previous frame intensities.

        This function crops regions around previous intensity peaks in the given image,
        computes the difference in intensity within these regions to the previous intensities,
        and updates the peak records based on the intensity differences.

        Parameters:
        - img (np.ndarray): The 3D image array in which to track intensity peaks.
        - z_around, y_around, x_around (int): The sizes of the regions to crop around each peak in the z, y, and x dimensions, respectively.
        - pre_coordinate_with_intensity (list): The list of coordinates with their corresponding intensities from the previous frame.
        - peak_record_with_intensity (list): The list to which the updated peak records will be added.
        - threshold (float): The intensity difference threshold used to consider if a peak has moved.
        - do_profile (bool, optional): If True, prints profiling information such as time taken.

        Returns:
        - list: The updated list of tracked coordinates with their intensities.
        - list: The updated peak record with intensities.
        """
        if do_profile:
            print("------------------")
            start = time.time()

        # Extract the shape of the image for boundary checks.
        shapex, shapey, shapez = img.shape[2], img.shape[1], img.shape[0]

        # Unpack the previous coordinates and their intensities.
        pz, py, px, pre_intensity,_,_,_ = np.array(pre_track_point).T
        if do_profile:
            print(f"pre_intensity: {pre_intensity}")

        # Determine the start and end indices for cropping around each peak, ensuring they are within the image bounds.
        crop_z_start = np.maximum((pz - z_around).astype(np.int16), 0)
        crop_z_end = np.minimum((pz + z_around + 1).astype(np.int16), shapez)
        crop_y_start = np.maximum((py - y_around).astype(np.int16), 0)
        crop_y_end = np.minimum((py + y_around + 1).astype(np.int16), shapey)
        crop_x_start = np.maximum((px - x_around).astype(np.int16), 0)
        crop_x_end = np.minimum((px + x_around + 1).astype(np.int16), shapex)

        # Crop regions around each previous peak for the current frame.
        cropped_images = [
            img[z_start:z_end, y_start:y_end, x_start:x_end]
            for z_start, z_end, y_start, y_end, x_start, x_end in zip(
                crop_z_start,
                crop_z_end,
                crop_y_start,
                crop_y_end,
                crop_x_start,
                crop_x_end,
            )
        ]
        
        # Apply Gaussian filter to each cropped image
        smoothed_cropped_images = [
            gaussian_filter_cpu(cropped_img, sigma=sigma)
            for cropped_img in cropped_images
        ]

        # Compute the absolute difference in intensities within the cropped regions to the previous frame's intensities.
        intensity_diffs = [
            np.abs(cropped_img.astype(np.float32) - intensity.astype(np.float32))
            for cropped_img, intensity in zip(smoothed_cropped_images, pre_intensity)
        ]

        min_diff_indices = []
        for intensity_diff, cropped_img in zip(
            intensity_diffs, smoothed_cropped_images
        ):
            # Find indices where the intensity difference is below the threshold.
            below_threshold = np.argwhere(intensity_diff <= threshold)
            if below_threshold.size > 0:
                # Calculate the center of the cropped region.
                center = np.array(cropped_img.shape) // 2
                # Find the index closest to the center among those below the threshold.
                closest_idx = self.find_closest_to_center_where(below_threshold, center)
                min_diff_indices.append(closest_idx)
            else:
                # If no indices are below the threshold, choose the index with the minimum intensity difference.
                # min_diff_idx = np.unravel_index(
                #     np.argmin(intensity_diff, axis=None), cropped_img.shape
                # )
                # min_diff_indices.append(np.array(min_diff_idx))
                # use max intensity instead of min intensity
                max_intensity_idx = np.unravel_index(
                    np.argmax(cropped_img, axis=None), cropped_img.shape
                )
                min_diff_indices.append(np.array(max_intensity_idx))

        # Convert the indices of minimum difference back to the original coordinate system and record them with their intensities.
        tracked_coordinates_with_intensity = [
            np.array(
                [
                    # max(0, min(shapez-1, z_start + min_diff_idx[0])),
                    # max(0, min(shapey-1, y_start + min_diff_idx[1])),
                    # max(0, min(shapex-1, x_start + min_diff_idx[2])),
                    z_start + min_diff_idx[0],
                    y_start + min_diff_idx[1],
                    x_start + min_diff_idx[2],
                    cropped_img[tuple(min_diff_idx)],
                ]
            )
            for (z_start, y_start, x_start), min_diff_idx, cropped_img in zip(
                zip(crop_z_start, crop_y_start, crop_x_start),
                min_diff_indices,
                smoothed_cropped_images,
            )
        ]

        if do_profile:
            print(
                f"tracked_coordinates_with_intensity: {len(tracked_coordinates_with_intensity)}"
            )

        # Update the peak record with the newly tracked coordinates and their intensities.
        next_coordinate_array = np.asarray(tracked_coordinates_with_intensity)
        next_coordinate_array_reshaped = self.reshape_array(tracked_coordinates_with_intensity, next_coordinate_array)
        peak_record_with_intensity = self.record_peak(all_track_point, next_coordinate_array_reshaped)

        if do_profile:
            print(f"Total time: {time.time() - start} s")
            print("------------------")

        return tracked_coordinates_with_intensity, peak_record_with_intensity


    def initialize_kalman_filters(self, initial_coordinates, indices=None):
        if indices is None:
            indices = range(len(initial_coordinates))
        for idx, coord in zip(indices, initial_coordinates):
            kf = KalmanFilter(dim_x=4, dim_z=4)
            kf.x = np.zeros((4, 1))
            kf.x[0:3] = coord[:3].reshape(-1, 1)  # x, y, z を初期化
            kf.x[3] = coord[3]  # intensity を初期化

            # 状態遷移行列 F
            kf.F = np.eye(4)

            # 観測行列 H
            kf.H = np.eye(4)

            # プロセスノイズ共分散行列 Q の設定
            qx = 10.0  # X方向のプロセスノイズの分散
            qy = 10.0  # Y方向のプロセスノイズの分散
            qz = 200  # Z方向のプロセスノイズの分散（大きめに設定）
            q_intensity = 50.0  # intensity のプロセスノイズの分散

            kf.Q = np.diag([qx, qy, qz, q_intensity])

            # 観測ノイズ共分散行列 R の設定
            rx = 1  # X方向の観測ノイズの分散
            ry = 1  # Y方向の観測ノイズの分散
            rz = 20  # Z方向の観測ノイズの分散（大きめに設定）
            r_intensity = 100  # intensity の観測ノイズの分散

            kf.R = np.diag([rx, ry, rz, r_intensity])

            # 推定誤差共分散行列 P の初期化
            kf.P *= 100.0  # 初期値は大きめ

            self.filters[idx] = kf

    def calculate_cost_matrix(self, predicted_positions, observed_positions):
        num_predictions = len(predicted_positions)
        num_observations = len(observed_positions)
        cost_matrix = np.zeros((num_predictions, num_observations))

        for i, pred in enumerate(predicted_positions):
            for j, obs in enumerate(observed_positions):
                # 各方向の差分を計算
                dx = pred[0] - obs[0]
                dy = pred[1] - obs[1]
                dz = pred[2] - obs[2]

                # Z方向の重みを減らして距離を計算
                weight_z = 0.1  # Z方向の重み（調整可能）
                distance = np.sqrt(dx**2 + dy**2 + (weight_z * dz) ** 2)

                cost_matrix[i, j] = distance
        return cost_matrix

    def calculate_cost_matrix_xy(self, predicted_positions, observed_positions):
        num_predictions = len(predicted_positions)
        num_observations = len(observed_positions)
        cost_matrix = np.zeros((num_predictions, num_observations))

        for i, pred in enumerate(predicted_positions):
            for j, obs in enumerate(observed_positions):
                # XY平面での差分を計算
                dx = pred[0] - obs[0]
                dy = pred[1] - obs[1]

                # XY平面での距離を計算
                distance = np.sqrt(dx**2 + dy**2)

                cost_matrix[i, j] = distance
        return cost_matrix

    def match_detections(self, cost_matrix, gating_threshold):
        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        matches = []

        for r, c in zip(row_ind, col_ind):
            if cost_matrix[r, c] < gating_threshold:
                matches.append((r, c))
            else:
                # 距離が閾値を超える場合、マッチングしない
                pass
        return matches

    def track_and_update(
        self,
        img,
        z_around,
        y_around,
        x_around,
        peak_record_with_intensity,
        threshold,
        sigma,
        do_profile=False,
    ):
        if do_profile:
            start_time = time.time()

        # 予測ステップ
        predicted_positions = []
        filter_indices = list(self.filters.keys())
        for idx in filter_indices:
            kf = self.filters[idx]
            kf.predict()
            predicted_state = kf.x.flatten()
            predicted_positions.append(predicted_state)
            # print(f"Filter {idx} predicted state:\n{predicted_state}")  # デバッグ用

        # 観測ステップ
        predicted_positions_np = np.array(predicted_positions)
        predicted_positions_tracking = predicted_positions_np[:, [2, 1, 0, 3]]
        tracked_coordinates_with_intensity, peak_record = self.tracking_using_intensity(
            img=img,
            z_around=z_around,
            y_around=y_around,
            x_around=x_around,
            pre_coordinate_with_intensity=predicted_positions_tracking.tolist(),
            peak_record_with_intensity=peak_record_with_intensity,
            threshold=threshold,
            sigma=sigma,
            do_profile=do_profile,
        )
        tracked_coordinates_with_intensity_np = np.array(tracked_coordinates_with_intensity)
        tracked_coordinates_with_intensity_kf = tracked_coordinates_with_intensity_np[:, [2, 1, 0, 3]]
        tracked_coordinates_with_intensity_kf = tracked_coordinates_with_intensity_kf.tolist()
        self.observed_points.append(tracked_coordinates_with_intensity_kf)

        # 予測位置と観測位置をNumPy配列に変換
        predicted_positions = np.array(predicted_positions)
        observed_positions = np.array(tracked_coordinates_with_intensity_kf)

        # 距離行列の作成（XY平面の距離のみを使用）
        cost_matrix = self.calculate_cost_matrix_xy(
            predicted_positions, observed_positions
        )

        # マッチングの実行
        gating_threshold = 10.0  # XY平面でのゲーティング閾値（適切に調整してください）
        matches = self.match_detections(cost_matrix, gating_threshold)

        # マッチしたフィルターを更新
        matched_filter_indices = []
        matched_observation_indices = []
        for r, c in matches:
            idx = filter_indices[r]
            kf = self.filters[idx]
            measurement = observed_positions[c][:4].reshape(-1, 1)

            # XY平面でのゲーティングを適用
            dx = predicted_positions[r][0] - measurement[0]
            dy = predicted_positions[r][1] - measurement[1]
            distance_xy = np.sqrt(dx**2 + dy**2)

            if distance_xy < gating_threshold:
                prev_position = kf.x[:3].copy()  # 更新前の位置を保存

                kf.update(measurement)

                # 更新後の位置を取得
                updated_position = kf.x[:3]

                # XY平面での移動距離を計算
                dx_move = updated_position[0] - prev_position[0]
                dy_move = updated_position[1] - prev_position[1]
                movement_xy = np.sqrt(dx_move**2 + dy_move**2)

                # 移動距離が閾値を超える場合、移動を制限
                max_movement_xy = 5.0  # 許容する最大移動距離（適切に調整してください）
                if movement_xy > max_movement_xy:
                    # 移動量をスケーリングして制限
                    scaling_factor = max_movement_xy / movement_xy
                    kf.x[0] = prev_position[0] + dx_move * scaling_factor
                    kf.x[1] = prev_position[1] + dy_move * scaling_factor
                    # print(f"Filter {idx}: XY movement limited to {max_movement_xy}")

                # print(
                #     f"Filter {idx} updated with observation {c}:\n{kf.x.flatten()}"
                # )  # デバッグ用
                matched_filter_indices.append(idx)
                matched_observation_indices.append(c)
            else:
                print(
                    f"Filter {idx}: Measurement rejected due to large XY distance ({distance_xy})"
                )

        # マッチしなかったフィルターを処理（例：削除）
        unmatched_filter_indices = set(filter_indices) - set(matched_filter_indices)
        filters_to_delete = []
        for idx in unmatched_filter_indices:
            # print(f"Filter {idx} deleted due to no matching observation")
            filters_to_delete.append(idx)
        # フィルターを削除
        for idx in filters_to_delete:
            del self.filters[idx]

        # マッチしなかった観測値に対して新しいフィルターを作成
        unmatched_observation_indices = set(range(len(observed_positions))) - set(
            matched_observation_indices
        )
        for c in unmatched_observation_indices:
            new_idx = (
                max(self.filters.keys(), default=-1) + 1
            )  # 新しいインデックスを割り当て
            coord = observed_positions[c]
            # 新しいフィルターを初期化
            self.initialize_kalman_filters([coord], indices=[new_idx])
            # print(f"Created new filter {new_idx} for observation {c}")

        if do_profile:
            print(f"Tracking and updating took {time.time() - start_time} seconds")

        return tracked_coordinates_with_intensity, peak_record

    def modify_tracking_result_with_centroid(
        self,
        img,
        z_around,
        y_around,
        x_around,
        pre_coordinate_with_intensity,
        peak_record_with_intensity,
        do_profile=False,
        use_watershed=False,
    ):
        """
        指定されたピーク座標の周囲領域をクロップし、重心を求めて追跡座標を更新する

        Parameters:
        - img (np.ndarray): 追跡対象の3D画像配列
        - z_around, y_around, x_around (int): 各軸方向のクロップ領域サイズ
        - pre_coordinate_with_intensity (list): 直前のフレームにおける座標とその輝度
        - peak_record_with_intensity (list): 更新後のピーク情報を格納するリスト
        - do_profile (bool): プロファイリングのためのデバッグ出力を行うか
        - use_watershed (bool): Watershedアルゴリズムを使用するか
        
        Returns:
        - updated_coordinates (list): 更新された座標リスト
        - peak_record_with_intensity (list): 更新されたピーク情報リスト
        
        """
        if do_profile:
            print("------------------")
            start = time.perf_counter()

        # Extract the shape of the image for boundary checks.
        shapez, shapey, shapex = img.shape

        # Unpack the previous coordinates and their intensities.
        pz, py, px, pre_intensity = np.array(pre_coordinate_with_intensity).T
        if do_profile:
            print(f"coords: {pz, py, px, pre_intensity}")

        # >> 1. クロップ関連情報を計算
        # Determine the start and end indices for cropping around each peak, ensuring they are within the image bounds.
        crop_z_start = np.maximum((pz - z_around).astype(np.int16), 0)
        crop_z_end = np.minimum((pz + z_around + 1).astype(np.int16), shapez)
        crop_y_start = np.maximum((py - y_around).astype(np.int16), 0)
        crop_y_end = np.minimum((py + y_around + 1).astype(np.int16), shapey)
        crop_x_start = np.maximum((px - x_around).astype(np.int16), 0)
        crop_x_end = np.minimum((px + x_around + 1).astype(np.int16), shapex)

        # 追跡座標の更新結果を格納
        updated_coordinates = []
        ditance_num = 2
        
        # 各クロップ領域に対して処理を実行
        for cropped_idx, (z_start, z_end, y_start, y_end, x_start, x_end) in enumerate(
            zip(crop_z_start, crop_z_end, crop_y_start, crop_y_end, crop_x_start, crop_x_end)
        ):
            cropped_img = img[z_start:z_end, y_start:y_end, x_start:x_end]
            threshold = np.max(cropped_img) / 6
            
            # >> 3.1. ラベルを作成
            if use_watershed:
                # Step 1: スムージング
                # cropped_img = gaussian_filter(cropped_img, sigma=0.7)
                # Step 2: 距離変換
                distance = ndimage.distance_transform_edt(cropped_img>threshold)
                # Step 3: 局所最大をラベルとして使用
                markers = measure.label(distance > ditance_num)
                # Step 4: Watershed
                labeled_image = watershed(-distance, markers=markers, mask=cropped_img>threshold)
            else:
                # Step 1: スムージング
                # cropped_img = gaussian_filter(cropped_img, sigma=0.7)
                # Step 2: 二値化処理：輝度のしきい値を設定し、しきい値以上を1、それ以外を0にする
                binary_image = cropped_img>threshold
                # Step 3: ラベリング処理：二値化した画像内の塊（連結成分）を識別
                labeled_image, num_features = ndimage.label(binary_image)
                
            # 重心計算
            properties = measure.regionprops(labeled_image, intensity_image=cropped_img)
            
            # 現在の座標．撮像範囲全体の座標系における座標点
            z, y, x, intensity = pre_coordinate_with_intensity[cropped_idx]

            # クロップされた画像での座標系における座標点(ローカル座標への変換)
            local_z, local_y, local_x = int(z - z_start), int(y - y_start), int(x - x_start)
            
            # ラベル画像の範囲チェック(ローカル座標がが範囲内にあるかチェックすることで、範囲外アクセスを防ぐ)
            if (
                0 <= local_z < labeled_image.shape[0]
                and 0 <= local_y < labeled_image.shape[1]
                and 0 <= local_x < labeled_image.shape[2]
            ):
                
                # ラベル画像内でのラベル確認
                # labeled_image は、クロップ画像を二値化＆ラベリングしたもの
                # label は、その座標が属しているラベル番号（0 はラベルなし）
                label = labeled_image[local_z, local_y, local_x]
                
                # ラベルに属している場合、重心を取得
                if label > 0:
                    # properties はリストで、ラベル1, 2, 3, ... の情報が格納されている
                    # ただし、リストのインデックスは 0 から始まるため、と label - 1 にすることで、正しいオブジェクト情報にアクセスできる
                    prop = properties[label - 1]
                    # 重心（中心座標）を計算
                    centroid = prop.weighted_centroid
                    # 重心を追跡座標として更新
                    updated_coordinates.append(
                        (
                            int(centroid[0] + z_start),
                            int(centroid[1] + y_start),
                            int(centroid[2] + x_start),
                            cropped_img[int(centroid[0]), int(centroid[1]), int(centroid[2])],
                        )
                    )
                    
                # 属していない場合、元の座標を保持
                # label == 0（何の領域にも属していない）
                else:
                    updated_coordinates.append((z, y, x, intensity))
            
            # ラベル画像の範囲外の場合、元の座標を保持
            else:
                updated_coordinates.append((z, y, x, intensity))

        if do_profile:
            print(f"Updated coordinates: {updated_coordinates}")
        
        # >> 5. 追跡座標とピーク情報を更新（if there is updatetion）
        # # next2の置換
        # next2 = np.asarray(updated_coordinates)
        # peaksの置換
        for peak_num in range(len(updated_coordinates)):
            centroid = updated_coordinates[peak_num]
            # ラベルから輝度情報を取得
            z_centoroid, y_centoroid, x_centoroid, centroid_intensity = centroid
            # 重心を近傍探索結果の参照ピクセルとして置き換える
            peak_record_with_intensity[-1][peak_num] = [0., float(centroid[0]), float(centroid[1]), float(centroid[2]), float(centroid_intensity)]

        if do_profile:
            print(f"Total time: {time.perf_counter() - start} s")
            print("------------------")

        return updated_coordinates, peak_record_with_intensity

    def calc_intensity(
        self, 
        img,
        z_around,
        y_around,
        x_around,
        pre_coordinate_with_intensity,
        labels,
        mean2=[],
        peak2=[]
        ):
        # Extract the shape of the image for boundary checks.
        shapez, shapey, shapex = img.shape

        # Unpack the previous coordinates and their intensities.
        pz, py, px, pre_intensity = np.array(pre_coordinate_with_intensity).T

        # Determine the start and end indices for cropping around each peak, ensuring they are within the image bounds.
        crop_z_start = np.maximum((pz - z_around).astype(np.int16), 0)
        crop_z_end = np.minimum((pz + z_around + 1).astype(np.int16), shapez)
        crop_y_start = np.maximum((py - y_around).astype(np.int16), 0)
        crop_y_end = np.minimum((py + y_around + 1).astype(np.int16), shapey)
        crop_x_start = np.maximum((px - x_around).astype(np.int16), 0)
        crop_x_end = np.minimum((px + x_around + 1).astype(np.int16), shapex)
        
        for cropped_idx, (z_start, z_end, y_start, y_end, x_start, x_end) in enumerate(
            zip(crop_z_start, crop_z_end, crop_y_start, crop_y_end, crop_x_start, crop_x_end)
        ):
            cropped_img = img[z_start:z_end, y_start:y_end, x_start:x_end]
            # print(f"Cropped image shape: {cropped_img.shape}")
            
            # cropped_label = labels[cropped_idx][z_start:z_end, y_start:y_end, x_start:x_end]  # ラベル画像もクロップ
            # threshold = 150
            # 重心計算
            properties = measure.regionprops(labels[cropped_idx],intensity_image=cropped_img)
            z, y, x, intensity = pre_coordinate_with_intensity[cropped_idx]
            local_z, local_y, local_x = int(z - z_start), int(y - y_start), int(x - x_start)
            label2 = labels[cropped_idx][local_z, local_y, local_x]
            # label2 = label[local_z, local_y, local_x]
            if label2 > 0:
                # ラベルに属している場合、重心を取得
                prop = properties[label2 - 1]
                centroid = prop.weighted_centroid
                mean2.append(prop.mean_intensity)
                peak2.append(prop.max_intensity)    
        return mean2,peak2

    def modify_tracking_result_with_centroid_and_calc_mean_intensity(
        self,
        img,
        z_around,
        y_around,
        x_around,
        threshold,
        distance_num,
        pre_coordinate_with_intensity,
        peak_record_with_intensity,
        do_profile=False,
        use_watershed=False,
        Detect_roi = False,
    ):
        """_summary_
        n = 3, ROIsizs=8,20,20
        1 ROI: 3.1, 3.6, 4.6, 5.1, 4.4, 4.9 [ms]
        2 ROI: 9.1, 8.8, 8.8, 9.1, 8.8, 8.8 [ms]
        3 ROI: 13.1, 11.3, 10.5, 11.1, 11.6, 13.2 [ms]
        """
        binary_flag = False
        
        if do_profile:
            print("------------------")
            start = time.perf_counter()

        # Extract the shape of the image for boundary checks.
        shapez, shapey, shapex = img.shape

        # Unpack the previous coordinates and their intensities.
        pz, py, px, pre_intensity = np.array(pre_coordinate_with_intensity).T
        if do_profile:
            print(f"coords: {pz, py, px, pre_intensity}")

        # >> 1. クロップ関連情報を計算
        # Determine the start and end indices for cropping around each peak, ensuring they are within the image bounds.
        crop_z_start = np.maximum((pz - z_around).astype(np.int16), 0)
        crop_z_end = np.minimum((pz + z_around + 1).astype(np.int16), shapez)
        crop_y_start = np.maximum((py - y_around).astype(np.int16), 0)
        crop_y_end = np.minimum((py + y_around + 1).astype(np.int16), shapey)
        crop_x_start = np.maximum((px - x_around).astype(np.int16), 0)
        crop_x_end = np.minimum((px + x_around + 1).astype(np.int16), shapex)

        # 追跡座標の更新結果を格納
        updated_coordinates = []
        # threshold = 175
        mean_intensity = []
        labels = []
        
        for cropped_idx, (z_start, z_end, y_start, y_end, x_start, x_end) in enumerate(
            zip(crop_z_start, crop_z_end, crop_y_start, crop_y_end, crop_x_start, crop_x_end)
        ):
            cropped_img = img[z_start:z_end, y_start:y_end, x_start:x_end]
            if do_profile:
                print(f"threshold: {threshold}")
            # threshold = np.max(cropped_img) / 6
            
            if pre_intensity[cropped_idx] < 250:
                binary_flag = True
                print(f"idx: {cropped_idx}, intensity: {pre_intensity[cropped_idx]}")
                threshold = 150
                if pre_intensity[cropped_idx] < threshold:
                    threshold = 110
                # distance_num = 0.001
            
            # >> 3.1. ラベルを作成
            if use_watershed == True and binary_flag == False:
                # Step 1: スムージング
                # cropped_img = gaussian_filter(cropped_img, sigma=0.7)
                # Step 2: 距離変換
                distance = ndimage.distance_transform_edt(cropped_img>threshold)
                # Step 3: 局所最大をラベルとして使用
                markers = measure.label(distance > distance_num)
                # Step 4: Watershed
                labeled_image = watershed(-distance, markers=markers, mask=cropped_img>threshold)
                if Detect_roi==True:
                    viewer = napari.Viewer()
                    viewer.add_image(cropped_img, name='Cropped Image', colormap='gray')
                    viewer.add_labels(labeled_image, name='Labeled Image')
                    napari.run()
            elif use_watershed == False or binary_flag == True:
                # Step 1: スムージング
                # cropped_img = gaussian_filter(cropped_img, sigma=0.7)
                # Step 2: 二値化処理：輝度のしきい値を設定し、しきい値以上を1、それ以外を0にする
                binary_image = cropped_img>threshold
                # Step 3: ラベリング処理：二値化した画像内の塊（連結成分）を識別
                labeled_image, num_features = ndimage.label(binary_image)
            
            labels.append(labeled_image)  # labeled_imageをlabelsリストに追加    
            # 重心計算
            properties = measure.regionprops(labeled_image, intensity_image=cropped_img)
            
            # 現在の座標
            z, y, x, intensity = pre_coordinate_with_intensity[cropped_idx]

            # 元の座標がラベルに含まれるかを確認
            local_z, local_y, local_x = int(z - z_start), int(y - y_start), int(x - x_start)
            if (
                0 <= local_z < labeled_image.shape[0]
                and 0 <= local_y < labeled_image.shape[1]
                and 0 <= local_x < labeled_image.shape[2]
            ):
                # print(labeled_image.shape)
                # print(local_z, local_y, local_x)
                label = labeled_image[local_z, local_y, local_x]
                
                if label > 0:
                    # ラベルに属している場合、重心を取得
                    prop = properties[label - 1]
                    centroid = prop.weighted_centroid
                    updated_coordinates.append(
                        (
                            int(centroid[0] + z_start),
                            int(centroid[1] + y_start),
                            int(centroid[2] + x_start),
                            cropped_img[int(centroid[0]), int(centroid[1]), int(centroid[2])],
                        )
                    )
                    # ラベルに属している場合、輝度値の平均を取得
                    mean_intensity.append(prop.mean_intensity)
                else:
                    # 属していない場合、元の座標を保持
                    updated_coordinates.append((z, y, x, intensity))
                    mean_intensity.append(np.nan)
                    
            else:
                # ラベルが範囲外の場合、元の座標を保持
                updated_coordinates.append((z, y, x, intensity))
                mean_intensity.append(np.nan)

        if do_profile:
            print(f"Updated coordinates: {updated_coordinates}")
        
        # >> 5. 追跡座標とピーク情報を更新（if there is updatetion）
        # # next2の置換
        # next2 = np.asarray(updated_coordinates)
        # peaksの置換
        for peak_num in range(len(updated_coordinates)):
            centroid = updated_coordinates[peak_num]
            # ラベルから輝度情報を取得
            z_centoroid, y_centoroid, x_centoroid, centroid_intensity = centroid
            # 重心を近傍探索結果の参照ピクセルとして置き換える
            peak_record_with_intensity[-1][peak_num] = [0., float(centroid[0]), float(centroid[1]), float(centroid[2]), float(centroid_intensity)]

        if do_profile:
            print(f"Total time: {time.perf_counter() - start} s")
            print("------------------")

        return updated_coordinates, peak_record_with_intensity, labels, mean_intensity

    def modify_tracking_centroid_v2(
        self,
        img,
        img_ch2,
        z_around,
        y_around,
        x_around,
        threshold,
        distance_num,
        pre_track_point,
        all_track_point,
        do_profile=False,
        use_watershed=False,
        Detect_roi = False,
    ):
        """_summary_
        n = 3, ROIsizs=8,20,20
        1 ROI: 3.1, 3.6, 4.6, 5.1, 4.4, 4.9 [ms]
        2 ROI: 9.1, 8.8, 8.8, 9.1, 8.8, 8.8 [ms]
        3 ROI: 13.1, 11.3, 10.5, 11.1, 11.6, 13.2 [ms]
        """
        binary_flag = False
        
        if do_profile:
            print("------------------")
            start = time.perf_counter()

        # Extract the shape of the image for boundary checks.
        shapez, shapey, shapex = img.shape

        # Unpack the previous coordinates and their intensities.
        pz, py, px, pre_intensity_ch1 = np.array(pre_track_point).T
        # if Detect_roi == True:
        #     pz, py, px, pre_intensity_ch1 = np.array(pre_track_point).T
        #     if do_profile:
        #         print(f"coords: {pz, py, px, pre_intensity_ch1}")
        # else:
        #     pz, py, px, pre_intensity_ch1, pre_intensity_ch2, _, _ = np.array(pre_track_point).T
        #     if do_profile:
        #         print(f"coords: {pz, py, px, pre_intensity_ch1, pre_intensity_ch2}")

        # >> 1. クロップ関連情報を計算
        # Determine the start and end indices for cropping around each peak, ensuring they are within the image bounds.
        crop_z_start = np.maximum((pz - z_around).astype(np.int16), 0)
        crop_z_end = np.minimum((pz + z_around + 1).astype(np.int16), shapez)
        crop_y_start = np.maximum((py - y_around).astype(np.int16), 0)
        crop_y_end = np.minimum((py + y_around + 1).astype(np.int16), shapey)
        crop_x_start = np.maximum((px - x_around).astype(np.int16), 0)
        crop_x_end = np.minimum((px + x_around + 1).astype(np.int16), shapex)

        # 追跡座標の更新結果を格納
        track_point = []
        labels = []
        
        for cropped_idx, (z_start, z_end, y_start, y_end, x_start, x_end) in enumerate(
            zip(crop_z_start, crop_z_end, crop_y_start, crop_y_end, crop_x_start, crop_x_end)
        ):
            cropped_img = img[z_start:z_end, y_start:y_end, x_start:x_end]
            if img_ch2 is not None:
                cropped_img_ch2 = img_ch2[z_start:z_end, y_start:y_end, x_start:x_end]
            
            if pre_intensity_ch1[cropped_idx] < 250:
                binary_flag = True
                print(f"idx: {cropped_idx}, intensity: {pre_intensity_ch1[cropped_idx]}")
                threshold = 150
                if pre_intensity_ch1[cropped_idx] < threshold:
                    threshold = 130
                # distance_num = 0.001
            
            # >> 3.1. ラベルを作成
            if use_watershed == True and binary_flag == False:
                # Step 2: 距離変換
                distance = ndimage.distance_transform_edt(cropped_img>threshold)
                # Step 3: 局所最大をラベルとして使用
                markers = measure.label(distance > distance_num)
                # Step 4: Watershed
                labeled_image = watershed(-distance, markers=markers, mask=cropped_img>threshold)
                if Detect_roi==True:
                    viewer = napari.Viewer()
                    viewer.add_image(cropped_img, name='Cropped Image', colormap='gray')
                    viewer.add_labels(labeled_image, name='Labeled Image')
                    napari.run()
            elif use_watershed == False or binary_flag == True:
                # Step 1: スムージング
                # cropped_img = gaussian_filter(cropped_img, sigma=0.7)
                # Step 2: 二値化処理：輝度のしきい値を設定し、しきい値以上を1、それ以外を0にする
                binary_image = cropped_img>threshold
                # Step 3: ラベリング処理：二値化した画像内の塊（連結成分）を識別
                labeled_image, num_features = ndimage.label(binary_image)
            
            labels.append(labeled_image)  # labeled_imageをlabelsリストに追加    
            # 重心計算
            properties = measure.regionprops(labeled_image, intensity_image=cropped_img)
            if img_ch2 is not None:
                properties_ch2 = measure.regionprops(labeled_image, intensity_image=cropped_img_ch2)
            
            # 現在の座標と輝度情報
            z, y, x, intensity_ch1 = pre_track_point[cropped_idx]
            # if Detect_roi == True:
            #     z, y, x, intensity_ch1 = pre_track_point[cropped_idx]
            # else:
            #     z, y, x, intensity_ch1, intensity_ch2, mean_intensity_ch1, mean_intensity_ch2 = pre_track_point[cropped_idx]

            # 元の座標がラベルに含まれるかを確認
            local_z, local_y, local_x = int(z - z_start), int(y - y_start), int(x - x_start)
            if (0 <= local_z < labeled_image.shape[0] and 0 <= local_y < labeled_image.shape[1] and 0 <= local_x < labeled_image.shape[2]):
                
                label = labeled_image[local_z, local_y, local_x]
                if label > 0:
                    # ラベルに属している場合、重心を取得
                    prop = properties[label - 1]
                    prop_ch2 = properties_ch2[label - 1]
                    centroid = prop.weighted_centroid
                    intensity_ch1 = cropped_img[int(centroid[0]),int(centroid[1]),int(centroid[2])]
                    intensity_ch2 = cropped_img_ch2[int(centroid[0]),int(centroid[1]),int(centroid[2])]
                    mean_intensity_ch1 = prop.mean_intensity
                    mean_intensity_ch2 = prop_ch2.mean_intensity
                    track_point.append((int(centroid[0] + z_start),
                                        int(centroid[1] + y_start),
                                        int(centroid[2] + x_start),
                                        intensity_ch1,
                                        intensity_ch2,
                                        mean_intensity_ch1,
                                        mean_intensity_ch2,
                                        ))
                else:
                    # 属していない場合、元の座標を保持
                    intensity_ch1 = pre_intensity_ch1[cropped_idx]
                    intensity_ch2 = cropped_img_ch2[local_z, local_y, local_x]
                    mean_intensity_ch1, mean_intensity_ch2 = np.nan, np.nan
                    track_point.append((z,
                                        y,
                                        x,
                                        intensity_ch1,
                                        intensity_ch2,
                                        mean_intensity_ch1,
                                        mean_intensity_ch2,
                                        ))  
            else:
                # ラベルが範囲外の場合、元の座標を保持
                intensity_ch1 = pre_intensity_ch1[cropped_idx]
                intensity_ch2 = cropped_img_ch2[local_z, local_y, local_x]
                mean_intensity_ch1, mean_intensity_ch2 = np.nan, np.nan
                track_point.append((z,
                                    y,
                                    x,
                                    intensity_ch1,
                                    intensity_ch2,
                                    mean_intensity_ch1,
                                    mean_intensity_ch2,
                                    ))

        if do_profile:
            print(f"Updated track_point: {track_point}")
        
        # >> 5. 追跡座標とピーク情報を更新（if there is updatetion）
        for i in range(len(track_point)):
            tp = track_point[i]
            z, y, x, intensity_ch1, intensity_ch2, mean_intensity_ch1, mean_intensity_ch2 = tp
            # 重心を近傍探索結果の参照ピクセルとして置き換える
            # 1次元目: volume番号。2次元目: 細胞のインデックス。3次元目: 細胞の情報（[z, y, x, intensity]）。
            all_track_point[-1][i] = [0, float(z), float(y), float(x), float(intensity_ch1), float(intensity_ch2), float(mean_intensity_ch1), float(mean_intensity_ch2)]

        if do_profile:
            print(f"Total time: {time.perf_counter() - start} s")
            print("------------------")

        return track_point, all_track_point, labels

    def modify_tracking_centroid_v3(
        self,
        img,
        img_ch2,
        z_around,
        y_around,
        x_around,
        threshold,
        distance_num,
        pre_track_point,
        all_track_point,
        do_profile=False,
        use_watershed=False,
        Detect_roi = False,
        realtime = True,
    ):
        """_summary_
        n = 3, ROIsizs=8,20,20
        1 ROI: 3.1, 3.6, 4.6, 5.1, 4.4, 4.9 [ms]
        2 ROI: 9.1, 8.8, 8.8, 9.1, 8.8, 8.8 [ms]
        3 ROI: 13.1, 11.3, 10.5, 11.1, 11.6, 13.2 [ms]
        """
        binary_flag = False
        
        if do_profile:
            print("------------------")
            start = time.perf_counter()

        # Extract the shape of the image for boundary checks.
        shapez, shapey, shapex = img.shape

        # Unpack the previous coordinates and their intensities.
        pz, py, px, pre_intensity_ch1 = np.array(pre_track_point).T
        # if Detect_roi == True:
        #     pz, py, px, pre_intensity_ch1 = np.array(pre_track_point).T
        #     if do_profile:
        #         print(f"coords: {pz, py, px, pre_intensity_ch1}")
        # else:
        #     pz, py, px, pre_intensity_ch1, pre_intensity_ch2, _, _ = np.array(pre_track_point).T
        #     if do_profile:
        #         print(f"coords: {pz, py, px, pre_intensity_ch1, pre_intensity_ch2}")

        # >> 1. クロップ関連情報を計算
        # Determine the start and end indices for cropping around each peak, ensuring they are within the image bounds.
        crop_z_start = np.maximum((pz - z_around).astype(np.int16), 0)
        crop_z_end = np.minimum((pz + z_around + 1).astype(np.int16), shapez)
        crop_y_start = np.maximum((py - y_around).astype(np.int16), 0)
        crop_y_end = np.minimum((py + y_around + 1).astype(np.int16), shapey)
        crop_x_start = np.maximum((px - x_around).astype(np.int16), 0)
        crop_x_end = np.minimum((px + x_around + 1).astype(np.int16), shapex)

        # 追跡座標の更新結果を格納
        track_point = []
        labels = []
        
        for cropped_idx, (z_start, z_end, y_start, y_end, x_start, x_end) in enumerate(
            zip(crop_z_start, crop_z_end, crop_y_start, crop_y_end, crop_x_start, crop_x_end)
        ):
            cropped_img = img[z_start:z_end, y_start:y_end, x_start:x_end]
            if img_ch2 is not None:
                cropped_img_ch2 = img_ch2[z_start:z_end, y_start:y_end, x_start:x_end]
            
            if pre_intensity_ch1[cropped_idx] < 250:
                binary_flag = True
                print(f"idx: {cropped_idx}, intensity: {pre_intensity_ch1[cropped_idx]}")
                threshold = 150
                if pre_intensity_ch1[cropped_idx] < threshold:
                    threshold = 130
                # distance_num = 0.001
            
            # >> 3.1. ラベルを作成
            if use_watershed == True and binary_flag == False:
                # Step 2: 距離変換
                distance = ndimage.distance_transform_edt(cropped_img>threshold)
                # Step 3: 局所最大をラベルとして使用
                markers = measure.label(distance > distance_num)
                # Step 4: Watershed
                labeled_image = watershed(-distance, markers=markers, mask=cropped_img>threshold)
                if realtime == False:
                    if Detect_roi==True:
                        viewer = napari.Viewer()
                        viewer.add_image(cropped_img, name='Cropped Image', colormap='gray')
                        viewer.add_labels(labeled_image, name='Labeled Image')
                        napari.run()
            elif use_watershed == False or binary_flag == True:
                # Step 1: スムージング
                # cropped_img = gaussian_filter(cropped_img, sigma=0.7)
                # Step 2: 二値化処理：輝度のしきい値を設定し、しきい値以上を1、それ以外を0にする
                binary_image = cropped_img>threshold
                # Step 3: ラベリング処理：二値化した画像内の塊（連結成分）を識別
                labeled_image, num_features = ndimage.label(binary_image)
            
            labels.append(labeled_image)  # labeled_imageをlabelsリストに追加    
            # 重心計算
            properties = measure.regionprops(labeled_image, intensity_image=cropped_img)
            if img_ch2 is not None:
                properties_ch2 = measure.regionprops(labeled_image, intensity_image=cropped_img_ch2)
            
            # 現在の座標と輝度情報
            z, y, x, intensity_ch1 = pre_track_point[cropped_idx]
            # if Detect_roi == True:
            #     z, y, x, intensity_ch1 = pre_track_point[cropped_idx]
            # else:
            #     z, y, x, intensity_ch1, intensity_ch2, mean_intensity_ch1, mean_intensity_ch2 = pre_track_point[cropped_idx]

            # 元の座標がラベルに含まれるかを確認
            local_z, local_y, local_x = int(z - z_start), int(y - y_start), int(x - x_start)
            if (0 <= local_z < labeled_image.shape[0] and 0 <= local_y < labeled_image.shape[1] and 0 <= local_x < labeled_image.shape[2]):
                
                label = labeled_image[local_z, local_y, local_x]
                if label > 0:
                    # ラベルに属している場合、重心を取得
                    prop = properties[label - 1]
                    centroid = prop.weighted_centroid
                    intensity_ch1 = cropped_img[int(centroid[0]),int(centroid[1]),int(centroid[2])]
                    mean_intensity_ch1 = prop.mean_intensity
                    intensity_ch2 = 0
                    mean_intensity_ch2 = 0
                    if img_ch2 is not None:
                        prop_ch2 = properties_ch2[label - 1]
                        intensity_ch2 = cropped_img_ch2[int(centroid[0]),int(centroid[1]),int(centroid[2])]
                        mean_intensity_ch2 = prop_ch2.mean_intensity
                    track_point.append((int(centroid[0] + z_start),
                                        int(centroid[1] + y_start),
                                        int(centroid[2] + x_start),
                                        intensity_ch1,
                                        intensity_ch2,
                                        mean_intensity_ch1,
                                        mean_intensity_ch2,
                                        ))
                else:
                    # 属していない場合、元の座標を保持
                    intensity_ch1 = pre_intensity_ch1[cropped_idx]
                    intensity_ch2 = np.nan
                    if img_ch2 is not None:
                        intensity_ch2 = cropped_img_ch2[local_z, local_y, local_x]
                    mean_intensity_ch1, mean_intensity_ch2 = np.nan, np.nan
                    track_point.append((z,
                                        y,
                                        x,
                                        intensity_ch1,
                                        intensity_ch2,
                                        mean_intensity_ch1,
                                        mean_intensity_ch2,
                                        ))  
            else:
                # ラベルが範囲外の場合、元の座標を保持
                intensity_ch1 = pre_intensity_ch1[cropped_idx]
                intensity_ch2 = np.nan
                if img_ch2 is not None:
                    intensity_ch2 = cropped_img_ch2[local_z, local_y, local_x]
                mean_intensity_ch1, mean_intensity_ch2 = np.nan, np.nan
                track_point.append((z,
                                    y,
                                    x,
                                    intensity_ch1,
                                    intensity_ch2,
                                    mean_intensity_ch1,
                                    mean_intensity_ch2,
                                    ))

        if do_profile:
            print(f"Updated track_point: {track_point}")
        
        # >> 5. 追跡座標とピーク情報を更新（if there is updatetion）
        for i in range(len(track_point)):
            tp = track_point[i]
            z, y, x, intensity_ch1, intensity_ch2, mean_intensity_ch1, mean_intensity_ch2 = tp
            # 重心を近傍探索結果の参照ピクセルとして置き換える
            # 1次元目: volume番号。2次元目: 細胞のインデックス。3次元目: 細胞の情報（[z, y, x, intensity]）。
            all_track_point[-1][i] = [0, float(z), float(y), float(x), float(intensity_ch1), float(intensity_ch2), float(mean_intensity_ch1), float(mean_intensity_ch2)]

        if do_profile:
            print(f"Total time: {time.perf_counter() - start} s")
            print("------------------")

        return track_point, all_track_point, labels

    def modify_tracking_centroid_v4(
        self,
        img,
        img_ch2,
        z_around,
        y_around,
        x_around,
        threshold,
        distance_num,
        pre_track_point,
        all_track_point,
        do_profile=False,
        use_watershed=False,
        Detect_roi = False,
        realtime = True,
        use_ch2 = True,
        GCaMP_threshold = 170,
    ):
        """_summary_
        n = 3, ROIsizs=8,20,20
        1 ROI: 3.1, 3.6, 4.6, 5.1, 4.4, 4.9 [ms]
        2 ROI: 9.1, 8.8, 8.8, 9.1, 8.8, 8.8 [ms]
        3 ROI: 13.1, 11.3, 10.5, 11.1, 11.6, 13.2 [ms]
        """
        binary_flag = False
        
        if do_profile:
            print("------------------")
            start = time.perf_counter()

        # Extract the shape of the image for boundary checks.
        shapez, shapey, shapex = img.shape

        # Unpack the previous coordinates and their intensities.
        pz, py, px, pre_intensity_ch1 = np.array(pre_track_point).T

        # >> 1. クロップ関連情報を計算
        # Determine the start and end indices for cropping around each peak, ensuring they are within the image bounds.
        crop_z_start = np.maximum((pz - z_around).astype(np.int16), 0)
        crop_z_end = np.minimum((pz + z_around + 1).astype(np.int16), shapez)
        crop_y_start = np.maximum((py - y_around).astype(np.int16), 0)
        crop_y_end = np.minimum((py + y_around + 1).astype(np.int16), shapey)
        crop_x_start = np.maximum((px - x_around).astype(np.int16), 0)
        crop_x_end = np.minimum((px + x_around + 1).astype(np.int16), shapex)

        # 追跡座標の更新結果を格納
        track_point = []
        labels = []
        
        for cropped_idx, (z_start, z_end, y_start, y_end, x_start, x_end) in enumerate(
            zip(crop_z_start, crop_z_end, crop_y_start, crop_y_end, crop_x_start, crop_x_end)
        ):
            cropped_img = img[z_start:z_end, y_start:y_end, x_start:x_end]
            if use_ch2 == True:
                cropped_img_ch2 = img_ch2[z_start:z_end, y_start:y_end, x_start:x_end]
            
            if pre_intensity_ch1[cropped_idx] < 250:
                binary_flag = True
                print(f"idx: {cropped_idx}, intensity: {pre_intensity_ch1[cropped_idx]}")
                threshold = 150
                if pre_intensity_ch1[cropped_idx] < threshold:
                    threshold = 130
                # distance_num = 0.001
            
            # >> 3.1. ラベルを作成
            if use_watershed == True and binary_flag == False:
                # Step 2: 距離変換
                distance = ndimage.distance_transform_edt(cropped_img>threshold)
                # Step 3: 局所最大をラベルとして使用
                markers = measure.label(distance > distance_num)
                # Step 4: Watershed
                labeled_image = watershed(-distance, markers=markers, mask=cropped_img>threshold)
                if realtime == False:
                    if Detect_roi==True:
                        viewer = napari.Viewer()
                        viewer.add_image(cropped_img, name='Cropped Image', colormap='gray')
                        viewer.add_labels(labeled_image, name='Labeled Image')
                        napari.run()
            elif use_watershed == False or binary_flag == True:
                # Step 1: スムージング
                # cropped_img = gaussian_filter(cropped_img, sigma=0.7)
                # Step 2: 二値化処理：輝度のしきい値を設定し、しきい値以上を1、それ以外を0にする
                binary_image = cropped_img>threshold
                # Step 3: ラベリング処理：二値化した画像内の塊（連結成分）を識別
                labeled_image, num_features = ndimage.label(binary_image)
            
            labels.append(labeled_image)  # labeled_imageをlabelsリストに追加    
            # 重心計算
            properties = measure.regionprops(labeled_image, intensity_image=cropped_img)
            if use_ch2 == True:
                properties_ch2 = measure.regionprops(labeled_image, intensity_image=cropped_img_ch2)
            
            # 現在の座標と輝度情報
            z, y, x, intensity_ch1 = pre_track_point[cropped_idx]
            # if Detect_roi == True:
            #     z, y, x, intensity_ch1 = pre_track_point[cropped_idx]
            # else:
            #     z, y, x, intensity_ch1, intensity_ch2, mean_intensity_ch1, mean_intensity_ch2 = pre_track_point[cropped_idx]

            # 元の座標がラベルに含まれるかを確認
            local_z, local_y, local_x = int(z - z_start), int(y - y_start), int(x - x_start)
            if (0 <= local_z < labeled_image.shape[0] and 0 <= local_y < labeled_image.shape[1] and 0 <= local_x < labeled_image.shape[2]):
                
                label = labeled_image[local_z, local_y, local_x]
                if label > 0:
                    # ラベルに属している場合、重心を取得
                    prop = properties[label - 1]
                    centroid = prop.weighted_centroid
                    intensity_ch1 = cropped_img[int(centroid[0]),int(centroid[1]),int(centroid[2])]
                    mean_intensity_ch1 = prop.mean_intensity
                    intensity_ch2 = 0
                    mean_intensity_ch2 = 0
                    if use_ch2 == True:
                        prop_ch2 = properties_ch2[label - 1]
                        intensity_ch2 = cropped_img_ch2[int(centroid[0]),int(centroid[1]),int(centroid[2])]
                        mean_intensity_ch2 = prop_ch2.mean_intensity
                    track_point.append((int(centroid[0] + z_start),
                                        int(centroid[1] + y_start),
                                        int(centroid[2] + x_start),
                                        intensity_ch1,
                                        intensity_ch2,
                                        mean_intensity_ch1,
                                        mean_intensity_ch2,
                                        ))
                else:
                    # 属していない場合、元の座標を保持
                    intensity_ch1 = pre_intensity_ch1[cropped_idx]
                    intensity_ch2 = np.nan
                    if use_ch2 == True:
                        intensity_ch2 = cropped_img_ch2[local_z, local_y, local_x]
                    mean_intensity_ch1, mean_intensity_ch2 = np.nan, np.nan
                    track_point.append((z,
                                        y,
                                        x,
                                        intensity_ch1,
                                        intensity_ch2,
                                        mean_intensity_ch1,
                                        mean_intensity_ch2,
                                        ))  
            else:
                # ラベルが範囲外の場合、元の座標を保持
                intensity_ch1 = pre_intensity_ch1[cropped_idx]
                intensity_ch2 = np.nan
                if use_ch2 == True:
                    intensity_ch2 = cropped_img_ch2[local_z, local_y, local_x]
                mean_intensity_ch1, mean_intensity_ch2 = np.nan, np.nan
                track_point.append((z,
                                    y,
                                    x,
                                    intensity_ch1,
                                    intensity_ch2,
                                    mean_intensity_ch1,
                                    mean_intensity_ch2,
                                    ))

        if do_profile:
            print(f"Updated track_point: {track_point}")
        
        
        # print(f"length of trackpoint = {len(track_point)}")
        # print(f"length of all_track_point = {len(all_track_point[-1])}")
        
        # >> 5. 追跡座標とピーク情報を更新（if there is updatetion）
        for i in range(len(track_point)):
            tp = track_point[i]
            z, y, x, intensity_ch1, intensity_ch2, mean_intensity_ch1, mean_intensity_ch2 = tp
            # 重心を近傍探索結果の参照ピクセルとして置き換える
            # 1次元目: volume番号。2次元目: 細胞のインデックス。3次元目: 細胞の情報（[z, y, x, intensity]）。
            all_track_point[-1][i] = [0, float(z), float(y), float(x), float(intensity_ch1), float(intensity_ch2), float(mean_intensity_ch1), float(mean_intensity_ch2)]

        #  intensity_ch2 が 閾値以下の追跡座標をフィルタリング
        if Detect_roi == True:
            if use_ch2 == True:
                # print(f"trackpoint = {track_point}")
                # print(f"length of trackpoint = {len(track_point)}")
                GCaMP_threshold = GCaMP_threshold
                # intensity_ch2が150以下のインデックスを抽出
                valid_indices = [i for i, tp in enumerate(track_point) if tp[4] > GCaMP_threshold]
                # track_pointとall_track_point[-1]をフィルタ
                track_point = [track_point[i] for i in valid_indices]
                all_track_point[-1] = [all_track_point[-1][i] for i in valid_indices]
                # print(f"length of trackpoint 2 = {len(track_point)}")

        
        if do_profile:
            print(f"Total time: {time.perf_counter() - start} s")
            print("------------------")

        return track_point, all_track_point, labels

    def modify_tracking_centroid_v5(
        self,
        img,
        img_ch2,
        z_around,
        y_around,
        x_around,
        threshold,
        distance_num,
        pre_track_point,
        all_track_point,
        do_profile=False,
        use_watershed=False,
        Detect_roi = False,
        realtime = True,
        use_ch2 = True,
        GCaMP_threshold = 170,
        track_ch2 = False,
    ):
        """_summary_
        n = 3, ROIsizs=8,20,20
        1 ROI: 3.1, 3.6, 4.6, 5.1, 4.4, 4.9 [ms]
        2 ROI: 9.1, 8.8, 8.8, 9.1, 8.8, 8.8 [ms]
        3 ROI: 13.1, 11.3, 10.5, 11.1, 11.6, 13.2 [ms]
        """
        binary_flag = False
        
        if do_profile:
            print("------------------")
            start = time.perf_counter()

        # Extract the shape of the image for boundary checks.
        shapez, shapey, shapex = img.shape

        # Unpack the previous coordinates and their intensities.
        pz, py, px, pre_intensity_ch1 = np.array(pre_track_point).T

        # >> 1. クロップ関連情報を計算
        # Determine the start and end indices for cropping around each peak, ensuring they are within the image bounds.
        crop_z_start = np.maximum((pz - z_around).astype(np.int16), 0)
        crop_z_end = np.minimum((pz + z_around + 1).astype(np.int16), shapez)
        crop_y_start = np.maximum((py - y_around).astype(np.int16), 0)
        crop_y_end = np.minimum((py + y_around + 1).astype(np.int16), shapey)
        crop_x_start = np.maximum((px - x_around).astype(np.int16), 0)
        crop_x_end = np.minimum((px + x_around + 1).astype(np.int16), shapex)

        # 追跡座標の更新結果を格納
        track_point = []
        labels = []
        
        for cropped_idx, (z_start, z_end, y_start, y_end, x_start, x_end) in enumerate(
            zip(crop_z_start, crop_z_end, crop_y_start, crop_y_end, crop_x_start, crop_x_end)
        ):
            cropped_img = img[z_start:z_end, y_start:y_end, x_start:x_end]
            if track_ch2 == False:
                if use_ch2 == True:
                    cropped_img_ch2 = img_ch2[z_start:z_end, y_start:y_end, x_start:x_end]
            
            if pre_intensity_ch1[cropped_idx] < 250:
                binary_flag = True
                print(f"idx: {cropped_idx}, intensity: {pre_intensity_ch1[cropped_idx]}")
                threshold = 150
                if pre_intensity_ch1[cropped_idx] < threshold:
                    threshold = 110
                # distance_num = 0.001
            
            # >> 3.1. ラベルを作成
            if use_watershed == True and binary_flag == False:
                # Step 2: 距離変換
                distance = ndimage.distance_transform_edt(cropped_img>threshold)
                # Step 3: 局所最大をラベルとして使用
                markers = measure.label(distance > distance_num)
                # Step 4: Watershed
                labeled_image = watershed(-distance, markers=markers, mask=cropped_img>threshold)
                if realtime == False:
                    if Detect_roi==True:
                        viewer = napari.Viewer()
                        viewer.add_image(cropped_img, name='Cropped Image', colormap='gray')
                        viewer.add_labels(labeled_image, name='Labeled Image')
                        napari.run()
            elif use_watershed == False or binary_flag == True:
                # Step 1: スムージング
                # cropped_img = gaussian_filter(cropped_img, sigma=0.7)
                # Step 2: 二値化処理：輝度のしきい値を設定し、しきい値以上を1、それ以外を0にする
                binary_image = cropped_img>threshold
                # Step 3: ラベリング処理：二値化した画像内の塊（連結成分）を識別
                labeled_image, num_features = ndimage.label(binary_image)
            
            labels.append(labeled_image)  # labeled_imageをlabelsリストに追加    
            # 重心計算
            properties = measure.regionprops(labeled_image, intensity_image=cropped_img)
            if track_ch2 == False:
                if use_ch2 == True:
                    properties_ch2 = measure.regionprops(labeled_image, intensity_image=cropped_img_ch2)
            
            # 現在の座標と輝度情報
            z, y, x, intensity_ch1 = pre_track_point[cropped_idx]
            # if Detect_roi == True:
            #     z, y, x, intensity_ch1 = pre_track_point[cropped_idx]
            # else:
            #     z, y, x, intensity_ch1, intensity_ch2, mean_intensity_ch1, mean_intensity_ch2 = pre_track_point[cropped_idx]

            # 元の座標がラベルに含まれるかを確認
            local_z, local_y, local_x = int(z - z_start), int(y - y_start), int(x - x_start)
            if (0 <= local_z < labeled_image.shape[0] and 0 <= local_y < labeled_image.shape[1] and 0 <= local_x < labeled_image.shape[2]):
                label = labeled_image[local_z, local_y, local_x]
                
                if label > 0:
                    # ラベルに属している場合、重心を取得
                    prop = properties[label - 1]
                    centroid = prop.weighted_centroid
                    intensity_ch1 = cropped_img[int(centroid[0]),int(centroid[1]),int(centroid[2])]
                    mean_intensity_ch1 = prop.mean_intensity
                    intensity_ch2 = 0
                    mean_intensity_ch2 = 0
                    if track_ch2 == False:
                        if use_ch2 == True:
                            prop_ch2 = properties_ch2[label - 1]
                            intensity_ch2 = cropped_img_ch2[int(centroid[0]),int(centroid[1]),int(centroid[2])]
                            mean_intensity_ch2 = prop_ch2.mean_intensity
                    track_point.append((int(centroid[0] + z_start),
                                        int(centroid[1] + y_start),
                                        int(centroid[2] + x_start),
                                        intensity_ch1,
                                        intensity_ch2,
                                        mean_intensity_ch1,
                                        mean_intensity_ch2,
                                        ))
                else:
                    # 属していない場合、元の座標を保持
                    intensity_ch1 = pre_intensity_ch1[cropped_idx]
                    intensity_ch2 = np.nan
                    if track_ch2 == False:
                        if use_ch2 == True:
                            intensity_ch2 = cropped_img_ch2[local_z, local_y, local_x]
                    mean_intensity_ch1, mean_intensity_ch2 = np.nan, np.nan
                    track_point.append((z,
                                        y,
                                        x,
                                        intensity_ch1,
                                        intensity_ch2,
                                        mean_intensity_ch1,
                                        mean_intensity_ch2,
                                        ))  
            else:
                # ラベルが範囲外の場合、元の座標を保持
                intensity_ch1 = pre_intensity_ch1[cropped_idx]
                intensity_ch2 = np.nan
                if track_ch2 == False:
                    if use_ch2 == True:
                        intensity_ch2 = cropped_img_ch2[local_z, local_y, local_x]
                mean_intensity_ch1, mean_intensity_ch2 = np.nan, np.nan
                track_point.append((z,
                                    y,
                                    x,
                                    intensity_ch1,
                                    intensity_ch2,
                                    mean_intensity_ch1,
                                    mean_intensity_ch2,
                                    ))

        if do_profile:
            print(f"Updated track_point: {track_point}")
        
        
        # print(f"length of trackpoint = {len(track_point)}")
        # print(f"length of all_track_point = {len(all_track_point[-1])}")
        
        # >> 5. 追跡座標とピーク情報を更新（if there is updatetion）
        for i in range(len(track_point)):
            tp = track_point[i]
            z, y, x, intensity_ch1, intensity_ch2, mean_intensity_ch1, mean_intensity_ch2 = tp
            # 重心を近傍探索結果の参照ピクセルとして置き換える
            # 1次元目: volume番号。2次元目: 細胞のインデックス。3次元目: 細胞の情報（[z, y, x, intensity]）。
            all_track_point[-1][i] = [0, float(z), float(y), float(x), float(intensity_ch1), float(intensity_ch2), float(mean_intensity_ch1), float(mean_intensity_ch2)]

        #  intensity_ch2 が 閾値以下の追跡座標をフィルタリング
        if Detect_roi == True:
            if track_ch2 == False:
                if use_ch2 == True:
                    # print(f"trackpoint = {track_point}")
                    # print(f"length of trackpoint = {len(track_point)}")
                    GCaMP_threshold = GCaMP_threshold
                    # intensity_ch2が150以下のインデックスを抽出
                    valid_indices = [i for i, tp in enumerate(track_point) if tp[4] > GCaMP_threshold]
                    # track_pointとall_track_point[-1]をフィルタ
                    track_point = [track_point[i] for i in valid_indices]
                    all_track_point[-1] = [all_track_point[-1][i] for i in valid_indices]
                    # print(f"length of trackpoint 2 = {len(track_point)}")

        
        if do_profile:
            print(f"Total time: {time.perf_counter() - start} s")
            print("------------------")

        return track_point, all_track_point, labels
