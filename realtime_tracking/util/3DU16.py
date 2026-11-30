#%%
import tifffile, struct, os, cv2, napari, datetime
import numpy as np
import cupy as cp
import matplotlib.pyplot as plt

from utils_tracking import Detect2Tracking


from scipy.ndimage import gaussian_filter, gaussian_laplace, distance_transform_edt
from skimage.segmentation import watershed
from skimage.measure import regionprops
from skimage import measure
from scipy import ndimage

def make_tiff_volume_from_3DU16(folder, binary_path, show_img=False, save_tiff=False):
    
    if save_tiff:
        os.makedirs(folder + "/images/ch_1", exist_ok=True)
        os.makedirs(folder + "/images/ch_2", exist_ok=True)

    with open(binary_path, 'rb') as f:
    
        data1 = f.read(4)
        height = struct.unpack('>I', data1)[0]
        print("Number of elements:", height)

        title_voxel_size = ["Voxel Size Z:", "Voxel Size Y:", "Voxel Size X:"]
        for i in range(3):
            data = f.read(8)
            voxel_size = struct.unpack('>d', data)[0]
            print(title_voxel_size[i], voxel_size)
        print()
        
        title_values = ["Number of elements:", "Volumes:", "Channels:", "Voxels Z:", "Voxels Y:", "Voxels X:"]
        data = f.read(4)
        value = struct.unpack('>I', data)[0]
        print(title_values[0], value)
        data = f.read(4)
        num_volume = struct.unpack('>I', data)[0]
        num_volume = 10000
        print(title_values[1], num_volume)
        for i in range(2,6):
            data = f.read(4)
            value = struct.unpack('>I', data)[0]
            print(title_values[i], value)
        
        for t in range(num_volume):
            print(f'===== Volume {t+1} =====')
            data = f.read(4)
            channel = struct.unpack('>I', data)[0]
            data = f.read(4)
            depth = struct.unpack('>I', data)[0]
            data = f.read(4)
            height = struct.unpack('>I', data)[0]
            data = f.read(4)
            width = struct.unpack('>I', data)[0]
            # print("Channels:", channel)
            # print("Voxels Z:", depth)
            # print("Voxels Y:", height)
            # print("Voxels X:", width)

            for c in range(2):
                for d in range(depth):
                    data = f.read(2 * width * height)
                    img_array = np.frombuffer(data, dtype='>u2').reshape((height, width))  # '>u2' is big-endian uint16
                    if d == 0:
                        ls_image_stack = np.empty((0, height, width), dtype=np.uint16)  # Initialize as an empty 3D array
                        # Append the new image to the NumPy stack
                        ls_image_stack = np.append(ls_image_stack, img_array[np.newaxis, :, :], axis=0)
                    else:
                        # Append the new image to the NumPy stack
                        ls_image_stack = np.append(ls_image_stack, img_array[np.newaxis, :, :], axis=0)

                if save_tiff:
                    tiff_file_path = f'{folder}/images/ch_{c+1}/volume_t{t}.tiff'
                    with tifffile.TiffWriter(tiff_file_path) as tiff:
                        tiff.write(ls_image_stack)
                
                if show_img:
                    plt.imshow(np.max(ls_image_stack,axis=0))
                    plt.show()

def make_montage_img(img, gap=10):
    """
    Create a montage image by combining multiple images.

    Parameters:
    img (numpy.ndarray): The input image array with shape (nz, ny, nx).
    gap (int, optional): The gap size between images in the montage. Default is 10.

    Returns:
    numpy.ndarray: The montage image with shape (ny+nz+10, nx+nz+10).
    """
    if len(img.shape)==4:
        nz, ny, nx = img[1].shape
        montage = np.zeros((ny+nz+10, nx+nz+10), dtype=img.dtype)
        montage[:ny, :nx] = np.max(img[1], axis=0)
        montage[ny+gap:, :nx] = np.max(img[1], axis=1)
        montage[:ny, nx+gap:] = np.max(img[1], axis=2).transpose()
        return montage
    else:
        nz, ny, nx = img.shape
        montage = np.zeros((ny+nz+10, nx+nz+10), dtype=img.dtype)
        montage[:ny, :nx] = np.max(img, axis=0)
        montage[ny+gap:, :nx] = np.max(img, axis=1)
        montage[:ny, nx+gap:] = np.max(img, axis=2).transpose()
        return montage

def water(image):
    import numpy as np
    from scipy import ndimage
    from skimage.segmentation import watershed
    from skimage.feature import peak_local_max
    from skimage import measure

    # ガウスフィルタで平滑化
    smoothed_image = ndimage.gaussian_filter(image, sigma=2)

    # 負の勾配を計算（Watershedでは"山"を"谷"に変換）
    gradient = -smoothed_image

    # 局所最大値のマーカを計算
    distance = ndimage.distance_transform_edt(smoothed_image > smoothed_image.mean())
    local_max = peak_local_max(
        image=distance,         # 距離画像
        min_distance=4,        # 最小距離
        threshold_abs=0.1,      # 絶対値しきい値
        exclude_border=False,   # 境界を除外しない
        labels=smoothed_image > smoothed_image.mean()  # ラベルを使用
    )
    
    # ラベリング
    markers, _ = ndimage.label(local_max)

    # Watershedの適用
    labels = watershed(gradient, markers, mask=smoothed_image > smoothed_image.mean())

    # セグメントのプロパティ計算
    regions = measure.regionprops(labels)
    
    return labels





#%%
folder = r"C:\Users\mlab-\Desktop\Chlamydomonas"
binary_path = r"C:\Users\mlab-\Desktop\Chlamydomonas\20241016-161347chlamyCYTO16verygood.3DU16"





#%%
make_tiff_volume_from_3DU16(folder, binary_path, show_img=False, save_tiff=True)





#%%
#失敗 5382~3(th=180) th=185で成功
#5162

# 3次元画像の読み込み
file_path = folder + f"/images/ch_1/volume_t{(5082)}.tiff"
data = tifffile.imread(file_path)


thre = 175
# mon = make_montage_img(data>200)
# plt.imshow(mon)
# plt.show()

# Step 1: スムージング（オプション、ノイズ除去）
smoothed = gaussian_filter(data, sigma=0.5)

# Step 2: 距離変換
distance = distance_transform_edt(smoothed > thre)

# Step 3: ラベル付け（局所最大をマーカーとして使用）
local_maxi = measure.label(distance > 2) #2
print(local_maxi.shape)

# Step 4: Watershed分割
labels = watershed(-distance, markers=local_maxi, mask=smoothed > thre)

# Step 5: 結果の可視化
plt.figure(figsize=(12, 12))
plt.subplot(2, 2, 1)
plt.title("Original")
plt.imshow(make_montage_img(data))
plt.subplot(2, 2, 2)
plt.title("Smoothed")
plt.imshow(make_montage_img(smoothed))
plt.subplot(2, 2, 3)
plt.title("Distance")
plt.imshow(make_montage_img(distance))
plt.subplot(2, 2, 4)
plt.title("Labels")
plt.imshow(make_montage_img(labels))

plt.tight_layout()
plt.show()





#%%
file_path = folder + f"/images/ch_2/volume_t{(5122)}.tiff"
img = tifffile.imread(file_path)

watershed = water(img) 
plt.imshow(make_montage_img(watershed))
plt.show()


img = gaussian_filter(img, sigma=0.7)
threshold = 160  # 輝度のしきい値（必要に応じて調整）
binary_image = img > threshold

plt.imshow(make_montage_img(img))
plt.show()
plt.imshow(make_montage_img(binary_image))
plt.show()





# %%
use_centroid = True  # 重心を使用するかどうか
use_watershed = True  # Watershedを使用するかどうか
use_kalman = False  # カルマンフィルタを使用するかどうか
image_display = False  # 画像を表示するかどうか
do_profile = True  # プロファイリングを行うかどうか



# Detection and Tracking
d2t = Detect2Tracking()

# Make log folder
today = datetime.date.today()
now = str(datetime.datetime.now().strftime("%Y%m%d%H%M%S"))
log_path = folder+"/log/"+str(today)+"/"+now
os.makedirs(log_path, exist_ok=True)
os.makedirs(folder + "/videos", exist_ok=True)

if do_profile == True:
    csv_file_path = f"{log_path}/tracking.csv"
    tracking_csv_file = open(csv_file_path, "a")

initial = True
for i in range(10000):
    print(f"------- volume {i} -------")
    file_path = folder + f"/images/ch_1/volume_t{(i)}.tiff"
    img = tifffile.imread(file_path)
    img = gaussian_filter(img, sigma=0.5)
    # img = gaussian_laplace(img, sigma=0.7)
    
    ## ==> START 'Detect ROI'
    if initial == True:
        initial = False
        next2, peak2 = d2t.custom_detect_roi(
            image=img, 
            t=0, 
            min_dist=4, 
            detect_num= 5,#np.inf, 
            footprint=np.ones((15,15,15), dtype='bool'), 
            use_gpu=True,
            do_profile=False,
        )   
            
        d2t.plot_coordinate_on_mip_with_num(np.max(img, axis=0), np.array(next2),True ,f"{folder}/videos")
        # キーボードからの入力を待つ
        user_input = input("追跡する細胞を選択してください(ex. 2,5,7)、全てを追跡する場合は'Enter'を押してください: ")
        if not user_input == "":
        # 選択したインデックスのリストを作成
            selected_indices = [int(inp) for inp in user_input.split(',')]
            # next2 と peak2 から選択されていないインデックスを削除
            next2 = np.delete(next2, np.where(~np.isin(np.arange(next2.shape[0]), selected_indices)), axis=0)
            peak2 = np.delete(peak2, np.where(~np.isin(np.arange(peak2.shape[1]), selected_indices)), axis=1)
    ## ==> END
    
    ## ==> START 'Tracking'
    else:
        if use_kalman:
            d2t.initialize_kalman_filters(next2)
            next2, peak2 = d2t.track_and_update(
                img=img,
                z_around=2,
                y_around=5,
                x_around=5,
                peak_record_with_intensity=peak2,
                threshold=0.5,
                sigma = 1,
                do_profile=False
            )
        else:
            next2, peak2 = d2t.tracking_using_intensity(
                img=img,
                z_around=3, 
                y_around=5, 
                x_around=5,
                pre_coordinate_with_intensity=next2, 
                peak_record_with_intensity=peak2, 
                threshold=0.5,
                sigma = 1,
                do_profile=False
            )
    ## ==> END
    
    if use_centroid:
        iteration = 0; ditance_num = 2; threshold = 175
        while iteration < 2:
            ## ==> START centroid
            if use_watershed:
                # Step 1: スムージング
                # smoothed = gaussian_filter(img, sigma=0.7)

                # Step 2: 距離変換
                distance = distance_transform_edt(img > threshold)

                # Step 3: 局所最大をラベルとして使用
                markers = measure.label(distance > ditance_num)

                # Step 4: Watershed
                labeled_image = watershed(-distance, markers=markers, mask=img > threshold)

                # 重心計算
                properties = regionprops(labeled_image, intensity_image=img)
                # print(properties)
                # print(len(properties))
                
            else:
                # 1. 二値化処理：輝度のしきい値を設定し、しきい値以上を1、それ以外を0にする
                binary_image = img > threshold

                # 2. ラベリング処理：二値化した画像内の塊（連結成分）を識別
                labeled_image, num_features = ndimage.label(binary_image)

                # 3. 重心を計算：各塊の重心を計算
                properties = measure.regionprops(labeled_image, intensity_image=img)
                # 結果の出力
                for _, prop in enumerate(properties):
                    # 重心の座標
                    centroid = prop.weighted_centroid
                    # 輝度範囲
                    min_intensity, max_intensity = prop.intensity_min, prop.intensity_max
            ## ==> END

            # ==> START 重心取得と重複確認
            updated_centroids = [] # 重心結果を格納するリスト

            # 近傍探索で得られた座標に対して、ラベル付き画像内の塊をチェック
            for coord in next2:
                z, y, x, intensity_value = coord

                # 二値化画像で該当座標が含まれるラベルを確認
                label = labeled_image[z, y, x]

                # print(label)
                if label > 0: # ラベルが存在する場合、その塊の重心を取得
                    prop = properties[label - 1]
                    centroid = prop.weighted_centroid
                    centroid_int = tuple(map(int, centroid))
                    # 重心の座標に対応する輝度値を取得
                    centroid_intensity = img[centroid_int[0], centroid_int[1], centroid_int[2]]
                    
                    updated_centroids.append((centroid_int[0], centroid_int[1], centroid_int[2], centroid_intensity))
                        
                else: # ラベルが存在しない場合
                    # print("not found label")
                    updated_centroids.append((z, y, x, intensity_value))
            
            if len(updated_centroids) != len(set(updated_centroids)):
                # print("re-calculate")
                iteration += 1 
                ditance_num += 1
            else:
                # next2の置換
                next2 = np.array(updated_centroids)

                # peaksの置換
                for peak_num in range(len(updated_centroids)):
                    centroid = updated_centroids[peak_num]
                    # ラベルから輝度情報を取得
                    z_centoroid, y_centoroid, x_centoroid, centroid_intensity = centroid
                    # 重心を近傍探索結果の参照ピクセルとして置き換える
                    peak2[-1][peak_num] = [0., float(centroid[0]), float(centroid[1]), float(centroid[2]), float(centroid_intensity)]
                break
        # ==> END

    # print(next2)
    if do_profile:
        flattened_array = np.concatenate(next2)
        output = ', '.join(map(str, flattened_array))
        tracking_csv_file.write(f"{output}\n")

    if image_display:
        d2t.plot_coordinate_on_mip(np.max(img, axis=0), np.array(next2))




n_points = len(next2)
colors = plt.cm.jet(np.linspace(0, 1, n_points))  # jetカラーマップを使用

plt.figure()
nz, ny, nx = img.shape
fig = make_montage_img(img)
plt.imshow(fig, cmap="gray")
coordinate = np.array(next2)
for l, color in enumerate(colors):
    plt.scatter(coordinate[l, 2], coordinate[l, 1], s=10, color=color) #xy
    plt.scatter(coordinate[l, 0]+nx+10, coordinate[l, 1], s=10, color=color) #yz
    plt.scatter(coordinate[l, 2], coordinate[l, 0]+ny+10, s=10, color=color) #xz
plt.axis('off')
plt.savefig("temp_frame.png", bbox_inches='tight')
plt.close()
if initial == True:
    initial = False
    video_filename = f"{folder}/videos/{today}_{now}.avi"
    fourcc = cv2.VideoWriter_fourcc(*'MJPG')#(*'mp4v')
    fps = 100
    frame_size = (nx+10+nz, ny+10+nz)
    video_writer = cv2.VideoWriter(video_filename, fourcc, fps, frame_size)
frame = cv2.imread("temp_frame.png")
frame = cv2.resize(frame, frame_size)
video_writer.write(frame)


if do_profile == True:
    tracking_csv_file.close()


#%%

#%%
os.remove("temp_frame.png")
#%%
video_writer.release()




# %%
import numpy as np
from scipy.ndimage import center_of_mass
from skimage import filters

# 仮の三次元データ（球体が中央にあると仮定）
# 画像データを読み込む場合は、この部分を実際の画像データに置き換えてください
volume_data = np.random.rand(100, 100, 100)
volume_data[40:60, 40:60, 40:60] += 3  # 球のような輝度を設定

# Step 1: 輝度のしきい値を設定（自動取得も可能）
threshold = filters.threshold_otsu(volume_data)  # Otsu法でしきい値を自動決定
binary_data = volume_data >= threshold

# Step 2: 重心を中心点とする
center = np.array(center_of_mass(binary_data))
print("推定される中心点:", center)

# Step 3: 各軸方向に対する端点を取得
endpoints = {}
axes = ["x", "y", "z"]
for i, axis in enumerate(axes):
    # 正方向の端を探索
    for pos in range(int(center[i]), volume_data.shape[i]):
        slice_idx = [slice(None)] * 3
        slice_idx[i] = pos
        if not binary_data[tuple(slice_idx)]:  # 輝度がしきい値以下であれば端とする
            endpoints[f"{axis}_positive"] = pos - 1
            break

    # 負方向の端を探索
    for pos in range(int(center[i]), -1, -1):
        slice_idx = [slice(None)] * 3
        slice_idx[i] = pos
        if not binary_data[tuple(slice_idx)]:
            endpoints[f"{axis}_negative"] = pos + 1
            break

print("各軸の端点:", endpoints)

# 端点から各軸の線分を生成
segments = {axis: (endpoints[f"{axis}_negative"], endpoints[f"{axis}_positive"]) for axis in axes}
print("生成された線分:", segments)
