import numpy as np
cimport numpy as np

def cutting_frame_cython2(np.ndarray[np.uint16_t, ndim=2] img,
                  np.ndarray[np.int32_t, ndim=1] x0_array_2d,
                  np.ndarray[np.float64_t, ndim=1] xy_step,
                  np.ndarray[np.uint16_t, ndim=3] new_stack,
                  int m):

    cdef int j, k, xn
    
    padded_image = np.pad(img, ((0, 0), (140, 140)), mode='constant', constant_values=0)
    
    for j in range(301):
        one_d_array = padded_image[j]

        for k in range(16):
            xn = int(x0_array_2d[k] + xy_step[k] * j * 0 + 140)
            new_stack[16*m+k][j] = one_d_array[xn:xn+140]
            
    return new_stack

                        
def cutting_frame_cython4(np.uint16_t[:, ::1] img,
                  np.int32_t[::1] x0_array_2d,
                  np.float64_t[::1] xy_dis,
                  np.uint16_t[:, :, ::1] new_stack,
                  int m):

    cdef int j, k, xn
    cdef np.uint16_t[:, ::1] padded_image
    cdef np.uint16_t[::1] one_d_array
    
    padded_image = np.pad(img, ((0, 0), (140, 140)), mode='constant', constant_values=0)
    
    for j in range(301):
        one_d_array = padded_image[j]

        for k in range(16):
            xn = int(x0_array_2d[k] + xy_dis[k] * j * 0 + 140)
            new_stack[16*m+k][j] = one_d_array[xn:xn+140]

    return new_stack


def cutting_frame_cython5(
    np.uint16_t[:, ::1] img,
    np.float64_t[:, ::1] crop_param,
    np.uint16_t[:, :, ::1] new_stack,
    int m):

    cdef int j, k, xn
    cdef np.uint16_t[:, ::1] padded_image
    cdef np.uint16_t[::1] one_d_array
    
    padded_image = np.pad(img, ((0, 0), (140, 140)), mode='constant', constant_values=0)
    
    for j in range(300):
        one_d_array = padded_image[j]

        for k in range(16):
            xn = round(crop_param[(m*16)+k][1] + j/crop_param[(m*16)+k][0] + 140)
            new_stack[16*m+k][j] = one_d_array[xn:xn+140]

    return new_stack

def cutting_frame_cython6(
    np.uint16_t[:, ::1] img,
    np.float64_t[:, ::1] crop_param,
    np.uint16_t[:, :, ::1] new_stack,
    int m):

    cdef int j, k, xn, y
    cdef np.uint16_t[:, ::1] padded_image
    cdef np.uint16_t[::1] one_d_array
    
    padded_image = np.pad(img, ((0, 0), (140, 140)), mode='constant', constant_values=0)
    
    for j in range(300):
        one_d_array = padded_image[j]

        for k in range(16):
            xn = int(round(crop_param[(m*16)+k][1] + j/crop_param[(m*16)+k][0] + 140))
            y = int(j + crop_param[(m*16)+k][4])
            if y < 300:
                new_stack[16*m+k][y] = one_d_array[xn:xn+140]

    return new_stack