import numpy as np
from sklearn.metrics import mean_squared_error

def get_amplitude(ux,uy):
    """ Calculate the amplitude of a vector
    args:   ux: np.array of x component of the vector
            uy: np.array of y component of the vector"""
    
    return np.sqrt((ux)**2 + (uy)**2)

def get_phase(ux,uy):
    """ Calculate the phase of a vector
    args:   ux: np.array of x component of the vector
            uy: np.array of y component of the vector"""

    phase = np.arctan2(uy, ux) # according to numpy, result is in range  [-pi, pi]
    return phase

def get_ux_uy(amp, phase):
    """ Calculate the x and y components of a vector
    args:   amp: np.array of amplitude of the vector
            phase: np.array of phase of the vector"""
    
    # phase must be in rad
    ux = amp*np.cos(phase)
    uy = amp*np.sin(phase)
    return ux, uy


def phase_to_range_0_1(ph):
    """ Normalize the phase to the range [0,1]
    args:   ph: np.array of phase data"""

    phase_shifted = (ph.astype(dtype='double') + np.pi)/(2*np.pi)
    phase_shifted[phase_shifted<0.00000000000000000000] = 0
    phase_shifted[phase_shifted>1.00000000000000000000] = 1
    return phase_shifted

def rotation_invarinace(ph):
    """ Normalize the phase to be rotation invariant
    args:   ph: np.array of phase data"""

    ph_copy = ph.copy()
    reshaped_phases = np.zeros((ph_copy.shape))
    for i,phase in enumerate(ph_copy):
        phase_r = phase.copy()[:np.count_nonzero(phase)]
        normvalue = phase_r[int(len(phase_r)/2)] 
        shifted_array = phase_r - (normvalue - np.pi/2) #####   90 degree shift
        phase_r = (shifted_array + np.pi) % (2 * np.pi) - np.pi
        reshaped_phases[i, :np.count_nonzero(phase)] = phase_r

    return reshaped_phases


def kgv(a, b):  # Least common multiple function
    return abs(a * b) // np.gcd(a, b)

def stretch_array(arr, target_length):
    if target_length % len(arr) != 0:
        raise ValueError("Target length must be a multiple of the original length for even stretching.")

    repeat_factor = target_length // len(arr)  # Ensure each element is repeated evenly
    return np.repeat(arr, repeat_factor)

def normalize_phase_sequence_time(ph):
    phase_new = np.zeros((ph.shape))
    phase_new[0, :] = ph[0, :]

    for i in range(1, ph.shape[0]):    
        phase_1 = phase_new[i-1, :] 
        phase_2 = ph[i, :]

        non_zero_count1 = np.count_nonzero(phase_1)
        non_zero_count2 = np.count_nonzero(phase_2)
        
        phase1_resized = phase_1[:non_zero_count1]
        phase2_resized = phase_2[:non_zero_count2]

        kgv_number = kgv(phase1_resized.shape[0], phase2_resized.shape[0])

        # print(phase1_resized.shape)
        stretched_target_1 = stretch_array(phase1_resized, kgv_number)
        stretched_target_2 = stretch_array(phase2_resized, kgv_number)

        mse_normal = np.sqrt(mean_squared_error(stretched_target_1, stretched_target_2))
        mse_reversed = np.sqrt(mean_squared_error(stretched_target_1, stretched_target_2[::-1]))

        padded_phase2_reverse = np.pad(phase2_resized[:non_zero_count2][::-1], (0, phase_2.shape[0]-non_zero_count2), 'constant')
        padded_phase2 = np.pad(phase2_resized[:non_zero_count2], (0, phase_2.shape[0]-non_zero_count2), 'constant')

        phase_new[i, :] = padded_phase2_reverse if mse_reversed < mse_normal else padded_phase2


    return phase_new



def normalize_phase_sequence_yaxis_mirroring(ph):
    """ Normalize the phase to be y-axis invariant
    args:   ph: np.array of phase data"""

    ph_new = np.zeros((ph.shape))

    ph_new[0,:] = ph[0,:]

    for i in range(1,ph.shape[0]):    
        
        if i-1 == 0:
            phase1 = ph[i-1,:]
            phase2 = ph[i,:]
        else:
            phase1 = ph_new[i-1,:]
            phase2 = ph[i,:]

        phase2_mirrored_y = np.where(
        phase2 >= 0, 
        np.pi - phase2,  # Für positive Winkel: spiegeln zu π - θ
        -np.pi - phase2  # Für negative Winkel: spiegeln zu -π - θ
        )

        # Count non-zero entries in each array
        non_zero_count1 = np.count_nonzero(phase1)
        non_zero_count2 = np.count_nonzero(phase2)

        # print(non_zero_count1,non_zero_count2)
        # Step 1: Truncate or pad to match lengths
        min_len = non_zero_count1

        phase1_resized = phase1[:min_len]
        phase2_resized = phase2[:min_len]
        phase2_mirrored_y_resized = phase2_mirrored_y[:min_len]



        # MSE for normal and reversed cases
        mse_normal = np.sqrt(mean_squared_error(phase1_resized, phase2_resized)) #Changed to np.sqrt
        mse_reversed = np.sqrt(mean_squared_error(phase1_resized, phase2_mirrored_y_resized)) #Changed to np.sqrt

        padded_phase2_mirrored = np.pad(phase2_mirrored_y[:non_zero_count2], (0, ph.shape[1] - len(phase2_mirrored_y[:non_zero_count2][::-1])), 'constant')
        padded_phase2 = np.pad(phase2[:non_zero_count2], (0, ph.shape[1] - len(phase2[:non_zero_count2])), 'constant')

        if mse_reversed < mse_normal:
            ph_new[i,:] = padded_phase2_mirrored
        else:
            ph_new[i,:] = padded_phase2

    return ph_new