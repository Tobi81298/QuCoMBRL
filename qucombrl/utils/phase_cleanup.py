import numpy as np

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

def get_ux_uy(phase,amp):
    """ Calculate the x and y components of a vector
    args:   amp: np.array of amplitude of the vector
            phase: np.array of phase of the vector"""
    
    # phase must be in rad
    ux = amp*np.cos(phase)
    uy = amp*np.sin(phase)
    return ux, uy


def symmetrize_ur0(phase, amplitude, plength):
    phase_out = np.zeros_like(phase)
    amp_out   = np.zeros_like(amplitude)

    for i in range(phase.shape[0]):
        L = plength[i]

        ph = np.unwrap(phase[i, :L])
        am = amplitude[i, :L]

        diffs = np.r_[0.0, np.diff(ph)]          # like [0, diff(phase)]
        max_idx = int(np.argmax(diffs))          # 0-based index into diffs/ph
        min_idx = int(np.argmin(diffs))

        # pick the larger absolute jump (MATLAB: abs(max)>abs(min) else min)
        idx = max_idx if abs(diffs[max_idx]) > abs(diffs[min_idx]) else min_idx

        shift = -(idx)                           # MATLAB: -idx+1 (1-based) => -(idx0)
        phase_out[i, :L] = np.roll(ph, shift)
        amp_out[i, :L]   = np.roll(am, shift)

    return phase_out, amp_out

def phase_correction(arr, plength):
    arr_out = np.zeros_like(arr)
    for i in range(arr.shape[0]):
        out = np.zeros_like(arr[i])
        real_size = plength[i]
        out[:real_size] = arr[i, :real_size] + (np.pi/2 - arr[i, real_size//2 - 2])
        arr_out[i] = out
    return arr_out

def trend_ux(arr, amps, plength, lookback=5):
    arr_out = np.zeros_like(arr)

    ux_max = 0
    for i in range(arr.shape[0]):
        real_size = plength[i]
        valid_arr = arr[i, :real_size]
        valid_amps = amps[i, :real_size]
        ux, uy = get_ux_uy(valid_arr, valid_amps)
        ux_max = max(ux_max, np.max(np.abs(ux)))

    for i in range(arr.shape[0]):
        out = np.zeros_like(arr[i])
        real_size = plength[i]
        valid_arr = arr[i, :real_size]
        valid_amps = amps[i, :real_size]
        ux, uy = get_ux_uy(valid_arr, valid_amps)
        phase1 = get_phase(ux, uy)
        phase2 = get_phase(-ux, uy)

        valid_arr = arr[i, :real_size//2]
        valid_amps = amps[i, :real_size//2]
        ux, uy = get_ux_uy(valid_arr, valid_amps)

        eligible = lookback
        vote = 0

        for j in range(1, lookback+1):
            if i - j < 0:
                eligible -= 1
                continue
            len_diff = (plength[i] - plength[i - j])//2
            prev_valid_arr = arr_out[i - j, :plength[i - j]//2]
            prev_ux, prev_uy = get_ux_uy(prev_valid_arr, amps[i - j, :plength[i - j]//2])
            if np.max(np.abs(prev_ux)) < ux_max * 0.05:
                eligible -= 1
                continue

            start = np.ceil(len_diff/2).astype(int)
            end = plength[i]//2 - (len_diff - start)

            diff1 = (ux[start:end] + 1j*uy[start:end]) - (prev_ux + 1j*prev_uy) #phase1[start:end] - prev_valid_arr
            diff2 = (-ux[start:end] + 1j*uy[start:end]) - (prev_ux + 1j*prev_uy) #phase2[start:end] - prev_valid_arr
            if np.sum(np.abs(diff1)**2) > np.sum(np.abs(diff2)**2):
                vote +=1
        if vote > eligible/2:
            out[:real_size] = phase2
        else:
            out[:real_size] = phase1

        arr_out[i] = out
    return arr_out



def trend_uy(arr, amps, plength, lookback=5):
    arr_out = np.zeros_like(arr)

    uy_max = 0
    for i in range(arr.shape[0]):
        real_size = plength[i]
        valid_arr = arr[i, :real_size]
        valid_amps = amps[i, :real_size]
        ux, uy = get_ux_uy(valid_arr, valid_amps)
        uy_max = max(uy_max, np.max(np.abs(uy)))

    for i in range(arr.shape[0]):
        out = np.zeros_like(arr[i])
        real_size = plength[i]
        valid_arr = arr[i, :real_size]
        valid_amps = amps[i, :real_size]
        ux, uy = get_ux_uy(valid_arr, valid_amps)
        phase1 = get_phase(ux, uy)
        phase2 = get_phase(ux, -uy)

        valid_arr = arr[i, :real_size//2]
        valid_amps = amps[i, :real_size//2]
        ux, uy = get_ux_uy(valid_arr, valid_amps)

        eligible = lookback
        vote = 0

        for j in range(1, lookback+1):
            if i - j < 0:
                eligible -= 1
                continue
            len_diff = (plength[i] - plength[i - j])//2
            prev_valid_arr = arr_out[i - j, :plength[i - j]//2]
            prev_ux, prev_uy = get_ux_uy(prev_valid_arr, amps[i - j, :plength[i - j]//2])
            if np.max(np.abs(prev_uy)) < uy_max * 0.05:
                eligible -= 1
                continue

            start = np.floor(len_diff/2).astype(int)
            end = plength[i]//2 - (len_diff - start)

            diff1 = (ux[start:end] + 1j*uy[start:end]) - (prev_ux + 1j*prev_uy) #phase1[start:end] - prev_valid_arr
            diff2 = (ux[start:end] - 1j*uy[start:end]) - (prev_ux + 1j*prev_uy) #phase2[start:end] - prev_valid_arr
            if np.sum(np.abs(diff1)**2) > np.sum(np.abs(diff2)**2):
                vote +=1
        if vote > eligible/2:
            out[:real_size] = phase2
        else:
            out[:real_size] = phase1

        arr_out[i] = out
    return arr_out

def symmetrize_ur360(phase, amplitude, plength):
    phase_out = np.zeros_like(phase)
    amp_out   = np.zeros_like(amplitude)

    for i in range(phase.shape[0]):
        L = plength[i]

        ux, uy = get_ux_uy(phase[i, :L], amplitude[i, :L])

        best = np.inf
        best_shift = 0

        for k in range(L):  # all shifts
            ux_shift = np.roll(ux, k)
            uy_shift = np.roll(uy, k)

            sym = np.sum(np.abs((ux_shift + 1j*uy_shift) - (np.flip(ux_shift) + 1j*np.flip(uy_shift)))**2)

            if sym < best:
                best = sym
                best_shift = k

        phase_out[i, :L] = np.roll(phase[i, :L], best_shift)
        amp_out[i, :L]   = np.roll(amplitude[i, :L], best_shift)

    return phase_out, amp_out


from scipy.interpolate import CubicSpline, interp1d

def matlab_spline_interp1(y, N_new):
    """
    Mimic MATLAB: interp1(1:prior_N, y, linspace(1, prior_N, N_new), 'spline')
    using a cubic spline (not-a-knot).
    """
    prior_N = len(y)
    x = np.arange(1, prior_N + 1, dtype=float)
    x_new = np.linspace(1.0, float(prior_N), int(N_new))

    cs = interp1d(x, y, kind='cubic', fill_value="extrapolate")
    return cs(x_new)

def find_best_ci(ux1, uy1, ux2, uy2):
    ci0 = np.sum(np.abs((ux1 + 1j*uy1) - (ux2 + 1j*uy2))**2)

    ci1 = np.sum(np.abs((-ux1 + 1j*uy1) - (ux2 + 1j*uy2))**2)
    ci2 = np.sum(np.abs((ux1 - 1j*uy1) - (ux2 + 1j*uy2))**2)
    ci3 = np.sum(np.abs((-ux1 - 1j*uy1) - (ux2 + 1j*uy2))**2)
    
    # ci4 = np.sum(np.abs((np.flip(ux1) + 1j*uy1) - (ux2 + 1j*uy2))**2)
    # ci5 = np.sum(np.abs((-np.flip(ux1) + 1j*uy1) - (ux2 + 1j*uy2))**2)

    # ci6 = np.sum(np.abs((ux1 + 1j*np.flip(uy1)) - (ux2 + 1j*uy2))**2)
    # ci7 = np.sum(np.abs((ux1 - 1j*np.flip(uy1)) - (ux2 + 1j*uy2))**2)

    # ci8 = np.sum(np.abs((np.flip(ux1) + 1j*np.flip(uy1)) - (ux2 + 1j*uy2))**2)
    # ci9 = np.sum(np.abs((-np.flip(ux1) - 1j*np.flip(uy1)) - (ux2 + 1j*uy2))**2)

    ci_values = [ci0, ci1, ci2, ci3,] #ci4, ci5, ci6, ci7, ci8, ci9]
    best_ci = np.argmin(ci_values)
    return ci_values[best_ci], best_ci

def apply_ci(ux, uy, ci):
    if ci == 0:
        return get_phase(ux, uy)
    elif ci == 1:
        return get_phase(-ux, uy)
    elif ci == 2:
        return get_phase(ux, -uy)
    elif ci == 3:
        return get_phase(-ux, -uy)
    # elif ci == 4:
    #     return get_phase(np.flip(ux), uy)
    # elif ci == 5:
    #     return get_phase(-np.flip(ux), uy)
    # elif ci == 6:
    #     return get_phase(ux, np.flip(uy))
    # elif ci == 7:
    #     return get_phase(ux, -np.flip(uy))
    # elif ci == 8:
    #     return get_phase(np.flip(ux), np.flip(uy))
    # elif ci == 9:
    #     return get_phase(-np.flip(ux), -np.flip(uy))

def trend_circ_shift(phases, amplitudes, plength, lookback=5, offset=0, verbose=False):
    phase_out = np.zeros_like(phases)
    amp_out   = np.zeros_like(amplitudes)

    phase_out[:offset] = phases[:offset]
    amp_out[:offset] = amplitudes[:offset]

    ux_max = 0
    for i in range(offset , phases.shape[0]):
        real_size = plength[i]
        valid_arr = phases[i, :real_size]
        valid_amps = amplitudes[i, :real_size]
        ux, uy = get_ux_uy(valid_arr, valid_amps)
        ux_max = max(ux_max, np.max(np.abs(ux)))

    for i in range(offset, phases.shape[0]):
        N = plength[i]

        phase = phases[i, :N]
        amplitude = amplitudes[i, :N]

        ux, uy = get_ux_uy(phase, amplitude)

        temp_prev = []
        votes = 0
        elegible = lookback
        change_votes = []
        for j in range(1, lookback+1):
            if i - j < 0:
                elegible -= 1
                continue

            prev_phase = phase_out[i - j, :plength[i - j]]
            prev_amp = amp_out[i - j, :plength[i - j]]
            prev_phase = phase_correction(np.array([prev_phase]), np.array([plength[i - j]]))[0]
            prev_ux, prev_uy = get_ux_uy(prev_phase, prev_amp)
            prev_ux = matlab_spline_interp1(prev_ux, N)
            prev_uy = matlab_spline_interp1(prev_uy, N)

            if np.max(np.abs(prev_ux)) < ux_max * 0.05:
                elegible -= 1
                continue

            no_transform_cost = np.sum(np.abs((ux + 1j*uy) - (prev_ux + 1j*prev_uy))**2)

            #shifts = [round(N / 4), round(N / 2), round(3 * N / 4), N]
            shifts = np.arange(0, N, round(N/4))
            temp_shifts = []
            for shift in shifts:
                shifted_phase = np.roll(phase, shift)
                shifted_amp = np.roll(amplitude, shift)

                corrected_phase = phase_correction(np.array([shifted_phase]), np.array([N]))[0]
                shifted_ux, shifted_uy = get_ux_uy(corrected_phase, shifted_amp)

                cost, ci = find_best_ci(shifted_ux, shifted_uy, prev_ux, prev_uy)
                temp_shifts.append((cost, ci, shift))
            temp_shifts.sort(key=lambda x: x[0])  # sort by cost
            best_cost, best_ci, best_shift = temp_shifts[0]
            if best_cost < no_transform_cost:
                votes += 1
                temp_prev.append((best_cost, best_ci, best_shift))
                change_votes.append(1)
            else:
                change_votes.append(0)
        
        if temp_prev and votes > elegible/2:
            temp_prev.sort(key=lambda x: x[0])  # sort by cost
            winner = 0
            best_ci = temp_prev[winner][1]
            best_shift = temp_prev[winner][2]
            phase_out[i, :N] = np.roll(apply_ci(ux, uy, best_ci), best_shift)
            amp_out[i, :N] = np.roll(get_amplitude(ux, uy), best_shift)
            if verbose:
                names = ['Ca', 'Cb', 'Cd', 'Ce']
                print(f"Pulse {i:3d}: shift={best_shift:4d}  "
                      f"transform={names[best_ci]}  winner={winner}  "
                      f"votes={votes}/{len(change_votes)}")
        else:
            phase_out[i, :N] = phase
            amp_out[i, :N] = amplitude
            
    return phase_out, amp_out


def full_cleanup_360(phases, amps):
    plength = np.count_nonzero(phases, axis=1)

    phases_shifted, amps_shifted = symmetrize_ur360(phases, amps, plength)

    phases_ux_trended = trend_ux(phases_shifted, amps_shifted, plength)

    phases_uy_trended = trend_uy(phases_ux_trended, amps_shifted, plength)

    phases_corrected = phase_correction(phases_uy_trended, plength)

    phases_ux_trended_2 = trend_ux(phases_corrected, amps_shifted, plength)

    phases_circ_trended, amps_circ_trended = trend_circ_shift(phases_ux_trended_2, amps_shifted, plength, lookback=1, verbose=False)

    phases_corrected_2 = phase_correction(phases_circ_trended, plength)

    phases_ux_trended_3 = trend_ux(phases_corrected_2, amps_shifted, plength)

    return phases_ux_trended_3, amps_circ_trended

def matlab_spline_interp1(y, N_new):
    """
    Mimic MATLAB: interp1(1:prior_N, y, linspace(1, prior_N, N_new), 'spline')
    using a cubic spline (not-a-knot).
    """
    prior_N = len(y)
    x = np.arange(1, prior_N + 1, dtype=float)
    x_new = np.linspace(1.0, float(prior_N), int(N_new))

    cs = interp1d(x, y, kind='cubic', fill_value="extrapolate")
    return cs(x_new)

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

def get_ux_uy(phase,amp):
    """ Calculate the x and y components of a vector
    args:   amp: np.array of amplitude of the vector
            phase: np.array of phase of the vector"""
    
    # phase must be in rad
    ux = amp*np.cos(phase)
    uy = amp*np.sin(phase)
    return ux, uy

def trend_time_reversal(arr, amps, plength, lookback=5):
    arr_out = np.zeros_like(arr)

    for i in range(arr.shape[0]):
        out = np.zeros_like(arr[i])
        real_size = plength[i]
        ux, uy = get_ux_uy(arr[i, :real_size], amps[i, :real_size])

        phase1 = get_phase(ux, uy)                        # original
        phase2 = get_phase(np.flip(ux), np.flip(uy))      # time reversed

        eligible = lookback
        vote = 0
        for j in range(1, lookback + 1):
            if i - j < 0:
                eligible -= 1
                continue
            prev_ux, prev_uy = get_ux_uy(arr_out[i-j, :plength[i-j]], amps[i-j, :plength[i-j]])
            prev_ux = matlab_spline_interp1(prev_ux, real_size)
            prev_uy = matlab_spline_interp1(prev_uy, real_size)
            diff1 = np.sum(np.abs((ux          + 1j*uy)          - (prev_ux + 1j*prev_uy))**2)
            diff2 = np.sum(np.abs((np.flip(ux) + 1j*np.flip(uy)) - (prev_ux + 1j*prev_uy))**2)
            if diff1 > diff2:
                vote += 1

        out[:real_size] = phase2 if vote > eligible / 2 else phase1
        arr_out[i] = out

    return arr_out

def trend_uy_simple(arr, amps, plength, lookback=1):
    arr_out = np.zeros_like(arr)

    for i in range(arr.shape[0]):
        out = np.zeros_like(arr[i])
        real_size = plength[i]
        ux, uy = get_ux_uy(arr[i, :real_size], amps[i, :real_size])

        phase1 = get_phase(ux,  uy)   # original
        phase2 = get_phase(-ux, uy)   # uy flipped

        eligible = lookback
        vote = 0
        for j in range(1, lookback + 1):
            if i - j < 0:
                eligible -= 1
                continue
            prev_ux, prev_uy = get_ux_uy(arr_out[i-j, :plength[i-j]], amps[i-j, :plength[i-j]])
            prev_ux = matlab_spline_interp1(prev_ux, real_size)
            prev_uy = matlab_spline_interp1(prev_uy, real_size)
            diff1 = np.sum(np.abs((ux + 1j*uy)  - (prev_ux + 1j*prev_uy))**2)
            diff2 = np.sum(np.abs((-ux + 1j*uy)  - (prev_ux + 1j*prev_uy))**2)
            if diff1 > diff2:
                vote += 1

        out[:real_size] = phase2 if vote > eligible / 2 else phase1
        arr_out[i] = out

    return arr_out

def full_cleanup_135(phases, amps, only_tr = False, lookback=1):
    plength = np.count_nonzero(phases, axis=1)

    phases_tr_trended = trend_time_reversal(phases, amps, plength, lookback=lookback)
    if only_tr:
         return phases_tr_trended, amps
    phases_uy_trended = trend_uy_simple(phases_tr_trended, amps, plength, lookback=lookback)

    return phases_uy_trended, amps