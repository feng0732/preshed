"""Count occurrences of uint64-valued keys."""
from __future__ import division
cimport cython
from libc.math cimport log, exp, sqrt, fabs


cdef class PreshCounter:
    def __init__(self, initial_size=8):
        assert initial_size != 0
        assert initial_size & (initial_size - 1) == 0
        self.mem = Pool()
        self.c_map = <MapStruct*>self.mem.alloc(1, sizeof(MapStruct))
        map_init(self.mem, self.c_map, initial_size)
        self.smoother = None
        self.total = 0

    property length:
        def __get__(self):
            return self.c_map.length

    def __len__(self):
        return self.c_map.length

    def __iter__(self):
        cdef int i = 0
        cdef key_t key
        cdef void* value
        while map_iter(self.c_map, &i, &key, &value):
            # Counts are signed: casting to size_t turned negatives into huge values
            yield key, <count_t>value

    def __getitem__(self, object key_obj):
        # See PreshMap.__getitem__: typed keys would go through Py_ssize_t
        cdef key_t key = key_obj
        return <count_t>map_get(self.c_map, key)

    cpdef int inc(self, key_t key, count_t inc) except -1:
        cdef count_t c = <count_t>map_get(self.c_map, key)
        c += inc
        map_set(self.mem, self.c_map, key, <void*>c)
        self.total += inc
        return c

    def prob(self, key_t key):
        cdef GaleSmoother smoother
        cdef void* value = map_get(self.c_map, key)
        if self.smoother is not None:
            smoother = self.smoother
            r_star = self.smoother(<count_t>value)
            return r_star / self.smoother.total
        elif value == NULL:
            return 0
        else:
            return <count_t>value / self.total

    def smooth(self):
        self.smoother = GaleSmoother(self)


cdef class GaleSmoother:
    """Simple Good-Turing smoothing (Gale and Sampson's method).

    N_r is the number of types observed exactly r times. The smoothed
    count of a type observed r times is

        r* = (r + 1) * N_{r+1} / N_r          (empirical Turing estimate)

    for the low counts, replaced by a log-linear fit N_r = a * r**b once the
    two agree. The total probability mass reserved for unseen events is
    exactly the singleton proportion N_1 / N: each unseen type gets
    r*(0) = N_1 / N_0, where N_0 is an extrapolation of the number of
    unseen types.

    The log-linear switch perturbs the Good-Turing identity
    sum(r* N_r, r >= 1) = N - N_1, so the observed-count estimates are
    uniformly rescaled to restore it: with normalizer N, the unseen mass
    N_1 / N and the observed mass (N - N_1) / N then add up to exactly 1.
    """
    cdef Pool mem
    cdef count_t* sorted_r
    cdef count_t* Nr
    cdef int n_counts
    cdef double gradient
    cdef double intercept
    cdef readonly count_t cutoff
    cdef count_t Nr0
    cdef count_t N1
    cdef double scale
    cdef readonly double total

    def __init__(self, PreshCounter counts):
        cdef PreshCounter count_counts = PreshCounter()
        cdef int n_counts = 0
        cdef int i
        cdef count_t r
        cdef double N = 0.0
        cdef double seen_mass
        for _, count in counts:
            # Only positive counts define frequency-of-frequency bins.
            if count > 0:
                count_counts.inc(count, 1)
                N += count
        # If we have no items seen 1 or 2 times, this doesn't work. But, this
        # won't be true in real data...
        assert count_counts[1] != 0 and count_counts[2] != 0, \
            "Cannot smooth your weird data"
        self.N1 = count_counts[1]
        # Extrapolate N_0, the number of unseen types, from N_1 and N_2.
        self.Nr0 = 2 * self.N1 - count_counts[2]
        if self.Nr0 <= 0:
            # The linear extrapolation can go non-positive on very sparse
            # bins; fall back to N_1 so the unseen per-type probability
            # stays finite and positive. The unseen *mass* is N_1 either way.
            self.Nr0 = self.N1
        self.mem = Pool()

        cdef double mb0 = 0.0
        cdef double mb1 = 0.0

        for _ in count_counts:
            n_counts += 1
        self.n_counts = n_counts
        self.sorted_r = <count_t*>self.mem.alloc(n_counts, sizeof(count_t))
        self.Nr = <count_t*>self.mem.alloc(n_counts, sizeof(count_t))
        # Sorting the bins makes every downstream computation independent of
        # the hash-map (and hence insertion) order.
        for i, (r, count_count) in enumerate(sorted(count_counts)):
            self.sorted_r[i] = r
            self.Nr[i] = count_count

        _fit_loglinear_model(&mb0, &mb1, self.sorted_r, self.Nr, n_counts)

        self.cutoff = _find_when_to_switch(self.sorted_r, self.Nr, mb0,
                                           mb1, n_counts)
        self.gradient = mb0
        self.intercept = mb1

        # Mass carried by the raw SGT smoothed counts of observed types.
        # Summed over the sorted bins so the result is deterministic.
        seen_mass = 0.0
        for i in range(n_counts):
            seen_mass += self._raw_rstar(self.sorted_r[i]) * \
                <double>self.Nr[i]
        # Rescale the observed estimates so their total is exactly N - N_1,
        # restoring the Good-Turing identity broken by the log-linear switch.
        # The unseen mass N_1 is untouched.
        if seen_mass > 0.0:
            self.scale = (N - <double>self.N1) / seen_mass
        else:
            self.scale = 1.0
        if self.scale != self.scale or self.scale < 0.0:
            self.scale = 1.0
        # Normalizer: the original sample size, making the unseen total
        # probability exactly N_1 / N and the grand total exactly 1.
        self.total = N

    def __call__(self, count_t r):
        if r == 0:
            # Smoothed count of an unseen type: N_1 / N_0. Its probability
            # is r*(0) / N, and over all N_0 unseen types the mass is N_1/N.
            return <double>self.N1 / <double>self.Nr0
        return self.scale * self._raw_rstar(r)

    cdef double _raw_rstar(self, count_t r) noexcept:
        cdef int idx
        cdef int idx1
        cdef double estimate
        if r >= self.cutoff:
            return gale_estimate_of_r(<double>r, self.gradient)
        # Below the cutoff the empirical Turing estimate is used. It needs
        # both N_r and N_{r+1}; if either bin is missing (a sparse gap), or
        # the result would not be finite and non-negative, use the fitted
        # line instead so sparse bins still get a usable probability.
        idx = _index_of(self.sorted_r, self.n_counts, r)
        idx1 = _index_of(self.sorted_r, self.n_counts, r + 1)
        if idx < 0 or idx1 < 0:
            return gale_estimate_of_r(<double>r, self.gradient)
        estimate = turing_estimate_of_r(<double>r, <double>self.Nr[idx],
                                        <double>self.Nr[idx1])
        if estimate != estimate or estimate < 0.0:
            return gale_estimate_of_r(<double>r, self.gradient)
        return estimate

    def count_count(self, count_t r):
        cdef int idx
        if r == 0:
            return self.Nr0
        idx = _index_of(self.sorted_r, self.n_counts, r)
        if idx < 0:
            return 0
        return self.Nr[idx]


@cython.cdivision(True)
cdef double turing_estimate_of_r(double r, double Nr, double Nr1) except -1:
    return ((r + 1) * Nr1) / Nr


@cython.cdivision(True)
cdef double gale_estimate_of_r(double r, double gradient) except -1:
    # N_r = a * r**b  =>  N_{r+1} / N_r = ((r+1) / r)**b, so
    # r* = (r + 1) * ((r+1) / r)**b.
    return (r + 1.0) * ((r + 1.0) / r) ** gradient


@cython.cdivision(True)
cdef int _index_of(count_t* sorted_r, int length, count_t r) except -2:
    """Binary search for r in a sorted array; return -1 when absent."""
    cdef int lo = 0
    cdef int hi = length - 1
    cdef int mid
    while lo <= hi:
        mid = (lo + hi) // 2
        if sorted_r[mid] == r:
            return mid
        elif sorted_r[mid] < r:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1


@cython.cdivision(True)
cdef void _fit_loglinear_model(double* gradient_out, double* intercept_out,
                               count_t* sorted_r, count_t* Nr,
                               int length) except *:
    cdef double x_mean = 0.0
    cdef double y_mean = 0.0

    cdef Pool mem = Pool()
    x = <double*>mem.alloc(length, sizeof(double))
    y = <double*>mem.alloc(length, sizeof(double))

    cdef int i
    for i in range(length):
        r = sorted_r[i]
        x[i] = log(<double>r)
        y[i] = log(<double>_get_zr(i, sorted_r, Nr[i], length))
        x_mean += x[i]
        y_mean += y[i]

    x_mean /= length
    y_mean /= length

    cdef double ss_xy = 0.0
    cdef double ss_xx = 0.0

    for i in range(length):
        x_dist = x[i] - x_mean
        y_dist = y[i] - y_mean
        # SS_xy = sum the product of the distances from the mean
        ss_xy += x_dist * y_dist
        # SS_xx = sum the squares of the x distance
        ss_xx  += x_dist * x_dist
    # Gradient
    gradient_out[0]  = ss_xy / ss_xx
    # Intercept
    intercept_out[0] = y_mean - gradient_out[0] * x_mean


@cython.cdivision(True)
cdef double _get_zr(int j, count_t* sorted_r, count_t Nr_j, int n_counts) except -1:
    cdef double r_i = sorted_r[j-1] if j >= 1 else 0
    cdef double r_j = sorted_r[j]
    cdef double r_k = sorted_r[j+1] if (j+1) < n_counts else (2 * r_j - r_i)
    return 2 * Nr_j / (r_k - r_i)


@cython.cdivision(True)
cdef double _variance(double r, double Nr, double Nr1) noexcept nogil:
    return 1.96 * sqrt((r+1)**2 * (Nr1 / Nr**2) * (1.0 + (Nr1 / Nr)))


@cython.cdivision(True)
cdef count_t _find_when_to_switch(count_t* sorted_r, count_t* Nr, double m,
                                  double b, int length) except -1:
    """Return the first count r from which the fitted (Gale) estimate is used.

    The empirical Turing estimate at r needs N_{r+1}, so at the first gap in
    the observed counts (or at the largest observed count) the fitted line
    takes over. Before that, switch as soon as the two estimates agree within
    the Turing estimate's 1.96 standard-error band.
    """
    cdef int i
    cdef count_t r
    for i in range(length):
        r = sorted_r[i]
        if i + 1 >= length or sorted_r[i+1] != r + 1:
            return r
        g_r = gale_estimate_of_r(<double>r, m)
        t_r = turing_estimate_of_r(<double>r, <double>Nr[i], <double>Nr[i+1])
        if fabs(t_r - g_r) <= _variance(<double>r, <double>Nr[i],
                                        <double>Nr[i+1]):
            return r
    return sorted_r[length - 1]
