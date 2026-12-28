// Portable zero-dependency C++17 zero-GIL Python/NumPy extension for OpenFlywheel:
//   1. urdf_fk_batch: Precompiled topological URDF forward kinematics (batch & single, GIL-free)
//   2. solve_dls_ik_batch: Analytical geometric-Jacobian Damped Least Squares / LM bounded IK (GIL-free)
//   3. bvh_build / bvh_query / points_to_triangles_dist: AABB-BVH exact closest point & signed distance (GIL-free)

#define PY_SSIZE_T_CLEAN
#include <Python.h>

#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <numpy/arrayobject.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <thread>
#include <vector>

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kRadToDeg = 180.0 / kPi;

struct PyArrayGuard {
    PyArrayObject* ptr = nullptr;
    PyArrayGuard() = default;
    explicit PyArrayGuard(PyObject* obj) : ptr(reinterpret_cast<PyArrayObject*>(obj)) {}
    ~PyArrayGuard() { Py_XDECREF(ptr); }
    PyArrayGuard(const PyArrayGuard&) = delete;
    PyArrayGuard& operator=(const PyArrayGuard&) = delete;
    PyArrayGuard(PyArrayGuard&& o) noexcept : ptr(o.ptr) { o.ptr = nullptr; }
    PyArrayGuard& operator=(PyArrayGuard&& o) noexcept {
        if (this != &o) {
            Py_XDECREF(ptr);
            ptr = o.ptr;
            o.ptr = nullptr;
        }
        return *this;
    }
    explicit operator bool() const { return ptr != nullptr; }
    PyArrayObject* get() const { return ptr; }
    PyObject* release() {
        PyObject* out = reinterpret_cast<PyObject*>(ptr);
        ptr = nullptr;
        return out;
    }
};

struct Vec3 {
    double x, y, z;
};

inline Vec3 operator+(const Vec3& a, const Vec3& b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline Vec3 operator-(const Vec3& a, const Vec3& b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline Vec3 operator*(const Vec3& a, double s) { return {a.x * s, a.y * s, a.z * s}; }
inline double dot3(const Vec3& a, const Vec3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3 cross3(const Vec3& a, const Vec3& b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline double norm3(const Vec3& a) { return std::sqrt(dot3(a, a)); }

// Row-major 4x4 homogeneous transform multiply: C = A * B
inline void mat4_mul(const double* A, const double* B, double* C) {
    for (int i = 0; i < 4; ++i) {
        const double a0 = A[i * 4 + 0];
        const double a1 = A[i * 4 + 1];
        const double a2 = A[i * 4 + 2];
        const double a3 = A[i * 4 + 3];
        C[i * 4 + 0] = a0 * B[0] + a1 * B[4] + a2 * B[8] + a3 * B[12];
        C[i * 4 + 1] = a0 * B[1] + a1 * B[5] + a2 * B[9] + a3 * B[13];
        C[i * 4 + 2] = a0 * B[2] + a1 * B[6] + a2 * B[10] + a3 * B[14];
        C[i * 4 + 3] = a0 * B[3] + a1 * B[7] + a2 * B[11] + a3 * B[15];
    }
}

inline void mat4_identity(double* M) {
    for (int i = 0; i < 16; ++i) M[i] = 0.0;
    M[0] = M[5] = M[10] = M[15] = 1.0;
}

// Multiply 4x4 transform T by a pure rotation (axis, angle) on the right: out = T * Rot(axis, angle)
inline void mat4_mul_rot_right(const double* T, const double* axis, double angle, double* out) {
    const double ax = axis[0], ay = axis[1], az = axis[2];
    const double n2 = ax * ax + ay * ay + az * az;
    if (n2 <= 0.0 || angle == 0.0) {
        std::copy(T, T + 16, out);
        return;
    }
    const double inv_n = 1.0 / std::sqrt(n2);
    const double x = ax * inv_n, y = ay * inv_n, z = az * inv_n;
    const double s = std::sin(angle);
    const double c = std::cos(angle);
    const double omc = 1.0 - c;

    // Rodrigues rotation matrix R (3x3)
    const double r00 = c + x * x * omc;
    const double r01 = x * y * omc - z * s;
    const double r02 = x * z * omc + y * s;
    const double r10 = y * x * omc + z * s;
    const double r11 = c + y * y * omc;
    const double r12 = y * z * omc - x * s;
    const double r20 = z * x * omc - y * s;
    const double r21 = z * y * omc + x * s;
    const double r22 = c + z * z * omc;

    for (int i = 0; i < 3; ++i) {
        const double t0 = T[i * 4 + 0];
        const double t1 = T[i * 4 + 1];
        const double t2 = T[i * 4 + 2];
        out[i * 4 + 0] = t0 * r00 + t1 * r10 + t2 * r20;
        out[i * 4 + 1] = t0 * r01 + t1 * r11 + t2 * r21;
        out[i * 4 + 2] = t0 * r02 + t1 * r12 + t2 * r22;
        out[i * 4 + 3] = T[i * 4 + 3];
    }
    out[12] = 0.0;
    out[13] = 0.0;
    out[14] = 0.0;
    out[15] = 1.0;
}

// Multiply 4x4 transform T by a pure translation (axis * disp) on the right
inline void mat4_mul_trans_right(const double* T, const double* axis, double disp, double* out) {
    std::copy(T, T + 16, out);
    const double dx = axis[0] * disp;
    const double dy = axis[1] * disp;
    const double dz = axis[2] * disp;
    out[3]  += T[0] * dx + T[1] * dy + T[2] * dz;
    out[7]  += T[4] * dx + T[5] * dy + T[6] * dz;
    out[11] += T[8] * dx + T[9] * dy + T[10] * dz;
}

// Exact SO(3) logarithm: rotation vector of R (3x3 row-major)
inline Vec3 so3_log(const double* R) {
    const double tr = R[0] + R[4] + R[8];
    double cos_th = 0.5 * (tr - 1.0);
    if (cos_th > 1.0) cos_th = 1.0;
    if (cos_th < -1.0) cos_th = -1.0;
    const double theta = std::acos(cos_th);
    if (theta < 1e-7) {
        // First-order Taylor: R - R^T = 2 * [w]_x * (1 - theta^2 / 6)
        const double scale = 0.5 * (1.0 + theta * theta / 6.0);
        return {
            (R[7] - R[5]) * scale,
            (R[2] - R[6]) * scale,
            (R[3] - R[1]) * scale,
        };
    }
    if (kPi - theta < 1e-4) {
        // Near pi: extract unit axis from largest diagonal of (R + I)/2
        double ax = std::sqrt(std::max(0.0, 0.5 * (R[0] + 1.0)));
        double ay = std::sqrt(std::max(0.0, 0.5 * (R[4] + 1.0)));
        double az = std::sqrt(std::max(0.0, 0.5 * (R[8] + 1.0)));
        if (ax >= ay && ax >= az) {
            if (ax > 1e-12) {
                ay = 0.5 * (R[1] + R[3]) / ax;
                az = 0.5 * (R[2] + R[6]) / ax;
            }
        } else if (ay >= ax && ay >= az) {
            if (ay > 1e-12) {
                ax = 0.5 * (R[1] + R[3]) / ay;
                az = 0.5 * (R[5] + R[7]) / ay;
            }
        } else {
            if (az > 1e-12) {
                ax = 0.5 * (R[2] + R[6]) / az;
                ay = 0.5 * (R[5] + R[7]) / az;
            }
        }
        // Align sign with skew part where reliable
        const double sx = R[7] - R[5];
        const double sy = R[2] - R[6];
        const double sz = R[3] - R[1];
        if (ax * sx + ay * sy + az * sz < 0.0) {
            ax = -ax;
            ay = -ay;
            az = -az;
        }
        const double n = std::sqrt(ax * ax + ay * ay + az * az);
        if (n > 1e-12) {
            const double sc = theta / n;
            return {ax * sc, ay * sc, az * sc};
        }
        return {0.0, 0.0, 0.0};
    }
    const double scale = theta / (2.0 * std::sin(theta));
    return {
        (R[7] - R[5]) * scale,
        (R[2] - R[6]) * scale,
        (R[3] - R[1]) * scale,
    };
}

// Small dense linear system solver A x = b (n <= 16) via Gaussian elimination with partial pivoting
inline bool solve_linear(int n, double* A, double* b, double* x) {
    for (int col = 0; col < n; ++col) {
        int piv = col;
        double max_val = std::abs(A[col * n + col]);
        for (int r = col + 1; r < n; ++r) {
            double v = std::abs(A[r * n + col]);
            if (v > max_val) {
                max_val = v;
                piv = r;
            }
        }
        if (max_val < 1e-15) {
            for (int i = 0; i < n; ++i) x[i] = 0.0;
            return false;
        }
        if (piv != col) {
            for (int j = col; j < n; ++j) {
                std::swap(A[col * n + j], A[piv * n + j]);
            }
            std::swap(b[col], b[piv]);
        }
        const double diag = A[col * n + col];
        for (int r = col + 1; r < n; ++r) {
            const double factor = A[r * n + col] / diag;
            A[r * n + col] = 0.0;
            for (int j = col + 1; j < n; ++j) {
                A[r * n + j] -= factor * A[col * n + j];
            }
            b[r] -= factor * b[col];
        }
    }
    for (int r = n - 1; r >= 0; --r) {
        double sum = b[r];
        for (int j = r + 1; j < n; ++j) {
            sum -= A[r * n + j] * x[j];
        }
        x[r] = sum / A[r * n + r];
    }
    return true;
}

template <typename Fn>
inline void parallel_for_range(int64_t total, int64_t min_parallel, Fn&& fn) {
    if (total <= 0) return;
    unsigned hw = std::thread::hardware_concurrency();
    if (hw == 0) hw = 4;
    if (total < min_parallel || hw <= 1) {
        fn(0, total);
        return;
    }
    int64_t n_threads = std::min<int64_t>(hw, std::max<int64_t>(1, total / std::max<int64_t>(1, min_parallel / 2)));
    if (n_threads <= 1) {
        fn(0, total);
        return;
    }
    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(n_threads - 1));
    const int64_t chunk = (total + n_threads - 1) / n_threads;
    for (int64_t t = 1; t < n_threads; ++t) {
        const int64_t s = t * chunk;
        const int64_t e = std::min(total, s + chunk);
        if (s < e) {
            workers.emplace_back([s, e, &fn]() { fn(s, e); });
        }
    }
    fn(0, std::min(total, chunk));
    for (auto& w : workers) w.join();
}

// ============================================================================
// 1. Precompiled URDF Batch Forward Kinematics
// ============================================================================

PyObject* py_urdf_fk_batch(PyObject* /*self*/, PyObject* args) {
    PyObject *parents_obj, *origins_obj, *axes_obj, *jtypes_obj, *qsrc_obj, *qmul_obj, *qoff_obj, *qbatch_obj;
    PyObject* troot_obj = Py_None;
    if (!PyArg_ParseTuple(
            args, "OOOOOOOO|O",
            &parents_obj, &origins_obj, &axes_obj, &jtypes_obj,
            &qsrc_obj, &qmul_obj, &qoff_obj, &qbatch_obj, &troot_obj)) {
        return nullptr;
    }

    PyArrayGuard parents(PyArray_FROM_OTF(parents_obj, NPY_INT32, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED));
    PyArrayGuard origins(PyArray_FROM_OTF(origins_obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED));
    PyArrayGuard axes(PyArray_FROM_OTF(axes_obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED));
    PyArrayGuard jtypes(PyArray_FROM_OTF(jtypes_obj, NPY_INT32, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED));
    PyArrayGuard qsrc(PyArray_FROM_OTF(qsrc_obj, NPY_INT32, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED));
    PyArrayGuard qmul(PyArray_FROM_OTF(qmul_obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED));
    PyArrayGuard qoff(PyArray_FROM_OTF(qoff_obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED));
    PyArrayGuard qbatch(PyArray_FROM_OTF(qbatch_obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED));

    if (!parents || !origins || !axes || !jtypes || !qsrc || !qmul || !qoff || !qbatch) {
        return nullptr;
    }

    if (PyArray_NDIM(parents.get()) != 1 || PyArray_NDIM(origins.get()) != 3 ||
        PyArray_NDIM(axes.get()) != 2 || PyArray_NDIM(jtypes.get()) != 1 ||
        PyArray_NDIM(qsrc.get()) != 1 || PyArray_NDIM(qmul.get()) != 1 ||
        PyArray_NDIM(qoff.get()) != 1 || PyArray_NDIM(qbatch.get()) != 2) {
        PyErr_SetString(PyExc_ValueError, "Invalid array dimensions for urdf_fk_batch");
        return nullptr;
    }

    const int64_t L = PyArray_DIM(parents.get(), 0);
    const int64_t B = PyArray_DIM(qbatch.get(), 0);
    const int64_t Q = PyArray_DIM(qbatch.get(), 1);

    if (L <= 0 ||
        PyArray_DIM(origins.get(), 0) != L || PyArray_DIM(origins.get(), 1) != 4 || PyArray_DIM(origins.get(), 2) != 4 ||
        PyArray_DIM(axes.get(), 0) != L || PyArray_DIM(axes.get(), 1) != 3 ||
        PyArray_DIM(jtypes.get(), 0) != L || PyArray_DIM(qsrc.get(), 0) != L ||
        PyArray_DIM(qmul.get(), 0) != L || PyArray_DIM(qoff.get(), 0) != L) {
        PyErr_SetString(PyExc_ValueError, "Mismatched shapes for urdf_fk_batch");
        return nullptr;
    }

    const int32_t* p_parents = static_cast<const int32_t*>(PyArray_DATA(parents.get()));
    const double* p_origins = static_cast<const double*>(PyArray_DATA(origins.get()));
    const double* p_axes = static_cast<const double*>(PyArray_DATA(axes.get()));
    const int32_t* p_jtypes = static_cast<const int32_t*>(PyArray_DATA(jtypes.get()));
    const int32_t* p_qsrc = static_cast<const int32_t*>(PyArray_DATA(qsrc.get()));
    const double* p_qmul = static_cast<const double*>(PyArray_DATA(qmul.get()));
    const double* p_qoff = static_cast<const double*>(PyArray_DATA(qoff.get()));
    const double* p_qbatch = static_cast<const double*>(PyArray_DATA(qbatch.get()));

    // Validate topological invariants before releasing GIL
    for (int64_t i = 0; i < L; ++i) {
        if (i == 0) {
            if (p_parents[0] != -1) {
                PyErr_SetString(PyExc_ValueError, "parents[0] must be -1 (root)");
                return nullptr;
            }
        } else {
            if (p_parents[i] < 0 || p_parents[i] >= i) {
                PyErr_SetString(PyExc_ValueError, "parents must be topologically sorted (0 <= parents[i] < i)");
                return nullptr;
            }
        }
        if (p_qsrc[i] < -1 || p_qsrc[i] >= Q) {
            PyErr_SetString(PyExc_ValueError, "q_src index out of bounds for q_batch");
            return nullptr;
        }
    }

    double root_mat[16];
    mat4_identity(root_mat);
    bool has_batch_root = false;
    PyArrayGuard troot;
    if (troot_obj != Py_None) {
        troot = PyArrayGuard(PyArray_FROM_OTF(troot_obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED));
        if (!troot) return nullptr;
        if (PyArray_NDIM(troot.get()) == 2 && PyArray_DIM(troot.get(), 0) == 4 && PyArray_DIM(troot.get(), 1) == 4) {
            const double* rdata = static_cast<const double*>(PyArray_DATA(troot.get()));
            std::copy(rdata, rdata + 16, root_mat);
        } else if (PyArray_NDIM(troot.get()) == 3 && PyArray_DIM(troot.get(), 0) == B &&
                   PyArray_DIM(troot.get(), 1) == 4 && PyArray_DIM(troot.get(), 2) == 4) {
            has_batch_root = true;
        } else {
            PyErr_SetString(PyExc_ValueError, "t_root must have shape (4, 4) or (B, 4, 4)");
            return nullptr;
        }
    }
    const double* p_troot = has_batch_root ? static_cast<const double*>(PyArray_DATA(troot.get())) : nullptr;

    npy_intp out_dims[4] = {B, L, 4, 4};
    PyArrayGuard out(PyArray_EMPTY(4, out_dims, NPY_DOUBLE, 0));
    if (!out) return nullptr;
    double* p_out = static_cast<double*>(PyArray_DATA(out.get()));

    Py_BEGIN_ALLOW_THREADS
    parallel_for_range(B, 8, [&](int64_t b0, int64_t b1) {
        double tmp[16];
        for (int64_t b = b0; b < b1; ++b) {
            const double* qb = p_qbatch + b * Q;
            double* base_out = p_out + b * L * 16;
            const double* r0 = has_batch_root ? (p_troot + b * 16) : root_mat;
            std::copy(r0, r0 + 16, base_out);
            for (int64_t i = 1; i < L; ++i) {
                const double* parent_t = base_out + static_cast<int64_t>(p_parents[i]) * 16;
                const double* origin_t = p_origins + i * 16;
                double* dst = base_out + i * 16;
                const int32_t jt = p_jtypes[i];
                if (jt == 0) {
                    mat4_mul(parent_t, origin_t, dst);
                } else {
                    mat4_mul(parent_t, origin_t, tmp);
                    const int32_t src = p_qsrc[i];
                    const double qval = (src >= 0 ? qb[src] * p_qmul[i] : 0.0) + p_qoff[i];
                    const double* ax = p_axes + i * 3;
                    if (jt == 1) {
                        mat4_mul_rot_right(tmp, ax, qval, dst);
                    } else {
                        mat4_mul_trans_right(tmp, ax, qval, dst);
                    }
                }
            }
        }
    });
    Py_END_ALLOW_THREADS

    return out.release();
}

// ============================================================================
// 2. Analytical Geometric-Jacobian Batch DLS / LM Bounded IK Solver
// ============================================================================

PyObject* py_solve_dls_ik_batch(PyObject* /*self*/, PyObject* args) {
    PyObject *origins_obj, *axes_obj, *seg_q_idx_obj, *fixed_angles_obj;
    PyObject *qlo_obj, *qhi_obj, *tbase_obj, *tpos_obj, *trot_obj, *qseeds_obj, *reach_obj;
    int pos_only = 0;
    int max_iters = 200;
    double rot_weight = 0.3;
    double damping = 0.01;
    double step_limit = 0.2;
    double pos_tol = 2e-4;
    double rot_tol = 2e-3;
    double reg_weight = 0.0;

    if (!PyArg_ParseTuple(
            args, "OOOOOOOOOOO|iiddddddd",
            &origins_obj, &axes_obj, &seg_q_idx_obj, &fixed_angles_obj,
            &qlo_obj, &qhi_obj, &tbase_obj, &tpos_obj, &trot_obj, &qseeds_obj, &reach_obj,
            &pos_only, &max_iters, &rot_weight, &damping, &step_limit, &pos_tol, &rot_tol, &reg_weight)) {
        return nullptr;
    }

    PyArrayGuard origins(PyArray_FROM_OTF(origins_obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED));
    PyArrayGuard axes(PyArray_FROM_OTF(axes_obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED));
    PyArrayGuard seg_q_idx(PyArray_FROM_OTF(seg_q_idx_obj, NPY_INT32, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED));
    PyArrayGuard fixed_angles(PyArray_FROM_OTF(fixed_angles_obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED));
    PyArrayGuard qlo(PyArray_FROM_OTF(qlo_obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED));
    PyArrayGuard qhi(PyArray_FROM_OTF(qhi_obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED));
    PyArrayGuard tbase(PyArray_FROM_OTF(tbase_obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED));
    PyArrayGuard tpos(PyArray_FROM_OTF(tpos_obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED));
    PyArrayGuard trot(PyArray_FROM_OTF(trot_obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED));
    PyArrayGuard qseeds(PyArray_FROM_OTF(qseeds_obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED));
    PyArrayGuard reach(PyArray_FROM_OTF(reach_obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED));

    if (!origins || !axes || !seg_q_idx || !fixed_angles || !qlo || !qhi ||
        !tbase || !tpos || !trot || !qseeds || !reach) {
        return nullptr;
    }

    if (PyArray_NDIM(origins.get()) != 3 || PyArray_NDIM(axes.get()) != 2 ||
        PyArray_NDIM(seg_q_idx.get()) != 1 || PyArray_NDIM(fixed_angles.get()) != 1 ||
        PyArray_NDIM(qlo.get()) != 1 || PyArray_NDIM(qhi.get()) != 1 ||
        PyArray_NDIM(tpos.get()) != 2 || PyArray_NDIM(trot.get()) != 3 ||
        PyArray_NDIM(qseeds.get()) != 2 || PyArray_NDIM(reach.get()) != 1) {
        PyErr_SetString(PyExc_ValueError, "Invalid array dimensions for solve_dls_ik_batch");
        return nullptr;
    }

    const int64_t S = PyArray_DIM(origins.get(), 0);
    const int64_t D = PyArray_DIM(qlo.get(), 0);
    const int64_t B = PyArray_DIM(tpos.get(), 0);

    if (D <= 0 || D > 16 || S <= 0 ||
        PyArray_DIM(origins.get(), 1) != 4 || PyArray_DIM(origins.get(), 2) != 4 ||
        PyArray_DIM(axes.get(), 0) != S || PyArray_DIM(axes.get(), 1) != 3 ||
        PyArray_DIM(seg_q_idx.get(), 0) != S || PyArray_DIM(fixed_angles.get(), 0) != S ||
        PyArray_DIM(qhi.get(), 0) != D ||
        PyArray_DIM(tpos.get(), 1) != 3 ||
        PyArray_DIM(trot.get(), 0) != B || PyArray_DIM(trot.get(), 1) != 3 || PyArray_DIM(trot.get(), 2) != 3 ||
        PyArray_DIM(qseeds.get(), 0) != B || PyArray_DIM(qseeds.get(), 1) != D ||
        PyArray_DIM(reach.get(), 0) != 3) {
        PyErr_SetString(PyExc_ValueError, "Mismatched shapes (or D > 16) for solve_dls_ik_batch");
        return nullptr;
    }

    bool batch_base = false;
    if (PyArray_NDIM(tbase.get()) == 2 && PyArray_DIM(tbase.get(), 0) == 4 && PyArray_DIM(tbase.get(), 1) == 4) {
        batch_base = false;
    } else if (PyArray_NDIM(tbase.get()) == 3 && PyArray_DIM(tbase.get(), 0) == B &&
               PyArray_DIM(tbase.get(), 1) == 4 && PyArray_DIM(tbase.get(), 2) == 4) {
        batch_base = true;
    } else {
        PyErr_SetString(PyExc_ValueError, "t_base must have shape (4, 4) or (B, 4, 4)");
        return nullptr;
    }

    const double* p_origins = static_cast<const double*>(PyArray_DATA(origins.get()));
    const double* p_axes = static_cast<const double*>(PyArray_DATA(axes.get()));
    const int32_t* p_seg_q = static_cast<const int32_t*>(PyArray_DATA(seg_q_idx.get()));
    const double* p_fixed = static_cast<const double*>(PyArray_DATA(fixed_angles.get()));
    const double* p_qlo = static_cast<const double*>(PyArray_DATA(qlo.get()));
    const double* p_qhi = static_cast<const double*>(PyArray_DATA(qhi.get()));
    const double* p_tbase = static_cast<const double*>(PyArray_DATA(tbase.get()));
    const double* p_tpos = static_cast<const double*>(PyArray_DATA(tpos.get()));
    const double* p_trot = static_cast<const double*>(PyArray_DATA(trot.get()));
    const double* p_qseeds = static_cast<const double*>(PyArray_DATA(qseeds.get()));
    const double* p_reach = static_cast<const double*>(PyArray_DATA(reach.get()));

    for (int64_t s = 0; s < S; ++s) {
        if (p_seg_q[s] >= D || p_seg_q[s] < -2) {
            PyErr_SetString(PyExc_ValueError, "seg_q_idx out of valid range [-2, D-1]");
            return nullptr;
        }
    }

    npy_intp q_dims[2] = {B, D};
    npy_intp b_dims[1] = {B};
    PyArrayGuard out_q(PyArray_EMPTY(2, q_dims, NPY_DOUBLE, 0));
    PyArrayGuard out_perr(PyArray_EMPTY(1, b_dims, NPY_DOUBLE, 0));
    PyArrayGuard out_rerr(PyArray_EMPTY(1, b_dims, NPY_DOUBLE, 0));
    if (!out_q || !out_perr || !out_rerr) return nullptr;

    double* p_out_q = static_cast<double*>(PyArray_DATA(out_q.get()));
    double* p_out_perr = static_cast<double*>(PyArray_DATA(out_perr.get()));
    double* p_out_rerr = static_cast<double*>(PyArray_DATA(out_rerr.get()));

    const double rx = p_reach[0], ry = p_reach[1], rz = p_reach[2];
    const double lam2 = damping * damping;
    const double reg2 = reg_weight * reg_weight;
    const int m_rows = pos_only ? 3 : 6;
    const int d_int = static_cast<int>(D);

    Py_BEGIN_ALLOW_THREADS
    parallel_for_range(B, 4, [&](int64_t b0, int64_t b1) {
        double q[16], q0[16], dq[16];
        double t_cur[16], t_next[16];
        double j_orig[16][3] = {};
        double j_axis[16][3] = {};
        double J[6 * 16];
        double err[6];
        double A6[36], rhs6[6], y6[6];
        double AD[256], rhsD[16];

        for (int64_t b = b0; b < b1; ++b) {
            const double* tb = batch_base ? (p_tbase + b * 16) : p_tbase;
            const double* p_des = p_tpos + b * 3;
            const double* r_des = p_trot + b * 9;
            const double* seed = p_qseeds + b * D;

            for (int i = 0; i < d_int; ++i) {
                double v = std::min(p_qhi[i], std::max(p_qlo[i], seed[i]));
                q[i] = v;
                q0[i] = v;
            }

            double final_perr = 0.0;
            double final_rerr_rad = 0.0;
            double cur_lam = damping;

            auto eval_fk_err = [&](const double* q_in, double* t_out, double& gx, double& gy, double& gz,
                                   double& ex, double& ey, double& ez, Vec3& rv_out, bool record_jac) -> double {
                std::copy(tb, tb + 16, t_out);
                double t_next_loc[16];
                for (int64_t s = 0; s < S; ++s) {
                    mat4_mul(t_out, p_origins + s * 16, t_next_loc);
                    const int32_t qidx = p_seg_q[s];
                    if (qidx == -1) {
                        std::copy(t_next_loc, t_next_loc + 16, t_out);
                    } else {
                        const double* ax = p_axes + s * 3;
                        const double ang = (qidx >= 0) ? q_in[qidx] : p_fixed[s];
                        if (record_jac && qidx >= 0) {
                            const double ax_n2 = ax[0] * ax[0] + ax[1] * ax[1] + ax[2] * ax[2];
                            const double inv_an = (ax_n2 > 0.0) ? (1.0 / std::sqrt(ax_n2)) : 0.0;
                            const double ux = ax[0] * inv_an;
                            const double uy = ax[1] * inv_an;
                            const double uz = ax[2] * inv_an;
                            j_orig[qidx][0] = t_next_loc[3];
                            j_orig[qidx][1] = t_next_loc[7];
                            j_orig[qidx][2] = t_next_loc[11];
                            j_axis[qidx][0] = t_next_loc[0] * ux + t_next_loc[1] * uy + t_next_loc[2] * uz;
                            j_axis[qidx][1] = t_next_loc[4] * ux + t_next_loc[5] * uy + t_next_loc[6] * uz;
                            j_axis[qidx][2] = t_next_loc[8] * ux + t_next_loc[9] * uy + t_next_loc[10] * uz;
                        }
                        mat4_mul_rot_right(t_next_loc, ax, ang, t_out);
                    }
                }
                gx = t_out[3] + t_out[0] * rx + t_out[1] * ry + t_out[2] * rz;
                gy = t_out[7] + t_out[4] * rx + t_out[5] * ry + t_out[6] * rz;
                gz = t_out[11] + t_out[8] * rx + t_out[9] * ry + t_out[10] * rz;
                ex = p_des[0] - gx;
                ey = p_des[1] - gy;
                ez = p_des[2] - gz;
                double r_err[9];
                for (int r = 0; r < 3; ++r) {
                    const double rd0 = r_des[r * 3 + 0];
                    const double rd1 = r_des[r * 3 + 1];
                    const double rd2 = r_des[r * 3 + 2];
                    r_err[r * 3 + 0] = rd0 * t_out[0] + rd1 * t_out[1] + rd2 * t_out[2];
                    r_err[r * 3 + 1] = rd0 * t_out[4] + rd1 * t_out[5] + rd2 * t_out[6];
                    r_err[r * 3 + 2] = rd0 * t_out[8] + rd1 * t_out[9] + rd2 * t_out[10];
                }
                rv_out = so3_log(r_err);
                double cost = ex * ex + ey * ey + ez * ez;
                if (!pos_only) {
                    const double rw2 = rot_weight * rot_weight;
                    cost += rw2 * (rv_out.x * rv_out.x + rv_out.y * rv_out.y + rv_out.z * rv_out.z);
                }
                if (reg2 > 0.0) {
                    for (int i = 0; i < d_int; ++i) {
                        const double dq0 = q_in[i] - q0[i];
                        cost += reg2 * dq0 * dq0;
                    }
                }
                return cost;
            };

            for (int iter = 0; iter <= max_iters; ++iter) {
                double gx = 0.0, gy = 0.0, gz = 0.0, ex = 0.0, ey = 0.0, ez = 0.0;
                Vec3 rv{0.0, 0.0, 0.0};
                const double cur_cost = eval_fk_err(q, t_cur, gx, gy, gz, ex, ey, ez, rv, true);
                final_perr = std::sqrt(ex * ex + ey * ey + ez * ez);
                final_rerr_rad = norm3(rv);

                if (iter == max_iters) break;
                if (final_perr < pos_tol && (pos_only || final_rerr_rad < rot_tol)) break;

                err[0] = ex;
                err[1] = ey;
                err[2] = ez;
                if (!pos_only) {
                    err[3] = rot_weight * rv.x;
                    err[4] = rot_weight * rv.y;
                    err[5] = rot_weight * rv.z;
                }

                // Assemble geometric Jacobian J (m_rows x D)
                for (int i = 0; i < d_int; ++i) {
                    const Vec3 a{j_axis[i][0], j_axis[i][1], j_axis[i][2]};
                    const Vec3 d{gx - j_orig[i][0], gy - j_orig[i][1], gz - j_orig[i][2]};
                    const Vec3 lin = cross3(a, d);
                    J[0 * d_int + i] = lin.x;
                    J[1 * d_int + i] = lin.y;
                    J[2 * d_int + i] = lin.z;
                    if (!pos_only) {
                        J[3 * d_int + i] = rot_weight * a.x;
                        J[4 * d_int + i] = rot_weight * a.y;
                        J[5 * d_int + i] = rot_weight * a.z;
                    }
                }

                if (reg2 <= 0.0) {
                    // Pure DLS matching Reach.solve(): dq = J^T (J J^T + lam^2 I)^{-1} e
                    for (int r = 0; r < m_rows; ++r) {
                        rhs6[r] = err[r];
                        for (int c = 0; c < m_rows; ++c) {
                            double sum = (r == c) ? lam2 : 0.0;
                            for (int k = 0; k < d_int; ++k) {
                                sum += J[r * d_int + k] * J[c * d_int + k];
                            }
                            A6[r * m_rows + c] = sum;
                        }
                    }
                    if (!solve_linear(m_rows, A6, rhs6, y6)) break;
                    for (int k = 0; k < d_int; ++k) {
                        double s = 0.0;
                        for (int r = 0; r < m_rows; ++r) s += J[r * d_int + k] * y6[r];
                        dq[k] = s;
                    }
                    double max_step = 0.0;
                    for (int i = 0; i < d_int; ++i) {
                        const double step = std::min(step_limit, std::max(-step_limit, dq[i]));
                        const double q_new = std::min(p_qhi[i], std::max(p_qlo[i], q[i] + step));
                        max_step = std::max(max_step, std::abs(q_new - q[i]));
                        q[i] = q_new;
                    }
                    if (max_step < 1e-11) break;
                } else {
                    // Adaptive Levenberg-Marquardt with monotonic cost acceptance & trust-region damping
                    bool accepted = false;
                    double q_trial[16];
                    for (int retry = 0; retry < 8; ++retry) {
                        const double l2 = cur_lam * cur_lam;
                        for (int i = 0; i < d_int; ++i) {
                            double g = -reg2 * (q[i] - q0[i]);
                            for (int r = 0; r < m_rows; ++r) g += J[r * d_int + i] * err[r];
                            rhsD[i] = g;
                            for (int j = 0; j < d_int; ++j) {
                                double sum = (i == j) ? (l2 + reg2) : 0.0;
                                for (int r = 0; r < m_rows; ++r) sum += J[r * d_int + i] * J[r * d_int + j];
                                AD[i * d_int + j] = sum;
                            }
                        }
                        if (!solve_linear(d_int, AD, rhsD, dq)) {
                            cur_lam = std::min(10.0, cur_lam * 4.0);
                            continue;
                        }
                        double max_step = 0.0;
                        for (int i = 0; i < d_int; ++i) {
                            const double step = std::min(step_limit, std::max(-step_limit, dq[i]));
                            q_trial[i] = std::min(p_qhi[i], std::max(p_qlo[i], q[i] + step));
                            max_step = std::max(max_step, std::abs(q_trial[i] - q[i]));
                        }
                        if (max_step < 1e-11) break;
                        double tgx, tgy, tgz, tex, tey, tez;
                        Vec3 trv;
                        const double trial_cost = eval_fk_err(q_trial, t_next, tgx, tgy, tgz, tex, tey, tez, trv, false);
                        if (trial_cost < cur_cost) {
                            for (int i = 0; i < d_int; ++i) q[i] = q_trial[i];
                            cur_lam = std::max(damping * 0.25, cur_lam * 0.5);
                            accepted = true;
                            break;
                        }
                        cur_lam = std::min(10.0, cur_lam * 4.0);
                    }
                    if (!accepted) break;
                }
            }

            double* dst_q = p_out_q + b * D;
            for (int i = 0; i < d_int; ++i) dst_q[i] = q[i];
            p_out_perr[b] = final_perr;
            p_out_rerr[b] = final_rerr_rad * kRadToDeg;
        }
    });
    Py_END_ALLOW_THREADS

    PyObject* tup = PyTuple_New(3);
    if (!tup) return nullptr;
    PyTuple_SET_ITEM(tup, 0, out_q.release());
    PyTuple_SET_ITEM(tup, 1, out_perr.release());
    PyTuple_SET_ITEM(tup, 2, out_rerr.release());
    return tup;
}

// ============================================================================
// 3. AABB-BVH Exact Closest Point & Signed Distance Engine
// ============================================================================

struct TriData {
    Vec3 a, b, c;
    Vec3 ab, ac, bc, ca;
    Vec3 raw_n;
    Vec3 tri_n;
    Vec3 center;
    Vec3 bmin, bmax;
    double radius;
    bool degenerate = false;
};

struct BvhNode {
    double minx, miny, minz;
    double maxx, maxy, maxz;
    int32_t left;   // >= 0: internal left child index; -1: leaf
    int32_t right;  // internal right child index; or triangle start for leaf
    int32_t count;  // 0 for internal, > 0 for leaf
};

struct BvhMesh {
    std::vector<TriData> tris;
    std::vector<int32_t> tri_idx;
    std::vector<BvhNode> nodes;
    bool has_normals = false;
};

inline double aabb_dist2(const Vec3& p, const BvhNode& n) {
    double dx = 0.0, dy = 0.0, dz = 0.0;
    if (p.x < n.minx) dx = n.minx - p.x;
    else if (p.x > n.maxx) dx = p.x - n.maxx;
    if (p.y < n.miny) dy = n.miny - p.y;
    else if (p.y > n.maxy) dy = p.y - n.maxy;
    if (p.z < n.minz) dz = n.minz - p.z;
    else if (p.z > n.maxz) dz = p.z - n.maxz;
    return dx * dx + dy * dy + dz * dz;
}

// Ericson Real-Time Collision Detection: ClosestPtPointTriangle
inline Vec3 closest_pt_point_triangle(const Vec3& p, const TriData& t) {
    const Vec3 ap = p - t.a;
    const double d1 = dot3(t.ab, ap);
    const double d2 = dot3(t.ac, ap);
    if (d1 <= 0.0 && d2 <= 0.0) return t.a;

    const Vec3 bp = p - t.b;
    const double d3 = dot3(t.ab, bp);
    const double d4 = dot3(t.ac, bp);
    if (d3 >= 0.0 && d4 <= d3) return t.b;

    const double vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
        const double v = d1 / std::max(d1 - d3, 1e-18);
        return t.a + t.ab * v;
    }

    const Vec3 cp = p - t.c;
    const double d5 = dot3(t.ab, cp);
    const double d6 = dot3(t.ac, cp);
    if (d6 >= 0.0 && d5 <= d6) return t.c;

    const double vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
        const double w = d2 / std::max(d2 - d6, 1e-18);
        return t.a + t.ac * w;
    }

    const double va = d3 * d6 - d5 * d4;
    if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
        const double num = d4 - d3;
        const double den = num + (d5 - d6);
        const double w = num / std::max(den, 1e-18);
        return t.b + t.bc * w;
    }

    const double denom = 1.0 / std::max(va + vb + vc, 1e-18);
    const double v = vb * denom;
    const double w = vc * denom;
    return t.a + t.ab * v + t.ac * w;
}

int32_t build_bvh_recursive(BvhMesh& mesh, int32_t start, int32_t count) {
    const int32_t node_id = static_cast<int32_t>(mesh.nodes.size());
    mesh.nodes.emplace_back();

    double minx = std::numeric_limits<double>::infinity();
    double miny = minx, minz = minx;
    double maxx = -minx, maxy = -minx, maxz = -minx;
    double cminx = minx, cminy = minx, cminz = minx;
    double cmaxx = -minx, cmaxy = -minx, cmaxz = -minx;

    for (int32_t i = start; i < start + count; ++i) {
        const TriData& t = mesh.tris[static_cast<size_t>(mesh.tri_idx[static_cast<size_t>(i)])];
        minx = std::min(minx, t.bmin.x);
        miny = std::min(miny, t.bmin.y);
        minz = std::min(minz, t.bmin.z);
        maxx = std::max(maxx, t.bmax.x);
        maxy = std::max(maxy, t.bmax.y);
        maxz = std::max(maxz, t.bmax.z);
        cminx = std::min(cminx, t.center.x);
        cminy = std::min(cminy, t.center.y);
        cminz = std::min(cminz, t.center.z);
        cmaxx = std::max(cmaxx, t.center.x);
        cmaxy = std::max(cmaxy, t.center.y);
        cmaxz = std::max(cmaxz, t.center.z);
    }

    mesh.nodes[static_cast<size_t>(node_id)] = {minx, miny, minz, maxx, maxy, maxz, -1, start, count};
    if (count <= 8) {
        return node_id;
    }

    const double ex = cmaxx - cminx;
    const double ey = cmaxy - cminy;
    const double ez = cmaxz - cminz;
    int axis = 0;
    if (ey > ex && ey >= ez) axis = 1;
    else if (ez > ex && ez > ey) axis = 2;

    const int32_t mid = start + count / 2;
    auto comp = [&](int32_t a, int32_t b) {
        const Vec3& ca = mesh.tris[static_cast<size_t>(a)].center;
        const Vec3& cb = mesh.tris[static_cast<size_t>(b)].center;
        if (axis == 0) return ca.x < cb.x;
        if (axis == 1) return ca.y < cb.y;
        return ca.z < cb.z;
    };
    std::nth_element(mesh.tri_idx.begin() + start, mesh.tri_idx.begin() + mid, mesh.tri_idx.begin() + start + count, comp);

    const int32_t left_id = build_bvh_recursive(mesh, start, mid - start);
    const int32_t right_id = build_bvh_recursive(mesh, mid, start + count - mid);
    mesh.nodes[static_cast<size_t>(node_id)].left = left_id;
    mesh.nodes[static_cast<size_t>(node_id)].right = right_id;
    mesh.nodes[static_cast<size_t>(node_id)].count = 0;
    return node_id;
}

std::unique_ptr<BvhMesh> make_bvh_mesh(const double* p_tris, int64_t F, const double* p_normals) {
    auto mesh = std::make_unique<BvhMesh>();
    mesh->has_normals = (p_normals != nullptr);
    mesh->tris.resize(static_cast<size_t>(F));
    mesh->tri_idx.resize(static_cast<size_t>(F));
    for (int64_t f = 0; f < F; ++f) {
        const double* tf = p_tris + f * 9;
        TriData& td = mesh->tris[static_cast<size_t>(f)];
        td.a = {tf[0], tf[1], tf[2]};
        td.b = {tf[3], tf[4], tf[5]};
        td.c = {tf[6], tf[7], tf[8]};
        td.ab = td.b - td.a;
        td.ac = td.c - td.a;
        td.bc = td.c - td.b;
        td.ca = td.a - td.c;
        const Vec3 rc = cross3(td.ab, td.ac);
        const double rn_raw = norm3(rc);
        td.degenerate = (rn_raw <= 1e-12);
        const double rn = std::max(rn_raw, 1e-12);
        td.raw_n = td.degenerate ? Vec3{0.0, 0.0, 0.0} : (rc * (1.0 / rn));
        if (p_normals != nullptr) {
            td.tri_n = {p_normals[f * 3 + 0], p_normals[f * 3 + 1], p_normals[f * 3 + 2]};
        } else {
            td.tri_n = td.raw_n;
        }
        td.center = (td.a + td.b + td.c) * (1.0 / 3.0);
        td.bmin = {
            std::min({td.a.x, td.b.x, td.c.x}),
            std::min({td.a.y, td.b.y, td.c.y}),
            std::min({td.a.z, td.b.z, td.c.z}),
        };
        td.bmax = {
            std::max({td.a.x, td.b.x, td.c.x}),
            std::max({td.a.y, td.b.y, td.c.y}),
            std::max({td.a.z, td.b.z, td.c.z}),
        };
        td.radius = std::max({norm3(td.a - td.center), norm3(td.b - td.center), norm3(td.c - td.center)});
        mesh->tri_idx[static_cast<size_t>(f)] = static_cast<int32_t>(f);
    }
    if (F > 0) {
        mesh->nodes.reserve(static_cast<size_t>(2 * F));
        build_bvh_recursive(*mesh, 0, static_cast<int32_t>(F));
    }
    return mesh;
}

inline void bvh_closest_one(const BvhMesh& mesh, const Vec3& p, double& best_d2, Vec3& best_cp, int32_t& best_tri) {
    best_d2 = std::numeric_limits<double>::infinity();
    best_cp = {0.0, 0.0, 0.0};
    best_tri = -1;
    if (mesh.nodes.empty()) return;

    int32_t fixed_stack[128];
    int sp = 0;
    std::vector<int32_t> overflow_stack;
    auto push_node = [&](int32_t nid) {
        if (sp < 128 && overflow_stack.empty()) {
            fixed_stack[sp++] = nid;
        } else {
            overflow_stack.push_back(nid);
        }
    };
    auto pop_node = [&]() -> int32_t {
        if (!overflow_stack.empty()) {
            int32_t nid = overflow_stack.back();
            overflow_stack.pop_back();
            return nid;
        }
        return fixed_stack[--sp];
    };
    push_node(0);

    while (sp > 0 || !overflow_stack.empty()) {
        const BvhNode& node = mesh.nodes[static_cast<size_t>(pop_node())];
        if (aabb_dist2(p, node) > best_d2) continue;

        if (node.left < 0) {
            const int32_t start = node.right;
            const int32_t end = start + node.count;
            for (int32_t i = start; i < end; ++i) {
                const int32_t tid = mesh.tri_idx[static_cast<size_t>(i)];
                const TriData& t = mesh.tris[static_cast<size_t>(tid)];
                const Vec3 cp = closest_pt_point_triangle(p, t);
                const Vec3 d = p - cp;
                const double d2 = dot3(d, d);
                if (d2 < best_d2) {
                    best_d2 = d2;
                    best_cp = cp;
                    best_tri = tid;
                }
            }
        } else {
            const double dl = aabb_dist2(p, mesh.nodes[static_cast<size_t>(node.left)]);
            const double dr = aabb_dist2(p, mesh.nodes[static_cast<size_t>(node.right)]);
            if (dl < dr) {
                if (dr <= best_d2) push_node(node.right);
                if (dl <= best_d2) push_node(node.left);
            } else {
                if (dl <= best_d2) push_node(node.left);
                if (dr <= best_d2) push_node(node.right);
            }
        }
    }
}

// Sum outward normals of all non-degenerate triangles containing cp within tol = 1e-6
inline Vec3 bvh_pseudonormal_at(const BvhMesh& mesh, const Vec3& cp, int32_t fallback_tri) {
    constexpr double kTol = 1e-6;
    constexpr double kBoxTol2 = (2e-6) * (2e-6);
    Vec3 n_sum{0.0, 0.0, 0.0};

    int32_t fixed_stack[128];
    int sp = 0;
    std::vector<int32_t> overflow_stack;
    auto push_node = [&](int32_t nid) {
        if (sp < 128 && overflow_stack.empty()) {
            fixed_stack[sp++] = nid;
        } else {
            overflow_stack.push_back(nid);
        }
    };
    auto pop_node = [&]() -> int32_t {
        if (!overflow_stack.empty()) {
            int32_t nid = overflow_stack.back();
            overflow_stack.pop_back();
            return nid;
        }
        return fixed_stack[--sp];
    };
    if (!mesh.nodes.empty() && aabb_dist2(cp, mesh.nodes[0]) <= kBoxTol2) {
        push_node(0);
    }

    while (sp > 0 || !overflow_stack.empty()) {
        const BvhNode& node = mesh.nodes[static_cast<size_t>(pop_node())];
        if (node.left < 0) {
            const int32_t start = node.right;
            const int32_t end = start + node.count;
            for (int32_t i = start; i < end; ++i) {
                const int32_t tid = mesh.tri_idx[static_cast<size_t>(i)];
                const TriData& t = mesh.tris[static_cast<size_t>(tid)];
                if (t.degenerate) continue;
                const double d_plane = std::abs(dot3(cp - t.a, t.raw_n));
                if (d_plane > kTol) continue;
                const double s1 = dot3(cross3(t.ab, cp - t.a), t.raw_n);
                if (s1 < -kTol) continue;
                const double s2 = dot3(cross3(t.bc, cp - t.b), t.raw_n);
                if (s2 < -kTol) continue;
                const double s3 = dot3(cross3(t.ca, cp - t.c), t.raw_n);
                if (s3 < -kTol) continue;
                n_sum = n_sum + t.tri_n;
            }
        } else {
            if (aabb_dist2(cp, mesh.nodes[static_cast<size_t>(node.right)]) <= kBoxTol2) {
                push_node(node.right);
            }
            if (aabb_dist2(cp, mesh.nodes[static_cast<size_t>(node.left)]) <= kBoxTol2) {
                push_node(node.left);
            }
        }
    }

    const double nn = norm3(n_sum);
    if (nn > 1e-9) {
        return n_sum * (1.0 / nn);
    }
    if (fallback_tri >= 0 && !mesh.tris[static_cast<size_t>(fallback_tri)].degenerate) {
        return mesh.tris[static_cast<size_t>(fallback_tri)].tri_n;
    }
    return {0.0, 0.0, 1.0};
}

constexpr const char* kBvhCapsuleName = "ofw_native.BvhMesh";

void bvh_capsule_destructor(PyObject* cap) {
    auto* mesh = static_cast<BvhMesh*>(PyCapsule_GetPointer(cap, kBvhCapsuleName));
    delete mesh;
}

PyObject* py_bvh_build(PyObject* /*self*/, PyObject* args) {
    PyObject* tris_obj = nullptr;
    PyObject* normals_obj = Py_None;
    if (!PyArg_ParseTuple(args, "O|O", &tris_obj, &normals_obj)) return nullptr;

    PyArrayGuard tris(PyArray_FROM_OTF(tris_obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED));
    if (!tris) return nullptr;
    if (PyArray_NDIM(tris.get()) != 3 || PyArray_DIM(tris.get(), 1) != 3 || PyArray_DIM(tris.get(), 2) != 3) {
        PyErr_SetString(PyExc_ValueError, "tris must have shape (F, 3, 3)");
        return nullptr;
    }
    const int64_t F = PyArray_DIM(tris.get(), 0);
    PyArrayGuard normals;
    const double* p_normals = nullptr;
    if (normals_obj != Py_None) {
        normals = PyArrayGuard(PyArray_FROM_OTF(normals_obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED));
        if (!normals) return nullptr;
        if (PyArray_NDIM(normals.get()) != 2 || PyArray_DIM(normals.get(), 0) != F || PyArray_DIM(normals.get(), 1) != 3) {
            PyErr_SetString(PyExc_ValueError, "tri_normals must have shape (F, 3)");
            return nullptr;
        }
        p_normals = static_cast<const double*>(PyArray_DATA(normals.get()));
    }
    const double* p_tris = static_cast<const double*>(PyArray_DATA(tris.get()));

    std::unique_ptr<BvhMesh> mesh;
    Py_BEGIN_ALLOW_THREADS
    mesh = make_bvh_mesh(p_tris, F, p_normals);
    Py_END_ALLOW_THREADS

    PyObject* cap = PyCapsule_New(mesh.get(), kBvhCapsuleName, bvh_capsule_destructor);
    if (!cap) return nullptr;
    mesh.release();
    return cap;
}

PyObject* py_bvh_query(PyObject* /*self*/, PyObject* args) {
    PyObject* cap_obj = nullptr;
    PyObject* pts_obj = nullptr;
    if (!PyArg_ParseTuple(args, "OO", &cap_obj, &pts_obj)) return nullptr;

    auto* mesh = static_cast<BvhMesh*>(PyCapsule_GetPointer(cap_obj, kBvhCapsuleName));
    if (!mesh) return nullptr;

    PyArrayGuard pts(PyArray_FROM_OTF(pts_obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED));
    if (!pts) return nullptr;
    if (PyArray_NDIM(pts.get()) != 2 || PyArray_DIM(pts.get(), 1) != 3) {
        PyErr_SetString(PyExc_ValueError, "points must have shape (N, 3)");
        return nullptr;
    }
    const int64_t N = PyArray_DIM(pts.get(), 0);
    const double* p_pts = static_cast<const double*>(PyArray_DATA(pts.get()));

    npy_intp d1[1] = {N};
    npy_intp d2[2] = {N, 3};
    PyArrayGuard out_sd(PyArray_EMPTY(1, d1, NPY_DOUBLE, 0));
    PyArrayGuard out_cp(PyArray_EMPTY(2, d2, NPY_DOUBLE, 0));
    PyArrayGuard out_n(PyArray_EMPTY(2, d2, NPY_DOUBLE, 0));
    if (!out_sd || !out_cp || !out_n) return nullptr;

    double* p_sd = static_cast<double*>(PyArray_DATA(out_sd.get()));
    double* p_cp = static_cast<double*>(PyArray_DATA(out_cp.get()));
    double* p_n = static_cast<double*>(PyArray_DATA(out_n.get()));

    if (mesh->tris.empty()) {
        for (int64_t i = 0; i < N; ++i) {
            p_sd[i] = std::numeric_limits<double>::infinity();
            p_cp[i * 3 + 0] = p_cp[i * 3 + 1] = p_cp[i * 3 + 2] = 0.0;
            p_n[i * 3 + 0] = p_n[i * 3 + 1] = p_n[i * 3 + 2] = 0.0;
        }
    } else {
        Py_BEGIN_ALLOW_THREADS
        parallel_for_range(N, 64, [&](int64_t i0, int64_t i1) {
            for (int64_t i = i0; i < i1; ++i) {
                const Vec3 p{p_pts[i * 3 + 0], p_pts[i * 3 + 1], p_pts[i * 3 + 2]};
                double best_d2 = 0.0;
                Vec3 best_cp{0.0, 0.0, 0.0};
                int32_t best_tri = -1;
                bvh_closest_one(*mesh, p, best_d2, best_cp, best_tri);

                const double dist = std::sqrt(std::max(best_d2, 0.0));
                const Vec3 n_ref = bvh_pseudonormal_at(*mesh, best_cp, best_tri);
                const Vec3 diff = p - best_cp;
                const double proj = dot3(diff, n_ref);
                const double sign = (proj >= -1e-12) ? 1.0 : -1.0;

                const double dn = norm3(diff);
                Vec3 out_dir = (dn > 1e-10) ? (diff * (1.0 / dn)) : n_ref;
                Vec3 normal = (sign >= 0.0) ? out_dir : n_ref;
                const double nn = std::max(norm3(normal), 1e-12);
                normal = normal * (1.0 / nn);

                p_sd[i] = sign * dist;
                p_cp[i * 3 + 0] = best_cp.x;
                p_cp[i * 3 + 1] = best_cp.y;
                p_cp[i * 3 + 2] = best_cp.z;
                p_n[i * 3 + 0] = normal.x;
                p_n[i * 3 + 1] = normal.y;
                p_n[i * 3 + 2] = normal.z;
            }
        });
        Py_END_ALLOW_THREADS
    }

    PyObject* tup = PyTuple_New(3);
    if (!tup) return nullptr;
    PyTuple_SET_ITEM(tup, 0, out_sd.release());
    PyTuple_SET_ITEM(tup, 1, out_cp.release());
    PyTuple_SET_ITEM(tup, 2, out_n.release());
    return tup;
}

PyObject* py_points_to_triangles_dist(PyObject* /*self*/, PyObject* args) {
    PyObject* pts_obj = nullptr;
    PyObject* tris_obj = nullptr;
    if (!PyArg_ParseTuple(args, "OO", &pts_obj, &tris_obj)) return nullptr;

    PyArrayGuard pts(PyArray_FROM_OTF(pts_obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED));
    PyArrayGuard tris(PyArray_FROM_OTF(tris_obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED));
    if (!pts || !tris) return nullptr;

    if (PyArray_NDIM(pts.get()) != 2 || PyArray_DIM(pts.get(), 1) != 3) {
        PyErr_SetString(PyExc_ValueError, "points must have shape (N, 3)");
        return nullptr;
    }
    if (PyArray_NDIM(tris.get()) != 3 || PyArray_DIM(tris.get(), 1) != 3 || PyArray_DIM(tris.get(), 2) != 3) {
        PyErr_SetString(PyExc_ValueError, "tris must have shape (F, 3, 3)");
        return nullptr;
    }

    const int64_t N = PyArray_DIM(pts.get(), 0);
    const int64_t F = PyArray_DIM(tris.get(), 0);
    const double* p_pts = static_cast<const double*>(PyArray_DATA(pts.get()));
    const double* p_tris = static_cast<const double*>(PyArray_DATA(tris.get()));

    npy_intp d1[1] = {N};
    npy_intp d2[2] = {N, 3};
    PyArrayGuard out_dist(PyArray_EMPTY(1, d1, NPY_DOUBLE, 0));
    PyArrayGuard out_cp(PyArray_EMPTY(2, d2, NPY_DOUBLE, 0));
    if (!out_dist || !out_cp) return nullptr;

    double* p_dist = static_cast<double*>(PyArray_DATA(out_dist.get()));
    double* p_cp = static_cast<double*>(PyArray_DATA(out_cp.get()));

    if (F == 0) {
        for (int64_t i = 0; i < N; ++i) {
            p_dist[i] = std::numeric_limits<double>::infinity();
            p_cp[i * 3 + 0] = p_cp[i * 3 + 1] = p_cp[i * 3 + 2] = 0.0;
        }
    } else if (F >= 32 && N >= 8) {
        Py_BEGIN_ALLOW_THREADS
        auto mesh = make_bvh_mesh(p_tris, F, nullptr);
        parallel_for_range(N, 64, [&](int64_t i0, int64_t i1) {
            for (int64_t i = i0; i < i1; ++i) {
                const Vec3 p{p_pts[i * 3 + 0], p_pts[i * 3 + 1], p_pts[i * 3 + 2]};
                double best_d2 = 0.0;
                Vec3 best_cp{0.0, 0.0, 0.0};
                int32_t best_tri = -1;
                bvh_closest_one(*mesh, p, best_d2, best_cp, best_tri);
                p_dist[i] = std::sqrt(std::max(best_d2, 0.0));
                p_cp[i * 3 + 0] = best_cp.x;
                p_cp[i * 3 + 1] = best_cp.y;
                p_cp[i * 3 + 2] = best_cp.z;
            }
        });
        Py_END_ALLOW_THREADS
    } else {
        Py_BEGIN_ALLOW_THREADS
        std::vector<TriData> tri_list(static_cast<size_t>(F));
        for (int64_t f = 0; f < F; ++f) {
            const double* tf = p_tris + f * 9;
            TriData& td = tri_list[static_cast<size_t>(f)];
            td.a = {tf[0], tf[1], tf[2]};
            td.b = {tf[3], tf[4], tf[5]};
            td.c = {tf[6], tf[7], tf[8]};
            td.ab = td.b - td.a;
            td.ac = td.c - td.a;
            td.bc = td.c - td.b;
        }
        parallel_for_range(N, 64, [&](int64_t i0, int64_t i1) {
            for (int64_t i = i0; i < i1; ++i) {
                const Vec3 p{p_pts[i * 3 + 0], p_pts[i * 3 + 1], p_pts[i * 3 + 2]};
                double best_d2 = std::numeric_limits<double>::infinity();
                Vec3 best_cp{0.0, 0.0, 0.0};
                for (int64_t f = 0; f < F; ++f) {
                    const Vec3 cp = closest_pt_point_triangle(p, tri_list[static_cast<size_t>(f)]);
                    const Vec3 d = p - cp;
                    const double d2 = dot3(d, d);
                    if (d2 < best_d2) {
                        best_d2 = d2;
                        best_cp = cp;
                    }
                }
                p_dist[i] = std::sqrt(std::max(best_d2, 0.0));
                p_cp[i * 3 + 0] = best_cp.x;
                p_cp[i * 3 + 1] = best_cp.y;
                p_cp[i * 3 + 2] = best_cp.z;
            }
        });
        Py_END_ALLOW_THREADS
    }

    PyObject* tup = PyTuple_New(2);
    if (!tup) return nullptr;
    PyTuple_SET_ITEM(tup, 0, out_dist.release());
    PyTuple_SET_ITEM(tup, 1, out_cp.release());
    return tup;
}

PyMethodDef kMethods[] = {
    {"urdf_fk_batch", py_urdf_fk_batch, METH_VARARGS, "Zero-GIL multi-threaded precompiled URDF batch FK."},
    {"solve_dls_ik_batch", py_solve_dls_ik_batch, METH_VARARGS, "Zero-GIL analytical-Jacobian batch DLS/LM IK solver."},
    {"bvh_build", py_bvh_build, METH_VARARGS, "Build an AABB-BVH capsule over triangle mesh (F, 3, 3)."},
    {"bvh_query", py_bvh_query, METH_VARARGS, "Query signed distance, closest point, and pseudonormal on a BvhMesh."},
    {"points_to_triangles_dist", py_points_to_triangles_dist, METH_VARARGS, "Exact minimum distance & closest point from points (N, 3) to triangles (F, 3, 3)."},
    {nullptr, nullptr, 0, nullptr},
};

PyModuleDef kModuleDef = {
    PyModuleDef_HEAD_INIT,
    "_ofw_kin_geom",
    "Native C++17 zero-GIL kinematics, batch DLS-IK, and AABB-BVH geometry engine for OpenFlywheel.",
    -1,
    kMethods,
    nullptr,
    nullptr,
    nullptr,
    nullptr,
};

}  // namespace

PyMODINIT_FUNC PyInit__ofw_kin_geom(void) {
    import_array();
    return PyModule_Create(&kModuleDef);
}
