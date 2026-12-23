/* SPDX-License-Identifier: Unlicense */

#ifndef I_COREGISTRATION_OPENCL_OCL_BACKEND_H
#define I_COREGISTRATION_OPENCL_OCL_BACKEND_H

/* Target the OpenCL 1.2 API, the common denominator of PoCL, Mesa
 * rusticl/Clover and the discrete GPU vendor ICDs. */
#define CL_TARGET_OPENCL_VERSION 120
#define CL_USE_DEPRECATED_OPENCL_1_2_APIS

#include <CL/cl.h>

#include <stddef.h>
#include <stdint.h>

/* Device profiles (the profile= option). They choose the buffer
 * strategy and the GEMM kernels:
 * - cpu:  host-memory device (PoCL): buffers in host memory, GEMM
 *         kernels without local memory, vectorised along the
 *         contiguous axis.
 * - igpu: GPU sharing host memory: transfers by mapping instead of
 *         copying; the driver places the buffers.
 * - dgpu: GPU with its own memory on an internal PCIe link: device
 *         buffers, ordinary transfers.
 * - egpu: GPU behind a slow link (Thunderbolt, PoCL-Remote): device
 *         buffers, transfers of at least 64 KiB through a pinned
 *         staging buffer. */
enum ocl_arch { OCL_ARCH_CPU, OCL_ARCH_IGPU, OCL_ARCH_DGPU, OCL_ARCH_EGPU };

/* Options of ocl_init; NULL fields take the defaults. */
struct ocl_opts {
    /* "auto" (first GPU, else first CPU device), "gpu" or "cpu". */
    const char *device;
    /* Platform name substring (case-insensitive), e.g. "rusticl". */
    const char *platform;
    /* "auto" (detect), "cpu", "igpu", "dgpu" or "egpu". NULL or "auto"
     * falls back to $I_COREGISTRATION_OPENCL_PROFILE, then to
     * detection. A forced profile that cannot run fails loudly; there
     * is no fallback. */
    const char *profile;
    /* 1 stores the GEMM weight matrices (operand B) as IEEE half,
     * precision=fp16; the arithmetic stays float. Needs a device that
     * builds the half-precision GEMM program, else ocl_init fails. */
    int fp16w;
};

struct ocl_backend {
    cl_platform_id platform;
    cl_device_id device;
    cl_context context;
    cl_command_queue queue;
    cl_program program;
    cl_program program_h; /* GEMMs with half-precision B (fp16w). */
    char device_name[256];
    char platform_name[256];
    cl_ulong max_alloc;
    cl_ulong global_mem;
    cl_ulong local_mem;    /* CL_DEVICE_LOCAL_MEM_SIZE. */
    cl_uint compute_units; /* CL_DEVICE_MAX_COMPUTE_UNITS. */
    size_t wg_multiple;    /* Preferred work-group multiple. */
    int is_gpu;
    int unified;       /* CL_DEVICE_HOST_UNIFIED_MEMORY. */
    int ext_fp16;      /* cl_khr_fp16 in the device extensions. */
    int ext_fp64;      /* cl_khr_fp64. */
    int ext_subgroups; /* cl_khr_subgroups. */
    int arch;          /* enum ocl_arch. */
    char arch_why[64]; /* Why this profile was chosen (logging). */
    int fp16w;         /* Weight matrices stored as half. */
    int profile; /* Per-kernel timing (I_COREGISTRATION_OPENCL_PROFILE set). */
    cl_mem staging;    /* Pinned staging buffer (egpu). */
    void *staging_ptr;
    size_t staging_size;
};

/* Select a device, derive (or take) the profile and build the embedded
 * kernels. Fails with G_fatal_error() if no device matches, if a forced
 * profile or precision=fp16 cannot run there, or if the kernels do not
 * build: this module has no non-OpenCL fallback. The chosen profile and
 * its reason, and the weight storage, go to the log. */
void ocl_init(struct ocl_backend *ocl, const struct ocl_opts *opts);

void ocl_free(struct ocl_backend *ocl);

/* Human-readable name of an OpenCL error code. */
const char *ocl_errstr(cl_int err);

/* Fatal error helper: aborts with a message naming the failed call. */
void ocl_check(cl_int err, const char *what);

/* Name of a profile ("cpu", "igpu", "dgpu", "egpu") as its enum value;
 * "auto" and NULL give -1 (detect). Unknown names are fatal. */
int ocl_parse_profile(const char *name);

/* The profile's name for logging ("?", out of range). */
const char *ocl_arch_name(int arch);

/* "fp32" gives 0, "fp16" gives 1; unknown names are fatal. */
int ocl_parse_precision(const char *name);

/* Allocate a device buffer of n bytes, fatal on failure. On the cpu
 * profile the buffer is in host memory (CL_MEM_ALLOC_HOST_PTR); the
 * other profiles let the driver place it. */
cl_mem ocl_alloc(struct ocl_backend *ocl, size_t n, const char *what);

/* Allocate and fill a device buffer from host memory. */
cl_mem ocl_upload(struct ocl_backend *ocl, const void *src, size_t n,
                  const char *what);

/* Allocate and fill a device buffer from count floats: as IEEE half
 * when fp16w (the GEMM weight matrices, operand B), else as float. The
 * buffer is registered, so ocl_is_half() recognises it and ocl_setarg()
 * refuses to pass it to a kernel that reads float. */
cl_mem ocl_upload_weight(struct ocl_backend *ocl, const float *src,
                         size_t count, const char *what);

/* Non-zero when m holds half-precision weights. */
int ocl_is_half(cl_mem m);

/* Allow kernel k to receive half-precision weight buffers (the GEMM
 * kernels built from program_h). */
void ocl_allow_half(cl_kernel k);

/* clSetKernelArg that refuses a half-precision buffer for a kernel not
 * allowed to read half (an internal error: use precision=fp32). */
void ocl_setarg(cl_kernel k, cl_uint index, size_t size, const void *value,
                const char *what);

/* Kernel of the half-precision GEMM program (fp16w); fatal when
 * program_h was not built. */
cl_kernel ocl_kernel_h(struct ocl_backend *ocl, const char *name);

void ocl_write(struct ocl_backend *ocl, cl_mem dst, size_t off, const void *src,
               size_t n);
void ocl_read(struct ocl_backend *ocl, cl_mem src, size_t off, void *dst,
              size_t n);

cl_kernel ocl_kernel(struct ocl_backend *ocl, const char *name);

void ocl_release(cl_mem *m);

/* IEEE binary16, round to nearest even (the host side of precision=
 * fp16; the kernels read half with vload_half, core OpenCL). */
uint16_t ocl_f32_to_f16(float f);
float ocl_f16_to_f32(uint16_t h);

#endif /* I_COREGISTRATION_OPENCL_OCL_BACKEND_H */
