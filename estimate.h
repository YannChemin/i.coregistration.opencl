/* SPDX-License-Identifier: Unlicense */

#ifndef I_COREGISTRATION_OPENCL_ESTIMATE_H
#define I_COREGISTRATION_OPENCL_ESTIMATE_H

#include <grass/gis.h>

#include "gcp.h"

/* The settings of one fit, in map units: a method and a model of
 * <matchcl.h> (enum matchcl_method, enum matchcl_model) and the
 * graph cut's cell (spacing, 0: off) and neighbourhood (gc_radius).
 * The remaining settings are the library's defaults, which are the
 * addon's. */
struct fit_config {
    int method;
    int model;
    double threshold;
    double spacing;
    double gc_radius;
};

/* Robust estimation over control points, in map coordinates (source
 * east/north to reference east/north), over the library's estimator --
 * the same code the per-tile and the per-region fits ran. With
 * only_inliers set, the points already rejected take no part in the
 * fit and stay outliers. The others get their inlier flag and weight
 * from the estimation; all get their residual to the fitted model, in
 * map units. When no model can be fitted, the points taking part
 * become outliers. *rms is the RMS of the inlier residuals and
 * *loo_rms the RMS of their leave-one-out residuals (NAN when the fit
 * has none, as for the homography and a failed fit); either may be
 * NULL. Returns 1 when a model was fitted. */
int estimate_points(struct gcp *v, int n, const struct fit_config *cfg,
                    const struct Cell_head *win, int only_inliers,
                    double *rms, double *loo_rms);

#endif /* I_COREGISTRATION_OPENCL_ESTIMATE_H */