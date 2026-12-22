/****************************************************************************
 *
 * MODULE:       i.coregistration.opencl
 * AUTHOR(S):    Yann Chemin <dr.yann.chemin gmail.com>
 * PURPOSE:      Robust estimation over control points: per tile and
 *               over the region, in map coordinates, over the
 *               library's estimator (libmatchcl: the same models.c,
 *               robust.c and maxflow.c the addon ran before).
 *
 * SPDX-License-Identifier: Unlicense
 *
 *****************************************************************************/

#include <math.h>

#include <grass/gis.h>
#include <matchcl.h>

#include "estimate.h"

static void map_coords(const struct gcp *g, const struct Cell_head *w,
                       double *p)
{
    p[0] = w->west + (g->xs + 0.5) * w->ew_res;
    p[1] = w->north - (g->ys + 0.5) * w->ns_res;
    p[2] = w->west + (g->xr + 0.5) * w->ew_res;
    p[3] = w->north - (g->yr + 0.5) * w->ns_res;
}

int estimate_points(struct gcp *v, int n, const struct fit_config *cfg,
                    const struct Cell_head *win, int only_inliers,
                    double *rms, double *loo_rms)
{
    struct matchcl_estimate_options eopt;
    struct matchcl_estimate *est = NULL;
    double *pts = NULL, *cost = NULL;
    char err[512];
    int *idx = NULL;
    int i, k = 0, ok;

    if (n > 0) {
        pts = G_malloc(4 * (size_t)n * sizeof(double));
        cost = G_malloc((size_t)n * sizeof(float));
        idx = G_malloc((size_t)n * sizeof(int));
        for (i = 0; i < n; i++)
            if (!only_inliers || v[i].inlier) {
                map_coords(&v[i], win, pts + 4 * (size_t)k);
                cost[k] = v[i].dist;
                idx[k++] = i;
            }
    }
    matchcl_estimate_options_default(&eopt);
    eopt.model = cfg->model;
    eopt.method = cfg->method;
    eopt.threshold = cfg->threshold;
    eopt.spacing = cfg->spacing;
    eopt.gc_radius = cfg->gc_radius;
    if (matchcl_estimate(pts, k, cost, &eopt, &est, err, sizeof(err)) !=
        MATCHCL_OK)
        G_fatal_error(_("Estimation of the control points failed: %s"), err);

    for (i = 0; i < k; i++) {
        struct gcp *g = &v[idx[i]];

        g->inlier = est->ok && est->inlier[i];
        g->weight = est->ok ? est->weight[i] : 0;
    }
    for (i = 0; i < n; i++) {
        double p[4], X, Y;

        if (!est->ok) {
            v[i].residual = NAN;
            continue;
        }
        map_coords(&v[i], win, p);
        if (matchcl_model_apply(&est->model, p[0], p[1], &X, &Y) !=
            MATCHCL_OK) {
            v[i].residual = NAN;
            continue;
        }
        v[i].residual =
            sqrt((X - p[0]) * (X - p[0]) + (Y - p[1]) * (Y - p[1]));
        if (only_inliers && !v[i].inlier)
            v[i].weight = 0;
    }
    ok = est->ok;
    if (rms) {
        double s = 0;
        int m = 0;

        for (i = 0; i < n; i++)
            if (v[i].inlier && isfinite(v[i].residual)) {
                s += v[i].residual * v[i].residual;
                m++;
            }
        *rms = m ? sqrt(s / m) : NAN;
    }
    if (loo_rms) {
        double s = 0;
        int m = 0;

        *loo_rms = NAN;
        if (est->loo)
            for (i = 0; i < n; i++)
                if (isfinite(est->loo[i])) {
                    s += est->loo[i] * est->loo[i];
                    m++;
                }
        if (m)
            *loo_rms = sqrt(s / m);
    }
    matchcl_estimate_free(est);
    G_free(pts);
    G_free(cost);
    G_free(idx);
    return ok;
}