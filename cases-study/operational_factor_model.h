/*
 * operational_factor_model.h
 *
 * Public API for operational_factor_model.c -- generic C99 factor
 * normalization and aggregation for three operational domains (people
 * management, software, hardware), plus an optional compute-resource
 * adjustment based on operation count, memory, runtime, and energy.
 *
 * Conventions
 *   - Status codes follow OfmStatus: 0 = success (OFM_OK), -1 = invalid
 *     arguments (OFM_INVALID).  ofm_aggregate_ex additionally returns
 *     1 (OFM_EMPTY) when the input carries no usable entries.
 *   - All-or-nothing: struct out-parameters are written only on success and
 *     are left unmodified on failure.  The sole exception is ofm_aggregate_ex's
 *     *out, which is set to NAN on every non-success path.
 *   - present arrays: any nonzero value means "value available"; passing NULL
 *     means "all entries present".
 *   - normalized[i] in OfmGroupScore is meaningful only where present[i] != 0;
 *     absent slots are zero-filled.  Missing factors are skipped, never
 *     imputed; coverage reports the fraction that contributed.
 *   - Scores are descriptive only: they do not authorize access, rank
 *     individuals, or establish causal effects.  Bounds shipped in the .c
 *     file are placeholders requiring local review, and factors describing
 *     people need a bias/fairness review before operational use.
 */
#ifndef OPERATIONAL_FACTOR_MODEL_H
#define OPERATIONAL_FACTOR_MODEL_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define OFM_MAX_FACTORS 16
#define OFM_DOMAIN_COUNT 3
#define OFM_COMPUTE_FACTOR_COUNT 4

typedef enum {
    OFM_BENEFIT = 0, /* larger raw value maps to a larger score */
    OFM_COST    = 1, /* smaller raw value maps to a larger score */
    OFM_TARGET  = 2  /* values closer to target map to a larger score */
} OfmDirection;

typedef enum {
    OFM_SUM           = 0,
    OFM_WEIGHTED_SUM  = 1,
    OFM_MEAN          = 2,
    OFM_WEIGHTED_MEAN = 3
} OfmAggregate;

typedef enum {
    OFM_OK      =  0, /* success */
    OFM_EMPTY   =  1, /* no usable input; the double out-param is NAN */
    OFM_INVALID = -1  /* invalid arguments; outputs are NAN / untouched */
} OfmStatus;

typedef struct {
    const char *name;   /* non-empty identifier */
    double minimum;     /* finite; clip bound */
    double maximum;     /* finite; > minimum */
    double target;      /* used only by OFM_TARGET; within [minimum, maximum] */
    double weight;      /* finite, >= 0; zero weight drops out of weighted_mean */
    OfmDirection direction;
} OfmFactorSpec;

typedef struct {
    const char *name;             /* non-empty identifier */
    const OfmFactorSpec *factors; /* factor_count entries */
    size_t factor_count;          /* 1 .. OFM_MAX_FACTORS */
} OfmDomainSpec;

typedef struct {
    double normalized[OFM_MAX_FACTORS]; /* valid where present[i] != 0 */
    unsigned char present[OFM_MAX_FACTORS];
    size_t factor_count;  /* equals domain->factor_count */
    size_t factors_used;  /* present and successfully normalized */
    double coverage;      /* factors_used / factor_count, [0, 1] */
    double sum;           /* unweighted sum of used scores */
    double weighted_sum;  /* sum of score * weight */
    double mean;          /* NAN if factors_used == 0 */
    double weighted_mean; /* NAN if the used weights sum to 0 */
} OfmGroupScore;

typedef struct {
    double operation_count;
    double memory_bytes;
    double runtime_ms;
    double energy_mj;
} OfmComputeUsage;

typedef struct {
    double operation_budget;    /* > 0 */
    double memory_budget_bytes; /* > 0 */
    double runtime_budget_ms;   /* > 0 */
    double energy_budget_mj;    /* > 0 */
    double penalty_strength;    /* [0, 1] */
    const double *dimension_weights; /* optional: NULL = equal weights;
        entries must be finite and >= 0, and at least one present dimension
        must carry a positive weight */
} OfmComputeBudget;

typedef struct {
    double normalized[OFM_COMPUTE_FACTOR_COUNT]; /* usage/budget clipped to [0, 1] */
    double mean_cost;             /* weighted mean over used dimensions; 0 if none */
    double adjustment_multiplier; /* 1 - penalty_strength * mean_cost, [0, 1] */
    double adjusted_score;        /* base_score * adjustment_multiplier */
    size_t factors_used;
    unsigned char over_budget[OFM_COMPUTE_FACTOR_COUNT]; /* usage exceeded budget */
    double coverage;              /* factors_used / OFM_COMPUTE_FACTOR_COUNT */
} OfmComputeScore;

/* Built-in example domains (placeholder bounds; review before use). */
const OfmDomainSpec *ofm_default_domains(size_t *count);

/* Normalize one raw value into [0, 1].  *was_clipped (optional) reports
 * whether raw_value fell outside [minimum, maximum].  Returns OFM_OK or
 * OFM_INVALID; *score is written only on success. */
int ofm_normalize(const OfmFactorSpec *spec, double raw_value,
                  double *score, int *was_clipped);

/* Normalize and aggregate one domain.  All-or-nothing: *out is untouched
 * when the return value is not OFM_OK. */
int ofm_score_group(const OfmDomainSpec *domain,
                    const double *raw_values,
                    const unsigned char *present, /* NULL = all present */
                    OfmGroupScore *out);

/* Aggregate already-normalized values.  SUM/MEAN ignore weights;
 * WEIGHTED_* use them (NULL = equal weights; finite, >= 0 required).
 * Returns OFM_OK, OFM_EMPTY (*out = NAN), or OFM_INVALID (*out = NAN). */
int ofm_aggregate_ex(const double *values, const double *weights,
                     const unsigned char *present, size_t count,
                     OfmAggregate mode, double *out);

/* Legacy convenience wrapper: NAN on OFM_EMPTY or OFM_INVALID. */
double ofm_aggregate(const double *values, const double *weights,
                     const unsigned char *present, size_t count,
                     OfmAggregate mode);

/* Compute-resource adjustment of a base score in [0, 1].  All-or-nothing. */
int ofm_adjust_for_compute(double base_score,
                           const OfmComputeUsage *usage,
                           const OfmComputeBudget *budget,
                           const unsigned char present[OFM_COMPUTE_FACTOR_COUNT], /* NULL = all */
                           OfmComputeScore *out);

/* Introspection for the compute dimensions. */
const char *ofm_compute_factor_name(size_t index);
size_t ofm_compute_factor_count(void);

#ifdef __cplusplus
}
#endif

#endif /* OPERATIONAL_FACTOR_MODEL_H */
