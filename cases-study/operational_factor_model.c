/*
 * operational_factor_model.c
 
 * Generic C99 factor normalization and aggregation for three operational
 * domains: people management, software, and hardware. Includes generalized

 */
#include "operational_factor_model.h"

#include <math.h>
#include <string.h>

#ifdef OFM_SELFTEST
#include <assert.h>
#include <stdio.h>
#endif

/* Illustrative values only */
static const OfmFactorSpec PEOPLE_FACTORS[] = {
    {"staffing_coverage",      0.0,   1.0,    0.0, 1.0, OFM_BENEFIT},
    {"workload_ratio",         0.25,  2.0,    1.0, 1.0, OFM_TARGET},
    {"skill_match",            0.0,   1.0,    0.0, 1.0, OFM_BENEFIT},
    {"team_retention_rate",    0.0,   1.0,    0.0, 1.0, OFM_BENEFIT}
};

static const OfmFactorSpec SOFTWARE_FACTORS[] = {
    {"service_availability",   0.0,   1.0,    0.0, 1.0, OFM_BENEFIT},
    {"latency_ms",             0.0,   1000.0, 0.0, 1.0, OFM_COST},
    {"error_rate",             0.0,   1.0,    0.0, 1.0, OFM_COST},
    {"throughput_rps",         0.0,   10000.0,0.0, 1.0, OFM_BENEFIT}
};

static const OfmFactorSpec HARDWARE_FACTORS[] = {
    {"hardware_availability",  0.0,   1.0,    0.0, 1.0, OFM_BENEFIT},
    {"cpu_utilization_pct",    0.0,   100.0,  70.0, 1.0, OFM_TARGET},
    {"memory_utilization_pct", 0.0,   100.0,  70.0, 1.0, OFM_TARGET},
    {"temperature_c",          20.0,  100.0,  0.0, 1.0, OFM_COST}
};

static const OfmDomainSpec DEFAULT_DOMAINS[OFM_DOMAIN_COUNT] = {
    {"people_management", PEOPLE_FACTORS, sizeof(PEOPLE_FACTORS) / sizeof(PEOPLE_FACTORS[0])},
    {"software", SOFTWARE_FACTORS, sizeof(SOFTWARE_FACTORS) / sizeof(SOFTWARE_FACTORS[0])},
    {"hardware", HARDWARE_FACTORS, sizeof(HARDWARE_FACTORS) / sizeof(HARDWARE_FACTORS[0])}
};

static const char *const COMPUTE_NAMES[OFM_COMPUTE_FACTOR_COUNT] = {
    "operation_count", "memory_bytes", "runtime_ms", "energy_mj"
};

const OfmDomainSpec *ofm_default_domains(size_t *count) {
    if (count != NULL) *count = OFM_DOMAIN_COUNT;
    return DEFAULT_DOMAINS;
}

static int finite_number(double value) {
    return isfinite(value) != 0;
}

static int validate_factor(const OfmFactorSpec *spec) {
    if (spec == NULL || spec->name == NULL || spec->name[0] == '\0') return 0;
    if (!finite_number(spec->minimum) || !finite_number(spec->maximum) ||
        !finite_number(spec->weight) || spec->maximum <= spec->minimum || spec->weight < 0.0) return 0;
    if (spec->direction != OFM_BENEFIT && spec->direction != OFM_COST &&
        spec->direction != OFM_TARGET) return 0;
    if (spec->direction == OFM_TARGET &&
        (!finite_number(spec->target) || spec->target < spec->minimum || spec->target > spec->maximum)) return 0;
    return 1;
}

/* Whole-domain validation up front*/
static int validate_domain(const OfmDomainSpec *domain) {
    size_t i;
    if (domain == NULL || domain->name == NULL || domain->name[0] == '\0' ||
        domain->factors == NULL || domain->factor_count == 0 ||
        domain->factor_count > OFM_MAX_FACTORS) return 0;
    for (i = 0; i < domain->factor_count; ++i)
        if (!validate_factor(&domain->factors[i])) return 0;
    return 1;
}

static int aggregate_mode_valid(OfmAggregate mode) {
    return mode == OFM_SUM || mode == OFM_WEIGHTED_SUM ||
           mode == OFM_MEAN || mode == OFM_WEIGHTED_MEAN;
}

/* Returns 0 on success; rejects non-finite inputs and invalid specs. */
int ofm_normalize(const OfmFactorSpec *spec, double raw_value, double *score, int *was_clipped) {
    double bounded;
    double normalized;
    if (!validate_factor(spec) || score == NULL || !finite_number(raw_value)) return OFM_INVALID;
    bounded = raw_value < spec->minimum ? spec->minimum : raw_value;
    bounded = bounded > spec->maximum ? spec->maximum : bounded;
    if (was_clipped != NULL) *was_clipped = (raw_value < spec->minimum || raw_value > spec->maximum);

    if (spec->direction == OFM_BENEFIT) {
        normalized = (bounded - spec->minimum) / (spec->maximum - spec->minimum);
    } else if (spec->direction == OFM_COST) {
        normalized = (spec->maximum - bounded) / (spec->maximum - spec->minimum);
    } else {

   
        double furthest = fmax(spec->target - spec->minimum, spec->maximum - spec->target);
        normalized = 1.0 - fabs(bounded - spec->target) / furthest;
    }
    *score = fmin(1.0, fmax(0.0, normalized));
    return OFM_OK;
}

/*
 * partial results behind. Returns 0 on success, -1 on invalid input.
 */
int ofm_score_group(const OfmDomainSpec *domain,
                    const double *raw_values,
                    const unsigned char *present,
                    OfmGroupScore *out) {
    OfmGroupScore staged;
    double weight_total = 0.0;
    size_t i;

    if (domain == NULL || out == NULL || raw_values == NULL || !validate_domain(domain))
        return OFM_INVALID;

    memset(&staged, 0, sizeof(staged));
    staged.factor_count = domain->factor_count;
    for (i = 0; i < domain->factor_count; ++i) {
        double normalized;
        if (present != NULL && !present[i]) continue;
        if (ofm_normalize(&domain->factors[i], raw_values[i], &normalized, NULL) != OFM_OK)
            return OFM_INVALID;
        staged.normalized[i] = normalized;
        staged.present[i] = 1;
        staged.sum += normalized;
        staged.weighted_sum += normalized * domain->factors[i].weight;
        weight_total += domain->factors[i].weight;
        ++staged.factors_used;
    }
    staged.coverage = (double)staged.factors_used / (double)domain->factor_count;
    staged.mean = staged.factors_used ? staged.sum / (double)staged.factors_used : NAN;
    staged.weighted_mean = weight_total > 0.0 ? staged.weighted_sum / weight_total : NAN;
    *out = staged; /* commit only now */
    return OFM_OK;
}

/*
 * Generalized aggregation for already-normalized values, with an explicit
 * status so "no input" and "bad input" are distinguishable:
 *   OFM_OK      -> *out holds the aggregate
 *   OFM_EMPTY   -> every entry absent (or zero total weight for a mean)
 *   OFM_INVALID -> bad arguments or data; *out is NAN
 * Missing entries are omitted, never imputed. SUM/MEAN ignore weights;
 * WEIGHTED_SUM/WEIGHTED_MEAN require finite, nonnegative weights.
 */
int ofm_aggregate_ex(const double *values,
                     const double *weights,
                     const unsigned char *present,
                     size_t count,
                     OfmAggregate mode,
                     double *out) {
    double sum = 0.0;
    double weight_sum = 0.0;
    size_t used = 0;
    size_t i;

    if (out == NULL) return OFM_INVALID;
    *out = NAN; /* every non-success path below leaves this in place */

    if (values == NULL || count == 0 || !aggregate_mode_valid(mode)) return OFM_INVALID;

    for (i = 0; i < count; ++i) {
        double weight = weights != NULL ? weights[i] : 1.0;
        int weighted = (mode == OFM_WEIGHTED_SUM || mode == OFM_WEIGHTED_MEAN);
        if (present != NULL && !present[i]) continue;
        if (!finite_number(values[i]) || !finite_number(weight) || weight < 0.0)
            return OFM_INVALID;
        sum += values[i] * (weighted ? weight : 1.0);
        weight_sum += weighted ? weight : 1.0;
        ++used;
    }
    if (used == 0) return OFM_EMPTY;
    if (mode == OFM_MEAN || mode == OFM_WEIGHTED_MEAN) {
        if (weight_sum <= 0.0) return OFM_EMPTY; 
        *out = sum / weight_sum;
    } else {
        *out = sum;
    }
    return OFM_OK;
}

double ofm_aggregate(const double *values,
                     const double *weights,
                     const unsigned char *present,
                     size_t count,
                     OfmAggregate mode) {
    double out;
    (void)ofm_aggregate_ex(values, weights, present, count, mode, &out);
    return out;
}

int ofm_adjust_for_compute(double base_score,
                           const OfmComputeUsage *usage,
                           const OfmComputeBudget *budget,
                           const unsigned char present[OFM_COMPUTE_FACTOR_COUNT],
