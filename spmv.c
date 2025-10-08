#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <sys/time.h>
#include <math.h>
#include <string.h>
#include <stdbool.h>
#include <suitesparse/cs.h>

static const double THEORETICAL_GFLOPS = 2150.0;
static unsigned g_seed = 2025;

typedef struct {
    int row;
    int col;
    long long n;
    double *val;
    int *row_ptr;
    int *col_ptr;
} csr;

csr *creat_csr(int rows, int cols, long long ns) {
    csr *mat = (csr*)malloc(sizeof(csr));
    if (!mat) return NULL;
    mat->row = rows; mat->col = cols; mat->n = ns;
    mat->val = (double*)malloc(sizeof(double) * (size_t)ns);
    mat->col_ptr = (int*)malloc(sizeof(int) * (size_t)ns);
    mat->row_ptr = (int*)malloc(sizeof(int) * (size_t)(rows + 1));
    if (!mat->val || !mat->col_ptr || !mat->row_ptr) {
        free(mat->val); free(mat->col_ptr); free(mat->row_ptr); free(mat);
        return NULL;
    }
    return mat;
}

void free_csr(csr *mat) {
    if (!mat) return;
    free(mat->val); free(mat->col_ptr); free(mat->row_ptr); free(mat);
}

static inline double drand01() { return (double)rand() / (double)RAND_MAX; }

csr *gen_random_csr(int size, double density_percent, int *avg_nnz_row_out) {
    if (size <= 0 || density_percent <= 0.0) return NULL;

    long long avg_nnz_per_row = (long long)llround(((double)size * density_percent * 0.01));
    if (avg_nnz_per_row < 1) avg_nnz_per_row = 1;
    if (avg_nnz_per_row > size) avg_nnz_per_row = size;

    long long total_nnz = (long long)size * avg_nnz_per_row;

    csr *mat = creat_csr(size, size, total_nnz);
    if (!mat) return NULL;

    mat->row_ptr[0] = 0;
    for (int i = 0; i < size; i++) mat->row_ptr[i+1] = mat->row_ptr[i] + (int)avg_nnz_per_row;

    int *tmp = (int*)malloc(sizeof(int) * (size_t)avg_nnz_per_row);
    for (int i = 0; i < size; i++) {
        int k = 0;
        while (k < avg_nnz_per_row) {
            int c = rand() % size;
            bool dup = false;
            for (int t = 0; t < k; ++t) if (tmp[t] == c) { dup = true; break; }
            if (!dup) tmp[k++] = c;
        }
        for (int a = 0; a < avg_nnz_per_row; ++a)
            for (int b = a+1; b < avg_nnz_per_row; ++b)
                if (tmp[a] > tmp[b]) { int z = tmp[a]; tmp[a] = tmp[b]; tmp[b] = z; }

        int base = mat->row_ptr[i];
        for (int t = 0; t < avg_nnz_per_row; ++t) {
            mat->col_ptr[base + t] = tmp[t];
            mat->val[base + t] = 0.1 + drand01() * 9.9;
        }
    }
    free(tmp);

    if (avg_nnz_row_out) *avg_nnz_row_out = (int)avg_nnz_per_row;
    return mat;
}

void print_info(csr* mat){
    printf("SIZE: %d x %d, non-zero: %lld, density: %.6f%%\n",
           mat->row, mat->col, mat->n,
           (double)mat->n / ((double)mat->row * mat->col) * 100.0);
    int sample_rows = (mat->row < 5) ? mat->row : 5;
    printf("Only show %d rows:\n", sample_rows);
    for (int i = 0; i < sample_rows; i++) {
        int row_nnz = mat->row_ptr[i + 1] - mat->row_ptr[i];
        printf("  ROW %d: %d non-zero [from %d to %d]\n",
               i, row_nnz, mat->row_ptr[i], mat->row_ptr[i+1]-1);
    }
}

void calculate_csr(const csr *A, const double *x, double *y) {
    for (int i = 0; i < A->row; i++) {
        double sum = 0.0;
        int row_start = A->row_ptr[i];
        int row_end = A->row_ptr[i + 1];
        for (int j = row_start; j < row_end; j++) {
            sum += A->val[j] * x[A->col_ptr[j]];
        }
        y[i] = sum;
    }
}

double* create_random_vector(int size) {
    double *vec = (double*)malloc(sizeof(double) * (size_t)size);
    for (int i = 0; i < size; i++) vec[i] = drand01() * 10.0;
    return vec;
}

static inline double time_clock_seconds(void (*kernel)(const csr*, const double*, double*),
                                        const csr* A, const double* x, double* y) {
    double t0 = (double)clock() / CLOCKS_PER_SEC;
    kernel(A,x,y);
    double t1 = (double)clock() / CLOCKS_PER_SEC;
    return t1 - t0;
}

static inline double time_gtod_seconds(void (*kernel)(const csr*, const double*, double*),
                                       const csr* A, const double* x, double* y) {
    struct timeval tv0, tv1;
    gettimeofday(&tv0, NULL);
    kernel(A,x,y);
    gettimeofday(&tv1, NULL);
    return (tv1.tv_sec - tv0.tv_sec) + (tv1.tv_usec - tv0.tv_usec) * 1e-6;
}

static inline double calc_gflops(long long nnz, double sec) {
    if (sec <= 0) return 0.0;
    return (2.0 * (double)nnz) / sec / 1e9;
}

cs* csr_to_csc_csparse(const csr *A) {
    int m = A->row, n = A->col;
    cs *T = cs_spalloc(m, n, (int)A->n, 1, 1);
    if (!T) return NULL;
    for (int i = 0; i < m; ++i) {
        for (int p = A->row_ptr[i]; p < A->row_ptr[i+1]; ++p) {
            if (!cs_entry(T, i, A->col_ptr[p], A->val[p])) {
                cs_spfree(T); return NULL;
            }
        }
    }
    cs *C = cs_compress(T);
    cs_spfree(T);
    return C;
}

double max_abs_diff(const double *a, const double *b, int n) {
    double m = 0.0;
    for (int i = 0; i < n; ++i) {
        double d = fabs(a[i]-b[i]); if (d > m) m = d;
    }
    return m;
}

int main(int argc, char **argv) {
    int n = 1024;
    double density = 1.0;

    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--n") && i+1 < argc) n = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--density") && i+1 < argc) density = atof(argv[++i]);
        else if (!strcmp(argv[i], "--seed") && i+1 < argc) g_seed = (unsigned)strtoul(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--help") || !strcmp(argv[i], "-h")) {
            printf("Usage: %s --n N --density PCT [--seed S]\n", argv[0]);
            return 0;
        }
    }

    srand(g_seed);

    int avg_row = 0;
    csr *A = gen_random_csr(n, density, &avg_row);
    if (!A) { fprintf(stderr, "Matrix allocation failed.\n"); return 1; }

    double *x = create_random_vector(n);
    double *y = (double*)calloc((size_t)n, sizeof(double));
    double *y2 = (double*)calloc((size_t)n, sizeof(double));
    double *y_ref = (double*)calloc((size_t)n, sizeof(double));
    if (!x || !y || !y2 || !y_ref) { fprintf(stderr, "Vector allocation failed.\n"); return 1; }

    print_info(A);
    printf("avg nnz/row = %d, total nnz = %lld\n", avg_row, A->n);

    calculate_csr(A, x, y);

    double t_clock = time_clock_seconds(calculate_csr, A, x, y);
    double gflops_clock = calc_gflops(A->n, t_clock);

    double t_gtod = time_gtod_seconds(calculate_csr, A, x, y2);
    double gflops_gtod = calc_gflops(A->n, t_gtod);

    cs *C = csr_to_csc_csparse(A);
    if (!C) { fprintf(stderr, "CSparse conversion failed.\n"); return 2; }
    memset(y_ref, 0, sizeof(double)*(size_t)n);
    cs_gaxpy(C, x, y_ref);
    cs_spfree(C);

    double diff1 = max_abs_diff(y, y_ref, n);
    double diff2 = max_abs_diff(y2, y_ref, n);

    printf("\n=== Results ===\n");
    printf("clock: time = %.6f s, GFLOPS = %.3f, utilization = %.2f%%\n",
           t_clock, gflops_clock, 100.0 * gflops_clock / THEORETICAL_GFLOPS);
    printf("gettimeofday: time = %.6f s, GFLOPS = %.3f, utilization = %.2f%%\n",
           t_gtod, gflops_gtod, 100.0 * gflops_gtod / THEORETICAL_GFLOPS);
    printf("max abs diff vs CSparse (clock run) = %.3e\n", diff1);
    printf("max abs diff vs CSparse (gettimeofday run) = %.3e\n", diff2);

    free(x); free(y); free(y2); free(y_ref); free_csr(A);
    return 0;
}
"// test for codefactor trigger" 
