#ifndef OMPTBX_STUBS_H
#define OMPTBX_STUBS_H

#if !defined(_OPENMP)

// For C++ only, with C++ linkage on purpose: functions with the C names of the
// OpenMP API would replace those of the OpenMP runtime in libraries that are
// loaded later, as boost_adaptbx makes the symbols of extensions global on
// Linux. Tested in scitbx/fftpack/boost_python/tst_fftpack.py.

typedef int omp_lock_t;

typedef struct
{
  int owner;
  int count;
} omp_nest_lock_t;

void
omp_set_num_threads(int num_threads);

int
omp_get_num_threads(void);

int
omp_get_max_threads(void);

int
omp_get_thread_num(void);

int
omp_get_num_procs(void);

void
omp_set_dynamic(int dynamic_threads);

int
omp_get_dynamic(void);

int
omp_in_parallel(void);

void
omp_set_nested(int nested);

int
omp_get_nested(void);

void
omp_init_lock(omp_lock_t* lock);

void
omp_destroy_lock(omp_lock_t* lock);

void
omp_set_lock(omp_lock_t* lock);

void
omp_unset_lock(omp_lock_t* lock);

int
omp_test_lock(omp_lock_t* lock);

void
omp_init_nest_lock(omp_nest_lock_t* nlock);

void
omp_destroy_nest_lock(omp_nest_lock_t* nlock);

void
omp_set_nest_lock(omp_nest_lock_t* nlock);

void
omp_unset_nest_lock(omp_nest_lock_t* nlock);

int
omp_test_nest_lock(omp_nest_lock_t* nlock);

double
omp_get_wtime(void);

double
omp_get_wtick(void);

#endif /* !defined(_OPENMP) */

#endif /* OMPTBX_STUBS_H */
