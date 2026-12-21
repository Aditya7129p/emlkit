// C API for language bindings (Python, Rust, Go, ...).
//
// The ABI is plain C: matrices are row-major double arrays, labels are
// integers stored as doubles. Every function returns 0 on success and -1 on
// error; eml_last_error() then holds the message.
//
// This header is also usable from the Python bindings in python/eml/.

#ifndef EML_C_API_H
#define EML_C_API_H

#include <stdint.h>

#if defined(_WIN32)
#define EML_API __declspec(dllexport)
#else
#define EML_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

// --- runtime ---------------------------------------------------------------

EML_API const char* eml_last_error(void);

EML_API int eml_num_threads(void);
EML_API void eml_set_num_threads(int n_threads);

/// Returns the active backend name ("cpu", "cuda" or "opencl").
EML_API const char* eml_backend_name(void);

/// Number of compiled-in backends.
EML_API int eml_backend_count(void);
/// "name|device|isa|available" for backend `index`, or NULL.
EML_API const char* eml_backend_info(int index);

/// Library version string.
EML_API const char* eml_version(void);

// --- model handles ---------------------------------------------------------

typedef struct eml_model eml_model;

/// Creates a model by registry name (e.g. "random_forest_classifier").
EML_API eml_model* eml_model_create(const char* name);
EML_API void eml_model_free(eml_model* model);

/// Sets a hyperparameter from its textual value ("100", "0.1", "sqrt", ...).
EML_API int eml_model_set_param(eml_model* model, const char* key, const char* value);

/// 1 for classifiers, 0 otherwise.
EML_API int eml_model_is_classifier(const eml_model* model);
/// 1 for regressors, 0 otherwise.
EML_API int eml_model_is_regressor(const eml_model* model);
/// Registry name of the model.
EML_API const char* eml_model_name(const eml_model* model);

// --- training / inference ---------------------------------------------------

/// Fits the model. X is row-major n x p; y has n entries (classifiers expect
/// integral labels). For classifiers call fit with integer-valued y.
EML_API int eml_model_fit(eml_model* model, const double* X, int64_t n, int64_t p,
                          const double* y);

/// Predicts into out (n entries).
EML_API int eml_model_predict(const eml_model* model, const double* X, int64_t n, int64_t p,
                              double* out);

/// Class probabilities: allocates an n x n_classes buffer (row-major).
/// The caller frees it with eml_free().
EML_API int eml_model_predict_proba(const eml_model* model, const double* X, int64_t n, int64_t p,
                                    double** out, int64_t* out_cols);

EML_API void eml_free(void* pointer);

// --- persistence ------------------------------------------------------------

/// Saves the fitted model (estimator only, no table encoding).
EML_API int eml_model_save(const eml_model* model, const char* path);
/// Loads a model previously written by eml_model_save.
EML_API eml_model* eml_model_load(const char* path);

#ifdef __cplusplus
}
#endif

#endif  // EML_C_API_H
