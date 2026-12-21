#pragma once

// Easy Mlearning - umbrella header.
//
// Include this to get the whole library, or include individual headers from
// include/eml/... for faster builds.

// Core
#include "eml/core/device.hpp"
#include "eml/core/matrix.hpp"
#include "eml/core/memory.hpp"
#include "eml/core/parallel.hpp"
#include "eml/core/rng.hpp"
#include "eml/core/simd.hpp"
#include "eml/core/stats.hpp"
#include "eml/core/types.hpp"

// Execution backends
#include "eml/backend/backend.hpp"
#include "eml/backend/cpu/cpu_backend.hpp"
#include "eml/backend/cuda/cuda_backend.hpp"
#include "eml/backend/opencl/opencl_backend.hpp"

// Linear algebra
#include "eml/linalg/blas.hpp"
#include "eml/linalg/decomposition.hpp"
#include "eml/linalg/distance.hpp"
#include "eml/linalg/optim.hpp"

// Data
#include "eml/data/binary.hpp"
#include "eml/data/dataset.hpp"
#include "eml/data/parquet.hpp"
#include "eml/data/split.hpp"

// Model / estimator framework
#include "eml/model/model.hpp"
#include "eml/model_selection/model_selection.hpp"
#include "eml/pipeline/feature_union.hpp"
#include "eml/pipeline/pipeline.hpp"

// Metrics and profiling
#include "eml/metrics/metrics.hpp"
#include "eml/profiling/profiler.hpp"

// Deployment
#include "eml/deploy/model_file.hpp"

// Preprocessing
#include "eml/preprocessing/discretize.hpp"
#include "eml/preprocessing/encoders.hpp"
#include "eml/preprocessing/impute.hpp"
#include "eml/preprocessing/scalers.hpp"

// Linear models
#include "eml/linear_model/linear.hpp"
#include "eml/linear_model/logistic.hpp"
#include "eml/linear_model/sgd.hpp"

// Generative models
#include "eml/naive_bayes/naive_bayes.hpp"
#include "eml/discriminant/discriminant.hpp"

// Neighbors
#include "eml/neighbors/knn.hpp"

// Trees and ensembles
#include "eml/tree/tree.hpp"
#include "eml/ensemble/adaboost.hpp"
#include "eml/ensemble/forest.hpp"
#include "eml/ensemble/gradient_boosting.hpp"
#include "eml/ensemble/isolation_forest.hpp"

// Clustering
#include "eml/cluster/agglomerative.hpp"
#include "eml/cluster/dbscan.hpp"
#include "eml/cluster/gmm.hpp"
#include "eml/cluster/kmeans.hpp"
#include "eml/cluster/meanshift.hpp"

// Decomposition
#include "eml/decomposition/kernel_pca.hpp"
#include "eml/decomposition/nmf.hpp"
#include "eml/decomposition/pca.hpp"
#include "eml/decomposition/truncated_svd.hpp"

// SVM and neural networks
#include "eml/svm/one_class_svm.hpp"
#include "eml/svm/svm.hpp"
#include "eml/neural_network/mlp.hpp"

// Gaussian processes
#include "eml/gaussian_process/gp.hpp"

// Tensors / automatic differentiation / neural networks
#include "eml/tensor/nn.hpp"
#include "eml/tensor/tensor.hpp"

// Feature selection
#include "eml/feature_selection/feature_selection.hpp"
