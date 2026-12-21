#include <mutex>

#include "eml/cluster/agglomerative.hpp"
#include "eml/cluster/dbscan.hpp"
#include "eml/cluster/gmm.hpp"
#include "eml/cluster/kmeans.hpp"
#include "eml/cluster/meanshift.hpp"
#include "eml/decomposition/kernel_pca.hpp"
#include "eml/decomposition/nmf.hpp"
#include "eml/decomposition/pca.hpp"
#include "eml/decomposition/truncated_svd.hpp"
#include "eml/discriminant/discriminant.hpp"
#include "eml/ensemble/adaboost.hpp"
#include "eml/ensemble/forest.hpp"
#include "eml/ensemble/gradient_boosting.hpp"
#include "eml/ensemble/isolation_forest.hpp"
#include "eml/feature_selection/feature_selection.hpp"
#include "eml/linear_model/linear.hpp"
#include "eml/linear_model/logistic.hpp"
#include "eml/linear_model/sgd.hpp"
#include "eml/model/model.hpp"
#include "eml/naive_bayes/naive_bayes.hpp"
#include "eml/neighbors/knn.hpp"
#include "eml/neural_network/mlp.hpp"
#include "eml/pipeline/feature_union.hpp"
#include "eml/pipeline/pipeline.hpp"
#include "eml/preprocessing/impute.hpp"
#include "eml/preprocessing/discretize.hpp"
#include "eml/preprocessing/encoders.hpp"
#include "eml/preprocessing/scalers.hpp"
#include "eml/svm/one_class_svm.hpp"
#include "eml/svm/svm.hpp"
#include "eml/tree/tree.hpp"

namespace eml {

void register_builtin_models() {
  static std::once_flag once;
  std::call_once(once, [] {
    // Supervised - linear
    register_model("linear_regression", &make_model<LinearRegression>);
    register_model("ridge", &make_model<Ridge>);
    register_model("lasso", &make_model<Lasso>);
    register_model("elastic_net", &make_model<ElasticNet>);
    register_model("logistic_regression", &make_model<LogisticRegression>);

    // Trees and ensembles
    register_model("decision_tree_classifier", &make_model<DecisionTreeClassifier>);
    register_model("decision_tree_regressor", &make_model<DecisionTreeRegressor>);
    register_model("random_forest_classifier", &make_model<RandomForestClassifier>);
    register_model("random_forest_regressor", &make_model<RandomForestRegressor>);
    register_model("extra_trees_classifier", &make_model<ExtraTreesClassifier>);
    register_model("extra_trees_regressor", &make_model<ExtraTreesRegressor>);
    register_model("gradient_boosting_classifier", &make_model<GradientBoostingClassifier>);
    register_model("gradient_boosting_regressor", &make_model<GradientBoostingRegressor>);
    register_model("adaboost_classifier", &make_model<AdaBoostClassifier>);
    register_model("adaboost_regressor", &make_model<AdaBoostRegressor>);
    register_model("isolation_forest", &make_model<IsolationForest>);

    // Linear - SGD
    register_model("sgd_classifier", &make_model<SGDClassifier>);
    register_model("sgd_regressor", &make_model<SGDRegressor>);

    // Unsupervised
    register_model("kmeans", &make_model<KMeans>);
    register_model("dbscan", &make_model<DBSCAN>);
    register_model("agglomerative", &make_model<AgglomerativeClustering>);
    register_model("mean_shift", &make_model<MeanShift>);
    register_model("gaussian_mixture", &make_model<GaussianMixture>);
    register_model("pca", &make_model<PCA>);
    register_model("kernel_pca", &make_model<KernelPCA>);
    register_model("nmf", &make_model<NMF>);
    register_model("truncated_svd", &make_model<TruncatedSVD>);

    // Neighbors
    register_model("kneighbors_classifier", &make_model<KNeighborsClassifier>);
    register_model("kneighbors_regressor", &make_model<KNeighborsRegressor>);

    // Naive Bayes / discriminant
    register_model("gaussian_nb", &make_model<GaussianNB>);
    register_model("multinomial_nb", &make_model<MultinomialNB>);
    register_model("bernoulli_nb", &make_model<BernoulliNB>);
    register_model("lda", &make_model<LinearDiscriminantAnalysis>);
    register_model("qda", &make_model<QuadraticDiscriminantAnalysis>);

    // SVM / neural network
    register_model("linear_svc", &make_model<LinearSVC>);
    register_model("svc", &make_model<SVC>);
    register_model("svr", &make_model<SVR>);
    register_model("one_class_svm", &make_model<OneClassSVM>);
    register_model("mlp_classifier", &make_model<MLPClassifier>);
    register_model("mlp_regressor", &make_model<MLPRegressor>);

    // Feature selection
    register_model("variance_threshold", &make_model<VarianceThreshold>);
    register_model("select_k_best", &make_model<SelectKBest>);
    register_model("select_percentile", &make_model<SelectPercentile>);

    // Preprocessing
    register_model("standard_scaler", &make_model<StandardScaler>);
    register_model("minmax_scaler", &make_model<MinMaxScaler>);
    register_model("maxabs_scaler", &make_model<MaxAbsScaler>);
    register_model("robust_scaler", &make_model<RobustScaler>);
    register_model("normalizer", &make_model<Normalizer>);
    register_model("binarizer", &make_model<Binarizer>);
    register_model("simple_imputer", &make_model<SimpleImputer>);
    register_model("knn_imputer", &make_model<KNNImputer>);
    register_model("label_encoder", &make_model<LabelEncoder>);
    register_model("one_hot_encoder", &make_model<OneHotEncoder>);
    register_model("ordinal_encoder", &make_model<OrdinalEncoder>);
    register_model("kbins_discretizer", &make_model<KBinsDiscretizer>);
    register_model("polynomial_features", &make_model<PolynomialFeatures>);
    register_model("feature_union", &make_model<FeatureUnion>);

    // Meta
    register_model("classifier_pipeline", &make_model<ClassifierPipeline>);
    register_model("regressor_pipeline", &make_model<RegressorPipeline>);
  });
}

}  // namespace eml
